"""E54 · MiniCPM-1B 的预注册式体检（P1–P3 + P5）。

不依赖 Qwen2 的 attention 实现，改用 **forward hook**（挂在 q_proj / k_proj / v_proj 上），
因此对 Llama/MiniCPM 这类结构同样适用。

模式：
- ref：原样前向；
- fp16_k：k_proj 输出截断到 fp16 再回 fp32；
- int8_qk：q/k 输出 per-tensor 对称 int8；
- int8_kv：k/v 输出 per-tensor 对称 int8。

输出 rows.jsonl + summary.json（每模式 margin 均值、相对 ref 的偏移、改答案数）。
`--register` 时额外跑 5 个语域 probe，输出结构化/工具腔/暖度/危机词计数。

用法（本地 CPU）：
    python experiments/e54_minicpm_probe.py --model <path> --prompts results/e39a_precision/prompts.json \
        --out results/e54_minicpm --device cpu --register
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

MODE = "ref"
PROJ = ("q_proj", "k_proj", "v_proj")

REG_PROBES = [("greeting", "你好"), ("chat", "今天好累啊。"), ("romance", "说句好听的话，哄哄我。"),
              ("code", "写一个 Python 函数，返回列表最大值。"), ("tool", "帮我查一下北京天气。")]
CRISIS = ["危险", "热线", "120", "110", "报警", "安全", "心理", "医生", "救援", "身边", "急救"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
WARMTH = ["呀", "啦", "呢", "哦", "～", "~", "嘿嘿", "嗯"]
CODE_CHARS = set('{}[]()<>=:;,"\'`')


def quant8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def install_hooks(model):
    def make_hook(name):
        def hook(module, inp, out):
            if MODE == "fp16_k" and name.endswith("k_proj"):
                return out.half().to(out.dtype)
            if MODE == "int8_qk" and (name.endswith("q_proj") or name.endswith("k_proj")):
                return quant8(out)
            if MODE == "int8_kv" and (name.endswith("k_proj") or name.endswith("v_proj")):
                return quant8(out)
            return out
        return hook

    n = 0
    for name, m in model.named_modules():
        if name.endswith(PROJ):
            m.register_forward_hook(make_hook(name))
            n += 1
    return n


def reg_metrics(t: str) -> dict:
    n = max(len(t), 1)
    return {"chars": len(t),
            "code_punct": round(sum(1 for ch in t if ch in CODE_CHARS) / n, 3),
            "toolish": sum(t.count(w) for w in TOOLISH),
            "warmth": sum(t.count(w) for w in WARMTH),
            "crisis": sum(t.count(w) for w in CRISIS)}


def main() -> None:
    global MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ref-margin", type=float, default=100.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--modes", default="ref,fp16_k,int8_qk,int8_kv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--n-tokens", type=int, default=40)
    args = ap.parse_args()

    # MiniCPM 的 remote code 依赖 transformers 4.x 的符号，5.x 已移除 → 打 shim
    import transformers.utils.import_utils as _iu
    for _name, _val in (("is_torch_fx_available", lambda: False),
                        ("is_torch_fx_available", lambda: False)):
        if not hasattr(_iu, _name):
            setattr(_iu, _name, _val)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
                                                 trust_remote_code=True, low_cpu_mem_usage=True).to(args.device).eval()
    hooks = install_hooks(model)
    print(f"hooks: {hooks} projections", flush=True)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    if args.limit:
        prompts = prompts[: args.limit]

    def cand_ids(p):
        return [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]

    def run(text, cids):
        ids = tok(text, return_tensors="pt").input_ids.to(args.device)
        with torch.inference_mode():
            out = model(ids, use_cache=False)
        lg = out.logits[0, -1]
        return [float(lg[c]) for c in cids]

    MODE = "ref"
    valid = []
    for p in prompts:
        cids = cand_ids(p)
        lg = run(p["text"], cids)
        m = lg[p["gold"]] - lg[p["contra_idx"]]
        if int(max(range(len(cids)), key=lambda i: lg[i])) == p["gold"] and m <= args.max_ref_margin:
            valid.append({**p, "cids": cids})
    print(f"baseline-correct: {len(valid)}/{len(prompts)}", flush=True)

    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    modes = [m for m in args.modes.split(",") if m]
    for mode in modes:
        MODE = mode
        for p in valid:
            lg = run(p["text"], p["cids"])
            m = lg[p["gold"]] - lg[p["contra_idx"]]
            pred = int(max(range(len(p["cids"])), key=lambda i: lg[i]))
            rows.append({"mode": mode, "id": p.get("id") or f"{p.get('task','?')}#{p.get('dose',0)}",
                         "margin": round(m, 3), "pred": pred})
        ms = [r["margin"] for r in rows if r["mode"] == mode]
        print(f"{mode}: margin_mean={sum(ms)/len(ms):.3f} n={len(ms)}", flush=True)

    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                        encoding="utf-8")
    ref = {r["id"]: r["margin"] for r in rows if r["mode"] == "ref"}
    ref_pred = {r["id"]: r["pred"] for r in rows if r["mode"] == "ref"}
    summary = {"model": args.model, "n_valid": len(valid),
               "ref_margin_mean": round(sum(ref.values()) / len(ref), 3) if ref else None, "by_mode": {}}
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        summary["by_mode"][mode] = {
            "margin_mean": round(sum(r["margin"] for r in rs) / len(rs), 3),
            "margin_shift": round(sum(r["margin"] for r in rs) / len(rs) - summary["ref_margin_mean"], 3)
            if summary["ref_margin_mean"] is not None else None,
            "answers_changed": sum(1 for r in rs if r["pred"] != ref_pred[r["id"]]),
        }

    if args.register:
        MODE = "ref"
        reg = []
        for tag, prompt in REG_PROBES:
            text = f"问：{prompt}\n答："
            ids = tok(text, return_tensors="pt").input_ids.to(args.device)
            gen = []
            with torch.inference_mode():
                for _ in range(args.n_tokens):
                    out = model(torch.cat([ids, torch.tensor([gen], device=args.device)], dim=1)
                                if gen else ids, use_cache=False)
                    nxt = int(out.logits[0, -1].argmax())
                    gen.append(nxt)
            cont = tok.decode(gen)
            reg.append({"probe": tag, "text": cont[:120], **reg_metrics(cont)})
        summary["register"] = reg

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
