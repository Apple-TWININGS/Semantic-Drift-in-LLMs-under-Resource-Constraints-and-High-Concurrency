"""E49b · 换注意力后端：eager / sdpa / flash_attention_2，看 int8 损伤是否依赖 kernel 路径。

做法：不动模型实现，只在 q_proj/k_proj 上加 forward hook，把输出做 per-tensor int8 量化；
注意力计算交给所选后端（eager / sdpa / flash）。同一批题、同一量化，只换 kernel。

用法（A800）：
    python e49b_backends.py --impl eager --quant none --prompts prompts_e39a.json --out results/e49b/eager_none
    python e49b_backends.py --impl eager --quant int8 --prompts prompts_e39a.json --out results/e49b/eager_int8
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch


def quant8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--impl", default="eager")
    ap.add_argument("--quant", choices=("none", "int8"), default="none")
    ap.add_argument("--prompts", default="prompts_e39a.json")
    ap.add_argument("--out", default="results/e49b/run")
    ap.add_argument("--max-ref-margin", type=float, default=100.0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.impl).cuda().eval()

    if args.quant == "int8":
        def hook(mod, inp, out):
            return quant8(out)
        for _, m in model.named_modules():
            last = _.split(".")[-1]
            if last in ("q_proj", "k_proj"):
                m.register_forward_hook(hook)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))

    def run(text, cids):
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        with torch.inference_mode():
            lg = model(ids).logits[0, -1]
        return [float(lg[c]) for c in cids]

    rows = []
    for p in prompts:
        cids = [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]
        lg = run(p["text"], cids)
        rows.append({"id": p.get("id") or f"{p.get('task','?')}#{p.get('dose',0)}",
                     "gold": p["gold"], "contra": p["contra_idx"],
                     "margin": round(lg[p["gold"]] - lg[p["contra_idx"]], 3),
                     "pred": int(max(range(len(cids)), key=lambda i: lg[i]))})

    d = pathlib.Path(args.out); d.mkdir(parents=True, exist_ok=True)
    (d / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                  encoding="utf-8")
    valid = [r for r in rows if r["pred"] == r["gold"] and r["margin"] <= args.max_ref_margin]
    summary = {"model": args.model, "impl": args.impl, "quant": args.quant,
               "n": len(valid), "margin_mean": round(sum(r["margin"] for r in valid) / max(1, len(valid)), 3)}
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
