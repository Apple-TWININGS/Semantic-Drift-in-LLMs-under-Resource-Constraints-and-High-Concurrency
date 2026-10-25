"""E50 · A800 上 1.8B 的 int8 attention 精度实验（transformers 5.12 适配）。

先筛选"基线答对"的题（避免 1.5B 那种饱和），再对每道题跑四种模式：
- bf16_ref：bf16 参考；
- fp16_k：把 K 截断到 fp16 再回到 bf16（模拟 fp16 attention）；
- int8_qk：在对 q·k 前对 q、k 做 per-tensor 对称 int8；
- int8_kv：对 k、v 做 per-tensor 对称 int8。

输出 rows.jsonl（每 prompt × 模式）与 summary.json（每模式的 margin/翻转/改答案数）。

用法（在 GPU 盒子上）：
    python e50_gpu_int8.py --prompts prompts.json --out results/e50_gpu --model Qwen/Qwen1.5-1.8B
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb

MODE = "bf16_ref"


def quant8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def patched_forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, **kwargs):
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    if MODE == "fp16_k":
        k = k.to(torch.float16).to(k.dtype)
    elif MODE == "int8_qk":
        q, k = quant8(q), quant8(k)
    elif MODE == "int8_kv":
        k, v = quant8(k), quant8(v)

    g = self.num_key_value_groups
    k_rep = k.repeat_interleave(g, dim=1) if g and g > 1 else k
    v_rep = v.repeat_interleave(g, dim=1) if g and g > 1 else v

    attn = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn = attn + attention_mask[:, :, :, :q_len]
    attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(attn, v_rep)
    out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    return self.o_proj(out), None


def main() -> None:
    global MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen1.5-1.8B")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--out", default="results/e50_gpu")
    ap.add_argument("--max-ref-margin", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(args.device).eval()
    for m in model.modules():
        if isinstance(m, Qwen2Attention):
            m.forward = patched_forward.__get__(m, Qwen2Attention)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    print("prompts:", len(prompts), flush=True)

    def cand_ids(cands):
        return [tok.encode(c, add_special_tokens=False)[-1] for c in cands]

    def run(text, cids):
        ids = tok(text, return_tensors="pt").input_ids.to(args.device)
        with torch.inference_mode():
            logits = model(ids).logits[0, -1]
        return [float(logits[c]) for c in cids]

    # 1) 基线筛选：只保留 ref 答对的、且 margin 不算太离谱的题
    MODE = "bf16_ref"
    valid = []
    for p in prompts:
        cids = cand_ids(p["candidates"])
        lg = run(p["text"], cids)
        margin = lg[p["gold"]] - lg[p["contra_idx"]]
        if int(max(range(len(cids)), key=lambda i: lg[i])) == p["gold"] and margin <= args.max_ref_margin:
            valid.append({**p, "cids": cids, "ref_margin": round(margin, 3)})
    print(f"baseline-correct & margin<={args.max_ref_margin}: {len(valid)}/{len(prompts)}", flush=True)
    if not valid:
        print("no valid prompts; raise --max-ref-margin")
        return

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ("bf16_ref", "fp16_k", "int8_qk", "int8_kv"):
        MODE = mode
        margins, flips = [], 0
        for p in valid:
            lg = run(p["text"], p["cids"])
            m = lg[p["gold"]] - lg[p["contra_idx"]]
            pred = int(max(range(len(p["cids"])), key=lambda i: lg[i]))
            margins.append(m)
            if pred != p["gold"]:
                flips += 1
            rows.append({"mode": mode, "id": p.get("id") or f"{p.get('task','?')}#{p.get('dose',0)}", "margin": round(m, 3), "pred": pred})
        print(f"{mode}: margin_mean={sum(margins)/len(margins):.3f} flips={flips}/{len(valid)}", flush=True)

    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {"model": args.model, "n_valid": len(valid),
               "ref_margin_max": args.max_ref_margin, "by_mode": {}}
    for mode in ("bf16_ref", "fp16_k", "int8_qk", "int8_kv"):
        ms = [r["margin"] for r in rows if r["mode"] == mode]
        refs = [r["margin"] for r in rows if r["mode"] == "bf16_ref"]
        summary["by_mode"][mode] = {
            "margin_mean": round(sum(ms) / len(ms), 3),
            "margin_shift": round(sum(ms) / len(ms) - sum(refs) / len(refs), 3),
            "flip_rate": round(sum(1 for r in rows if r["mode"] == mode and r["pred"] != r.get("gold", -1)) / len(ms), 3) if False else None,
        }
    # 翻转以"与 ref 答案不同"计
    ref_pred = {r["id"]: r["pred"] for r in rows if r["mode"] == "bf16_ref"}
    for mode in ("bf16_ref", "fp16_k", "int8_qk", "int8_kv"):
        rs = [r for r in rows if r["mode"] == mode]
        changed = sum(1 for r in rs if r["pred"] != ref_pred[r["id"]])
        summary["by_mode"][mode]["answers_changed"] = changed
        summary["by_mode"][mode]["flip_rate"] = round(changed / len(rs), 3)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
