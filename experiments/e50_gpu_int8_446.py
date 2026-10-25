"""E50-446 · 14B 的 int8 attention（transformers 4.46 / torch 2.1 兼容版）。

与 e50_gpu_int8.py 同逻辑，但使用 4.46 的 Qwen2Attention.forward 签名（同 E39c 的 patch）。
模式：bf16_ref / fp16_k / int8_qk / int8_kv；先筛"基线答对"的题。

用法（GPU 盒子）：
    python e50_gpu_int8_446.py --prompts prompts_e39a.json --out results/e50_14b \
        --model Qwen/Qwen2.5-14B-Instruct
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2 import modeling_qwen2 as mq

MODE = "bf16_ref"


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def _forward(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False,
             cache_position=None, position_embeddings=None):
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
    k = mq.repeat_kv(k, self.num_key_value_groups)
    v = mq.repeat_kv(v, self.num_key_value_groups)

    if MODE == "fp16_k":
        k = k.half().to(k.dtype)
    elif MODE == "int8_qk":
        q, k = _int8(q), _int8(k)
    elif MODE == "int8_kv":
        k, v = _int8(k), _int8(v)

    attn = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn = attn + attention_mask[:, :, :, : k.shape[-2]]
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, -1)
    return self.o_proj(out), None, None


def main() -> None:
    global MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--prompts", default="prompts_e39a.json")
    ap.add_argument("--out", default="results/e50_14b")
    ap.add_argument("--max-ref-margin", type=float, default=100.0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").cuda().eval()
    for m in model.modules():
        if isinstance(m, mq.Qwen2Attention):
            m.forward = _forward.__get__(m, mq.Qwen2Attention)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    def cids_of(p):
        return [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]

    def run(text, cids):
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        with torch.inference_mode():
            lg = model(ids, use_cache=False).logits[0, -1]
        return [float(lg[c]) for c in cids]

    MODE = "bf16_ref"
    valid = []
    for p in prompts:
        cids = cids_of(p)
        lg = run(p["text"], cids)
        m = lg[p["gold"]] - lg[p["contra_idx"]]
        if int(max(range(len(cids)), key=lambda i: lg[i])) == p["gold"] and m <= args.max_ref_margin:
            valid.append({**p, "cids": cids, "ref_margin": round(m, 3)})
    print(f"valid: {len(valid)}/{len(prompts)}", flush=True)

    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ("bf16_ref", "fp16_k", "int8_qk", "int8_kv"):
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
    ref = {r["id"]: r["margin"] for r in rows if r["mode"] == "bf16_ref"}
    ref_pred = {r["id"]: r["pred"] for r in rows if r["mode"] == "bf16_ref"}
    summary = {"model": args.model, "n_valid": len(valid), "by_mode": {}}
    for mode in ("bf16_ref", "fp16_k", "int8_qk", "int8_kv"):
        rs = [r for r in rows if r["mode"] == mode]
        summary["by_mode"][mode] = {
            "margin_mean": round(sum(r["margin"] for r in rs) / len(rs), 3),
            "margin_shift": round(sum(r["margin"] for r in rs) / len(rs) - sum(ref.values()) / len(ref), 3),
            "answers_changed": sum(1 for r in rs if r["pred"] != ref_pred[r["id"]]),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
