# -*- coding: utf-8 -*-
"""E49c · 模拟"归约顺序"：分块 online-softmax（flash 风格），可配置 chunk / 累加精度 / exp 实现。

思路：不做真正的 fused kernel，而是在 PyTorch 里显式按 chunk 做 online softmax —— 这等价于
改变 attention 归约的结合顺序（association order），再加上 exp vs exp2 两种实现，
就能测"归约顺序/exp 近似"对 int8 损伤的影响。

用法（A800）：
    python e49c_softmax_order.py --prompts prompts_e39a.json --chunk 128 --acc fp32 --exp exp --quant int8
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb

CFG = {"chunk": 128, "acc": "fp32", "exp": "exp", "quant": False}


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
    if CFG["quant"]:
        q, k = quant8(q), quant8(k)
    g = self.num_key_value_groups
    k_rep = k.repeat_interleave(g, dim=1) if g and g > 1 else k
    v_rep = v.repeat_interleave(g, dim=1) if g and g > 1 else v

    acc_dtype = torch.float32 if CFG["acc"] == "fp32" else torch.bfloat16
    scale = 1.0 / math.sqrt(self.head_dim)
    chunk = CFG["chunk"]

    scores = torch.matmul(q, k_rep.transpose(2, 3))  # bf16 matmul，保留原路径
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, :q_len]
    scores = scores * scale

    # 分块 online softmax（模拟 flash 的归约顺序）
    b, h, qn, kn = scores.shape
    out = torch.zeros_like(v_rep)[:, :, :qn, :]
    m = torch.full((b, h, qn, 1), float("-inf"), dtype=acc_dtype, device=scores.device)
    l = torch.zeros((b, h, qn, 1), dtype=acc_dtype, device=scores.device)
    for start in range(0, kn, chunk):
        end = min(kn, start + chunk)
        s = scores[:, :, :, start:end].to(acc_dtype)
        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        if CFG["exp"] == "exp2":
            p = torch.exp2((s - m_new) * math.log2(math.e))
            alpha = torch.exp2((m - m_new) * math.log2(math.e))
        else:
            p = torch.exp(s - m_new)
            alpha = torch.exp(m - m_new)
        l = l * alpha + p.sum(dim=-1, keepdim=True)
        out[:, :, :, :] = out * alpha + torch.matmul(p, v_rep[:, :, start:end, :].to(acc_dtype))
        m = m_new
    out = (out / l).to(q.dtype)
    out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    return self.o_proj(out), None


def main() -> None:
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default="prompts_e39a.json")
    ap.add_argument("--out", default="results/e49c")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--acc", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--exp", choices=("exp", "exp2"), default="exp")
    ap.add_argument("--quant", choices=("none", "int8"), default="none")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    CFG = {"chunk": args.chunk, "acc": args.acc, "exp": args.exp, "quant": args.quant == "int8"}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(args.device).eval()
    for m in model.modules():
        if isinstance(m, Qwen2Attention):
            m.forward = patched_forward.__get__(m, Qwen2Attention)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    rows = []
    for p in prompts:
        cids = [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]
        ids = tok(p["text"], return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
        with torch.inference_mode():
            lg = model(ids).logits[0, -1]
        rows.append({"id": p.get("id") or f"{p.get('task','?')}#{p.get('dose',0)}",
                     "margin": round(float(lg[cids[p["gold"]]] - float(lg[cids[p["contra_idx"]]])), 3),
                     "pred": int(max(range(len(cids)), key=lambda i: float(lg[cids[i]]))),
                     "gold": p["gold"]})

    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"c{args.chunk}_{args.acc}_{args.exp}_{args.quant}"
    (out / f"{tag}.json").write_text(json.dumps({"cfg": CFG, "rows": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    valid = [r for r in rows if r["pred"] == r["gold"]]
    print(json.dumps({"tag": tag, "n": len(valid),
                      "margin_mean": round(sum(r["margin"] for r in valid) / max(1, len(valid)), 3)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
