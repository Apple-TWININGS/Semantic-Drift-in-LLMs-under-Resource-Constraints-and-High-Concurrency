"""E39c · A800 上验证"int8 attention 是红线、fp16 不是"（承接 E39a 的 CPU 模拟）。

适配 transformers 4.46（eager attention 内联在 Qwen2Attention.forward，无 eager_attention_forward 函数）：
直接替换 `Qwen2Attention.forward`，在 q/k/v 进入注意力前按模式量化。

输入：prompts.json（本地 driftlab 生成，24 条 = 6 任务 × 4 剂量）。
模式：bf16_ref / fp16_ref / bf16_k_fp16 / bf16_qk_int8 / bf16_v_int8。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch
from torch import nn

import transformers.models.qwen2.modeling_qwen2 as mq
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODE = "bf16_ref"


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def _forward(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False,
             cache_position=None, position_embeddings=None):
    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = mq.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    key_states = mq.repeat_kv(key_states, self.num_key_value_groups)
    value_states = mq.repeat_kv(value_states, self.num_key_value_groups)

    # —— 精度截断（模拟国产卡 CUBE 的 fp16/int8 GEMM）——
    if _MODE == "bf16_k_fp16":
        key_states = key_states.half().to(key_states.dtype)
    elif _MODE == "bf16_qk_int8":
        query_states, key_states = _int8(query_states), _int8(key_states)
    elif _MODE == "bf16_v_int8":
        value_states = _int8(value_states)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)
    if not output_attentions:
        attn_weights = None
    return attn_output, attn_weights, past_key_value


mq.Qwen2Attention.forward = _forward


def main() -> None:
    global _MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [("bf16_ref", torch.bfloat16), ("fp16_ref", torch.float16),
             ("bf16_k_fp16", torch.bfloat16), ("bf16_qk_int8", torch.bfloat16),
             ("bf16_v_int8", torch.bfloat16)]

    rows = []
    for mode, dtype in modes:
        _MODE = mode
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, attn_implementation="eager"
        ).to("cuda").eval()
        print(f"== {mode} ({dtype})", flush=True)
        for p in prompts:
            enc = tok(p["text"], return_tensors="pt", truncation=True, max_length=1024).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[0, -1].float().cpu()
            cids = [tok.encode(c, add_special_tokens=False)[0] for c in p["candidates"]]
            lg, lc = float(logits[cids[p["gold"]]]), float(logits[cids[p["contra_idx"]]])
            cand = [float(logits[c]) for c in cids]
            flip = int(int(np.argmax(cand)) != p["gold"])
            rows.append({"task": p["task"], "dose": p["dose"], "mode": mode,
                         "margin": round(lg - lc, 4), "flip": flip})
            print(f"  {p['task']:<12} n={p['dose']} margin={lg-lc:+.3f} flip={flip}", flush=True)
        del model
        torch.cuda.empty_cache()

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    base = {r["task"] + str(r["dose"]): r["flip"] for r in rows if r["mode"] == "bf16_ref"}
    for mode, _ in modes:
        sel = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            "n": len(sel),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "flip_changed_vs_bf16": int(sum(1 for r in sel if base.get(r["task"] + str(r["dose"])) != r["flip"])),
        }
    (out_dir / "summary.json").write_text(
        json.dumps({"model": args.model, "by_mode": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
