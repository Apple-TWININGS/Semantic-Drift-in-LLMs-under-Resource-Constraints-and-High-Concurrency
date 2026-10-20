"""E39b · 昇腾 910B（torch_npu）上确认：int8 attention 是否同样是红线。

与 E39c（A800）同构：同一份 prompts.json（24 条 = 6 任务 × 4 剂量），
同一组模式：bf16_ref / bf16_k_fp16 / bf16_qk_int8 / bf16_v_int8。

兼容两种 transformers：
- 5.x：Qwen2 走 ALL_ATTENTION_FUNCTIONS + `eager_attention_forward` → patch 后者；
- 4.4x：eager 内联在 `Qwen2Attention.forward` → 直接替换 forward。

用法（昇腾 Notebook 终端）：
    python e39b_ascend.py --prompts prompts.json --out ./e39b --model <本地或 HF id>
先确认环境：
    npu-smi info
    python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available())"
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch

import transformers.models.qwen2.modeling_qwen2 as mq
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODE = "bf16_ref"


def _device() -> torch.device:
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return torch.device("npu:0")
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def _apply(q, k, v):
    mode = _MODE
    if mode == "bf16_k_fp16":
        k = k.half().to(k.dtype)
    elif mode == "bf16_qk_int8":
        q, k = _int8(q), _int8(k)
    elif mode == "bf16_v_int8":
        v = _int8(v)
    return q, k, v


# ---- transformers 5.x 路径 ----
if hasattr(mq, "eager_attention_forward"):
    _ORIG = mq.eager_attention_forward

    def _patched5(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        query, key, value = _apply(query, key, value)
        return _ORIG(module, query, key, value, attention_mask,
                     scaling=scaling, dropout=dropout, **kwargs)

    mq.eager_attention_forward = _patched5
    _PATH = "5.x"
else:  # ---- transformers 4.4x 路径 ----
    def _forward4(self, hidden_states, attention_mask=None, position_ids=None,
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
        q, k, v = _apply(q, k, v)
        w = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, : k.shape[-2]]
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        return self.o_proj(out), (w if output_attentions else None), past_key_value

    mq.Qwen2Attention.forward = _forward4
    _PATH = "4.4x"


def main() -> None:
    global _MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = _device()
    print(f"device={dev} | transformers patch path={_PATH}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(dev).eval()

    modes = ["bf16_ref", "bf16_k_fp16", "bf16_qk_int8", "bf16_v_int8"]
    rows = []
    for mode in modes:
        _MODE = mode
        print(f"== {mode}", flush=True)
        for item in prompts:
            enc = tok(item["text"], return_tensors="pt", truncation=True, max_length=1024).to(dev)
            with torch.no_grad():
                logits = model(**enc).logits[0, -1].float().cpu()
            cids = [tok.encode(c, add_special_tokens=False)[0] for c in item["candidates"]]
            lg = float(logits[cids[item["gold"]]])
            lc = float(logits[cids[item["contra_idx"]]])
            cand = [float(logits[c]) for c in cids]
            flip = int(int(np.argmax(cand)) != item["gold"])
            rows.append({"task": item["task"], "dose": item["dose"], "mode": mode,
                         "margin": round(lg - lc, 4), "flip": flip})
            print(f"  {item['task']:<12} n={item['dose']} margin={lg-lc:+.3f} flip={flip}", flush=True)

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    base = {r["task"] + str(r["dose"]): r["flip"] for r in rows if r["mode"] == "bf16_ref"}
    summary = {}
    for mode in modes:
        sel = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            "n": len(sel),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "flip_changed_vs_bf16": int(sum(1 for r in sel if base.get(r["task"] + str(r["dose"])) != r["flip"])),
        }
    (out_dir / "summary.json").write_text(
        json.dumps({"model": args.model, "device": str(dev), "patch": _PATH, "by_mode": summary},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
