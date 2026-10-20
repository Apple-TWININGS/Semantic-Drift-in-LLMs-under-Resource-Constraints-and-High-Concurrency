"""E41 · 定位 A800 差异：dump 每层 q/k/v（post-RoPE），供参考实现重算注意力。

用法（两平台各跑一次）：
    python experiments/e41_dump_qkv.py --dtype fp32 --device cpu --out results/e41_qkv/cpu.npz
    python experiments/gpu/e41_dump_qkv.py --dtype bf16 --device cuda --out /root/e41_a800.npz

输出 npz：
    q_l{layer}: [n_prompts, heads, T, d]（float32 存储）
    k_l{layer}: [n_prompts, kv_heads, T, d]
    v_l{layer}: 同上
    meta: JSON（模型、dtype、prompts、形状）
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

import transformers.models.qwen2.modeling_qwen2 as mq
from transformers import AutoModelForCausalLM, AutoTokenizer

_CAPTURE: dict = {}
_ORIG = mq.eager_attention_forward


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    idx = getattr(module, "layer_idx", len(_CAPTURE))
    _CAPTURE.setdefault(idx, []).append(
        (query.detach().float().cpu(), key.detach().float().cpu(), value.detach().float().cpu())
    )
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))[: args.n_prompts]

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager"
    ).to(args.device).eval()

    arrays = {}
    lengths = []
    meta = {"model": args.model, "dtype": args.dtype, "device": args.device, "n_prompts": len(prompts)}
    with torch.no_grad():
        for pi, p in enumerate(prompts):
            _CAPTURE.clear()
            enc = tok(p["text"], return_tensors="pt", truncation=True, max_length=1024).to(args.device)
            model(**enc)
            for layer, entries in _CAPTURE.items():
                q, k, v = entries[0]
                arrays.setdefault(f"q_l{layer}", []).append(q[0])
                arrays.setdefault(f"k_l{layer}", []).append(k[0])
                arrays.setdefault(f"v_l{layer}", []).append(v[0])
            lengths.append(int(_CAPTURE[max(_CAPTURE)][0][0].shape[-2]))
            print(f"prompt {pi} captured {len(_CAPTURE)} layers", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 各 prompt 长度不同：右补零到 T_max，另存真实长度
    T_max = max(x.shape[-2] for lst in arrays.values() for x in lst)
    padded = {}
    for k, lst in arrays.items():
        rows = []
        for x in lst:
            T = x.shape[-2]
            if T < T_max:
                x = torch.nn.functional.pad(x, (0, 0, 0, T_max - T))
            rows.append(x)
        padded[k] = torch.stack(rows).numpy().astype("float32")
    meta["lengths"] = lengths
    meta["T_max"] = int(T_max)
    np.savez_compressed(out, **padded, meta=np.array(json.dumps(meta)))
    print("saved", out, "| layers:", len([k for k in arrays if k.startswith("q_")]))


if __name__ == "__main__":
    main()
