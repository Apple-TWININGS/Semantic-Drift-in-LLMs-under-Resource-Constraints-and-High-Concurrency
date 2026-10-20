"""E40 · 为什么 A800 上 int8 的伤害最小？——直接量化 q/k 的 int8 相对误差。

E39 三平台对照：CPU fp32（−0.875）≈ 昇腾 bf16（−0.664）> A800 bf16（−0.450）。
候选解释：不同平台/精度下 q、k 的**幅值分布**不同，导致 per-tensor int8 的相对误差不同；
相对误差小的平台，注意力打分被扰动得少，margin 掉得也少。

本脚本不改计算，只在前向时记录：
- 每层 q/k/v 的 max|x|、std(x)、int8 相对 L2 误差；
- 汇总均值，可直接跨平台比较。

用法：
    python experiments/e40_quant_error_probe.py --dtype fp32 --device cpu --out results/e40_quant_error/cpu.json
    python experiments/gpu/e40_quant_error_probe.py --dtype bf16 --device cuda --out /root/e40/a800.json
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

_STATS: list[dict] = []
_ORIG = mq.eager_attention_forward


def _int8_err(x: torch.Tensor) -> tuple[float, float, float]:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    xq = (x / scale).round().clamp(-127, 127) * scale
    rel = float((xq - x).norm() / x.norm().clamp_min(1e-8))
    return rel, float(x.abs().max()), float(x.float().std())


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    for name, t in (("q", query), ("k", key), ("v", value)):
        rel, amax, std = _int8_err(t)
        _STATS.append({"tensor": name, "rel_err": rel, "amax": amax, "std": std})
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager"
    ).to(args.device).eval()

    with torch.no_grad():
        for p in prompts:
            enc = tok(p["text"], return_tensors="pt", truncation=True, max_length=1024).to(args.device)
            model(**enc)

    out = {"model": args.model, "dtype": args.dtype, "device": args.device,
           "n_forwards": len(prompts), "n_layers_x_prompts": len(_STATS) // 3}
    for name in ("q", "k", "v"):
        sel = [s for s in _STATS if s["tensor"] == name]
        out[name] = {
            "rel_err_mean": round(float(np.mean([s["rel_err"] for s in sel])), 5),
            "rel_err_p90": round(float(np.percentile([s["rel_err"] for s in sel], 90)), 5),
            "amax_mean": round(float(np.mean([s["amax"] for s in sel])), 4),
            "std_mean": round(float(np.mean([s["std"] for s in sel])), 4),
        }
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
