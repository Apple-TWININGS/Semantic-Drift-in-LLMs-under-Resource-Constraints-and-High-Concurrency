"""E39d · 决胜实验：同一 bf16 模型放到 CPU 上跑，看 A800 的"小增量"是否只是 dtype 效应。

逻辑：
- CPU fp32 模型 → int8 增量 −0.875（E39a）
- A800 bf16 模型 → 增量 −0.450（E39c）
- 若 CPU bf16 模型 ≈ −0.45，说明差异来自 **bf16 权重/激活**，与 GPU kernel 无关；
- 若 CPU bf16 仍 ≈ −0.87，则 A800 的 GPU 路径确实更"宽容"，需继续查 kernel。

用法：python experiments/e39d_cpu_bf16.py --prompts results/e39a_precision/prompts.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))

import transformers.models.qwen2.modeling_qwen2 as mq  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

_MODE = "ref"


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


_ORIG = mq.eager_attention_forward


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if _MODE == "qk_int8":
        query, key = _int8(query), _int8(key)
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    global _MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()

    rows = []
    for mode in ("ref", "qk_int8"):
        _MODE = mode
        for p in prompts:
            enc = tok(p["text"], return_tensors="pt", truncation=True, max_length=1024)
            with torch.no_grad():
                logits = model(**enc).logits[0, -1].float()
            cids = [tok.encode(c, add_special_tokens=False)[0] for c in p["candidates"]]
            lg, lc = float(logits[cids[p["gold"]]]), float(logits[cids[p["contra_idx"]]])
            cand = [float(logits[c]) for c in cids]
            flip = int(int(np.argmax(cand)) != p["gold"])
            rows.append({"task": p["task"], "dose": p["dose"], "mode": mode,
                         "margin": round(lg - lc, 4), "flip": flip})
        print(mode, "done", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    base = {r["task"] + str(r["dose"]): r["flip"] for r in rows if r["mode"] == "ref"}
    summary = {}
    for mode in ("ref", "qk_int8"):
        sel = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            "n": len(sel),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "flip_changed_vs_ref": int(sum(1 for r in sel if base.get(r["task"] + str(r["dose"])) != r["flip"])),
        }
    (out.parent / "summary.json").write_text(
        json.dumps({"model": args.model, "device": "cpu", "dtype": "bf16", "by_mode": summary},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
