"""E39c-1.5B · 在 transformers 5.x + A800 上跑精度截断（规模检验）。

与 4.46 版（45932 盒子）的区别：5.x 的 Qwen2 用 ALL_ATTENTION_FUNCTIONS +
`eager_attention_forward`，所以 patch 后者即可（与本地 5.5.3 同构）。

模式：bf16_ref / bf16_k_fp16 / bf16_qk_int8 / bf16_v_int8。
输入：prompts.json（24 条 = 6 任务 × 4 剂量）。
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

import transformers.models.qwen2.modeling_qwen2 as mq
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODE = "bf16_ref"
_ORIG = mq.eager_attention_forward


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    mode = _MODE
    if mode == "bf16_k_fp16":
        key = key.half().to(key.dtype)
    elif mode == "bf16_qk_int8":
        query, key = _int8(query), _int8(key)
    elif mode == "bf16_v_int8":
        value = _int8(value)
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    global _MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16")
    args = ap.parse_args()

    model_path = args.model
    p = pathlib.Path(model_path)
    if p.is_dir() and (p / "snapshots").is_dir():
        model_path = str(next((p / "snapshots").iterdir()))
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    tok = AutoTokenizer.from_pretrained(model_path)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, attn_implementation="eager"
    ).to("cuda").eval()

    modes = ["bf16_ref", "bf16_k_fp16", "bf16_qk_int8", "bf16_v_int8"]
    rows = []
    for mode in modes:
        _MODE = mode
        print(f"== {mode}", flush=True)
        for item in prompts:
            enc = tok(item["text"], return_tensors="pt", truncation=True, max_length=1024).to("cuda")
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
        json.dumps({"model": model_path, "by_mode": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
