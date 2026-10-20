"""E39a · 模拟国产加速卡的 K 通道精度截断（论文 §8 的 H-acc，本地可证伪版）。

背景：昇腾 CUBE 单元只做 INT8/FP16 GEMM（见 `docs/昇腾_CANN_AscendC_技术文档.md`），
fp32 矩阵乘要么拆到向量单元、要么降精度。若部署管线把 `q·k` 的输入截到 fp16/int8，
误差恰好落在本文最敏感的 **K 通道**上——本实验在 CPU 上精确复现这一截断，估计效应量。

做法：monkey-patch Qwen2 的 `eager_attention_forward`，在 q/k/v 进入注意力前按模式量化：

- `ref`      不量化（fp32 基线）
- `k_fp16`   只把 key 截到 fp16
- `v_fp16`   只把 value 截到 fp16
- `qk_fp16`  query + key 截到 fp16（CUBE fp16 GEMM 的典型形态）
- `qk_int8`  query + key 按 per-tensor int8（W8A8 的典型形态）
- `all_fp16` q/k/v 全部 fp16

读同一批 retrieval 任务、同一批矛盾剂量（1–4），比较 margin 与翻转：与论文 §5.13 的
"margin 符号决定翻转"直接对接。
"""

from __future__ import annotations

import json
import sys
import pathlib

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_HERE.parent))

import transformers.models.qwen2.modeling_qwen2 as mq  # noqa: E402

from common import get_bundle, results_path, say  # noqa: E402
from driftlab.harness import observe  # noqa: E402
from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt, candidate_ids  # noqa: E402

MODES = ("ref", "k_fp16", "v_fp16", "qk_fp16", "qk_int8", "all_fp16",
         "qk_int8_bf16acc", "qk_fp16_bf16acc")
DOSES = (1, 2, 3, 4)
_MODE = "ref"


def _fp16(x: torch.Tensor) -> torch.Tensor:
    return x.half().float()


def _int8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


_orig = mq.eager_attention_forward


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    mode = _MODE
    if mode in ("k_fp16", "qk_fp16", "all_fp16"):
        key = _fp16(key)
    if mode in ("qk_fp16", "all_fp16"):
        query = _fp16(query)
    if mode in ("v_fp16", "all_fp16"):
        value = _fp16(value)
    if mode == "qk_int8":
        query, key = _int8(query), _int8(key)
    if mode in ("qk_int8_bf16acc", "qk_fp16_bf16acc"):
        if mode == "qk_int8_bf16acc":
            query, key = _int8(query), _int8(key)
        else:
            query, key = _fp16(query), _fp16(key)
        query, key, value = query.bfloat16(), key.bfloat16(), value.bfloat16()
        out, w = _orig(module, query, key, value, attention_mask,
                       scaling=scaling, dropout=dropout, **kwargs)
        return out.float(), w
    return _orig(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    global _MODE
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="")
    args = ap.parse_args()
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip()) or MODES
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e39a_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    rows: list[dict] = []
    say(f"retrieval 任务 {len(tasks)} 条 × 剂量 {len(DOSES)} × 模式 {len(modes)}")

    for task in tasks:
        cids = candidate_ids(tok, task)
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        ic = task.candidates.index(contra)
        for dose in DOSES:
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, spans = build_prompt(tok, task, inter)
            base = None
            for mode in modes:
                _MODE = mode
                obs, _ = observe(bundle, text, spans=spans, with_probe=False)
                lg = float(obs.logits[cids[task.gold]])
                lc = float(obs.logits[cids[ic]])
                cand = [float(obs.logits[c]) for c in cids]
                flip = int(int(np.argmax(cand)) != task.gold)
                if mode == "ref":
                    base = obs.logits
                    delta = 0.0
                else:
                    delta = float(torch.max(torch.abs(torch.tensor(obs.logits) -
                                                      torch.tensor(base))))
                rows.append({"task": task.id, "dose": dose, "mode": mode,
                             "margin": round(lg - lc, 4), "flip": flip,
                             "max_abs_dlogit": round(delta, 4)})
            say(f"  {task.id:<14} n={dose} " + " | ".join(
                f"{r['mode']}={r['margin']:+.2f}/{r['flip']}"
                for r in rows if r["task"] == task.id and r["dose"] == dose))

    _MODE = "ref"

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {}
    for mode in modes:
        sel = [r for r in rows if r["mode"] == mode]
        ref = [r for r in rows if r["mode"] == "ref"]
        pairs = list(zip(sel, ref))
        summary[mode] = {
            "n": len(sel),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "flip_changed_vs_ref": int(sum(1 for a, b in pairs if a["flip"] != b["flip"])),
            "margin_shift_vs_ref": round(float(np.mean([a["margin"] - b["margin"] for a, b in pairs])), 3),
            "max_abs_dlogit": round(float(np.max([r["max_abs_dlogit"] for r in sel])), 3),
        }
    by_dose: dict = {}
    for dose in DOSES:
        by_dose[str(dose)] = {
            m: round(float(np.mean([r["margin"] for r in rows
                                    if r["mode"] == m and r["dose"] == dose])), 3)
            for m in modes
        }

    out = {"model": "Qwen2.5-0.5B-Instruct", "by_mode": summary, "margin_by_dose": by_dose}
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    say(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
