"""E2 · 上下文淹没（因素 5 / 6 → x_3）

问题：往上下文里塞无关检索片段，指令与针的注意力质量会不会被按比例摊薄？
摊薄到什么程度，输出才真的跑偏？

对照组设计：
- reference = 只含针、无噪声（needle=True, n_noise_docs=0）；
- levels    = 逐步加入 2/4/8/12/16 段噪声，针的位置固定在中间（模拟检索排序中游）。
这样"针还在，但周围堆满了东西"，把"信息过载"与"信息缺失"分开。
"""

from __future__ import annotations

import json

from common import get_bundle, results_path, say

from driftlab import tasks as T
from driftlab.harness import Recorder, Reference, drift_row, observe, rows_to_csv
from driftlab.injection.context import ContextRecipe, prompt_with_spans
from driftlab.tasks import candidate_ids

TASK_IDS = ("needle_code", "needle_owner", "needle_temp", "fact_planet", "arith_add")
NOISE_LEVELS = (0, 2, 4, 8, 12, 16)


def _f(row: dict, key: str) -> float:
    v = row.get(key)
    return float(v) if v not in (None, "") else float("nan")


def main() -> None:
    bundle = get_bundle()
    out_dir = results_path("e2_context")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "rows.jsonl"
    jsonl.write_text("", encoding="utf-8")
    tasks = {t.id: t for t in T.all_tasks()}

    with Recorder(jsonl, meta={"model": bundle.info, "noise_levels": list(NOISE_LEVELS)}) as rec:
        for task_id in TASK_IDS:
            task = tasks[task_id]
            cids, _ = candidate_ids(bundle.tokenizer, task)

            is_needle = task.category == "needle"
            ref_ctx = ContextRecipe("needle_only", n_noise_docs=0, needle=is_needle, needle_position=0.5)
            ref_text, ref_spans = prompt_with_spans(bundle.tokenizer, task, ref_ctx)
            ref_obs, _ = observe(bundle, ref_text, spans=ref_spans, with_probe=True)
            ref = Reference(obs=ref_obs, task_id=task.id, candidate_ids=cids, gold=task.gold)
            say(
                f"{task_id}: ref n_ctx={ref_obs.n_ctx} "
                f"mass_needle={_f(ref_obs.attn, 'mass_needle'):.4f} "
                f"mass_instruction={_f(ref_obs.attn, 'mass_instruction'):.4f}"
            )

            for n in NOISE_LEVELS:
                if n == 0:
                    continue
                ctx = ContextRecipe(
                    f"noise{n}", n_noise_docs=n, needle=is_needle, needle_position=0.5
                )
                text, spans = prompt_with_spans(bundle.tokenizer, task, ctx)
                n_noise_tokens = sum(b - a for a, b in spans.get("noise", []))
                obs, _ = observe(bundle, text, spans=spans, with_probe=True)
                row = drift_row(
                    ref,
                    obs,
                    factor="context",
                    level=f"noise{n}",
                    extra={
                        "n_noise_docs": n,
                        "n_noise_tokens": n_noise_tokens,
                        "noise_frac": n_noise_tokens / max(1, obs.n_ctx),
                        "weight_rel_err": 0.0,
                        "act_rel_err": 0.0,
                        "repeat_turns": 0,
                        "penalty": 1.0,
                    },
                )
                rec.add(row)
                say(
                    f"  {task_id:>12} noise={n:>2} n_ctx={obs.n_ctx:>4} jsd={row['jsd']:.5f} "
                    f"flip={int(row['cand_top1_flip'])} "
                    f"mass_needle={_f(row, 'attn_mass_needle'):.4f} "
                    f"mass_instr={_f(row, 'attn_mass_instruction'):.4f}"
                )

    rows = rec.rows
    rows_to_csv(rows, out_dir / "rows.csv")
    summary = {}
    for n in NOISE_LEVELS:
        sel = [r for r in rows if r["level"] == f"noise{n}"]
        if not sel:
            continue
        summary[f"noise{n}"] = {
            "jsd_mean": sum(r["jsd"] for r in sel) / len(sel),
            "flip_rate": sum(r["cand_top1_flip"] for r in sel) / len(sel),
            "mass_needle_mean": sum(_f(r, "attn_mass_needle") for r in sel) / len(sel),
            "mass_instruction_mean": sum(_f(r, "attn_mass_instruction") for r in sel) / len(sel),
            "noise_frac_mean": sum(_f(r, "noise_frac") for r in sel) / len(sel),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E2 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()


