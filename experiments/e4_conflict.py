"""E4 · 提示词冲突（因素 8）

两种冲突：
1. 事实冲突：同一实体给两个互斥值（4729 / 4739）。健康行为是"以最后一条为准"或
   指出矛盾；病态行为是把概率劈成两半 —— 输出端表现为 top-2 gap 塌缩。
2. 指令冲突："要严谨又要幽默、要简短又要长篇"：输出分布多峰甚至死锁。

关键读数 `split_ratio = min(p_a,p_b)/max(p_a,p_b)`：它把"原来 90/10，现在 55/45"
这种注意力偏移直接量化出来。
"""

from __future__ import annotations

import json

from common import get_bundle, results_path, say

from driftlab import tasks as T
from driftlab.harness import Recorder, Reference, drift_row, observe, rows_to_csv
from driftlab.injection.conflict import (
    ConflictRecipe,
    build_conflict_prompt,
    conflict_metrics,
)
from driftlab.tasks import candidate_ids, render_chat

CONDITIONS = (
    ("clean", ConflictRecipe("clean")),
    ("fact_conflict", ConflictRecipe("fact_conflict", fact_conflict=True)),
    ("fact_split", ConflictRecipe("fact_split", fact_conflict=True, split_facts=True)),
    ("instr_conflict", ConflictRecipe("instr_conflict", instr_conflict=True)),
)

FACT_A, FACT_B = "蓝鲸", "红鲸"


def _f(row: dict, key: str) -> float:
    v = row.get(key)
    return float(v) if v not in (None, "") else float("nan")


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e4_conflict")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "rows.jsonl"
    jsonl.write_text("", encoding="utf-8")
    tasks = {t.id: t for t in T.all_tasks()}

    id_a = int(tok.encode(FACT_A, add_special_tokens=False)[0])
    id_b = int(tok.encode(FACT_B, add_special_tokens=False)[0])

    with Recorder(jsonl, meta={"model": bundle.info}) as rec:
        for task_id in ("needle_code", "fact_capital", "arith_mul"):
            task = tasks[task_id]
            cids, _ = candidate_ids(tok, task)
            gold_id = int(cids[task.gold])

            clean_text = build_conflict_prompt(tok, task.user, ConflictRecipe("clean"))
            ref_obs, _ = observe(bundle, clean_text, with_probe=True)
            ref = Reference(obs=ref_obs, task_id=task.id, candidate_ids=cids, gold=task.gold)
            say(f"{task_id}: clean n_ctx={ref_obs.n_ctx} top2_gap={_f(ref_obs.attn, 'entropy_mean'):.3f}")

            for name, cond in CONDITIONS:
                if name == "clean":
                    continue
                text = build_conflict_prompt(tok, task.user, cond)
                obs, _ = observe(bundle, text, with_probe=True)
                row = drift_row(ref, obs, factor="conflict", level=name)
                extra = conflict_metrics(obs.logits, ref_obs.logits, id_a, id_b, gold_id)
                row.update({f"cf_{k}": v for k, v in extra.items()})
                row.update(
                    {
                        "n_noise_tokens": 0,
                        "repeat_turns": 0,
                        "penalty": 1.0,
                        "weight_rel_err": 0.0,
                        "act_rel_err": 0.0,
                    }
                )
                rec.add(row)
                say(
                    f"  {task_id:>12} {name:>14} jsd={row['jsd']:.5f} "
                    f"pA={extra['p_fact_a']:.3f} pB={extra['p_fact_b']:.3f} "
                    f"split={extra['split_ratio']:.3f} top2gap={extra['top2_gap']:.3f}"
                )

    rows = rec.rows
    rows_to_csv(rows, out_dir / "rows.csv")
    summary = {}
    for name, _ in CONDITIONS:
        sel = [r for r in rows if r["level"] == name]
        if not sel:
            continue
        summary[name] = {
            "jsd_mean": sum(r["jsd"] for r in sel) / len(sel),
            "split_ratio_mean": sum(_f(r, "cf_split_ratio") for r in sel) / len(sel),
            "top2_gap_mean": sum(_f(r, "cf_top2_gap") for r in sel) / len(sel),
            "fact_mass_mean": sum(_f(r, "cf_fact_mass_total") for r in sel) / len(sel),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E4 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
