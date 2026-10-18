"""E1 · 数值精度创伤（因素 3 / 4 / 9 → x_2）

问题：把 Q/K 激活按 FP8 尾数舍入、或把权重压到 INT4，会不会**在注意力层面**就把
质量分配改掉，并最终让下一词分布偏移？偏移是否随精度下降单调增加？

读法：
- jsd 越大 = 分布越远离 fp32 基线；
- mass_needle / mass_instruction = 关键片段的注意力质量是否被"抖散"；
- weight_rel_err / act_rel_err = 实测相对扰动幅度，回归时直接用作 x_2。
"""

from __future__ import annotations

import json

from common import get_bundle, results_path, say

from driftlab import tasks as T
from driftlab.harness import Recorder, Reference, drift_row, observe, rows_to_csv
from driftlab.injection.context import ContextRecipe, prompt_with_spans
from driftlab.injection.quant import recipe_by_name
from driftlab.tasks import candidate_ids

TASK_IDS = ("fact_capital", "arith_mul", "needle_code")
RECIPE_ORDER = (
    "fp16",
    "bf16",
    "fp8_e4m3",
    "fp8_e5m2",
    "w_int8",
    "w_int4",
    "qk_int4",
    "vo_int4",
    "kv_int8",
    "kv_int4",
    "fp8_kv_int8",
    "w4a4",
)


def _f(row: dict, key: str) -> float:
    v = row.get(key)
    return float(v) if v not in (None, "") else float("nan")


def main() -> None:
    bundle = get_bundle()
    out_dir = results_path("e1_quant")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "rows.jsonl"
    jsonl.write_text("", encoding="utf-8")
    tasks = {t.id: t for t in T.all_tasks()}

    with Recorder(jsonl, meta={"model": bundle.info, "recipes": list(RECIPE_ORDER)}) as rec:
        for task_id in TASK_IDS:
            task = tasks[task_id]
            ctx = ContextRecipe("clean", needle=task.category == "needle")
            text, spans = prompt_with_spans(bundle.tokenizer, task, ctx)
            cids, _ = candidate_ids(bundle.tokenizer, task)

            ref_obs, _ = observe(bundle, text, spans=spans, with_probe=True)
            ref = Reference(obs=ref_obs, task_id=task.id, candidate_ids=cids, gold=task.gold)
            say(
                f"{task_id}: ref n_ctx={ref_obs.n_ctx} "
                f"entropy={_f(ref_obs.attn, 'entropy_mean'):.4f} "
                f"mass_needle={_f(ref_obs.attn, 'mass_needle'):.4f}"
            )

            for name in RECIPE_ORDER:
                obs, qstats = observe(bundle, text, spans=spans, recipe=recipe_by_name(name))
                row = drift_row(
                    ref,
                    obs,
                    factor="quant",
                    level=name,
                    extra={
                        "recipe": name,
                        "weight_rel_err": qstats.get("weight_rel_err", 0.0),
                        "act_rel_err": qstats.get("act_rel_err", 0.0),
                        "kv_rel_err": qstats.get("kv_rel_err", 0.0),
                        "w_qk_rel_err": qstats.get("w_qk_rel_err", 0.0),
                        "w_vo_rel_err": qstats.get("w_vo_rel_err", 0.0),
                        "n_noise_tokens": 0,
                        "repeat_turns": 0,
                        "penalty": 1.0,
                    },
                )
                rec.add(row)
                say(
                    f"  {task_id:>12} {name:>10} jsd={row['jsd']:.5f} "
                    f"flip={int(row['cand_top1_flip'])} dEnt={_f(row, 'd_entropy'):+.4f}"
                )

    rows = rec.rows
    rows_to_csv(rows, out_dir / "rows.csv")
    summary = {}
    for name in RECIPE_ORDER:
        sel = [r for r in rows if r["level"] == name]
        if not sel:
            continue
        summary[name] = {
            "jsd_mean": sum(r["jsd"] for r in sel) / len(sel),
            "jsd_max": max(r["jsd"] for r in sel),
            "flip_rate": sum(r["cand_top1_flip"] for r in sel) / len(sel),
            "d_entropy_mean": sum(_f(r, "d_entropy") for r in sel) / len(sel),
            "weight_rel_err": sel[0].get("weight_rel_err", 0.0),
            "act_rel_err": sel[0].get("act_rel_err", 0.0),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E1 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()



