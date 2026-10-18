"""E5 · 注意力熵定律（因素 4）

Transformer 是"近视眼 + 多动症"：没有海马体，只有窗口内自注意力。
若这条直觉成立，随上下文增长，**生成位置的注意力熵应当单调上升**，而最大注意力质量
应当下降——模型越来越"找不到重点"。

这里把语义内容固定（同一问题、同一针、同一批填充段），只改长度，
因此熵的变化不能归因于"内容变难"，只能归因于位置与长度本身。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.harness import Recorder, Reference, drift_row, observe, rows_to_csv
from driftlab import tasks as T
from driftlab.injection.context import ContextRecipe, prompt_with_spans
from driftlab.tasks import candidate_ids

TASK_IDS = ("needle_code", "needle_temp", "fact_planet")
LENGTH_LEVELS = (0, 2, 4, 8, 16, 24)


def _f(d: dict, key: str) -> float:
    v = d.get(key)
    return float(v) if v not in (None, "") else float("nan")


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e5_length")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "rows.jsonl"
    jsonl.write_text("", encoding="utf-8")
    tasks = {t.id: t for t in T.all_tasks()}

    with Recorder(jsonl, meta={"model": bundle.info, "levels": list(LENGTH_LEVELS)}) as rec:
        for task_id in TASK_IDS:
            task = tasks[task_id]
            cids, _ = candidate_ids(tok, task)
            ref_ctx = ContextRecipe("shortest", n_noise_docs=0, needle=True, needle_position=0.5)
            ref_text, ref_spans = prompt_with_spans(tok, task, ref_ctx)
            ref_obs, _ = observe(bundle, ref_text, spans=ref_spans, with_probe=True)
            ref = Reference(obs=ref_obs, task_id=task.id, candidate_ids=cids, gold=task.gold)
            say(f"{task_id}: shortest n_ctx={ref_obs.n_ctx} "
                f"query_entropy={_f(ref_obs.attn, 'query_entropy'):.3f}")

            for n in LENGTH_LEVELS:
                if n == 0:
                    continue
                ctx = ContextRecipe(f"len{n}", n_noise_docs=n, needle=True, needle_position=0.5)
                text, spans = prompt_with_spans(tok, task, ctx)
                n_noise_tokens = sum(b - a for a, b in spans.get("noise", []))
                obs, _ = observe(bundle, text, spans=spans, with_probe=True)
                row = drift_row(
                    ref,
                    obs,
                    factor="length",
                    level=f"len{n}",
                    extra={
                        "n_noise_docs": n,
                        "n_noise_tokens": n_noise_tokens,
                        "noise_frac": n_noise_tokens / max(1, obs.n_ctx),
                        "repeat_turns": 0,
                        "penalty": 1.0,
                        "weight_rel_err": 0.0,
                        "act_rel_err": 0.0,
                    },
                )
                # 用"生成位置的熵"作为注意力熵定律的因变量
                row["q_entropy"] = _f(obs.attn, "query_entropy")
                row["q_max_mass"] = _f(obs.attn, "query_max_mass")
                rec.add(row)
                say(
                    f"  {task_id:>12} n={n:>2} n_ctx={obs.n_ctx:>4} "
                    f"qEnt={row['q_entropy']:.3f} qMaxMass={row['q_max_mass']:.3f} jsd={row['jsd']:.5f}"
                )

    rows = rec.rows
    rows_to_csv(rows, out_dir / "rows.csv")
    # 拟合 entropy ~ a + b·ln(n_ctx)
    from driftlab.fit import ols

    x = np.log([r["n_ctx"] for r in rows]).reshape(-1, 1)
    y = np.asarray([r["q_entropy"] for r in rows], dtype=np.float64)
    beta, se, r2, adj = ols(x, y)
    summary = {
        "entropy_vs_log_len": {
            "intercept": float(beta[0]),
            "slope": float(beta[1]),
            "slope_se": float(se[1]),
            "r2": float(r2),
            "adj_r2": float(adj),
            "n": len(rows),
        },
        "points": [
            {
                "task": r["task"],
                "n_ctx": r["n_ctx"],
                "q_entropy": r["q_entropy"],
                "q_max_mass": r["q_max_mass"],
                "jsd": r["jsd"],
            }
            for r in rows
        ],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E5 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()

