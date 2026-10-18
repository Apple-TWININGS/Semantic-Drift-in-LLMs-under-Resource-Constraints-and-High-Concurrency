"""E14 · 矛盾剂量下的临界点：带任务级 bootstrap 置信区间的"何时开始失效"。

E8 证明中性稀释不会翻转；真正会翻的是矛盾证据（E10）。本实验只做**分析**（不跑前向）：

对每个任务族，用 logistic 回归拟合

    P(flip) = σ(b0 + b_conflict · n_conflict)

估计 `P(flip)=0.5` 对应的矛盾条数（临界剂量），并用**任务级 bootstrap**
（重采样任务，而不是行）给出 95% 置信区间——同一任务的多个剂量点高度相关，
按行重采样会严重低估不确定性。

如果临界点落在观测范围之外（例如 > 4 条），就报告下界，而不是编一个外推数字。
"""

from __future__ import annotations

import json

import numpy as np

from common import results_path, say

from driftlab.harness import load_jsonl
from driftlab.stats import fit_logistic, predict_logistic


def critical_from_beta(beta: np.ndarray, target_p: float = 0.5) -> float:
    """beta = [intercept, b_conflict] → 解 n*。"""
    b0, b1 = float(beta[0]), float(beta[1])
    if abs(b1) < 1e-9:
        return float("inf")
    logit = np.log(target_p / (1 - target_p))
    return float((logit - b0) / b1)


def main() -> None:
    rows = load_jsonl(results_path("e10_interference", "rows.jsonl"))
    rows = [r for r in rows if r.get("factor") == "conflict_dose"]
    if not rows:
        say("没有 conflict_dose 数据，先跑 E10")
        return

    fams = sorted({r["family"] for r in rows})
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)

    def fit_tasks(task_ids: list[str]) -> np.ndarray:
        sel = [r for t in task_ids for r in by_task[t]]
        X = np.asarray([[float(r["n_conflict"])] for r in sel])
        y = [float(r["flip"]) for r in sel]
        return fit_logistic(X, y, names=["n_conflict"]).coef

    out: dict = {"n_rows": len(rows), "n_tasks": len(by_task), "families": {}}
    for fam in fams:
        tasks = sorted({r["task"] for r in rows if r["family"] == fam})
        if len(tasks) < 2:
            continue
        fam_rows = [r for r in rows if r["family"] == fam]
        n_flip = float(sum(r["flip"] for r in fam_rows))
        if n_flip == 0 or float(np.mean([r["n_conflict"] for r in fam_rows])) == 0:
            out["families"][fam] = {
                "n_tasks": len(tasks),
                "identified": False,
                "reason": "该族在矛盾剂量下从未翻转，临界点不可识别",
                "flip_rate_by_dose": {
                    str(k): round(
                        float(np.mean([r["flip"] for r in fam_rows if float(r["n_conflict"]) == k])), 3
                    )
                    for k in sorted({float(r["n_conflict"]) for r in fam_rows})
                },
            }
            say(f"  {fam:<12} 不可识别（0 次翻转）")
            continue
        beta = fit_tasks(tasks)
        if beta[1] <= 0:
            out["families"][fam] = {
                "n_tasks": len(tasks),
                "identified": False,
                "reason": "翻转率不随矛盾条数上升（系数<=0），临界点不可识别",
                "coef_conflict": round(float(beta[1]), 4),
            }
            say(f"  {fam:<12} 不可识别（系数 {beta[1]:+.3f}）")
            continue
        point = critical_from_beta(beta)
        rng = np.random.default_rng(7)
        boots = []
        for _ in range(300):
            sample = list(rng.choice(tasks, size=len(tasks), replace=True))
            try:
                boots.append(critical_from_beta(fit_tasks(sample)))
            except np.linalg.LinAlgError:
                continue
        boots_arr = np.asarray([b for b in boots if np.isfinite(b)])
        lo, hi = (
            np.percentile(boots_arr, [2.5, 97.5]).tolist()
            if boots_arr.size >= 20
            else [None, None]
        )
        obs_max = max(float(r["n_conflict"]) for r in rows if r["family"] == fam)
        out["families"][fam] = {
            "n_tasks": len(tasks),
            "coef_conflict": round(float(beta[1]), 4),
            "intercept": round(float(beta[0]), 4),
            "critical_n_conflict": round(point, 2) if np.isfinite(point) else None,
            "ci_low": round(lo, 2) if lo is not None else None,
            "ci_high": round(hi, 2) if hi is not None else None,
            "observed_max_n_conflict": obs_max,
            "in_range": bool(np.isfinite(point) and point <= obs_max),
            "flip_rate_by_dose": {
                str(k): round(
                    float(np.mean([r["flip"] for r in rows if r["family"] == fam and float(r["n_conflict"]) == k])),
                    3,
                )
                for k in sorted({float(r["n_conflict"]) for r in rows if r["family"] == fam})
            },
        }
        v = out["families"][fam]
        say(
            f"  {fam:<12} n*={v['critical_n_conflict']} "
            f"[{v['ci_low']}, {v['ci_high']}] 观测上限={obs_max} 是否在范围内={v['in_range']}"
        )

    path = results_path("threshold_ci", "summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    say("E14 完成 → " + str(path))


if __name__ == "__main__":
    main()
