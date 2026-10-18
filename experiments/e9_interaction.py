"""E9 · 交互效应：两个"单独不致命"的因素，一起上会不会翻车？

主实验已经证明三项线性可加公式不成立。这一版不再加线性项，而是直接检验**交互**：

    M1: P(flip) = σ(b0 + b1·E + b2·dose)
    M2: P(flip) = σ(b0 + b1·E + b2·dose + b3·E×dose)
    M3: P(flip) = σ(b0 + b1·E + b2·dose + b3·E×dose + b4·margin_ref + b5·margin_ref×dose)

其中 `E = kv_err_norm`（实测 KV 量化误差），`dose` = 上下文噪声剂量。
模型比较用**按任务分组**的交叉验证 AUC / Brier，而不是训练集 R²。

设计：KV 精度 {fp32, kv_int8, kv_int4} × 噪声剂量 {0, 6, 12} × 任务（5 族 × 3 实例）。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.injection.quant import RECIPES
from driftlab.stats import cv_logistic, fit_logistic
from driftlab.taskgen import build_tasks
from runner2 import Condition, make_taskrefs, run_condition

FAMILIES = ("retrieval", "comparison", "multihop", "instruction", "convert")
QUANTS = [("fp32", None), ("kv_int8", RECIPES["kv_int8_pertoken"]), ("kv_int4", RECIPES["kv_int4_pertoken"])]
DOSES = (0, 6, 12)


def _inter(dose: int) -> InterferenceRecipe | None:
    if dose == 0:
        return InterferenceRecipe("ref", "none", n_docs=1, evidence_rank=0)
    return InterferenceRecipe(f"n{dose}", "neutral", n_docs=dose + 1, evidence_rank=0)


def main() -> None:
    bundle = get_bundle()
    per_family = int(__import__("os").environ.get("DRIFTLAB_PER_FAMILY", "3"))
    out_dir = results_path("e9_interaction")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=per_family) if t.family in FAMILIES]
    refs = make_taskrefs(bundle, tasks)
    ok = [r for r in refs if r.ref_stats["cand_acc"] > 0]
    say(f"任务 {len(tasks)}（参考答对 {len(ok)}），网格 {len(QUANTS)}×{len(DOSES)}")

    rows: list[dict] = []
    for qname, recipe in QUANTS:
        for dose in DOSES:
            for ref in ok:
                cond = Condition(
                    f"{qname}_d{dose}",
                    "interaction",
                    f"{qname}_d{dose}",
                    quant=recipe,
                    interference=_inter(dose),
                    dose=float(dose),
                )
                rows.append(run_condition(bundle, ref, cond))
            sel = [r for r in rows if r["cond"] == f"{qname}_d{dose}"]
            say(
                f"  {qname:<8} dose={dose:<3} n={len(sel):<3} "
                f"flip={np.mean([r['flip'] for r in sel]):.2f} "
                f"correct={np.mean([r['correct'] for r in sel]):.2f} "
                f"DS_cand={np.mean([r['jsd_cand'] for r in sel]):.4f} "
                f"E={np.mean([r['kv_err_norm'] for r in sel]):.4f}"
            )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fams = sorted({r["family"] for r in rows})
    groups = [r["task"] for r in rows]
    y = [float(r["flip"]) for r in rows]

    def design(rows_sub, inter: bool, margin: bool) -> tuple[np.ndarray, list[str]]:
        E = [r["kv_err_norm"] for r in rows_sub]
        D = [r["dose"] for r in rows_sub]
        cols = [E, D]
        names = ["E", "dose"]
        if inter:
            cols.append([e * d for e, d in zip(E, D)])
            names.append("E_x_dose")
        if margin:
            cols.append([r["margin_ref"] for r in rows_sub])
            names.append("margin_ref")
        for f in fams[1:]:
            cols.append([1.0 if r["family"] == f else 0.0 for r in rows_sub])
            names.append(f"family={f}")
        return np.column_stack(cols), names

    out = {"n_rows": len(rows), "models": {}}
    for name, kw in {
        "M1_additive": dict(inter=False, margin=False),
        "M2_interaction": dict(inter=True, margin=False),
        "M3_margin_interaction": dict(inter=True, margin=True),
    }.items():
        X, nm = design(rows, **kw)
        cv = cv_logistic(X, y, groups, name, k=5)
        fit = fit_logistic(X, y, names=nm)
        out["models"][name] = {"cv": cv.as_dict(), "fit": fit.as_dict(), "features": nm}
        say(f"  {name:<22} CV AUC={cv.auc_mean:.3f}±{cv.auc_std:.3f} Brier={cv.brier_mean:.3f}")

    # 2×3 交互表：翻转率与准确率
    table = {}
    for qname, _ in QUANTS:
        table[qname] = {}
        for dose in DOSES:
            sel = [r for r in rows if r["cond"] == f"{qname}_d{dose}"]
            table[qname][str(dose)] = {
                "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
                "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
                "ds_cand": round(float(np.mean([r["jsd_cand"] for r in sel])), 4),
                "attn_jsd": round(float(np.mean([r["attn_jsd"] for r in sel])), 4),
            }
    out["grid"] = table

    (out_dir / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E9 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
