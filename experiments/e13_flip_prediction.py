"""E13 · 能否预测"什么时候翻"？——在已有 v2 数据上做留出任务验证。

用户问题 Q3：能否预测一个任务在什么条件下开始失效，并验证这种预测？

这里不跑新前向，而是把 E7（KV 精度）、E9（精度×剂量）、E10（干扰类型×剂量）的
行合并，用**按任务分组**的交叉验证比较四个翻转模型：

    M0: 常数（基准）
    M1: margin_ref
    M2: kv_err_norm + n_conflict（"创伤强度"）
    M3: margin_ref + kv_err_norm + n_conflict + dose（完整）

判据：M1 是否已经足够？加入创伤变量后留出 AUC 是否真的提升？
如果一个只有 margin 的模型就能预测，那"任务何时失效"就主要是一个**任务属性**问题，
而不是"创伤累积"问题——这会显著改变论文的叙事。
"""

from __future__ import annotations

import json

import numpy as np

from common import results_path, say

from driftlab.harness import load_jsonl
from driftlab.stats import cv_logistic, fit_logistic


def load_rows() -> list[dict]:
    rows: list[dict] = []
    for sub in ("e7_kv_mechanism", "e9_interaction", "e10_interference"):
        p = results_path(sub, "rows.jsonl")
        if p.exists():
            for r in load_jsonl(p):
                r["_src"] = sub
                rows.append(r)
    return rows


def main() -> None:
    rows = load_rows()
    keep = [r for r in rows if np.isfinite(r.get("margin_ref", np.nan))]
    say(f"可用行 {len(keep)}（来自 {len(rows)}）")

    def feat(subset: list[dict], kind: str) -> tuple[np.ndarray, list[str]]:
        if kind == "margin":
            cols = [[r["margin_ref"] for r in subset]]
            names = ["margin_ref"]
        elif kind == "trauma":
            cols = [
                [float(r.get("kv_err_norm", 0.0)) for r in subset],
                [float(r.get("n_conflict", 0) or 0) for r in subset],
            ]
            names = ["kv_err_norm", "n_conflict"]
        elif kind == "full":
            cols = [
                [r["margin_ref"] for r in subset],
                [float(r.get("kv_err_norm", 0.0)) for r in subset],
                [float(r.get("n_conflict", 0) or 0) for r in subset],
                [float(r.get("dose", 0.0)) for r in subset],
            ]
            names = ["margin_ref", "kv_err_norm", "n_conflict", "dose"]
        else:
            raise ValueError(kind)
        return np.column_stack(cols), names

    y = [float(r["flip"]) for r in keep]
    groups = [r["task"] for r in keep]
    out: dict = {"n_rows": len(keep), "flip_rate": round(float(np.mean(y)), 3), "models": {}}

    for name, kind in (("M1_margin", "margin"), ("M2_trauma", "trauma"), ("M3_full", "full")):
        X, nm = feat(keep, kind)
        cv = cv_logistic(X, y, groups, name, k=5)
        fit = fit_logistic(X, y, names=nm)
        out["models"][name] = {"cv": cv.as_dict(), "fit": fit.as_dict(), "features": nm}
        say(
            f"  {name:<12} 留出 AUC={cv.auc_mean:.3f}±{cv.auc_std:.3f} "
            f"Brier={cv.brier_mean:.3f}  全样本 AUC={fit.auc:.3f}"
        )

    # 按干扰类型给一个描述性表：翻转率 vs margin 分位
    by_type: dict = {}
    for t in sorted({r.get("doc_type", "quant") for r in keep}):
        sub = [r for r in keep if r.get("doc_type", "quant") == t]
        if not sub:
            continue
        by_type[t] = {
            "n": len(sub),
            "flip_rate": round(float(np.mean([r["flip"] for r in sub])), 3),
            "margin_ref_mean": round(float(np.mean([r["margin_ref"] for r in sub])), 2),
        }
    out["by_doc_type"] = by_type

    path = results_path("flip_prediction", "summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    say("E13 完成 → " + str(path))


if __name__ == "__main__":
    main()
