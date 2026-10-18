"""E10 · 四类干扰：中性噪声 vs 相似干扰 vs 直接矛盾。

v1 只用了中性日志噪声，这能测"稀释"，但真实 RAG 最危险的是"看似相关、实则错误"的证据。
本实验固定 token 数量与格式，只改干扰的性质与证据排名：

| 条件 | 内容 |
|---|---|
| `none` | 只有正确证据 |
| `neutral` | 无关但语义自然的日志 |
| `similar` | 同主题（门禁/巡检/设备）但不给答案 |
| `contradictory` | 同主题且给出另一个值 |

每个条件再分三种证据排名（第 1 / 中间 / 最后）。
关键读数：`flip`（答案是否变）、`margin_drop`（正确-竞争者的 logit 差掉了多少）、
`attn_mass_evidence`（注意力有没有从证据上滑走）。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.taskgen import build_tasks
from runner2 import Condition, make_taskrefs, run_condition

FAMILIES = ("retrieval", "comparison", "multihop")
TYPES = ("none", "neutral", "similar", "contradictory")
N_DOCS = 5


def main() -> None:
    bundle = get_bundle()
    per_family = int(__import__("os").environ.get("DRIFTLAB_PER_FAMILY", "4"))
    out_dir = results_path("e10_interference")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=per_family) if t.family in FAMILIES]
    refs = make_taskrefs(bundle, tasks)
    ok = [r for r in refs if r.ref_stats["cand_acc"] > 0]
    say(f"任务 {len(tasks)}（参考答对 {len(ok)}）")

    rows: list[dict] = []
    for ref in ok:
        for t in TYPES:
            ranks = (0,) if t == "none" else (0, N_DOCS // 2, N_DOCS - 1)
            for rank in ranks:
                inter = InterferenceRecipe(
                    f"{t}_r{rank}", t, n_docs=1 if t == "none" else N_DOCS, evidence_rank=rank
                )
                cond = Condition(
                    f"{t}_r{rank}", "interference", t, interference=inter,
                    dose=0.0 if t == "none" else (N_DOCS - 1) / N_DOCS,
                    extra={"doc_type": t, "rank": rank, "n_conflict": 0},
                )
                rows.append(run_condition(bundle, ref, cond))
        # 矛盾证据剂量：0..4 条互相矛盾的记录（固定 k=5、证据排第 1）
        for n_conf in range(1, N_DOCS):
            inter = InterferenceRecipe(
                f"conflict{n_conf}", "contradictory", n_docs=N_DOCS,
                evidence_rank=0, n_conflict=n_conf,
            )
            cond = Condition(
                f"conflict{n_conf}", "conflict_dose", f"conflict{n_conf}",
                interference=inter, dose=float(n_conf),
                extra={"doc_type": "contradictory", "rank": 0, "n_conflict": n_conf},
            )
            rows.append(run_condition(bundle, ref, cond))
        say(f"  {ref.task.id:<16} 4 类 × 3 排名 + 矛盾剂量完成")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 翻转模型：矛盾剂量 + reference margin ----
    from driftlab.stats import cv_logistic, fit_logistic

    flip_rows = [r for r in rows if r["factor"] == "conflict_dose" or r["doc_type"] == "contradictory"]
    flip_model: dict = {}
    if flip_rows:
        fams = sorted({r["family"] for r in flip_rows})

        def design(sub, margin: bool) -> tuple:
            E = [float(r.get("n_conflict", 1)) for r in sub]
            cols = [E]
            names = ["n_conflict"]
            if margin:
                cols.append([r["margin_ref"] for r in sub])
                names.append("margin_ref")
                cols.append([e * r["margin_ref"] for e, r in zip(E, sub)])
                names.append("n_conflict_x_margin")
            for f in fams[1:]:
                cols.append([1.0 if r["family"] == f else 0.0 for r in sub])
                names.append(f"family={f}")
            return np.column_stack(cols), names

        y = [float(r["flip"]) for r in flip_rows]
        groups = [r["task"] for r in flip_rows]
        for name, kw in {"C1_dose": dict(margin=False), "C2_margin": dict(margin=True)}.items():
            X, nm = design(flip_rows, **kw)
            cv = cv_logistic(X, y, groups, name, k=5)
            fit = fit_logistic(X, y, names=nm)
            flip_model[name] = {"cv": cv.as_dict(), "fit": fit.as_dict(), "features": nm}
            say(
                f"  {name:<12} CV AUC={cv.auc_mean:.3f}±{cv.auc_std:.3f} "
                f"Brier={cv.brier_mean:.3f} 全样本AUC={fit.auc:.3f}"
            )
        # 每族：翻转率 vs 矛盾条数
        by_family: dict = {}
        for f in fams:
            sub = sorted([r for r in flip_rows if r["family"] == f], key=lambda r: r["n_conflict"])
            by_family[f] = [
                {
                    "n_conflict": int(r["n_conflict"]),
                    "flip": float(r["flip"]),
                    "correct": float(r["correct"]),
                    "margin_drop": float(r["margin_drop"]),
                }
                for r in sub
            ]
        flip_model["by_family"] = by_family

    summary: dict = {"n_rows": len(rows), "by_type": {}, "by_rank": {}, "by_type_family": {}, "flip_model": flip_model}
    for t in TYPES:
        sel = [r for r in rows if r["doc_type"] == t]
        if not sel:
            continue
        summary["by_type"][t] = {
            "n": len(sel),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
            "margin_drop": round(float(np.mean([r["margin_drop"] for r in sel])), 3),
            "ds_cand": round(float(np.mean([r["jsd_cand"] for r in sel])), 4),
            "attn_mass_evidence": round(
                float(np.mean([r.get("attn_mass_evidence", float("nan")) for r in sel])), 4
            ),
            "attn_mass_distractor": round(
                float(np.mean([r.get("attn_mass_distractor", float("nan")) for r in sel])), 4
            ),
        }
        for fam in FAMILIES:
            sub = [r for r in sel if r["family"] == fam]
            if sub:
                summary["by_type_family"].setdefault(t, {})[fam] = {
                    "flip_rate": round(float(np.mean([r["flip"] for r in sub])), 3),
                    "correct_rate": round(float(np.mean([r["correct"] for r in sub])), 3),
                }
    for rank in (0, N_DOCS // 2, N_DOCS - 1):
        sel = [r for r in rows if r["doc_type"] != "none" and int(r["evidence_rank"]) == rank]
        if sel:
            summary["by_rank"][f"rank{rank}"] = {
                "n": len(sel),
                "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
                "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
                "margin_drop": round(float(np.mean([r["margin_drop"] for r in sel])), 3),
            }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for t, v in summary["by_type"].items():
        say(
            f"  {t:<14} flip={v['flip_rate']:.2f} correct={v['correct_rate']:.2f} "
            f"margin_drop={v['margin_drop']:+.2f} attn_evidence={v['attn_mass_evidence']:.4f}"
        )
    say("E10 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
