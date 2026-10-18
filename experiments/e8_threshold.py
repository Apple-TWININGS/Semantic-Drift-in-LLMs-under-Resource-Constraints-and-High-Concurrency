"""E8 · 语义漂移的临界点：什么剂量下答案开始翻转？

v1 的 E2 只测了 0/2/4/8/16 几个粗剂量，结论"漂移是阈值式的"缺少剂量-反应曲线。
本实验做三件事：

1. **密集剂量扫描**：噪声文档数 0→20（步长 2），对 5 个任务族各 4 个实例；
2. **位置分离**：把正确证据放在第 1 / 中间 / 最后一名，检验"排名"与"剂量"是两个自变量；
3. **阈值模型**：用 logistic 回归预测翻转概率

       P(flip) = σ(b0 + b_dose·dose + b_margin·margin_ref + Σ family + b_int·dose×margin_ref)

   并用**按任务分组**的交叉验证比较四个模型：
   - M1: 只有 dose
   - M2: 只有 margin_ref
   - M3: dose + margin_ref
   - M4: + dose×margin_ref 交互

   如果 M2 的留出 AUC 接近 M3，说明"一个任务会不会翻"主要由 reference margin 决定，
   而不是由剂量决定——这就是"能否预测一个任务在什么条件下开始失效"的核心检验。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.stats import cv_logistic, fit_logistic, predict_logistic
from driftlab.taskgen import build_tasks
from runner2 import Condition, make_taskrefs, run_condition

FAMILIES = ("retrieval", "comparison", "multihop", "instruction", "convert")
DOSES = tuple(range(0, 21, 2))
POSITION_DOSES = (6, 12)


def _cond(dose: int, rank: int = 0, name: str | None = None) -> Condition:
    if dose == 0:
        inter = InterferenceRecipe("ref", "none", n_docs=1, evidence_rank=0)
        label = "dose0"
    else:
        inter = InterferenceRecipe(
            f"neutral{dose}_r{rank}", "neutral", n_docs=dose + 1, evidence_rank=rank
        )
        label = f"dose{dose}_r{rank}"
    return Condition(
        name or label,
        "dose",
        label,
        interference=inter,
        dose=float(dose),
        extra={"rank": rank},
    )


def build_design(tasks, per: int):
    rows_spec = []
    for t in tasks[:per]:
        for d in DOSES:
            rows_spec.append((t, _cond(d, 0)))
    return rows_spec


def main() -> None:
    import os as _os

    analyze_only = _os.environ.get("DRIFTLAB_ANALYZE_ONLY") == "1"
    bundle = get_bundle() if not analyze_only else None
    per_family = int(__import__("os").environ.get("DRIFTLAB_PER_FAMILY", "4"))
    out_dir = results_path("e8_threshold")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not analyze_only:
        (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks: list = []
    ok: list = []
    if not analyze_only:
        tasks = [t for t in build_tasks(per_family=per_family) if t.family in FAMILIES]
        refs = make_taskrefs(bundle, tasks)
        ok = [r for r in refs if r.ref_stats["cand_acc"] > 0]
        say(f"任务 {len(tasks)}（参考答对 {len(ok)}），剂量 {len(DOSES)} 档")
    else:
        say("analyze-only：跳过前向，只重算统计")

    rows: list[dict] = []
    for ref in ([] if analyze_only else ok):
        for d in DOSES:
            row = run_condition(bundle, ref, _cond(d, 0))
            rows.append(row)
        say(f"  {ref.task.id:<16} dose 曲线完成 n={len(DOSES)}")

    # 位置子实验：固定剂量、改变证据排名
    tps = [t for t in ok if t.task.family in ("retrieval", "multihop")][:6]
    for ref in ([] if analyze_only else tps):
        n = 6
        for d in POSITION_DOSES:
            for rank in (0, n // 2, n - 1):
                cond = Condition(
                    f"pos{d}_r{rank}",
                    "position",
                    f"rank{rank}",
                    interference=InterferenceRecipe(
                        f"pos{d}_r{rank}", "neutral", n_docs=n, evidence_rank=rank
                    ),
                    dose=float(d),
                    extra={"rank": rank},
                )
                rows.append(run_condition(bundle, ref, cond))
        say(f"  {ref.task.id:<16} 位置子实验完成")

    if analyze_only:
        from driftlab.harness import load_jsonl
        rows = load_jsonl(out_dir / "rows.jsonl")
    else:
        with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------------- 阈值模型 ----------------
    fams = sorted({r["family"] for r in rows})
    fam_idx = {f: i for i, f in enumerate(fams)}

    def design(rows_sub, with_inter: bool, with_margin: bool = True, with_dose: bool = True):
        cols = []
        names = []
        if with_dose:
            cols.append([r["dose"] for r in rows_sub])
            names.append("dose")
        if with_margin:
            cols.append([r["margin_ref"] for r in rows_sub])
            names.append("margin_ref")
        if with_inter and with_dose and with_margin:
            cols.append([r["dose"] * r["margin_ref"] for r in rows_sub])
            names.append("dose_x_margin")
        for f in fams[1:]:
            cols.append([1.0 if r["family"] == f else 0.0 for r in rows_sub])
            names.append(f"family={f}")
        return np.column_stack(cols), names

    groups = [r["task"] for r in rows]
    y = [float(r["flip"]) for r in rows]
    n_flip = float(sum(y))
    results: dict = {
        "n_rows": len(rows),
        "n_flips": int(n_flip),
        "flip_rate": round(n_flip / max(1, len(y)), 4),
        "families": fams,
        "doses": list(DOSES),
        "models": {},
        "note": "",
    }
    if n_flip / max(1, len(y)) < 0.10:
        # 中性噪声几乎不产生翻转：这是结论，不是故障。
        # 此时 logistic 会退化成"永远预测 0"，任何 AUC/临界剂量都不可信 —— 直接跳过。
        max_dose = max(DOSES)
        results["note"] = (
            f"中性干扰噪声在 0-{max_dose} 段范围内只引起 {int(n_flip)}/{len(y)} 次翻转，"
            "且没有单调的剂量-反应；阈值模型不可识别。结论：中性稀释是弱翻转驱动，"
            "真正的翻转来自矛盾证据（见 E10 的 conflict dose）。"
        )
        results["by_family"] = {
            f: {
                "n": sum(1 for r in rows if r["family"] == f),
                "flip_rate": round(
                    float(sum(r["flip"] for r in rows if r["family"] == f))
                    / max(1, sum(1 for r in rows if r["family"] == f)), 3),
                "flips_by_dose": {
                    str(d): int(sum(r["flip"] for r in rows if r["family"] == f and r["dose"] == d))
                    for d in DOSES
                },
            }
            for f in fams
        }
        results["position_effect"] = {
            str(rank): {
                "n": sum(1 for r in rows if r.get("rank") == rank),
                "flip_rate": round(
                    float(sum(r["flip"] for r in rows if r.get("rank") == rank))
                    / max(1, sum(1 for r in rows if r.get("rank") == rank)), 3),
            }
            for rank in sorted({int(r.get("rank", 0)) for r in rows})
        }
        say(f"  ⚠ 仅 {int(n_flip)}/{len(y)} 次翻转 → 跳过阈值模型（见 note）")
        rows_dump = results
        (out_dir / "summary.json").write_text(
            json.dumps(rows_dump, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return

    specs = {
        "M1_dose": dict(with_dose=True, with_margin=False, with_inter=False),
        "M2_margin": dict(with_dose=False, with_margin=True, with_inter=False),
        "M3_dose_margin": dict(with_dose=True, with_margin=True, with_inter=False),
        "M4_interaction": dict(with_dose=True, with_margin=True, with_inter=True),
    }
    for name, kw in specs.items():
        X, nm = design(rows, **kw)
        cv = cv_logistic(X, y, groups, name, k=5)
        fit = fit_logistic(X, y, names=nm)
        results["models"][name] = {
            "cv": cv.as_dict(),
            "fit": fit.as_dict(),
            "features": nm,
        }
        say(
            f"  {name:<16} CV AUC={cv.auc_mean:.3f}±{cv.auc_std:.3f} "
            f"Brier={cv.brier_mean:.3f}  全样本 AUC={fit.auc:.3f}"
        )

    # 临界剂量：以每族 margin_ref 中位数、M3 拟合系数反解 P(flip)=0.5
    full = results["models"]["M3_dose_margin"]["fit"]
    names = full["names"]
    coef = np.asarray(full["coef"], float)
    crit = {}
    for f in fams:
        sub = [r for r in rows if r["family"] == f]
        if not sub:
            continue
        m_med = float(np.median([r["margin_ref"] for r in sub]))
        fixed = {"margin_ref": m_med}
        for g in fams[1:]:
            fixed[f"family={g}"] = 1.0 if f == g else 0.0
        # 手工反解：b0 + b_dose·d + b_margin·m + Σ b_fam·x = 0
        b0 = coef[0]
        idx = {n: i for i, n in enumerate(names)}
        bd = coef[idx["dose"]]
        bm = coef[idx["margin_ref"]]
        acc = b0 + bm * m_med
        for g in fams[1:]:
            acc += coef[idx[f"family={g}"]] * (1.0 if f == g else 0.0)
        crit[f] = {
            "margin_ref_median": round(m_med, 3),
            "critical_dose_p50": round(float(-acc / bd), 2) if abs(bd) > 1e-9 else None,
        }
    results["critical_dose"] = crit
    say("  临界剂量（p=0.5，按族中位 margin）： " + ", ".join(
        f"{k}={v['critical_dose_p50']}" for k, v in crit.items()
    ))

    # 实际观测的首次翻转剂量
    observed = {}
    for f in fams:
        sub = sorted([r for r in rows if r["family"] == f and r["rank"] == 0], key=lambda r: r["dose"])
        flips = [r for r in sub if r["flip"] > 0]
        observed[f] = int(flips[0]["dose"]) if flips else None
    results["observed_first_flip_dose"] = observed
    results["observed_flip_rate"] = {
        f: round(float(np.mean([r["flip"] for r in rows if r["family"] == f])), 3) for f in fams
    }

    (out_dir / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E8 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
