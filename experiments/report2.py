"""v2 图表：只从 results/ 读数据重绘，不重新跑模型。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import results_path, say

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

C_A = "#2a9d8f"
C_B = "#e76f51"
C_C = "#8e44ad"
C_D = "#457b9d"


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(fig, name: str) -> None:
    out = results_path("figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)
    say(f"figure → {out / name}")


def fig_channels() -> None:
    summ = _json(results_path("e7_kv_mechanism", "summary.json"))
    per = summ.get("per_config") or []
    if not per:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    names = [p["config"] for p in per]
    vals = [p.get("ds_mean", p["ds_cand_mean"]) for p in per]
    errs = [
        [v - p.get("ds_ci_low", p["ds_cand_mean"]) for v, p in zip(vals, per)],
        [p.get("ds_ci_high", p["ds_cand_mean"]) - v for v, p in zip(vals, per)],
    ]
    colors = [C_B if "k_int4" == n else (C_D if "v_int4" == n else C_A) for n in names]
    ax.barh(names, vals, xerr=errs, color=colors)
    ax.set_xlabel("DS（全词表 JSD，95% bootstrap CI）")
    ax.set_title("E7 KV 量化：只改 K vs 只改 V")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    err = [p["err_norm"] for p in per]
    coh = [p["coherence"] for p in per]
    sc = ax.scatter(err, coh, c=vals, cmap="magma", s=90, edgecolor="k")
    for p, e, c in zip(per, err, coh):
        ax.annotate(p["config"], (e, c), fontsize=7, xytext=(4, 3), textcoords="offset points")
    plt.colorbar(sc, ax=ax, label="DS")
    ax.set_xlabel("误差幅度 ‖Δ‖/‖·‖")
    ax.set_ylabel("跨位置相干性")
    ax.set_title("幅度 vs 相干性：谁预测漂移？")
    ax.grid(alpha=0.3)
    _save(fig, "fig7_channels.png")


def fig_dose_response() -> None:
    rows = _jsonl(results_path("e8_threshold", "rows.jsonl"))
    if not rows:
        return
    fams = sorted({r["family"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    ax = axes[0]
    for f in fams:
        sub = sorted([r for r in rows if r["family"] == f and r["rank"] == 0], key=lambda r: r["dose"])
        by_dose = {}
        for r in sub:
            by_dose.setdefault(r["dose"], []).append(r["flip"])
        xs = sorted(by_dose)
        ys = [float(np.mean(by_dose[x])) for x in xs]
        ax.plot(xs, ys, "o-", label=f)
    ax.set_xlabel("干扰文档数（剂量）")
    ax.set_ylabel("答案翻转率")
    ax.set_title("E8 剂量-反应：不同任务族的临界点不同")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    sub = [r for r in rows if r["rank"] == 0]
    ax.scatter(
        [r["margin_ref"] for r in sub],
        [r["dose"] for r in sub],
        c=[r["flip"] for r in sub],
        cmap="coolwarm",
        vmin=0,
        vmax=1,
        s=28,
        alpha=0.8,
    )
    ax.set_xlabel("reference margin（正确-竞争者 logit 差）")
    ax.set_ylabel("噪声剂量")
    ax.set_title("翻转发生在哪：margin × 剂量（红=翻转）")
    ax.grid(alpha=0.3)
    _save(fig, "fig8_dose_response.png")


def fig_interaction() -> None:
    summ = _json(results_path("e9_interaction", "summary.json"))
    grid = summ.get("grid") or {}
    if not grid:
        return
    configs = list(grid)
    doses = sorted({int(d) for g in grid.values() for d in g})
    mat = np.array([[grid[c][str(d)]["flip_rate"] for d in doses] for c in configs])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    im = ax.imshow(mat, cmap="magma", vmin=0, vmax=max(0.05, float(mat.max())), aspect="auto")
    ax.set_xticks(range(len(doses)), [str(d) for d in doses])
    ax.set_yticks(range(len(configs)), configs)
    ax.set_xlabel("噪声剂量")
    ax.set_title("E9 交互：翻转率 (KV 精度 × 噪声剂量)")
    plt.colorbar(im, ax=ax, label="flip rate")

    ax = axes[1]
    models = summ.get("models") or {}
    names = list(models)
    amps = [models[m]["cv"]["auc_mean"] for m in names]
    errs = [models[m]["cv"]["auc_std"] for m in names]
    ax.barh(names, amps, xerr=errs, color=[C_D, C_A, C_B][: len(names)])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("留出任务 AUC（5 折，按任务分组）")
    ax.set_title("E9 模型比较：交互项有没有用")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "fig9_interaction.png")


def fig_interference() -> None:
    summ = _json(results_path("e10_interference", "summary.json"))
    by_type = summ.get("by_type") or {}
    if not by_type:
        return
    types = list(by_type)
    x = np.arange(len(types))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    w = 0.38
    ax.bar(x - w / 2, [by_type[t]["flip_rate"] for t in types], w, label="答案翻转率", color=C_B)
    ax.bar(x + w / 2, [1 - by_type[t]["correct_rate"] for t in types], w, label="错误率", color=C_D)
    top = max(max(by_type[t]["flip_rate"], 1 - by_type[t]["correct_rate"]) for t in types)
    ax.set_ylim(0, top * 1.35 + 0.02)
    for i, t in enumerate(types):
        ax.text(
            i,
            max(by_type[t]["flip_rate"], 1 - by_type[t]["correct_rate"]) + top * 0.06,
            f"Δmargin {by_type[t]['margin_drop']:+.1f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(x, types)
    ax.set_ylabel("比例")
    ax.set_title("E10 四类干扰：中性噪声 vs 相似干扰 vs 直接矛盾")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "fig10_interference.png")


def fig_pareto() -> None:
    summ = _json(results_path("e12_pareto", "summary.json"))
    pts = summ.get("points") or []
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for p in pts:
        ax.scatter(p["cost"], p["accuracy"], c=C_D, s=70, alpha=0.85)
        ax.annotate(p["config"], (p["cost"], p["accuracy"]), fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    front = summ.get("pareto_frontier") or []
    if front:
        ax.plot([p["cost"] for p in front], [p["accuracy"] for p in front], "--",
                c=C_B, marker="o", label="Pareto 前沿（DS≤0.20）")
        ax.legend(fontsize=8)
    ax.set_xlabel("成本（KV 字节 × n_ctx + 检索 token）")
    ax.set_ylabel("答案准确率")
    ax.set_title("E12 部署优化：更便宜不一定更差")
    ax.grid(alpha=0.3)
    _save(fig, "fig12_pareto.png")


def fig_crossmodel() -> None:
    summ = _json(results_path("crossmodel", "summary.json"))
    models = summ.get("models") or {}
    usable = {k: v for k, v in models.items() if "channels" in v}
    if not usable:
        return
    labels = list(usable)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    w = 0.26
    for i, (chan, color) in enumerate((("k_int4", C_B), ("v_int4", C_D), ("kv_int4", C_C))):
        ax.bar(
            x + (i - 1) * w,
            [usable[m]["channels"][chan]["ds_cand"] for m in labels],
            w,
            label=chan,
            color=color,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("DS（候选内 JSD）")
    ax.set_title("跨模型复现：K 通道主导是否成立")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "fig13_crossmodel.png")


def main() -> None:
    fig_channels()
    fig_dose_response()
    fig_interaction()
    fig_interference()
    fig_pareto()
    fig_crossmodel()


if __name__ == "__main__":
    main()
