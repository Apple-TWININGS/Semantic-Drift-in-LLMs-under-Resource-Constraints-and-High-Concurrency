"""把实验数据画成图。

原则：图只从 results/ 下的 JSONL/JSON 里读，不重新跑模型——任何一张图都能在
不加载模型的情况下复现。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import REPO_ROOT, results_path, say

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

C_OK = "#2a9d8f"
C_WARN = "#e76f51"
C_BAD = "#8e44ad"
C_NEUTRAL = "#457b9d"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save(fig, name: str) -> str:
    out = results_path("figures")
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    say(f"figure → {p}")
    return str(p)


# --------------------------------------------------------------------------- #
def fig_precision() -> None:
    """E1：不同精度下的漂移量。"""
    summ = _load_json(results_path("e1_quant", "summary.json"))
    if not summ:
        return
    names = list(summ)
    jsd = [summ[n]["jsd_mean"] for n in names]
    flips = [summ[n]["flip_rate"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    colors = [C_OK if j < 0.02 else (C_NEUTRAL if j < 0.1 else C_WARN) for j in jsd]
    ax.barh(names, jsd, color=colors)
    ax.set_xlabel("语义漂移 DS（JSD, nats）")
    ax.set_title("E1 数值精度创伤：下一词分布偏离 fp32 的程度")
    ax.axvline(np.mean(jsd), ls="--", c="gray", lw=0.8)
    for i, (j, f) in enumerate(zip(jsd, flips)):
        ax.text(j, i, f" {j:.3f} · 翻转率 {f:.0%}", va="center", fontsize=8)

    ax = axes[1]
    ax.scatter(jsd, [summ[n]["d_entropy_mean"] for n in names], c=colors, s=60)
    for n, j, e in zip(names, jsd, [summ[n]["d_entropy_mean"] for n in names]):
        ax.annotate(n, (j, e), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("DS（JSD）")
    ax.set_ylabel("Δ 注意力熵（nats）")
    ax.set_title("漂移与注意力熵变化")
    _save(fig, "fig1_precision.png")


def fig_context() -> None:
    """E2：噪声越多，针与指令的注意力质量越薄。"""
    rows = _load_jsonl(results_path("e2_context", "rows.jsonl"))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task, rs in by_task.items():
        rs = sorted(rs, key=lambda r: r["n_noise_docs"])
        ax.plot(
            [r["n_noise_docs"] for r in rs],
            [r["jsd"] for r in rs],
            marker="o",
            label=task,
        )
    ax.set_xlabel("RAG 噪声段落数 |D_rag|")
    ax.set_ylabel("DS（JSD, nats）")
    ax.set_title("E2 上下文淹没：噪声越多，输出越偏")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for task, rs in by_task.items():
        rs = sorted(rs, key=lambda r: r["n_noise_docs"])
        ax.plot(
            [r["n_noise_docs"] for r in rs],
            [float(r.get("attn_mass_needle", np.nan)) for r in rs],
            marker="s",
            label=f"{task}/针",
        )
        ax.plot(
            [r["n_noise_docs"] for r in rs],
            [float(r.get("attn_mass_instruction", np.nan)) for r in rs],
            marker="^",
            ls="--",
            label=f"{task}/指令",
        )
    ax.set_xlabel("RAG 噪声段落数 |D_rag|")
    ax.set_ylabel("注意力质量（全部层/头平均）")
    ax.set_title("注意力质量被摊薄（平均池化后稀释不明显）")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, "fig2_context.png")


def fig_penalty() -> None:
    """E3：重复追问 / 重复惩罚。"""
    rows = _load_jsonl(results_path("e3_repetition", "rows.jsonl"))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    rep = [r for r in rows if r["factor"] == "repeat"]
    by_task: dict[str, list[dict]] = {}
    for r in rep:
        by_task.setdefault(r["task"], []).append(r)
    for task, rs in by_task.items():
        rs = sorted(rs, key=lambda r: int(r["repeat_turns"]))
        ax.plot([int(r["repeat_turns"]) for r in rs], [r["jsd"] for r in rs], marker="o", label=task)
    ax.set_xlabel("同一问题被问了几遍")
    ax.set_ylabel("DS（相对第 1 轮，JSD）")
    ax.set_title("E3a 重复追问：答案没变，分布却在漂")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    pen = [r for r in rows if r["factor"] == "penalty"]
    if pen:
        ax2 = ax.twinx()
        ax.plot([r["penalty"] for r in pen], [r["jsd"] for r in pen], "o-", c=C_WARN, label="DS")
        ax2.plot(
            [r["penalty"] for r in pen],
            [float(r.get("target_logit_shift", np.nan)) for r in pen],
            "s--",
            c=C_NEUTRAL,
            label="标准答案 logit 位移",
        )
        ax.set_xlabel("repetition_penalty θ")
        ax.set_ylabel("DS（JSD）", color=C_WARN)
        ax2.set_ylabel("Δlogit(标准答案)", color=C_NEUTRAL)
        ax.set_title("E3b 惩罚扫描：θ 越大，正确答案被压得越低")
        ax.grid(alpha=0.3)
    _save(fig, "fig3_repetition.png")


def fig_conflict() -> None:
    rows = _load_jsonl(results_path("e4_conflict", "rows.jsonl"))
    if not rows:
        return
    level_order = ["fact_conflict", "fact_split", "instr_conflict"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.36
    xs = np.arange(len(level_order))
    split = []
    gap = []
    for lv in level_order:
        sel = [r for r in rows if r["level"] == lv]
        split.append(
            np.mean([float(r.get("cf_split_ratio", np.nan)) for r in sel]) if sel else np.nan
        )
        gap.append(np.mean([float(r.get("cf_top2_gap", np.nan)) for r in sel]) if sel else np.nan)
    ax.bar(xs - width / 2, split, width, label="split ratio（两候选概率之比）", color=C_BAD)
    ax.bar(xs + width / 2, gap, width, label="top-2 概率差", color=C_NEUTRAL)
    ax.set_xticks(xs, level_order)
    ax.set_ylabel("数值（越小=分布越被劈开）")
    ax.set_title("E4 提示词冲突：分布被劈成两半")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "fig4_conflict.png")


def fig_entropy() -> None:
    summ = _load_json(results_path("e5_length", "summary.json"))
    pts = summ.get("points") or []
    if not pts:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    by_task: dict[str, list[dict]] = {}
    for p in pts:
        by_task.setdefault(p["task"], []).append(p)
    for task, ps in by_task.items():
        ps = sorted(ps, key=lambda p: p["n_ctx"])
        ax.plot([p["n_ctx"] for p in ps], [p["q_entropy"] for p in ps], "o-", label=task)
    fit = summ.get("entropy_vs_log_len", {})
    if fit:
        xs = np.array([p["n_ctx"] for p in pts])
        ax.plot(
            xs,
            fit["intercept"] + fit["slope"] * np.log(xs),
            "--",
            c="gray",
            label=f"拟合 H = a + b·ln(n)，b={fit['slope']:+.3f}, R²={fit['r2']:.2f}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("上下文长度（token，log 轴）")
    ax.set_ylabel("生成位置注意力熵（nats）")
    ax.set_title("E5 注意力熵定律：上下文越长，注意力越「近视」")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for task, ps in by_task.items():
        ps = sorted(ps, key=lambda p: p["n_ctx"])
        ax.plot([p["n_ctx"] for p in ps], [p["q_max_mass"] for p in ps], "s-", label=task)
    ax.set_xscale("log")
    ax.set_xlabel("上下文长度（token）")
    ax.set_ylabel("生成位置最大注意力质量")
    ax.set_title("焦点在流失：max attention mass 随长度下降")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "fig5_entropy.png")


def fig_fit() -> None:
    fit = _load_json(results_path("fit.json"))
    pooled = fit.get("fit_pooled")
    if not pooled:
        return
    names = pooled["names"][:3]
    coef = np.asarray(pooled["coef"][:3])
    se = np.asarray(pooled["se"][:3])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.barh(names, coef, xerr=1.96 * se, color=[C_WARN, C_NEUTRAL, C_BAD])
    ax.axvline(0, c="k", lw=1)
    ax.set_xlabel("回归系数（DS 每单位解释变量）")
    ax.set_title(f"三因素主模型（R²={pooled['r2']:.3f}, n={pooled['n']}）")
    for i, (c, s) in enumerate(zip(coef, se)):
        ax.text(c, i, f" {c:+.3f}±{1.96 * s:.3f}", va="center", fontsize=8)

    ax = axes[1]
    per_task = fit.get("fit_per_task", {})
    tasks = list(per_task)
    if tasks:
        xs = np.arange(3)
        width = 0.8 / max(1, len(tasks))
        for i, t in enumerate(tasks):
            c = np.asarray(per_task[t]["coef"][:3])
            ax.bar(xs + i * width, c, width, label=t)
        ax.set_xticks(xs + width * (len(tasks) - 1) / 2, ["E_quant", "N_rag", "R_fatigue"])
        ax.axhline(0, c="k", lw=1)
        ax.set_ylabel("系数")
        ax.set_title("逐任务拟合：符号一致 = 机制稳健")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    _save(fig, "fig6_fit.png")


def main() -> None:
    fig_precision()
    fig_context()
    fig_penalty()
    fig_conflict()
    fig_entropy()
    fig_fit()


if __name__ == "__main__":
    main()
