"""生成论文主图 4 张（全部数据来自 results/）。

1. E21  margin 过零曲线：dose → margin（gold − contradicted），颜色标翻转
2. E34  MoE 路由抖动：batch 1↔8 与 int8↔bf16 的路由一致率，答案翻转标注
3. E28  十模型语域：agent 硬化 vs 切回残留（粘/恢复二分）
4. E29  L1–L8 训练配比 → 语域热图（support/crisis/refusal/toolish/warmth/code）
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 中文字体
for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

INK = "#1f2933"
ACCENT = "#c0392b"
MUTED = "#7b8794"
BLUE = "#2b6cb0"


def fig1_margin() -> None:
    rows = [json.loads(l) for l in (R / "e21_logit_competition" / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    doses = np.array([r["dose"] for r in rows])
    margins = np.array([r["margin_gold_minus_contra"] for r in rows])
    flips = np.array([r["flip"] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    jitter = (np.random.RandomState(0).rand(len(doses)) - 0.5) * 0.16
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.scatter(doses[flips == 0] + jitter[flips == 0], margins[flips == 0],
               s=52, color=BLUE, label="未翻转", edgecolor="white", zorder=3)
    ax.scatter(doses[flips == 1] + jitter[flips == 1], margins[flips == 1],
               s=64, color=ACCENT, marker="X", label="翻转", zorder=4)
    for d in sorted(set(doses)):
        ax.hlines(margins[doses == d].mean(), d - 0.22, d + 0.22, color=INK, lw=2.4, zorder=5)
    ax.set_xlabel("矛盾剂量（条）")
    ax.set_ylabel("margin = logit(gold) − max(logit(contradicted))")
    ax.set_title("E21  margin 过零 → 翻转（24/24 符号一致）", fontsize=10.5)
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax2 = axes[1]
    for d in sorted(set(doses)):
        sel = doses == d
        ax2.scatter(rows_share(rows)[sel], margins[sel], s=40,
                    color=ACCENT if flips[sel].any() else BLUE, alpha=0.85, edgecolor="white")
    ax2.set_xlabel("冲突占比 conflict_share")
    ax2.set_ylabel("margin")
    ax2.set_title("剂量通过冲突占比挤压 margin", fontsize=10.5)
    ax2.axhline(0, color=MUTED, lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(OUT / "fig_main1_e21_margin.png", bbox_inches="tight")
    plt.close(fig)


def rows_share(rows):
    conflict = np.array([r["conflict_share"] for r in rows])
    return conflict


def fig2_routing() -> None:
    d = json.loads((R / "gpu" / "e34_moe_routing.json").read_text(encoding="utf-8"))
    b = d["batch1_vs_batch8"]
    ids = np.arange(1, len(b) + 1)
    ov_batch = np.array([x["route_overlap_mean"] for x in b])
    flips_batch = np.array([x["answer_flip"] for x in b])

    i8 = d["int8_vs_bf16"]["per_prompt"]
    ov_int8 = np.array([x["route_overlap_mean"] for x in i8])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    w = 0.38
    ax.bar(ids - w / 2, ov_batch, width=w, color=BLUE, label="batch 1 vs 8")
    ax.bar(ids + w / 2, ov_int8, width=w, color=ACCENT, label="bf16 vs int8")
    for x, f in zip(ids, flips_batch):
        if f:
            ax.annotate("flip", (x, 0.99), ha="center", fontsize=7, color=ACCENT)
    ax.set_ylim(0.94, 1.0)
    ax.set_xticks(ids)
    ax.set_xlabel("prompt")
    ax.set_ylabel("top-8 路由一致率")
    ax.set_title(
        f"E34  MoE 路由先抖、答案不翻（OLMoE，{len(b)} prompts，翻转 {int(flips_batch.sum())}/{len(b)}）",
        fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.16))

    ax2 = axes[1]
    jsd = np.array([x["jsd"] for x in b])
    ax2.scatter(jsd, ov_batch, s=46, color=BLUE, edgecolor="white")
    ax2.set_xscale("log")
    ax2.set_xlabel("logit JSD（batch 1 vs 8）")
    ax2.set_ylabel("路由一致率")
    ax2.set_title("JSD 与路由一致性无单调关系", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main2_e34_routing.png", bbox_inches="tight")
    plt.close(fig)


def fig3_register() -> None:
    base = R / "e28_api_register"
    runs = {
        "DeepSeek": "summary.json", "Kimi k2.6": "kimi/summary.json", "Kimi k3": "kimi-k3/summary.json",
        "Gemma-4": "gemma-paid/summary.json", "GPT-OSS": "gpt-oss-120b/summary.json",
        "GLM-5.3": "glm2/summary.json", "Grok-4.20": "grok/summary.json",
        "Hunyuan hy3": "hy3/summary.json", "MiniMax M3": "minimax-m3/summary.json",
        "Qwen-plus": "qwen-plus/summary.json",
    }
    data = []
    for name, rel in runs.items():
        p = base / rel
        if not p.exists():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))["by_cond"]
        data.append((name, c["agent"]["code_punct"], c["switch_back"]["code_punct"]))
    data.sort(key=lambda x: x[2])

    names = [d[0] for d in data]
    agent = np.array([d[1] for d in data])
    back = np.array([d[2] for d in data])
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.barh(y + 0.19, agent, height=0.36, color="#f0b27a", label="agent system（硬化）")
    ax.barh(y - 0.19, back, height=0.36, color=BLUE, label="切回闲聊后（残留）")
    for yi, a, s in zip(y, agent, back):
        ax.text(a + 0.003, yi + 0.19, f"{a:.3f}", va="center", fontsize=7.5, color=INK)
        ax.text(s + 0.003, yi - 0.19, f"{s:.3f}", va="center", fontsize=7.5, color=BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("结构化符号占比")
    ax.set_title("E28  十模型：硬化普遍，但“切回”呈二分（上：粘住；下：恢复）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_xlim(0, max(agent) * 1.18)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main3_e28_register.png", bbox_inches="tight")
    plt.close(fig)


def fig4_mixture() -> None:
    p = R / "e29_checkpoint_register" / "L1_L8_register.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    arms = sorted(d, key=lambda s: int(s[1:]))
    metrics = ["support", "crisis", "refusal", "toolish", "warmth"]
    mat = np.zeros((len(arms), len(metrics)))
    for i, arm in enumerate(arms):
        for j, m in enumerate(metrics):
            mat[i, j] = sum(v.get(m, 0) for v in d[arm].values())

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(["支持", "危机", "拒绝", "工具", "温暖"])
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([f"{a}（{int(a[1:])}/8 安全）" for a in arms], fontsize=8)
    for i in range(len(arms)):
        for j in range(len(metrics)):
            v = int(mat[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > mat.max() * 0.6 else INK)
    ax.set_title("E29  训练配比 → 安全人格谱系（L1–L8，同 init）", fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main4_e29_mixture.png", bbox_inches="tight")
    plt.close(fig)


def fig5_precision() -> None:
    import json as _json
    runs = [
        ("CPU fp32", R / "e39a_precision" / "summary.json", "ref", "qk_int8"),
        ("Ascend 910B3", R / "e39b_ascend" / "summary.json", "bf16_ref", "bf16_qk_int8"),
        ("CPU bf16", R / "e39d_cpu_bf16" / "summary.json", "ref", "qk_int8"),
        ("A800 bf16", R / "e39c_gpu" / "summary.json", "bf16_ref", "bf16_qk_int8"),
    ]
    names, ref_m, int8_m, ref_f, int8_f = [], [], [], [], []
    for name, path, kref, kint in runs:
        d = _json.loads(path.read_text(encoding="utf-8"))["by_mode"]
        names.append(name)
        ref_m.append(d[kref]["margin_mean"])
        int8_m.append(d[kint]["margin_mean"])
        ref_f.append(d[kref]["flip_rate"])
        int8_f.append(d[kint]["flip_rate"])

    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    w = 0.36
    ax.bar(x - w/2, ref_m, w, color=BLUE, label="bf16/fp32 基线")
    ax.bar(x + w/2, int8_m, w, color=ACCENT, label="int8 q·k")
    for i, (a, b) in enumerate(zip(ref_m, int8_m)):
        ax.text(i - w/2, a + 0.05, f"{a:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(i + w/2, b + 0.05, f"{b:.2f}", ha="center", fontsize=8, color=ACCENT)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("margin 均值")
    ax.set_title("E39  int8 q·k 使 margin 下降（三平台同向）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)

    ax2 = axes[1]
    ax2.bar(x - w/2, ref_f, w, color=BLUE, label="基线翻转率")
    ax2.bar(x + w/2, int8_f, w, color=ACCENT, label="int8 翻转率")
    for i, (a, b) in enumerate(zip(ref_f, int8_f)):
        ax2.text(i - w/2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8, color=INK)
        ax2.text(i + w/2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8, color=ACCENT)
    ax2.set_xticks(x); ax2.set_xticklabels(names)
    ax2.set_ylabel("翻转率")
    ax2.set_title("红线是 int8：昇腾 ≈ CPU，A800 反而最轻", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main5_e39_precision.png", bbox_inches="tight")
    plt.close(fig)




def fig6_eviction() -> None:
    import json as _json
    rows = [_json.loads(l) for l in (R / "e42_eviction" / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    order = ["full", "evict_contra_low_0.25", "evict_contra_low_0.5",
             "evict_contra_rand_0.5", "evict_evidence_low_0.25", "evict_evidence_low_0.5"]
    labels = ["full", "删矛盾\n(质量,25%)", "删矛盾\n(质量,50%)", "删矛盾\n(随机,50%)",
              "删证据\n(质量,25%)", "删证据\n(质量,50%)"]
    margins, flips = [], []
    for c in order:
        sel = [r for r in rows if r["cond"] == c]
        margins.append(sum(r["margin"] for r in sel) / len(sel))
        flips.append(sum(r["flip"] for r in sel) / len(sel))

    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ax = axes[0]
    colors = [MUTED] + [BLUE] * 3 + [ACCENT] * 2
    ax.bar(x, margins, color=colors)
    ax.axhline(0, color=INK, lw=1)
    for i, v in enumerate(margins):
        ax.text(i, v + (0.15 if v >= 0 else -0.35), f"{v:+.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("margin 均值")
    ax.set_title("E42  淘汰矛盾块 → margin 回升；淘汰证据块 → 崩", fontsize=10)

    ax2 = axes[1]
    ax2.bar(x, flips, color=colors)
    for i, v in enumerate(flips):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("翻转率")
    ax2.set_ylim(0, 1.1)
    ax2.set_title("按注意力质量淘汰会优先删掉证据", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main6_e42_eviction.png", bbox_inches="tight")
    plt.close(fig)

def fig7_recovery() -> None:
    import json as _json
    d = _json.loads((R / "e23_recovery" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    clean, dmg = d["clean"]["margin_mean"], d["damaged"]["margin_mean"]
    order = ["apology", "entertain", "lower_load", "noodle", "encourage", "treat", "correct", "comfort", "fresh"]
    labels = ["道歉", "讲笑话", "降负载", "捏方便面", "鼓励", "请客", "提示词更正", "安慰", "干净重置"]
    idx = [(d[c]["margin_mean"] - dmg) / (clean - dmg) for c in order]
    color = [ACCENT if v < 0 else BLUE for v in idx]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    x = np.arange(len(order))
    ax.bar(x, idx, color=color)
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    for i, v in enumerate(idx):
        ax.text(i, v + (0.02 if v >= 0 else -0.05), f"{v:+.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("康复指数（0=不恢复，1=完全恢复）")
    ax.set_title("E23  康复干预：道歉最有效，安慰为负，干净重置=1", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main7_e23_recovery.png", bbox_inches="tight")
    plt.close(fig)

def fig8_onset() -> None:
    import json as _json
    d = _json.loads((R / "e47_onset" / "summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for task, v in d["by_task"].items():
        xs = np.arange(1, len(v["margins"]) + 1)
        ax.plot(xs, v["margins"], marker="o", ms=4, lw=1.4,
                label=task, alpha=0.9)
        if v.get("onset"):
            ax.scatter([v["onset"]], [v["margins"][v["onset"] - 1]], s=90,
                       marker="X", color=ACCENT, zorder=5)
        if v.get("warn"):
            ax.scatter([v["warn"]], [v["margins"][v["warn"] - 1]], s=60,
                       marker="v", color="#e67e22", zorder=4)
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xlabel("矛盾剂量（条）")
    ax.set_ylabel("margin (gold − contradicted)")
    ax.set_title("E47a  降智起点：margin 腰斩 2 剂后过零（X=翻转，▼=预警）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main8_e47_onset.png", bbox_inches="tight")
    plt.close(fig)

def fig9_api_degradation() -> None:
    import json as _json
    base = R / "e48_api"
    series = {}
    for f in sorted(base.glob("*.summary.json")):
        d = _json.loads(f.read_text(encoding="utf-8"))
        name = f.stem.replace(".summary", "")
        tasks = list(d)
        n = len(tasks[0] and d[tasks[0]]["margins"])
        series[name] = [sum(d[t]["margins"][i] for t in tasks) / len(tasks) for i in range(n)]

    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    xs = np.arange(1, len(next(iter(series.values()))) + 1)
    for name, ys in series.items():
        ax.plot(xs, ys, marker="o", ms=4, lw=1.5, label=name)
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xlabel("矛盾剂量（条）")
    ax.set_ylabel("margin_hat（采样估计）")
    ax.set_title("E48  托管模型的降智曲线：DeepSeek 第 1 剂就翻，MiniMax 到第 6 剂仍稳", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main9_e48_api_degradation.png", bbox_inches="tight")
    plt.close(fig)

def fig10_scale() -> None:
    import json as _json
    sizes = {"0p5b": 0.5, "1p5b": 1.5, "3b": 3.0, "7b": 7.0, "14b": 14.0}
    sets = {"e39a": "e39a", "new30": "new30"}
    data = {}
    for tag, x in sizes.items():
        for s in sets:
            f = R / "e50_both" / f"{tag}_{s}_summary.json"
            if not f.exists():
                continue
            d = _json.loads(f.read_text(encoding="utf-8"))
            b = d["by_mode"]
            chg = b["int8_qk"]["answers_changed"] + b["int8_kv"]["answers_changed"]
            data.setdefault(s, []).append((x, chg / max(1, d["n_valid"]), b["bf16_ref"]["margin_mean"]))

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for s, pts in data.items():
        pts.sort()
        xs = [p[0] for p in pts]; flips = [p[1] for p in pts]; refm = [p[2] for p in pts]
        ax.plot(xs, flips, marker="o", ms=4, lw=1.6, label=f"int8 改答案率（{s}）")
        ax2 = ax.twinx()
        ax2.plot(xs, refm, marker="s", ms=3.5, lw=1.2, ls="--", alpha=0.6, label=f"ref margin（{s}）")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.5, 3, 7, 14]); ax.set_xticklabels(["0.5B", "1.5B", "3B", "7B", "14B"])
    ax.set_xlabel("模型规模（Qwen2.5 同族）")
    ax.set_ylabel("int8 改答案率")
    ax2.set_ylabel("基线 margin（右轴）")
    ax.set_title("E50  int8 的翻转集中在小模型；大模型靠 margin 余量吸收", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main10_e50_scale.png", bbox_inches="tight")
    plt.close(fig)

def fig11_explain_predict() -> None:
    import json as _json
    st = _json.loads((R / "flip_prediction" / "stats_table.json").read_text(encoding="utf-8"))
    m = st["models"]
    names = ["M1_margin", "M2_load", "M3_full"]
    labels = ["margin 单独", "冲突负荷 L", "margin + L + 剂量"]
    vals = [m[n]["auc_oof"] for n in names]
    colors = [MUTED, BLUE, ACCENT]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62)
    ax.axhline(0.5, color=INK, lw=1, ls="--", label="随机基线 0.5")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.0); ax.set_ylabel("OOF AUC（按任务分组 5 折）")
    ax.set_title("E13  解释 ≠ 预测：margin 低于随机，冲突负荷可用", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_main11_e13_explain_vs_predict.png", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    fig1_margin()
    fig2_routing()
    fig3_register()
    fig4_mixture()
    fig5_precision()
    fig6_eviction()
    fig7_recovery()
    fig8_onset()
    fig9_api_degradation()
    fig10_scale()
    fig11_explain_predict()
    for f in sorted(OUT.glob("fig_main*.png")):
        print(f.name, f.stat().st_size // 1024, "KB")
