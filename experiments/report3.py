"""E14/E15 的图：多轮自我污染与临界点。"""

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


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fig_multiturn() -> None:
    summ = _json(results_path("e15_multiturn", "summary.json"))
    rounds = summ.get("by_round") or {}
    if not rounds:
        return
    ks = sorted(rounds, key=int)
    acc = [rounds[k]["first_token_acc"] for k in ks]
    jsd = [rounds[k]["jsd_mean"] for k in ks]
    ctrl = summ.get("control_gold") or {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(ks, acc, "o-", c=C_B, label="追加自己生成的 12 token")
    if ctrl:
        ax.axhline(ctrl["acc"], ls="--", c=C_A, label="对照：追加标准答案")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("轮次")
    ax.set_ylabel("首 token 正确率")
    ax.set_title("E15 多轮自我污染：一轮就崩，且不恢复")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ks, jsd, "s-", c=C_C, label="相对干净的 JSD")
    if ctrl:
        ax.axhline(ctrl["jsd_mean"], ls="--", c=C_A, label="对照：追加标准答案")
    ax.set_xlabel("轮次")
    ax.set_ylabel("JSD（nats）")
    ax.set_title("分布漂移：自己生成的历史把分布推得更远")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    out = results_path("figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig14_multiturn.png", bbox_inches="tight")
    plt.close(fig)
    say(f"figure → {out / 'fig14_multiturn.png'}")


def main() -> None:
    fig_multiturn()


if __name__ == "__main__":
    main()
