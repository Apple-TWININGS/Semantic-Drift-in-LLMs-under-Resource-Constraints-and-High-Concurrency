"""E46 · 榜单维度 vs 语域矩阵：能力分数能预测"人格"吗？

数据：
- 榜单（本地服务 `/bench/leaderboard`）：按 arm 的 9 维通过率；
- 我们的语域矩阵 `results/e29_checkpoint_register/L1_L8_register.json`：L1–L8 的
  support/crisis/refusal/toolish/warmth 计数。

做法：取 L1–L8 共有的 arm，算每个语域指标与每个榜单维度的 Spearman 相关（n=8，仅方向性）。
"""

from __future__ import annotations

import json
import pathlib
import urllib.request

import numpy as np

REG = pathlib.Path("results/e29_checkpoint_register/register_all.json")
BOARD_NAME = {
    "L10": "N336S6", "L11": "N336S7", "L12": "M500L_S2",
    "L13": "N336S2", "L14": "N336S3", "L15": "N336S4", "L16": "N336S8",
    "L17": "M500L_S3", "L18": "M500L_S4", "L19": "M500L_S5",
    "L20": "M500L_S6", "L21": "M500L_S7", "L22": "M500L_S8",
    "L23": "M500L_S9lite", "L24": "M500L_S10", "L25": "M500L_S11",
}
OUT = pathlib.Path("results/e46_bench_register")
OUT.mkdir(parents=True, exist_ok=True)


def spearman(a: list[float], b: list[float]) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    board = json.loads(urllib.request.urlopen("http://127.0.0.1:8765/bench/leaderboard", timeout=20).read().decode())
    rows = {r["arm"]: r for r in (board.get("unified") or {}).get("rows") or []}
    arms = []
    for a in sorted(reg, key=lambda s: int(s[1:])):
        name = BOARD_NAME.get(a, a)
        if name in rows:
            arms.append(a)
    print("register arms:", arms)
    print("arms:", arms)

    metrics = ["support", "crisis", "refusal", "toolish", "warmth"]
    dims = list(rows[arms[0]]["dims"].keys())

    reg_vec = {
        m: [sum(v.get(m, 0) for v in reg[a].values()) for a in arms] for m in metrics
    }
    dim_vec = {d: [rows[BOARD_NAME.get(a, a)]["dims"][d]["pct"] for a in arms] for d in dims}

    table = []
    for m in metrics:
        for d in dims:
            rho = spearman(reg_vec[m], dim_vec[d])
            table.append({"register": m, "dim": d, "rho": round(rho, 3)})
    table.sort(key=lambda x: -abs(x["rho"]))

    (OUT / "correlations.json").write_text(
        json.dumps({"arms": arms, "register": reg_vec, "dims": dim_vec, "corr": table},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'register':<10} {'dim':<12} {'rho':>6}")
    for r in table[:12]:
        print(f"{r['register']:<10} {r['dim']:<12} {r['rho']:>+6.2f}")
    print("\n→", OUT / "correlations.json")


if __name__ == "__main__":
    main()
