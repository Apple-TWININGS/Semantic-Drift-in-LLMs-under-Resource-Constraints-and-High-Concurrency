"""一键复现全部实验 + 图表。

用法：
    python experiments/run_all.py            # 全量（CPU 约 4-6 分钟）
    python experiments/run_all.py --skip e3  # 跳过某个实验

设计：所有实验共用一个已加载的模型（省掉 5 次 ~10s 的加载），每个实验自己重置
results/<name>/rows.jsonl，然后统一做 E6 拟合与出图。
"""

from __future__ import annotations

import argparse
import sys
import time

from common import get_bundle, say

import e1_quant
import e2_context
import e3_repetition
import e4_conflict
import e5_length
import e6_fit
import report

STAGES = {
    "e1": ("E1 数值精度创伤", e1_quant.main),
    "e2": ("E2 上下文淹没", e2_context.main),
    "e3": ("E3 重复追问与惩罚", e3_repetition.main),
    "e4": ("E4 提示词冲突", e4_conflict.main),
    "e5": ("E5 注意力熵定律", e5_length.main),
    "e6": ("E6 公式拟合", e6_fit.main),
    "fig": ("出图", report.main),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], help="要跳过的阶段，如 e3 fig")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些阶段")
    args = ap.parse_args()

    keys = [k for k in STAGES if k not in set(args.skip)]
    if args.only:
        keys = [k for k in keys if k in set(args.only)]

    get_bundle()  # 预热，一次性加载
    total = time.time()
    for k in keys:
        name, fn = STAGES[k]
        say(f"===== {k} {name} =====")
        t0 = time.time()
        fn()
        say(f"===== {k} 用时 {time.time() - t0:.1f}s =====")
    say(f"全部完成，总用时 {time.time() - total:.1f}s")

    if sys.platform == "win32":
        print("\n结果目录：results/（rows.jsonl / summary.json / figures/）")


if __name__ == "__main__":
    main()
