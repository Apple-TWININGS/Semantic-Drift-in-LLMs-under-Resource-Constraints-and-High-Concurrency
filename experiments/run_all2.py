"""v2 一键复现：按优先级串行跑 E7 → E9 → E10 → E11 → E12 → 跨模型 → 出图 → 汇总。

为什么不并行：每个进程都会占满 12 个 CPU 线程，并行只会互相拖慢；
这里的顺序也是"科学优先级"：先机制（E7），再阈值（已有 E8），再交互（E9），
最后才是部署验证（E11）与优化（E12）。

用法：
    python experiments/run_all2.py                 # 全量
    python experiments/run_all2.py --only e7 e10   # 指定阶段
    DRIFTLAB_QUICK=1 python experiments/run_all2.py --only e7  # 冒烟
"""

from __future__ import annotations

import argparse
import time

from common import get_bundle, say

import crossmodel
import e7_kv_mechanism
import e9_interaction
import e10_interference
import e11_deployment
import e12_pareto
import e13_flip_prediction
import e14_threshold_ci
import e15_multiturn
import e16_history_policy
import e17_realquant
import e19_sampling
import e20_attention_conflict
import e21_logit_competition
import e22_persona
import e23_recovery
import e24_persona_dose
import report2

STAGES = {
    "e7": ("E7 KV 量化机制", e7_kv_mechanism.main),
    "e9": ("E9 交互效应", e9_interaction.main),
    "e10": ("E10 四类干扰", e10_interference.main),
    "e11": ("E11 部署层", e11_deployment.main),
    "e12": ("E12 Pareto 优化", e12_pareto.main),
    "cross": ("跨模型复现", crossmodel.main),
    "e13": ("E13 翻转预测（留出任务）", e13_flip_prediction.main),
    "e14": ("E14 矛盾剂量临界点（纯分析）", e14_threshold_ci.main),
    "e15": ("E15 多轮自我污染", e15_multiturn.main),
    "e16": ("E16 历史保留策略", e16_history_policy.main),
    "e17": ("E17 真实 INT8 vs fake-quant", e17_realquant.main),
    "e19": ("E19 采样翻转概率", e19_sampling.main),
    "e20": ("E20 矛盾注意力", e20_attention_conflict.main),
    "e21": ("E21 logit 竞争", e21_logit_competition.main),
    "e22": ("E22 人格干预", e22_persona.main),
    "e23": ("E23 损伤后的康复", e23_recovery.main),
    "e24": ("E24 人格剂量与隔离", e24_persona_dose.main),
    "fig": ("v2 出图", report2.main),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()

    keys = [k for k in STAGES if k not in set(args.skip)]
    if args.only:
        keys = [k for k in keys if k in set(args.only)]

    get_bundle()
    t_all = time.time()
    for k in keys:
        name, fn = STAGES[k]
        say(f"===== {k} {name} =====")
        t0 = time.time()
        fn()
        say(f"===== {k} 用时 {time.time() - t0:.1f}s =====")
    say(f"v2 全部完成，总用时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
