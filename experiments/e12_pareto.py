"""E12 · 优化实验：在准确率与漂移约束下，找最便宜的部署配置。

把研究从"解释机制"推进到"指导部署"：

    min_x  Cost(x)      s.t.  Accuracy(x) >= A_min,  DS(x) <= D_max

可调参数（全部在 CPU 上用 fake-quant / 文本重拼实现）：

- KV 精度：int8 / int4；
- KV 量化粒度：per-token（真实默认）/ per-tensor（更省但误差更相干）；
- 检索预算 k：2 / 6 段文档；
- 重复惩罚 θ：1.0 / 1.2（解码期干预，用 logit 后处理模拟）。

代价模型（可解释、可复算）：

    Cost = 32 × n_ctx ÷ 8        # 等价 FP32 KV 的字节数（每 KV 元素 4 字节 × H_kv × d_head）
         + 40 × k                 # 检索/拼装成本（每段文档按 40 token 计）

输出：每个配置的 (cost, accuracy, DS)，以及满足约束的 **Pareto 前沿**。
"""

from __future__ import annotations

import json
import itertools

import numpy as np

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.injection.pressure import apply_repetition_penalty
from driftlab.injection.quant import KvQuant, QuantRecipe
from driftlab.taskgen import build_tasks
from runner2 import Condition, make_taskrefs, run_condition


def kv_bytes(bits: int, n_kv_heads: int, head_dim: int) -> float:
    return 2 * n_kv_heads * head_dim * bits / 8.0


def main() -> None:
    bundle = get_bundle()
    n_kv = bundle.n_kv_heads
    head_dim = int(bundle.model.config.hidden_size // bundle.n_heads)
    out_dir = results_path("e12_pareto")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=3) if t.family in ("retrieval", "comparison", "multihop")]
    refs = make_taskrefs(bundle, tasks)
    ok = [r for r in refs if r.ref_stats["cand_acc"] > 0][:8]
    say(f"任务 {len(ok)} 条，配置网格 2×2×2")

    grid = []
    for bits, gran, k in itertools.product((8, 4), ("per_token", "per_tensor"), (2, 6)):
        grid.append((bits, gran, k))

    rows: list[dict] = []
    for bits, gran, k in grid:
        recipe = QuantRecipe(
            f"kv{bits}_{gran}", kv=KvQuant(bits, gran)
        )
        inter = InterferenceRecipe(
            f"k{k}", "neutral", n_docs=k, evidence_rank=0
        )
        for ref in ok:
            cond = Condition(
                f"kv{bits}_{gran}_k{k}",
                "pareto",
                f"kv{bits}_{gran}_k{k}",
                quant=recipe,
                interference=inter,
                dose=0.0,
            )
            row = run_condition(bundle, ref, cond)
            row.update({"kv_bits": bits, "granularity": gran, "retrieval_k": k})
            rows.append(row)
        sel = [r for r in rows if r["cond"] == f"kv{bits}_{gran}_k{k}"]
        acc = float(np.mean([r["correct"] for r in sel]))
        ds = float(np.mean([r["jsd_cand"] for r in sel]))
        n_ctx = float(np.mean([r["n_ctx"] for r in sel]))
        cost = kv_bytes(bits, n_kv, head_dim) * n_ctx + 40.0 * k
        say(
            f"  kv{bits}_{gran:<10} k={k} n_ctx={n_ctx:.0f} "
            f"acc={acc:.2f} DS={ds:.4f} cost={cost:.0f}"
        )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 汇总 + Pareto 前沿（最小 cost 条件下的最优 acc，且 DS 受约束）
    points = []
    for bits, gran, k in grid:
        key = f"kv{bits}_{gran}_k{k}"
        sel = [r for r in rows if r["cond"] == key]
        n_ctx = float(np.mean([r["n_ctx"] for r in sel]))
        points.append(
            {
                "config": key,
                "kv_bits": bits,
                "granularity": gran,
                "retrieval_k": k,
                "n_ctx": round(n_ctx, 1),
                "accuracy": round(float(np.mean([r["correct"] for r in sel])), 3),
                "ds_cand": round(float(np.mean([r["jsd_cand"] for r in sel])), 4),
                "cost": round(kv_bytes(bits, n_kv, head_dim) * n_ctx + 40.0 * k, 1),
            }
        )

    D_MAX = 0.20
    feasible = [p for p in points if p["ds_cand"] <= D_MAX]
    pareto = []
    for p in sorted(feasible, key=lambda x: x["cost"]):
        if not pareto or p["accuracy"] > max(q["accuracy"] for q in pareto):
            pareto.append(p)

    summary = {
        "n_rows": len(rows),
        "constraints": {"ds_max": D_MAX, "accuracy_min": 0.0},
        "cost_model": "32 bytes × n_ctx (fp32 KV 等价) + 40 × k",
        "points": points,
        "pareto_frontier": pareto,
        "best_accuracy": max(points, key=lambda p: p["accuracy"]),
        "cheapest_feasible": pareto[0] if pareto else None,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(f"  Pareto 前沿：{[p['config'] for p in pareto]}")
    say("E12 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
