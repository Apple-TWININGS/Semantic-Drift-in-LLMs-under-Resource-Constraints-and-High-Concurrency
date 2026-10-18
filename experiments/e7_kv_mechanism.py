"""E7 · KV 量化为什么会产生灾难性漂移？（v2 最高优先级）

v1 的观察：`kv_int4` 的 DS≈0.68，而同样 4 bit 的 `qk_int4` 只有 0.024。当时"跨位置相干性"
只是假说。本实验把它拆成可分离的因子：

1. **目标**：只量化 K / 只量化 V / K+V —— 漂移来自"打分被改"还是"内容被改"？
2. **粒度**：per-token / per-channel / per-tensor —— 同样 bit 宽，误差的跨位置结构不同。
3. **位置**：只用前 / 中 / 后 1/3 层量化 KV —— 误差在哪累积？
4. **误差结构**：同时记录 `kv_err_norm`（幅度）与 `kv_coherence`（跨位置系统性），
   看哪个真的预测漂移。

判据：若在控制幅度后 `coherence` 仍显著预测 DS，而 `err_norm` 不行，
"相干性"就从假说升级为有证据的机制。
"""

from __future__ import annotations

import json
import os

import numpy as np

from common import get_bundle, results_path, say

from driftlab.injection.quant import RECIPES, KvQuant, QuantRecipe
from driftlab.stats import bootstrap_ci, fit_logistic
from driftlab.taskgen import build_tasks
from runner2 import Condition, make_taskrefs, run_condition

FAMILIES = ("retrieval", "comparison", "multihop", "instruction", "convert")

CONFIGS: list[tuple[str, QuantRecipe, str]] = [
    ("k_int4", RECIPES["k_int4"], "只量化 K（改注意力分数）"),
    ("v_int4", RECIPES["v_int4"], "只量化 V（改信息内容）"),
    ("kv_int4_pertoken", RECIPES["kv_int4_pertoken"], "K+V per-token"),
    ("kv_int4_perchannel", RECIPES["kv_int4_perchannel"], "K+V per-channel"),
    ("kv_int4_pertensor", RECIPES["kv_int4_pertensor"], "K+V per-tensor（最相干）"),
    ("kv_int8_pertoken", RECIPES["kv_int8_pertoken"], "K+V 8bit per-token"),
    ("kv_int8_pertensor", RECIPES["kv_int8_pertensor"], "K+V 8bit per-tensor"),
    (
        "kv_int4_layers0_7",
        QuantRecipe("kv_int4_layers0_7", kv=KvQuant(4, "per_token", layers=tuple(range(0, 8)))),
        "只量化前 1/3 层",
    ),
    (
        "kv_int4_layers8_15",
        QuantRecipe("kv_int4_layers8_15", kv=KvQuant(4, "per_token", layers=tuple(range(8, 16)))),
        "只量化中间 1/3 层",
    ),
    (
        "kv_int4_layers16_23",
        QuantRecipe("kv_int4_layers16_23", kv=KvQuant(4, "per_token", layers=tuple(range(16, 24)))),
        "只量化后 1/3 层",
    ),
]

QUICK_CONFIGS = {"k_int4", "v_int4", "kv_int4_pertoken", "kv_int4_pertensor"}


def main() -> None:
    quick = os.environ.get("DRIFTLAB_QUICK") == "1"
    per_family = int(os.environ.get("DRIFTLAB_PER_FAMILY", "3"))
    bundle = get_bundle()
    out_dir = results_path("e7_kv_mechanism")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=per_family) if t.family in FAMILIES]
    refs = make_taskrefs(bundle, tasks)
    ok = [r for r in refs if r.ref_stats["cand_acc"] > 0]
    say(f"任务 {len(tasks)} 条（参考答对 {len(ok)}），配置 {len(CONFIGS)} 个")

    rows: list[dict] = []
    for name, recipe, desc in CONFIGS:
        if quick and name not in QUICK_CONFIGS:
            continue
        for ref in ok:
            cond = Condition(
                name,
                "kv",
                name,
                quant=recipe,
                dose=0.0,
                extra={
                    "granularity": getattr(recipe.kv_quant, "granularity", ""),
                    "kv_bits": getattr(recipe.kv_quant, "bits", None),
                    "desc": desc,
                },
            )
            rows.append(run_condition(bundle, ref, cond))
        sel = [r for r in rows if r["cond"] == name]
        say(
            f"  {name:<22} n={len(sel):<3} "
            f"DS={np.mean([r['jsd'] for r in sel]):.4f} "
            f"DS_cand={np.mean([r['jsd_cand'] for r in sel]):.4f} "
            f"flip={np.mean([r['flip'] for r in sel]):.2f} "
            f"coherence={np.mean([r['kv_coherence'] for r in sel]):.3f} "
            f"err={np.mean([r['kv_err_norm'] for r in sel]):.4f}"
        )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 分析：幅度 vs 相干性 ----
    kv_rows = [r for r in rows if r["kv_err_norm"] > 0]
    analysis: dict = {"n_rows": len(rows), "n_kv_rows": len(kv_rows)}
    if len(kv_rows) >= 8:
        err = np.asarray([r["kv_err_norm"] for r in kv_rows], float)
        coh = np.asarray([r["kv_coherence"] for r in kv_rows], float)
        y = np.asarray([r["jsd_cand"] for r in kv_rows], float)
        analysis["pearson"] = {
            "err_vs_ds": float(np.corrcoef(err, y)[0, 1]),
            "coherence_vs_ds": float(np.corrcoef(coh, y)[0, 1]),
            "err_vs_coherence": float(np.corrcoef(err, coh)[0, 1]),
        }
        X = np.column_stack([err, coh])
        D = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        resid = y - D @ beta
        ss = float(((y - y.mean()) ** 2).sum()) or 1e-12
        r2 = 1 - float(resid @ resid) / ss
        analysis["ols"] = {
            "intercept": round(float(beta[0]), 5),
            "err_coef": round(float(beta[1]), 5),
            "coherence_coef": round(float(beta[2]), 5),
            "r2": round(r2, 4),
            "n": int(len(y)),
        }
        flips = [float(r["flip"]) for r in kv_rows]
        if 0 < sum(flips) < len(flips):
            analysis["logistic_flip"] = fit_logistic(
                X, flips, names=["err_norm", "coherence"]
            ).as_dict()

        per_config = []
        for name, _, desc in CONFIGS:
            sel = [r for r in rows if r["cond"] == name]
            if not sel:
                continue
            vals = [r["jsd"] for r in sel]          # 全词表 DS（主指标）
            vals_c = [r["jsd_cand"] for r in sel]   # 候选内 DS（抗格式 token 淹没）
            point, lo, hi = bootstrap_ci(lambda a: float(a.mean()), vals, n_boot=400)
            pc, c_lo, c_hi = bootstrap_ci(lambda a: float(a.mean()), vals_c, n_boot=400)
            per_config.append(
                {
                    "config": name,
                    "desc": desc,
                    "ds_mean": round(point, 5),
                    "ds_ci_low": round(lo, 5),
                    "ds_ci_high": round(hi, 5),
                    "ds_cand_mean": round(pc, 5),
                    "ds_cand_ci_low": round(c_lo, 5),
                    "ds_cand_ci_high": round(c_hi, 5),
                    "n": len(sel),
                    "flip": round(float(np.mean([r["flip"] for r in sel])), 3),
                    "coherence": round(float(np.mean([r["kv_coherence"] for r in sel])), 4),
                    "err_norm": round(float(np.mean([r["kv_err_norm"] for r in sel])), 4),
                }
            )
        analysis["per_config"] = per_config

    (out_dir / "summary.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E7 完成 → " + str(out_dir))
    if "ols" in analysis:
        o = analysis["ols"]
        p = analysis["pearson"]
        say(
            f"  OLS: DS_cand ≈ {o['intercept']:+.4f} + {o['err_coef']:+.4f}·err + "
            f"{o['coherence_coef']:+.4f}·coherence  (R²={o['r2']:.3f}, n={o['n']})"
        )
        say(f"  Pearson: err↔DS={p['err_vs_ds']:+.3f}, coh↔DS={p['coherence_vs_ds']:+.3f}")


if __name__ == "__main__":
    main()
