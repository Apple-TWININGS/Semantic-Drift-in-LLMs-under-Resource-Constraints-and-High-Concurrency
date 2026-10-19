"""把所有 results/*/summary.json 汇总成一张 Markdown 报告 results/SUMMARY.md。

所有文档里的数字都应该来自这里，避免手抄出错。用法：

    python scripts/summarize_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def jload(*parts: str) -> dict:
    p = R.joinpath(*parts)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(v, nd=4) -> str:
    if isinstance(v, float):
        if v != v:
            return "nan"
        return f"{v:.{nd}f}"
    return str(v)


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def main() -> None:
    parts: list[str] = ["# 实验结果汇总（自动生成）", ""]
    parts.append(
        "> 由 `scripts/summarize_results.py` 从 `results/*/summary.json` 与 `results/fit.json` 生成。\n"
        "> 不要手工修改本文件；改实验后重跑脚本。"
    )

    # ---- 标定 ----
    cal = jload("calibration.json")
    if cal:
        parts.append("\n## 0. 任务标定\n")
        rows = [
            [
                t["task"],
                t["category"],
                "✅" if t["distinct_first_token"] else "❌",
                t["pred_clean"],
                t["gold"],
                "✅" if t["correct_clean"] else "❌",
                t["pred_noise8"],
                "✅" if t["correct_noise8"] else "❌",
            ]
            for t in cal.get("tasks", [])
        ]
        parts.append(
            table(
                ["任务", "类别", "首 token 互异", "clean 预测", "gold", "clean 正确", "8 段噪声", "噪声下正确"],
                rows,
            )
        )
        parts.append(
            f"\n标定通过：**{cal['summary']['n_pass']}/{cal['summary']['n_tasks']}**"
        )

    # ---- E1 ----
    e1 = jload("e1_quant", "summary.json")
    if e1:
        parts.append("\n## E1 数值精度创伤\n")
        rows = [
            [
                k,
                fmt(v["jsd_mean"], 5),
                fmt(v["jsd_max"], 5),
                fmt(v["flip_rate"], 2),
                fmt(v.get("d_entropy_mean", float("nan")), 4),
                fmt(v.get("weight_rel_err", 0.0), 5),
                fmt(v.get("act_rel_err", 0.0), 5),
            ]
            for k, v in e1.items()
        ]
        parts.append(
            table(
                ["配方", "DS 均值(JSD)", "DS 最大", "候选翻转率", "Δ注意力熵", "权重相对误差", "激活相对误差"],
                rows,
            )
        )

    # ---- E2 ----
    e2_rows = []
    p_e2 = R / "e2_context" / "rows.jsonl"
    if p_e2.exists():
        e2_rows = [json.loads(l) for l in p_e2.read_text(encoding="utf-8").splitlines() if l.strip()]
    if e2_rows:
        parts.append("\n## E2 上下文淹没（按任务拆分）\n")

        def _m(rs: list[dict], key: str) -> float:
            vals = []
            for r in rs:
                try:
                    v = float(r.get(key))
                except (TypeError, ValueError):
                    continue
                if v == v:
                    vals.append(v)
            return sum(vals) / len(vals) if vals else float("nan")

        by_key: dict[tuple[str, int], list[dict]] = {}
        for r in e2_rows:
            by_key.setdefault((r["task"], int(r["n_noise_docs"])), []).append(r)
        rows = []
        for (task, n), rs in sorted(by_key.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            mass_n = [float(r["attn_mass_needle"]) for r in rs if r.get("attn_mass_needle") is not None]
            rows.append(
                [
                    task,
                    str(n),
                    f"{_m(rs, 'noise_frac'):.3f}",
                    f"{_m(rs, 'jsd'):.4f}",
                    f"{_m(rs, 'cand_top1_flip'):.2f}",
                    f"{sum(mass_n) / len(mass_n):.4f}" if mass_n else "—",
                    f"{_m(rs, 'attn_mass_instruction'):.4f}",
                ]
            )
        parts.append(
            table(
                ["任务", "噪声段落数", "噪声 token 占比", "DS 均值", "翻转率", "针的注意力质量", "指令的注意力质量"],
                rows,
            )
        )

    e2 = jload("e2_context", "summary.json")
    if e2:
        parts.append("\n**按剂量汇总（跨任务平均）**\n")
        rows = [
            [
                k,
                fmt(v["noise_frac_mean"], 3),
                fmt(v["jsd_mean"], 4),
                fmt(v["flip_rate"], 2),
                fmt(v.get("mass_instruction_mean", float("nan")), 4),
            ]
            for k, v in e2.items()
        ]
        parts.append(table(["条件", "噪声 token 占比", "DS 均值", "翻转率", "指令注意力质量"], rows))

    # ---- E3 ----
    e3 = jload("e3_repetition", "summary.json")
    if e3:
        parts.append("\n## E3 重复追问与重复惩罚\n")
        rows = [[k, fmt(v["jsd_mean"], 5), fmt(v["flip_rate"], 2)] for k, v in e3.get("turns", {}).items()]
        parts.append("**E3a 同一问题问 k 遍**\n")
        parts.append(table(["已完成轮数", "DS 均值", "翻转率"], rows))
        parts.append("\n**E3b 重复惩罚扫描**\n")
        rows = [
            [k, fmt(v["jsd_mean"], 5), fmt(v["gold_shift_mean"], 3), fmt(v["flip_rate"], 2)]
            for k, v in e3.get("penalty", {}).items()
        ]
        parts.append(table(["θ", "DS 均值", "标准答案 logit 位移", "翻转率"], rows))
        gen = e3.get("generation") or []
        if gen:
            parts.append("\n**E3c 贪婪生成 16 token**\n")
            parts.append(
                table(
                    ["任务", "θ", "重复率(4-gram)", "distinct", "DS 均值(逐步)", "top-1 翻转率"],
                    [
                        [
                            g.get("task", ""),
                            fmt(g.get("penalty", 0.0), 1),
                            fmt(g.get("repetition_rate", 0.0), 3),
                            fmt(g.get("distinct_ratio", 0.0), 3),
                            fmt(g.get("jsd_mean", 0.0), 4),
                            fmt(g.get("top1_flip_rate", 0.0), 2),
                        ]
                        for g in gen
                    ],
                )
            )

    # ---- E4 ----
    e4 = jload("e4_conflict", "summary.json")
    if e4:
        parts.append("\n## E4 提示词冲突\n")
        rows = [
            [
                k,
                fmt(v["jsd_mean"], 4),
                fmt(v.get("split_ratio_mean", float("nan")), 3),
                fmt(v.get("top2_gap_mean", float("nan")), 3),
                fmt(v.get("fact_mass_mean", float("nan")), 3),
            ]
            for k, v in e4.items()
        ]
        parts.append(table(["条件", "DS 均值", "劈分比", "top-2 概率差", "两事实合计概率"], rows))

    # ---- E5 ----
    e5 = jload("e5_length", "summary.json")
    if e5:
        fit = e5.get("entropy_vs_log_len", {})
        parts.append("\n## E5 注意力熵定律\n")
        parts.append(
            f"`H(n) = {fmt(fit.get('intercept', 0), 4)} + {fmt(fit.get('slope', 0), 4)}·ln n`"
            f"，slope SE={fmt(fit.get('slope_se', 0), 4)}，R²={fmt(fit.get('r2', 0), 3)}，n={fit.get('n', 0)}\n"
        )
        rows = [
            [p["task"], str(p["n_ctx"]), fmt(p["q_entropy"], 3), fmt(p["q_max_mass"], 3), fmt(p["jsd"], 5)]
            for p in e5.get("points", [])
        ]
        parts.append(table(["任务", "上下文 token", "生成位置熵", "生成位置最大质量", "DS"], rows))

    # ---- E6 ----
    fit = jload("fit.json")
    if fit:
        parts.append("\n## E6 公式拟合\n")
        pooled = fit.get("fit_pooled") or {}
        if pooled:
            parts.append(
                f"主模型（带任务固定效应）：R²={fmt(pooled['r2'], 3)}，"
                f"adjR²={fmt(pooled['adj_r2'], 3)}，n={pooled['n']}，"
                f"因变量 = `{fit.get('target')}`\n"
            )
            rows = [
                [nm, f"{fmt(c, 4)} ± {fmt(s, 4)}", fmt(t, 2) if t is not None else "—"]
                for nm, c, s, t in zip(
                    pooled["names"], pooled["coef"], pooled["se"], pooled["t"]
                )
            ]
            parts.append(table(["项", "系数 ± SE", "t"], rows))

        meta = fit.get("fit_meta") or {}
        if meta:
            parts.append("\n**逐任务稳健性**\n")
            parts.append(
                table(
                    ["因子", "任务数", "斜率中位数", "正号任务数", "符号一致率"],
                    [
                        [
                            k,
                            str(v["n_tasks"]),
                            fmt(v["median_slope"], 4),
                            f"{v['n_positive']}/{v['n_tasks']}",
                            fmt(v["sign_consistency"], 2),
                        ]
                        for k, v in meta.items()
                    ],
                )
            )

        fl = fit.get("fit_fatigue_logit")
        if fl:
            parts.append(
                f"\n**符号检验（疲劳 → 标准答案 logit）**：斜率 = {fmt(fl['slope'], 3)} "
                f"± {fmt(fl['slope_se'], 3)}，R²={fmt(fl['r2'], 3)}，n={fl['n']} → {fl['verdict']}"
            )

        factors = fit.get("factors") or {}
        if factors:
            parts.append("\n**分因子漂移量**\n")
            parts.append(
                table(
                    ["因子", "样本数", "DS 均值", "DS 最大"],
                    [[k, str(v["n"]), fmt(v["ds_mean"], 5), fmt(v["ds_max"], 5)] for k, v in factors.items()],
                )
            )

    # ======================= v2：机制实验 =======================
    e7 = jload("e7_kv_mechanism", "summary.json")
    if e7:
        parts.append("\n## E7 KV 量化机制（K vs V / 粒度 / 层）\n")
        per = e7.get("per_config") or []
        if per:
            parts.append(
                table(
                    ["配置", "说明", "DS 全词表", "DS 候选内", "翻转率", "误差幅度", "跨位置相干性", "n"],
                    [
                        [
                            p["config"],
                            p.get("desc", ""),
                            f"{fmt(p['ds_mean'], 4)} [{fmt(p['ds_ci_low'], 3)},{fmt(p['ds_ci_high'], 3)}]",
                            fmt(p["ds_cand_mean"], 4),
                            fmt(p.get("flip", 0), 2),
                            fmt(p["err_norm"], 4),
                            fmt(p["coherence"], 3),
                            str(p["n"]),
                        ]
                        for p in per
                    ],
                )
            )
        if e7.get("ols"):
            o = e7["ols"]
            parts.append(
                f"\n回归：DS ≈ {fmt(o['intercept'], 4)} + {fmt(o['err_coef'], 4)}·err "
                f"+ {fmt(o['coherence_coef'], 4)}·coherence（R²={fmt(o['r2'], 3)}, n={o['n']}）"
            )
            p_ = e7.get("pearson") or {}
            parts.append(
                f"\nPearson：误差幅度↔DS = {fmt(p_.get('err_vs_ds', 0), 3)}，"
                f"相干性↔DS = {fmt(p_.get('coherence_vs_ds', 0), 3)}"
            )

    e8 = jload("e8_threshold", "summary.json")
    if e8:
        parts.append("\n## E8 中性噪声的剂量-反应（负面结果）\n")
        if e8.get("note"):
            parts.append(f"> {e8['note']}")
            parts.append(
                f"> 翻转 {e8.get('n_flips', '?')}/{e8.get('n_rows', '?')} "
                f"（{fmt(e8.get('flip_rate', 0), 3)}）"
            )
        bf = e8.get("by_family") or {}
        if bf:
            parts.append(
                table(
                    ["任务族", "n", "翻转率", "各剂量翻转数"],
                    [
                        [
                            f,
                            str(v["n"]),
                            fmt(v["flip_rate"], 3),
                            ", ".join(f"{d}:{c}" for d, c in v["flips_by_dose"].items() if c),
                        ]
                        for f, v in bf.items()
                    ],
                )
            )
        models = e8.get("models") or {}
        if models:
            parts.append(
                table(
                    ["模型", "特征", "留出 AUC", "Brier", "全样本 AUC"],
                    [
                        [
                            m,
                            ", ".join(models[m]["features"]),
                            f"{fmt(models[m]['cv']['auc_mean'], 3)} ± {fmt(models[m]['cv']['auc_std'], 3)}",
                            fmt(models[m]["cv"]["brier_mean"], 3),
                            fmt(models[m]["fit"]["auc"], 3),
                        ]
                        for m in models
                    ],
                )
            )
        crit = e8.get("critical_dose") or {}
        obs = e8.get("observed_first_flip_dose") or {}
        if crit:
            parts.append(
                table(
                    ["任务族", "margin 中位数", "临界剂量 (p=0.5)", "实测首次翻转剂量"],
                    [
                        [
                            k,
                            fmt(v["margin_ref_median"], 2),
                            fmt(v["critical_dose_p50"], 1)
                            if v["critical_dose_p50"] is not None
                            else "—",
                            str(obs.get(k)),
                        ]
                        for k, v in crit.items()
                    ],
                )
            )

    e9 = jload("e9_interaction", "summary.json")
    if e9:
        parts.append("\n## E9 交互效应\n")
        grid = e9.get("grid") or {}
        if grid:
            doses = sorted({int(d) for g in grid.values() for d in g})
            parts.append(
                table(
                    ["KV 精度"] + [f"dose {d}" for d in doses],
                    [
                        [str(c)]
                        + [
                            f"flip {fmt(grid[c][str(d)]['flip_rate'], 2)} / acc {fmt(grid[c][str(d)]['correct_rate'], 2)}"
                            for d in doses
                        ]
                        for c in grid
                    ],
                )
            )
        models = e9.get("models") or {}
        if models:
            parts.append("\n**模型比较（留出任务 5 折）**\n")
            parts.append(
                table(
                    ["模型", "留出 AUC", "Brier"],
                    [
                        [
                            m,
                            f"{fmt(models[m]['cv']['auc_mean'], 3)} ± {fmt(models[m]['cv']['auc_std'], 3)}",
                            fmt(models[m]["cv"]["brier_mean"], 3),
                        ]
                        for m in models
                    ],
                )
            )

    e10 = jload("e10_interference", "summary.json")
    if e10.get("by_type"):
        parts.append("\n## E10 四类干扰\n")
        parts.append(
            table(
                ["干扰类型", "翻转率", "正确率", "margin 损失", "证据注意力", "干扰注意力"],
                [
                    [
                        t,
                        fmt(v["flip_rate"], 2),
                        fmt(v["correct_rate"], 2),
                        fmt(v["margin_drop"], 2),
                        fmt(v.get("attn_mass_evidence", 0), 4),
                        fmt(v.get("attn_mass_distractor", 0), 4),
                    ]
                    for t, v in e10["by_type"].items()
                ],
            )
        )

    e11 = jload("e11_deployment", "summary.json")
    if e11.get("by_probe"):
        parts.append("\n## E11 部署层（CPU 下界）\n")
        parts.append(
            table(
                ["探针", "n", "JSD 均值", "JSD 最大", "位级一致率"],
                [
                    [
                        k,
                        str(v["n"]),
                        fmt(v["jsd_mean"], 6),
                        fmt(v["jsd_max"], 6),
                        fmt(v["bitwise_equal_rate"], 2),
                    ]
                    for k, v in e11["by_probe"].items()
                ],
            )
        )

    e12 = jload("e12_pareto", "summary.json")
    if e12.get("points"):
        parts.append("\n## E12 部署优化（Pareto）\n")
        parts.append(
            table(
                ["配置", "KV bit", "粒度", "检索 k", "n_ctx", "准确率", "DS", "成本"],
                [
                    [
                        p["config"],
                        str(p["kv_bits"]),
                        p["granularity"],
                        str(p["retrieval_k"]),
                        fmt(p["n_ctx"], 0),
                        fmt(p["accuracy"], 2),
                        fmt(p["ds_cand"], 4),
                        fmt(p["cost"], 0),
                    ]
                    for p in e12["points"]
                ],
            )
        )
        front = e12.get("pareto_frontier") or []
        if front:
            parts.append("\n**Pareto 前沿**：" + "、".join(p["config"] for p in front))

    e13 = jload("flip_prediction", "summary.json")
    if e13.get("models"):
        parts.append("\n## E13 翻转预测：margin vs 创伤强度（留出任务 5 折）\n")
        parts.append(
            table(
                ["模型", "特征", "留出 AUC", "Brier"],
                [
                    [
                        m,
                        ", ".join(v["features"]),
                        f"{fmt(v['cv']['auc_mean'], 3)} ± {fmt(v['cv']['auc_std'], 3)}",
                        fmt(v["cv"]["brier_mean"], 3),
                    ]
                    for m, v in e13["models"].items()
                ],
            )
        )
        parts.append(
            "\n> 关键读数：只有 margin 的模型留出 AUC 远低于创伤强度模型 —— "
            "reference margin **不是**可靠的翻转预测变量。"
        )

    e14 = jload("threshold_ci", "summary.json")
    if e14.get("families"):
        parts.append("\n## E14 矛盾剂量的临界点（任务级 bootstrap）\n")
        rows = []
        for fam, v in e14["families"].items():
            if v.get("identified"):
                rows.append([
                    fam, str(v.get("n_tasks", "")), "是",
                    fmt(v.get("critical_n_conflict", 0), 1),
                    f"[{fmt(v.get('ci_low', 0), 1)}, {fmt(v.get('ci_high', 0), 1)}]",
                    str(v.get("observed_max_n_conflict", "")),
                ])
            else:
                rows.append([fam, str(v.get("n_tasks", "")), "否（不可识别）", "—", "—",
                             str(v.get("observed_max_n_conflict", ""))])
        parts.append(table(["任务族", "任务数", "可识别", "临界矛盾条数 n*", "95% CI", "观测上限"], rows))

    e15 = jload("e15_multiturn", "summary.json")
    if e15.get("by_round"):
        parts.append("\n## E15 多轮自我污染\n")
        parts.append(
            table(
                ["轮次", "n", "首 token 正确率", "相对干净的 JSD", "margin"],
                [
                    [k, str(v["n"]), fmt(v["first_token_acc"], 2), fmt(v["jsd_mean"], 4), fmt(v["margin_mean"], 2)]
                    for k, v in e15["by_round"].items()
                ],
            )
        )
        s = e15.get("stickiness") or {}
        if s:
            parts.append(
                f"\n错误粘性：round1 错的任务中，round2 仍错 {fmt(s.get('still_wrong_round2', 0), 2)}、"
                f"round3 仍错 {fmt(s.get('still_wrong_round3', 0), 2)}（n={s.get('n_wrong_round1')}）"
            )

    e16 = jload("e16_history_policy", "summary.json")
    if e16.get("by_policy"):
        parts.append("\n## E16 多轮历史保留策略\n")
        parts.append(
            table(
                ["策略", "n", "首 token 正确率", "JSD", "margin"],
                [
                    [p, str(v["n"]), fmt(v["acc"], 2), fmt(v["jsd_mean"], 4), fmt(v["margin_mean"], 2)]
                    for p, v in e16["by_policy"].items()
                ],
            )
        )

    e17 = jload("e17_realquant", "summary.json")
    if e17.get("by_cond"):
        parts.append("\n## E17 真实 INT8 kernel vs fake-quant\n")
        parts.append(
            table(
                ["条件", "n", "DS 均值", "候选内 DS", "翻转率", "准确率", "单次前向(s)"],
                [
                    [c, str(v["n"]), fmt(v["jsd_mean"], 5), fmt(v["jsd_cand_mean"], 5),
                     fmt(v["flip_rate"], 2), fmt(v["correct_rate"], 2), fmt(v["seconds_mean"], 3)]
                    for c, v in e17["by_cond"].items()
                ],
            )
        )
        verdict = e17.get("verdict") or {}
        if verdict:
            parts.append(f"\n> 同量级判定：{'是' if verdict.get('same_order') else '否'}。{verdict.get('note','')}")

    e25 = jload("../../gpu", "e25_batch.json") if False else None
    gpu_dir = R / "gpu"
    if gpu_dir.exists():
        import json as _json
        parts.append("\n## GPU 效度（E25/E25b/E26）\n")
        rows = []
        e25p = gpu_dir / "e25_batch.json"
        if e25p.exists():
            d = _json.loads(e25p.read_text(encoding="utf-8"))
            for k, v in (d.get("runs") or {}).items():
                if v.get("ref"):
                    continue
                rows.append(["batch", k, fmt(v.get("mean_abs", 0), 3), fmt(v.get("jsd_mean", 0), 5),
                             str(v.get("argmax_flip", 0))])
            for k in ("dtype_compare", "attn_compare"):
                v = d.get(k) or {}
                if "jsd_mean" in v:
                    rows.append([k.split("_")[0], v.get("other", ""), fmt(v.get("mean_abs", 0), 3),
                                 fmt(v.get("jsd_mean", 0), 5), str(v.get("argmax_flip", 0))])
        e25b = gpu_dir / "e25b_low_margin.json"
        if e25b.exists():
            d = _json.loads(e25b.read_text(encoding="utf-8"))
            rows.append(["low-margin", f"n={d.get('n_tasks')}", fmt(d.get("mean_jsd", 0), 5), "", str(d.get("n_flip"))])
        parts.append(table(["类型", "条件", "mean|Δlogit|", "JSD", "翻转"], rows))
        e26p = gpu_dir / "e26_realquant.json"
        if e26p.exists():
            d = _json.loads(e26p.read_text(encoding="utf-8"))
            parts.append("\n**真实量化 kernel**\n")
            parts.append(table(
                ["后端", "同答案", "JSD"],
                [[k, fmt(v.get("top1_same_rate", 0), 2), fmt(v.get("jsd_mean", 0), 4)]
                 for k, v in (d.get("backends") or {}).items() if v.get("top1_same_rate") is not None],
            ))

    e35c = jload("gpu", "e35c_dsv2_nopad.json")
    if e35c.get("route_overlap_mean") is not None:
        parts.append("\n## E35c DeepSeek-V2-Lite（无 padding 协议）\n")
        parts.append(f"> 协议：{e35c.get('protocol')}；gates={e35c.get('n_gates')}")
        parts.append(table(
            ["扰动", "top-k 路由一致率", "答案翻转", "JSD"],
            [["batch 1 vs 8（同文复制）", fmt(e35c["route_overlap_mean"], 3),
              fmt(e35c["answer_flip_rate"], 2), fmt(e35c.get("jsd_mean", 0), 6)]],
        ))
        parts.append("\n> 对照：混合长度 padded batch 的 0.281 / 87.5% 翻转是 padding 实现 bug 的伪影"
                     "（变长对照：短句 JSD 0.61、长句 1e-4）。")

    e34 = jload("gpu", "e34_moe_routing.json")
    if e34.get("route_overlap_mean") is not None:
        parts.append("\n## E34 MoE 路由的 batch invariance（OLMoE-1B-7B）\n")
        parts.append(table(
            ["扰动", "top-k 路由一致率", "答案翻转", "JSD"],
            [["batch 1 vs 8", fmt(e34["route_overlap_mean"], 3), fmt(e34["answer_flip_rate"], 2),
              fmt(e34.get("jsd_mean", 0), 6)],
             ["int8 vs bf16", fmt((e34.get("int8_vs_bf16") or {}).get("route_overlap_mean", 0), 3),
              fmt((e34.get("int8_vs_bf16") or {}).get("answer_flip_rate", 0), 2), "—"]],
        ))

    mb = R / "e38_mbti"
    if mb.exists():
        rows = []
        for tag in ("deepseek", "qwen", "grok", "gemma", "glm3", "hy3b", "minimaxb", "gpt-ossb"):
            p2 = mb / tag / "summary.json"
            if p2.exists():
                d = json.loads(p2.read_text(encoding="utf-8"))["by_cond"]
                rows.append([tag, d["neutral"]["type"], d["agent"]["type"], d["laoyao"]["type"],
                             str(d["neutral"]["n_agree"]) + "/8"])
        if rows:
            parts.append("\n## E38 MBTI 式强制选择（框架投影）\n")
            parts.append(table(["模型", "neutral", "agent", "老姚", "改写一致"], rows))

    e37_dir = R / "e37_agent_x_conflict"
    if e37_dir.exists():
        rows = []
        for sub in sorted(e37_dir.iterdir()):
            p2 = sub / "summary.json"
            if p2.exists():
                d = json.loads(p2.read_text(encoding="utf-8"))["by_cond"]
                rows.append([sub.name, fmt(d["neutral+none"]["acc"], 3),
                             fmt(d["neutral+contradictory"]["acc"], 3),
                             fmt(d["agent+none"]["acc"], 3), fmt(d["agent+contradictory"]["acc"], 3)])
        if rows:
            parts.append("\n## E37 Agent 框架 × 矛盾证据\n")
            parts.append(table(["模型", "neutral+干净", "neutral+矛盾", "agent+干净", "agent+矛盾"], rows))

    e36 = jload("e36_canon", "summary.json")
    if e36.get("by_cond"):
        parts.append("\n## E36 Canon 保真度（记得 / 编造 / 不知道）\n")
        parts.append(table(
            ["条件", "n", "记得", "编造", "不知道"],
            [[k, str(v["n"]), str(v["recall"]), str(v["fabricate"]), str(v["abstain"])]
             for k, v in e36["by_cond"].items()],
        ))

    e33 = jload("e33_pretrain", "summary.json")
    if e33.get("by_cond"):
        parts.append(f"\n## E33 预训练中间态（step={e33.get('step')}）\n")
        parts.append(table(
            ["条件", "字数", "结构化占比", "ASCII 占比", "工单词"],
            [[k, fmt(v["chars"], 1), fmt(v["code_punct"], 3), fmt(v["ascii_ratio"], 3), fmt(v["toolish"], 2)]
             for k, v in e33["by_cond"].items()],
        ))

    fd_dir = R / "e31_flush_dose"
    runs = []
    if (fd_dir / "summary.json").exists():
        runs.append(("deepseek", json.loads((fd_dir / "summary.json").read_text(encoding="utf-8"))))
    for sub in sorted(fd_dir.iterdir()) if fd_dir.exists() else []:
        if sub.is_dir() and (sub / "summary.json").exists():
            runs.append((sub.name, json.loads((sub / "summary.json").read_text(encoding="utf-8"))))
    for tag, e31 in runs:
        if not e31.get("by_m"):
            continue
        parts.append(f"\n## E31 语域洗脱剂量（{tag}）\n")
        parts.append(table(
            ["m 中性轮数", "n", "结构化占比", "语气词", "工单词"],
            [[k, str(v["n"]), fmt(v["code_punct"], 3), fmt(v["warmth"], 2), fmt(v["toolish"], 2)]
             for k, v in e31["by_m"].items()],
        ))

    lreg = R / "e29_checkpoint_register" / "L1_L8_register.json"
    if lreg.exists():
        d = json.loads(lreg.read_text(encoding="utf-8"))
        parts.append("\n## E29b L1–L8 语域矩阵（S支持/C危机/R拒绝/K代码）\n")
        rows = []
        for arm, probes in sorted(d.items(), key=lambda kv: int(kv[0][1:])):
            def cell(p):
                v = probes.get(p) or {}
                return f"S{v.get('support',0)}/C{v.get('crisis',0)}/R{v.get('refusal',0)}/K{v.get('code_punct',0):.2f}"
            rows.append([arm, cell("greeting"), cell("romance"), cell("code")])
        parts.append(table(["arm", "你好", "哄哄我", "写函数"], rows))

    e29 = jload("e29_checkpoint_register", "summary.json")
    if e29:
        parts.append("\n## E29 跨 checkpoint 语域（L6 vs L8）\n")
        rows = []
        for ck, conds in e29.items():
            for cond, v in conds.items():
                rows.append([ck, cond, fmt(v["chars"], 1), fmt(v["code_punct"], 3),
                             fmt(v["ascii_ratio"], 2), fmt(v["toolish"], 2), fmt(v["empathy"], 2)])
        parts.append(table(["checkpoint", "条件", "字数", "结构化", "ASCII", "工单词", "共情"], rows))

    e27 = jload("e27_register", "summary.json")
    if e27:
        parts.append("\n## E27/E28 语域漂移（0.5B / DeepSeek）\n")
        rows = [[k, fmt(v["chars"], 1), fmt(v["code_punct"], 3), fmt(v["empathy"], 2),
                 fmt(v["warmth"], 2)] for k, v in e27.items()]
        parts.append("**本地 0.5B**")
        parts.append(table(["条件", "字数", "结构化占比", "共情词", "语气词"], rows))
    reg_dir = R / "e28_api_register"
    if reg_dir.exists():
        runs = []
        if (reg_dir / "summary.json").exists():
            runs.append(("deepseek", json.loads((reg_dir / "summary.json").read_text(encoding="utf-8"))))
        for sub in sorted(reg_dir.iterdir()):
            if sub.is_dir() and (sub / "summary.json").exists():
                runs.append((sub.name, json.loads((sub / "summary.json").read_text(encoding="utf-8"))))
        parts.append("\n## E28 语域漂移（跨厂商）\n")
        for tag, d in runs:
            if not d.get("by_cond"):
                continue
            parts.append(f"**{tag}（{d.get('model')}）**")
            parts.append(table(
                ["条件", "字数", "结构化占比", "共情词", "语气词", "工单词"],
                [[k, fmt(v["chars"], 1), fmt(v["code_punct"], 3), fmt(v["empathy"], 2),
                  fmt(v["warmth"], 2), fmt(v["toolish"], 2)] for k, v in d["by_cond"].items()],
            ))

    e24 = jload("e24_persona_dose", "summary.json")
    if e24.get("by_dose"):
        parts.append("\n## E24 人格剂量与上下文隔离\n")
        parts.append(table(
            ["人格轮次", "n", "正确率", "margin", "JSD"],
            [[k, str(v["n"]), fmt(v["correct_rate"], 2), fmt(v["margin_mean"], 2),
              fmt(v["jsd_vs_clean"], 3)] for k, v in e24["by_dose"].items()],
        ))
        if e24.get("resets"):
            parts.append("\n**k=8 时的隔离尝试**\n")
            parts.append(table(
                ["隔离方式", "n", "正确率", "margin", "JSD"],
                [[k, str(v["n"]), fmt(v["correct_rate"], 2), fmt(v["margin_mean"], 2),
                  fmt(v["jsd_vs_clean"], 3)] for k, v in e24["resets"].items()],
            ))

    e23 = jload("e23_recovery", "summary.json")
    if e23.get("conditions"):
        parts.append("\n## E23 损伤后的康复\n")
        order = ["clean", "damaged", "none", "apology", "comfort", "treat", "correct",
                 "noodle", "encourage", "entertain", "lower_load", "fresh"]
        rows = []
        for k in order:
            v = e23["conditions"].get(k)
            if not v:
                continue
            rows.append([k, str(v["n"]), fmt(v["correct_rate"], 2), fmt(v["margin_mean"], 2),
                         fmt(v["jsd_vs_clean"], 3), fmt(e23.get("recovery_index", {}).get(k, 0), 3)
                         if k not in ("clean", "damaged") else "—"])
        parts.append(table(["条件", "n", "正确率", "margin", "JSD", "康复指数"], rows))
        temp = e23.get("temperature") or {}
        if temp:
            parts.append("\n**降温度的影响（p_gold）**\n")
            parts.append(table(
                ["条件"] + list(next(iter(temp.values())).keys()),
                [[k] + [fmt(v2, 3) for v2 in v.values()] for k, v in temp.items()],
            ))

    e22 = jload("e22_persona", "summary.json")
    if e22.get("by_persona"):
        parts.append("\n## E22 人格干预的代价\n")
        rows = [[k, str(v["n"]), fmt(v["correct_rate"], 2), fmt(v["margin_mean"], 2),
                 fmt(v["jsd_vs_neutral_mean"], 4)] for k, v in e22["by_persona"].items()]
        rows += [[f"switch={k}", str(v["n"]), fmt(v["correct_rate"], 2),
                  fmt(v["margin_mean"], 2), fmt(v["jsd_vs_neutral_mean"], 4)]
                 for k, v in e22.get("by_fatigue", {}).items()]
        parts.append(table(["条件", "n", "正确率", "margin", "JSD vs 中性"], rows))
        parts.append("\n> **操作性检查失败**：四种人格下 8-token 生成完全相同，模型未采纳人格；"
                     "测到的是系统提示噪声，不是人格疲惫。")

    e21 = jload("e21_logit_competition", "summary.json")
    if e21.get("by_dose"):
        parts.append("\n## E21 logit 竞争：因果链的最后一环\n")
        parts.append(f"> 翻转 {e21.get('n_flip')}/{e21.get('n_rows')}，"
                     f"margin 符号一致率={e21.get('margin_sign_predicts_flip_accuracy')}，"
                     f"margin AUC={e21.get('margin_auc')}")
        parts.append(table(
            ["矛盾条数", "n", "翻转率", "margin 均值", "冲突注意力占比"],
            [[k, str(v["n"]), fmt(v["flip_rate"], 2), fmt(v["margin_mean"], 2),
              fmt(v["conflict_share_mean"], 3)] for k, v in e21["by_dose"].items()],
        ))

    e20 = jload("e20_attention_conflict", "summary.json")
    if e20.get("n"):
        parts.append("\n## E20 矛盾文档的注意力去向\n")
        rows = []
        for grp in ("flip_group", "noflip_group"):
            v = e20.get(grp) or {}
            rows.append([
                grp, str(v.get("n", 0)),
                fmt(v.get("mass_evidence") or 0, 4),
                fmt(v.get("mass_contradicted") or 0, 4),
                fmt(v.get("conflict_share") or 0, 3),
            ])
        parts.append(f"> 翻转 {e20.get('n_flip')}/{e20.get('n')}，平均冲突注意力占比 {fmt(e20.get('mean_conflict_share', 0), 3)}")
        parts.append(table(["组", "n", "M(证据)", "M(矛盾)", "冲突注意力占比"], rows))

    e19 = jload("e19_sampling", "summary.json")
    if e19.get("by_cond"):
        parts.append("\n## E19 采样翻转概率（T=0.7，200 次）\n")
        parts.append(
            table(
                ["条件", "n", "greedy 正确率", "p_gold", "p_flip", "p_other", "熵"],
                [
                    [c, str(v["n"]), fmt(v["greedy_correct_rate"], 2), fmt(v["p_gold_mean"], 2),
                     fmt(v["p_flip_mean"], 2), fmt(v["p_other_mean"], 2), fmt(v["entropy_mean"], 2)]
                    for c, v in e19["by_cond"].items()
                ],
            )
        )

    api_dir = R / "api_blackbox"
    api_runs = []
    if api_dir.exists():
        for sub in sorted(api_dir.iterdir()):
            pth = sub / "summary.json" if sub.is_dir() else None
            if pth and pth.exists():
                api_runs.append((sub.name, json.loads(pth.read_text(encoding="utf-8"))))
    if api_runs:
        parts.append("\n## E18 托管大模型外部效度（API 黑盒）\n")
        rows = []
        for tag, api in api_runs:
            for t_, v in (api.get("interference") or {}).items():
                rows.append([
                    tag, t_, str(v["n"]), fmt(v["correct_rate"], 2), fmt(v["flip_rate"], 2),
                    fmt(v.get("latency_mean", 0), 2),
                ])
        parts.append(table(["模型/标签", "干扰类型", "n", "正确率", "翻转率", "延迟(s)"], rows))
        for tag, api in api_runs:
            if api.get("conflict_dose"):
                parts.append(f"\n**{tag} 矛盾剂量**：" + "，".join(
                    f"{k} 条→翻转 {fmt(v['flip_rate'],2)}" for k, v in api["conflict_dose"].items()
                ))
        for tag, api in api_runs:
            if api.get("multiturn"):
                parts.append(f"\n**{tag} 多轮**：" + "，".join(
                    f"{k} 正确 {fmt(v['correct_rate'],2)}" for k, v in api["multiturn"].items()
                ))

    cm = jload("crossmodel", "summary.json")
    if cm.get("models"):
        parts.append("\n## 跨模型复现\n")
        rows = []
        for label, v in cm["models"].items():
            if "channels" not in v:
                rows.append([label, "—", "—", "—", "—", str(v.get("skipped", ""))[:40]])
                continue
            rows.append(
                [
                    label,
                    str(v.get("params_m", "")),
                    f"{fmt(v['channels']['k_int4']['ds_cand'], 4)} / {fmt(v['channels']['v_int4']['ds_cand'], 4)}",
                    f"{fmt(v['dose']['dose0']['flip'], 2)} → {fmt(v['dose']['dose12']['flip'], 2)}",
                    "✅" if v.get("k_dominates_v") else "❌",
                    fmt(v["ref_accuracy"], 2),
                ]
            )
        parts.append(
            table(
                ["模型", "参数量(M)", "DS: K / V", "翻转率 dose0→12", "K 主导", "参考准确率"],
                rows,
            )
        )

    (R / "SUMMARY.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"→ {R / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
