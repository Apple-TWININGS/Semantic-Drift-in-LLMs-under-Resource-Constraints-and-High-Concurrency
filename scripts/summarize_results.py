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

    (R / "SUMMARY.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"→ {R / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
