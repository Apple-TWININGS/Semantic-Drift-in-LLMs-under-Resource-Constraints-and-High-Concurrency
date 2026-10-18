"""E6 · 把"公式"拟合出来（论文第 4 节）

原始假设（老父亲的版本）：

    P(y_t|x_<t) = Softmax( QK^T/√d + α·E_quant + β·N_rag − γ·R_fatigue )

本实验把它退化成可检验的线性漂移模型，但**把 E_quant 拆成两条通道**：

    DS ≈ a0 + a_attn·E_attn + a_other·E_other + a_rag·N_rag + a_fat·R_fatigue

- `E_attn`  = 进入 QK^T **指数通道**的扰动（q/k 权重 + q/k 激活舍入 + KV 量化）；
- `E_other` = 只在 softmax 之后起作用的扰动（v/o 投影权重）；
- `N_rag`   = 噪声 token 占上下文比例；
- `R_fatigue` = 重复轮数 + ln(重复惩罚系数)。

核心检验不是"R² 有多高"，而是**同样幅度的误差，走指数通道的系数是否显著大于不走的那条**
——这是"数值精度为什么专挑注意力下手"的直接证据。

另有两条辅助分析：
- 逐任务斜率与符号一致率（小样本下比 pooled 系数可靠）；
- 阈值分析：E2 里每条任务第一次出现 top-1 翻转时的噪声剂量与注意力质量
  （检验"漂移是阶跃而非线性"）。
"""

from __future__ import annotations

import json

import numpy as np

from common import results_path, say

from driftlab.fit import features_from_rows, fit_linear, ols
from driftlab.harness import load_jsonl

FEAT = ("E_attn", "E_other", "N_rag", "R_fatigue")
TARGET = "jsd_cand"


def load_all() -> list[dict]:
    rows: list[dict] = []
    for sub in ("e1_quant", "e2_context", "e3_repetition", "e4_conflict", "e5_length"):
        p = results_path(sub, "rows.jsonl")
        if p.exists():
            rows.extend(load_jsonl(p))
    return rows


def _fnum(v) -> float:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return out


def add_task_dummies(X: np.ndarray, tasks: list[str]) -> tuple[np.ndarray, list[str]]:
    names = sorted(set(tasks))
    cols = [np.asarray([1.0 if x == t else 0.0 for x in tasks]) for t in names[1:]]
    if not cols:
        return X, []
    return np.column_stack([X] + cols), [f"task={t}" for t in names[1:]]


def threshold_analysis() -> dict:
    """E2：每条任务第一次 top-1 翻转所需的噪声剂量。"""
    rows = load_jsonl(results_path("e2_context", "rows.jsonl"))
    out: dict[str, dict] = {}
    for task in sorted({r["task"] for r in rows}):
        rs = sorted([r for r in rows if r["task"] == task], key=lambda r: r["n_noise_docs"])
        flips = [r for r in rs if _fnum(r.get("cand_top1_flip")) > 0]
        if not flips:
            out[task] = {"first_flip_noise_docs": None, "note": "在 0-16 段噪声内未翻转"}
            continue
        f = flips[0]
        base = rs[0]  # 无噪声 reference 的注意力质量
        out[task] = {
            "first_flip_noise_docs": int(f["n_noise_docs"]),
            "n_ctx": int(f["n_ctx"]),
            "noise_frac": round(_fnum(f.get("noise_frac")), 3),
            "jsd": round(_fnum(f.get("jsd")), 4),
            "jsd_cand": round(_fnum(f.get("jsd_cand")), 4),
            "mass_instruction_at_flip": round(_fnum(f.get("attn_mass_instruction")), 4),
            "mass_instruction_ref": round(_fnum(base.get("attn_mass_instruction")), 4),
            "mass_needle_at_flip": (
                round(_fnum(f.get("attn_mass_needle")), 4)
                if "attn_mass_needle" in f
                else None
            ),
        }
    return out


def main() -> None:
    rows = load_all()
    feat = features_from_rows(rows)
    for r_src, r in zip(rows, feat):
        ds = _fnum(r.get("jsd_cand"))
        r["ds"] = ds if np.isfinite(ds) else _fnum(r_src.get("jsd"))

    out: dict = {
        "target": TARGET,
        "features": list(FEAT),
        "n_rows": len(feat),
        "fit_pooled": None,
        "fit_per_task": {},
        "fit_meta": {},
        "fit_channel_test": None,
        "fit_fatigue_logit": None,
        "thresholds": threshold_analysis(),
        "factors": {},
    }

    pooled = [r for r in feat if np.isfinite(r["ds"])]
    say(f"可用样本 {len(pooled)} 条（因变量 = {TARGET}，缺失时回退 jsd）")

    # ---- 1) 四通道主模型（带任务固定效应）----
    X = np.asarray([[r[f] for f in FEAT] for r in pooled])
    y = np.asarray([r["ds"] for r in pooled])
    Xd, dummy_names = add_task_dummies(X, [r["task"] for r in pooled])
    beta, se, r2, adj = ols(Xd, y)
    out["fit_pooled"] = {
        "names": list(FEAT) + dummy_names,
        "coef": np.round(beta[1:], 6).tolist(),
        "se": np.round(se[1:], 6).tolist(),
        "t": [round(float(b / s), 3) if s > 0 else None for b, s in zip(beta[1:], se[1:])],
        "intercept": round(float(beta[0]), 6),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj), 4),
        "n": int(len(y)),
    }
    say(
        "主模型 R²={:.3f}  a_attn={:+.4f}  a_other={:+.4f}  a_rag={:+.4f}  a_fat={:+.4f}".format(
            r2, beta[1], beta[2], beta[3], beta[4]
        )
    )

    # ---- 2) 通道对比：只用量化行（E2/E3 的干扰项都为 0）----
    quant_rows = [r for r in pooled if r["factor"] == "quant"]
    if len(quant_rows) >= 10:
        Xq = np.asarray([[r["E_attn"], r["E_other"]] for r in quant_rows])
        yq = np.asarray([r["ds"] for r in quant_rows])
        Xqd, dnames = add_task_dummies(Xq, [r["task"] for r in quant_rows])
        bq, sq, r2q, _ = ols(Xqd, yq)
        out["fit_channel_test"] = {
            "names": ["E_attn", "E_other"] + dnames,
            "coef": np.round(bq[1:3], 5).tolist(),
            "se": np.round(sq[1:3], 5).tolist(),
            "r2": round(float(r2q), 4),
            "n": int(len(yq)),
            "hypothesis": "a_attn > a_other：进入 softmax 指数通道的误差影响更大",
            "verdict": "系数方向符合假设，但共线性强，不作为主要证据"
            if bq[1] > bq[2]
            else "未证实",
        }
        say(
            f"通道回归（仅量化样本 n={len(yq)}，共线性强、仅供参考）："
            f"a_attn={bq[1]:+.4f}, a_other={bq[2]:+.4f}"
        )

    # ---- 3) 逐任务拟合 + 符号一致率 ----
    slopes: dict[str, list[float]] = {f: [] for f in FEAT}
    for task in sorted({r["task"] for r in pooled}):
        sub = [r for r in pooled if r["task"] == task]
        if len(sub) < 10:
            continue
        res = fit_linear(sub, target="ds", features=FEAT, bootstrap=200)
        out["fit_per_task"][task] = res.as_dict()
        for nm, c in zip(res.names, res.coef):
            slopes[nm].append(float(c))
        say(
            f"  {task:<14} n={res.n:<3} R²={res.r2:.3f} "
            + " ".join(f"{nm}={c:+.4f}" for nm, c in zip(res.names, res.coef))
        )

    for nm, vals in slopes.items():
        if not vals:
            continue
        arr = np.asarray(vals)
        out["fit_meta"][nm] = {
            "n_tasks": int(arr.size),
            "mean_slope": round(float(arr.mean()), 6),
            "median_slope": round(float(np.median(arr)), 6),
            "n_positive": int((arr > 0).sum()),
            "sign_consistency": round(float(max((arr > 0).mean(), (arr < 0).mean())), 3),
        }
    say(
        "逐任务符号一致率："
        + ", ".join(f"{k}={v['n_positive']}/{v['n_tasks']} 正" for k, v in out["fit_meta"].items())
    )

    # ---- 4) 符号检验：疲劳是否压掉标准答案 ----
    def _fit_shift(factors: tuple[str, ...]) -> dict | None:
        shifts = []
        for r_src, r in zip(rows, feat):
            if r["factor"] not in factors or r["R_fatigue"] <= 0:
                continue
            v = _fnum(r_src.get("target_logit_shift"))
            if np.isfinite(v):
                shifts.append((r["R_fatigue"], v))
        if len(shifts) < 6:
            return None
        Xp = np.asarray([[a] for a, _ in shifts])
        yp = np.asarray([b for _, b in shifts])
        b, s, r2p, _ = ols(Xp, yp)
        return {
            "slope": round(float(b[1]), 4),
            "slope_se": round(float(s[1]), 4),
            "intercept": round(float(b[0]), 4),
            "r2": round(float(r2p), 4),
            "n": int(len(yp)),
            "verdict": "符合预期" if b[1] < 0 else "与预期相反",
        }

    penalty_fit = _fit_shift(("penalty",))
    repeat_fit = _fit_shift(("repeat",))
    out["fit_penalty_logit"] = penalty_fit
    out["fit_repeat_logit"] = repeat_fit
    if penalty_fit:
        say(
            f"惩罚扫描：Δlogit(t*) 对 lnθ 的斜率={penalty_fit['slope']:+.3f} "
            f"(se={penalty_fit['slope_se']:.3f}, R²={penalty_fit['r2']:.3f}, n={penalty_fit['n']}) "
            + ("✓ 符合预期（惩罚压掉标准答案）" if penalty_fit["slope"] < 0 else "✗ 与预期相反")
        )
    if repeat_fit:
        say(
            f"重复轮次：Δlogit(t*) 对疲劳的斜率={repeat_fit['slope']:+.3f} "
            f"(se={repeat_fit['slope_se']:.3f}, n={repeat_fit['n']})——"
            "描述性结果，方向取决于任务"
        )

    # ---- 5) 分因子均值 ----
    for factor in ("quant", "context", "repeat", "penalty", "conflict", "length"):
        sub = [r for r in pooled if r["factor"] == factor]
        if not sub:
            continue
        out["factors"][factor] = {
            "n": len(sub),
            "ds_mean": round(float(np.nanmean([r["ds"] for r in sub])), 6),
            "ds_max": round(float(np.nanmax([r["ds"] for r in sub])), 6),
        }

    path = results_path("fit.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    say("E6 完成 → " + str(path))


if __name__ == "__main__":
    main()
