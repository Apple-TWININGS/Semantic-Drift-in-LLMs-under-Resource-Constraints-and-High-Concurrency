"""漂移定律的回归拟合：把"公式"退化成可检验的统计模型。

论文要检验的是

    P(y_t|x_<t) = Softmax( QK^T/√d + α·E_quant + β·N_rag − γ·R_fatigue )

把它翻译成可观测的线性模型（漂移量 DS 由扰动项的大小决定）：

    DS ≈ a0 + a1·E_quant + a2·N_rag + a3·R_fatigue

并给出系数的 sign / 置信区间 / R²。**符号是否与假设一致**比数值大小更重要：
若 a1、a2 显著为正，说明"数值创伤"和"上下文淹没"确实各自独立地把分布推离参考点；
若 a3 为正且目标词 logit 位移为负，说明"重复惩罚"沿着"压掉高概率词"的路径制造漂移。

只依赖 numpy：OLS + 标准化系数 + bootstrap 置信区间，避免额外依赖。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

FEATURES = ("E_attn", "E_other", "N_rag", "R_fatigue")


@dataclass
class FitResult:
    targets: str
    names: list[str]
    coef: list[float]
    se: list[float]
    t: list[float]
    ci_low: list[float]
    ci_high: list[float]
    r2: float
    adj_r2: float
    n: int
    intercept: float

    def as_dict(self) -> dict:
        return asdict(self)

    def pretty(self) -> str:
        lines = [f"[{self.targets}] n={self.n}  R²={self.r2:.3f}  adjR²={self.adj_r2:.3f}"]
        lines.append(f"  intercept = {self.intercept:+.4f}")
        for nm, b, se, t, lo, hi in zip(
            self.names, self.coef, self.se, self.t, self.ci_low, self.ci_high
        ):
            lines.append(
                f"  {nm:>10} = {b:+.4f} ± {se:.4f}  t={t:+.2f}  95%CI[{lo:+.4f},{hi:+.4f}]"
            )
        return "\n".join(lines)


def design_matrix(rows: Sequence[Mapping[str, float]], features: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(r.get(f, 0.0)) for f in features] for r in rows], dtype=np.float64)


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """带截距的 OLS；返回 (beta, 标准误, r2, adj_r2)。"""
    n = X.shape[0]
    D = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ beta
    dof = max(1, n - D.shape[1])
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.pinv(D.T @ D)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1e-12
    r2 = 1.0 - ss_res / ss_tot
    adj = 1.0 - (1.0 - r2) * (n - 1) / dof if n > D.shape[1] else float("nan")
    return beta, se, r2, adj


def fit_linear(
    rows: Sequence[Mapping[str, float]],
    target: str = "jsd",
    features: Sequence[str] = FEATURES,
    *,
    bootstrap: int = 400,
    seed: int = 7,
) -> FitResult:
    rows = [r for r in rows if np.isfinite(float(r.get(target, np.nan)))]
    X = design_matrix(rows, features)
    y = np.asarray([float(r[target]) for r in rows], dtype=np.float64)
    beta, se, r2, adj = ols(X, y)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(bootstrap):
        idx = rng.integers(0, len(y), len(y))
        try:
            b, *_ = ols(X[idx], y[idx])
            boots.append(b)
        except np.linalg.LinAlgError:
            continue
    boots = np.asarray(boots) if boots else np.asarray([beta])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return FitResult(
        targets=target,
        names=list(features),
        coef=[float(v) for v in beta[1:]],
        se=[float(v) for v in se[1:]],
        t=[float(b / s) if s > 0 else float("nan") for b, s in zip(beta[1:], se[1:])],
        ci_low=[float(v) for v in lo[1:]],
        ci_high=[float(v) for v in hi[1:]],
        r2=r2,
        adj_r2=adj,
        n=len(y),
        intercept=float(beta[0]),
    )


def fit_per_group(
    rows: Sequence[Mapping[str, float]],
    group_key: str,
    target: str = "jsd",
    features: Sequence[str] = FEATURES,
) -> dict[str, FitResult]:
    groups: dict[str, list[Mapping[str, float]]] = {}
    for r in rows:
        groups.setdefault(str(r.get(group_key, "?")), []).append(r)
    return {g: fit_linear(rs, target=target, features=features) for g, rs in groups.items()}


# --------------------------------------------------------------------------- #
# 从原始 JSONL 行构造回归表
# --------------------------------------------------------------------------- #
def features_from_rows(rows: Iterable[Mapping[str, float]]) -> list[dict[str, float]]:
    """把实验记录换算成三个无量纲解释变量。

    - E_attn    : 进入 **QK^T 指数通道** 的相对扰动（q/k 权重 + q/k 激活 + KV）；0 表示 fp32；
    - E_other   : 只在 softmax 之后起作用的扰动（v/o 投影权重）；
    - N_rag     : 噪声 token 占上下文的比例 |D_rag| / (|D_rag|+|N|+|Q|)；
    - R_fatigue : 重复压力（nats）= 已完成重复轮数 + ln(重复惩罚系数)。

    把 E_quant 拆成 E_attn / E_other 是本仓库最重要的一个测量决定：
    **同样幅度的误差，进入 softmax 指数通道的和不进入的，漂移效应差一个量级。**
    """
    out = []
    for r in rows:
        eq = (
            float(r.get("weight_rel_err", 0.0))
            + float(r.get("act_rel_err", 0.0))
            + float(r.get("kv_rel_err", 0.0))
        )
        e_attn = (
            float(r.get("w_qk_rel_err", 0.0))
            + float(r.get("act_rel_err", 0.0))
            + float(r.get("kv_rel_err", 0.0))
        )
        e_other = float(r.get("w_vo_rel_err", 0.0))
        n_ctx = float(r.get("n_ctx", 0) or 0)
        n_noise = float(r.get("n_noise_tokens", 0) or 0)
        n_rag = n_noise / n_ctx if n_ctx > 0 else 0.0
        turns = float(r.get("repeat_turns", 0) or 0)
        penalty = float(r.get("penalty", 1.0) or 1.0)
        rfat = turns + float(np.log(max(penalty, 1.0)))
        out.append(
            {
                "E_attn": e_attn,
                "E_other": e_other,
                "N_rag": n_rag,
                "R_fatigue": rfat,
                "jsd": float(r.get("jsd", np.nan)),
                "jsd_cand": float(r.get("jsd_cand", np.nan))
                if r.get("jsd_cand") is not None
                else float("nan"),
                "gold_logit_shift": float(r.get("target_logit_shift", np.nan)),
                "task": r.get("task", "?"),
                "factor": r.get("factor", "?"),
            }
        )
    return out


def summarize_fit(fits: Mapping[str, FitResult]) -> dict[str, dict]:
    return {k: v.as_dict() for k, v in fits.items()}
