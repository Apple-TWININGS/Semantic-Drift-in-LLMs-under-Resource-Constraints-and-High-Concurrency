"""统计工具：把小样本上的"看起来很强"变成"经得起检验"。

包含：IRLS logistic 回归、分组交叉验证、AUC/Brier、BH 多重比较校正、
bootstrap 置信区间、效应量、以及从 logistic 拟合里反解"临界剂量"。

只依赖 numpy —— 之所以不引 sklearn，是为了让"回归是怎么算的"完全可读。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 7,
) -> tuple[float, float, float]:
    """返回 (point, lo, hi)。statistic 接收数组返回标量。"""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(statistic(arr))
    rng = np.random.default_rng(seed)
    boots = [
        float(statistic(arr[rng.integers(0, arr.size, arr.size)])) for _ in range(n_boot)
    ]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """两组均值差的标准化效应量（合并标准差）。"""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.size < 2 or y.size < 2:
        return float("nan")
    sp = np.sqrt(((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / (x.size + y.size - 2))
    return float((x.mean() - y.mean()) / sp) if sp > 0 else float("nan")


def bh_adjust(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR 校正。"""
    p = np.asarray(list(pvalues), dtype=float)
    n = p.size
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # 单调化（从后往前累积最小）
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return [float(v) for v in out]


# --------------------------------------------------------------------------- #
# Logistic 回归（IRLS + 轻微 ridge，防止完全分离）
# --------------------------------------------------------------------------- #
@dataclass
class LogisticFit:
    coef: np.ndarray
    se: np.ndarray
    names: list[str]
    n: int
    n_pos: int
    auc: float
    brier: float
    converged: bool

    def as_dict(self) -> dict:
        return {
            "names": self.names,
            "coef": [round(float(c), 5) for c in self.coef],
            "se": [round(float(s), 5) for s in self.se],
            "n": self.n,
            "n_pos": self.n_pos,
            "auc": round(float(self.auc), 4),
            "brier": round(float(self.brier), 4),
            "converged": self.converged,
        }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(
    X: np.ndarray,
    y: Sequence[float],
    names: Sequence[str] | None = None,
    ridge: float = 1e-3,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> LogisticFit:
    """带截距的 logistic 回归；返回系数、标准误、AUC、Brier。"""
    X = np.asarray(X, float)
    y = np.asarray(list(y), float)
    D = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(D.shape[1])
    converged = False
    for _ in range(max_iter):
        eta = D @ beta
        p = _sigmoid(eta)
        W = np.clip(p * (1 - p), 1e-9, None)
        grad = D.T @ (y - p) - ridge * beta
        H = (D * W[:, None]).T @ D + ridge * np.eye(D.shape[1])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = D @ beta
    p = _sigmoid(eta)
    W = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.pinv((D * W[:, None]).T @ D + ridge * np.eye(D.shape[1]))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    nm = ["intercept"] + list(names or [f"x{i}" for i in range(X.shape[1])])
    return LogisticFit(
        coef=beta,
        se=se,
        names=nm,
        n=int(len(y)),
        n_pos=int(y.sum()),
        auc=roc_auc(p, y),
        brier=float(np.mean((p - y) ** 2)),
        converged=converged,
    )


def predict_logistic(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    D = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    return _sigmoid(D @ beta)


def roc_auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Mann-Whitney U 形式的 AUC，**并列值按平均秩计 0.5 分**。

    朴素实现（直接按 argsort 赋秩）在全并列时会给出 0 或 1；AUC 的定
    义要求并列贡献 0.5，因此这里先算平均秩。
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, float)
    n_pos = float((y > 0).sum())
    n_neg = float((y <= 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = s.size
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0  # 平均秩（1-based）
        i = j + 1

    rank_pos = float(ranks[y > 0].sum())
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# 分组交叉验证：按任务（而不是按样本）留出，避免同题泄漏
# --------------------------------------------------------------------------- #
def grouped_kfold(groups: Sequence[str], k: int = 5, seed: int = 7) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = [set(uniq[i::k]) for i in range(k)]
    g = np.asarray(groups)
    out = []
    for f in folds:
        test = np.array([x in f for x in g])
        out.append((np.where(~test)[0], np.where(test)[0]))
    return out


@dataclass
class CVResult:
    model: str
    auc_mean: float
    auc_std: float
    brier_mean: float
    acc_mean: float
    n_folds: int

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "auc_mean": round(self.auc_mean, 4),
            "auc_std": round(self.auc_std, 4),
            "brier_mean": round(self.brier_mean, 4),
            "acc_mean": round(self.acc_mean, 4),
            "n_folds": self.n_folds,
        }


def cv_logistic(
    X: np.ndarray,
    y: Sequence[float],
    groups: Sequence[str],
    name: str,
    k: int = 5,
    seed: int = 7,
) -> CVResult:
    """按任务分组做 K 折，返回留出集上的 AUC/Brier/准确率。"""
    y = np.asarray(list(y), float)
    aucs, briers, accs = [], [], []
    for train, test in grouped_kfold(groups, k, seed):
        if len(test) == 0:
            continue
        # 训练折必须两类都有；测试折若只有一类，AUC 无定义（跳过该折而不是记 nan）
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        fit = fit_logistic(X[train], y[train])
        p = predict_logistic(fit.coef, X[test])
        aucs.append(roc_auc(p, y[test]))
        briers.append(float(np.mean((p - y[test]) ** 2)))
        accs.append(float(np.mean((p > 0.5) == y[test])))
    if not aucs:
        return CVResult(name, float("nan"), float("nan"), float("nan"), float("nan"), 0)
    return CVResult(
        model=name,
        auc_mean=float(np.nanmean(aucs)),
        auc_std=float(np.nanstd(aucs)),
        brier_mean=float(np.nanmean(briers)),
        acc_mean=float(np.nanmean(accs)),
        n_folds=len(aucs),
    )


# --------------------------------------------------------------------------- #
# 临界剂量：从 logistic 拟合反解 P(flip)=0.5 对应的剂量
# --------------------------------------------------------------------------- #
def critical_dose(
    coef: np.ndarray,
    names: Sequence[str],
    dose_name: str = "dose",
    fixed: dict[str, float] | None = None,
    target_p: float = 0.5,
) -> float:
    """在其余自变量固定时，解出使 P(flip)=target_p 的剂量。

    模型：logit(p) = b0 + b_dose·dose + Σ b_j·x_j
    解：dose* = (logit(target_p) − b0 − Σ b_j x_j) / b_dose
    """
    fixed = dict(fixed or {})
    if dose_name not in names:
        return float("nan")
    idx = {n: i for i, n in enumerate(names)}
    b = np.asarray(coef, float)
    if names[0] == "intercept":
        b0 = b[0]
        beta = b[1:]
    else:  # 没有截距名（防御性）
        b0 = 0.0
        beta = b
    names_c = [n for n in names if n != "intercept"]
    accum = b0
    for nm, val in fixed.items():
        if nm in idx and nm != "intercept":
            accum += beta[names_c.index(nm)] * val
    bdose = beta[names_c.index(dose_name)]
    if abs(bdose) < 1e-12:
        return float("inf") if accum > 0 else 0.0
    logit_target = float(np.log(target_p / (1 - target_p)))
    return float((logit_target - accum) / bdose)
