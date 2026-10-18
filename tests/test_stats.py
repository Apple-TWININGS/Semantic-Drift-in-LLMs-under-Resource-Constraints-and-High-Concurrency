"""统计模块测试：logistic 恢复系数、CV、BH、bootstrap、临界剂量。"""

from __future__ import annotations

import numpy as np

from driftlab.stats import (
    bh_adjust,
    bootstrap_ci,
    cohens_d,
    critical_dose,
    cv_logistic,
    grouped_kfold,
    predict_logistic,
    fit_logistic,
    roc_auc,
)


def _synthetic_logistic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    eta = -1.0 + 1.5 * x[:, 0] - 2.0 * x[:, 1]
    p = 1 / (1 + np.exp(-eta))
    y = (rng.random(n) < p).astype(float)
    return x, y


def test_logistic_recovers_coefficients():
    x, y = _synthetic_logistic()
    fit = fit_logistic(x, y, names=["a", "b"])
    assert fit.converged
    assert abs(fit.coef[1] - 1.5) < 0.2
    assert abs(fit.coef[2] + 2.0) < 0.2
    assert fit.auc > 0.7


def test_predict_logistic_matches_probabilities():
    x, y = _synthetic_logistic(300, seed=1)
    fit = fit_logistic(x, y)
    p = predict_logistic(fit.coef, x)
    assert p.shape == (300,)
    assert ((p >= 0) & (p <= 1)).all()


def test_roc_auc_perfect_and_chance():
    assert roc_auc([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    # 全部并列 → 每个正负样本对的贡献都是 0.5
    assert abs(roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) - 0.5) < 1e-9


def test_grouped_kfold_no_group_leakage():
    groups = [f"t{i % 10}" for i in range(100)]
    for train, test in grouped_kfold(groups, k=5, seed=3):
        assert not (set(np.asarray(groups)[test]) & set(np.asarray(groups)[train]))


def test_cv_logistic_returns_finite_auc():
    x, y = _synthetic_logistic(600)
    groups = [f"t{i % 30}" for i in range(600)]
    res = cv_logistic(x, y, groups, "m", k=4)
    assert res.n_folds > 0
    assert 0.5 < res.auc_mean <= 1.0
    assert res.brier_mean >= 0


def test_bh_adjust_monotone_and_bounded():
    p = [0.001, 0.01, 0.02, 0.5]
    adj = bh_adjust(p)
    assert all(0 <= v <= 1 for v in adj)
    assert adj == sorted(adj)
    assert adj[0] <= 0.05


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(0)
    vals = rng.normal(loc=2.0, scale=0.5, size=300)
    point, lo, hi = bootstrap_ci(np.mean, vals, n_boot=500)
    assert lo < point < hi
    assert abs(point - 2.0) < 0.1
    assert lo < 2.0 < hi


def test_cohens_d_sign_and_scale():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 200)
    b = rng.normal(0.0, 1.0, 200)
    d = cohens_d(a, b)
    assert 0.7 < d < 1.3


def test_critical_dose_solves_logistic():
    names = ["intercept", "dose", "margin_ref"]
    coef = np.array([-2.0, 0.5, 0.3])  # logit = -2 + 0.5*d + 0.3*m
    d = critical_dose(coef, names, fixed={"margin_ref": 0.0})
    # logit=0 → 0 = -2 + 0.5*d → d = 4
    assert abs(d - 4.0) < 1e-9
    d2 = critical_dose(coef, names, fixed={"margin_ref": 2.0})
    # 0 = -2 + 0.5*d + 0.6 → d = 2.8
    assert abs(d2 - 2.8) < 1e-9
