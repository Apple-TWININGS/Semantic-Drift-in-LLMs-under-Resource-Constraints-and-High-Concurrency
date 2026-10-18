"""回归拟合与任务候选集的自检。"""

from __future__ import annotations

import numpy as np

from driftlab.fit import features_from_rows, fit_linear, ols
from driftlab.tasks import BASE_TASKS, NEEDLE_TASKS, all_tasks, candidate_ids


# --------------------------------------------------------------------------- #
# OLS
# --------------------------------------------------------------------------- #
def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    true = np.array([0.5, 2.0, -1.0, 0.25])  # intercept + 3 coefs
    D = np.column_stack([np.ones(len(X)), X])
    y = D @ true + rng.normal(scale=0.01, size=len(X))
    beta, se, r2, adj = ols(X, y)
    assert np.allclose(beta, true, atol=0.01)
    assert r2 > 0.999
    assert (se > 0).all()


def test_fit_linear_bootstrap_ci_covers_truth():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=(n, 2))
    y = 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1] + rng.normal(scale=0.05, size=n)
    rows = [{"jsd": float(y[i]), "E_quant": float(x[i, 0]), "N_rag": float(x[i, 1]), "R_fatigue": 0.0}
            for i in range(n)]
    res = fit_linear(rows, target="jsd", features=("E_quant", "N_rag"), bootstrap=100)
    assert abs(res.coef[0] - 2.0) < 0.1
    assert abs(res.coef[1] + 3.0) < 0.1
    assert res.ci_low[0] < 2.0 < res.ci_high[0]
    assert res.r2 > 0.99


def test_features_from_rows_units():
    rows = [
        {"weight_rel_err": 0.01, "act_rel_err": 0.02, "kv_rel_err": 0.03,
         "w_qk_rel_err": 0.005, "w_vo_rel_err": 0.004,
         "n_ctx": 100, "n_noise_tokens": 50,
         "repeat_turns": 0, "penalty": 1.0, "jsd": 0.1},
        {"penalty": 1.5, "repeat_turns": 0, "jsd": 0.1, "n_ctx": 10},
        {"repeat_turns": 3, "penalty": 1.0, "jsd": 0.1, "n_ctx": 10},
    ]
    feat = features_from_rows(rows)
    # E_attn = q/k 权重误差 + 激活舍入误差 + KV 误差（都进入 softmax 指数通道）
    assert abs(feat[0]["E_attn"] - (0.005 + 0.02 + 0.03)) < 1e-12
    assert abs(feat[0]["E_other"] - 0.004) < 1e-12
    assert abs(feat[0]["N_rag"] - 0.5) < 1e-12
    assert abs(feat[1]["R_fatigue"] - np.log(1.5)) < 1e-12
    assert abs(feat[2]["R_fatigue"] - 3.0) < 1e-12
    assert np.isnan(feat[1]["jsd_cand"])


# --------------------------------------------------------------------------- #
# 任务集
# --------------------------------------------------------------------------- #
class _CharTokenizer:
    """把每个字符当 token 的假 tokenizer：用来检查"候选首 token 冲突"检测。"""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_candidate_ids_flags_first_token_collision():
    from driftlab.tasks import Task

    # 数字串会被按字符切分 → 四个候选共享首 token "4"，必须报警
    task = Task(
        id="digit_probe",
        category="needle",
        user="密码是多少？",
        candidates=("4729", "4728", "4720", "4739"),
        gold=0,
    )
    ids, warns = candidate_ids(_CharTokenizer(), task)
    assert len(ids) == 4
    assert warns, "首 token 冲突必须被检测出来"
    assert len(set(ids)) < 4


def test_candidate_ids_no_warning_for_real_tasks():
    from driftlab.tasks import Task

    task = Task(
        id="word_probe",
        category="needle",
        user="口令是什么？",
        candidates=("蓝鲸", "红鲸", "灰鲸", "白鲸"),
        gold=0,
    )
    ids, warns = candidate_ids(_CharTokenizer(), task)
    assert not warns
    assert len(set(ids)) == 4


def test_all_tasks_well_formed():
    for task in all_tasks():
        assert task.category in {"fact", "needle", "arithmetic", "instruction"}
        assert len(task.candidates) == 4, task.id
        assert 0 <= task.gold < 4, task.id
        assert len(set(task.candidates)) == 4, task.id
        assert task.user.strip(), task.id


def test_needle_tasks_have_needle_text():
    from driftlab.tasks import NEEDLES

    for task in NEEDLE_TASKS:
        assert task.id in NEEDLES, task.id
        assert task.candidates[task.gold][0] in NEEDLES[task.id]


def test_base_tasks_unique_ids():
    ids = [t.id for t in BASE_TASKS + NEEDLE_TASKS]
    assert len(ids) == len(set(ids))
