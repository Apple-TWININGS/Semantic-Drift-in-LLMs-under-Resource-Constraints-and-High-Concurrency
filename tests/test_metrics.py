"""度量函数的数值性质测试（不加载模型，秒级）。"""

from __future__ import annotations

import math

import numpy as np
import torch

from driftlab.metrics import (
    attention_summary,
    jsd,
    kl,
    pair_mass,
    restricted_margin,
    restricted_top1,
    spec_entropy,
    top2_gap,
    top1,
    drift_report,
    repetition_rate,
    distinct_ratio,
)


LOGITS_A = torch.tensor([2.0, 1.0, 0.0, -1.0])
LOGITS_B = torch.tensor([2.0, 1.0, 0.0, -1.0])
LOGITS_C = torch.tensor([0.0, 3.0, -1.0, 2.0])


def test_jsd_self_is_zero():
    assert abs(jsd(LOGITS_A, LOGITS_B)) < 1e-12


def test_jsd_symmetric_and_bounded():
    d1, d2 = jsd(LOGITS_A, LOGITS_C), jsd(LOGITS_C, LOGITS_A)
    assert abs(d1 - d2) < 1e-12
    assert 0 < d1 <= math.log(2) + 1e-9


def test_jsd_max_for_disjoint_support():
    a = torch.tensor([0.0, 50.0])  # 几乎全在 token 1
    b = torch.tensor([50.0, 0.0])  # 几乎全在 token 0
    assert abs(jsd(a, b) - math.log(2)) < 1e-6


def test_kl_self_is_zero_and_positive_otherwise():
    assert abs(kl(LOGITS_A, LOGITS_A)) < 1e-12
    assert kl(LOGITS_A, LOGITS_C) > 0


def test_topk_helpers():
    assert top1(LOGITS_A) == 0
    assert top1(LOGITS_C) == 1
    assert spec_entropy(LOGITS_A) > 0
    assert top2_gap(LOGITS_A) > 0


def test_restricted_helpers_ignore_format_tokens():
    logits = torch.zeros(10)
    logits[0] = 9.0  # 格式 token（换行）
    logits[3] = 5.0  # 候选 A
    logits[7] = 4.0  # 候选 B
    assert top1(logits) == 0
    assert restricted_top1(logits, [3, 7]) == 0
    assert restricted_margin(logits, 3, 7) > 0


def test_pair_mass_ratio():
    logits = torch.zeros(5)
    logits[1] = 1.0
    logits[2] = 0.0
    pa, pb, ratio = pair_mass(logits, 1, 2)
    assert pa > pb > 0
    assert 0 < ratio < 1
    # 95/5 劈成 55/45 时 ratio 应该接近 1
    l2 = torch.zeros(5)
    l2[1] = 0.6
    l2[2] = 0.5
    _, _, r2 = pair_mass(l2, 1, 2)
    assert r2 > 0.85


def test_attention_summary_span_mass():
    # 2 个 head，3 个 query，4 个 key；行和为 1
    w = torch.zeros(2, 3, 4)
    w[:, :, 0] = 0.5
    w[:, :, 1] = 0.5
    summary = attention_summary(w, spans={"needle": [(1, 2)], "noise": [(2, 4)]})
    assert summary["entropy"].shape == (2,)
    assert abs(float(summary["span:needle"].mean()) - 0.5) < 1e-6
    assert abs(float(summary["span:noise"].mean()) - 0.0) < 1e-6
    assert abs(float(summary["max_mass"].mean()) - 0.5) < 1e-6


def test_attention_summary_handles_empty_span():
    w = torch.zeros(1, 2, 3)
    w[:, :, 0] = 1.0
    summary = attention_summary(w, spans={"x": [(5, 9)]})
    assert np.allclose(summary["span:x"], 0.0)


def test_drift_report_candidate_fields():
    ref = torch.zeros(8)
    ref[2] = 5.0
    ref[4] = 1.0
    pert = torch.zeros(8)
    pert[2] = 1.0
    pert[4] = 5.0
    rep = drift_report(ref, pert, target_token=2, candidate_ids=[2, 4], candidate_gold=0)
    assert rep["cand_top1_ref"] == 0
    assert rep["cand_top1_pert"] == 1
    assert rep["cand_top1_flip"] == 1
    assert rep["target_logit_shift"] < 0
    assert rep["jsd_cand"] > 0
    assert rep["cand_correct_ref"] == 1 and rep["cand_correct_pert"] == 0


def test_text_level_metrics():
    assert repetition_rate([1, 2, 3, 4, 1, 2, 3, 4]) > 0
    assert distinct_ratio([1, 1, 1, 1]) == 0.25
    assert repetition_rate([1, 2]) == 0.0

