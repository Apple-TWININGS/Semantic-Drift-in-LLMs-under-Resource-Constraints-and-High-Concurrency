"""任务生成与干扰构造测试。"""

from __future__ import annotations

from driftlab.injection.interference import (
    InterferenceRecipe,
    build_interference,
    distractor_dose,
)
from driftlab.taskgen import (
    GENERATORS,
    build_tasks,
    build_tasks_en,
    split_tasks,
)


class _CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_all_zh_families_generate():
    tasks = build_tasks(per_family=3)
    assert {t.family for t in tasks} == set(GENERATORS)
    for t in tasks:
        assert len(t.candidates) == 4
        assert 0 <= t.gold < 4
        assert t.candidates[t.gold]
        assert t.user.strip()


def test_en_families_generate():
    tasks = build_tasks_en(per_family=2)
    assert len(tasks) == 6
    for t in tasks:
        assert len(t.candidates) == 4
        assert 0 <= t.gold < 4


def test_gold_position_is_not_constant():
    tasks = build_tasks(per_family=10)
    positions = {t.gold for t in tasks}
    assert len(positions) >= 3, "gold 位置必须打散，否则模型可能学会选固定位置"


def test_split_keeps_instances_disjoint():
    tasks = build_tasks(per_family=4)
    train, test = split_tasks(tasks, 0.34)
    assert not ({t.id for t in train} & {t.id for t in test})
    assert len(train) + len(test) == len(tasks)


def test_evidence_present_for_context_families():
    for t in build_tasks(per_family=2):
        if t.family in ("retrieval", "comparison", "multihop"):
            assert t.evidence and t.contradicted


def test_interference_none_is_evidence_only():
    task = next(t for t in build_tasks(per_family=2) if t.family == "retrieval")
    system, user, blocks = build_interference(task, InterferenceRecipe("ref", "none", n_docs=1))
    assert [b[0] for b in blocks] == ["evidence", "instruction"]
    assert task.evidence in user


def test_interference_types_reach_the_model():
    task = next(t for t in build_tasks(per_family=3) if t.family == "retrieval")
    for doc_type in ("neutral", "similar", "contradictory"):
        _, user, _ = build_interference(
            task, InterferenceRecipe(doc_type, doc_type, n_docs=4, evidence_rank=0)
        )
        assert user.count("[记录") == 4
        if doc_type == "contradictory":
            assert task.contradicted in user


def test_evidence_rank_moves_evidence():
    task = next(t for t in build_tasks(per_family=3) if t.family == "multihop")
    _, user0, _ = build_interference(
        task, InterferenceRecipe("a", "neutral", n_docs=5, evidence_rank=0)
    )
    _, user4, _ = build_interference(
        task, InterferenceRecipe("b", "neutral", n_docs=5, evidence_rank=4)
    )
    assert user0.index(task.evidence.split("\n")[0]) < user4.index(task.evidence.split("\n")[0])


def test_distractor_dose():
    assert distractor_dose(InterferenceRecipe("x", "none", n_docs=0)) == 0.0
    assert abs(distractor_dose(InterferenceRecipe("x", "neutral", n_docs=5)) - 0.8) < 1e-12

def test_instances_stable_across_per_family():
    """同一个 task id 在不同 per_family 下必须是同一道题。"""
    small = {t.id: (t.user, t.candidates) for t in build_tasks(3)}
    large = {t.id: (t.user, t.candidates) for t in build_tasks(6)}
    for tid, payload in small.items():
        assert large[tid] == payload, tid


def test_en_instances_stable():
    small = {t.id: (t.user, t.candidates) for t in build_tasks_en(2)}
    large = {t.id: (t.user, t.candidates) for t in build_tasks_en(4)}
    for tid, payload in small.items():
        assert large[tid] == payload, tid