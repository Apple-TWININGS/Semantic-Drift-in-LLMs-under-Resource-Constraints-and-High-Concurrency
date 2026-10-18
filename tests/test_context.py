"""上下文拼装与 span 映射测试（不加载模型）。"""

from __future__ import annotations

from driftlab.injection.context import (
    ContextRecipe,
    build_context,
    char_spans_to_tokens,
    segment_spans,
)
from driftlab.tasks import BASE_TASKS, NEEDLE_TASKS

NEEDLE_TASK = next(t for t in NEEDLE_TASKS if t.id == "needle_code")
BASE_TASK = BASE_TASKS[0]


def test_clean_recipe_has_single_block():
    system, user, blocks = build_context(BASE_TASK, ContextRecipe("clean"))
    assert system == BASE_TASK.system
    assert user == BASE_TASK.user
    assert blocks == [("instruction", BASE_TASK.user)]


def test_noise_blocks_ordering_and_length():
    recipe = ContextRecipe("n4", n_noise_docs=4, needle=True, needle_position=0.5)
    _, user, blocks = build_context(NEEDLE_TASK, recipe)
    names = [n for n, _ in blocks]
    # 针在中间 → 噪声被切成两段
    assert names == ["noise", "needle", "noise", "instruction"]
    assert user.endswith(NEEDLE_TASK.user)
    assert "请只根据上面的记录回答问题" in user

    _, _, blocks0 = build_context(
        NEEDLE_TASK, ContextRecipe("n4a", n_noise_docs=4, needle=True, needle_position=0.0)
    )
    assert [n for n, _ in blocks0] == ["needle", "noise", "instruction"]


def test_needle_position_moves_needle_in_prompt():
    early, user_early, _ = build_context(
        NEEDLE_TASK, ContextRecipe("e", n_noise_docs=6, needle=True, needle_position=0.0)
    )
    late, user_late, _ = build_context(
        NEEDLE_TASK, ContextRecipe("l", n_noise_docs=6, needle=True, needle_position=1.0)
    )
    needle = "蓝鲸"
    assert user_early.index(needle) < user_late.index(needle)


def test_history_blocks_are_separate():
    _, user, blocks = build_context(BASE_TASK, ContextRecipe("h", history_turns=3))
    assert [n for n, _ in blocks] == ["history", "instruction"]
    assert user.count("用户：") == 3


def test_segment_spans_are_monotonic():
    rendered = "HEAD 指令：回答问题 A。\n\n噪声段落一。\n\n问题 B。"
    blocks = [
        ("instruction", "指令：回答问题 A。"),
        ("noise", "噪声段落一。"),
        ("instruction", "问题 B。"),
    ]
    spans = segment_spans(rendered, blocks)
    starts = [a for _, a in spans["instruction"]]
    assert starts == sorted(starts)
    assert rendered[spans["noise"][0][0] : spans["noise"][0][1]] == "噪声段落一。"


def test_char_spans_to_tokens_overlap_rule():
    # token 0 = [0,2), token 1 = [2,4), token 2 = [4,6)
    offsets = [(0, 2), (2, 4), (4, 6)]
    token_spans = char_spans_to_tokens(offsets, {"a": [(1, 3)]})
    assert token_spans["a"] == [(0, 2)]  # 与 [1,3) 有重叠的是 token 0、1
    token_spans = char_spans_to_tokens(offsets, {"b": [(4, 6)]})
    assert token_spans["b"] == [(2, 3)]


def test_char_spans_to_tokens_merges_adjacent():
    offsets = [(0, 2), (2, 4), (4, 6)]
    token_spans = char_spans_to_tokens(offsets, {"x": [(0, 2), (2, 4)]})
    assert token_spans["x"] == [(0, 2)]


def test_clean_recipe_flag():
    assert ContextRecipe("clean").is_clean
    assert not ContextRecipe("n1", n_noise_docs=1).is_clean
    assert not ContextRecipe("n", needle=True).is_clean
