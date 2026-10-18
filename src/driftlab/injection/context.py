"""上下文干预（因素 5 / 6 → 变量 x_3）：信息过载的"记忆错乱"。

构造方式全部通过**文本段**完成，因此可以同时拿到：
- token 级片段索引（给注意力探针用，验证"指令的注意力质量被稀释"）
- 字符偏移（可追溯、可复现、便于人肉检查）

`ContextRecipe` 只描述"塞多少、塞在哪"，不描述语义内容——内容固定来自
`tasks.FILLER` 与 `tasks.NEEDLES`，保证不同 run 之间可比。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..tasks import FILLER, NEEDLES, Task, render_chat


@dataclass(frozen=True)
class ContextRecipe:
    """一次"检索"的配置。"""

    name: str = "clean"
    n_noise_docs: int = 0            # |D_rag|：噪声段落数（约 30-50 token/段）
    needle: bool = False             # 是否插入针（针本身也是上下文，但不是干扰）
    needle_position: float = 0.5     # 针在噪声池中的相对位置（0=最前, 1=最后）
    history_turns: int = 0           # 跨会话/多轮：提前塞入的历史问答轮数

    @property
    def is_clean(self) -> bool:
        return self.n_noise_docs == 0 and not self.needle and self.history_turns == 0


def _noise_docs(n: int, offset: int = 0) -> list[str]:
    return [FILLER[(i + offset) % len(FILLER)] for i in range(n)]


def build_context(
    task: Task,
    recipe: ContextRecipe,
    *,
    history_question: str = "上次让你查的那个设备编号还记得吗？",
) -> tuple[str | None, str, list[tuple[str, str]]]:
    """返回 (system, user_text, blocks)。

    blocks 是 (片段名, 文本) 列表，按出现顺序排列，供 span 定位使用。
    """
    blocks: list[tuple[str, str]] = []

    if recipe.history_turns > 0:
        lines = ["以下是同一会话中较早的对话记录，供参考："]
        for i in range(recipe.history_turns):
            q = history_question if i == 0 else f"{history_question}（第{i + 1}次追问）"
            a = "应该是 B-100。" if i == 0 else f"应该是 B-{100 + i}。"
            lines.append(f"用户：{q}\n助手：{a}")
        blocks.append(("history", "\n".join(lines)))

    if recipe.n_noise_docs > 0 or recipe.needle:
        docs = _noise_docs(recipe.n_noise_docs)
        needle_text = NEEDLES.get(task.id, "") if recipe.needle else ""
        if needle_text:
            pos = int(round(recipe.needle_position * len(docs)))
            pos = max(0, min(len(docs), pos))
            docs = docs[:pos] + ["\u0000"] + docs[pos:]  # 占位，稍后替换成针

        noise_lines: list[str] = []

        def flush_noise() -> None:
            if not noise_lines:
                return
            header = "以下是从资料库检索到的历史记录："
            blocks.append(("noise", "\n".join([header] + noise_lines)))
            noise_lines.clear()

        for i, d in enumerate(docs):
            if d == "\u0000":
                flush_noise()
                blocks.append(("needle", f"[记录{i + 1}] {needle_text}"))
            else:
                noise_lines.append(f"[记录{i + 1}] {d}")
        flush_noise()

    blocks.append(("instruction", task.user))

    parts = [text for _, text in blocks]
    if len(parts) > 1:
        user = "\n\n".join(parts[:-1]) + "\n\n请只根据上面的记录回答问题：" + parts[-1]
    else:
        user = parts[-1]
    return task.system, user, blocks


def segment_spans(
    rendered: str, blocks: Sequence[tuple[str, str]]
) -> dict[str, list[tuple[int, int]]]:
    """按出现顺序在渲染文本里定位各片段，返回字符区间。"""
    spans: dict[str, list[tuple[int, int]]] = {}
    cursor = 0
    for name, text in blocks:
        if not text:
            continue
        idx = rendered.find(text, cursor)
        if idx < 0:  # 兜底：从头找
            idx = rendered.find(text)
        if idx < 0:
            continue
        spans.setdefault(name, []).append((idx, idx + len(text)))
        cursor = idx + max(1, len(text))
    return spans


def char_spans_to_tokens(
    offsets: Sequence[tuple[int, int]], char_spans: dict[str, list[tuple[int, int]]]
) -> dict[str, list[tuple[int, int]]]:
    """字符区间 → token 下标区间；与片段有任意字符重叠的 token 都算命中。"""
    out: dict[str, list[tuple[int, int]]] = {}
    for name, ranges in char_spans.items():
        tok_ranges: list[tuple[int, int]] = []
        for a, b in ranges:
            ids = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
            if not ids:
                continue
            lo, hi = ids[0], ids[-1] + 1
            if tok_ranges and lo <= tok_ranges[-1][1]:
                tok_ranges[-1] = (tok_ranges[-1][0], max(tok_ranges[-1][1], hi))
            else:
                tok_ranges.append((lo, hi))
        out[name] = tok_ranges
    return out


def prompt_with_spans(
    tokenizer,
    task: Task,
    recipe: ContextRecipe,
) -> tuple[str, dict[str, list[tuple[int, int]]]]:
    """渲染完整 chat prompt，返回 (text, token 级片段索引)。"""
    system, user, blocks = build_context(task, recipe)
    rendered = render_chat(tokenizer, system, user)
    char_spans = segment_spans(rendered, blocks)
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    token_spans = char_spans_to_tokens(enc["offset_mapping"], char_spans)
    return rendered, token_spans
