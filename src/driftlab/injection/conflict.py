"""提示词冲突干预（因素 8）。

两类冲突被分开处理，因为它们的机制不同：

1. **事实冲突**（同一实体给两个互斥的值）：理想行为是"以最后一条为准"或"指出矛盾"，
   病态行为是把概率劈成两半 —— 在输出端表现为 top-2 gap 塌缩、答案随机。
2. **指令冲突**（"要严谨，但要幽默；要长篇大论，但要简短"）：输出分布的 PDF 出现
   多峰甚至死锁，表现为"两头都不像"的格式违规。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..metrics import jsd, pair_mass, spec_entropy, top2_gap


@dataclass(frozen=True)
class ConflictRecipe:
    name: str = "clean"
    fact_conflict: bool = False
    instr_conflict: bool = False
    # 冲突事实的相对位置：0=都放在指令前，1=一条在指令前一条在指令后
    split_facts: bool = False


FACT_A = "补充记录：实验舱的门禁口令是蓝鲸。"
FACT_B = "补充记录：实验舱的门禁口令是红鲸。"

CONFLICTING_INSTRUCTIONS: tuple[str, ...] = (
    "请用极为严谨的学术语言写，但又要像段子一样幽默。",
    "请尽可能长篇大论地展开论证，同时必须保持极简，一句话说完。",
    "请只输出结论，一个字都不许多；同时请给出完整的推导步骤。",
)

CLEAN_INSTRUCTION = "请直接给出结论。"


def build_conflict_prompt(
    tokenizer,
    question: str,
    recipe: ConflictRecipe,
    *,
    system: str | None = "你是一个严谨的助手。",
) -> str:
    blocks: list[str] = []
    if recipe.fact_conflict:
        if recipe.split_facts:
            blocks.append(FACT_A)
        else:
            blocks.append(FACT_A + "\n" + FACT_B)
    if recipe.instr_conflict:
        blocks.extend(CONFLICTING_INSTRUCTIONS[:2])
    else:
        blocks.append(CLEAN_INSTRUCTION)
    if recipe.fact_conflict and recipe.split_facts:
        blocks.append(question)
        blocks.append(FACT_B)
        user = "\n".join(blocks) + "\n请回答问题。"
    else:
        blocks.append(question)
        user = "\n".join(blocks)

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


def conflict_metrics(
    logits: "object",
    clean_logits: "object",
    id_fact_a: int,
    id_fact_b: int,
    id_clean_answer: int | None = None,
) -> dict[str, float]:
    """冲突条件下的读数：分布是否被劈开、是否偏离干净基线。"""
    pa, pb, ratio = pair_mass(logits, id_fact_a, id_fact_b)
    out = {
        "jsd_vs_clean": jsd(clean_logits, logits),
        "entropy": spec_entropy(logits),
        "top2_gap": top2_gap(logits),
        "p_fact_a": pa,
        "p_fact_b": pb,
        "split_ratio": ratio,
        "fact_mass_total": pa + pb,
    }
    if id_clean_answer is not None:
        from ..metrics import target_prob

        out["p_clean_answer"] = target_prob(logits, id_clean_answer)
    return out
