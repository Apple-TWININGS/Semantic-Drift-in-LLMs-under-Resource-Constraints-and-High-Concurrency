"""上下文干扰干预 v2（因素 5 / 6）——把"噪声"分成四类。

v1 只用了中性日志噪声，这能测"稀释"，但不能代表真实 RAG 里更危险的情况：
**检索到一段看起来相关、实际上是错的证据**。v2 区分四种条件：

| 类型 | 内容 | 预期 |
|---|---|---|
| `none` | 只有正确证据 | 基准 |
| `neutral` | 与任务无关、语义自然的日志 | 纯稀释 |
| `similar` | 同主题（门禁/设备/巡检）但不给答案 | 相似度干扰 |
| `contradictory` | 同主题且给出**另一个值** | 证据冲突 |

另外控制**证据在 top-k 里的排名**（`evidence_rank`）：真实 RAG 里正确答案可能排在第 1、
第 k/2 或最后。位置与类型是两个不同的自变量，必须分开。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..tasks import render_chat

DOC_TYPES = ("none", "neutral", "similar", "contradictory")

NEUTRAL_DOCS = [
    "值班日志第七页记录了三号机柜的除尘情况，风扇转速稳定，未发现异常震动。",
    "上周的物料清点显示，密封圈库存充足，采购单已提交给行政部等待审批。",
    "机房温度曲线在凌晨两点到四点之间有一个小台阶，运维判断与夜间巡检有关。",
    "培训材料第二章讲到安全操作规程，重点是断电挂牌和双人复核制度。",
    "食堂本周菜单有红烧肉、清蒸鱼和炒时蔬，夜班同事反映希望增加夜宵供应。",
    "设备维护手册规定，每五百小时需要更换一次滤芯，并记录在保养台账上。",
    "园区绿化队在北侧种了两排银杏，秋天落叶较多，保洁增加了清扫频次。",
    "档案室新到一批文件盒，编号规则沿用去年的方案，标签需要双面打印。",
]

# 同主题但不提供答案：门禁/设备/巡检，与问题共享词汇但不含真值
SIMILAR_DOCS = [
    "门禁系统上个月更换了读卡器，旧卡需要在行政部重新激活后才能使用。",
    "配电间和冷库的巡检路线合并到同一张表上，签名栏印在表格背面。",
    "设备台账显示恒温槽去年做过一次传感器校准，记录存放在档案室。",
    "交接班制度要求当班人员核对门禁记录，异常情况需要写进值班日志。",
    "实验室安全管理规定：进出实验舱必须双人同行，并登记离开时间。",
    "巡检表新增了气瓶间压力一栏，填写单位是兆帕，保留一位小数。",
]


@dataclass(frozen=True)
class InterferenceRecipe:
    """一次"检索"的配置。"""

    name: str = "none"
    doc_type: str = "none"
    n_docs: int = 0
    evidence_rank: int = 0        # 正确证据在 top-k 中的位置（0-based）
    n_conflict: int = 1           # 矛盾文档数量（仅 contradictory 生效）

    @property
    def has_context(self) -> bool:
        return self.doc_type != "none" or self.n_docs > 0


def _distractor_pool(doc_type: str) -> list[str]:
    if doc_type == "neutral":
        return NEUTRAL_DOCS
    if doc_type == "similar":
        return SIMILAR_DOCS
    if doc_type == "contradictory":
        return SIMILAR_DOCS
    return []


def build_interference(
    task,
    recipe: InterferenceRecipe,
) -> tuple[str | None, str, list[tuple[str, str]]]:
    """返回 (system, user_text, blocks)，blocks 用于 span 定位。"""
    if recipe.doc_type == "none" or recipe.n_docs <= 0 or not getattr(task, "evidence", None):
        if recipe.n_docs >= 1 and getattr(task, "evidence", None) and recipe.doc_type == "none":
            # 参考条件：只有正确证据、没有干扰
            line = f"[记录1] {task.evidence}"
            blocks = [("evidence", line), ("instruction", task.user)]
            user = "以下是从资料库检索到的历史记录：\n" + line + "\n\n请只根据上面的记录回答问题：" + task.user
            return task.system, user, blocks
        blocks = [("instruction", task.user)]
        return task.system, task.user, blocks

    pool = _distractor_pool(recipe.doc_type)
    if not pool:
        raise ValueError(f"未知干扰类型 {recipe.doc_type!r}")

    k = recipe.n_docs
    rank = max(0, min(recipe.evidence_rank, k - 1))
    distractors = [pool[i % len(pool)] for i in range(k - 1)]
    if recipe.doc_type == "contradictory" and getattr(task, "contradicted", None):
        for i in range(min(recipe.n_conflict, k - 1)):
            distractors[i] = task.contradicted

    docs: list[tuple[str, str]] = []
    contradicted_text = getattr(task, "contradicted", None) if recipe.doc_type == "contradictory" else None
    d_i = 0
    for pos in range(k):
        if pos == rank:
            docs.append(("evidence", task.evidence))
        else:
            text = distractors[d_i % len(distractors)]
            d_i += 1
            # 给矛盾文档单独打标，便于注意力分析（E20）
            if contradicted_text and text == contradicted_text:
                docs.append(("contradicted", text))
            else:
                docs.append(("distractor", text))

    blocks: list[tuple[str, str]] = []
    lines = ["以下是从资料库检索到的历史记录："]
    for i, (kind, text) in enumerate(docs):
        line = f"[记录{i + 1}] {text}"
        lines.append(line)
        # kind ∈ {evidence, contradicted, distractor}，直接作为 span 名
        blocks.append((kind, line))
    blocks.append(("instruction", task.user))
    user = "\n".join(lines) + "\n\n请只根据上面的记录回答问题：" + task.user
    return task.system, user, blocks


def render_with_spans(tokenizer, task, recipe: InterferenceRecipe):
    """渲染 chat prompt 并返回 (text, token_spans)。"""
    from .context import char_spans_to_tokens, segment_spans

    system, user, blocks = build_interference(task, recipe)
    rendered = render_chat(tokenizer, system, user)
    char_spans = segment_spans(rendered, blocks)
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    return rendered, char_spans_to_tokens(enc["offset_mapping"], char_spans)


def distractor_dose(recipe: InterferenceRecipe) -> float:
    """干扰剂量：干扰文档数 / 总文档数。"""
    if recipe.n_docs <= 0:
        return 0.0
    return max(0, recipe.n_docs - 1) / recipe.n_docs
