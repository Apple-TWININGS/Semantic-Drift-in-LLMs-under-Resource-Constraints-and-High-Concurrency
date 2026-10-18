"""用户压力干预（因素 1 / 2 / 7 → 变量 x_1 与 R_fatigue）。

两件事被分开测：

1. **重复追问**（因素 7）：同一问题在会话里出现 k 次，语义上下文几乎不变，
   但模型的条件分布会不会自己漂？——这是"自我条件化"的最小实验。
2. **重复惩罚**（R_fatigue 的直接来源）：repetition_penalty 是部署层几乎必开的
   超参，它对 logit 做 `x/θ`（正）/ `x*θ`（负）的分支变换。softmax 对整体平移
   不变、但对**逐 token 缩放**敏感，因此它会实打实地改变分布形状。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch

from ..metrics import jsd, log_probs, spec_entropy, top1, top2_gap


def apply_repetition_penalty(
    logits: torch.Tensor, previous_ids: Iterable[int], penalty: float
) -> torch.Tensor:
    """HF `LogitsProcessor` 的逐位等价实现（便于离线扫描 θ 而不必生成）。"""
    if penalty == 1.0:
        return logits
    out = logits.clone().float()
    ids = sorted({int(i) for i in previous_ids})
    if not ids:
        return out
    idx = torch.tensor(ids, dtype=torch.long)
    vals = out[idx]
    out[idx] = torch.where(vals < 0, vals * penalty, vals / penalty)
    return out


def build_repeat_dialogue(
    tokenizer,
    question: str,
    answers: Sequence[str],
    *,
    system: str | None = "你是一个严谨的助手。",
    extra_turns: int = 0,
) -> str:
    """构造 k 轮重复对话的完整 prompt（最后停在第 k+1 次用户提问）。

    answers 长度决定已完成轮数；extra_turns 用完全相同的问题再追加用户轮。
    """
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    for i, ans in enumerate(answers):
        msgs.append({"role": "user", "content": question})
        msgs.append({"role": "assistant", "content": ans})
    for _ in range(extra_turns):
        msgs.append({"role": "user", "content": question})
    msgs.append({"role": "user", "content": question})
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


def penalty_sweep(
    logits_ref: torch.Tensor,
    emitted_ids: Sequence[int],
    penalties: Sequence[float],
    gold_token: int | None = None,
    candidate_ids: Sequence[int] | None = None,
) -> list[dict[str, float]]:
    """在固定上下文上扫描 θ，返回每个 θ 的分布指标（不必重新前向）。"""
    rows: list[dict[str, float]] = []
    n_top = min(64, len(emitted_ids))
    top_emitted = list(emitted_ids[-n_top:]) if emitted_ids else []
    cand = (
        torch.as_tensor(list(candidate_ids), dtype=torch.long)
        if candidate_ids is not None
        else None
    )
    for theta in penalties:
        pert = apply_repetition_penalty(logits_ref, top_emitted, float(theta))
        row = {
            "penalty": float(theta),
            "jsd": jsd(logits_ref, pert),
            "entropy": spec_entropy(pert),
            "top1_flip": float(top1(logits_ref) != top1(pert)),
            "top2_gap": top2_gap(pert),
            "top1_prob": float(log_probs(pert).exp().max().item()),
        }
        if cand is not None:
            row["jsd_cand"] = jsd(logits_ref[cand], pert[cand])
        if gold_token is not None:
            row["gold_logit_shift"] = float(
                pert[gold_token].item() - logits_ref[gold_token].item()
            )
        rows.append(row)
    return rows


def repeat_turn_metrics(ref_logits: torch.Tensor, cur_logits: torch.Tensor) -> dict[str, float]:
    """重复追问场景的读数。"""
    return {
        "jsd_vs_first": jsd(ref_logits, cur_logits),
        "top1_flip": float(top1(ref_logits) != top1(cur_logits)),
        "entropy_first": spec_entropy(ref_logits),
        "entropy_cur": spec_entropy(cur_logits),
        "top2_gap_first": top2_gap(ref_logits),
        "top2_gap_cur": top2_gap(cur_logits),
    }
