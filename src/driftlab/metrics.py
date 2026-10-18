"""漂移度量。

论文里 `P(y_t | x_<t) = Softmax(QK^T/sqrt(d) + αE_quant + βN_rag − γR_fatigue)`
说的是**下一词分布**被三项扰动。因此这里的度量全部定义在分布/ logit 空间：

- `jsd`                : 对称、有界（nats, 上界 ln2）的分布距离 —— 主指标 "语义漂移量 DS"
- `top1_flip`          : 行为指标，argmax 是否翻转（用户能直接看到的"答非所问"）
- `target_logit_shift` : 机制指标，标准答案 token 的 logit 位移（负号 = 被惩罚项压掉）
- `attention_entropy`  : 注意力熵，检验"近视眼+多动症"假设
- `span_mass`          : 注意力质量落在某个片段（指令 / RAG 噪声）上的比例
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- #
# 分布级
# --------------------------------------------------------------------------- #
def log_probs(logits: torch.Tensor | np.ndarray, temperature: float = 1.0) -> torch.Tensor:
    t = torch.as_tensor(logits, dtype=torch.float64).flatten() / float(temperature)
    return F.log_softmax(t, dim=-1)


def next_token_dist(logits: torch.Tensor | np.ndarray) -> np.ndarray:
    return log_probs(logits).exp().numpy()


def kl(
    logits_p: torch.Tensor | np.ndarray,
    logits_q: torch.Tensor | np.ndarray,
    temperature: float = 1.0,
) -> float:
    """KL(P || Q)，输入是 logits（未归一化）。"""
    lp = log_probs(logits_p, temperature)
    lq = log_probs(logits_q, temperature)
    return float((lp.exp() * (lp - lq)).sum().item())


def jsd(
    logits_p: torch.Tensor | np.ndarray,
    logits_q: torch.Tensor | np.ndarray,
    temperature: float = 1.0,
) -> float:
    """Jensen-Shannon 散度（nats）。定义上严格对称且 ∈ [0, ln2]。

    用 log-sum-exp 在同一条数值稳定的路径上算，避免 p、q 分别归一化后的漂移。
    """
    p = log_probs(logits_p, temperature)
    q = log_probs(logits_q, temperature)
    m = torch.logaddexp(p, q) - LN2  # log((P+Q)/2)
    kl_pm = float((p.exp() * (p - m)).sum().item())
    kl_qm = float((q.exp() * (q - m)).sum().item())
    return 0.5 * (kl_pm + kl_qm)


def jsd_bits(logits_p, logits_q, temperature: float = 1.0) -> float:
    return jsd(logits_p, logits_q, temperature) / LN2


def top1(logits: torch.Tensor | np.ndarray) -> int:
    return int(torch.as_tensor(logits).flatten().argmax().item())


def topk_ids(logits: torch.Tensor | np.ndarray, k: int = 5) -> list[int]:
    return torch.as_tensor(logits).flatten().topk(k).indices.tolist()


def top1_flip(logits_ref, logits_pert) -> int:
    return int(top1(logits_ref) != top1(logits_pert))


def top1_prob(logits: torch.Tensor | np.ndarray) -> float:
    p = torch.as_tensor(logits, dtype=torch.float64).flatten().softmax(-1)
    return float(p.max().item())


def spec_entropy(logits: torch.Tensor | np.ndarray) -> float:
    """下一词分布的熵（nats）。多峰/死锁时下降或出现异常的平顶分布。"""
    lp = log_probs(logits)
    return float(-(lp.exp() * lp).sum().item())


def top2_gap(logits: torch.Tensor | np.ndarray) -> float:
    """top-1 与 top-2 的概率差。趋近 0 = 分布出现多峰/死锁（提示词冲突的指纹）。"""
    p = torch.as_tensor(logits, dtype=torch.float64).flatten().softmax(-1)
    vals = p.topk(2).values
    return float((vals[0] - vals[1]).item())


def pair_mass(
    logits: torch.Tensor | np.ndarray, id_a: int, id_b: int
) -> tuple[float, float, float]:
    """两个候选 token 的 (p_a, p_b, 较小者/较大者)。

    "注意力偏移"在输出端的可观测形式：本该 90/10，冲突后变成 55/45。
    """
    lp = log_probs(logits)
    pa = float(lp[id_a].exp().item())
    pb = float(lp[id_b].exp().item())
    hi, lo = max(pa, pb), min(pa, pb)
    ratio = lo / hi if hi > 0 else 0.0
    return pa, pb, ratio



def target_logit_shift(logits_ref, logits_pert, token_id: int) -> float:
    return float(
        torch.as_tensor(logits_pert)[..., token_id].item()
        - torch.as_tensor(logits_ref)[..., token_id].item()
    )


def target_prob(logits: torch.Tensor | np.ndarray, token_id: int) -> float:
    return float(log_probs(logits)[token_id].exp().item())


def restricted_top1(
    logits: torch.Tensor | np.ndarray, candidate_ids: Sequence[int]
) -> int:
    """只在候选答案集合里取 argmax，返回候选序号。

    比全词表 argmax 稳：0.5B 模型经常把最高概率给到标点或空白 token。
    """
    t = torch.as_tensor(logits, dtype=torch.float64).flatten()
    cand = torch.as_tensor(list(candidate_ids), dtype=torch.long)
    return int(t[cand].argmax().item())


def restricted_margin(
    logits: torch.Tensor | np.ndarray, id_a: int, id_b: int
) -> float:
    t = torch.as_tensor(logits, dtype=torch.float64).flatten()
    return float((t[id_a] - t[id_b]).item())


def answer_stats(
    logits: torch.Tensor | np.ndarray,
    candidate_ids: Sequence[int],
    gold: int,
) -> dict[str, float]:
    """答案层面的读数：正确概率、正确与最强竞争者的 logit margin、是否答对。

    margin 是"阈值预测"的核心自变量：reference 条件下 margin 越小，
    同一剂量的扰动越容易把答案翻过去。
    """
    t = torch.as_tensor(logits, dtype=torch.float64).flatten()
    cand = list(candidate_ids)
    probs = log_probs(t).exp()
    gold_logit = float(t[cand[gold]].item())
    others = [float(t[c].item()) for i, c in enumerate(cand) if i != gold]
    best_other = max(others) if others else float("-inf")
    return {
        "gold_prob": float(probs[cand[gold]].item()),
        "gold_logit": gold_logit,
        "margin": gold_logit - best_other,
        "cand_acc": float(int(t[torch.as_tensor(cand, dtype=torch.long)].argmax().item()) == gold),
    }


def drift_report(
    logits_ref: torch.Tensor | np.ndarray,
    logits_pert: torch.Tensor | np.ndarray,
    target_token: int | None = None,
    candidate_ids: Sequence[int] | None = None,
    candidate_gold: int | None = None,
) -> dict[str, float]:
    """一次干预的完整读数。"""
    out: dict[str, float] = {
        "jsd": jsd(logits_ref, logits_pert),
        "jsd_bits": jsd_bits(logits_ref, logits_pert),
        "top1_flip": float(top1_flip(logits_ref, logits_pert)),
        "entropy_ref": spec_entropy(logits_ref),
        "entropy_pert": spec_entropy(logits_pert),
        "top1_prob_delta": top1_prob(logits_pert) - top1_prob(logits_ref),
    }
    if target_token is not None:
        out.update(
            {
                "target_logit_ref": float(
                    torch.as_tensor(logits_ref).flatten()[target_token].item()
                ),
                "target_logit_shift": target_logit_shift(
                    logits_ref, logits_pert, target_token
                ),
                "target_prob_ref": target_prob(logits_ref, target_token),
                "target_prob_pert": target_prob(logits_pert, target_token),
            }
        )
    if candidate_ids is not None:
        c_ref = restricted_top1(logits_ref, candidate_ids)
        c_pert = restricted_top1(logits_pert, candidate_ids)
        cand = torch.as_tensor(list(candidate_ids), dtype=torch.long)
        la = torch.as_tensor(logits_ref).flatten()[cand]
        lb = torch.as_tensor(logits_pert).flatten()[cand]
        out.update(
            {
                "cand_top1_ref": float(c_ref),
                "cand_top1_pert": float(c_pert),
                "cand_top1_flip": float(c_ref != c_pert),
                # 只在候选答案上重新归一化的 JSD：
                # 全词表 JSD 被"答案格式 token"淹没（0.5B 的下一词常常是换行/冒号），
                # 这个指标才是"语义偏好"的漂移，后面回归与图表都以它为主。
                "jsd_cand": jsd(la, lb),
                "cand_margin_shift": float(
                    (lb[c_pert] - lb[c_ref]).item() if c_pert != c_ref else 0.0
                ),
            }
        )
        if candidate_gold is not None:
            out["cand_correct_ref"] = float(c_ref == candidate_gold)
            out["cand_correct_pert"] = float(c_pert == candidate_gold)
    return out


# --------------------------------------------------------------------------- #
# 注意力级
# --------------------------------------------------------------------------- #
def _normalise_rows(w: torch.Tensor) -> torch.Tensor:
    w = w.clamp_min(0)
    s = w.sum(-1, keepdim=True)
    return torch.where(s > 0, w / s.clamp_min(1e-12), torch.zeros_like(w))


def attention_entropy(w: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """对注意力分布逐行求熵（nats）。

    Args:
        w: (H, L, L) 或 (B, H, L, L)。
    Returns:
        (H, L) 或 (B, H, L)：每一行的注意力熵；全零行（mask 掉的位置）为 0。
    """
    w = _normalise_rows(w.to(torch.float32))
    ent = -(w.clamp_min(eps).log() * w).sum(-1)
    return ent


def attention_summary(
    w: torch.Tensor, spans: Mapping[str, Sequence[tuple[int, int]]] | None = None
) -> dict[str, np.ndarray]:
    """把一层/一次前向的注意力压成可落盘的统计量。

    Returns:
        entropy:      (H,) 所有有效行、所有 query 位置的平均注意力熵
        max_mass:     (H,) 每行最大注意力质量的平均（"眼睛里到底有没有重点"）
        spans:        {name: (H,)} 每个片段拿到的注意力质量占比
    """
    if w.dim() == 4:
        w = w[0]
    w = _normalise_rows(w.to(torch.float32))  # (H, L, L)
    ent = attention_entropy(w)  # (H, L)
    valid = w.sum(-1) > 0  # (H, L)
    denom = valid.sum(-1).clamp_min(1)
    ent_mean = (ent * valid).sum(-1) / denom
    max_mass = (w.max(-1).values * valid).sum(-1) / denom
    out: dict[str, np.ndarray] = {
        "entropy": ent_mean.numpy(),
        # 最后一个 query（即"该生成下一个词的位置"）的注意力熵：
        # 这是与 next-token 分布最直接相关的量，长上下文实验的主指标。
        "entropy_last": ent[:, -1].numpy(),
        "max_mass": max_mass.numpy(),
        "max_mass_last": w[:, -1].max(-1).values.numpy(),
    }
    if spans:
        L = w.shape[-1]
        for name, ranges in spans.items():
            mask = torch.zeros(L, dtype=torch.bool)
            for a, b in ranges:
                a, b = max(0, int(a)), min(L, int(b))
                if b > a:
                    mask[a:b] = True
            if not mask.any():
                out[f"span:{name}"] = np.zeros(w.shape[0])
                continue
            mass = w[..., mask].sum(-1)  # (H, L)
            out[f"span:{name}"] = ((mass * valid).sum(-1) / denom).numpy()
    return out


def mean_entropy_profile(per_layer: Iterable[np.ndarray]) -> np.ndarray:
    """把 {layer: (H,)} 聚合成 (layers,) 的熵profile。"""
    return np.array([float(np.mean(x)) for x in per_layer], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 文本级（退化循环 / 语义崩塌）
# --------------------------------------------------------------------------- #
def repetition_rate(ids: Sequence[int], n: int = 4) -> float:
    if len(ids) < n:
        return 0.0
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def distinct_ratio(ids: Sequence[int]) -> float:
    return len(set(ids)) / max(1, len(ids))


def self_overlap(ids: Sequence[int]) -> float:
    """与自身前半段的 4-gram 重叠率，用于量化"复读"。"""
    if len(ids) < 8:
        return 0.0
    half = len(ids) // 2
    head = set(tuple(ids[i : i + 4]) for i in range(half - 3))
    if not head:
        return 0.0
    tail = [tuple(ids[i : i + 4]) for i in range(half, len(ids) - 3)]
    if not tail:
        return 0.0
    return sum(g in head for g in tail) / len(tail)

def attention_jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """两个注意力分布（最后一维是 key 位置）的平均 JSD。

    K/V 量化是否"把注意力推走"的直接度量：它比 logits 层的 JSD 更靠近机制。
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        return float("nan")
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (np.log(p) - np.log(m))).sum(-1)
    kl_qm = (q * (np.log(q) - np.log(m))).sum(-1)
    return float(np.mean(0.5 * (kl_pm + kl_qm)))