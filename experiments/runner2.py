"""v2 实验骨架：GenTask + 参考条件 + 条件化的干预。

与 v1 的 `harness.py` 的区别：

1. 任务是**模板化生成**的（`taskgen`），因此可以按任务做留出划分与交叉验证；
2. 参考条件自带"正确证据"（retrieval/comparison/multihop 必须有证据才可答）；
3. 一次条件化干预同时记录：分布漂移、答案 margin、是否正确、注意力质量；
4. 每一行都带 `split`（train/test）与 `family`，供分组交叉验证直接使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from driftlab.harness import Observation, observe
from driftlab.injection.interference import InterferenceRecipe, build_interference, distractor_dose
from driftlab.metrics import answer_stats, attention_jsd, drift_report, jsd
from driftlab.taskgen import GenTask, split_tasks
from driftlab.tasks import render_chat


@dataclass
class Condition:
    """一次受控干预。"""

    name: str
    factor: str
    level: str
    quant: Any = None                 # QuantRecipe | None
    interference: InterferenceRecipe | None = None
    dose: float = 0.0                 # 数值化的干预剂量（用于阈值模型）
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskRef:
    task: GenTask
    split: str
    text: str
    spans: dict[str, list[tuple[int, int]]]
    obs: Observation
    cand_ids: list[int]
    gold: int
    ref_stats: dict[str, float]


def candidate_ids(tokenizer, task: GenTask) -> list[int]:
    return [int(tokenizer.encode(c, add_special_tokens=False)[0]) for c in task.candidates]


def _prompt_for(task: GenTask, interference: InterferenceRecipe | None):
    if interference is None or not interference.has_context:
        blocks = [("instruction", task.user)]
        return render_chat(None, task.system, task.user) if False else None, blocks
    return None, None


def build_prompt(tokenizer, task: GenTask, interference: InterferenceRecipe | None):
    """返回 (text, token_spans)。"""
    if interference is None or not interference.has_context:
        text = render_chat(tokenizer, task.system, task.user)
        from driftlab.injection.context import char_spans_to_tokens, segment_spans

        blocks = [("instruction", task.user)]
        char_spans = segment_spans(text, blocks)
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return text, char_spans_to_tokens(enc["offset_mapping"], char_spans)

    from driftlab.injection.interference import render_with_spans

    return render_with_spans(tokenizer, task, interference)


def reference_user_text(task) -> tuple[str | None, str]:
    """reference 条件的 (system, user) —— 多轮实验里"第一轮"必须带同样的证据上下文。"""
    if getattr(task, "evidence", None):
        system, user, _ = build_interference(
            task, InterferenceRecipe("ref", "none", n_docs=1)
        )
        return system, user
    return task.system, task.user


def make_taskref(
    bundle,
    task: GenTask,
    split: str,
    *,
    max_tokens: int = 1024,
    evidence: bool = True,
) -> TaskRef:
    """参考条件：只有正确证据（若任务需要），无干扰、fp32。"""
    inter = None
    if evidence and getattr(task, "evidence", None):
        inter = InterferenceRecipe("ref_evidence", "none", n_docs=1, evidence_rank=0)
    text, spans = build_prompt(bundle.tokenizer, task, inter)
    obs, _ = observe(bundle, text, spans=spans, max_tokens=max_tokens)
    cids = candidate_ids(bundle.tokenizer, task)
    stats = answer_stats(obs.logits, cids, task.gold)
    return TaskRef(
        task=task,
        split=split,
        text=text,
        spans=spans,
        obs=obs,
        cand_ids=cids,
        gold=task.gold,
        ref_stats=stats,
    )


def make_taskrefs(
    bundle,
    tasks: Sequence[GenTask],
    *,
    max_tokens: int = 1024,
    test_ratio: float = 0.34,
) -> list[TaskRef]:
    train, test = split_tasks(list(tasks), test_ratio)
    split_of = {t.id: "train" for t in train} | {t.id: "test" for t in test}
    return [
        make_taskref(bundle, t, split_of[t.id], max_tokens=max_tokens) for t in tasks
    ]


def run_condition(
    bundle,
    ref: TaskRef,
    cond: Condition,
    *,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """执行一次干预，返回一行结构化记录。"""
    inter = cond.interference
    text, spans = build_prompt(bundle.tokenizer, ref.task, inter)
    obs, qstats = observe(
        bundle, text, spans=spans, recipe=cond.quant, max_tokens=max_tokens
    )
    stats = answer_stats(obs.logits, ref.cand_ids, ref.gold)
    drift = drift_report(
        ref.obs.logits,
        obs.logits,
        target_token=ref.cand_ids[ref.gold],
        candidate_ids=ref.cand_ids,
        candidate_gold=ref.gold,
    )
    row: dict[str, Any] = {
        "task": ref.task.id,
        "family": ref.task.family,
        "split": ref.split,
        "cond": cond.name,
        "factor": cond.factor,
        "level": cond.level,
        "dose": cond.dose,
        "n_ctx": obs.n_ctx,
        "ref_n_ctx": ref.obs.n_ctx,
        "jsd": drift["jsd"],
        "jsd_cand": drift.get("jsd_cand", float("nan")),
        "flip": drift.get("cand_top1_flip", float("nan")),
        "correct": stats["cand_acc"],
        "correct_ref": ref.ref_stats["cand_acc"],
        "margin": stats["margin"],
        "margin_ref": ref.ref_stats["margin"],
        "gold_prob": stats["gold_prob"],
        "gold_prob_ref": ref.ref_stats["gold_prob"],
        "margin_drop": ref.ref_stats["margin"] - stats["margin"],
        "logit_shift": drift.get("target_logit_shift", float("nan")),
        "seconds": obs.seconds,
        **{f"ref_{k}": v for k, v in ref.obs.attn.items()},
        **{f"attn_{k}": v for k, v in obs.attn.items()},
    }
    row.update({k: v for k, v in qstats.items()})
    if inter is not None:
        row["doc_type"] = inter.doc_type
        row["n_docs"] = inter.n_docs
        row["evidence_rank"] = inter.evidence_rank
        row["distractor_dose"] = distractor_dose(inter)
    attn_jsd_v = float("nan")
    if ref.obs.rows is not None and obs.rows is not None and ref.obs.rows.shape == obs.rows.shape:
        attn_jsd_v = attention_jsd(ref.obs.rows, obs.rows)
    row["attn_jsd"] = attn_jsd_v
    row.update(cond.extra)
    return row


def summarize_rows(rows: Sequence[Mapping[str, Any]], by: Sequence[str]) -> list[dict]:
    """按若干键分组求均值（只对数值列）。"""
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for r in rows:
        key = tuple(r.get(k) for k in by)
        groups.setdefault(key, []).append(r)

    numeric = sorted(
        {
            k
            for r in rows
            for k, v in r.items()
            if isinstance(v, (int, float)) and k not in by
        }
    )
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = {k: v for k, v in zip(by, key)}
        rec["n"] = len(rs)
        for k in numeric:
            vals = [float(r[k]) for r in rs if isinstance(r.get(k), (int, float))]
            rec[k] = sum(vals) / len(vals) if vals else float("nan")
        out.append(rec)
    return out
