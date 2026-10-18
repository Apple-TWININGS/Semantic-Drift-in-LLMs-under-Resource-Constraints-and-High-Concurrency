"""实验骨架：一次前向 → 一条可落盘的记录。

设计约束
--------
- **reference 只算一次**：干净 prompt 的 logits 与注意力统计被缓存，所有干预都与它比；
- **每条记录自带条件**：模型、配方、上下文长度、片段长度都写进行里，
  后面做回归时不需要再从文件名反推；
- **JSONL 是唯一真相**：CSV/图表/report 都是它的投影，避免"图对了但数据不知道在哪"。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from .injection.quant import QuantRecipe, apply_quant
from .metrics import drift_report
from .probe import AttentionProbe, aggregate_stats


@dataclass
class Observation:
    text: str
    ids: torch.Tensor
    logits: torch.Tensor
    attn: dict[str, float]
    n_tokens: int
    seconds: float
    rows: np.ndarray | None = None   # 最后一层 query 的注意力分布 (layers, H, L)

    @property
    def n_ctx(self) -> int:
        return int(self.n_tokens)


@dataclass
class Reference:
    """干净条件下的读数，作为所有漂移量的零点。"""

    obs: Observation
    task_id: str
    candidate_ids: Sequence[int] | None = None
    gold: int | None = None


def truncate_to(bundle, text: str, max_tokens: int) -> tuple[torch.Tensor, str]:
    """从**左侧**截断（保留指令与最后的问题），返回 (ids, 截断后文本)。

    长上下文实验里噪声大部分在左侧，砍掉它等价于"这次检索少召回几条"。
    """
    enc = bundle.encode(text)
    ids = enc["input_ids"]
    if ids.shape[1] <= max_tokens:
        return ids, text
    keep = ids[:, -max_tokens:]
    return keep, bundle.decode(keep[0].tolist())


def observe(
    bundle,
    text: str,
    *,
    spans: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    with_probe: bool = True,
    recipe: QuantRecipe | None = None,
    max_tokens: int = 1024,
    layers: Sequence[int] | None = None,
) -> tuple[Observation, dict[str, float]]:
    """跑一次前向，返回 (观察结果, 量化扰动统计)。"""
    t0 = time.time()
    ids, used_text = truncate_to(bundle, text, max_tokens)
    qstats: dict[str, float] = {
        "weight_rel_err": 0.0,
        "act_rel_err": 0.0,
        "kv_rel_err": 0.0,
        "kv_err_norm": 0.0,
        "kv_coherence": 0.0,
        "w_qk_rel_err": 0.0,
        "w_vo_rel_err": 0.0,
    }

    if recipe is None or recipe.is_noop:
        probe = (
            AttentionProbe(bundle.model, spans=spans, layers=layers) if with_probe else None
        )
        if probe is not None:
            with probe:
                probe.reset()
                with torch.inference_mode():
                    out = bundle.model(
                        input_ids=ids, use_cache=False, output_attentions=True
                    )
                stats = probe.take()
        else:
            with torch.inference_mode():
                out = bundle.model(input_ids=ids, use_cache=False)
            stats = None
        logits = out.logits[0, -1].float()
    else:
        with apply_quant(bundle.model, recipe) as qstats:
            probe = (
                AttentionProbe(bundle.model, spans=spans, layers=layers) if with_probe else None
            )
            if probe is not None:
                with probe:
                    probe.reset()
                    with torch.inference_mode():
                        out = bundle.model(
                            input_ids=ids, use_cache=False, output_attentions=True
                        )
                    stats = probe.take()
            else:
                with torch.inference_mode():
                    out = bundle.model(input_ids=ids, use_cache=False)
                stats = None
            logits = out.logits[0, -1].float()

    attn = aggregate_stats(stats) if stats is not None else {}
    last_rows = stats.get("last_rows") if stats is not None else None
    obs = Observation(
        text=used_text,
        ids=ids,
        logits=logits,
        attn=attn,
        n_tokens=int(ids.shape[1]),
        seconds=time.time() - t0,
        rows=last_rows,
    )
    return obs, qstats


def reference(bundle, task, recipe=None, **kw) -> Reference:
    from .injection.context import ContextRecipe, prompt_with_spans
    from .tasks import candidate_ids

    ctx = recipe or ContextRecipe("clean")
    text, spans = prompt_with_spans(bundle.tokenizer, task, ctx)
    obs, _ = observe(bundle, text, spans=spans, **kw)
    cids, _ = candidate_ids(bundle.tokenizer, task)
    return Reference(obs=obs, task_id=task.id, candidate_ids=cids, gold=task.gold)


def drift_row(
    ref: Reference,
    obs: Observation,
    *,
    factor: str,
    level: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """把一次干预读数变成一行记录。"""
    target_id = None
    if ref.candidate_ids is not None and ref.gold is not None:
        target_id = int(ref.candidate_ids[ref.gold])
    m = drift_report(
        ref.obs.logits,
        obs.logits,
        target_token=target_id,
        candidate_ids=ref.candidate_ids,
        candidate_gold=ref.gold,
    )
    row: dict[str, Any] = {
        "task": ref.task_id,
        "factor": factor,
        "level": level,
        "n_ctx_ref": ref.obs.n_ctx,
        "n_ctx": obs.n_ctx,
        "ctx_growth": obs.n_ctx / max(1, ref.obs.n_ctx),
        "seconds": obs.seconds,
        **{f"ref_{k}": v for k, v in ref.obs.attn.items()},
        **{f"attn_{k}": v for k, v in obs.attn.items()},
        **m,
    }
    if ref.obs.attn and obs.attn:
        row["d_entropy"] = obs.attn.get("entropy_mean", float("nan")) - ref.obs.attn.get(
            "entropy_mean", float("nan")
        )
        row["d_query_entropy"] = obs.attn.get(
            "query_entropy", float("nan")
        ) - ref.obs.attn.get("query_entropy", float("nan"))
    if extra:
        row.update(dict(extra))
    return row


# --------------------------------------------------------------------------- #
# 落盘
# --------------------------------------------------------------------------- #
class Recorder:
    """JSONL 追加写入 + 内存聚合，供脚本边跑边看。"""

    def __init__(self, path: str | Path, meta: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict[str, Any]] = []
        self.meta = dict(meta or {})
        self._f = self.path.open("a", encoding="utf-8")

    def add(self, row: Mapping[str, Any]) -> dict[str, Any]:
        rec = dict(row)
        rec.setdefault("ts", round(time.time(), 3))
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()
        self.rows.append(rec)
        return rec

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def rows_to_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    import csv

    rows = list(rows)
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))
