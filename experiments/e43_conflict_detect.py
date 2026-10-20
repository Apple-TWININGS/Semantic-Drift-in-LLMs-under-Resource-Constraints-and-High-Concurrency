"""E43 · 非 oracle 冲突源检测：leave-one-record-out。

对每个 prompt 的每条 `[记录k]`，单独把它从注意力里屏蔽（等价"如果没有这条记录"），重算 margin：

    Δ_k = margin(去掉记录 k) − margin(全部记录)

Δ_k 越大，说明"去掉它之后模型更接近正确答案" → 它是**可疑冲突源**。

评估：
- 用任务自带的 `contradicted` 文本给记录打 oracle 标签；
- 检测指标：Top-1 是否命中冲突源、AUC(Δ, 是否冲突源)、以及"检测+门控"端到端修回多少翻转。

注：这是**检测器**，不需要预先知道哪条是矛盾；oracle 只用于打分。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_HERE.parent))

import transformers.models.qwen2.modeling_qwen2 as mq  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.stats import roc_auc  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt  # noqa: E402

_BIAS: dict[int, float] = {}
_ORIG = mq.eager_attention_forward


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if _BIAS:
        T = key.shape[-2]
        add = torch.zeros(1, 1, 1, T, device=key.device, dtype=query.dtype)
        for pos, val in _BIAS.items():
            if pos < T:
                add[..., pos] = val
        attention_mask = add if attention_mask is None else attention_mask + add
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def record_spans(text: str) -> list[tuple[int, int]]:
    marks = [(m.start(), int(m.group(1))) for m in re.finditer(r"\[记录(\d+)\]", text)]
    spans = []
    for i, (start, _) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        spans.append((start, end))
    return spans


def main() -> None:
    global _BIAS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/e43_detect/rows.jsonl")
    ap.add_argument("--gate", type=float, default=-5.0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    rows = []
    for task in tasks:
        cids = [int(tok.encode(c, add_special_tokens=False)[0]) for c in task.candidates]
        contra_text = (task.meta or {}).get("contradicted")
        if contra_text is None or contra_text not in task.candidates:
            continue
        ic = task.candidates.index(contra_text)
        for dose in (1, 2, 3, 4):
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, _spans = build_prompt(tok, task, inter)
            spans = record_spans(text)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=1024,
                      return_offsets_mapping=True)
            offs = enc["offset_mapping"][0].tolist()
            enc.pop("offset_mapping")

            def tok_range(cs: int, ce: int) -> list[int]:
                return [i for i, (a, b) in enumerate(offs) if b > cs and a < ce]

            def margin(bias: dict[int, float]) -> float:
                global _BIAS
                _BIAS = bias
                with torch.no_grad():
                    lo = model(**enc).logits[0, -1].float().numpy()
                _BIAS = {}
                return float(lo[cids[task.gold]] - lo[cids[ic]])

            base = margin({})
            deltas, is_contra, gate_bias = [], [], {}
            for (cs, ce) in spans:
                ids = tok_range(cs, ce)
                mg = margin({i: -1e9 for i in ids})
                d = mg - base
                deltas.append(d)
                seg = text[cs:ce]
                is_contra.append(int(contra_text in seg))
                gate_bias[tuple(ids)] = d

            n_contra = max(1, sum(is_contra))
            order = np.argsort(deltas)[::-1]
            top1_hit = int(is_contra[order[0]]) if is_contra else 0
            topk_hits = sum(is_contra[i] for i in order[:n_contra])
            auc = roc_auc(deltas, is_contra) if 0 < sum(is_contra) < len(is_contra) else float("nan")

            # 检测 + 门控：把 Top-1 记录降权（若不是冲突源，就是误伤）
            best = order[0]
            gate = {i: args.gate for i in tok_range(*spans[best])}
            mg_gated = margin(gate)
            rows.append({
                "task": task.id, "dose": dose, "n_records": len(spans),
                "n_contra": sum(is_contra), "base_margin": round(base, 3),
                "top1_hit": top1_hit, "topk_hits": topk_hits,
                "recall_at_n": round(topk_hits / max(1, sum(is_contra)), 3),
                "auc": round(float(auc), 3) if auc == auc else None,
                "gated_margin": round(mg_gated, 3),
                "base_flip": int(base < 0), "gated_flip": int(mg_gated < 0),
                "max_delta": round(float(max(deltas)), 3),
            })
            print(f"{task.id} n={dose} rec={len(spans)} contra={sum(is_contra)} "
                  f"top1={top1_hit} auc={rows[-1]['auc']} "
                  f"margin {base:+.2f}→{mg_gated:+.2f}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    n = len(rows)
    print(f"\nTop-1 命中 {sum(r['top1_hit'] for r in rows)}/{n}；"
          f"平均 recall@n {np.mean([r['recall_at_n'] for r in rows]):.3f}；"
          f"AUC 均值 {np.nanmean([r['auc'] for r in rows if r['auc'] is not None]):.3f}")
    print(f"端到端门控：翻转 {sum(r['base_flip'] for r in rows)}/{n} → {sum(r['gated_flip'] for r in rows)}/{n}")


if __name__ == "__main__":
    main()
