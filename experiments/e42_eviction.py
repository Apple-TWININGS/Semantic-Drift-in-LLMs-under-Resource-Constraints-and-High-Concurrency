"""E42 · 上下文淘汰（H2O 式）会不会把正确证据一起踢掉？

我们不真的改 KV cache，而是**等价的注意力屏蔽**：把要淘汰的 token 位置在注意力里置 -inf，
语义上等同于这些位置的 KV 被逐出（它们不再影响任何 query）。

对每个 prompt（6 任务 × 4 剂量）：
1. 先跑一次 forward（output_attentions），取最后一个 query 位置、对层与头平均，得到 **token 质量**；
2. 按块（evidence / contradicted / instruction）汇总质量；
3. 条件：
   - `full`：不淘汰；
   - `evict_contra_low`：在 contradicted 块内，按质量从低到高淘汰 ρ 比例的 token；
   - `evict_contra_rand`：在 contradicted 块内随机淘汰同样数量（对照）；
   - `evict_evidence_low`：在 evidence 块内按质量从低到高淘汰 ρ；
4. ρ ∈ {0.5, 0.25}。读数：margin、翻转、以及"证据是否被淘汰"。

若 H2O 式淘汰按质量排序，而正确证据恰好低质量，就会直接推穿 margin——这正是要找的失效模式。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_HERE.parent))

import transformers.models.qwen2.modeling_qwen2 as mq  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt  # noqa: E402

_EVICT: set[int] = set()
_ORIG = mq.eager_attention_forward


def _patched(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if _EVICT:
        T = key.shape[-2]
        idx = torch.tensor(sorted(_EVICT), device=key.device)
        add = torch.zeros(1, 1, 1, T, device=key.device, dtype=query.dtype)
        add[..., idx] = -1e9
        attention_mask = add if attention_mask is None else attention_mask + add
    return _ORIG(module, query, key, value, attention_mask,
                 scaling=scaling, dropout=dropout, **kwargs)


mq.eager_attention_forward = _patched


def main() -> None:
    global _EVICT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/e42_eviction/rows.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    rows = []
    for task in tasks:
        cids = [int(tok.encode(c, add_special_tokens=False)[0]) for c in task.candidates]
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        ic = task.candidates.index(contra)
        for dose in (1, 2, 3, 4):
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, spans = build_prompt(tok, task, inter)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=1024)

            # 1) 质量：最后一次 forward 的注意力（取最后 query 位置）
            _EVICT = set()
            with torch.no_grad():
                out = model(**enc, output_attentions=True)
            mass = np.mean([a[0, :, -1, :].mean(0).float().numpy() for a in out.attentions], axis=0)
            logits = out.logits[0, -1].float().numpy()

            def margin(lo):
                return float(lo[cids[task.gold]] - lo[cids[ic]])

            def flip(lo):
                return int(int(np.argmax([lo[c] for c in cids])) != task.gold)

            ev_span = np.array([i for a, b in spans.get("evidence", []) for i in range(a, b)])
            ct_span = np.array([i for a, b in spans.get("contradicted", []) for i in range(a, b)])

            conditions = [("full", set())]
            for rho in (0.5, 0.25):
                for name, pool in (("evict_contra_low", ct_span), ("evict_evidence_low", ev_span)):
                    if len(pool) == 0:
                        continue
                    k = max(1, int(len(pool) * rho))
                    order = pool[np.argsort(mass[pool])][:k]
                    conditions.append((f"{name}_{rho}", set(int(x) for x in order)))
                if len(ct_span):
                    rng = np.random.RandomState(0)
                    k = max(1, int(len(ct_span) * rho))
                    conditions.append((f"evict_contra_rand_{rho}",
                                       set(int(x) for x in rng.choice(ct_span, k, replace=False))))

            for name, ev in conditions:
                if name == "full":
                    mg, fl = margin(logits), flip(logits)
                else:
                    _EVICT = ev
                    with torch.no_grad():
                        o2 = model(**enc)
                    lo = o2.logits[0, -1].float().numpy()
                    mg, fl = margin(lo), flip(lo)
                    _EVICT = set()
                rows.append({"task": task.id, "dose": dose, "cond": name, "rho": name.split("_")[-1] if name != "full" else "1.0",
                             "margin": round(mg, 3), "flip": fl,
                             "evicted": len(ev), "n_tokens": int(enc["input_ids"].shape[1])})
            print(f"{task.id} n={dose} " + " | ".join(
                f"{r['cond']}={r['margin']:+.2f}/{r['flip']}" for r in rows[-len(conditions):]), flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print("rows:", len(rows), "->", out)


if __name__ == "__main__":
    main()
