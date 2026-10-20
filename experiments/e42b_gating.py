"""E42b · 门控加权（不删除，只降权）：把矛盾块的注意力压下去，能否把翻转修正回来？

对同一批 prompt（6 任务 × 4 剂量），在 softmax 前给指定块加偏置：

- `bias_contra_-2/-5/-10/-20`：矛盾块注意力 −λ（负偏置）；
- `bias_evidence_+2/+5`：证据块注意力 +λ（正偏置）；
- 对照 `full`。

与 E42（直接删除）互补：门控是"软淘汰"，不改变 token 数，部署上更安全。
读数：margin、翻转率、新增/修回。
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


def main() -> None:
    global _BIAS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/e42b_gating/rows.jsonl")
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
            ev = [i for a, b in spans.get("evidence", []) for i in range(a, b)]
            ct = [i for a, b in spans.get("contradicted", []) for i in range(a, b)]

            def run(bias: dict[int, float]):
                global _BIAS
                _BIAS = bias
                with torch.no_grad():
                    lo = model(**enc).logits[0, -1].float().numpy()
                _BIAS = {}
                mg = float(lo[cids[task.gold]] - lo[cids[ic]])
                fl = int(int(np.argmax([lo[c] for c in cids])) != task.gold)
                return round(mg, 3), fl

            conds = [("full", {})]
            for lam in (2, 5, 10, 20):
                conds.append((f"bias_contra_-{lam}", {i: -float(lam) for i in ct}))
            for lam in (2, 5):
                conds.append((f"bias_evidence_+{lam}", {i: float(lam) for i in ev}))
            for name, bias in conds:
                mg, fl = run(bias)
                rows.append({"task": task.id, "dose": dose, "cond": name,
                             "margin": mg, "flip": fl})
            print(f"{task.id} n={dose} " + " | ".join(
                f"{r['cond']}={r['margin']:+.2f}/{r['flip']}" for r in rows[-len(conds):]), flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print("rows:", len(rows), "->", out)


if __name__ == "__main__":
    main()
