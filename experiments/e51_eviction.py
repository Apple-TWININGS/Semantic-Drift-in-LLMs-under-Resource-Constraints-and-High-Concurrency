"""E51 · 真实 KV 淘汰：在 prefill 后按 attention 重要性真实删 token，再前向。

与 E42 的"注意力屏蔽"不同：这里**真的把 token 从输入里删掉**（重建 input_ids），
所以是真实淘汰，而不是 softmax 前加 −inf。

策略（上下文预算 50%）：
- full：不淘汰；
- h2o：按"最后一层最后一个 query 的注意力"累计重要性，保留 top-50%；
- contra_drop：删掉矛盾块（整块）；
- evidence_drop：删掉证据块（整块）；
- random：随机保留 50%。

始终保留 instruction（问题 + assistant cue），保证最后一个 token 不变。

用法（A800）：
    python e51_eviction.py --prompts prompts.json --out results/e51 --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--out", default="results/e51")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    random.seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(args.device).eval()

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    rows = []
    for p in prompts:
        ids = tok(p["text"], return_tensors="pt").input_ids[0]
        cids = [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]
        n = len(ids)
        keep = set(range(n))
        span_tokens = {}
        for label, ranges in p["spans"].items():
            for a, b in ranges:
                span_tokens.setdefault(label, []).extend(range(a, b))
        ctx = set()
        for label in ("evidence", "contradicted", "distractor"):
            ctx |= set(span_tokens.get(label, []))
        instr = set(span_tokens.get("instruction", []))

        def forward(idx):
            x = torch.tensor([sorted(idx)], dtype=torch.long, device=args.device)
            with torch.inference_mode():
                out = model(x, output_attentions=True)
            lg = out.logits[0, -1]
            m = float(lg[cids[p["gold"]]] - float(lg[cids[p["contra_idx"]]]))
            pred = int(max(range(len(cids)), key=lambda i: float(lg[cids[i]])))
            attn = out.attentions  # tuple of (1, heads, q, k)
            last = torch.stack([a[0, :, -1, :].mean(0) for a in attn]).mean(0)  # (k,)
            return m, pred, last

        # full
        m0, pred0, imp = forward(keep)
        rows.append({"task": p["task"], "dose": p["dose"], "cond": "full", "margin": round(m0, 3), "flip": 0})

        # 重要性：只对上下文 token
        ctx_list = sorted(ctx)
        imp_np = imp.detach().float().cpu().numpy()
        order = sorted(ctx_list, key=lambda i: -imp_np[i])
        budget_n = max(1, int(len(ctx_list) * args.budget))

        strategies = {
            "h2o": set(order[:budget_n]),
            "contra_drop": set(ctx_list) - set(span_tokens.get("contradicted", [])),
            "evidence_drop": set(ctx_list) - set(span_tokens.get("evidence", [])),
            "random": set(random.sample(ctx_list, min(budget_n, len(ctx_list)))),
        }
        for name, kept_ctx in strategies.items():
            kept = instr | kept_ctx
            m, pred, _ = forward(kept)
            rows.append({"task": p["task"], "dose": p["dose"], "cond": name,
                         "margin": round(m, 3), "flip": int(pred != pred0)})

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                    encoding="utf-8")

    summary = {}
    for cond in ("full", "h2o", "contra_drop", "evidence_drop", "random"):
        rs = [r for r in rows if r["cond"] == cond]
        summary[cond] = {"margin_mean": round(sum(r["margin"] for r in rs) / len(rs), 3),
                         "flip_rate": round(sum(r["flip"] for r in rs) / len(rs), 3),
                         "n": len(rs)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
