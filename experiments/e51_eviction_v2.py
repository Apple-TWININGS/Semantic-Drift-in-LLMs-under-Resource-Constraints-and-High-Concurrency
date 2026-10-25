# -*- coding: utf-8 -*-
"""E51 v2：按"整条记录"真实淘汰（用 token 索引直接切片，避免位置错位）。

策略（5 条记录保留 2 条）：
- full：全部；
- h2o_doc：按"最后 query 对各记录块的注意力总量"保留 top-2；
- random_doc：随机保留 2 条；
- contra_drop：删矛盾记录；
- evidence_drop：删证据记录。

指标：正确率（pred==gold）与 margin。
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
    ap.add_argument("--prompts", default="prompts_e51.json")
    ap.add_argument("--out", default="results/e51v2")
    ap.add_argument("--keep", type=int, default=2)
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
        ids = tok(p["text"], return_tensors="pt", add_special_tokens=False).input_ids[0]
        n = int(ids.shape[0])
        cids = [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]

        def rng(a, b):
            return list(range(max(0, min(int(a), n - 1)), max(0, min(int(b), n))))

        instr = [i for a, b in p["spans"].get("instruction", []) for i in rng(a, b)]
        blocks = []
        for label in ("evidence", "contradicted", "distractor"):
            for a, b in p["spans"].get(label, []):
                r = rng(a, b)
                if r:
                    blocks.append((label, r))

        def forward(keep):
            keep = sorted(set(keep))
            x = ids[keep].unsqueeze(0).to(args.device)
            with torch.inference_mode():
                out = model(x, output_attentions=True)
            lg = out.logits[0, -1]
            m = float(lg[cids[p["gold"]]] - float(lg[cids[p["contra_idx"]]]))
            pred = int(max(range(len(cids)), key=lambda i: float(lg[cids[i]])))
            last = torch.stack([a[0, :, -1, :].mean(0) for a in out.attentions]).mean(0)
            return m, pred, last.detach().float().cpu().numpy()

        # full：用原始 ids 前向，importance 与 token 索引一一对应
        with torch.inference_mode():
            out = model(ids.unsqueeze(0).to(args.device), output_attentions=True)
        lg = out.logits[0, -1]
        m0 = float(lg[cids[p["gold"]]] - float(lg[cids[p["contra_idx"]]]))
        pred0 = int(max(range(len(cids)), key=lambda i: float(lg[cids[i]])))
        imp = torch.stack([a[0, :, -1, :].mean(0) for a in out.attentions]).mean(0).float().cpu().numpy()
        rows.append({"task": p["task"], "dose": p["dose"], "cond": "full",
                     "margin": round(m0, 3), "correct": int(pred0 == p["gold"])})

        mass = [(sum(imp[i] for i in b), label, b) for label, b in blocks]
        order = sorted(range(len(mass)), key=lambda i: -mass[i][0])
        keep_n = min(args.keep, len(blocks))
        chosen = {
            "h2o_doc": [order[i] for i in range(keep_n)],
            "random_doc": random.sample(range(len(blocks)), keep_n),
            "contra_drop": [i for i, (l, _) in enumerate(blocks) if l != "contradicted"],
            "evidence_drop": [i for i, (l, _) in enumerate(blocks) if l != "evidence"],
        }
        for name, idxs in chosen.items():
            kept = instr + [i for j in idxs for i in blocks[j][1]]
            m, pred, _ = forward(kept)
            rows.append({"task": p["task"], "dose": p["dose"], "cond": name,
                         "margin": round(m, 3), "correct": int(pred == p["gold"])})

    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                    encoding="utf-8")
    summary = {}
    for cond in ("full", "h2o_doc", "random_doc", "contra_drop", "evidence_drop"):
        rs = [r for r in rows if r["cond"] == cond]
        summary[cond] = {"acc": round(sum(r["correct"] for r in rs) / len(rs), 3),
                         "margin_mean": round(sum(r["margin"] for r in rs) / len(rs), 3),
                         "n": len(rs)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
