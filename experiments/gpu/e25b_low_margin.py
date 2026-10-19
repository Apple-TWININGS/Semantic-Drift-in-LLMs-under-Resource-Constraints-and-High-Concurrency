"""E25b · 低 margin 情况下的 batch invariance：batch 抖动会不会把答案翻掉？

E25 用的是普通 prompt，margin 大，batch 变化（max |Δlogit| ≈ 0.8）没有翻答案。
但本项目的核心发现是"margin 接近 0 时最容易翻"。这里用矛盾干扰把 margin 压到 2 以内，
再看 batch=1 与 batch=8 的 argmax 是否一致。

如果低 margin 组出现翻转，说明：**线上批处理本身就是一个漂移源**，
所有"单条前向"实验的结论都要标注 batch 条件。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from driftlab.injection.interference import InterferenceRecipe, build_interference  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), dim=-1)
    pb = torch.softmax(b.double(), dim=-1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def candidate_ids(tok, task) -> list[int]:
    ids = []
    for c in task.candidates:
        enc = tok(c, add_special_tokens=False)["input_ids"]
        ids.append(enc[0])
    return ids


def margin_of(logits: torch.Tensor, cids: list[int], gold: int) -> float:
    vals = [float(logits[i]) for i in cids]
    best = max(v for i, v in enumerate(vals) if i != gold)
    return vals[gold] - best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-margin", type=float, default=2.0)
    ap.add_argument("--out", default="results/gpu/e25b_low_margin.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    ).eval()

    tasks = [t for t in build_tasks(per_family=6) if t.family in ("retrieval", "comparison")]

    # 构造低 margin prompt：4 条矛盾记录
    items = []
    for task in tasks:
        inter = InterferenceRecipe("dmg", "contradictory", n_docs=5, evidence_rank=0, n_conflict=4)
        system, user, _ = build_interference(task, inter)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        items.append({"task": task.id, "text": text, "cids": candidate_ids(tok, task), "gold": task.gold})

    def collect(items, bs):
        out = []
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            enc = tok([it["text"] for it in chunk], return_tensors="pt", padding="longest", truncation=True, max_length=1024)
            enc = {k: v.to("cuda") for k, v in enc.items()}
            with torch.inference_mode():
                lg = model(**enc).logits
            lens = enc["attention_mask"].sum(dim=1) - 1
            for b in range(len(chunk)):
                out.append(lg[b, int(lens[b])].float().cpu())
        return out

    l1 = collect(items, 1)
    l8 = collect(items, 8)

    result = {"model": args.model, "dtype": args.dtype, "n_tasks": len(items), "rows": []}
    flips = 0
    low_margin_n = 0
    for item, a, b in zip(items, l1, l8):
        m = margin_of(a, item["cids"], item["gold"])
        flip = int(a.argmax() != b.argmax())
        flips += flip
        if abs(m) < args.max_margin:
            low_margin_n += 1
        result["rows"].append({
            "task": item["task"], "margin_bs1": round(m, 3),
            "max_abs_diff": round(float((a - b).abs().max()), 4),
            "jsd": round(jsd(a, b), 6), "argmax_flip": flip,
        })
    result["n_flip"] = flips
    result["flip_rate"] = round(flips / len(items), 3)
    result["n_low_margin"] = low_margin_n
    result["mean_margin_bs1"] = round(sum(r["margin_bs1"] for r in result["rows"]) / len(items), 3)
    result["mean_jsd"] = round(sum(r["jsd"] for r in result["rows"]) / len(items), 6)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=1))
    for r in result["rows"]:
        print(r)
    print("→", out)


if __name__ == "__main__":
    main()
