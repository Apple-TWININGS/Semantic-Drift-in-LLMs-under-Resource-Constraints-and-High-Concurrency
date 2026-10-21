"""E45 · 没有 logits 时，用多次采样估计 margin，再跑冲突检测。

思路：API 只给答案，但可以**采样 K 次**估概率：
    margin_hat = log( (n_gold+0.5) / (n_contra+0.5) )
然后沿用 E43 的 leave-one-record-out：Δ_k = margin_hat(去掉记录 k) − margin_hat(全部)。
若 Δ_k 大 → 记录 k 是可疑冲突源。

对照：
- 答案级（E43-API，DeepSeek record 0.36）；
- margin 级（E43 本地 0.5B，0.95 recall）。

用法：
    python experiments/e45_sampling_margin.py --provider deepseek \\
        --base-url https://api.deepseek.com --model deepseek-chat \\
        --limit 4 --samples 10 --out results/e45_sampling/deepseek.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def creds(provider: str) -> str:
    env = f"{provider.upper()}_API_KEY"
    if os.environ.get(env):
        return os.environ[env].strip()
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    k = (d.get("refs") or {}).get(env)
    if not k:
        raise SystemExit(f"缺少 {env}")
    return k


def parse(reply: str, cands: list[str]) -> str | None:
    t = (reply or "").strip()
    hits = [c for c in cands if c in t]
    if not hits:
        return None
    return max(hits, key=len) if len(hits) > 1 else hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="results/e43_detect_api/prompts.json")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))[: args.limit]

    def counts(text: str, cands: list[str], n: int) -> dict[str, int]:
        out = {c: 0 for c in cands}
        for _ in range(n):
            if args.sleep:
                time.sleep(args.sleep)
            r = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": text}],
                max_tokens=args.max_tokens, temperature=1.0,
            )
            a = parse(r.choices[0].message.content or "", cands)
            if a is not None:
                out[a] += 1
        return out

    rows = []
    for p in prompts:
        text, cands, gold = p["text"], p["candidates"], p["gold"]
        contra = cands[p["contra_idx"]]
        n = args.samples

        def margin_hat(cnt: dict[str, int]) -> float:
            g = cnt.get(cands[gold], 0)
            c = cnt.get(contra, 0)
            return math.log((g + 0.5) / (c + 0.5))

        full = counts(text, cands, n)
        m0 = margin_hat(full)
        deltas, labels = [], []
        for rec in p["records"]:
            stripped = text[: rec["a"]] + text[rec["b"]:].lstrip("\n")
            cnt = counts(stripped, cands, n)
            deltas.append(margin_hat(cnt) - m0)
            labels.append(int(rec["is_contra"]))
        order = np.argsort(deltas)[::-1]
        top1 = int(labels[order[0]]) if labels else 0
        auc = None
        if 0 < sum(labels) < len(labels):
            try:
                from driftlab.stats import roc_auc
                auc = round(float(roc_auc(deltas, labels)), 3)
            except Exception:
                # 无依赖的 Mann-Whitney AUC（并列按 0.5）
                pos = [d for d, l in zip(deltas, labels) if l == 1]
                neg = [d for d, l in zip(deltas, labels) if l == 0]
                s = sum((1.0 if p_ > n_ else 0.5 if p_ == n_ else 0.0) for p_ in pos for n_ in neg)
                auc = round(s / (len(pos) * len(neg)), 3)
        rows.append({"task": p["task"], "dose": p["dose"], "full_counts": full,
                     "deltas": [round(d, 3) for d in deltas], "labels": labels,
                     "top1_hit": top1, "auc": auc})
        print(f"{p['task']} n={p['dose']} full={full} deltas={[round(d,2) for d in deltas]} "
              f"labels={labels} top1={top1}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    hits = sum(r["top1_hit"] for r in rows)
    aucs = [r["auc"] for r in rows if r["auc"] is not None]
    print(f"\n{args.model} | prompts={len(rows)} Top-1 命中 {hits}/{len(rows)} | "
          f"AUC 均值 {np.mean(aucs) if aucs else float('nan'):.3f}")


if __name__ == "__main__":
    main()
