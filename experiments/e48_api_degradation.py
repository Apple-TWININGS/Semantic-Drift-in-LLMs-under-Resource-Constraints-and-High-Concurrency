"""E48 · 各大托管模型的"降智曲线"：剂量 1→6，采样估 margin。

每个 prompt（任务 × 剂量）采样 K 次，统计候选词频：
    margin_hat = log( (n_gold + 0.5) / (n_contra + 0.5) )
    flip_hat   = 众数候选 ≠ gold

对每个 vendor 给出：margin_hat(dose) 曲线、onset（首次 <0）、预警点（首次 <50% 起点）、
flip_hat(dose)。可与本地 0.5B 的 E47a（onset=4、窗口=2）直接对照。

用法：
    python experiments/e48_api_degradation.py --provider deepseek \\
        --base-url https://api.deepseek.com --model deepseek-chat \\
        --samples 6 --out results/e48_api/deepseek.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

import yaml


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
    ap.add_argument("--prompts", default="results/e48_api/prompts.json")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))

    rows = []
    for p in prompts:
        text, cands, gold = p["text"], p["candidates"], p["gold"]
        contra = cands[p["contra_idx"]]
        cnt = {c: 0 for c in cands}
        for _ in range(args.samples):
            if args.sleep:
                time.sleep(args.sleep)
            r = client.chat.completions.create(
                model=args.model, messages=[{"role": "user", "content": text}],
                max_tokens=args.max_tokens, temperature=args.temperature)
            a = parse(r.choices[0].message.content or "", cands)
            if a is not None:
                cnt[a] += 1
        g, c = cnt[cands[gold]], cnt[contra]
        m = math.log((g + 0.5) / (c + 0.5))
        top = max(cnt, key=cnt.get)
        rows.append({"task": p["task"], "dose": p["dose"], "counts": cnt,
                     "margin_hat": round(m, 3), "flip_hat": int(top != cands[gold])})
        print(f"{p['task']} n={p['dose']} gold={g} contra={c} m={m:+.2f} flip={rows[-1]['flip_hat']}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    summary = {}
    for task, rs in by_task.items():
        rs.sort(key=lambda x: x["dose"])
        margins = [x["margin_hat"] for x in rs]
        onset = next((x["dose"] for x in rs if x["margin_hat"] < 0), None)
        warn = next((x["dose"] for x, m in zip(rs, margins) if m < 0.5 * margins[0]), None)
        summary[task] = {"margins": margins, "onset": onset, "warn": warn,
                         "flips": [x["flip_hat"] for x in rs]}
    (out.parent / (out.stem + ".summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:1200])


if __name__ == "__main__":
    main()
