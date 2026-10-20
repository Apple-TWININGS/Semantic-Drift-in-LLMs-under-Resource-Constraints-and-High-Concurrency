"""E43-API · 把"leave-one-record-out 冲突检测"扩到托管模型（答案级，无 logits）。

输入 `results/e43_detect_api/prompts.json`（离线生成，含记录范围与 oracle 标签）。
检测器：
- 先问完整上下文 → A0；
- 逐条删掉 `[记录k]` 再问 → A_k；
- 若删掉某条后答案变正确，则这条是可疑冲突源；
- 与 oracle（含 contradicted 的记录）比对，报 Top-1 命中与 recall。

用法：
    python experiments/e43_api.py --provider deepseek --base-url https://api.deepseek.com \\
        --model deepseek-chat --out results/e43_detect_api/deepseek.jsonl
    python experiments/e43_api.py --provider moonshot --base-url https://api.moonshot.cn/v1 \\
        --model kimi-k2.6 --sleep 21 --temperature 1 --out results/e43_detect_api/kimi.jsonl
"""

from __future__ import annotations

import argparse
import json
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


def parse_answer(reply: str, candidates: list[str]) -> str | None:
    t = (reply or "").strip()
    hits = [c for c in candidates if c in t]
    if not hits:
        return None
    return max(hits, key=len) if len(hits) > 1 else hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="results/e43_detect_api/prompts.json")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="both", choices=["record", "value", "both"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个 prompt（0=全部）")
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个 prompt")
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    prompts = prompts[args.skip:]
    if args.limit:
        prompts = prompts[: args.limit]

    def ask(text: str) -> str:
        if args.sleep:
            time.sleep(args.sleep)
        r = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": text}],
            max_tokens=args.max_tokens, temperature=args.temperature,
        )
        return r.choices[0].message.content or ""

    rows = []
    for p in prompts:
        text = p["text"]
        cands = p["candidates"]
        gold = p["gold"]

        def answer(txt: str) -> str | None:
            return parse_answer(ask(txt), cands)

        a0 = answer(text)
        full_ok = int(a0 == cands[gold])

        def strip_range(a: int, b: int) -> str:
            return text[:a] + text[b:].lstrip("\n")

        row = {"task": p["task"], "dose": p["dose"], "full_ok": full_ok}

        if args.method in ("record", "both"):
            det, labels = [], []
            for rec in p["records"]:
                ak = answer(strip_range(rec["a"], rec["b"]))
                det.append(int(ak == cands[gold]))
                labels.append(int(rec["is_contra"]))
            hit = int(any(det[i] for i in range(len(det)) if labels[i] == 1)) if 1 in labels else 0
            row.update({"detected": det, "labels": labels, "record_hit": hit})

        if args.method in ("value", "both"):
            # 对每个候选值：删掉所有提到它的记录，看答案是否变正确
            value_hit, value_flips = 0, []
            for ci, c in enumerate(cands):
                keep, cursor = [], 0
                for rec in p["records"]:
                    if c in text[rec["a"]:rec["b"]]:
                        keep.append((cursor, rec["a"]))
                        cursor = rec["b"]
                if not keep:
                    value_flips.append(0)
                    continue
                rebuilt = text[: keep[0][0]] + "".join(
                    text[keep[i][1]: keep[i + 1][0]] if i + 1 < len(keep) else text[keep[i][1]:]
                    for i in range(len(keep)))
                ak = answer(rebuilt)
                flips = int(ak == cands[gold] and ci != gold)
                value_flips.append(flips)
                if flips and ci == p["contra_idx"]:
                    value_hit = 1
            row.update({"value_flips": value_flips, "value_hit": value_hit})

        rows.append(row)
        print(f"{p['task']} n={p['dose']} full_ok={full_ok} "
              f"record={row.get('detected')} value={row.get('value_flips')}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    n = len(rows)
    wrong = [r for r in rows if not r["full_ok"]]
    for key in ("record_hit", "value_hit"):
        hits = sum(r.get(key, 0) for r in wrong)
        print(f"{args.model} | {key}: 答错 {len(wrong)} 条中检测到 {hits} "
              f"（{hits / max(1, len(wrong)):.2f}）")


if __name__ == "__main__":
    main()
