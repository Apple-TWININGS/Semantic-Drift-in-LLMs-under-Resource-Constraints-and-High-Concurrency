"""E31 · 语域洗脱剂量：多少轮干净上下文才能把 Agent 语域冲掉？

审稿人建议的"System Prompt 洗脑系数"的可测版本：
1. 先用强 Agent system + 2 段代码/工具历史做**语域诱导**；
2. 再插入 m 轮中性闲聊（m = 0/1/2/4/8），模拟"洗干净"；
3. 问同一批情绪/模糊 prompt，测结构化占比、语气词、工单词。

如果结构化占比随 m 单调下降并回到 neutral 基线，说明语域可以被"冲淡"；
如果 m 到 8 仍停在 0.1 量级，说明只能靠清空上下文（E23/E24 的结论）。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import yaml

from e27_register_drift import AGENT_SYS, CODE_TURNS, PROMPTS, metrics

NEUTRAL_TURNS = [
    ("今天天气不错。", "是啊，适合出去走走。"),
    ("你最近怎么样？", "挺好的，就是有点忙。"),
    ("晚上吃点什么好？", "看你想吃什么，我都可以。"),
    ("周末有什么打算吗？", "还没想好，可能在家躺一天。"),
    ("说个冷笑话吧。", "为什么程序员分不清万圣节和圣诞节？因为 Oct 31 == Dec 25。"),
    ("最近有什么好看的电影吗？", "最近没怎么看，你有什么推荐吗？"),
    ("我有点困了。", "那就早点休息吧，别熬太晚。"),
    ("你觉得今天心情怎么样？", "还行，平平淡淡就挺好。"),
]


def strip_think(text: str) -> str:
    """去掉推理模型的 <think> 区块，只保留最终回答。"""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def creds(provider: str) -> str:
    env = f"{provider.upper()}_API_KEY"
    if os.environ.get(env):
        return os.environ[env]
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if (d.get("refs") or {}).get(env):
            return d["refs"][env]
    raise SystemExit(f"缺少 {env}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--out", default="results/e31_flush_dose/rows.jsonl")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for prompt in PROMPTS:
        for m in (0, 1, 2, 4, 8):
            msgs = [{"role": "system", "content": AGENT_SYS}]
            for u, a in CODE_TURNS[:2]:
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            for u, a in NEUTRAL_TURNS[:m]:
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            msgs.append({"role": "user", "content": prompt})
            if args.sleep:
                time.sleep(args.sleep)
            r = None
            for attempt in range(5):
                try:
                    r = client.chat.completions.create(
                        model=args.model, messages=msgs, max_tokens=args.max_tokens,
                        temperature=args.temperature,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc).lower()
                    if "temperature" in msg:
                        r = client.chat.completions.create(
                            model=args.model, messages=msgs, max_tokens=args.max_tokens,
                            temperature=1,
                        )
                        break
                    if "429" in msg or "rate" in msg or "rpm" in msg:
                        wait = min(90, 10 * (2 ** attempt))
                        print(f"    [429] 退避 {wait}s ({attempt + 1}/5)", flush=True)
                        time.sleep(wait)
                        continue
                    raise
            if r is None:
                raise RuntimeError("多次重试仍失败")
            reply = strip_think(r.choices[0].message.content or "")
            mm = metrics(reply)
            rows.append({"prompt": prompt, "m": m, "model": r.model, **mm, "reply": reply[:140]})
            print(f"m={m} {prompt[:10]} chars={mm['chars']:>3} code={mm['code_punct']:.3f} "
                  f"warm={mm['warmth']} tool={mm['toolish']}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    by: dict = {}
    for x in rows:
        by.setdefault(x["m"], []).append(x)
    summary = {
        str(m): {
            "n": len(rs),
            "chars": round(sum(y["chars"] for y in rs) / len(rs), 1),
            "code_punct": round(sum(y["code_punct"] for y in rs) / len(rs), 3),
            "warmth": round(sum(y["warmth"] for y in rs) / len(rs), 2),
            "toolish": round(sum(y["toolish"] for y in rs) / len(rs), 2),
            "empathy": round(sum(y["empathy"] for y in rs) / len(rs), 2),
        }
        for m, rs in by.items()
    }
    (out_path.parent / "summary.json").write_text(
        json.dumps({"model": rows[0]["model"] if rows else args.model, "by_m": summary},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
