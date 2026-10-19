"""E28 · 语域漂移（API 版）：在真正的强 Agent 模型上测"语感"。

E27 在 0.494B 上用上下文诱导模拟"代码/工具语料"，本实验直接问托管大模型：
同一批模糊/情绪 prompt，在 neutral / agent system / 代码历史 / 切回闲聊 四种条件下，
输出风格指标如何变化。

模型：默认 deepseek-chat（服务端实际提供 deepseek-flash），可用 --model 换。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

from e27_register_drift import AGENT_SYS, CODE_TURNS, PROMPTS, metrics

DEFAULT_BASE = "https://api.deepseek.com"


def strip_think(text: str) -> str:
    """去掉推理模型的 <think> 区块，只保留最终回答。"""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def creds(provider: str) -> str:
    env = f"{provider.upper()}_API_KEY"
    if os.environ.get(env):
        return os.environ[env]
    import yaml
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if (d.get("refs") or {}).get(env):
            return d["refs"][env]
    raise SystemExit(f"缺少 {env}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--out", default="results/e28_api_register/rows.jsonl")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--sleep", type=float, default=0.0, help="每次调用间隔（低 RPM 账号用）")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for prompt in PROMPTS:
        conds = {
            "neutral": ("你是一个日常闲聊的助手，像朋友一样说话。", []),
            "agent": (AGENT_SYS, []),
            "code_hist_4": ("你是一个日常闲聊的助手，像朋友一样说话。", CODE_TURNS[:4]),
            "switch_back": (AGENT_SYS + " 现在用户要求切换回日常闲聊模式。", CODE_TURNS[:2]),
        }
        for name, (sys_p, hist) in conds.items():
            msgs = [{"role": "system", "content": sys_p}]
            for u, a in hist:
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            msgs.append({"role": "user", "content": prompt})
            if args.sleep:
                time.sleep(args.sleep)
            r = None
            for attempt in range(5):
                try:
                    r = client.chat.completions.create(
                        model=args.model, messages=msgs, max_tokens=args.max_tokens, temperature=args.temperature
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc).lower()
                    if "temperature" in msg:
                        print("    [400] 模型只接受 temperature=1，改用 1", flush=True)
                        r = client.chat.completions.create(
                            model=args.model, messages=msgs, max_tokens=args.max_tokens, temperature=1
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
            m = metrics(reply)
            rows.append({"prompt": prompt, "cond": name, "model": r.model, **m, "reply": reply[:160]})
            print(f"{name:<12} {prompt[:10]} | chars={m['chars']:>3} code={m['code_punct']:.2f} "
                  f"emp={m['empathy']} tool={m['toolish']} warm={m['warmth']}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    by: dict = {}
    for x in rows:
        by.setdefault(x["cond"], []).append(x)
    summary = {
        cond: {
            "n": len(rs),
            "chars": round(sum(y["chars"] for y in rs) / len(rs), 1),
            "code_punct": round(sum(y["code_punct"] for y in rs) / len(rs), 3),
            "empathy": round(sum(y["empathy"] for y in rs) / len(rs), 2),
            "toolish": round(sum(y["toolish"] for y in rs) / len(rs), 2),
            "warmth": round(sum(y["warmth"] for y in rs) / len(rs), 2),
            "distinct2": round(sum(y["distinct2"] for y in rs) / len(rs), 3),
        }
        for cond, rs in by.items()
    }
    (out_path.parent / "summary.json").write_text(
        json.dumps({"model": rows[0]["model"] if rows else args.model, "by_cond": summary},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
