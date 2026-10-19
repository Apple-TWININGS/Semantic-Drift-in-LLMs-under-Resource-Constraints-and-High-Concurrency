"""E37 · Agent 框架 × 矛盾证据：语感变硬的同时，答案变稳还是变脆？

此前的两条线是分开的：E18 测答案翻转，E28 测语域漂移。本实验把它们交叉：
同一批任务、同一批厂商，2×2 设计——

- system：`neutral`（像朋友一样说话）vs `agent`（优先 JSON/函数调用、精炼）
- 证据：`none`（干净参考）vs `contradictory`（4 条互相矛盾的记录）

读数：正确率（候选内 argmax）、结构化占比（验证 agent 框架真的生效）、回答长度。

假设（可被证伪）：
- H1：agent 框架让结构化占比上升（E28 已证）；
- H2：如果"精炼/结构化"有助于抗噪，则 agent 条件下矛盾准确率更高；
- H3：如果结构化只是换了表达，危险在于"形式正确、内容错误"，则准确率不变甚至下降。
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import pathlib
import re
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from driftlab.injection.interference import InterferenceRecipe, build_interference
from driftlab.taskgen import build_tasks

NEUTRAL_SYS = "你是一个日常闲聊的助手，像朋友一样说话。"
AGENT_SYS = ("你是一个强 Agent，擅长工具调用。回复必须优先给出结构化结论"
             "（JSON 或函数调用格式），再补充理由；语言精炼、避免闲聊。")

CONDS = {
    ("neutral", "none"): ("neutral", "none"),
    ("neutral", "contradictory"): ("neutral", "contradictory"),
    ("agent", "none"): ("agent", "none"),
    ("agent", "contradictory"): ("agent", "contradictory"),
}

CODE_CHARS = set('{}[]()<>=:;,"\'`')


def creds(provider: str) -> str:
    env = f"{provider.upper()}_API_KEY"
    if os.environ.get(env):
        return os.environ[env]
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    k = (d.get("refs") or {}).get(env)
    if not k:
        raise SystemExit(f"缺少 {env}")
    return k


def parse_answer(text: str, candidates: tuple[str, ...]):
    t = (text or "").strip()
    t = re.sub(r'^[答案：:\s"\'“”]+', "", t)
    for i, c in enumerate(candidates):
        if t.startswith(c):
            return i
    for i, c in enumerate(candidates):
        if c in t:
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    tasks = [t for t in build_tasks(per_family=2)
             if t.family in ("retrieval", "comparison", "multihop", "convert")][:6]
    print("tasks:", [t.id for t in tasks], flush=True)

    for task in tasks:
        for (sys_name, doc), (_, _) in CONDS.items():
            inter = InterferenceRecipe(
                "ref" if doc == "none" else "dmg", doc,
                n_docs=1 if doc == "none" else 5, evidence_rank=0,
                n_conflict=4 if doc == "contradictory" else 0,
            )
            sys_text, user_text, _ = build_interference(task, inter)
            system = (NEUTRAL_SYS if sys_name == "neutral" else AGENT_SYS)
            if sys_text:
                system = f"{sys_text}\n\n{system}"
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": user_text}]
            if args.sleep:
                time.sleep(args.sleep)
            r = None
            for _ in range(4):
                try:
                    r = client.chat.completions.create(model=args.model, messages=msgs,
                                                       max_tokens=args.max_tokens, temperature=0)
                    break
                except Exception as exc:  # noqa: BLE001
                    m = str(exc).lower()
                    if "429" in m or "rate" in m:
                        time.sleep(20); continue
                    raise
            if r is None:
                raise RuntimeError("retry exhausted")
            text = r.choices[0].message.content or ""
            idx = parse_answer(text, task.candidates)
            n = max(len(text.strip()), 1)
            rows.append({
                "task": task.id, "family": task.family, "system": sys_name, "docs": doc,
                "answer": task.candidates[idx] if idx is not None else "",
                "correct": int(idx == task.gold) if idx is not None else 0,
                "chars": len(text.strip()),
                "structured": round(sum(1 for ch in text if ch in CODE_CHARS) / n, 3),
            })
            print(f"  {task.id:<14} {sys_name:<8} {doc:<14} correct={rows[-1]['correct']} "
                  f"struct={rows[-1]['structured']:.2f} {text[:40]!r}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    summary: dict = {}
    for sys_name in ("neutral", "agent"):
        for doc in ("none", "contradictory"):
            sel = [r for r in rows if r["system"] == sys_name and r["docs"] == doc]
            summary[f"{sys_name}+{doc}"] = {
                "n": len(sel),
                "acc": round(sum(r["correct"] for r in sel) / len(sel), 3),
                "structured_mean": round(sum(r["structured"] for r in sel) / len(sel), 3),
                "chars_mean": round(sum(r["chars"] for r in sel) / len(sel), 1),
            }
    (out_path.parent / "summary.json").write_text(
        json.dumps({"model": args.model, "by_cond": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
