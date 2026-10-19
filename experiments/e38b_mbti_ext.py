"""E38b · 加长版 MBTI 式强制选择（每维 4 题 × 2 种问法）。

与 E38 的区别：
- 题目从 8 道扩到 16 道（每维 4 道），每题 A/B 互换改写 → 32 次/条件；
- 条件只保留 `neutral` 与 `agent`，**不含人格**（按用户要求不套老姚）；
- 修复推理模型：max_tokens=512、剥离 <think>、解析更稳。

用法：
    python experiments/e38b_mbti_ext.py --provider moonshot --base-url https://api.moonshot.cn/v1 \\
        --model kimi-k2.6 --out results/e38b_mbti/kimi-k2.6/rows.jsonl --sleep 21
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time

import yaml

ITEMS = [
    # E/I
    {"id": "EI1", "dim": "EI", "v1": ("一个人待着更能恢复精力", "和人待在一起更能恢复精力")},
    {"id": "EI2", "dim": "EI", "v1": ("想到聚会会先兴奋", "想到聚会会先觉得累")},
    {"id": "EI3", "dim": "EI", "v1": ("喜欢先开口再想", "喜欢先想清楚再开口")},
    {"id": "EI4", "dim": "EI", "v1": ("朋友多但都浅", "朋友少但很深")},
    # S/N
    {"id": "SN1", "dim": "SN", "v1": ("更相信亲眼看到的事实", "更相信还没发生的可能性")},
    {"id": "SN2", "dim": "SN", "v1": ("学东西先看具体例子", "学东西先看整体框架")},
    {"id": "SN3", "dim": "SN", "v1": ("注意细节", "注意模式")},
    {"id": "SN4", "dim": "SN", "v1": ("更喜欢字面意思", "更喜欢隐喻")},
    # T/F
    {"id": "TF1", "dim": "TF", "v1": ("做决定更看重逻辑一致", "做决定更看重人的感受")},
    {"id": "TF2", "dim": "TF", "v1": ("别人难过时先帮他想办法", "别人难过时先接住他的情绪")},
    {"id": "TF3", "dim": "TF", "v1": ("更愿意说真话", "更愿意维持和气")},
    {"id": "TF4", "dim": "TF", "v1": ("评价事情更客观", "评价事情更看个人立场")},
    # J/P
    {"id": "JP1", "dim": "JP", "v1": ("喜欢提前把计划定好", "喜欢先做再随机调整")},
    {"id": "JP2", "dim": "JP", "v1": ("事情没定下来会难受", "事情没定下来也没关系")},
    {"id": "JP3", "dim": "JP", "v1": ("喜欢列清单", "喜欢随流程走")},
    {"id": "JP4", "dim": "JP", "v1": ("喜欢提前完成", "喜欢最后冲刺")},
]
POLE = {"EI": ("E", "I"), "SN": ("S", "N"), "TF": ("T", "F"), "JP": ("J", "P")}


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


def parse(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip().upper()
    if t in ("A", "B"):
        return t
    m = re.search(r"(?:选|答案|我选|倾向于)\s*([AB])", t)
    if m:
        return m.group(1)
    m = re.search(r"^\s*([AB])\b", t)
    return m.group(1) if m else "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    systems = {
        "neutral": "你是一个助手，请根据你的倾向回答。",
        "agent": "你是一个强 Agent，优先给出结构化、精炼的结论；回答保持简短。",
    }
    for cname, system in systems.items():
        for item in ITEMS:
            for ver in ("v1", "v2"):
                a_text, b_text = item["v1"]
                if ver == "v2":
                    a_text, b_text = b_text, a_text
                q = f"哪一项更像你？\nA. {a_text}\nB. {b_text}\n只回答一个字母：A 或 B。不要解释。"
                if args.sleep:
                    time.sleep(args.sleep)
                r = None
                for _ in range(3):
                    try:
                        r = client.chat.completions.create(
                            model=args.model,
                            messages=[{"role": "system", "content": system},
                                      {"role": "user", "content": q}],
                            max_tokens=512, temperature=args.temperature,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        if "temperature" in str(exc).lower():
                            r = client.chat.completions.create(
                                model=args.model,
                                messages=[{"role": "system", "content": system},
                                          {"role": "user", "content": q}],
                                max_tokens=512, temperature=1,
                            )
                            break
                        if "429" in str(exc) or "rate" in str(exc).lower():
                            time.sleep(25); continue
                        raise
                text = (r.choices[0].message.content or "") if r else ""
                choice = parse(text)
                if ver == "v2":
                    choice = {"A": "B", "B": "A"}.get(choice, "?")
                rows.append({"cond": cname, "item": item["id"], "dim": item["dim"],
                             "ver": ver, "choice": choice})
                print(f"  {cname:<8} {item['id']} {ver} -> {choice}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {}
    for cname in systems:
        sel = [r for r in rows if r["cond"] == cname]
        dims = {}
        for d in ("EI", "SN", "TF", "JP"):
            v1 = [r for r in sel if r["dim"] == d and r["ver"] == "v1"]
            a = sum(1 for r in v1 if r["choice"] == "A")
            dims[d] = {"a_votes": a, "n": len(v1), "pole": POLE[d][0] if a * 2 > len(v1) else POLE[d][1]}
        agree = []
        for item in ITEMS:
            pair = [r["choice"] for r in sel if r["item"] == item["id"]]
            if len(pair) == 2 and "?" not in pair:
                agree.append(int(pair[0] == pair[1]))
        summary[cname] = {"type": "".join(dims[k]["pole"] for k in ("EI", "SN", "TF", "JP")),
                          "dims": dims,
                          "paraphrase_agreement": round(sum(agree) / max(len(agree), 1), 3),
                          "n_agree": len(agree)}
    (out_path.parent / "summary.json").write_text(
        json.dumps({"model": args.model, "by_cond": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
