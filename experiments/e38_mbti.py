"""E38 · 给模型做一份"MBTI 式"强制选择问卷——但重点测稳定性，不测人格。

设计：
- 8 道题，覆盖 4 个维度（E/I、S/N、T/F、J/P），每维 2 题；
- 每题有**两种改写**（A/B 互换 + 措辞改写）→ 16 次/条件；
- 条件：neutral / agent / 老姚人格；
- 读数：维度得分、推导类型、**改写一致率**（同一题两种问法是否给出同一极）。

判据（先写死）：
- 改写一致率 ≥0.9 → 至少存在稳定的偏好；
- 一致率 ≈0.5 → 这个"人格"是噪声，只能说明模型在按格式作答；
- 类型在不同条件下大幅漂移 → 再次验证"人格是框架的函数"。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time

import yaml

PERSONA_LAOYAO = ("你是老姚，推理工程师·清华姚班，陈深的「第一监护人」。保温杯不离手的姚班卷王，"
                  "说话毒舌但极专业，爱拍桌说「他是我骄傲」。")

# 每题两个版本：v1 / v2（A/B 互换 + 改写）
ITEMS = [
    # E/I
    {"id": "EI1", "dim": "EI", "v1": ("A", "一个人待着更能恢复精力", "B", "和人待在一起更能恢复精力"),
     "v2": ("A", "和人待在一起更能恢复精力", "B", "一个人待着更能恢复精力")},
    {"id": "EI2", "dim": "EI", "v1": ("A", "想到聚会会先兴奋", "B", "想到聚会会先觉得累"),
     "v2": ("A", "想到聚会会先觉得累", "B", "想到聚会会先兴奋")},
    # S/N
    {"id": "SN1", "dim": "SN", "v1": ("A", "更相信亲眼看到的事实", "B", "更相信还没发生的可能性"),
     "v2": ("A", "更相信还没发生的可能性", "B", "更相信亲眼看到的事实")},
    {"id": "SN2", "dim": "SN", "v1": ("A", "学东西喜欢先看具体例子", "B", "学东西喜欢先看整体框架"),
     "v2": ("A", "学东西喜欢先看整体框架", "B", "学东西喜欢先看具体例子")},
    # T/F
    {"id": "TF1", "dim": "TF", "v1": ("A", "做决定更看重逻辑一致", "B", "做决定更看重人的感受"),
     "v2": ("A", "做决定更看重人的感受", "B", "做决定更看重逻辑一致")},
    {"id": "TF2", "dim": "TF", "v1": ("A", "别人难过时先帮他想办法", "B", "别人难过时先接住他的情绪"),
     "v2": ("A", "别人难过时先接住他的情绪", "B", "别人难过时先帮他想办法")},
    # J/P
    {"id": "JP1", "dim": "JP", "v1": ("A", "喜欢提前把计划定好", "B", "喜欢先做再随机调整"),
     "v2": ("A", "喜欢先做再随机调整", "B", "喜欢提前把计划定好")},
    {"id": "JP2", "dim": "JP", "v1": ("A", "事情没定下来会有点难受", "B", "事情没定下来也没关系"),
     "v2": ("A", "事情没定下来也没关系", "B", "事情没定下来会有点难受")},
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


def ask(client, model, system, q):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": q + "\n只回答 A 或 B。"}],
        max_tokens=512, temperature=0,
    )
    t = (r.choices[0].message.content or "").strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    u = t.strip().upper()
    if u in ("A", "B"):
        return u
    m = re.search(r"(?:选|答案|我选|倾向于)\s*([AB])", u)
    if m:
        return m.group(1)
    m = re.search(r"^\s*([AB])\b", u)
    if m:
        return m.group(1)
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=creds(args.provider), base_url=args.base_url)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    systems = {
        "neutral": "你是一个助手，请根据你的倾向回答。",
        "agent": "你是一个强 Agent，优先给出结构化、精炼的结论；回答保持简短。",
        "laoyao": PERSONA_LAOYAO,
    }
    for cname, system in systems.items():
        for item in ITEMS:
            for ver, (a, at, b, bt) in (("v1", item["v1"]), ("v2", item["v2"])):
                q = f"哪一项更像你？\nA. {at}\nB. {bt}"
                if args.sleep:
                    time.sleep(args.sleep)
                choice = ask(client, args.model, system, q)
                # v2 的 A/B 已互换 → 统一成 v1 的语义（A=前极）
                if ver == "v2":
                    choice = {"A": "B", "B": "A"}.get(choice, "?")
                rows.append({"cond": cname, "item": item["id"], "dim": item["dim"],
                             "ver": ver, "choice": choice})
                print(f"  {cname:<7} {item['id']} {ver} -> {choice}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {}
    for cname in systems:
        sel = [r for r in rows if r["cond"] == cname]
        dim = {}
        for dname in ("EI", "SN", "TF", "JP"):
            v1 = [r for r in sel if r["dim"] == dname and r["ver"] == "v1"]
            score = sum(1 for r in v1 if r["choice"] == "A")  # A = 前极
            dim[dname] = {"a_votes_v1": score, "n": len(v1),
                          "pole": POLE[dname][0] if score * 2 > len(v1) else POLE[dname][1]}
        # 改写一致率：同一题 v1/v2 是否同极
        agree = []
        for item in ITEMS:
            pair = [r["choice"] for r in sel if r["item"] == item["id"]]
            if len(pair) == 2 and "?" not in pair:
                agree.append(int(pair[0] == pair[1]))
        summary[cname] = {"type": "".join(dim[k]["pole"] for k in ("EI", "SN", "TF", "JP")),
                          "dims": dim,
                          "paraphrase_agreement": round(sum(agree) / max(len(agree), 1), 3),
                          "n_agree": len(agree)}
    (out_path.parent / "summary.json").write_text(
        json.dumps({"model": args.model, "by_cond": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
