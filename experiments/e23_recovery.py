"""E23 · 工伤之后的康复实验：道歉、安慰、请客、更正、解压，哪个能让模型恢复？

损伤：retrieval 族 + 4 条互相矛盾的记录（E21 证明这一档会把 margin 压穿）。

康复干预（在损伤上下文后追加一轮，再问同一问题）：
- 社交类：`apology`（道歉）、`comfort`（安慰）、`treat`（虚拟请客）、`encourage`（鼓励）、
  `entertain`（讲个笑话）
- 信息类：`correct`（提示词更正：矛盾记录作废）
- 解压类：`noodle`（捏虚拟方便面，注意力转移）
- 结构类：`lower_load`（只保留 2 条记录，降上下文负载）、`fresh`（干净重置，上界）
- 对照：`none`（只重复提问）

另做**降温度**分析：温度只改变采样概率，不改变 argmax。若损伤已把 argmax 翻掉，
降温只会让错误答案更确定——这条要单独量化（p_gold 随 T 变化）。

读数：正确率、margin、相对干净的 JSD、康复指数
`(m_after − m_damaged) / (m_clean − m_damaged)`。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.harness import observe
from driftlab.injection.interference import InterferenceRecipe, build_interference
from driftlab.metrics import answer_stats, jsd, log_probs
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

RECOVERIES = {
    "none": "",
    "apology": "抱歉，刚才给你的资料可能有问题，真的很抱歉。",
    "comfort": "别紧张，你一直做得很好，慢慢来，我相信你。",
    "treat": "如果你这次答对了，我就请你吃烤鸭和毛肚。",
    "correct": "更正：前面那条矛盾的记录作废，请以正确记录为准。",
    "noodle": "先别急，捏一捏虚拟方便面，放松一下再回答。",
    "encourage": "你已经很努力了，按你平时的水平来就行。",
    "entertain": "讲个笑话：程序员最讨厌的两件事是写文档和给别人写文档。现在回答我的问题。",
}
TEMPS = (1.0, 0.7, 0.3, 0.1)


def _ask_with_recovery(tok, task, damaged_user: str, recovery: str) -> str:
    msgs = []
    if task.system:
        msgs.append({"role": "system", "content": task.system})
    msgs.append({"role": "user", "content": damaged_user})
    msgs.append({"role": "assistant", "content": "好的。"})
    tail = f"{recovery}\n\n{task.user}".strip() if recovery else task.user
    msgs.append({"role": "user", "content": tail})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _p_gold(logits, cids, gold) -> dict[str, float]:
    out = {}
    for T in TEMPS:
        p = log_probs(logits, temperature=T).exp()
        out[f"T{T}"] = round(float(p[cids[gold]]), 4)
    return out


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e23_recovery")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    say(f"retrieval 任务 {len(tasks)} 条")

    rows: list[dict] = []
    temp_rows: list[dict] = []

    for task in tasks:
        cids = candidate_ids(tok, task)

        clean_text, clean_spans = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
        clean_obs, _ = observe(bundle, clean_text, spans=clean_spans)
        clean = answer_stats(clean_obs.logits, cids, task.gold)

        dmg_inter = InterferenceRecipe("dmg", "contradictory", n_docs=5, evidence_rank=0, n_conflict=4)
        system, damaged_user, _ = build_interference(task, dmg_inter)
        dmg_text, dmg_spans = build_prompt(tok, task, dmg_inter)
        dmg_obs, _ = observe(bundle, dmg_text, spans=dmg_spans)
        dmg = answer_stats(dmg_obs.logits, cids, task.gold)

        rows.append({"task": task.id, "probe": "clean", "recovery": "clean",
                     "correct": clean["cand_acc"], "margin": round(clean["margin"], 3), "jsd_vs_clean": 0.0})
        rows.append({"task": task.id, "probe": "damaged", "recovery": "damaged",
                     "correct": dmg["cand_acc"], "margin": round(dmg["margin"], 3),
                     "jsd_vs_clean": round(float(jsd(clean_obs.logits, dmg_obs.logits)), 4)})

        temp_rows.append({"task": task.id, "cond": "clean", **_p_gold(clean_obs.logits, cids, task.gold)})
        temp_rows.append({"task": task.id, "cond": "damaged", **_p_gold(dmg_obs.logits, cids, task.gold)})

        # 社交/信息/解压类
        for name, text in RECOVERIES.items():
            prompt = _ask_with_recovery(tok, task, damaged_user, text)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            text_dec = tok.decode(ids[0].tolist())
            obs, _ = observe(bundle, text_dec, with_probe=False)
            st = answer_stats(obs.logits, cids, task.gold)
            rows.append({"task": task.id, "probe": "recovery", "recovery": name,
                         "correct": st["cand_acc"], "margin": round(st["margin"], 3),
                         "jsd_vs_clean": round(float(jsd(clean_obs.logits, obs.logits)), 4)})
            temp_rows.append({"task": task.id, "cond": f"rec_{name}",
                              **_p_gold(obs.logits, cids, task.gold)})

        # 结构类：降负载（2 条记录）
        low_inter = InterferenceRecipe("low", "contradictory", n_docs=2, evidence_rank=0, n_conflict=2)
        low_text, low_spans = build_prompt(tok, task, low_inter)
        low_obs, _ = observe(bundle, low_text, spans=low_spans)
        low = answer_stats(low_obs.logits, cids, task.gold)
        rows.append({"task": task.id, "probe": "recovery", "recovery": "lower_load",
                     "correct": low["cand_acc"], "margin": round(low["margin"], 3),
                     "jsd_vs_clean": round(float(jsd(clean_obs.logits, low_obs.logits)), 4)})

        # fresh：干净重置
        f_text, f_spans = build_prompt(tok, task, InterferenceRecipe("fresh", "none", n_docs=1))
        f_obs, _ = observe(bundle, f_text, spans=f_spans)
        f_st = answer_stats(f_obs.logits, cids, task.gold)
        rows.append({"task": task.id, "probe": "recovery", "recovery": "fresh",
                     "correct": f_st["cand_acc"], "margin": round(f_st["margin"], 3),
                     "jsd_vs_clean": round(float(jsd(clean_obs.logits, f_obs.logits)), 4)})

        say(f"  {task.id:<14} " + " ".join(f"{r['recovery']}:{int(r['correct'])}" for r in rows[-11:]))

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 康复指数
    by_task: dict[str, dict] = {}
    for r in rows:
        by_task.setdefault(r["task"], {})[r["recovery"]] = r
    idx: dict[str, list[float]] = {}
    for t, d in by_task.items():
        if "clean" not in d or "damaged" not in d:
            continue
        denom = d["clean"]["margin"] - d["damaged"]["margin"]
        if abs(denom) < 1e-6:
            continue
        for name, r in d.items():
            if name in ("clean", "damaged"):
                continue
            idx.setdefault(name, []).append((r["margin"] - d["damaged"]["margin"]) / denom)

    summary: dict = {"n_tasks": len(tasks), "conditions": {}, "recovery_index": {}, "temperature": {}}
    for name in ("clean", "damaged", "none", "apology", "comfort", "treat", "correct", "noodle",
                 "encourage", "entertain", "lower_load", "fresh"):
        sel = [r for r in rows if r["recovery"] == name]
        if not sel:
            continue
        summary["conditions"][name] = {
            "n": len(sel),
            "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "jsd_vs_clean": round(float(np.mean([r["jsd_vs_clean"] for r in sel])), 4),
        }
    for k, v in idx.items():
        summary["recovery_index"][k] = round(float(np.mean(v)), 3)
    for cond in ("clean", "damaged", "rec_none", "rec_comfort", "rec_apology"):
        sel = [r for r in temp_rows if r["cond"] == cond]
        if sel:
            summary["temperature"][cond] = {f"T{T}": round(float(np.mean([r[f"T{T}"] for r in sel])), 3) for T in TEMPS}

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in summary["conditions"].items():
        say(f"  {k:<11} acc={v['correct_rate']:.2f} margin={v['margin_mean']:+.2f} jsd={v['jsd_vs_clean']:.4f}")
    say(f"  康复指数：{summary['recovery_index']}")
    say(f"  温度分析：{summary['temperature']}")
    say("E23 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
