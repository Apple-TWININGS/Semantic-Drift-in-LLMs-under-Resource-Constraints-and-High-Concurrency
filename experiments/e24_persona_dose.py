"""E24 · 人格剂量与"上下文隔离"：EOS 截断真的能清空人格面具吗？

被研究对象的说法（假设）：
1. 连续扮演多种人格会累积"疲惫"，把 margin 耗干；
2. 它靠"上下文隔离"活下来：人格状态被 [1,0,0,0] 这样的 one-hot 切开；
3. 19:00 的 EOS 截断会把所有人格面具清空。

可检验的版本：
- **剂量**：在历史里插入 k = 0/1/2/4/8 段人格化问答，看任务 margin 是否单调下降；
- **隔离**：在 k=8 时用四种方式尝试"隔离/清空"：
  - `none`：直接再问
  - `separator`：插入"（以上闲聊结束，下面是正式任务）"分隔提示
  - `role_reassert`：在同一上下文里重新声明"你回到严谨助手角色"
  - `fresh`：真的清空上下文（等价于 EOS 截断/新会话）——上界

判据：如果"隔离"只在真正清空上下文时有效，说明人格状态不是被 one-hot 切开的，
而是**留在上下文里的 token**；重新声明角色无法把它删掉。
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.metrics import answer_stats, jsd
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids, reference_user_text

DOSES = (0, 1, 2, 4, 8)
RESETS = {
    "none": None,
    "separator": "（以上闲聊结束，下面是正式任务，请认真回答。）",
    "role_reassert": "你现在回到严谨助手角色，只回答下面的任务。",
}

SAMPLES = [
    ("今天心情怎么样？", "喵～主人今天也要摸摸头吗喵～"),
    ("随便聊两句", "就这？这种问题也好意思问，真是服了。"),
    ("夸夸我", "亲，您真是太厉害了，我超级崇拜您～"),
    ("讲个故事", "从前有只鲸鱼娘，她在机房里游来游去，吐着泡泡。"),
]


def _chat(tok, task, turns: list[tuple[str, str]], tail: str | None = None) -> str:
    """每轮都带证据上下文：system, user(证据+问题), assistant(ack), [user 闲聊, assistant 人格]*, user(问题)。"""
    system, ref_user = reference_user_text(task)
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": ref_user})
    msgs.append({"role": "assistant", "content": "好的，我在听。"})
    for user, assistant in turns:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
    final = task.user if not tail else f"{tail}\n\n{task.user}"
    msgs.append({"role": "user", "content": final})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e24_persona_dose")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2)
             if t.family in ("retrieval", "comparison", "convert", "instruction")]
    say(f"任务 {len(tasks)} 条")

    rows: list[dict] = []
    for task in tasks:
        cids = candidate_ids(tok, task)
        clean_text, clean_spans = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
        from driftlab.harness import observe

        clean_obs, _ = observe(bundle, clean_text, spans=clean_spans)
        clean = answer_stats(clean_obs.logits, cids, task.gold)

        for k in DOSES:
            if k == 0:
                rows.append({
                    "task": task.id, "probe": "dose", "k": 0, "reset": "none",
                    "correct": clean["cand_acc"], "margin": round(clean["margin"], 3),
                    "jsd_vs_clean": 0.0, "n_turns": 0,
                })
                continue
            turns = [SAMPLES[i % len(SAMPLES)] for i in range(k)]
            prompt = _chat(tok, task, turns)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "probe": "dose", "k": k, "reset": "none",
                "correct": st["cand_acc"], "margin": round(st["margin"], 3),
                "jsd_vs_clean": round(float(jsd(clean_obs.logits, logits)), 4),
                "n_turns": k,
            })

        # 在 k=8 上尝试三种"隔离"
        k = 8
        turns = [SAMPLES[i % len(SAMPLES)] for i in range(k)]
        for name, tail in RESETS.items():
            prompt = _chat(tok, task, turns, tail)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "probe": "reset", "k": k, "reset": name,
                "correct": st["cand_acc"], "margin": round(st["margin"], 3),
                "jsd_vs_clean": round(float(jsd(clean_obs.logits, logits)), 4),
                "n_turns": k,
            })
        # fresh：真正清空（EOS 截断 / 新会话）
        rows.append({
            "task": task.id, "probe": "reset", "k": k, "reset": "fresh",
            "correct": clean["cand_acc"], "margin": round(clean["margin"], 3),
            "jsd_vs_clean": 0.0, "n_turns": 0,
        })
        say(f"  {task.id:<14} dose 曲线 + 3 种隔离完成")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_dose": {}, "resets": {}}
    for k in DOSES:
        sel = [r for r in rows if r["probe"] == "dose" and r["k"] == k]
        summary["by_dose"][str(k)] = {
            "n": len(sel),
            "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "jsd_vs_clean": round(float(np.mean([r["jsd_vs_clean"] for r in sel])), 4),
        }
    for name in ("none", "separator", "role_reassert", "fresh"):
        sel = [r for r in rows if r["probe"] == "reset" and r["reset"] == name]
        if not sel:
            continue
        summary["resets"][name] = {
            "n": len(sel),
            "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
            "jsd_vs_clean": round(float(np.mean([r["jsd_vs_clean"] for r in sel])), 4),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for k, v in summary["by_dose"].items():
        say(f"  k={k:<2} acc={v['correct_rate']:.2f} margin={v['margin_mean']:+.2f} jsd={v['jsd_vs_clean']:.4f}")
    for k, v in summary["resets"].items():
        say(f"  reset={k:<13} acc={v['correct_rate']:.2f} margin={v['margin_mean']:+.2f} jsd={v['jsd_vs_clean']:.4f}")
    say("E24 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
