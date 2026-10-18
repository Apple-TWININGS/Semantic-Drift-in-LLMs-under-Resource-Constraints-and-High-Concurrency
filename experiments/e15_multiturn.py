"""E15 · 多轮自我污染（修正版：每轮都带着原始证据上下文）。

修正的混淆
----------
第一版在"再问一次"时只发了问题、没有携带原始证据，所以准确率下降可能只是"上下文丢了"。
本版改成标准的多轮结构：

    [system] [user: 证据 + 问题] [assistant: 上一轮生成] [user: 问题]

这样每一轮都能看到同样的证据，测的才是"把自己生成的内容拼回上下文"的效应。

对照组：assistant 位置放**标准答案**，其余完全相同。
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

ROUNDS = 3
MAX_NEW = 12


def _ask(tok, task, first_user: str, assistant_text: str | None) -> str:
    msgs = []
    if task.system:
        msgs.append({"role": "system", "content": task.system})
    msgs.append({"role": "user", "content": first_user})
    if assistant_text is not None:
        msgs.append({"role": "assistant", "content": assistant_text})
        msgs.append({"role": "user", "content": task.user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e15_multiturn")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2) if t.family in ("retrieval", "comparison", "multihop")]
    rows: list[dict] = []
    controls: list[dict] = []

    for task in tasks:
        system, first_user = reference_user_text(task)
        text, _ = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cids = candidate_ids(tok, task)
        with torch.inference_mode():
            ref_logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
        ref = answer_stats(ref_logits, cids, task.gold)
        rows.append({"task": task.id, "family": task.family, "round": 0,
                     "first_token_correct": ref["cand_acc"], "jsd": 0.0,
                     "margin": ref["margin"], "gen_text": ""})

        # 对照：assistant 位置直接放标准答案
        ctrl_prompt = _ask(tok, task, first_user, f"答案：{task.candidates[task.gold]}")
        cids_p = tok(ctrl_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            ctrl_logits = bundle.model(input_ids=cids_p, use_cache=False).logits[0, -1].float()
        ctrl = answer_stats(ctrl_logits, cids, task.gold)
        controls.append({"task": task.id, "first_token_correct": ctrl["cand_acc"],
                         "jsd": float(jsd(ref_logits, ctrl_logits)), "margin": ctrl["margin"]})

        prev_assistant: str | None = None
        for k in range(1, ROUNDS + 1):
            gen_prompt = _ask(tok, task, first_user, prev_assistant)
            gids = tok(gen_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            prev = gids
            gen: list[int] = []
            with torch.inference_mode():
                for _ in range(MAX_NEW):
                    logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
                    nxt = int(logits.argmax())
                    gen.append(nxt)
                    prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
            gen_text = tok.decode(gen)
            gen_ok = int(gen[0] == cids[task.gold]) if gen else 0

            ask_prompt = _ask(tok, task, first_user, gen_text)
            aids = tok(ask_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                ask_logits = bundle.model(input_ids=aids, use_cache=False).logits[0, -1].float()
            st = answer_stats(ask_logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "round": k,
                "first_token_correct": gen_ok,
                "jsd": float(jsd(ref_logits, ask_logits)),
                "margin": st["margin"],
                "gen_text": gen_text[:40],
            })
            prev_assistant = (prev_assistant or "") + gen_text
        say(f"  {task.id:<16} 3 轮完成：{[int(r['first_token_correct']) for r in rows if r['task']==task.id]}")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_round": {}, "stickiness": {}, "control_gold": {}}
    for k in range(ROUNDS + 1):
        sel = [r for r in rows if r["round"] == k]
        summary["by_round"][str(k)] = {
            "n": len(sel),
            "first_token_acc": round(float(np.mean([r["first_token_correct"] for r in sel])), 3),
            "jsd_mean": round(float(np.mean([r["jsd"] for r in sel])), 4),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
        }
    if controls:
        summary["control_gold"] = {
            "n": len(controls),
            "acc": round(float(np.mean([c["first_token_correct"] for c in controls])), 3),
            "jsd_mean": round(float(np.mean([c["jsd"] for c in controls])), 4),
            "margin_mean": round(float(np.mean([c["margin"] for c in controls])), 3),
        }
    by_task: dict[str, dict[int, int]] = {}
    for r in rows:
        by_task.setdefault(r["task"], {})[r["round"]] = int(r["first_token_correct"])
    wrong1 = [t for t, d in by_task.items() if d.get(1, 1) == 0]
    if wrong1:
        summary["stickiness"] = {
            "n_wrong_round1": len(wrong1),
            "still_wrong_round2": round(float(np.mean([1 - by_task[t].get(2, 1) for t in wrong1])), 3),
            "still_wrong_round3": round(float(np.mean([1 - by_task[t].get(3, 1) for t in wrong1])), 3),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for k, v in summary["by_round"].items():
        say(f"  round {k}: acc={v['first_token_acc']:.2f} jsd={v['jsd_mean']:.4f} margin={v['margin_mean']:+.2f}")
    if summary["control_gold"]:
        c = summary["control_gold"]
        say(f"  对照（assistant=标准答案）：acc={c['acc']:.2f} jsd={c['jsd_mean']:.4f}")
    if summary["stickiness"]:
        s = summary["stickiness"]
        say(f"  错误粘性：round1 错 {s['n_wrong_round1']} 个 → round2 仍错 {s['still_wrong_round2']:.0%}，round3 {s['still_wrong_round3']:.0%}")
    say("E15 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
