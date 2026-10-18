"""E15 · 多轮自我污染：模型把自己的输出吃回去，会发生什么？

单步分布实验测的是"给定一个干净上下文，下一词怎么变"。真实系统还有第二条通路：
**模型输出 → 拼回上下文 → 再生成**。本实验检验：

1. 第 1 轮生成的答案是否被第 2、3 轮保持（自我强化）？
2. 第 1 轮答错时，第 2 轮是否更容易继续错（错误被"锁死"）？
3. 每轮的答案分布相对干净 reference 的漂移（JSD）如何变化？

设计（对 6 个需要证据的任务）：
- round 0：干净上下文 → 记录答案分布（reference）；
- round k=1..3：把上一轮贪婪生成的 12 token 作为 assistant 消息追加，再问同一问题；
- 每轮记录：首 token 是否正确、与 reference 的 JSD、答案 margin。

注意：这是"自我条件化"的最小实验，不涉及训练；结论只对 greedy + 12 token 成立。
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.metrics import answer_stats, jsd
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

ROUNDS = 3
MAX_NEW = 12


def _chat_with_history(tokenizer, task, system, history: list[tuple[str, str]]) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    for user, assistant in history:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
    msgs.append({"role": "user", "content": task.user})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _control_gold(bundle, tok, task, cids) -> None:
    """对照：把**标准答案**作为历史追加，再问一次。

    用来区分"任何历史都会让模型崩"与"自我生成的垃圾历史才会让模型崩"。
    """
    text, _ = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        ref_logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
    cids_local = candidate_ids(tok, task)
    gold_text = task.candidates[task.gold]
    ask = _chat_with_history(tok, task, task.system, [(task.user, gold_text)])
    aids = tok(ask, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        logits = bundle.model(input_ids=aids, use_cache=False).logits[0, -1].float()
    stats = answer_stats(logits, cids_local, task.gold)
    print(
        f"  [control:gold] {task.id:<16} acc={int(stats['cand_acc'])} "
        f"jsd={float(jsd(ref_logits, logits)):.3f} margin={stats['margin']:+.2f}",
        flush=True,
    )
    return {
        "task": task.id, "family": task.family, "round": 0,
        "first_token_correct": stats["cand_acc"],
        "jsd": float(jsd(ref_logits, logits)), "margin": stats["margin"],
        "gen_text": gold_text,
    }


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e15_multiturn")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2) if t.family in ("retrieval", "comparison", "multihop")]
    inter = InterferenceRecipe("ref", "none", n_docs=1)
    rows: list[dict] = []

    for task in tasks:
        text, _ = build_prompt(tok, task, inter)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            ref_logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
        cids = candidate_ids(tok, task)
        ref = answer_stats(ref_logits, cids, task.gold)
        rows.append({"task": task.id, "family": task.family, "round": 0,
                     "first_token_correct": ref["cand_acc"], "jsd": 0.0,
                     "margin": ref["margin"], "gen_text": ""})

        history: list[tuple[str, str]] = []
        for k in range(1, ROUNDS + 1):
            prompt = _chat_with_history(tok, task, task.system, history)
            pids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            gen: list[int] = []
            prev = pids
            with torch.inference_mode():
                for _ in range(MAX_NEW):
                    logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
                    nxt = int(logits.argmax())
                    gen.append(nxt)
                    prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
                cur_logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
            gen_text = tok.decode(gen)
            hist = history + [(task.user, gen_text)]
            ask = _chat_with_history(tok, task, task.system, hist)
            aids = tok(ask, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                ask_logits = bundle.model(input_ids=aids, use_cache=False).logits[0, -1].float()
            stats = answer_stats(ask_logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "round": k,
                "first_token_correct": int(gen[0] == cids[task.gold]) if gen else 0,
                "jsd": float(jsd(ref_logits, ask_logits)),
                "margin": stats["margin"],
                "gen_text": gen_text[:40],
            })
            history = hist
        say(f"  {task.id:<16} 3 轮完成：{ [int(r['first_token_correct']) for r in rows if r['task']==task.id] }")

    # 对照组：追加标准答案（不追加自我生成文本）
    control_rows = [_control_gold(bundle, tok, t, candidate_ids(tok, t)) for t in tasks]
    summary_control = {
        "n": len(control_rows),
        "acc": round(float(np.mean([r["first_token_correct"] for r in control_rows])), 3),
        "jsd_mean": round(float(np.mean([r["jsd"] for r in control_rows])), 4),
        "margin_mean": round(float(np.mean([r["margin"] for r in control_rows])), 3),
    }
    say(f"  对照（追加标准答案）：acc={summary_control['acc']:.2f} jsd={summary_control['jsd_mean']:.4f}")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in control_rows:
            f.write(json.dumps({**r, "control": True}, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_round": {}, "stickiness": {}, "control_gold": summary_control}
    for k in range(ROUNDS + 1):
        sel = [r for r in rows if r["round"] == k]
        summary["by_round"][str(k)] = {
            "n": len(sel),
            "first_token_acc": round(float(np.mean([r["first_token_correct"] for r in sel])), 3),
            "jsd_mean": round(float(np.mean([r["jsd"] for r in sel])), 4),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
        }
    # 错误粘性：第 1 轮错的任务里，第 2/3 轮继续错的比例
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
    if summary["stickiness"]:
        s = summary["stickiness"]
        say(f"  错误粘性：round1 错的 {s['n_wrong_round1']} 个任务中，round2 仍错 {s['still_wrong_round2']:.0%}，round3 仍错 {s['still_wrong_round3']:.0%}")
    say("E15 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
