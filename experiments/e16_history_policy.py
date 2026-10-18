"""E16 · 部署策略对照：多轮里到底该保留什么？（修正版：始终带着原始证据）

E15 修正后的问题变成：在**每轮都能看到原始证据**的前提下，把什么放进 assistant 历史最安全？

| 策略 | assistant 历史内容 |
|---|---|
| `none` | 不保留（重新提问） |
| `full_gen` | 模型自己生成的 12 token |
| `answer_only` | 只保留第一个生成 token |
| `structured` | 只保留`答案：<X>` |
| `wrong_answer` | 保留一个错误候选（投毒对照） |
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

POLICIES = ("none", "full_gen", "answer_only", "structured", "wrong_answer")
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
    out_dir = results_path("e16_history_policy")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2) if t.family in ("retrieval", "comparison", "multihop", "convert")]
    rows: list[dict] = []

    for task in tasks:
        system, first_user = reference_user_text(task)
        text, _ = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cids = candidate_ids(tok, task)
        with torch.inference_mode():
            ref_logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
        ref = answer_stats(ref_logits, cids, task.gold)

        # 生成 12 token（所有策略共用同一段生成）
        gids = tok(_ask(tok, task, first_user, None), return_tensors="pt", add_special_tokens=False)["input_ids"]
        prev = gids
        gen: list[int] = []
        with torch.inference_mode():
            for _ in range(MAX_NEW):
                logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
                nxt = int(logits.argmax())
                gen.append(nxt)
                prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
        full_text = tok.decode(gen)
        answer_text = tok.decode(gen[:1]).strip() or full_text[:2]
        wrong_text = task.candidates[(task.gold + 1) % len(task.candidates)]

        for policy in POLICIES:
            if policy == "none":
                assistant = None
            elif policy == "full_gen":
                assistant = full_text
            elif policy == "answer_only":
                assistant = answer_text
            elif policy == "structured":
                assistant = f"答案：{answer_text}"
            else:
                assistant = f"答案：{wrong_text}"
            prompt = _ask(tok, task, first_user, assistant)
            pids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                logits = bundle.model(input_ids=pids, use_cache=False).logits[0, -1].float()
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "policy": policy,
                "first_token_correct": st["cand_acc"], "margin": st["margin"],
                "jsd": float(jsd(ref_logits, logits)),
                "correct_ref": ref["cand_acc"],
                "gen_text": full_text[:40] if policy == "full_gen" else "",
            })
        say(f"  {task.id:<16} ref={ref['cand_acc']:.0f} " + " ".join(
            f"{p}={int(r['first_token_correct'])}" for p, r in zip(POLICIES, rows[-len(POLICIES):])
        ))

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_policy": {}}
    for policy in POLICIES:
        sel = [r for r in rows if r["policy"] == policy]
        summary["by_policy"][policy] = {
            "n": len(sel),
            "acc": round(float(np.mean([r["first_token_correct"] for r in sel])), 3),
            "jsd_mean": round(float(np.mean([r["jsd"] for r in sel])), 4),
            "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for p, v in summary["by_policy"].items():
        say(f"  {p:<14} acc={v['acc']:.2f} jsd={v['jsd_mean']:.4f} margin={v['margin_mean']:+.2f}")
    say("E16 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
