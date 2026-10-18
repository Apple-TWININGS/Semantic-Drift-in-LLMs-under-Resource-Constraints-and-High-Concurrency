"""E19 · 采样翻转概率：greedy 的一次 argmax 会低估用户看到的不稳定。

之前的实验都用 temperature=0 的 argmax 判定"翻/不翻"。但真实用户面对的是采样分布：
即使 argmax 没变，只要正确 token 的概率从 0.95 掉到 0.55，用户就会间歇性地遇到错答案。

本实验对每个 任务×条件 只做**一次前向**，然后在 T=0.7 下从完整词表采样 200 次：

- `p_gold`：采到标准答案首 token 的概率；
- `p_flip`：采到"与 greedy 参考不同的候选"的概率；
- `p_other`：采到候选集之外 token 的概率（说明答案格式都变了）；
- 分布熵（nats）。

对照：greedy 判定（argmax）与 API 的单样本翻转率。
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.metrics import answer_stats, log_probs
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

N_SAMPLES = 200
TEMPERATURE = 0.7
CONDS = ("none", "neutral", "contradictory")


def _inter(cond: str) -> InterferenceRecipe:
    if cond == "none":
        return InterferenceRecipe("ref", "none", n_docs=1)
    return InterferenceRecipe(cond, "neutral" if cond == "neutral" else "contradictory",
                              n_docs=5, evidence_rank=0, n_conflict=2)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e19_sampling")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2) if t.family in ("retrieval", "comparison", "multihop", "convert")]
    rng = np.random.default_rng(7)
    rows: list[dict] = []

    for task in tasks:
        cids = candidate_ids(tok, task)
        ref_logits = None
        for cond in CONDS:
            text, spans = build_prompt(tok, task, _inter(cond))
            from driftlab.harness import observe

            obs, _ = observe(bundle, text, spans=spans, with_probe=False)
            if cond == "none":
                ref_logits = obs.logits
            greedy = int(obs.logits.argmax())
            greedy_cand = cids.index(greedy) if greedy in cids else None

            lp = log_probs(obs.logits, temperature=TEMPERATURE)
            p = lp.exp().numpy()
            samples = rng.choice(len(p), size=N_SAMPLES, p=p / p.sum())
            cset = set(cids)
            gold_id = cids[task.gold]
            p_gold = float(np.mean(samples == gold_id))
            p_other = float(np.mean([s not in cset for s in samples]))
            p_flip = float(np.mean([s in cset and s != greedy for s in samples]))
            ent = float(-(p * np.log(p + 1e-12)).sum())

            rows.append({
                "task": task.id, "family": task.family, "cond": cond,
                "greedy_cand": greedy_cand,
                "greedy_correct": int(greedy_cand == task.gold) if greedy_cand is not None else 0,
                "p_gold": round(p_gold, 4),
                "p_flip_vs_greedy": round(p_flip, 4),
                "p_other_token": round(p_other, 4),
                "entropy_TR": round(ent, 4),
                "jsd_vs_clean": 0.0 if cond == "none" else float(
                    __import__("driftlab.metrics", fromlist=["jsd"]).jsd(ref_logits, obs.logits)
                ),
            })
        say(
            f"  {task.id:<16} " + " | ".join(
                f"{r['cond']}: p_gold={r['p_gold']:.2f} p_flip={r['p_flip_vs_greedy']:.2f}"
                for r in rows[-len(CONDS):]
            )
        )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "temperature": TEMPERATURE, "n_samples": N_SAMPLES, "by_cond": {}}
    for cond in CONDS:
        sel = [r for r in rows if r["cond"] == cond]
        summary["by_cond"][cond] = {
            "n": len(sel),
            "greedy_flip_rate": round(float(np.mean([r["p_flip_vs_greedy"] > 0 for r in sel])), 3),
            "p_gold_mean": round(float(np.mean([r["p_gold"] for r in sel])), 3),
            "p_flip_mean": round(float(np.mean([r["p_flip_vs_greedy"] for r in sel])), 3),
            "p_other_mean": round(float(np.mean([r["p_other_token"] for r in sel])), 3),
            "entropy_mean": round(float(np.mean([r["entropy_TR"] for r in sel])), 3),
            "greedy_correct_rate": round(float(np.mean([r["greedy_correct"] for r in sel])), 3),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for c, v in summary["by_cond"].items():
        say(
            f"  {c:<14} greedy_acc={v['greedy_correct_rate']:.2f} "
            f"p_gold={v['p_gold_mean']:.2f} p_flip={v['p_flip_mean']:.2f} "
            f"p_other={v['p_other_mean']:.2f} H={v['entropy_mean']:.2f}"
        )
    say("E19 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
