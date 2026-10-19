"""E21 · 翻转由 logit 竞争决定，而不是注意力去向。

E20 发现：矛盾文档拿到的注意力在"翻转组"和"未翻转组"几乎一样（0.619 vs 0.593）。
本实验直接测**决策变量**：在答案位置，标准答案与矛盾值各自的 logit。

对 retrieval 族（候选集里同时含真值与矛盾值）：
- 剂量 n_conflict = 1..4；
- 记录 logit(gold)、logit(contradicted)、margin = 两者之差、注意力占比；
- 检验：
  1. flip 是否等价于 margin < 0（一致率）；
  2. margin 作为翻转预测变量的 AUC；
  3. 剂量如何改变 margin（是"侵蚀"还是"跳变"）。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.harness import observe
from driftlab.injection.interference import InterferenceRecipe
from driftlab.stats import roc_auc
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

DOSES = (1, 2, 3, 4)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e21_logit_competition")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    say(f"retrieval 任务 {len(tasks)} 条")

    rows: list[dict] = []
    for task in tasks:
        cids = candidate_ids(tok, task)
        contra_text = (task.meta or {}).get("contradicted")
        if contra_text is None or contra_text not in task.candidates:
            continue
        idx_contra = task.candidates.index(contra_text)
        gold = task.gold
        for dose in DOSES:
            inter = InterferenceRecipe(
                f"c{dose}", "contradictory", n_docs=5, evidence_rank=0, n_conflict=dose
            )
            text, spans = build_prompt(tok, task, inter)
            obs, _ = observe(bundle, text, spans=spans, with_probe=True)
            l = obs.logits
            lg, lc = float(l[cids[gold]]), float(l[cids[idx_contra]])
            margin = lg - lc
            # 受限 argmax 是否翻（相对 gold）
            cand = [float(l[c]) for c in cids]
            flip = int(int(np.argmax(cand)) != gold)
            m_ev = obs.attn.get("mass_evidence", float("nan"))
            m_ct = obs.attn.get("mass_contradicted", float("nan"))
            denom = (m_ev or 0) + (m_ct or 0)
            rows.append({
                "task": task.id, "dose": dose,
                "logit_gold": round(lg, 3), "logit_contra": round(lc, 3),
                "margin_gold_minus_contra": round(margin, 3),
                "flip": flip,
                "mass_evidence": round(float(m_ev), 5),
                "mass_contradicted": round(float(m_ct), 5),
                "conflict_share": round(float(m_ct / denom), 4) if denom > 0 else float("nan"),
            })
        say(
            f"  {task.id:<14} " + " | ".join(
                f"n={r['dose']} m={r['margin_gold_minus_contra']:+.2f} flip={r['flip']}"
                for r in rows[-len(DOSES):]
            )
        )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    y = [r["flip"] for r in rows]
    margins = [r["margin_gold_minus_contra"] for r in rows]
    # margin 越负越容易翻；用 -margin 作为分数
    auc = roc_auc([-m for m in margins], y) if len(set(y)) > 1 else float("nan")
    pred = [int(m < 0) for m in margins]
    agree = float(np.mean([int(p == t) for p, t in zip(pred, y)]))
    by_dose = {}
    for d in DOSES:
        sel = [r for r in rows if r["dose"] == d]
        by_dose[str(d)] = {
            "n": len(sel),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "margin_mean": round(float(np.mean([r["margin_gold_minus_contra"] for r in sel])), 3),
            "conflict_share_mean": round(float(np.nanmean([r["conflict_share"] for r in sel])), 3),
        }

    summary = {
        "n_rows": len(rows),
        "n_flip": int(sum(y)),
        "margin_sign_predicts_flip_accuracy": round(agree, 3),
        "margin_auc": round(auc, 3) if auc == auc else None,
        "by_dose": by_dose,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(json.dumps(summary, ensure_ascii=False, indent=1)[:900])


if __name__ == "__main__":
    main()
