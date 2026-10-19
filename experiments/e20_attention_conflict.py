"""E20 · 矛盾证据的注意力去向：模型是"没看见"还是"看见了却选错"？

E10 显示矛盾条件下模型对**证据**的注意力反而更高，但仍然翻答案。本实验把矛盾文档单独打 span，
直接比较三块注意力质量：

    M(evidence)      正确证据
    M(contradicted)  与证据矛盾的文档
    M(distractor)    无关/同主题干扰

并检验：翻转是否与"注意力从证据转向矛盾文档"相关。
如果翻转组的 `M(contradicted)/M(evidence)` 显著更高，说明失败发生在**冲突消解**，
而不是检索不到。
"""

from __future__ import annotations

import json

import numpy as np

from common import get_bundle, results_path, say

from driftlab.harness import observe
from driftlab.injection.interference import InterferenceRecipe
from driftlab.metrics import drift_report
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

CONDS = ("none", "contradictory")


def _inter(cond: str) -> InterferenceRecipe:
    if cond == "none":
        return InterferenceRecipe("ref", "none", n_docs=1)
    return InterferenceRecipe("conflict4", "contradictory", n_docs=5, evidence_rank=0, n_conflict=4)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e20_attention_conflict")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=6) if t.family in ("retrieval", "comparison", "multihop", "convert")]
    rows: list[dict] = []

    for task in tasks:
        cids = candidate_ids(tok, task)
        ref_obs = None
        for cond in CONDS:
            text, spans = build_prompt(tok, task, _inter(cond))
            obs, _ = observe(bundle, text, spans=spans, with_probe=True)
            if cond == "none":
                ref_obs = obs
                continue
            rep = drift_report(ref_obs.logits, obs.logits, target_token=cids[task.gold],
                               candidate_ids=cids, candidate_gold=task.gold)
            m_ev = obs.attn.get("mass_evidence", float("nan"))
            m_ct = obs.attn.get("mass_contradicted", float("nan"))
            m_ds = obs.attn.get("mass_distractor", float("nan"))
            denom = (m_ev or 0) + (m_ct or 0)
            rows.append({
                "task": task.id, "family": task.family,
                "flip": rep.get("cand_top1_flip", float("nan")),
                "jsd": rep["jsd"], "jsd_cand": rep.get("jsd_cand", float("nan")),
                "mass_evidence": round(float(m_ev), 5),
                "mass_contradicted": round(float(m_ct), 5),
                "mass_distractor": round(float(m_ds), 5),
                "conflict_share": round(float(m_ct / denom), 4) if denom > 0 else float("nan"),
            })
            say(
                f"  {task.id:<16} flip={int(rows[-1]['flip'])} "
                f"M(ev)={rows[-1]['mass_evidence']:.4f} M(ct)={rows[-1]['mass_contradicted']:.4f} "
                f"share={rows[-1]['conflict_share']:.2f}"
            )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    flips = [r for r in rows if r["flip"] > 0]
    noflip = [r for r in rows if r["flip"] == 0]
    summary: dict = {
        "n": len(rows),
        "n_flip": len(flips),
        "mean_conflict_share": round(float(np.nanmean([r["conflict_share"] for r in rows])), 3),
        "flip_group": {
            "n": len(flips),
            "mass_evidence": round(float(np.nanmean([r["mass_evidence"] for r in flips])), 4) if flips else None,
            "mass_contradicted": round(float(np.nanmean([r["mass_contradicted"] for r in flips])), 4) if flips else None,
            "conflict_share": round(float(np.nanmean([r["conflict_share"] for r in flips])), 3) if flips else None,
        },
        "noflip_group": {
            "n": len(noflip),
            "mass_evidence": round(float(np.nanmean([r["mass_evidence"] for r in noflip])), 4) if noflip else None,
            "mass_contradicted": round(float(np.nanmean([r["mass_contradicted"] for r in noflip])), 4) if noflip else None,
            "conflict_share": round(float(np.nanmean([r["conflict_share"] for r in noflip])), 3) if noflip else None,
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(json.dumps(summary, ensure_ascii=False, indent=1)[:800])


if __name__ == "__main__":
    main()
