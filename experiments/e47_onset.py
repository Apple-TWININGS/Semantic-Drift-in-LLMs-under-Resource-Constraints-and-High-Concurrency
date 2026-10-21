"""E47a · 降智的起点与预警窗口：把剂量网格从 1–4 扩到 1–8。

对每个 retrieval 任务，测 8 档矛盾剂量下的 margin 与翻转：

- **onset**：margin 首次 < 0（即第一次翻转）的剂量；
- **warning_start**：margin 首次跌破「剂量 1 的 50%」的剂量；
- **warning window** = onset − warning_start（能提前几档预警）；
- **predictive AUC**：用剂量 d 的 margin 预测剂量 d+1 的翻转（跨任务汇总）。

输出 `results/e47_onset/{rows.jsonl,summary.json}`。
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_HERE.parent))

from common import get_bundle, results_path, say  # noqa: E402
from driftlab.harness import observe  # noqa: E402
from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.stats import roc_auc  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt, candidate_ids  # noqa: E402

DOSES = tuple(range(1, 9))


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e47_onset")
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    rows = []
    for task in tasks:
        cids = candidate_ids(tok, task)
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        ic = task.candidates.index(contra)
        traj = []
        for dose in DOSES:
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, spans = build_prompt(tok, task, inter)
            obs, _ = observe(bundle, text, spans=spans, with_probe=False)
            lg, lc = float(obs.logits[cids[task.gold]]), float(obs.logits[cids[ic]])
            cand = [float(obs.logits[c]) for c in cids]
            flip = int(int(np.argmax(cand)) != task.gold)
            m = float(obs.attn.get("mass_contradicted", float("nan")))
            traj.append({"dose": dose, "margin": round(lg - lc, 3), "flip": flip,
                         "contra_mass": round(m, 4) if m == m else None})
            rows.append({"task": task.id, "dose": dose, "margin": round(lg - lc, 3), "flip": flip})
        margins = [x["margin"] for x in traj]
        onset = next((x["dose"] for x in traj if x["flip"]), None)
        base = margins[0]
        warn = next((x["dose"] for x, m in zip(traj, margins) if m < 0.5 * base), None)
        window = (onset - warn) if (onset and warn) else None
        say(f"  {task.id:<14} margins={[round(m,1) for m in margins]} onset={onset} "
            f"warn={warn} window={window}")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 预警：dose d 的 margin 预测 dose d+1 的翻转
    by = {(r["task"], r["dose"]): r for r in rows}
    scores, labels = [], []
    for (task, dose), r in by.items():
        nxt = by.get((task, dose + 1))
        if nxt is None:
            continue
        scores.append(-r["margin"])
        labels.append(nxt["flip"])
    auc = roc_auc(scores, labels) if len(set(labels)) > 1 else float("nan")

    # 汇总
    onset_vals = []
    window_vals = []
    by_task = {}
    for tid in sorted({r["task"] for r in rows}):
        ts = [r for r in rows if r["task"] == tid]
        ts.sort(key=lambda x: x["dose"])
        margins = [x["margin"] for x in ts]
        onset = next((x["dose"] for x in ts if x["flip"]), None)
        warn = next((x["dose"] for x, m in zip(ts, margins) if m < 0.5 * margins[0]), None)
        by_task[tid] = {"margins": margins, "onset": onset, "warn": warn}
        if onset:
            onset_vals.append(onset)
        if onset and warn:
            window_vals.append(onset - warn)

    summary = {
        "n_tasks": len(by_task),
        "doses": list(DOSES),
        "onset_distribution": {str(k): onset_vals.count(k) for k in sorted(set(onset_vals))},
        "onset_mean": round(float(np.mean(onset_vals)), 2) if onset_vals else None,
        "warning_window_mean": round(float(np.mean(window_vals)), 2) if window_vals else None,
        "predictive_auc_d_to_d1": round(float(auc), 3) if auc == auc else None,
        "by_task": by_task,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    say(json.dumps({k: v for k, v in summary.items() if k != "by_task"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
