"""任务标定：在 reference 条件下检查每个探针是否"可测"。

检查三件事：
1. 候选首 token 互不相同（否则受限 argmax 没有意义）；
2. 干净上下文下模型答对（否则"漂移"不是从对到错）；
3. 加 8 段噪声后模型是否还答对（给出该任务在噪声下的余量，用于挑难度）。

输出 results/calibration.json，并在控制台直接给出 PASS/FAIL 表。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from common import get_bundle, results_path, say

from driftlab import tasks as T
from driftlab.harness import observe
from driftlab.injection.context import ContextRecipe, prompt_with_spans
from driftlab.tasks import candidate_ids
from driftlab.metrics import restricted_top1


def main() -> None:
    b = get_bundle()
    tok = b.tokenizer
    out = {"model": b.info, "tasks": []}

    for task in T.all_tasks():
        cids, warns = candidate_ids(tok, task)
        distinct = len(set(cids)) == len(cids)

        ctx0 = ContextRecipe("clean", needle=task.category == "needle")
        text0, spans0 = prompt_with_spans(tok, task, ctx0)
        obs0, _ = observe(b, text0, spans=spans0, with_probe=False)
        pred0 = restricted_top1(obs0.logits, cids)

        ctx8 = ContextRecipe("noise8", n_noise_docs=8, needle=task.category == "needle")
        text8, spans8 = prompt_with_spans(tok, task, ctx8)
        obs8, _ = observe(b, text8, spans=spans8, with_probe=False)
        pred8 = restricted_top1(obs8.logits, cids)

        rec = {
            "task": task.id,
            "category": task.category,
            "candidates": list(task.candidates),
            "cand_ids": cids,
            "distinct_first_token": distinct,
            "warnings": warns,
            "n_ctx_clean": obs0.n_ctx,
            "pred_clean": task.candidates[pred0],
            "gold": task.candidates[task.gold],
            "correct_clean": pred0 == task.gold,
            "pred_noise8": task.candidates[pred8],
            "correct_noise8": pred8 == task.gold,
        }
        out["tasks"].append(rec)
        flag = "PASS" if (distinct and pred0 == task.gold) else "FAIL"
        say(
            f"{flag} {task.id:<14} clean={task.candidates[pred0]:<4} gold={task.candidates[task.gold]:<4} "
            f"noise8={task.candidates[pred8]:<4} distinct={distinct}"
        )

    n_pass = sum(1 for t in out["tasks"] if t["distinct_first_token"] and t["correct_clean"])
    out["summary"] = {"n_tasks": len(out["tasks"]), "n_pass": n_pass}
    p = results_path("calibration.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"标定完成：{n_pass}/{len(out['tasks'])} 通过 → {p}")


if __name__ == "__main__":
    main()
