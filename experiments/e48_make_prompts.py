"""E48 的 prompt 生成：剂量 1–6 × 3 个 retrieval 任务（供 API 侧采样）。"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from common import get_bundle  # noqa: E402
from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt  # noqa: E402

DOSES = (1, 2, 3, 4, 5, 6)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out = []
    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"][:3]
    for task in tasks:
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        for dose in DOSES:
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=max(5, dose + 1),
                                       evidence_rank=0, n_conflict=dose)
            text, _ = build_prompt(tok, task, inter)
            out.append({"task": task.id, "dose": dose, "text": text,
                        "candidates": list(task.candidates), "gold": task.gold,
                        "contra_idx": task.candidates.index(contra)})
    p = pathlib.Path("results/e48_api/prompts.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prompts:", len(out), "->", p)


if __name__ == "__main__":
    main()
