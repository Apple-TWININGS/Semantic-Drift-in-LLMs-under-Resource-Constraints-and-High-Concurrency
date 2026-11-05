"""E50 的候选 prompt：60 题（6 族 × 10），矛盾 2 条，供 A800 侧筛选"基线答对"的子集。"""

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


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out = []
    for task in build_tasks(per_family=60):
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        inter = InterferenceRecipe("c2", "contradictory", n_docs=5, evidence_rank=0, n_conflict=2)
        text, _ = build_prompt(tok, task, inter)
        out.append({"id": task.id, "family": task.family, "text": text,
                    "candidates": list(task.candidates), "gold": task.gold,
                    "contra_idx": task.candidates.index(contra)})
    p = pathlib.Path("results/e53_pool/prompts.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prompts:", len(out), "families:", sorted({x['family'] for x in out}), "->", p)


if __name__ == "__main__":
    main()
