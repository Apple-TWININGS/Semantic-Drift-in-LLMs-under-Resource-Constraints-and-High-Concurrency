"""E51 的 prompt：24 题（6 retrieval × 4 剂）带 token 级 span（evidence / contradicted / instruction）。"""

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

DOSES = (1, 2, 3, 4)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out = []
    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"]
    for task in tasks:
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        for dose in DOSES:
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, spans = build_prompt(tok, task, inter)
            out.append({"task": task.id, "dose": dose, "text": text,
                        "spans": {k: [[int(a), int(b)] for a, b in v] for k, v in spans.items()},
                        "candidates": list(task.candidates), "gold": task.gold,
                        "contra_idx": task.candidates.index(contra)})
    p = pathlib.Path("results/e51_gpu/prompts.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("prompts:", len(out), "->", p)
    print("labels:", sorted({k for p in out for k in p["spans"]}))


if __name__ == "__main__":
    main()
