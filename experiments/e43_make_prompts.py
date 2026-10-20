"""E43-API 的离线 prompt 生成：把 12 条 prompt + 记录范围 + oracle 标签落成 json。

API 侧只读这个 json，不再依赖本地 tokenizer / 模型。
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from common import get_bundle  # noqa: E402
from driftlab.injection.interference import InterferenceRecipe  # noqa: E402
from driftlab.taskgen import build_tasks  # noqa: E402
from runner2 import build_prompt  # noqa: E402


def record_spans(text: str) -> list[tuple[int, int]]:
    marks = [m.start() for m in re.finditer(r"\[记录(\d+)\]", text)]
    return [(s, marks[i + 1] if i + 1 < len(marks) else len(text)) for i, s in enumerate(marks)]


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out = []
    tasks = [t for t in build_tasks(per_family=6) if t.family == "retrieval"][:3]
    for task in tasks:
        contra = (task.meta or {}).get("contradicted")
        if contra is None or contra not in task.candidates:
            continue
        for dose in (1, 2, 3, 4):
            inter = InterferenceRecipe(f"c{dose}", "contradictory", n_docs=5,
                                       evidence_rank=0, n_conflict=dose)
            text, _ = build_prompt(tok, task, inter)
            spans = record_spans(text)
            out.append({
                "task": task.id, "dose": dose, "text": text,
                "records": [{"a": a, "b": b, "is_contra": int(contra in text[a:b])} for a, b in spans],
                "candidates": list(task.candidates), "gold": task.gold,
                "contra_idx": task.candidates.index(contra),
            })
    p = pathlib.Path("results/e43_detect_api/prompts.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prompts:", len(out), "->", p)


if __name__ == "__main__":
    main()
