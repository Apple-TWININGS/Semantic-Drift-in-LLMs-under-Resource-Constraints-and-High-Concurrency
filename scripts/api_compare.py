"""把 api_blackbox 的多次运行对齐到同一批任务上比较。

不同运行可能用了不同 --tasks（例如 flash 跑了 12 个、reasoner 只跑了 6 个）。
本脚本取所有运行的任务交集，重算干扰类型的正确率/翻转率，输出 apples-to-apples 表。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "api_blackbox"


def load(tag: str) -> list[dict]:
    p = ROOT / tag / "rows.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    tags = sorted([d.name for d in ROOT.iterdir() if d.is_dir() and (d / "rows.jsonl").exists() and (d / "rows.jsonl").stat().st_size > 0])
    data = {t: load(t) for t in tags}
    task_sets = [
        {r["task"] for r in rows if r.get("probe") == "interference"} for rows in data.values()
    ]
    common = set.intersection(*task_sets) if task_sets else set()
    print("runs:", tags)
    print("common tasks:", sorted(common))

    out = {}
    for tag, rows in data.items():
        sel = [r for r in rows if r.get("probe") == "interference" and r["task"] in common]
        by_type = defaultdict(list)
        for r in sel:
            by_type[r["doc_type"]].append(r)
        rec = {
            t: {
                "n": len(rs),
                "correct": round(sum(x["correct"] for x in rs) / len(rs), 3),
                "flip": round(sum(x["flip_vs_base"] for x in rs) / len(rs), 3),
            }
            for t, rs in by_type.items()
        }
        out[tag] = rec
        print(f"{tag:<20} " + "  ".join(
            f"{t}: corr={v['correct']:.2f} flip={v['flip']:.2f}" for t, v in rec.items()
        ))

    path = ROOT / "comparison_common_tasks.json"
    path.write_text(
        json.dumps({"common_tasks": sorted(common), "by_run": out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("→", path)


if __name__ == "__main__":
    main()
