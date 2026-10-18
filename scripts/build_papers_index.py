"""把三份文献草稿抽成机器可读索引 literature/papers.yaml + 综述表格。

草稿由三路文献调研 agent 写出（每篇都经过 arXiv abs 页 / 官方 API 核验），
这里只做结构化：按 `arXiv:ID` 正则抽取，标题取最近的 `### ` 小标题，
主题取 draft 文件名，并统计去重后的总数。

用法： python scripts/build_papers_index.py
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = {
    "A_numerics_attention": ROOT / "literature" / "drafts" / "topic_a_numerics_attention.md",
    "B_context_rag": ROOT / "literature" / "drafts" / "topic_b_context_rag.md",
    "C_degeneration_alignment": ROOT / "literature" / "drafts" / "topic_c_degeneration_alignment.md",
}
ARXIV = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})")
ARXIV_LINK = re.compile(r"\[(\d{4}\.\d{4,5})\]\(https?://arxiv\.org/abs/")
HEADING = re.compile(r"^#{2,4}\s+(.+?)\s*$")
HEADING_NUM = re.compile(r"^(?:[A-E]\d+|\d+)[\.、]\s*")
YEAR = re.compile(r"(19|20)\d{2}")
STOP_SECTIONS = ("UNVERIFIED", "排除", "未能核实")


def parse(draft: Path, topic: str) -> list[dict]:
    if not draft.exists():
        return []
    entries: list[dict] = []
    heading = ""
    for line in draft.read_text(encoding="utf-8").splitlines():
        m = HEADING.match(line)
        if m:
            heading = m.group(1)
            continue
        if any(s in heading for s in STOP_SECTIONS):
            continue  # 未核实的条目一律不进入索引，避免二次误引
        ids = ARXIV.findall(line) or ARXIV_LINK.findall(line)
        for aid in ids:
            title = HEADING_NUM.sub("", heading).strip(" ★").strip()
            year = YEAR.search(line)
            entries.append(
                {
                    "arxiv": aid,
                    "title": title,
                    "topic": topic,
                    "year": int(year.group(0)) if year else None,
                    "note": line.strip()[:180],
                }
            )
    return entries


def main() -> None:
    all_entries: list[dict] = []
    for topic, path in DRAFTS.items():
        entries = parse(path, topic)
        all_entries.extend(entries)
        print(f"{topic}: {len(entries)} 条引用")

    # 按 arXiv ID 去重（同一篇可能在多个主题被引）
    dedup: dict[str, dict] = {}
    for e in all_entries:
        if e["arxiv"] not in dedup:
            dedup[e["arxiv"]] = dict(e, topics=[e["topic"]])
        else:
            dedup[e["arxiv"]]["topics"].append(e["topic"])

    by_topic = Counter(t for e in dedup.values() for t in set(e["topics"]))
    out = {
        "generated_by": "scripts/build_papers_index.py",
        "source_drafts": [str(p.relative_to(ROOT)) for p in DRAFTS.values()],
        "n_unique_papers": len(dedup),
        "n_by_topic": dict(by_topic),
        "papers": sorted(dedup.values(), key=lambda e: e["arxiv"]),
    }
    path = ROOT / "literature" / "papers.yaml"
    path.write_text(
        yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # 同时生成一张 Markdown 表，供 docs/03-literature.md 直接嵌入
    lines = ["| arXiv | 标题 | 主题 |", "|---|---|---|"]
    for e in out["papers"]:
        lines.append(
            f"| [{e['arxiv']}](https://arxiv.org/abs/{e['arxiv']}) | {e['title']} | "
            + ", ".join(sorted(set(e["topics"])))
            + " |"
        )
    (ROOT / "literature" / "papers_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"去重后 {len(dedup)} 篇 → {path}")
    print(f"表格 → {ROOT / 'literature' / 'papers_table.md'}")


if __name__ == "__main__":
    main()
