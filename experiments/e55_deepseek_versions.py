# -*- coding: utf-8 -*-
"""E55：DeepSeek 版本更新后的重测对照（旧 deepseek-chat vs 新 flash / v4-pro）。

旧结果（2026-10）：
- E48 降智曲线：deepseek-chat onset = 1.0（三个任务都在第 1 剂就翻）
- E43-API：12 题错 11、record 检测 4/11 = 0.36

新结果（2026-11）：
- deepseek-flash：E48 onset = 4（仅 retrieval_0 在剂量 4 翻），E43-API 12 题对 11、错 1、detect 1/1
- deepseek-v4-pro：E48 三个任务全不翻，E43-API 12/12 全对（无失败样本）

**协议陷阱**：两个新模型都是推理模型；max_tokens=32 时思考吃满、content 为空（finish=length），
会表现为"全错"——必须 ≥1024 并记录 finish_reason。
"""

import json
import pathlib


def main() -> None:
    base = pathlib.Path("results")
    rows = []
    for name, f in (("deepseek-chat（旧）", "e48_api/deepseek.summary.json"),
                    ("deepseek-flash（新）", "e48_api/deepseek_flash.summary.json"),
                    ("deepseek-v4-pro（新）", "e48_api/deepseek_v4pro.summary.json")):
        p = base / f
        if not p.exists():
            print("missing", p)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        onsets = [v["onset"] for v in d.values() if v["onset"]]
        flips = sum(sum(v["flips"]) for v in d.values())
        rows.append({"model": name, "tasks": len(d),
                     "onset_mean": round(sum(onsets) / len(onsets), 2) if onsets else None,
                     "flips_total": flips})
        print(f"{name:<22} tasks={len(d)} onset_mean={rows[-1]['onset_mean']} flips_total={flips}")

    det = {}
    for name, f in (("deepseek-chat（旧）", "e43_detect_api/deepseek.jsonl"),
                    ("deepseek-flash（新）", "e43_detect_api/deepseek_flash.jsonl"),
                    ("deepseek-v4-pro（新）", "e43_detect_api/deepseek_v4pro.jsonl")):
        p = base / f
        if not p.exists():
            continue
        rs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        wrong = [r for r in rs if not r.get("full_ok")]
        hit = sum(1 for r in wrong if r.get("record_hit"))
        det[name] = {"n_prompts": len(rs), "wrong": len(wrong), "record_hit": hit}
        print(f"{name:<22} prompts={len(rs)} wrong={len(wrong)} record_hit={hit}/{len(wrong)}")

    out = base / "e55_version" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"e48": rows, "e43_api": det}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
