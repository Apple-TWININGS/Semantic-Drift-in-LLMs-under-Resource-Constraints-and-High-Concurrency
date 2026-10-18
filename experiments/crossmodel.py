"""跨模型复现：先复制机制，再谈普遍规律。

三个模型（见 configs/models.yaml）：

| 模型 | 语言 | 对照维度 |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 中文 | 主实验 |
| DeepSeek-R1-Distill-Qwen-1.5B | 中文 | 规模 ×3、不同训练配方 |
| SmolLM2-135M-Instruct | 英文 | 不同家族 / tokenizer / 小 4× |

对每个模型重复同一套干预：
- KV 通道：只用 K / 只用 V / K+V（检验"K 通道主导"是否跨模型成立）；
- 上下文剂量：0 / 6 / 12 段中性干扰（检验翻转率随剂量上升是否跨模型成立）。

注意：不同模型的候选 token、KV 头数、tokenizer 都不同，**同一组超参不等价**。
因此跨模型比较只看"方向与相对大小"，不做绝对数值的合并统计。
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import yaml

from common import REPO_ROOT, get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.injection.quant import RECIPES
from driftlab.taskgen import build_tasks, build_tasks_en
from runner2 import Condition, make_taskrefs, run_condition

ZH_FAMILIES = ("retrieval", "comparison", "multihop")


def load_models() -> list[dict]:
    path = REPO_ROOT / "configs" / "models.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["models"]


def main() -> None:
    out_dir = results_path("crossmodel")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")
    summary: dict = {"models": {}}

    for spec in load_models():
        label = spec["label"]
        say(f"==== {label} ({spec['name']}) ====")
        try:
            bundle = get_bundle(spec["name"])
        except Exception as exc:  # 模型缺失时不要让整个实验挂掉
            say(f"  跳过 {label}: {type(exc).__name__}: {exc}")
            summary["models"][label] = {"skipped": str(exc)[:200]}
            continue

        if spec.get("lang") == "en":
            tasks = build_tasks_en(per_family=3)
        else:
            tasks = [t for t in build_tasks(per_family=3) if t.family in ZH_FAMILIES]
        # 每个模型可以使用自己的 system prompt（推理型模型需要显式"不要思考"）
        if spec.get("system"):
            tasks = [dataclasses.replace(t, system=spec["system"]) for t in tasks]

        refs = make_taskrefs(bundle, tasks)
        ok = [r for r in refs if r.ref_stats["cand_acc"] > 0]
        ref_acc = len(ok) / max(1, len(refs))
        say(f"  任务 {len(refs)}，参考答对 {len(ok)} ({ref_acc:.0%})")

        rows: list[dict] = []
        for name, recipe in (
            ("k_int4", RECIPES["k_int4"]),
            ("v_int4", RECIPES["v_int4"]),
            ("kv_int4", RECIPES["kv_int4_pertoken"]),
        ):
            for ref in ok:
                rows.append(
                    run_condition(bundle, ref, Condition(name, "kv_model", name, quant=recipe))
                )

        for dose in (0, 6, 12):
            inter = (
                InterferenceRecipe("ref", "none", n_docs=1)
                if dose == 0
                else InterferenceRecipe(f"n{dose}", "neutral", n_docs=dose + 1, evidence_rank=0)
            )
            for ref in ok:
                rows.append(
                    run_condition(
                        bundle,
                        ref,
                        Condition(f"dose{dose}", "dose_model", f"dose{dose}",
                                   interference=inter, dose=float(dose)),
                    )
                )

        with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({**r, "model": label}, ensure_ascii=False) + "\n")

        def agg(cond: str) -> dict:
            sel = [r for r in rows if r["cond"] == cond]
            return {
                "n": len(sel),
                "ds_cand": round(float(np.mean([r["jsd_cand"] for r in sel])), 4),
                "attn_jsd": round(float(np.mean([r["attn_jsd"] for r in sel])), 4),
                "flip": round(float(np.mean([r["flip"] for r in sel])), 3),
                "correct": round(float(np.mean([r["correct"] for r in sel])), 3),
            }

        rec = {
            "model": spec["name"],
            "lang": spec.get("lang"),
            "params_m": bundle.info.get("params_m"),
            "kv_heads": bundle.info.get("kv_heads"),
            "n_tasks": len(refs),
            "ref_accuracy": round(ref_acc, 3),
            "channels": {c: agg(c) for c in ("k_int4", "v_int4", "kv_int4")},
            "dose": {f"dose{d}": agg(f"dose{d}") for d in (0, 6, 12)},
        }
        k_ds = rec["channels"]["k_int4"]["ds_cand"]
        v_ds = rec["channels"]["v_int4"]["ds_cand"]
        rec["k_dominates_v"] = bool(k_ds > v_ds)
        flips = [rec["dose"][k]["flip"] for k in ("dose0", "dose6", "dose12")]
        rec["flip_increases_with_dose"] = bool(flips[-1] >= flips[0])
        summary["models"][label] = rec
        say(
            f"  K={k_ds:.4f} V={v_ds:.4f} KV={rec['channels']['kv_int4']['ds_cand']:.4f} "
            f"| K dominates: {rec['k_dominates_v']} | dose flips {flips}"
        )

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("跨模型复现完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
