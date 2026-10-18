"""E17 · 效度检验：真实 INT8 kernel vs 我们的 fake-quant。

整个仓库的数值干预都是 fake-quant（量化后立刻反量化回 fp32）。
这有一个必须回答的问题：**我们测到的漂移，是不是 fake-quant 的假象？**

本实验用 PyTorch 的真实 INT8 动态量化（`torch.ao.quantization.quantize_dynamic`，
CPU 上走 fbgemm/qnnpack 的 int8 kernel）作为对照：

| 条件 | 说明 |
|---|---|
| `fp32` | 参考 |
| `fake_int8_dynamic` | 我们的 fake 版本：权重 per-channel int8 + 激活 per-tensor int8，全部 Linear |
| `real_int8_dynamic` | 真实 kernel：`quantize_dynamic` 把 169 个 Linear 换成 int8 |

判据：如果 `real` 与 `fake` 的 DS / 翻转率**同量级同方向**，fake-quant 的结论才站得住；
如果差很远，就必须在论文里把"fake-quant 结论"与"真实部署"彻底分开。
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.injection.quant import RECIPES, apply_quant
from driftlab.metrics import answer_stats, drift_report
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids
from driftlab.models import load_model
from common import CONFIG


def _bench(model, ids, n: int = 3) -> tuple[torch.Tensor, float]:
    """返回 (last logits, 单次前向秒数)。"""
    with torch.inference_mode():
        model(input_ids=ids, use_cache=False)  # warmup
    t0 = time.time()
    with torch.inference_mode():
        for _ in range(n):
            out = model(input_ids=ids, use_cache=False)
    return out.logits[0, -1].float(), (time.time() - t0) / n


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e17_realquant")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2) if t.family in ("retrieval", "comparison", "multihop", "convert")]
    inter = InterferenceRecipe("ref", "none", n_docs=1)
    rows: list[dict] = []

    # 真实 INT8：单独加载一份模型再量化，避免污染 fp32 参考
    say("加载并量化第二份模型（real int8 dynamic）…")
    from transformers import AutoModelForCausalLM

    real_model = AutoModelForCausalLM.from_pretrained(
        CONFIG.model.name, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, low_cpu_mem_usage=True,
    )
    real_model.eval()
    import torch.ao.quantization as tq

    real_model = tq.quantize_dynamic(real_model, {torch.nn.Linear}, dtype=torch.qint8)
    n_quant = sum(1 for m in real_model.modules() if type(m).__name__.startswith("Linear"))
    say(f"量化完成：{n_quant} 个 Linear 模块")

    for task in tasks:
        text, _ = build_prompt(tok, task, inter)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cids = candidate_ids(tok, task)
        ref_logits, ref_sec = _bench(bundle.model, ids)
        ref_stats = answer_stats(ref_logits, cids, task.gold)

        # fake
        with apply_quant(bundle.model, RECIPES["fake_int8_dynamic"]) as qstats:
            fake_logits, fake_sec = _bench(bundle.model, ids)
        # real
        real_logits, real_sec = _bench(real_model, ids)

        for name, logits, sec, q in (
            ("fake_int8_dynamic", fake_logits, fake_sec, qstats),
            ("real_int8_dynamic", real_logits, real_sec, {}),
        ):
            rep = drift_report(ref_logits, logits, target_token=cids[task.gold],
                               candidate_ids=cids, candidate_gold=task.gold)
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "cond": name,
                "jsd": rep["jsd"], "jsd_cand": rep.get("jsd_cand", float("nan")),
                "flip": rep.get("cand_top1_flip", float("nan")),
                "margin_ref": ref_stats["margin"], "margin": st["margin"],
                "correct_ref": ref_stats["cand_acc"], "correct": st["cand_acc"],
                "seconds": round(sec, 4), "ref_seconds": round(ref_sec, 4),
                "weight_rel_err": q.get("weight_rel_err", 0.0),
                "act_rel_err": q.get("act_rel_err", 0.0),
            })
        say(
            f"  {task.id:<16} fake DS={rows[-2]['jsd']:.4f} real DS={rows[-1]['jsd']:.4f} "
            f"| fake {rows[-2]['seconds']:.3f}s real {rows[-1]['seconds']:.3f}s"
        )

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_cond": {}}
    for cond in ("fake_int8_dynamic", "real_int8_dynamic"):
        sel = [r for r in rows if r["cond"] == cond]
        summary["by_cond"][cond] = {
            "n": len(sel),
            "jsd_mean": round(float(np.mean([r["jsd"] for r in sel])), 5),
            "jsd_cand_mean": round(float(np.mean([r["jsd_cand"] for r in sel])), 5),
            "flip_rate": round(float(np.mean([r["flip"] for r in sel])), 3),
            "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
            "correct_rate_ref": round(float(np.mean([r["correct_ref"] for r in sel])), 3),
            "seconds_mean": round(float(np.mean([r["seconds"] for r in sel])), 4),
            "ref_seconds_mean": round(float(np.mean([r["ref_seconds"] for r in sel])), 4),
        }
    f, r_ = summary["by_cond"]["fake_int8_dynamic"], summary["by_cond"]["real_int8_dynamic"]
    summary["verdict"] = {
        "same_order": bool(
            (f["jsd_mean"] == 0) == (r_["jsd_mean"] == 0)
            and max(f["jsd_mean"], r_["jsd_mean"]) / max(1e-9, min(f["jsd_mean"], r_["jsd_mean"])) < 5
        ),
        "note": "若 fake 与 real 的 DS 同量级（<5×），fake-quant 的结论对真实 INT8 部署具有指示性；否则必须分开表述。",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(
        f"  fake: DS={f['jsd_mean']:.4f} flip={f['flip_rate']:.2f} {f['seconds_mean']:.3f}s | "
        f"real: DS={r_['jsd_mean']:.4f} flip={r_['flip_rate']:.2f} {r_['seconds_mean']:.3f}s"
    )
    say(f"  同量级判定: {summary['verdict']['same_order']}")
    say("E17 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
