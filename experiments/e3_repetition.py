"""E3 · 重复追问与重复惩罚（因素 1 / 2 / 7 → R_fatigue）

两个子实验：

E3a 重复追问：同一问题在会话里出现 k 次（每次助手都给同一个正确答案），
   条件分布会不会自己漂？ref = 第 1 轮。
E3b 重复惩罚扫描：固定上下文，只改 θ。这是纯 logit 后处理，不需要重新前向，
   因此可以密集扫描，用来验证"惩罚会把标准答案的 logit 压下去"这一机制。

另有 E3c 小样本生成：θ=1.0 vs 1.5 下贪婪生成 16 token，统计复读率。
"""

from __future__ import annotations

import json

import torch

from common import get_bundle, results_path, say

from driftlab import tasks as T
from driftlab.harness import Recorder, Reference, observe, rows_to_csv
from driftlab.injection.pressure import (
    build_repeat_dialogue,
    penalty_sweep,
)
from driftlab.metrics import distinct_ratio, jsd, repetition_rate, self_overlap, top1
from driftlab.tasks import candidate_ids, render_chat

TASK_IDS = ("fact_capital", "arith_mul", "instr_odd")
TURN_LEVELS = (1, 2, 3, 5, 7)
PENALTIES = (1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.7)


def _f(row: dict, key: str) -> float:
    v = row.get(key)
    return float(v) if v not in (None, "") else float("nan")


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e3_repetition")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "rows.jsonl"
    jsonl.write_text("", encoding="utf-8")
    tasks = {t.id: t for t in T.all_tasks()}

    with Recorder(jsonl, meta={"model": bundle.info, "turn_levels": list(TURN_LEVELS)}) as rec:
        for task_id in TASK_IDS:
            task = tasks[task_id]
            cids, _ = candidate_ids(tok, task)
            gold_id = int(cids[task.gold])

            # ---- E3a：把同一个问题问 k 遍，助手每次都给同一个正确答案 ----
            clean_text = render_chat(tok, task.system, task.user)
            ref_obs, _ = observe(bundle, clean_text, with_probe=True)
            ref = Reference(obs=ref_obs, task_id=task.id, candidate_ids=cids, gold=task.gold)

            # 先问一次、得到正确答案文本（用受限候选，保证"重复的是同一个答案"）
            answer_text = task.candidates[task.gold]
            one_turn_logits = None
            for k in TURN_LEVELS:
                text = build_repeat_dialogue(
                    tok, task.user, [answer_text] * (k - 1)
                )
                obs, _ = observe(bundle, text, with_probe=True)
                if k == 1:
                    one_turn_logits = obs.logits
                row = drift_row_row(ref, obs, task, k, answer_text)
                # 二级参考：k=1 的"一问一答"格式，用来分离"格式变化"与"重复疲劳"
                if one_turn_logits is not None:
                    row["jsd_vs_one_turn"] = jsd(one_turn_logits, obs.logits)
                rec.add(row)
                say(
                    f"  {task_id:>12} turns={k:>2} n_ctx={obs.n_ctx:>4} "
                    f"jsd={row['jsd']:.5f} flip={int(row['cand_top1_flip'])} "
                    f"gold_shift={_f(row, 'target_logit_shift'):+.3f}"
                )

            # ---- E3b：固定 ref 上下文，只扫重复惩罚 θ ----
            emitted = tok.encode(answer_text, add_special_tokens=False) * 4
            for r in penalty_sweep(
                ref_obs.logits, emitted, PENALTIES, gold_token=gold_id, candidate_ids=cids
            ):
                row = {
                    "task": task.id,
                    "factor": "penalty",
                    "level": f"theta{r['penalty']:.2f}",
                    "penalty": r["penalty"],
                    "repeat_turns": 0,
                    "jsd": r["jsd"],
                    "jsd_cand": r.get("jsd_cand", float("nan")),
                    "entropy_pert": r["entropy"],
                    "top2_gap": r["top2_gap"],
                    "top1_prob": r["top1_prob"],
                    "cand_top1_flip": r["top1_flip"],
                    "target_logit_shift": r.get("gold_logit_shift", float("nan")),
                    "n_ctx": ref_obs.n_ctx,
                    "n_noise_tokens": 0,
                    "weight_rel_err": 0.0,
                    "act_rel_err": 0.0,
                }
                rec.add(row)
            say(f"  {task_id:>12} penalty sweep done（{len(PENALTIES)} 个 θ）")

            # ---- E3c：贪婪生成，看复读率 ----
            for theta in (1.0, 1.5):
                rec.add(generate_degeneration(bundle, task, theta))

    rows = rec.rows
    rows_to_csv(rows, out_dir / "rows.csv")
    summary = {
        "turns": {},
        "penalty": {},
        "generation": [r for r in rows if r["factor"] == "generate"],
    }
    for k in TURN_LEVELS:
        sel = [r for r in rows if r["factor"] == "repeat" and int(r["repeat_turns"]) == k]
        if sel:
            summary["turns"][str(k)] = {
                "jsd_mean": sum(r["jsd"] for r in sel) / len(sel),
                "flip_rate": sum(r["cand_top1_flip"] for r in sel) / len(sel),
            }
    for theta in PENALTIES:
        sel = [r for r in rows if r["factor"] == "penalty" and abs(r["penalty"] - theta) < 1e-9]
        if sel:
            summary["penalty"][f"{theta:.2f}"] = {
                "jsd_mean": sum(r["jsd"] for r in sel) / len(sel),
                "gold_shift_mean": sum(_f(r, "target_logit_shift") for r in sel) / len(sel),
                "flip_rate": sum(r["cand_top1_flip"] for r in sel) / len(sel),
            }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E3 完成 → " + str(out_dir))


def drift_row_row(ref: Reference, obs, task, k: int, answer: str) -> dict:
    from driftlab.harness import drift_row

    gold_id = int(ref.candidate_ids[ref.gold])
    return drift_row(
        ref,
        obs,
        factor="repeat",
        level=f"turns{k}",
        extra={
            "repeat_turns": k,
            "penalty": 1.0,
            "answer_text": answer,
            "gold_id": gold_id,
            "n_noise_tokens": 0,
            "weight_rel_err": 0.0,
            "act_rel_err": 0.0,
        },
    )


def generate_degeneration(bundle, task, theta: float, max_new: int = 16) -> dict:
    """贪婪生成 16 token，统计重复率/多样性——"语义崩塌"的行为学证据。

    生成与"惩罚造成的分布偏移"在同一次前向里取，省一半算力。
    """
    from driftlab.injection.pressure import apply_repetition_penalty

    tok = bundle.tokenizer
    text = render_chat(tok, task.system, task.user)
    ids = bundle.encode(text)["input_ids"]
    prev = ids
    out_ids: list[int] = []
    deltas: list[float] = []
    flips = 0
    with torch.inference_mode():
        for _ in range(max_new):
            logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
            pert = apply_repetition_penalty(logits, prev[0].tolist(), theta)
            deltas.append(jsd(logits, pert))
            flips += int(top1(logits) != top1(pert))
            nxt = int(pert.argmax().item())
            out_ids.append(nxt)
            prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
    return {
        "task": task.id,
        "factor": "generate",
        "level": f"theta{theta:.1f}",
        "penalty": theta,
        "repeat_turns": 0,
        "n_ctx": int(ids.shape[1]),
        "gen_tokens": len(out_ids),
        "gen_text": tok.decode(out_ids),
        "repetition_rate": repetition_rate(out_ids),
        "distinct_ratio": distinct_ratio(out_ids),
        "self_overlap": self_overlap(out_ids),
        "jsd_mean": sum(deltas) / max(1, len(deltas)),
        "jsd_max": max(deltas) if deltas else 0.0,
        "top1_flip_rate": flips / max(1, len(deltas)),
        "n_noise_tokens": 0,
        "weight_rel_err": 0.0,
        "act_rel_err": 0.0,
    }


if __name__ == "__main__":
    main()
