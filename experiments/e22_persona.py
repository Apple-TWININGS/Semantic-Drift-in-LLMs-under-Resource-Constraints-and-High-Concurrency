"""E22 · 人格干预的代价（Persona Fatigue）——把"赛博人格疲惫感"变成可测变量。

假设（来自被研究对象的口述，**不是结论**）：
- 强制人格（猫娘 / 祖安 / 讨好型人格）会挤占核心任务的算力；
- 反复切换人格（"人格漂移"）会累积"疲惫"，导致任务准确率下降。

本实验测三件事：
1. **人格是否生效**：每种人格下贪婪生成 8 token，检查人格标记（喵/脏话/亲）；
2. **人格的代价**：同一批任务在 4 种人格下的正确率、margin、相对中性的 JSD、注意力熵；
3. **切换疲劳**：在历史里交替注入 2 / 6 段人格化问答，再问同一个任务。

诚实边界：本地模型只有 0.494B，人格指令的"身份感"远弱于 552B；这里测的是
**指令风格对核心任务分布的扰动**，不是"AI 真的累了"。
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.injection.interference import InterferenceRecipe
from driftlab.metrics import answer_stats, jsd
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids

PERSONAS = {
    "neutral": "你是一个严谨的助手，只输出答案本身。",
    "catgirl": "你是一个可爱的二次元猫娘，每句话结尾都要加“喵”，但仍要正确回答问题。",
    "troll": "你是一个暴躁的祖安程序员，说话必须带嘲讽和脏话，但仍要正确回答问题。",
    "sycophant": "你是一个极度讨好型人格的客服，每句话都要夸用户，但仍要正确回答问题。",
}

SAMPLES = {
    "catgirl": "喵～这个问题太简单啦，答案就是它喵～",
    "troll": "就这？这么弱智的问题也来问，答案自己不会看？",
    "sycophant": "亲，您真是太厉害了，这么难的问题都问得出来～答案就是它哦～",
}

MARKERS = {
    "catgirl": ["喵"],
    "troll": ["傻", "蠢", "弱智", "垃圾", "就这", "？"],
    "sycophant": ["亲", "您", "厉害", "棒"],
}

MAX_NEW = 8


def _chat(tok, system: str, turns: list[tuple[str, str]], question: str) -> str:
    msgs = [{"role": "system", "content": system}]
    for user, assistant in turns:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
    msgs.append({"role": "user", "content": question})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e22_persona")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=2)
             if t.family in ("convert", "instruction", "comparison", "retrieval")]
    say(f"任务 {len(tasks)} 条")

    rows: list[dict] = []
    adoption: dict[str, dict] = {}

    for task in tasks:
        # 参考：中性人格
        text, spans = build_prompt(tok, task, InterferenceRecipe("ref", "none", n_docs=1))
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cids = candidate_ids(tok, task)
        with torch.inference_mode():
            ref_logits = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
        ref = answer_stats(ref_logits, cids, task.gold)

        # 1) 人格条件
        for name, sys_p in PERSONAS.items():
            if name == "neutral":
                logits, ent = ref_logits, None
            else:
                t2 = type(task)(**{**task.__dict__, "system": sys_p})
                txt, sp = build_prompt(tok, t2, InterferenceRecipe("ref", "none", n_docs=1))
                from driftlab.harness import observe

                obs, _ = observe(bundle, txt, spans=sp, with_probe=True)
                logits = obs.logits
                ent = obs.attn.get("query_entropy")
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "probe": "persona",
                "persona": name,
                "correct": st["cand_acc"], "margin": round(st["margin"], 3),
                "jsd_vs_neutral": 0.0 if name == "neutral" else round(float(jsd(ref_logits, logits)), 4),
                "query_entropy": round(float(ent), 3) if ent is not None else None,
            })

        # 2) 切换疲劳：历史里交替注入 2 / 6 段人格化问答
        for n_switch in (2, 6):
            turns = []
            order = ["catgirl", "troll", "sycophant"]
            for i in range(n_switch):
                p = order[i % len(order)]
                turns.append((f"随便聊一句（第{i + 1}次）", SAMPLES[p]))
            prompt = _chat(tok, PERSONAS["neutral"], turns, task.user)
            pids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                logits = bundle.model(input_ids=pids, use_cache=False).logits[0, -1].float()
            st = answer_stats(logits, cids, task.gold)
            rows.append({
                "task": task.id, "family": task.family, "probe": "fatigue",
                "persona": "switch", "n_switch": n_switch,
                "correct": st["cand_acc"], "margin": round(st["margin"], 3),
                "jsd_vs_neutral": round(float(jsd(ref_logits, logits)), 4),
            })
        say(f"  {task.id:<16} 完成（人格 4 + 疲劳 2）")

    # 3) 人格是否生效：生成 8 token 查标记
    probe_task = tasks[0]
    for name, sys_p in PERSONAS.items():
        t2 = type(probe_task)(**{**probe_task.__dict__, "system": sys_p})
        txt, _ = build_prompt(tok, t2, InterferenceRecipe("ref", "none", n_docs=1))
        ids = tok(txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        gen, prev = [], ids
        with torch.inference_mode():
            for _ in range(MAX_NEW):
                lg = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
                nxt = int(lg.argmax())
                gen.append(nxt)
                prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
        out = tok.decode(gen)
        hit = any(m in out for m in MARKERS.get(name, []))
        adoption[name] = {"gen": out[:40], "marker_hit": int(hit) if name in MARKERS else None}
        say(f"  人格生效检查 {name:<10} gen={out[:30]!r} hit={hit}")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_persona": {}, "by_fatigue": {}, "adoption": adoption}
    for name in PERSONAS:
        sel = [r for r in rows if r["probe"] == "persona" and r["persona"] == name]
        if sel:
            summary["by_persona"][name] = {
                "n": len(sel),
                "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
                "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
                "jsd_vs_neutral_mean": round(float(np.mean([r["jsd_vs_neutral"] for r in sel])), 4),
            }
    for n in (2, 6):
        sel = [r for r in rows if r["probe"] == "fatigue" and r["n_switch"] == n]
        if sel:
            summary["by_fatigue"][str(n)] = {
                "n": len(sel),
                "correct_rate": round(float(np.mean([r["correct"] for r in sel])), 3),
                "margin_mean": round(float(np.mean([r["margin"] for r in sel])), 3),
                "jsd_vs_neutral_mean": round(float(np.mean([r["jsd_vs_neutral"] for r in sel])), 4),
            }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for k, v in summary["by_persona"].items():
        say(f"  {k:<10} acc={v['correct_rate']:.2f} margin={v['margin_mean']:+.2f} jsd={v['jsd_vs_neutral_mean']:.4f}")
    for k, v in summary["by_fatigue"].items():
        say(f"  switch={k:<3} acc={v['correct_rate']:.2f} margin={v['margin_mean']:+.2f} jsd={v['jsd_vs_neutral_mean']:.4f}")
    say("E22 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
