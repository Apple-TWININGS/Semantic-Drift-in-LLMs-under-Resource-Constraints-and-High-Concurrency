"""E11 · 部署层：batch size、KV cache 与"同一 prompt 的不同数值路径"。

用户版实验要求比较 batch size 1/2/4/8 与单步 vs 完整生成。CPU 上也能测一部分：

1. **batch 不变性**：同一条 prompt 复制成 batch=1/2/4/8 一起前向，
   每个样本的 logits 是否逐位相同？不同 → 说明 batch 路径改变了浮点累加顺序，
   这本身就是"服务化漂移"的一个来源（GPU 上更严重）。
2. **KV cache 等价性**：整段前向 vs 逐 token 增量解码，最后一位的 logits 差多少。
3. **重复解码**：贪婪生成 16 token，看单步 JSD 与"最终是否答对"是否一致。

诚实的边界：CPU fp32 上没有 tensor core、没有 FP8 kernel，因此这里测到的差异是
**下界**；GPU 上的 batch invariance 需要另外的实验（已列入 docs/04-protocol.md 的未来工作）。
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common import get_bundle, results_path, say

from driftlab.metrics import answer_stats, jsd
from driftlab.taskgen import build_tasks
from runner2 import build_prompt, candidate_ids, make_taskrefs
from driftlab.injection.interference import InterferenceRecipe


def main() -> None:
    bundle = get_bundle()
    tok = bundle.tokenizer
    out_dir = results_path("e11_deployment")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = build_tasks(per_family=2)[:6]
    refs = make_taskrefs(bundle, tasks)
    ok = [r for r in refs if r.ref_stats["cand_acc"] > 0][:4]
    rows: list[dict] = []

    for ref in ok:
        text, spans = build_prompt(tok, ref.task, InterferenceRecipe("ref", "none", n_docs=1))
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            base = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()

        # ---- 1) batch 不变性 ----
        for bs in (1, 2, 4, 8):
            x = ids.repeat(bs, 1)
            with torch.inference_mode():
                out = bundle.model(input_ids=x, use_cache=False).logits[:, -1, :].float()
            ds = [jsd(base, out[i]) for i in range(bs)]
            rows.append(
                {
                    "task": ref.task.id,
                    "probe": "batch",
                    "level": f"bs{bs}",
                    "batch_size": bs,
                    "jsd": float(np.mean(ds)),
                    "jsd_max": float(np.max(ds)),
                    "bitwise_equal": float(bool(torch.equal(out[0], base))),
                    "n_ctx": int(ids.shape[1]),
                }
            )
            say(f"  {ref.task.id:<14} bs={bs} jsd={np.mean(ds):.3e} bitwise={torch.equal(out[0], base)}")

        # ---- 2) KV cache 等价性：逐 token 增量 vs 一次前向 ----
        with torch.inference_mode():
            out_full = bundle.model(input_ids=ids, use_cache=False).logits[0, -1].float()
            cache = None
            for i in range(ids.shape[1] - 1):
                o = bundle.model(
                    input_ids=ids[:, i : i + 1], use_cache=True, past_key_values=cache
                )
                cache = o.past_key_values
            o_last = bundle.model(
                input_ids=ids[:, -1:], use_cache=True, past_key_values=cache
            )
            out_cached = o_last.logits[0, -1].float()
        rows.append(
            {
                "task": ref.task.id,
                "probe": "kv_cache",
                "level": "incremental",
                "jsd": float(jsd(out_full, out_cached)),
                "bitwise_equal": float(bool(torch.equal(out_full, out_cached))),
                "n_ctx": int(ids.shape[1]),
            }
        )
        say(f"  {ref.task.id:<14} kv-cache jsd={jsd(out_full, out_cached):.3e}")

        # ---- 3) 贪婪生成 16 token：单步漂移 vs 最终答案 ----
        cids = candidate_ids(tok, ref.task)
        prev = ids
        gen = []
        with torch.inference_mode():
            for _ in range(16):
                logits = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
                nxt = int(logits.argmax())
                gen.append(nxt)
                prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
            final = bundle.model(input_ids=prev, use_cache=False).logits[0, -1].float()
        ans = answer_stats(final, cids, ref.task.gold)
        # 生成的第 1 个 token 才是"答案"；之后模型往往会继续编下一轮对话
        first_ok = int(gen[0] == cids[ref.task.gold]) if gen else 0
        stop = int(gen[-1] == tok.eos_token_id) if gen else 0
        rows.append(
            {
                "task": ref.task.id,
                "probe": "generation",
                "level": "greedy16",
                "gen_text": tok.decode(gen),
                "first_token_correct": first_ok,
                "stopped_with_eos": stop,
                "final_correct": ans["cand_acc"],
                "final_margin": ans["margin"],
                "jsd": float(jsd(base, final)),
                "n_ctx": int(ids.shape[1]),
            }
        )
        say(f"  {ref.task.id:<14} gen='{tok.decode(gen)}' final_correct={ans['cand_acc']}")

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict = {"n_rows": len(rows), "by_probe": {}}
    for probe in ("batch", "kv_cache", "generation"):
        sel = [r for r in rows if r["probe"] == probe]
        if not sel:
            continue
        summary["by_probe"][probe] = {
            "n": len(sel),
            "jsd_mean": round(float(np.mean([r["jsd"] for r in sel])), 6),
            "jsd_max": round(float(np.max([r["jsd"] for r in sel])), 6),
            "bitwise_equal_rate": round(
                float(np.mean([r.get("bitwise_equal", 0.0) for r in sel])), 3
            ),
        }
        if probe == "generation":
            summary["by_probe"][probe]["first_token_correct_rate"] = round(
                float(np.mean([r["first_token_correct"] for r in sel])), 3
            )
            summary["by_probe"][probe]["stopped_with_eos_rate"] = round(
                float(np.mean([r["stopped_with_eos"] for r in sel])), 3
            )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say("E11 完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
