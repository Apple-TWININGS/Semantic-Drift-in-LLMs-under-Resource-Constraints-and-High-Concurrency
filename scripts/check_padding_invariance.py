"""padding 自检：混合长度 batch 推理会不会改变答案？

背景：E35b 发现 DeepSeek-V2-Lite 的 HF remote code 在变长 padding 下把短句 logits 打烂
（JSD 0.61、argmax 翻转），而长句不受影响。任何按"批处理 + 变长 padding"跑的 benchmark
都可能静默测错模型。

本脚本对任意 HF 因果模型做三件事：
1. **单条**前向（无 padding）作为基准；
2. **混合长度 batch**（真实使用 padding）逐条与基准比；
3. **等长 batch** 作对照（无 padding，只保留 batch 维）。

判定：混合长度组有任何 argmax 翻转 → `padding_safe = False`，并打印出是哪些 prompt。

用法：
    python scripts/check_padding_invariance.py --model Qwen/Qwen2.5-0.5B-Instruct
    python scripts/check_padding_invariance.py --model deepseek-ai/DeepSeek-V2-Lite --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

PROMPTS = [
    "1 加 1 等于几？",
    "用一句话解释什么是梯度消失，越短越好。",
    "把这句话翻译成英文：今天天气很好。",
    "解释一下 TCP 三次握手，简短一点。",
]


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), -1)
    pb = torch.softmax(b.double(), -1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results/padding_check.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dt, device_map="cuda" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
        ).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dt, device_map="cuda" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
        ).eval()

    def texts(ps):
        if getattr(tok, "chat_template", None):
            return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                            add_generation_prompt=True) for p in ps]
        return [f"问题：{p}\n回答：" for p in ps]

    @torch.inference_mode()
    def fwd(ps):
        enc = tok(texts(ps), return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model(**enc)
        mask = enc["attention_mask"]
        # 右 padding 时 -1 是补齐位：按 mask 取每条最后一个真实 token
        idx = [int(torch.where(mask[b])[0][-1]) for b in range(len(ps))]
        return [out.logits[b, idx[b]].float().cpu() for b in range(len(ps))]

    single = [fwd([p])[0] for p in PROMPTS]
    mixed = fwd(PROMPTS)  # 变长 → 真实 padding
    equal = fwd([PROMPTS[0], PROMPTS[2]])  # 等长对照（两句话都短且同长）

    mixed_rows = []
    for p, a, b in zip(PROMPTS, single, mixed):
        mixed_rows.append({
            "prompt": p,
            "jsd": round(jsd(a, b), 6),
            "max_abs": round(float((a - b).abs().max()), 4),
            "argmax_flip": int(a.argmax() != b.argmax()),
        })
    equal_rows = []
    for i, j in ((0, 0), (2, 1)):
        a, b = single[i], equal[j]
        equal_rows.append({
            "prompt": PROMPTS[i],
            "jsd": round(jsd(a, b), 6),
            "max_abs": round(float((a - b).abs().max()), 4),
            "argmax_flip": int(a.argmax() != b.argmax()),
        })

    # 精确复刻 E35b 的两两对撞：同两条 prompt 组成 2-batch
    pair = fwd([PROMPTS[0], PROMPTS[1]])
    pair_rows = []
    for k in (0, 1):
        a, b = single[k], pair[k]
        pair_rows.append({
            "prompt": PROMPTS[k],
            "jsd": round(jsd(a, b), 6),
            "max_abs": round(float((a - b).abs().max()), 4),
            "argmax_flip": int(a.argmax() != b.argmax()),
        })

    flips = sum(r["argmax_flip"] for r in mixed_rows)
    res = {
        "model": args.model, "dtype": args.dtype,
        "padding_safe": flips == 0,
        "mixed_len": mixed_rows,
        "equal_len_control": equal_rows,
        "pair_control": pair_rows,
        "verdict": ("PASS：混合长度批处理不改变答案" if flips == 0
                    else f"FAIL：混合长度批处理改变了 {flips}/{len(PROMPTS)} 条答案，"
                         "请改用等长批/逐条前向，或先修实现"),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
