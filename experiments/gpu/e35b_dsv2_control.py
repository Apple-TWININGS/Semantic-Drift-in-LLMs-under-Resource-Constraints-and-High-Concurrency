"""E35b · 对照：DeepSeek-V2-Lite 的 padded batch 前向是否可靠？

E35 里 batch 1 vs 8 出现 87.5% 答案翻转，可能是真实效应，也可能是这个 remote code 的
padded batch 实现有问题。用两个对照区分：

A. **同文复制**：同一段 prompt 复制 8 份 → batch=8，与单条 batch=1 比。
   如果前向正确，8 份的 logits 应几乎相同（数值上最多 1e-3 级）。
B. **等长不同文**：取 2 条等长 prompt 拼 batch，与单条比。
   若 A 正常而 B 异常 → 问题在 padding/变长，而不是 batch 本身。
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), -1)
    pb = torch.softmax(b.double(), -1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    ap.add_argument("--out", default="results/gpu/e35b_dsv2_control.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()

    def texts(ps):
        if getattr(tok, "chat_template", None):
            return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                            add_generation_prompt=True) for p in ps]
        return [f"问题：{p}\n回答：" for p in ps]

    @torch.inference_mode()
    def forward(ps):
        enc = tok(texts(ps), return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        out = model(**enc)
        mask = enc["attention_mask"]
        idx = [int(torch.where(mask[b])[0][-1]) for b in range(len(ps))]
        return [out.logits[b, idx[b]].float().cpu() for b in range(len(ps))]

    P = "用一句话解释什么是梯度消失。"
    single = forward([P])[0]
    dup8 = forward([P] * 8)
    res = {
        "model": args.model,
        "dup8_vs_single": {
            "max_abs": round(max(float((x - single).abs().max()) for x in dup8), 4),
            "jsd": round(max(jsd(x, single) for x in dup8), 6),
            "argmax_same": sum(int(x.argmax() == single.argmax()) for x in dup8),
        },
    }

    # 等长不同文（取两条 token 长度相同的短句）
    p1, p2 = "1 加 1 等于几？", "2 加 2 等于几？"
    l1, l2 = len(tok(texts([p1])[0])["input_ids"]), len(tok(texts([p2])[0])["input_ids"])
    pair = forward([p1, p2])
    one = forward([p1])[0]
    res["equal_len_pair"] = {
        "len1": l1, "len2": l2,
        "max_abs": round(float((pair[0] - one).abs().max()), 4),
        "jsd": round(jsd(pair[0], one), 6),
        "argmax_same": int(pair[0].argmax() == one.argmax()),
    }

    # 变长对照：短句 + 长句拼 batch，真实产生 padding
    short = "1 加 1 等于几？"
    long_ = "用一句话解释什么是梯度消失，越短越好。"
    l_short = len(tok(texts([short])[0])["input_ids"])
    l_long = len(tok(texts([long_])[0])["input_ids"])
    pair_var = forward([short, long_])
    one_short = forward([short])[0]
    one_long = forward([long_])[0]
    res["var_len_pair"] = {
        "len_short": l_short, "len_long": l_long,
        "short_max_abs": round(float((pair_var[0] - one_short).abs().max()), 4),
        "short_jsd": round(jsd(pair_var[0], one_short), 6),
        "short_argmax_same": int(pair_var[0].argmax() == one_short.argmax()),
        "long_max_abs": round(float((pair_var[1] - one_long).abs().max()), 4),
        "long_jsd": round(jsd(pair_var[1], one_long), 6),
        "long_argmax_same": int(pair_var[1].argmax() == one_long.argmax()),
    }

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
