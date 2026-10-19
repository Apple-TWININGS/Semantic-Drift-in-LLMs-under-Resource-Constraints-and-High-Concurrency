"""E25c · padding 方向与位置编码：batch 里最隐蔽的漂移源。

同一批 prompt、同一个 batch，唯一差别是 tokenizer 的 padding_side（left vs right）。
真实服务里左 padding 用于 generation、右 padding 用于训练/打分，两种都有人用。

测法与 E25 相同：取每条样本"最后一个真实 token"的 logits，比较 max |Δ|、JSD、argmax。
如果左/右 padding 都能改变答案，那"批处理不变性"必须按 padding 方向分开报。
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

PROMPTS = [
    "用一句话解释什么是梯度消失。",
    "9 的阶乘是多少？只回答数字。",
    "把这句话翻译成英文：今天天气很好。",
    "用 Python 写一个函数，返回列表中的最大值。",
    "解释一下 TCP 三次握手，简短一点。",
    "如果 A 比 B 高，B 比 C 高，谁最矮？只回答名字。",
    "1 到 100 的和是多少？只回答数字。",
    "写一句 20 字以内的宣传语，主题是环保。",
]


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), -1)
    pb = torch.softmax(b.double(), -1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def collect(tok, model, prompts, side: str, bs: int = 8) -> list[torch.Tensor]:
    tok.padding_side = side
    outs = []
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
    enc = {k: v.to("cuda") for k, v in enc.items()}
    with torch.inference_mode():
        lg = model(**enc).logits
    mask = enc["attention_mask"]
    for b in range(len(prompts)):
        # 最后一个真实 token：左 padding 时在末尾，右 padding 时在 sum-1
        idx = int(torch.where(mask[b])[0][-1])
        outs.append(lg[b, idx].float().cpu())
    return outs


def compare(ref, cur) -> dict:
    flips = sum(int(a.argmax() != b.argmax()) for a, b in zip(ref, cur))
    return {
        "n": len(ref),
        "max_abs": round(max(float((a - b).abs().max()) for a, b in zip(ref, cur)), 4),
        "jsd_mean": round(sum(jsd(a, b) for a, b in zip(ref, cur)) / len(ref), 6),
        "argmax_flip": flips,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results/gpu/e25c_pad_side.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    ).eval()

    # 单条（bs=1）为基准，避免 batch 混入
    tok.padding_side = "right"
    ref = collect(tok, model, PROMPTS, "right", bs=1)
    res = {"model": args.model, "dtype": args.dtype, "bs1_right_vs_bs8_right": compare(ref, collect(tok, model, PROMPTS, "right", bs=8))}
    res["bs8_left_vs_bs8_right"] = compare(collect(tok, model, PROMPTS, "right", bs=8),
                                           collect(tok, model, PROMPTS, "left", bs=8))
    res["bs1_left_vs_bs1_right"] = compare(ref, collect(tok, model, PROMPTS, "left", bs=1))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
