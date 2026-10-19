"""E25 · GPU batch invariance：批量大小会不会改变模型答案？

动机：Limitations 里写了"只在 CPU 上验证"，而真实部署几乎都是批处理。如果
batch=1 与 batch=8 的 logits/argmax 不一致，那么所有基于单条前向的结论在线上都不成立。

测法：
- 固定 8 条 prompt（长短混合，故意让 padding 生效）；
- batch size ∈ {1, 2, 4, 8}，逐条记录最后一个位置的 logits；
- 指标：与 batch=1 的逐元素最大差、平均绝对差、JSD、argmax 是否翻转；
- 附加：dtype（bf16/fp16）与 attention 实现（eager/sdpa）的差异。

用法：
    python e25_batch_invariance.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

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
    pa = torch.softmax(a.double(), dim=-1)
    pb = torch.softmax(b.double(), dim=-1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def load(model: str, dtype: str, attn: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=dt, device_map="cuda", attn_implementation=attn, trust_remote_code=True
    ).eval()
    return tok, m


@torch.inference_mode()
def run_batch(tok, model, prompts: list[str], bs: int) -> list[torch.Tensor]:
    outs: list[torch.Tensor] = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        msgs = [[{"role": "user", "content": p}] for p in chunk]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        logits = model(**enc).logits  # (B, L, V)
        lens = enc["attention_mask"].sum(dim=1) - 1
        for b in range(len(chunk)):
            outs.append(logits[b, int(lens[b])].float().cpu())
    return outs


def compare(ref: list[torch.Tensor], cur: list[torch.Tensor]) -> dict:
    assert len(ref) == len(cur)
    max_abs, mean_abs, jsds, flips = [], [], [], 0
    for a, b in zip(ref, cur):
        d = (a - b).abs()
        max_abs.append(float(d.max()))
        mean_abs.append(float(d.mean()))
        jsds.append(jsd(a, b))
        if int(a.argmax()) != int(b.argmax()):
            flips += 1
    return {
        "n": len(ref),
        "max_abs_max": max(max_abs),
        "mean_abs": sum(mean_abs) / len(mean_abs),
        "jsd_mean": sum(jsds) / len(jsds),
        "argmax_flip": flips,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results/gpu/e25_batch.json")
    ap.add_argument("--max-batch", type=int, default=8)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"model": args.model, "dtype": args.dtype, "prompts": PROMPTS, "runs": {}}

    tok, model = load(args.model, args.dtype, "sdpa")
    bs_list = [1, 2, 4] + ([args.max_batch] if args.max_batch not in (1, 2, 4) else [])
    ref = None
    for bs in bs_list:
        t0 = time.time()
        logits = run_batch(tok, model, PROMPTS, bs)
        dt = time.time() - t0
        if ref is None:
            ref = logits
            result["runs"][f"bs{bs}"] = {"ref": True, "sec": round(dt, 3)}
            continue
        result["runs"][f"bs{bs}"] = {**compare(ref, logits), "sec": round(dt, 3)}
        print(f"bs={bs}: {result['runs'][f'bs{bs}']}")

    # dtype 对比
    other = "float16" if args.dtype == "bfloat16" else "bfloat16"
    try:
        tok2, model2 = load(args.model, other, "sdpa")
        logits2 = run_batch(tok2, model2, PROMPTS, 4)
        result["dtype_compare"] = {"other": other, **compare(ref, logits2)}
        print("dtype:", result["dtype_compare"])
        del model2
    except Exception as exc:  # noqa: BLE001
        result["dtype_compare"] = {"error": str(exc)[:200]}

    # attention 实现对比
    try:
        del model
        tok3, model3 = load(args.model, args.dtype, "eager")
        logits3 = run_batch(tok3, model3, PROMPTS, 4)
        result["attn_compare"] = {"other": "eager", **compare(ref, logits3)}
        print("attn:", result["attn_compare"])
    except Exception as exc:  # noqa: BLE001
        result["attn_compare"] = {"error": str(exc)[:200]}

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", out_path)


if __name__ == "__main__":
    main()
