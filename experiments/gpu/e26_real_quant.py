"""E26 · 真实量化 kernel：torchao / bitsandbytes / AWQ 与 fake-quant 的差距。

CPU 上的 E7/E9 全部是 fake-quant（模拟舍入）。这里在 GPU 上跑**真实 kernel**：

- `torchao` int8 weight-only（`int8_weight_only`）、int4 weight-only（`int4_weight_only`）；
- `bitsandbytes` int8（LLM.int8()，带 outlier 分解）；
- 可选：预量化 AWQ/GPTQ 模型（需要额外下载）。

对每个后端记录：与 fp16 基线的答案一致率、JSD、margin 变化、耗时。
权重是真正的低位表示（不是"先量化再还原"的近似），这才是线上会发生的事。

用法：
    python e26_real_quant.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16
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
    "用一句话总结注意力机制。",
    "如果所有的猫都会飞，而咪咪是一只猫，咪咪会飞吗？只回答会或不会。",
    "把 0x1F 转成十进制。只回答数字。",
    "写一个 Python 单行表达式，把列表里的偶数筛出来。",
    "1 加 2 乘 3 等于多少？只回答数字。",
    "用一句话解释什么是 KV cache。",
]


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), dim=-1)
    pb = torch.softmax(b.double(), dim=-1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def load_base(model: str, dtype: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=dt, device_map="cuda", trust_remote_code=True
    ).eval()
    return tok, m


@torch.inference_mode()
def logits_for(tok, model, prompts: list[str], bs: int = 4) -> list[torch.Tensor]:
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        lg = model(**enc).logits
        lens = enc["attention_mask"].sum(dim=1) - 1
        for b in range(len(chunk)):
            outs.append(lg[b, int(lens[b])].float().cpu())
    return outs


def compare(ref: list[torch.Tensor], cur: list[torch.Tensor]) -> dict:
    for b in cur:
        if not torch.isfinite(b).all():
            return {"status": "nan_output"}
    same, jsds, top1, top2 = 0, [], [], []
    for a, b in zip(ref, cur):
        same += int(a.argmax() == b.argmax())
        jsds.append(jsd(a, b))
        ta = torch.topk(torch.softmax(a, -1), 2).values
        tb = torch.topk(torch.softmax(b, -1), 2).values
        top1.append(float(ta[0])); top2.append(float(tb[0]))
    return {
        "n": len(ref),
        "top1_same": same,
        "top1_same_rate": round(same / len(ref), 3),
        "jsd_mean": round(sum(jsds) / len(jsds), 5),
        "p_top1_fp16": round(sum(top1) / len(top1), 4),
        "p_top1_quant": round(sum(top2) / len(top2), 4),
    }


def try_torchao(model, mode: str):
    from torchao.quantization import quantize_, int8_weight_only, int4_weight_only

    import copy

    m = copy.deepcopy(model)
    fn = int8_weight_only if mode == "int8" else int4_weight_only
    quantize_(m, fn())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results/gpu/e26_realquant.json")
    ap.add_argument("--bnb-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"model": args.model, "dtype": args.dtype, "backends": {}}

    # --- torchao：bf16 基线 + 同一基线的量化副本 ---
    tok, model_bf16 = load_base(args.model, "bfloat16")
    ref = logits_for(tok, model_bf16, PROMPTS)
    result["baseline"] = "bfloat16"
    result["fp16_logits_top1"] = [int(x.argmax()) for x in ref]
    print("bf16 baseline done")

    for mode in ("int8", "int4"):
        try:
            t0 = time.time()
            qm = try_torchao(model_bf16, mode)
            cur = logits_for(tok, qm, PROMPTS)
            result["backends"][f"torchao_{mode}_weight_only"] = {
                **compare(ref, cur), "sec": round(time.time() - t0, 2),
            }
            del qm
        except Exception as exc:  # noqa: BLE001
            result["backends"][f"torchao_{mode}_weight_only"] = {"status": "error", "error": str(exc)[:200]}
        print(mode, result["backends"][f"torchao_{mode}_weight_only"], flush=True)

    del model_bf16
    torch.cuda.empty_cache()

    # --- bitsandbytes：fp16 基线 ---
    tok, model_fp16 = load_base(args.model, "float16")
    ref16 = logits_for(tok, model_fp16, PROMPTS)
    try:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        m8 = AutoModelForCausalLM.from_pretrained(
            args.bnb_model, quantization_config=bnb_cfg, device_map="cuda", trust_remote_code=True
        ).eval()
        cur = logits_for(tok, m8, PROMPTS)
        result["backends"]["bitsandbytes_int8"] = {**compare(ref16, cur)}
        del m8
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        result["backends"]["bitsandbytes_int8"] = {"status": "error", "error": str(exc)[:200]}
    print("bnb", result["backends"].get("bitsandbytes_int8"), flush=True)

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", out_path)


if __name__ == "__main__":
    main()
