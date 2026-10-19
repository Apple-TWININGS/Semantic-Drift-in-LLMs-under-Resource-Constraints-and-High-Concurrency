"""E32 · K/V 敏感度 vs GQA 比：同族三档（0.5B / 1.5B / 14B）。

审稿人指出 SmolLM2-135M 的反向结果可能由架构（GQA）解释。本实验在**同一族**上做剂量：
Qwen2.5 的 0.5B / 1.5B / 14B 的 GQA 比约为 7 / 6 / 5（以实际 config 为准），
用同样强度的 fake-int8 分别量化 k_proj / v_proj 的输出，比较 logits 漂移（JSD）。

方法：在 `*.k_proj` / `*.v_proj` 上挂 forward hook，把输出做 per-tensor int8 舍入再返回，
模型其余部分不动。这样与架构实现无关，CPU 版 E7 的结论可以在 GPU 上做同族复现。

用法：
    python e32_kv_gqa.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/gpu/e32_kv_1p5b.json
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


def fake_int8(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().max() / 127.0
    if scale == 0:
        return x
    return torch.round(x / scale) * scale


class KVRoundHook:
    def __init__(self, which: str):
        self.which = which
        self.enabled = False

    def __call__(self, module, inputs, output):
        if not self.enabled:
            return output
        return fake_int8(output)


@torch.inference_mode()
def logits_for(tok, model, prompts, bs=4):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        lg = model(**enc).logits
        for b in range(len(chunk)):
            idx = int(torch.where(enc["attention_mask"][b])[0][-1])
            outs.append(lg[b, idx].float().cpu())
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="results/gpu/e32_kv.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
        trust_remote_code=True,
    ).eval()

    cfg = model.config
    heads = getattr(cfg, "num_attention_heads", None)
    kv = getattr(cfg, "num_key_value_heads", heads)
    gqa = round(heads / kv, 2) if heads and kv else None

    hooks_k, hooks_v = [], []
    for name, mod in model.named_modules():
        if name.endswith("k_proj"):
            h = KVRoundHook("k"); mod.register_forward_hook(h); hooks_k.append(h)
        elif name.endswith("v_proj"):
            h = KVRoundHook("v"); mod.register_forward_hook(h); hooks_v.append(h)

    ref = logits_for(tok, model, PROMPTS)

    def run(which: str):
        for h in hooks_k:
            h.enabled = which == "k"
        for h in hooks_v:
            h.enabled = which == "v"
        cur = logits_for(tok, model, PROMPTS)
        for h in hooks_k + hooks_v:
            h.enabled = False
        return {
            "jsd_mean": round(sum(jsd(a, b) for a, b in zip(ref, cur)) / len(cur), 6),
            "max_abs": round(max(float((a - b).abs().max()) for a, b in zip(ref, cur)), 4),
            "argmax_flip": sum(int(a.argmax() != b.argmax()) for a, b in zip(ref, cur)),
        }

    res = {
        "model": args.model, "heads": heads, "kv_heads": kv, "gqa_ratio": gqa,
        "k_int8": run("k"), "v_int8": run("v"),
    }
    res["k_over_v"] = round(res["k_int8"]["jsd_mean"] / max(res["v_int8"]["jsd_mean"], 1e-12), 3)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
