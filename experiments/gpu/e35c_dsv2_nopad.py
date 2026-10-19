"""E35c · DeepSeek-V2-Lite 的"无 padding" batch 不变性。

E35/E35b 已证明：这个 remote code 在**变长 padding** 下会打烂短句的 logits（JSD 0.61、argmax 翻转），
所以混合长度的批处理不能用来测 routing invariance。

本脚本改用无 padding 协议：对每条 prompt，分别跑 batch=1 与 batch=8（同一段文本复制 8 份）。
这样 batch 维变化不引入 padding，只保留 batching 本身的数值差异；再用 gate hook 取 top-k 路由。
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


class GateCollector:
    def __init__(self, top_k: int):
        self.top_k = top_k
        self.records: list[torch.Tensor] = []

    def __call__(self, module, inputs, output):
        cands = output if isinstance(output, (tuple, list)) else [output]
        for o in cands:
            if not torch.is_tensor(o):
                continue
            if o.dtype in (torch.long, torch.int32, torch.int64):
                self.records.append(o.detach().cpu()); return output
        for o in cands:
            if not torch.is_tensor(o):
                continue
            x = o.detach().float()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            if x.dim() == 2 and x.shape[-1] > 1:
                self.records.append(torch.topk(x, k=self.top_k, dim=-1).indices.cpu()); return output
        return output


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), -1)
    pb = torch.softmax(b.double(), -1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def forward(tok, model, collectors, ps):
    if getattr(tok, "chat_template", None):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in ps]
    else:
        texts = [f"问题：{p}\n回答：" for p in ps]
    enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
    enc = {k: v.to("cuda") for k, v in enc.items()}
    for c in collectors:
        c.records = []
    with torch.inference_mode():
        out = model(**enc)
    B, T = enc["input_ids"].shape
    # 同文复制 → 无 padding，统一取最后一个位置
    last = out.logits[:, -1, :].float().cpu()
    routes = []
    for c in collectors:
        rec = torch.cat(c.records) if len(c.records) > 1 else c.records[0]
        routes.append(rec.reshape(B, T, -1)[:, -1].cpu())  # [B, k]
    return last, routes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    ap.add_argument("--out", default="results/gpu/e35c_dsv2_nopad.json")
    ap.add_argument("--top-k", type=int, default=6)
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

    collectors = []
    for name, mod in model.named_modules():
        if name.endswith("gate") or ".gate." in name:
            c = GateCollector(args.top_k)
            mod.register_forward_hook(c)
            collectors.append(c)
    print("gates:", len(collectors), flush=True)

    rows = []
    for p in PROMPTS:
        a1, r1 = forward(tok, model, collectors, [p])
        a8, r8 = forward(tok, model, collectors, [p] * 8)
        overlaps = []
        for ta, tb in zip(r1, r8):
            # ta: [1, k]（单条），tb: [8, k]（同文复制）
            a = ta[0]                                   # [k]
            match = (tb.unsqueeze(-1) == a.unsqueeze(0)).any(-1)  # [8, k] 每个槽位是否在 a 中
            overlaps.append(float((match.float().sum(-1) / args.top_k).mean().item()))
        rows.append({
            "prompt": p,
            "route_overlap_mean": round(sum(overlaps) / len(overlaps), 4),
            "answer_flip": int(a1[0].argmax() != a8[0].argmax()),
            "jsd": round(jsd(a1[0], a8[0]), 6),
            "max_abs": round(float((a1[0] - a8[0]).abs().max()), 4),
        })
        print(rows[-1], flush=True)

    res = {
        "model": args.model, "top_k": args.top_k, "n_gates": len(collectors),
        "protocol": "no-padding: same prompt duplicated x8",
        "rows": rows,
        "route_overlap_mean": round(sum(r["route_overlap_mean"] for r in rows) / len(rows), 4),
        "answer_flip_rate": round(sum(r["answer_flip"] for r in rows) / len(rows), 3),
        "jsd_mean": round(sum(r["jsd"] for r in rows) / len(rows), 6),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
