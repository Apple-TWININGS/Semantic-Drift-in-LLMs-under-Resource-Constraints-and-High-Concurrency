"""E35 · DeepSeek-V2-Lite 的路由 invariance（batch / int8）。

与 E34 同一套度量（top-k 重叠率 `1 − |topk∩topk'|/k`），但 DeepSeek-V2-Lite 的 HF 实现
不一定吐 router_logits，所以改用**通用 gate hook**：给所有名字含 `.gate` 的模块挂 forward hook，
记录输出 [T, n_experts]，再取 top-k。这样对任何 MoE 实现都能用。

用法：
    python e35_dsv2_routing.py --model deepseek-ai/DeepSeek-V2-Lite --out results/gpu/e35_dsv2_routing.json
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
        self.enabled = False

    def __call__(self, module, inputs, output):
        if not self.enabled:
            return output
        # DeepSeek 的 MoEGate 返回 (topk_idx, topk_weight, aux_loss)，直接给的就是索引；
        # 其他实现返回 logits 时再取 top-k。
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
                self.records.append(torch.topk(x, k=self.top_k, dim=-1).indices.cpu())
                return output
        return output


def jsd(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a.double(), -1)
    pb = torch.softmax(b.double(), -1)
    m = 0.5 * (pa + pb)
    kl = lambda p, q: torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(0.5 * kl(pa, m) + 0.5 * kl(pb, m))


def run(tok, model, collectors, prompts, bs: int):
    answers, routes = [None] * len(prompts), [None] * len(prompts)
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        if getattr(tok, "chat_template", None):
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for p in chunk]
        else:
            texts = [f"问题：{p}\n回答：" for p in chunk]
        enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        for c in collectors:
            c.records = []
            c.enabled = True
        with torch.inference_mode():
            out = model(**enc)
        for c in collectors:
            c.enabled = False
        mask = enc["attention_mask"]
        B, T = enc["input_ids"].shape
        for b in range(len(chunk)):
            # tokenizer 可能是 left padding：必须按 mask 取位置，不能用 sum()-1
            pos = torch.where(mask[b])[0]
            answers[i + b] = out.logits[b, int(pos[-1])].float().cpu()
            per_layer = []
            for c in collectors:
                if not c.records:
                    continue
                rec = torch.cat(c.records) if len(c.records) > 1 else c.records[0]
                rec = rec.reshape(B, T, -1)[b].cpu()[pos.cpu()]
                per_layer.append(rec.cpu())
            routes[i + b] = per_layer
    return answers, routes


def overlap(a: list[torch.Tensor], b: list[torch.Tensor], k: int) -> float:
    vals = []
    for ta, tb in zip(a, b):
        inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).float().sum(-1)
        vals.append((inter / k).mean().item())
    return sum(vals) / max(len(vals), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    ap.add_argument("--out", default="results/gpu/e35_dsv2_routing.json")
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
        # transformers 4.x 用 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()

    collectors = []
    for name, mod in model.named_modules():
        if name.endswith("gate") or ".gate." in name:
            c = GateCollector(args.top_k)
            mod.register_forward_hook(c)
            collectors.append(c)
    print("gate hooks:", len(collectors), flush=True)

    ans1, r1 = run(tok, model, collectors, PROMPTS, 1)
    ans8, r8 = run(tok, model, collectors, PROMPTS, 8)

    per_prompt = []
    for i in range(len(PROMPTS)):
        per_prompt.append({
            "prompt": PROMPTS[i],
            "route_overlap_mean": round(overlap(r1[i], r8[i], args.top_k), 4),
            "answer_flip": int(ans1[i].argmax() != ans8[i].argmax()),
            "jsd": round(jsd(ans1[i], ans8[i]), 6),
            "max_abs": round(float((ans1[i] - ans8[i]).abs().max()), 4),
        })
    res = {
        "model": args.model, "top_k": args.top_k, "n_gates": len(collectors),
        "batch1_vs_batch8": per_prompt,
        "route_overlap_mean": round(sum(p["route_overlap_mean"] for p in per_prompt) / len(per_prompt), 4),
        "answer_flip_rate": round(sum(p["answer_flip"] for p in per_prompt) / len(per_prompt), 3),
        "jsd_mean": round(sum(p["jsd"] for p in per_prompt) / len(per_prompt), 6),
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "batch1_vs_batch8"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
