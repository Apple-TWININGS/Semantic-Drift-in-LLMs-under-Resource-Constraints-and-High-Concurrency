"""E34 · MoE 路由的 batch invariance：离散路由是不是批处理噪声的第一现场？

动机：dense 模型上 E25/E25c/E32 全部 0 翻转（logits 变、答案不变）。但 MoE 的 top-k 路由是
**离散选择**，batch 实现（padding、dispatch、grouped GEMM）里的数值差异可以直接改路由。

设计（OLMoE-1B-7B-0924，64 experts / top-8）：
- 同一批 8 条 prompt，batch=1 与 batch=8 各跑一次；
- 取每层 router_logits，算 top-8 集合的重叠率 `1 - |topk∩topk'|/k`（SMAVE 的度量）；
- 同时看最终答案 argmax 是否翻转；
- 附加：torchao int8 weight-only 后的路由翻转与答案翻转。

判据（先写死）：
- 若 `batch8 路由重叠率 < 1` 而答案翻转 = 0 → **离散路由比最终答案更敏感**；
- 若答案也翻转 → dense 结论（答案级不变）在 MoE 上不成立，必须写进部署规范。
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


@torch.inference_mode()
def run(tok, model, prompts, bs: int, top_k: int):
    """真正按 bs 分块（之前 bs 没生效，两批其实是同一次前向）。"""
    answers: list = [None] * len(prompts)
    routes: list = [None] * len(prompts)
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        if getattr(tok, "chat_template", None):
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for p in chunk]
        else:
            texts = [f"问题：{p}\n回答：" for p in chunk]
        enc = tok(texts, return_tensors="pt", padding="longest", truncation=True, max_length=512)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        out = model(**enc, output_router_logits=True)
        B, T = enc["input_ids"].shape
        mask = enc["attention_mask"]
        for b in range(len(chunk)):
            n = int(mask[b].sum())
            answers[i + b] = out.logits[b, n - 1].float().cpu()
            routes[i + b] = [torch.topk(lr.reshape(B, T, -1)[b, :n], k=top_k, dim=-1).indices.cpu()
                            for lr in out.router_logits]
    return answers, routes


def route_overlap(a: list[torch.Tensor], b: list[torch.Tensor], mask_a: torch.Tensor, n_layers: int) -> float:
    """逐 token、逐层计算 top-k 交集比例，再全局平均。"""
    vals = []
    for l in range(n_layers):
        ta, tb = a[l], b[l]
        inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).float().sum(-1)  # 交集大小
        k = ta.shape[-1]
        vals.append((inter / k).mean().item())
    return sum(vals) / len(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    ap.add_argument("--out", default="results/gpu/e34_moe_routing.json")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    n_layers = model.config.num_hidden_layers

    ans1, r1 = run(tok, model, PROMPTS, 1, args.top_k)
    ans8, r8 = run(tok, model, PROMPTS, 8, args.top_k)

    res: dict = {"model": args.model, "top_k": args.top_k, "n_layers": n_layers}
    # 每个 prompt 单独与 batch8 对齐（batch8 里同序）
    per_prompt = []
    for i in range(len(PROMPTS)):
        overlap = []
        for l in range(n_layers):
            ta, tb = r1[i][l], r8[i][l]
            inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).float().sum(-1)
            overlap.append((inter / args.top_k).mean().item())
        per_prompt.append({
            "prompt": PROMPTS[i],
            "route_overlap_mean": round(sum(overlap) / len(overlap), 4),
            "answer_flip": int(ans1[i].argmax() != ans8[i].argmax()),
            "jsd": round(jsd(ans1[i], ans8[i]), 6),
            "max_abs": round(float((ans1[i] - ans8[i]).abs().max()), 4),
        })
    res["batch1_vs_batch8"] = per_prompt
    res["route_overlap_mean"] = round(sum(p["route_overlap_mean"] for p in per_prompt) / len(per_prompt), 4)
    res["answer_flip_rate"] = round(sum(p["answer_flip"] for p in per_prompt) / len(per_prompt), 3)
    res["jsd_mean"] = round(sum(p["jsd"] for p in per_prompt) / len(per_prompt), 6)

    # int8 路由/答案影响
    try:
        from torchao.quantization import quantize_, int8_weight_only

        model2 = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        ).eval()
        quantize_(model2, int8_weight_only())
        ansq, rq = run(tok, model2, PROMPTS, 4, args.top_k)
        ans4, r4 = run(tok, model, PROMPTS, 4, args.top_k)
        q = []
        for i in range(len(PROMPTS)):
            overlap = []
            for l in range(n_layers):
                ta, tb = r4[i][l], rq[i][l]
                inter = (ta.unsqueeze(-1) == tb.unsqueeze(-2)).any(-1).float().sum(-1)
                overlap.append((inter / args.top_k).mean().item())
            q.append({"route_overlap_mean": round(sum(overlap) / len(overlap), 4),
                      "answer_flip": int(ans4[i].argmax() != ansq[i].argmax())})
        res["int8_vs_bf16"] = {
            "route_overlap_mean": round(sum(x["route_overlap_mean"] for x in q) / len(q), 4),
            "answer_flip_rate": round(sum(x["answer_flip"] for x in q) / len(q), 3),
            "per_prompt": q,
        }
    except Exception as exc:  # noqa: BLE001
        res["int8_vs_bf16"] = {"status": "error", "error": str(exc)[:300]}

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "per_prompt" not in k}, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
