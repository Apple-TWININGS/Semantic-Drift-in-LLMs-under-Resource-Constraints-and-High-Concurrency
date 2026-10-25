"""E49 · softmax/归约路径二分：A800 的 int8 损伤为什么比 CPU 小？

对同一组 q/k/v、同一套 int8 量化，只改注意力里的"计算路径"：
- native：按模型原生的 bf16 路径（matmul bf16 + softmax bf16，GPU 走 fused kernel）；
- fp32ref：显式把 q,k,v 提到 fp32，matmul/softmax/加权全在 fp32 里算，再转回 bf16。

如果 fp32ref 路径下 int8 的损伤显著大于 native 路径，就说明 GPU 原生 kernel 的
精度（bf16 accumulate / TF32 / 归约顺序）在"抹平" int8 误差——A800 的残余差异就有了候选解释。

用法（GPU 盒子）：
    python e49_softmax_bisect.py --prompts prompts_e39a.json --out results/e49 --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb

CFG = {"quant": False, "path": "native"}


def quant8(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-8)
    scale = amax / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def patched_forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, **kwargs):
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    if CFG["quant"]:
        q, k = quant8(q), quant8(k)

    g = self.num_key_value_groups
    k_rep = k.repeat_interleave(g, dim=1) if g and g > 1 else k
    v_rep = v.repeat_interleave(g, dim=1) if g and g > 1 else v

    if CFG["path"] == "fp32ref":
        q, k_rep, v_rep = q.float(), k_rep.float(), v_rep.float()
        attn = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn = attn + attention_mask[:, :, :, :q_len].float()
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v_rep).to(self.v_proj.weight.dtype)
    else:
        attn = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn = attn + attention_mask[:, :, :, :q_len]
        attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(attn, v_rep)

    out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    return self.o_proj(out), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default="prompts_e39a.json")
    ap.add_argument("--out", default="results/e49")
    ap.add_argument("--max-ref-margin", type=float, default=100.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tf32", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(args.device).eval()
    for m in model.modules():
        if isinstance(m, Qwen2Attention):
            m.forward = patched_forward.__get__(m, Qwen2Attention)

    prompts = json.loads(pathlib.Path(args.prompts).read_text(encoding="utf-8"))
    def cids_of(p):
        return [tok.encode(c, add_special_tokens=False)[-1] for c in p["candidates"]]

    def run(text, cids):
        ids = tok(text, return_tensors="pt").input_ids.to(args.device)
        with torch.inference_mode():
            lg = model(ids).logits[0, -1]
        return [float(lg[c]) for c in cids]

    # 只用基线答对的题
    CFG.update(quant=False, path="native")
    valid = []
    for p in prompts:
        cids = cids_of(p)
        lg = run(p["text"], cids)
        margin = lg[p["gold"]] - lg[p["contra_idx"]]
        if int(max(range(len(cids)), key=lambda i: lg[i])) == p["gold"] and margin <= args.max_ref_margin:
            valid.append({**p, "cids": cids})
    print(f"valid: {len(valid)}/{len(prompts)}  tf32={args.tf32}", flush=True)

    out = {}
    rows = []
    for path in ("native", "fp32ref"):
        for quant in (False, True):
            CFG.update(quant=quant, path=path)
            ms, ch = [], 0
            for p in valid:
                lg = run(p["text"], p["cids"])
                m = lg[p["gold"]] - lg[p["contra_idx"]]
                ms.append(m)
                rows.append({"path": path, "quant": quant, "margin": round(m, 3)})
            out[f"{path}_{'int8' if quant else 'ref'}"] = {
                "margin_mean": round(sum(ms) / len(ms), 3), "n": len(ms)}
            print(f"{path}_{'int8' if quant else 'ref'}: {out[f'{path}_{'int8' if quant else 'ref'}']['margin_mean']}", flush=True)

    for path in ("native", "fp32ref"):
        out[f"{path}_shift"] = round(
            out[f"{path}_int8"]["margin_mean"] - out[f"{path}_ref"]["margin_mean"], 4)
    print(json.dumps(out, ensure_ascii=False, indent=1))

    d = pathlib.Path(args.out); d.mkdir(parents=True, exist_ok=True)
    (d / f"bisect_{'tf32' if args.tf32 else 'fp32acc'}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (d / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
