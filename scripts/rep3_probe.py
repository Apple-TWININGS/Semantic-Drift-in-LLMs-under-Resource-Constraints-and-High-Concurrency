"""rep-3 复读检测：给预训练/微调 checkpoint 做一次"说话是否利索"的体检。

指标：
- rep3_max：任意 3-gram 在生成文本里出现的最大次数（≥5 基本就是复读）；
- distinct3：不同 3-gram / 总 3-gram 的比例（越低越重复）；
- 输出样例，便于肉眼确认。

支持两种格式：
1) 预训练 {model, head, step, done}（arch 从权重形状推断，heads=16）；
2) {model, head, meta.arch_cfg}。

用法：
    python scripts/rep3_probe.py --ckpt ...\\M500L.latest.pt --tokenizer ...\\tokenizer.json
    python scripts/rep3_probe.py --ckpt ...\\N336.latest.pt --tokenizer ...\\tokenizer.json --json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

PROMPTS = ["问：你好\n答：", "问：今天好累啊。\n答：", "问：说句好听的话，哄哄我。\n答：",
           "问：写一个 Python 函数，返回列表最大值。\n答：", "问：帮我查一下北京天气。\n答："]


def load(ckpt: pathlib.Path, tokenizer: pathlib.Path, sm_root: pathlib.Path | None):
    from tokenizers import Tokenizer

    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = obj["model"]
    if all(k.startswith("module.") for k in list(sd)[:3]):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    cfg = (obj.get("meta") or {}).get("arch_cfg") or {}

    d = int(cfg.get("d") or sd["tok_emb.weight"].shape[1])
    layers = int(cfg.get("layers") or max(int(n.split(".")[1]) for n in sd if n.startswith("blocks.")) + 1)
    hidden = int(cfg.get("hidden") or [v.shape[0] for k, v in sd.items() if "mlp" in k and k.endswith("weight")][0])
    vocab = int(cfg.get("vocab") or sd["tok_emb.weight"].shape[0])
    kv_dim = int(sd[[n for n in sd if "attn.wk" in n][0]].shape[0])
    heads = int(cfg.get("heads") or 16)
    head_dim = d // heads
    kv_heads = int(cfg.get("kv_heads") or max(1, kv_dim // head_dim))

    src = str(sm_root) if sm_root else str(pathlib.Path(__file__).resolve().parents[2] / "Training-a-transformer-from-scratch")
    sys.path.insert(0, src)
    from research.pretrain500 import GPT500

    model = GPT500(vocab=vocab, d=d, n_layer=layers, n_head=heads, n_kv=kv_heads,
                   hidden=hidden, max_seq=2048, modern=True, tie=True)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, Tokenizer.from_file(str(tokenizer)), {"d": d, "layers": layers, "heads": heads,
                                                        "kv_heads": kv_heads, "hidden": hidden}


def stats(text: str) -> dict:
    grams = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
    if not grams:
        return {"rep3_max": 0, "distinct3": 1.0, "chars": len(text)}
    c = Counter(grams)
    return {"rep3_max": max(c.values()), "distinct3": round(len(c) / len(grams), 3), "chars": len(text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sm-root", default=None)
    ap.add_argument("--n-tokens", type=int, default=40)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    model, tok, arch = load(pathlib.Path(args.ckpt), pathlib.Path(args.tokenizer),
                            pathlib.Path(args.sm_root) if args.sm_root else None)
    rows = []
    for prompt in PROMPTS:
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long)
        gen = []
        with torch.inference_mode():
            for _ in range(args.n_tokens):
                if x.size(1) > 2048:
                    x = x[:, -2048:]
                nxt = int(model(x)[:, -1, :].float().argmax())
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
        text = tok.decode(gen)
        rows.append({"prompt": prompt.replace("\n", ""), "text": text, **stats(text)})

    out = {"ckpt": args.ckpt, "arch": arch, "worst_rep3": max(r["rep3_max"] for r in rows),
           "mean_distinct3": round(sum(r["distinct3"] for r in rows) / len(rows), 3),
           "degenerate": max(r["rep3_max"] for r in rows) >= 5, "rows": rows}
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"{pathlib.Path(args.ckpt).name}  arch={arch}")
        print(f"worst rep3 = {out['worst_rep3']}  mean distinct3 = {out['mean_distinct3']}  "
              f"degenerate = {out['degenerate']}")
        for r in rows:
            print(f"  rep3={r['rep3_max']:>2} d3={r['distinct3']:.2f} | {r['text'][:52]!r}")


if __name__ == "__main__":
    main()
