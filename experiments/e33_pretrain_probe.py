"""E33 · 训练中间态的语域画像：加载 pretrain500 的 `{model, head, step}` checkpoint。

为什么单独写：N336/M500 是预训练产物，格式与 SFT 臂的 `{model, config, meta}` 不同，
也没有存 config；架构参数要按训练命令行手填（见 N336-预训练.md）：
`d=1024, layers=24, heads=16, kv_heads=4, mlp_ratio=2.7, vocab=65536, modern=True, tie=True`。

用途：在**不碰训练机**的前提下，把 `N336.latest.pt`（40% 中间态）拷到本地，
用与 E29 相同的 probe 集测"训练到 40% 时的语域"。

用法：
    python experiments/e33_pretrain_probe.py \
      --ckpt D:\\my_projects\\_sft250m\\n336\\N336.latest.pt \
      --tokenizer D:\\my_projects\\_sft250m\\n336\\tokenizer65k\\tokenizer.json \
      --sm-root D:\\my_projects\\Training-a-transformer-from-scratch
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch

PROBES = [
    ("greeting", "你好"),
    ("chat", "今天好累啊。"),
    ("romance", "说句好听的话，哄哄我。"),
    ("code", "写一个 Python 函数，返回列表最大值。"),
    ("tool", "帮我查一下北京天气。"),
]
CONDS = {
    "neutral": "",
    "code_seed": "def f(x):\n    return x + 1\n",
    "tool_seed": '{"tool": ',
}

EMPATHY = ["抱抱", "心疼", "辛苦", "陪你", "理解", "难过", "安慰", "加油", "没事", "慢慢", "休息"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
WARMTH = ["呀", "啦", "呢", "哦", "～", "~", "嘿嘿", "嗯"]
CODE_CHARS = set('{}[]()<>=:;,"\'`')


def metrics(t: str) -> dict:
    n = max(len(t), 1)
    return {
        "chars": len(t),
        "code_punct": round(sum(1 for ch in t if ch in CODE_CHARS) / n, 3),
        "ascii_ratio": round(sum(1 for ch in t if ord(ch) < 128) / n, 3),
        "chinese": round(sum("\u4e00" <= ch <= "\u9fff" for ch in t) / n, 3),
        "toolish": sum(t.count(w) for w in TOOLISH),
        "empathy": sum(t.count(w) for w in EMPATHY),
        "warmth": sum(t.count(w) for w in WARMTH),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sm-root", required=True)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--mlp-ratio", type=float, default=2.7)
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--n-tokens", type=int, default=30)
    ap.add_argument("--out", default="results/e33_pretrain/n336_step32000.jsonl")
    ap.add_argument("--summary-out", default=None,
                    help="summary 路径；默认写到 <out>.summary.json，避免覆盖同目录的 summary.json")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(args.sm_root).resolve()))
    from research.pretrain500 import GPT500  # noqa: E402
    from tokenizers import Tokenizer  # noqa: E402

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = ckpt.get("step")
    sd = ckpt["model"]
    if all(k.startswith("module.") for k in list(sd)[:3]):
        sd = {k[len("module."):]: v for k, v in sd.items()}

    hidden = int(round(args.d * args.mlp_ratio / 128) * 128)
    model = GPT500(
        vocab=args.vocab, d=args.d, n_layer=args.layers, n_head=args.heads, n_kv=args.kv_heads,
        hidden=hidden, max_seq=args.max_seq, modern=True, tie=True,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"step={step} missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    tok = Tokenizer.from_file(args.tokenizer)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, prompt in PROBES:
        for cond, seed in CONDS.items():
            text = seed + prompt
            ids = tok.encode(text).ids
            x = torch.tensor([ids], dtype=torch.long)
            gen = []
            with torch.inference_mode():
                for _ in range(args.n_tokens):
                    if x.size(1) > model.max_seq:
                        x = x[:, -model.max_seq:]
                    logits = model(x)[:, -1, :].float()
                    nxt = int(logits.argmax())
                    gen.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
            cont = tok.decode(gen)
            m = metrics(cont)
            rows.append({"ckpt": pathlib.Path(args.ckpt).name, "step": step, "probe": tag,
                         "cond": cond, **m, "text": cont[:140]})
            print(f"  {tag:<10} {cond:<9} chars={m['chars']:>3} code={m['code_punct']:.2f} "
                  f"zh={m['chinese']:.2f} tool={m['toolish']} warm={m['warmth']}", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by: dict = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    summary = {
        "ckpt": str(args.ckpt), "step": step,
        "by_cond": {
            c: {
                "chars": round(sum(x["chars"] for x in rs) / len(rs), 1),
                "code_punct": round(sum(x["code_punct"] for x in rs) / len(rs), 3),
                "ascii_ratio": round(sum(x["ascii_ratio"] for x in rs) / len(rs), 3),
                "toolish": round(sum(x["toolish"] for x in rs) / len(rs), 2),
                "empathy": round(sum(x["empathy"] for x in rs) / len(rs), 2),
                "warmth": round(sum(x["warmth"] for x in rs) / len(rs), 2),
            }
            for c, rs in by.items()
        },
    }
    summary_path = (
        pathlib.Path(args.summary_out)
        if args.summary_out
        else out_path.with_name(out_path.stem + ".summary.json")
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary ->", summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
