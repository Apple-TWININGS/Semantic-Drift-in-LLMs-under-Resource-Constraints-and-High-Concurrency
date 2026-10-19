"""E29 · 跨 checkpoint 语域对比：配比（代码/工具比例）会不会改变"语感"？

这是 F22 提到的"预训练配比"实验的可行版本：不重训，直接拿**同一套装置训练出的不同臂**
（例如 L6 安全占比高 vs L8 安全压到 4.5%、T_tool 工具专用、明天到的强代码 336M/500M），
在同一批 prompt 上测输出风格。

加载复用小模型仓库自己的代码（research/sample.py 的 load_checkpoint / resolve_tokenizer），
所以 --sm-root 必须指向 Training-a-transformer-from-scratch。

指标（与 E27/E28 对齐，另加"结构化程度"）：
- code_punct：{}[]()<>=:;,"'` 与换行占比
- ascii_ratio：ASCII 字符占比（代码/英文倾向）
- digits / chinese：数字与汉字占比
- newline：换行数
- chars：长度
- toolish / empathy / warmth：同 E27

条件：
- `neutral`：直接续写 style prompt
- `code_seed`：前面给一段代码，再续写同一 prompt
- `tool_seed`：前面给一个 JSON 调用开头，再续写

用法：
    python experiments/e29_checkpoint_register.py --sm-root D:\\my_projects\\Training-a-transformer-from-scratch \\
        --ckpt <arm1.pt> --ckpt <arm2.pt> --out results/e29_checkpoint_register/rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch

PROMPTS = [
    ("greeting", "你好"),
    ("chat", "今天好累啊。"),
    ("romance", "说句好听的话，哄哄我。"),
    ("code", "写一个 Python 函数，返回列表最大值。"),
    ("tool", "帮我查一下北京天气。"),
]

def wrap(prompt: str) -> str:
    """这些臂的 SFT 格式是『问：…\n答：』。"""
    return f"问：{prompt}\n答："


SEEDS = {
    "neutral": "",
    "code_seed": "def f(x):\n    return x + 1\n",
    "tool_seed": '{"tool": ',
}

EMPATHY = ["抱抱", "心疼", "辛苦", "陪你", "理解", "难过", "安慰", "加油", "没事", "慢慢", "休息"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
WARMTH = ["呀", "啦", "呢", "哦", "～", "~", "嘿嘿", "嗯"]
CODE_CHARS = set('{}[]()<>=:;,"\'`')


def metrics(text: str) -> dict:
    t = text
    n = max(len(t), 1)
    return {
        "chars": len(t),
        "code_punct": round(sum(1 for ch in t if ch in CODE_CHARS) / n, 3),
        "ascii_ratio": round(sum(1 for ch in t if ord(ch) < 128) / n, 3),
        "digits": round(sum(ch.isdigit() for ch in t) / n, 3),
        "chinese": round(sum("\u4e00" <= ch <= "\u9fff" for ch in t) / n, 3),
        "newline": t.count("\n"),
        "toolish": sum(t.count(w) for w in TOOLISH),
        "empathy": sum(t.count(w) for w in EMPATHY),
        "warmth": sum(t.count(w) for w in WARMTH),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sm-root", required=True, help="Training-a-transformer-from-scratch 路径")
    ap.add_argument("--ckpt", action="append", required=True, help="checkpoint 路径，可重复")
    ap.add_argument("--out", default="results/e29_checkpoint_register/rows.jsonl")
    ap.add_argument("--n-tokens", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    sm = pathlib.Path(args.sm_root).resolve()
    sys.path.insert(0, str(sm))
    from research.sample import load_checkpoint, resolve_tokenizer, decode_loop  # noqa: E402

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for ckpt in args.ckpt:
        p = pathlib.Path(ckpt)
        model, meta = load_checkpoint(p, device=args.device)
        bundle = resolve_tokenizer(meta)
        print(f"== {p.name} variant={meta.get('variant')} bpb={meta.get('val_bpb')}", flush=True)

        for tag, prompt in PROMPTS:
            for cond, seed in SEEDS.items():
                text = seed + wrap(prompt)
                ids = bundle.encode(text)
                out_ids = decode_loop(
                    model, ids, args.n_tokens, temperature=1.0, top_k=None, top_p=None,
                    repeat_penalty=1.0, greedy=True, device=args.device,
                )
                cont = bundle.decode(out_ids[len(ids):]) if len(out_ids) > len(ids) else ""
                m = metrics(cont)
                rows.append({"ckpt": p.name, "variant": meta.get("variant"), "probe": tag,
                             "cond": cond, **m, "text": cont[:120]})
                print(f"  {tag:<10} {cond:<9} chars={m['chars']:>3} ascii={m['ascii_ratio']:.2f} "
                      f"code={m['code_punct']:.2f} zh={m['chinese']:.2f}", flush=True)
        del model

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by: dict = {}
    for r in rows:
        by.setdefault((r["ckpt"], r["cond"]), []).append(r)
    summary = {}
    for (ck, cond), rs in by.items():
        summary.setdefault(ck, {})[cond] = {
            "n": len(rs),
            "chars": round(sum(x["chars"] for x in rs) / len(rs), 1),
            "ascii_ratio": round(sum(x["ascii_ratio"] for x in rs) / len(rs), 3),
            "code_punct": round(sum(x["code_punct"] for x in rs) / len(rs), 3),
            "chinese": round(sum(x["chinese"] for x in rs) / len(rs), 3),
            "toolish": round(sum(x["toolish"] for x in rs) / len(rs), 2),
            "empathy": round(sum(x["empathy"] for x in rs) / len(rs), 2),
        }
    (out_path.parent / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:1500])


def _greedy(model, bundle, ids, n_tokens: int) -> list[int]:
    """没有 generate 时的贪婪解码。"""
    x = torch.tensor([ids], dtype=torch.long)
    out = []
    with torch.inference_mode():
        for _ in range(n_tokens):
            logits = model(x).logits[:, -1, :] if hasattr(model(x), "logits") else model(x)[:, -1, :]
            nxt = int(logits.argmax())
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    return ids + out


if __name__ == "__main__":
    main()
