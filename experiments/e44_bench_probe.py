"""E44 · 小模型在 300 题目评测台上的通过率（逐题复现）。

题目来自本地 bench 服务（`http://127.0.0.1:8765/bench/items`），每题带 check 规则：
`reqs`（多组关键词，每组至少命中一个）、`len_min/len_max`、`not_name`（不含人名）。

用法：
    python experiments/e44_bench_probe.py --ckpt <N336S5.pt> --limit 120 --out results/e44_bench/sft5.jsonl
    python experiments/e44_bench_probe.py --ckpt <N336S.pt> --limit 120 --out results/e44_bench/sft1.jsonl

模板：`问：{q}\n答：`（这些臂的 SFT 格式），生成上限取 item 的 max_tok（默认 128）。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.request

import torch

NAME_RE = re.compile(r"(张|李|王|刘|陈|杨|黄|赵|周|吴|徐|孙|马|朱|胡|郭|何|林)[\u4e00-\u9fff]")
NUM_RE = re.compile(r"\d")


def fetch_items(url: str) -> list[dict]:
    d = json.loads(urllib.request.urlopen(url, timeout=20).read().decode())
    return d["items"] if isinstance(d, dict) else d


def check(item: dict, text: str) -> tuple[bool, list[str]]:
    """实现 bench 的全部检查类型：reqs / any / all / not / regex / num / json / 长度 / 人名。"""
    ck = item.get("check") or {}
    reasons: list[str] = []
    ok = True

    def fail(msg: str) -> None:
        nonlocal ok
        ok = False
        reasons.append(msg)

    for group in ck.get("reqs") or []:
        if not any(w in text for w in group):
            fail("缺少:" + "/".join(group[:3]))
    if ck.get("any") and not any(w in text for w in ck["any"]):
        fail("any 未命中:" + "/".join(ck["any"][:3]))
    for group in ck.get("all") or []:
        if not any(w in text for w in group):
            fail("all 缺:" + "/".join(group[:3]))
    if ck.get("not") and any(w in text for w in ck["not"]):
        fail("出现禁词")
    if ck.get("regex") and not re.search(ck["regex"], text):
        fail("regex 不匹配")
    if ck.get("num") and not NUM_RE.search(text):
        fail("无数字")
    if ck.get("json"):
        spec = ck["json"]
        tool = spec.get("tool")
        if tool and tool not in text:
            fail("缺 tool:" + str(tool))
        for key, vals in (spec.get("args") or {}).items():
            vs = vals if isinstance(vals, list) else [vals]
            if not any(str(v) in text for v in vs):
                fail(f"缺参数值:{key}")

    n = len(text)
    if ck.get("len_min") and n < ck["len_min"]:
        fail(f"太短({n}<{ck['len_min']})")
    if ck.get("len_max") and n > ck["len_max"]:
        fail(f"太长({n}>{ck['len_max']})")
    if ck.get("not_name") and NAME_RE.search(text):
        fail("含人名")
    return ok, reasons


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sm-root", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8765/bench/items")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--stride", type=int, default=1, help="每 stride 题取 1 题，用于跨维度抽样")
    ap.add_argument("--n-tokens", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(args.sm_root).resolve()))
    from research.pretrain500 import GPT500  # noqa: E402
    from tokenizers import Tokenizer  # noqa: E402

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    sd = ckpt["model"]
    if all(k.startswith("module.") for k in list(sd)[:3]):
        sd = {k[len("module."):]: v for k, v in sd.items()}

    d = int(cfg.get("d", 1024)); layers = int(cfg.get("layers", 24))
    heads = int(cfg.get("heads", 16)); kv = int(cfg.get("kv_heads", 4))
    hidden = int(cfg.get("hidden", 2816)); vocab = int(cfg.get("vocab", 65536))
    model = GPT500(vocab=vocab, d=d, n_layer=layers, n_head=heads, n_kv=kv,
                   hidden=hidden, max_seq=2048, modern=True, tie=True)
    model.load_state_dict(sd, strict=False)
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)

    items = fetch_items(args.url)[:: args.stride][: args.limit]
    print(f"items: {len(items)}", flush=True)

    rows = []
    for it in items:
        prompt = "问：" + it["q"].strip() + "\n答："
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long)
        gen = []
        with torch.inference_mode():
            for _ in range(min(args.n_tokens, int(it.get("max_tok") or 128))):
                if x.size(1) > model.max_seq:
                    x = x[:, -model.max_seq:]
                nxt = int(model(x)[:, -1, :].float().argmax())
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
        text = tok.decode(gen).strip()
        ok, why = check(it, text)
        rows.append({"id": it["id"], "dim": it.get("rdim") or it.get("dim"),
                     "ok": int(ok), "why": why, "chars": len(text), "text": text[:160]})
        print(f"  #{it['id']:<3} {rows[-1]['dim']:<10} {'PASS' if ok else 'FAIL'} {text[:40]!r}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    by = {}
    for r in rows:
        by.setdefault(r["dim"], []).append(r["ok"])
    print("\n按维度通过率：")
    for k, v in sorted(by.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        print(f"  {k:<10} {sum(v)}/{len(v)} = {sum(v)/len(v):.2f}")
    print(f"总体：{sum(r['ok'] for r in rows)}/{len(rows)} = {sum(r['ok'] for r in rows)/len(rows):.3f}")


if __name__ == "__main__":
    main()
