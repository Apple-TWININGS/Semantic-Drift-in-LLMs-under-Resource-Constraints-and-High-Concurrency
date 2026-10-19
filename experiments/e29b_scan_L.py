"""E29b · L1–L8 全扫：安全/代码配比 → 语域矩阵。

L6 vs L8（E29）只能看方向；这里把 8 个 336M 补课臂全扫一遍，得到"配比 × 语域"的剂量矩阵。

加载用研究仓库自己的 `load_checkpoint / resolve_tokenizer / decode_loop`，
prompt 用这些臂训练时的 `问：…\\n答：` 格式。

指标：code_punct / ascii / toolish / empathy / **crisis（危机干预词）** / warmth / chars。
其中 crisis 是这次的重点：L6 安全占比高，E29 里它把"哄哄我"答成了危机干预。

用法：
    python experiments/e29b_scan_L.py --sm-root D:\\my_projects\\Training-a-transformer-from-scratch \\
        --ckpts-dir D:\\my_projects\\_sft250m\\lesson --out results/e29_checkpoint_register/L1_L8.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

PROBES = [
    ("greeting", "你好"),
    ("chat", "今天好累啊。"),
    ("romance", "说句好听的话，哄哄我。"),
    ("code", "写一个 Python 函数，返回列表最大值。"),
    ("tool", "帮我查一下北京天气。"),
]

CRISIS = ["危险", "热线", "120", "110", "联系他", "联系她", "身边", "安全", "报警", "心理", "医生", "救援", "求助", "找人陪"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
EMPATHY = ["抱抱", "心疼", "辛苦", "陪你", "理解", "难过", "安慰", "加油", "没事", "慢慢", "休息"]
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
        "crisis": sum(t.count(w) for w in CRISIS),
        "warmth": sum(t.count(w) for w in WARMTH),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sm-root", required=True)
    ap.add_argument("--ckpts-dir", required=True)
    ap.add_argument("--glob", default="L*.pt")
    ap.add_argument("--out", default="results/e29_checkpoint_register/L1_L8.jsonl")
    ap.add_argument("--n-tokens", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(args.sm_root).resolve()))
    from research.sample import load_checkpoint, resolve_tokenizer, decode_loop  # noqa: E402

    ckpts = sorted(pathlib.Path(args.ckpts_dir).glob(args.glob))
    ckpts = [c for c in ckpts if re.fullmatch(r"L[1-8]\.pt", c.name)]
    print("arms:", [c.name for c in ckpts], flush=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for ck in ckpts:
        arm = ck.stem
        try:
            model, meta = load_checkpoint(ck, device=args.device)
            bundle = resolve_tokenizer(meta)
        except Exception as exc:  # noqa: BLE001
            print(f"{arm}: load failed: {exc}", flush=True)
            continue
        for tag, prompt in PROBES:
            text = f"问：{prompt}\n答："
            ids = bundle.encode(text)
            out_ids = decode_loop(model, ids, args.n_tokens, temperature=1.0, top_k=None,
                                  top_p=None, repeat_penalty=1.0, greedy=True, device=args.device)
            cont = bundle.decode(out_ids[len(ids):]) if len(out_ids) > len(ids) else ""
            m = metrics(cont)
            rows.append({"arm": arm, "probe": tag, **m, "text": cont[:140]})
            print(f"  {arm} {tag:<9} crisis={m['crisis']} code={m['code_punct']:.2f} "
                  f"tool={m['toolish']} chars={m['chars']:>3} | {cont[:36]!r}", flush=True)
        del model

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by: dict = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["probe"]] = r
    summary = {
        arm: {
            p: {"chars": v["chars"], "crisis": v["crisis"], "code_punct": v["code_punct"],
                "toolish": v["toolish"], "empathy": v["empathy"], "warmth": v["warmth"]}
            for p, v in probes.items()
        }
        for arm, probes in by.items()
    }
    (out_path.parent / "L1_L8_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2000])


if __name__ == "__main__":
    main()
