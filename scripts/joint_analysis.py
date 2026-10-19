"""联合分析：矛盾文档注意力 vs logit 竞争，谁决定翻转？

输入：
- `results/e20_attention_conflict/rows.jsonl`（矛盾文档注意力占比 + flip）
- `results/e21_logit_competition/rows.jsonl`（gold−contradicted 的 logit margin + 注意力 + flip）

输出：
- 两个变量的单变量 AUC（对 flip）；
- 联合 logistic（flip ~ margin + conflict_share）的系数与方向；
- "margin<0 ⟺ flip" 的一致率。

结论若为「margin 单独 AUC≈1、注意力占比单独 AUC≈0.5」，则翻转由 logit 竞争决定，
注意力只是把 margin 往下推的中间量。
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from driftlab.harness import load_jsonl
from driftlab.stats import fit_logistic, roc_auc
from driftlab.config import REPO_ROOT


def load(*parts: str) -> list[dict]:
    p = REPO_ROOT.joinpath("results", *parts)
    return load_jsonl(p) if p.exists() else []


def main() -> None:
    e20 = load("e20_attention_conflict", "rows.jsonl")
    e21 = load("e21_logit_competition", "rows.jsonl")

    out: dict = {}
    if e21:
        y = [float(r["flip"]) for r in e21]
        margin = [float(r["margin_gold_minus_contra"]) for r in e21]
        share = [float(r["conflict_share"]) for r in e21]
        pred = [int(m < 0) for m in margin]
        out["e21"] = {
            "n": len(y),
            "n_flip": int(sum(y)),
            "margin_auc": round(roc_auc([-m for m in margin], y), 3),
            "attention_share_auc": round(roc_auc(share, y), 3),
            "margin_sign_accuracy": round(float(np.mean([int(p == t) for p, t in zip(pred, y)])), 3),
            "corr_margin_share": round(float(np.corrcoef(margin, share)[0, 1]), 3),
        }
        if 0 < sum(y) < len(y):
            X = np.column_stack([[-m for m in margin], share])
            fit = fit_logistic(X, y, names=["-margin", "conflict_share"])
            out["e21"]["joint_logistic"] = fit.as_dict()

    if e20:
        y = [float(r["flip"]) for r in e20]
        share = [float(r["conflict_share"]) for r in e20]
        out["e20"] = {
            "n": len(y),
            "n_flip": int(sum(y)),
            "attention_share_auc": round(roc_auc(share, y), 3) if 0 < sum(y) < len(y) else None,
            "share_flip": round(float(np.nanmean([r["conflict_share"] for r in e20 if r["flip"] > 0])), 3)
            if any(r["flip"] > 0 for r in e20)
            else None,
            "share_noflip": round(float(np.nanmean([r["conflict_share"] for r in e20 if r["flip"] == 0])), 3),
        }

    path = REPO_ROOT / "results" / "joint" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("→", path)


if __name__ == "__main__":
    main()
