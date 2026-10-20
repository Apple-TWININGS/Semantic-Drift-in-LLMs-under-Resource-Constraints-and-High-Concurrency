"""E13b · 翻转预测的统计报告（留出 AUC + Brier + 任务级 bootstrap 95% CI + BH-FDR）。

复用 E13 的合并数据（E7/E9/E10 行），但不只报均值：对每个模型给出

- 按任务 5 折的留出 AUC / Brier（逐折值 + 均值±std）；
- 把各折留出预测拼成 OOF，按**任务**做 1000 次 bootstrap → AUC 的 95% CI；
- AUC>0.5 的 bootstrap p 值，并在四个模型间做 Benjamini–Hochberg FDR。

输出 `results/flip_prediction/stats_table.json` 与 markdown 片段（可直接贴论文 §5.6）。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from common import results_path, say

from driftlab.harness import load_jsonl
from driftlab.stats import bh_adjust, fit_logistic, roc_auc

K = 5
SEED = 7
N_BOOT = 1000


def load_rows() -> list[dict]:
    rows = []
    for sub in ("e7_kv_mechanism", "e9_interaction", "e10_interference"):
        p = results_path(sub, "rows.jsonl")
        if p.exists():
            rows.extend(load_jsonl(p))
    return [r for r in rows if np.isfinite(r.get("margin_ref", np.nan))]


def features(rows: list[dict], kind: str) -> tuple[np.ndarray, list[str]]:
    if kind == "const":
        return np.zeros((len(rows), 0)), []
    if kind == "margin":
        return np.column_stack([[r["margin_ref"] for r in rows]]), ["margin_ref"]
    if kind == "load":
        return np.column_stack([
            [float(r.get("kv_err_norm", 0.0)) for r in rows],
            [float(r.get("n_conflict", 0) or 0) for r in rows],
        ]), ["kv_err_norm", "n_conflict"]
    if kind == "full":
        return np.column_stack([
            [r["margin_ref"] for r in rows],
            [float(r.get("kv_err_norm", 0.0)) for r in rows],
            [float(r.get("n_conflict", 0) or 0) for r in rows],
            [float(r.get("dose", 0.0)) for r in rows],
        ]), ["margin_ref", "kv_err_norm", "n_conflict", "dose"]
    raise ValueError(kind)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def predict(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return sigmoid(coef[0] + X @ coef[1:])


def grouped_folds(tasks: list[str], k: int = K, seed: int = SEED) -> list[np.ndarray]:
    uniq = sorted(set(tasks))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    chunks = np.array_split(np.array(uniq, dtype=object), k)
    return [np.isin(np.array(tasks, dtype=object), c) for c in chunks]


def main() -> None:
    rows = load_rows()
    y = np.array([float(r["flip"]) for r in rows])
    tasks = [r["task"] for r in rows]
    say(f"rows={len(rows)} flip_rate={y.mean():.3f} tasks={len(set(tasks))}")

    folds = grouped_folds(tasks)
    models = (("M0_const", "const"), ("M1_margin", "margin"),
              ("M2_load", "load"), ("M3_full", "full"))
    out: dict = {"n_rows": int(len(rows)), "flip_rate": round(float(y.mean()), 3),
                 "k_folds": K, "n_boot": N_BOOT, "models": {}}

    for name, kind in models:
        X, names = features(rows, kind)
        fold_auc, fold_brier, oof = [], [], np.full(len(rows), np.nan)
        for te in folds:
            tr = ~te
            if len(X) and X.shape[1] > 0:
                fit = fit_logistic(X[tr], y[tr], names=names)
                coef = np.array(fit.coef)
            else:  # 常数模型
                p = np.full(tr.sum(), y[tr].mean())
                coef = np.array([np.log(p.mean() / max(1e-9, 1 - p.mean()))])
            p = predict(coef, X[te])
            oof[te] = p
            fold_auc.append(roc_auc(p, y[te]))
            fold_brier.append(float(np.mean((p - y[te]) ** 2)))

        # 任务级 bootstrap（对 OOF 预测重采样任务）
        task_arr = np.array(tasks, dtype=object)
        uniq = np.array(sorted(set(tasks)), dtype=object)
        idx_by_task = {t: np.where(task_arr == t)[0] for t in uniq}
        rng = np.random.RandomState(SEED)
        boots = []
        for _ in range(N_BOOT):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            sel = np.concatenate([idx_by_task[t] for t in pick])
            if y[sel].min() == y[sel].max():
                continue
            boots.append(roc_auc(oof[sel], y[sel]))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p_two = 2 * min((boots <= 0.5).mean(), (boots >= 0.5).mean())
        p_two = float(min(1.0, max(p_two, 1.0 / N_BOOT)))
        out["models"][name] = {
            "features": names,
            "fold_auc": [round(float(a), 4) for a in fold_auc],
            "auc_folds_mean": round(float(np.mean(fold_auc)), 4),
            "auc_folds_std": round(float(np.std(fold_auc, ddof=1)), 4),
            "brier_folds_mean": round(float(np.mean(fold_brier)), 4),
            "auc_oof": round(float(roc_auc(oof, y)), 4),
            "auc_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_vs_chance": round(p_two, 4),
        }
        say(f"{name:<11} AUC(folds)={np.mean(fold_auc):.3f}±{np.std(fold_auc, ddof=1):.3f} "
            f"OOF={out['models'][name]['auc_oof']:.3f} CI={lo:.3f}–{hi:.3f} p={p_two:.4f}")

    ps = [out["models"][n]["p_vs_chance"] for n, _ in models]
    qs = bh_adjust(ps)
    for (n, _), q in zip(models, qs):
        out["models"][n]["q_bh_fdr"] = round(float(q), 4)
    say("BH-FDR: " + ", ".join(f"{n}={out['models'][n]['q_bh_fdr']:.4f}" for n, _ in models))

    path = results_path("flip_prediction", "stats_table.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    say("→ " + str(path))


if __name__ == "__main__":
    main()
