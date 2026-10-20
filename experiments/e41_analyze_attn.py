"""E41 分析 · 用 dump 的 q/k/v 重算注意力，比较 int8 扰动在两个平台上的传播。

对每个 prompt / 层：
- 参考注意力：P = softmax(q kᵀ/√d + causal & padding mask)，fp32 计算；
- int8 扰动：q,k 按 per-tensor int8 量化后重算 P8；
- 读数：JSD(P, P8)（每个真实 query 位置）、输出相对误差 ||P·v − P8·v|| / ||P·v||。

若 A800 的 JSD / 输出误差显著更小，说明差异来自"这些具体 q/k 值对扰动的敏感度"；
若相近，则差异在 lm_head/logits 的 bf16 舍入。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e41_qkv"


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m), -1) + 0.5 * np.sum(q * np.log(q / m), -1)


def int8(x: np.ndarray) -> np.ndarray:
    amax = np.abs(x).max()
    scale = max(amax, 1e-8) / 127.0
    return np.clip(np.round(x / scale), -127, 127) * scale


def analyze(path: pathlib.Path) -> dict:
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    lengths, T_max = meta["lengths"], meta["T_max"]
    layers = sorted(int(k.split("_l")[1]) for k in d.files if k.startswith("q_l"))

    jsds, outs = [], []
    for pi in range(meta["n_prompts"]):
        L = lengths[pi]
        for layer in layers:
            q = d[f"q_l{layer}"][pi][:, :L]          # [heads, L, d]
            k = d[f"k_l{layer}"][pi][:, :L]
            v = d[f"v_l{layer}"][pi][:, :L]
            g = q.shape[0] // k.shape[0]
            k = np.repeat(k, g, axis=0)
            v = np.repeat(v, g, axis=0)

            scale = 1.0 / np.sqrt(q.shape[-1])
            scores = np.einsum("hld,hkd->hlk", q, k) * scale
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            scores = np.where(mask[None], -1e9, scores)
            p = softmax(scores)
            p8 = softmax(np.einsum("hld,hkd->hlk", int8(q), int8(k)) * scale *
                         1.0 + np.where(mask[None], -1e9, 0.0))
            jsds.append(float(jsd(p, p8).mean()))
            o = np.einsum("hlk,hkd->hld", p, v)
            o8 = np.einsum("hlk,hkd->hld", p8, v)
            outs.append(float(np.linalg.norm(o - o8) / max(np.linalg.norm(o), 1e-8)))
    return {
        "file": path.name,
        "dtype": meta["dtype"],
        "n_layers": len(layers),
        "attn_jsd_mean": round(float(np.mean(jsds)), 6),
        "attn_jsd_p90": round(float(np.percentile(jsds, 90)), 6),
        "out_rel_err_mean": round(float(np.mean(outs)), 6),
        "out_rel_err_p90": round(float(np.percentile(outs, 90)), 6),
    }


def main() -> None:
    res = [analyze(OUT / "cpu.npz"), analyze(OUT / "a800.npz")]
    (OUT / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in res:
        print(f"{r['file']:<10} dtype={r['dtype']:<5} JSD={r['attn_jsd_mean']:.5f} "
              f"(p90 {r['attn_jsd_p90']:.5f})  输出相对误差={r['out_rel_err_mean']:.5f} "
              f"(p90 {r['out_rel_err_p90']:.5f})")


if __name__ == "__main__":
    main()
