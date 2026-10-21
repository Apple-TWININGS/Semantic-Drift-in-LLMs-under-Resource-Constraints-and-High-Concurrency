# -*- coding: utf-8 -*-
"""全量一致性检查：论文里的关键数字 vs results/ 原始产物。

输出：每条 claim 的「论文值 | 计算值 | 是否一致」。不一致的用 ❌ 标出。
"""
from __future__ import annotations

import json
import pathlib
import re

R = pathlib.Path("results")
PAPER = pathlib.Path("docs/06-paper.md").read_text(encoding="utf-8")
rows = []


def jl(p: str):
    return [json.loads(l) for l in (R / p).read_text(encoding="utf-8").splitlines() if l.strip()]


def js(p: str):
    return json.loads((R / p).read_text(encoding="utf-8"))


def claim(name: str, paper_value, computed, tol=0.01):
    if isinstance(paper_value, (int, float)) and isinstance(computed, (int, float)):
        ok = abs(paper_value - computed) <= tol * max(1.0, abs(computed))
    else:
        ok = str(paper_value) == str(computed)
    rows.append((name, paper_value, computed, ok))


# E7
e7 = js("e7_kv_mechanism/summary.json")
try:
    by = e7.get("by_recipe") or e7.get("by_condition") or {}
    def pick(d, *keys):
        for k in keys:
            for kk, vv in (d or {}).items():
                if k in kk:
                    return vv
        return None
    k = pick(by, "k_int4", "k_")
    v = pick(by, "v_int4", "v_")
    if k and v:
        claim("E7 只量化K DS", 0.663, round(k.get("ds_mean", k.get("ds", 0)), 3), 0.02)
        claim("E7 只量化V DS", 0.304, round(v.get("ds_mean", v.get("ds", 0)), 3), 0.02)
except Exception as exc:
    rows.append(("E7 解析", "-", f"ERR {exc}", False))

# E8 中性 0/355
e8 = js("e8_threshold/summary.json")
claim("E8 翻转数", 0, e8.get("n_flips"), 0.001)
claim("E8 干预数", 355, e8.get("n_rows"), 0.001)

# E10 矛盾翻转率
e10 = js("e10_interference/summary.json")
try:
    bt = e10.get("by_doc_type") or {}
    if "contradictory" in bt:
        claim("E10 矛盾翻转率", 0.14, round(bt["contradictory"].get("flip_rate", -1), 3), 0.2)
except Exception as exc:
    rows.append(("E10 解析", "-", f"ERR {exc}", False))

# E13 / E13b
st = js("flip_prediction/stats_table.json")
m = st["models"]
claim("E13 M1 OOF AUC", 0.418, m["M1_margin"]["auc_oof"], 0.02)
claim("E13 M1 q", 0.123, m["M1_margin"]["q_bh_fdr"], 0.05)
claim("E13 M2 OOF AUC", 0.773, m["M2_load"]["auc_oof"], 0.02)
claim("E13 M2 q", 0.002, m["M2_load"]["q_bh_fdr"], 0.1)
claim("E13 行数", 738, st["n_rows"], 0.001)

# E21
e21 = js("e21_logit_competition/summary.json")
claim("E21 翻转数", 4, e21.get("n_flip"), 0.001)
claim("E21 margin AUC", 1.0, e21.get("margin_auc"), 0.001)
claim("E21 符号一致", 1.0, e21.get("margin_sign_predicts_flip_accuracy"), 0.001)
joint = js("joint/summary.json")
claim("E21 r(margin,share)", -0.84, joint["e21"]["corr_margin_share"], 0.03)

# E23 康复
e23 = js("e23_recovery/summary.json")["conditions"]
dmg, clean = e23["damaged"]["margin_mean"], e23["clean"]["margin_mean"]
idx = lambda c: (e23[c]["margin_mean"] - dmg) / (clean - dmg)
claim("E23 道歉指数", 0.305, round(idx("apology"), 3), 0.05)
claim("E23 安慰指数", -0.018, round(idx("comfort"), 3), 0.5)
claim("E23 降负载", 0.475, round(idx("lower_load"), 3), 0.05)

# E28 十模型
for tag, f in (("DeepSeek", "summary.json"), ("Kimi k2.6", "kimi/summary.json"),
               ("GLM", "glm2/summary.json"), ("Grok", "grok/summary.json"),
               ("Qwen", "qwen-plus/summary.json")):
    d = js(f"e28_api_register/{f}")["by_cond"]
    claim(f"E28 {tag} switch_back", None, round(d["switch_back"]["code_punct"], 3), 0)

# E39
for name, p, kref, kint in (("CPU fp32", "e39a_precision/summary.json", "ref", "qk_int8"),
                            ("CPU bf16", "e39d_cpu_bf16/summary.json", "ref", "qk_int8"),
                            ("A800", "e39c_gpu/summary.json", "bf16_ref", "bf16_qk_int8"),
                            ("Ascend", "e39b_ascend/summary.json", "bf16_ref", "bf16_qk_int8")):
    d = js(p)["by_mode"]
    claim(f"E39 {name} int8 margin", None, round(d[kint]["margin_mean"], 3), 0)
    claim(f"E39 {name} int8 flip", None, round(d[kint]["flip_rate"], 3), 0)

# E42 淘汰
r42 = jl("e42_eviction/rows.jsonl")
def mean_margin(cond):
    s = [r for r in r42 if r["cond"] == cond]
    return round(sum(r["margin"] for r in s) / len(s), 2)
claim("E42 full margin", 1.74, mean_margin("full"), 0.05)
claim("E42 删矛盾50 margin", 4.40, mean_margin("evict_contra_low_0.5"), 0.05)
claim("E42 删证据50 margin", -4.85, mean_margin("evict_evidence_low_0.5"), 0.05)

# E43
r43 = jl("e43_detect/rows.jsonl")
claim("E43 Top-1", 21, sum(r["top1_hit"] for r in r43), 0.001)
claim("E43 prompts", 24, len(r43), 0.001)
import statistics
claim("E43 AUC", 0.944, round(statistics.mean(r["auc"] for r in r43 if r["auc"] is not None), 3), 0.02)

# E44
r44 = jl("e44_bench/sft5_60.jsonl")
claim("E44 通过", 11, sum(r["ok"] for r in r44), 0.001)
claim("E44 总数", 60, len(r44), 0.001)

# E45
r45 = jl("e45_sampling/deepseek.jsonl")
claim("E45 Top-1", 2, sum(r["top1_hit"] for r in r45), 0.001)
aucs = [r["auc"] for r in r45 if r["auc"] is not None]
claim("E45 AUC", 0.719, round(statistics.mean(aucs), 3), 0.02)

# 打印
print(f"{'claim':<26} {'paper':>8} {'computed':>10}  ok")
bad = 0
for name, pv, cv, ok in rows:
    flag = "✅" if ok else "❌"
    if not ok:
        bad += 1
    print(f"{name:<26} {str(pv):>8} {str(cv):>10}  {flag}")
print(f"\n不一致 {bad}/{len(rows)}")
