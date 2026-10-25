# -*- coding: utf-8 -*-
"""最终一致性检查：论文关键数字 vs results/。"""
from __future__ import annotations

import json
import pathlib
import statistics

R = pathlib.Path("results")
rows = []


def jl(p):
    return [json.loads(l) for l in (R / p).read_text(encoding="utf-8").splitlines() if l.strip()]


def js(p):
    return json.loads((R / p).read_text(encoding="utf-8"))


def claim(name, pv, cv, tol=0.01):
    if isinstance(pv, (int, float)) and isinstance(cv, (int, float)):
        ok = abs(pv - cv) <= tol * max(1.0, abs(cv))
    else:
        ok = str(pv) == str(cv)
    rows.append((name, pv, cv, ok))


# E7
e7 = {(c["config"]): c for c in js("e7_kv_mechanism/summary.json")["per_config"]}
claim("E7 K int4 DS", 0.663, round(e7["k_int4"]["ds_mean"], 3), 0.002)
claim("E7 V int4 DS", 0.304, round(e7["v_int4"]["ds_mean"], 3), 0.002)
claim("E7 前1/3层 DS", 0.585, round(e7["kv_int4_layers0_7"]["ds_mean"], 3), 0.002)
claim("E7 后1/3层 DS", 0.294, round(e7["kv_int4_layers16_23"]["ds_mean"], 3), 0.002)

# E8
e8 = js("e8_threshold/summary.json")
claim("E8 翻转数", 0, e8.get("n_flips"), 0.001)
claim("E8 干预数", 355, e8.get("n_rows"), 0.001)

# E10
e10 = js("e10_interference/summary.json")["by_type"]
ct = e10.get("contradictory") or {}
claim("E10 矛盾翻转率", 0.14, round(ct.get("flip_rate", -1), 3), 0.15)

# E13
m = js("flip_prediction/stats_table.json")["models"]
claim("E13 M1 OOF", 0.418, m["M1_margin"]["auc_oof"], 0.01)
claim("E13 M2 OOF", 0.773, m["M2_load"]["auc_oof"], 0.01)
claim("E13 M2 q", 0.002, m["M2_load"]["q_bh_fdr"], 0.05)

# E14
nstar = js("threshold_ci/summary.json")["families"]["retrieval"]
n_val = nstar.get("n_star")
if n_val is None and nstar.get("coef_conflict"):
    n_val = -nstar["intercept"] / nstar["coef_conflict"]
claim("E14 n*", 3.81, round(n_val, 2), 0.01)

# E21
e21 = js("e21_logit_competition/summary.json")
claim("E21 翻转", 4, e21["n_flip"], 0.001)
claim("E21 AUC", 1.0, e21["margin_auc"], 0.001)
claim("E21 r", -0.84, js("joint/summary.json")["e21"]["corr_margin_share"], 0.03)

# E23
c = js("e23_recovery/summary.json")["conditions"]
dmg, clean = c["damaged"]["margin_mean"], c["clean"]["margin_mean"]
idx = lambda k: (c[k]["margin_mean"] - dmg) / (clean - dmg)
claim("E23 道歉", 0.305, round(idx("apology"), 3), 0.03)
claim("E23 安慰", -0.018, round(idx("comfort"), 3), 0.3)
claim("E23 重置", 1.0, round(idx("fresh"), 3), 0.01)

# E28
for tag, f, pv in (("DeepSeek", "summary.json", 0.103), ("Kimi", "kimi/summary.json", 0.086),
                   ("GLM", "glm2/summary.json", 0.011), ("Grok", "grok/summary.json", 0.002),
                   ("Qwen", "qwen-plus/summary.json", 0.007)):
    d = js(f"e28_api_register/{f}")["by_cond"]
    claim(f"E28 {tag}", pv, round(d["switch_back"]["code_punct"], 3), 0.05)

# E39
for name, p, kint, mpv, fpv in (
        ("CPU fp32", "e39a_precision/summary.json", "qk_int8", 0.864, 0.500),
        ("CPU bf16", "e39d_cpu_bf16/summary.json", "qk_int8", 1.016, 0.417),
        ("A800", "e39c_gpu/summary.json", "bf16_qk_int8", 1.312, 0.417),
        ("Ascend", "e39b_ascend/summary.json", "bf16_qk_int8", 1.164, 0.458)):
    d = js(p)["by_mode"][kint]
    claim(f"E39 {name} margin", mpv, round(d["margin_mean"], 3), 0.01)
    claim(f"E39 {name} flip", fpv, round(d["flip_rate"], 3), 0.04)

# E42
r42 = jl("e42_eviction/rows.jsonl")
def mm(cond):
    s = [r for r in r42 if r["cond"] == cond]
    return round(sum(r["margin"] for r in s) / len(s), 2)
claim("E42 full", 1.74, mm("full"), 0.02)
claim("E42 删矛盾50", 4.40, mm("evict_contra_low_0.5"), 0.02)
claim("E42 删证据50", -4.85, mm("evict_evidence_low_0.5"), 0.02)

# E43
r43 = jl("e43_detect/rows.jsonl")
claim("E43 Top-1", 21, sum(r["top1_hit"] for r in r43), 0.001)
claim("E43 AUC", 0.944, round(statistics.mean(r["auc"] for r in r43 if r["auc"] is not None), 3), 0.01)

# E44
r44 = jl("e44_bench/sft5_60.jsonl")
claim("E44 通过", 11, sum(r["ok"] for r in r44), 0.001)
claim("E44 总数", 60, len(r44), 0.001)

# E45
r45 = jl("e45_sampling/deepseek.jsonl")
claim("E45 Top-1", 2, sum(r["top1_hit"] for r in r45), 0.001)
claim("E45 AUC", 0.719, round(statistics.mean(r["auc"] for r in r45 if r["auc"] is not None), 3), 0.01)


# E47a
e47 = js("e47_onset/summary.json")
claim("E47a onset", 4.0, e47["onset_mean"], 0.01)
claim("E47a window", 2.0, e47["warning_window_mean"], 0.01)
claim("E47a AUC", 0.966, e47["predictive_auc_d_to_d1"], 0.01)

# E48（七家 onset）
E48 = {"deepseek": 1.0, "grok": 2.0, "minimax": 3.0, "glm": 4.0, "hy3": 4.0, "qwen": 4.3, "kimi": None}
for name, want in E48.items():
    d = js(f"e48_api/{name}.summary.json")
    onsets = [v["onset"] for v in d.values() if v["onset"]]
    got = round(sum(onsets) / len(onsets), 1) if onsets else None
    claim(f"E48 {name} onset", want, got, 0.15)

# E49
e49 = js("e49_gpu/bisect_tf32.json")
claim("E49 native tf32", -0.271, e49["native_shift"], 0.02)
claim("E49 fp32ref tf32", -0.150, e49["fp32ref_shift"], 0.02)
e49c = js("e49_cpu/bisect_fp32acc.json")
claim("E49 cpu native", -0.560, e49c["native_shift"], 0.02)
claim("E49 cpu fp32ref", -0.343, e49c["fp32ref_shift"], 0.02)

# E50（0.5B/1.5B/1.8B）
for tag, want in (("0p5b_e39a", -0.271), ("0p5b_new30", -0.368),
                  ("1p5b_e39a", -0.135), ("1p5b_new30", -0.875),
                  ("1p8b_e39a", 0.015), ("1p8b_new30", 0.004),
                  ("3b_e39a", 0.107), ("3b_new30", 0.357),
                  ("7b_e39a", -3.062), ("7b_new30", -1.473),
                  ("14b_e39a", 0.549), ("14b_new30", 0.071)):
    d = js(f"e50_both/{tag}_summary.json")
    claim(f"E50 {tag} qk", want, d["by_mode"]["int8_qk"]["margin_shift"], 0.03)


# E51
e51 = js("e51_gpu/summary.json")
claim("E51 full acc", 0.75, e51["full"]["acc"], 0.01)
claim("E51 h2o_doc acc", 0.625, e51["h2o_doc"]["acc"], 0.01)
claim("E51 contra_drop acc", 1.0, e51["contra_drop"]["acc"], 0.01)
claim("E51 evidence_drop acc", 0.0, e51["evidence_drop"]["acc"], 0.01)


# E49c（配对后，全 24 题）
_d49 = json.loads(pathlib.Path("results/e49c/c128_fp32_exp2_none.json").read_text(encoding="utf-8"))
_cfg = {}
for _f in pathlib.Path("results/e49c").glob("c*.json"):
    _d = json.loads(_f.read_text(encoding="utf-8"))
    _cfg[_f.stem] = {r["id"]: r["margin"] for r in _d["rows"]}
_ids = sorted(set.intersection(*[set(v) for v in _cfg.values()]))
_mean = lambda tag: sum(_cfg[tag][i] for i in _ids) / len(_ids)
claim("E49c c128 fp32 exp2", -0.141, round(_mean("c128_fp32_exp2_int8") - _mean("c128_fp32_exp2_none"), 3), 0.05)
claim("E49c c1024 bf16 exp", -0.505, round(_mean("c1024_bf16_exp_int8") - _mean("c1024_bf16_exp_none"), 3), 0.05)

bad = 0
print(f"{'claim':<24} {'paper':>8} {'data':>9}  ok")
for name, pv, cv, ok in rows:
    if not ok:
        bad += 1
    print(f"{name:<24} {str(pv):>8} {str(cv):>9}  {'✅' if ok else '❌'}")
print(f"\n不一致 {bad}/{len(rows)}")
