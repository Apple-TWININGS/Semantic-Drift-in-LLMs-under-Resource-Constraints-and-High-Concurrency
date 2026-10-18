# -*- coding: utf-8 -*-
import pathlib

# run_all2 注册
p = pathlib.Path('experiments/run_all2.py'); t = p.read_text(encoding='utf-8')
t = t.replace('import e15_multiturn', 'import e15_multiturn\nimport e16_history_policy\nimport e17_realquant')
t = t.replace('    "e15": ("E15 多轮自我污染", e15_multiturn.main),', '    "e15": ("E15 多轮自我污染", e15_multiturn.main),\n    "e16": ("E16 历史保留策略", e16_history_policy.main),\n    "e17": ("E17 真实 INT8 vs fake-quant", e17_realquant.main),')
p.write_text(t, encoding='utf-8')

# summarize 增加 E16/E17
p = pathlib.Path('scripts/summarize_results.py'); t = p.read_text(encoding='utf-8')
anchor = '    cm = jload("crossmodel", "summary.json")'
add = '''    e16 = jload("e16_history_policy", "summary.json")
    if e16.get("by_policy"):
        parts.append("\\n## E16 多轮历史保留策略\\n")
        parts.append(
            table(
                ["策略", "n", "首 token 正确率", "JSD", "margin"],
                [
                    [p, str(v["n"]), fmt(v["acc"], 2), fmt(v["jsd_mean"], 4), fmt(v["margin_mean"], 2)]
                    for p, v in e16["by_policy"].items()
                ],
            )
        )

    e17 = jload("e17_realquant", "summary.json")
    if e17.get("by_cond"):
        parts.append("\\n## E17 真实 INT8 kernel vs fake-quant\\n")
        parts.append(
            table(
                ["条件", "n", "DS 均值", "候选内 DS", "翻转率", "准确率", "单次前向(s)"],
                [
                    [c, str(v["n"]), fmt(v["jsd_mean"], 5), fmt(v["jsd_cand_mean"], 5),
                     fmt(v["flip_rate"], 2), fmt(v["correct_rate"], 2), fmt(v["seconds_mean"], 3)]
                    for c, v in e17["by_cond"].items()
                ],
            )
        )
        verdict = e17.get("verdict") or {}
        if verdict:
            parts.append(f"\\n> 同量级判定：{'是' if verdict.get('same_order') else '否'}。{verdict.get('note','')}")

    cm = jload("crossmodel", "summary.json")'''
assert anchor in t
t = t.replace(anchor, add, 1)
p.write_text(t, encoding='utf-8')
print("registered")
