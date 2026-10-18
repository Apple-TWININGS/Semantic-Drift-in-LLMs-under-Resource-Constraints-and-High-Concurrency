# -*- coding: utf-8 -*-
import pathlib
p = pathlib.Path('README.md'); t = p.read_text(encoding='utf-8')
start = t.index('### 8. Multi-turn self-contamination')
end = t.index('### Caveat we take seriously')
new = '''### 8. Multi-turn self-contamination: low-frequency but irreversible (E15)

With the evidence kept in every round (the first version dropped it and produced a fake
"0.83→0.17 collapse" — corrected here), feeding back the model's own 12-token continuation gives:

| round | first-token acc | JSD vs clean |
|---|---|---|
| 0 | 0.83 | 0.00 |
| 1 | **0.67** | 0.047 |
| 2–3 | 0.67 | 0.047 |

One task in six flips and **never recovers** (2/2 wrong answers stay wrong). The control
(assistant slot = gold answer) keeps 0.83. So self-contamination is not catastrophic — it is a
low-rate, irreversible answer drift, which is harder to notice than a crash.

### 9. History policy: correct answers are safe, wrong answers override evidence (E16)

| policy | acc | JSD |
|---|---|---|
| no history (re-ask) | 0.88 | 0.000 |
| full 12-token generation | 0.88 | 0.045 |
| answer only | 0.88 | 0.044 |
| structured `答案：<X>` | 0.75 | 0.051 |
| **wrong answer (poison)** | **0.25** | 0.304 |

Keeping a *correct* answer in history is safe regardless of format; keeping a *wrong* one
overrides the retrieved evidence and flips the margin negative. Engineering rule: only feed back
validated structured answers, never raw generations or unverified answers.

### 10. Validity check: real INT8 kernels vs fake-quant (E17)

`torch.ao.quantization.quantize_dynamic` (169 real INT8 linears) vs our fake all-linear int8:

| condition | DS | cand JSD | flip | acc | forward |
|---|---|---|---|---|---|
| fake int8 | 0.632 | 0.218 | 0.625 | 0.25 | 0.78 s |
| real int8 | 0.674 | 0.235 | 0.375 | 0.50 | 0.50 s |

DS agrees within 1.07×, but fake-quant **overstates flips and understates accuracy**. So
distribution-drift conclusions transfer to real INT8 deployment; flip-rate conclusions do not,
and performance claims require real kernels.

''' + t[end:]
t = t[:start] + new + t[end:]
p.write_text(t, encoding='utf-8')
print("README rewritten")

# docs/07 与 08 追加两行
p = pathlib.Path('docs/07-plan.md'); t = p.read_text(encoding='utf-8')
t = t.replace("| **E15** | 多轮自我污染 | `results/e15_multiturn/`，图 `fig14_multiturn.png` | ✅（0.83→0.17，gold 对照 1.00） |",
"| **E15** | 多轮自我污染（修正版：每轮带证据） | `results/e15_multiturn/`，图 `fig14_multiturn.png` | ✅（0.83→0.67，JSD 0.047，翻转粘住） |\n| **E16** | 历史保留策略 | `results/e16_history_policy/` | ✅（错答 0.88→0.25） |\n| **E17** | 真实 INT8 vs fake-quant | `results/e17_realquant/` | ✅（DS 同量级，翻转率高估） |")
p.write_text(t, encoding='utf-8')

p = pathlib.Path('docs/08-artifacts.md'); t = p.read_text(encoding='utf-8')
t = t.replace("| E15 | 多轮自我污染（含 gold 对照） | `results/e15_multiturn/` | `python experiments/e15_multiturn.py` | ~2min |",
"| E15 | 多轮自我污染（含 gold 对照，每轮带证据） | `results/e15_multiturn/` | `python experiments/e15_multiturn.py` | ~4min |\n| E16 | 历史保留策略对照 | `results/e16_history_policy/` | `python experiments/e16_history_policy.py` | ~3min |\n| E17 | 真实 INT8 kernel vs fake-quant | `results/e17_realquant/` | `python experiments/e17_realquant.py` | ~4min |")
p.write_text(t, encoding='utf-8')
print("07/08 patched")
