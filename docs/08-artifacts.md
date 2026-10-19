# 产物清单：每个结果的来源与重算方式

> 原则：`results/*/rows.jsonl` 是唯一真相；`summary.json` 是它的投影；
> `figures/*.png` 由 `experiments/report.py` / `report2.py` 从 JSON 重绘。
> 任何一张图、任何一个表都能在不加载模型的情况下重算。

| 实验 | 问题 | 产物 | 重算命令 | 预估耗时（CPU） |
|---|---|---|---|---|
| E1 | 数值精度：FP16/BF16/FP8/INT4 各自漂多少 | `results/e1_quant/` | `python experiments/run_all.py --only e1` | ~20s |
| E2 | 上下文淹没：噪声剂量 → 注意力质量 → 漂移 | `results/e2_context/` | `run_all.py --only e2` | ~60s |
| E3 | 重复追问与重复惩罚 | `results/e3_repetition/` | `run_all.py --only e3` | ~50s |
| E4 | 提示词冲突：分布被劈开 | `results/e4_conflict/` | `run_all.py --only e4` | ~7s |
| E5 | 注意力熵定律 H = a + b·ln n | `results/e5_length/` | `run_all.py --only e5` | ~45s |
| E6 | 三项可加公式拟合（已证伪） | `results/fit.json` | `run_all.py --only e6` | ~1s |
| E7 | KV 量化机制：K vs V、粒度、层、误差结构 | `results/e7_kv_mechanism/` | `run_all2.py --only e7` | ~70s |
| E8 | 中性噪声的剂量-反应（负面结果） | `results/e8_threshold/` | `run_all2.py --only e8`（或 `DRIFTLAB_ANALYZE_ONLY=1` 只重算） | ~20min / 1s |
| E9 | 交互效应：KV 精度 × 噪声剂量 | `results/e9_interaction/` | `run_all2.py --only e9` | ~4min |
| E10 | 四类干扰 + 矛盾剂量-反应 | `results/e10_interference/` | `run_all2.py --only e10` | ~5min |
| E11 | 部署层：batch / KV cache / 生成 | `results/e11_deployment/` | `run_all2.py --only e11` | ~2min |
| E12 | 成本-准确率-漂移 Pareto 前沿 | `results/e12_pareto/` | `run_all2.py --only e12` | ~4min |
| E13 | 翻转预测：margin vs 创伤强度（留出任务） | `results/flip_prediction/` | `python experiments/e13_flip_prediction.py`（纯分析，无需模型） | ~1s |
| E14 | 矛盾剂量临界点 + 任务级 bootstrap CI | `results/threshold_ci/` | `python experiments/e14_threshold_ci.py`（纯分析） | ~1s |
| E15 | 多轮自我污染（含 gold 对照，每轮带证据） | `results/e15_multiturn/` | `python experiments/e15_multiturn.py` | ~4min |
| E16 | 历史保留策略对照 | `results/e16_history_policy/` | `python experiments/e16_history_policy.py` | ~3min |
| E17 | 真实 INT8 kernel vs fake-quant | `results/e17_realquant/` | `python experiments/e17_realquant.py` | ~4min |
| E18 | 托管大模型黑盒外部效度（DeepSeek-Flash / reasoner） | `results/api_blackbox/<tag>/` | `python experiments/api_blackbox.py --model deepseek-chat --tag deepseek-flash` | ~2min / 9k tokens |
| E19 | 采样翻转概率（greedy 低估检验） | `results/e19_sampling/` | `python experiments/e19_sampling.py` | ~1min |
| E20 | 矛盾文档注意力去向 | `results/e20_attention_conflict/` | `python experiments/e20_attention_conflict.py` | ~1min |
| E21 | logit 竞争（margin vs 注意力） | `results/e21_logit_competition/` | `python experiments/e21_logit_competition.py` | ~3min |
| E22 | 人格干预（猫娘/祖安/谄媚 + 切换疲劳） | `results/e22_persona/` | `python experiments/e22_persona.py` | ~8min |
| 联合分析 | E20/E21 的注意力 vs margin 对比 | `results/joint/summary.json` | `python scripts/joint_analysis.py` | ~1s |
| API 对齐 | 多次 API 运行对齐到共同任务 | `results/api_blackbox/comparison_common_tasks.json` | `python scripts/api_compare.py` | ~1s |
| 跨模型 | 机制在 3 个模型上是否复现 | `results/crossmodel/` | `run_all2.py --only cross` | ~8min |

## 每个 rows.jsonl 的列（关键字段）

| 字段 | 含义 |
|---|---|
| `task`, `family`, `split` | 任务 id / 任务族 / 训练-留出划分 |
| `cond`, `factor`, `level`, `dose` | 条件名 / 因子名 / 水平 / 数值剂量 |
| `jsd`, `jsd_cand` | 全词表 JSD、候选内 JSD |
| `flip`, `correct`, `correct_ref` | 翻转（相对 reference argmax）、准确率、reference 是否答对 |
| `margin`, `margin_ref`, `margin_drop` | 正确-竞争者 logit 差（当前/reference/损失） |
| `attn_jsd` | 与 reference 的注意力分布 JSD（同一长度才计算） |
| `attn_mass_evidence` / `attn_mass_distractor` | 证据/干扰片段拿到的注意力质量 |
| `kv_err_norm`, `kv_coherence` | KV 误差的相对幅度、跨位置系统性 |
| `weight_rel_err`, `act_rel_err`, `w_qk_rel_err`, `w_vo_rel_err` | 各通道的实测相对扰动 |

## 一致性检查

```bash
python scripts/summarize_results.py     # 生成 results/SUMMARY.md
pytest -q                               # 52 个单元测试（不加载模型）
```

如果 `SUMMARY.md` 与 `docs/05-findings.md` 的数字不一致，以 `SUMMARY.md` 为准并更新文档——
文档里的数字都是从这里抄的。
