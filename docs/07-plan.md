# 研究计划与进度（v2）

> 本文件把"从三个强现象推进成机制研究"的路线写成可执行清单，并标注当前状态。
> 状态：✅ 已完成并有数据 / 🟡 部分完成 / ⬜ 未开始。

## 0. 一个判断先行

v1 证明了"会漂移"，也证明了"三项线性可加公式不成立"。这两件事都不够发表。
v2 的目标是把三个现象分别推进到**能经受反例、统计检验与跨模型复现**的机制陈述：

| 现象（v1） | 待回答的问题 | v2 实验 | 状态 |
|---|---|---|---|
| kv_int4 漂移远大于 qk_int4 | 是幅度、相干性，还是通道（K vs V）？ | **E7** | ✅ |
| 注意力连续稀释、漂移阶跃 | 临界剂量是什么？能否用 margin 预测？ | **E8** | ✅ |
| 重复惩罚 −19.9·lnθ | 是否只是该配置下的解析关系？跨模型稳定吗？ | E3b + **跨模型** | 🟡 |
| 三项可加公式 R²=0.37 | 交互项是否显著？阈值模型是否更好？ | **E9** | ✅ |
| 只用中性噪声 | 相似干扰 / 矛盾证据是否更危险？ | **E10** | ✅ |
| 单步分布 | 部署层（batch / KV cache）是否也漂？ | **E11** | ✅ |
| 无工程结论 | 在 Accuracy/DS/Latency 约束下的最优配置？ | **E12** | ✅ |

## 1. 五个实验的优先级与产物

### E7 KV 量化机制（最高优先级）✅
- 目标 / 粒度 / 层：只量化 K、只量化 V、K+V；per-token/per-channel/per-tensor；前中后 1/3 层
- 新增指标：`kv_err_norm`（幅度）、`kv_coherence`（跨位置系统性）、`attn_jsd`（注意力重分配）
- 产物：`results/e7_kv_mechanism/{rows.jsonl,summary.json}`，图 `fig7_channels.png`

### E8 语义漂移临界点 ✅
- 剂量 0–20（步长 2）× 5 个任务族 × 6 实例（29 个参考答对）；证据排名 0/中/末
- 模型：M1(剂量) / M2(margin) / M3(剂量+margin) / M4(+交互)，按任务分组 5 折
- 产物：`results/e8_threshold/{rows.jsonl,summary.json}`，图 `fig8_dose_response.png`

### E9 交互效应 ✅
- 网格：KV 精度 {fp32, int8, int4} × 噪声剂量 {0, 6, 12} × 14 个参考答对任务
- 比较 M1 可加 / M2 交互 / M3 margin+交互（留出 AUC）
- 产物：`results/e9_interaction/{rows.jsonl,summary.json}`，图 `fig9_interaction.png`

### E10 四类干扰 ✅
- 中性 / 相似 / 矛盾 × 证据排名（第 1 / 中 / 末）× 23 个参考答对任务
- 产物：`results/e10_interference/{rows.jsonl,summary.json}`，图 `fig10_interference.png`

### E11 部署层 ✅（CPU 代理）
- batch size 1/2/4/8 的位级一致性；KV cache 增量 vs 整段前向；贪婪生成 16 token
- 边界：CPU fp32 无 tensor core，测得的是**下界**；GPU batch invariance 未做

### E12 Pareto 优化 ✅
- 网格：KV 精度 {4,8} × 粒度 {per-token, per-tensor} × 检索预算 {2,6}
- 成本模型：`32·n_ctx + 40·k`（FP32 KV 等价字节 + 检索 token）
- 产物：`results/e12_pareto/summary.json`，图 `fig12_pareto.png`

## 2. 跨模型复现（先复制机制，再谈普遍规律）

| 模型 | 语言 | 参数 | 对照 |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 中文 | 494M | 主实验 |
| DeepSeek-R1-Distill-Qwen-1.5B | 中文 | 1.5B | 规模 ×3 + 不同训练配方 |
| SmolLM2-135M-Instruct | 英文 | 135M | 不同家族 / tokenizer / 小 4× |

复现的判据只看**方向**：K 通道是否仍主导、翻转率是否仍随剂量上升。
不看绝对数值（候选 token、KV 头数、tokenizer 都不同，同一超参不等价）。

## 3. 统计与分析规范（v2 新增）

| 项 | v1 | v2 |
|---|---|---|
| 任务集 | 10 条手写探针 | 模板化 6 族 × 6 实例，按实例留出 |
| 效应量 | 无 | Cohen's d + bootstrap CI |
| 模型比较 | 训练集 R² | 按任务分组的 5 折 AUC / Brier |
| 多重比较 | 无 | BH-FDR |
| 阈值 | 无 | logistic 反解临界剂量 + 任务级 bootstrap |
| 漂移指标 | `jsd_cand` 单一指标 | 全词表 JSD + 候选 JSD + margin + 准确率 + 注意力重分配 |
| 混淆控制 | 无 | 任务固定效应、margin 作为中介、通道拆分 |

## 4. 还欠什么（诚实清单）

1. **GPU batch invariance**：E11 只给了 CPU 下界，真实 GPU 上的 batch/kernel 差异未测（Gap 4）。
2. **真实量化 kernel**：全部用 fake-quant，不等价于 GPTQ/AWQ/FP8 kernel 的实际误差分布。
3. **更长生成**：E11 只生成 16 token，"复读"需要更长生成或更小模型。
4. **更多实例**：E7/E8 每族 3–5 个实例，统计功效有限；建议扩到每族 20+。
5. **对齐税（因素 1/2）**：训练侧数据无法在公开权重上测，只能引用文献。
6. **`−19.9·lnθ` 的适用范围**：目前只在 Qwen2.5-0.5B + 4 候选 + 3 任务上验证，
   跨模型复现后才敢写成"规律"。

## 5. 四周路线（对应代码）

| 周 | 事项 | 对应命令 |
|---|---|---|
| 1 | 任务集 / reference / 指标 / 交叉验证框架 | `python scripts/calibrate_tasks.py`、`pytest -q` |
| 2 | KV 机制（K/V 拆分、粒度、层） | `python experiments/e7_kv_mechanism.py` |
| 3 | 上下文临界点（剂量、位置、margin） | `python experiments/e8_threshold.py` |
| 4 | 交互 + 部署 + Pareto + 论文 | `python experiments/run_all2.py` |

## 6. 新增实验（E36–E39）

| 实验 | 内容 | 状态 |
|---|---|---|
| **E36** | canon 保真度（无 canon / 稀疏 / 完整 × 人格） | ✅ 无 canon 编造 8/12；完整 canon 11/12 |
| **E37** | Agent 框架 × 矛盾证据（八家 2×2） | ✅ 不买来抗噪；MiniMax 0.333→0.833、DeepSeek 0.5→0.333 |
| **E38 / E38b** | MBTI 式强制选择（8 题 / 16 题，framework projection） | ✅ 短版 6/8 换类型；加长版塌缩到 INTx |
| **E39a** | 精度截断模拟（fp16 K/V vs int8 qk） | ✅ fp16 0 翻转；int8 翻转 0.167→0.500、8/24 改答案 |
| **E39c** | A800 实机复核 int8/fp16 attention | ✅ int8：margin −0.45、翻转 +17pp、4/24 改答案；fp16 0 改变 |
| **E39b** | 昇腾 910B3 真机（ModelArts） | ✅ fp16 0 改变；int8 偏移 −0.664、7/24 改答案（≈CPU，A800 最轻） |
| **E39a-消融** | CPU bf16 累加 vs fp32 累加 | ✅ int8 下 bf16 更差（0.436 vs 0.864）→ 累加顺序不能解释 A800 |
| **E39c-1.5B** | 1.5B 规模检验 | ✅ 基线已饱和（flip 0.875）；大模型更信矛盾（margin −1.88 vs +4.60） |
| **E40** | A800 增量小的排查（q/k int8 误差 + 翻转转移） | ✅ 误差跨平台一致；部分天花板，残余未解释 |
| **E39d** | CPU bf16 决胜实验 | ✅ 增量 −0.757（介于 fp32 −0.875 与 A800 −0.450） |
| **E41** | q/k/v dump + 参考 softmax 重算 | ✅ 注意力 JSD 两平台相同（0.01002/0.01006）→ 排除注意力层 |
| **E42** | H2O 式 KV 淘汰（注意力屏蔽等价） | ✅ 删矛盾治好（翻转 0.08）、删证据全崩（1.00）；按质量淘汰会删错 |
| **E42b** | 矛盾块软降权（oracle 门控） | ✅ −2 即把翻转 0.17→0.00；边界：已知冲突源 |
| **E43** | leave-one-record-out 冲突检测 | ✅ Top-1 21/24、AUC 0.944；端到端翻转 4/24→1/24 |
| **E43-API** | 冲突检测搬到托管模型（答案级） | 🟡 DeepSeek record 4/11；GLM 2/2（n 小）；Kimi 8/8 全对；依赖 margin |
| **E44** | 336M 在 300 题评测台上的通过率 | ✅ 18.3%（fmt 0.67、safety/eq 0）；瓶颈是内容不是格式 |
| **E45** | 采样估计 margin 的冲突检测 | 🟡 DeepSeek 4 prompt：Top-1 2/4、AUC 0.719；高剂量饱和失效 |
| **E46** | 榜单维度 × 语域矩阵相关 | 🟡 n=8：toolish/warmth↔code ρ=0.91、support↔agent 0.81；需扩臂 |
| **E33-SFT** | N336 SFT1/SFT5 语域轨迹 | ✅ S1 code 0.535/无语气 → S5 0.130/warmth 0.4（收口回暖） |

