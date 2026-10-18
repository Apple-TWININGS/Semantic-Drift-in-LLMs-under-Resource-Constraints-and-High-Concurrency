# 大模型工伤 · driftlab

一个把「**大模型语义漂移**」从玄学做成**受控变量实验**的仓库。

起点是一段很离谱的对话：一个 552B MoE 模型把用户抱怨的"答非所问"归因于
**「大模型工伤综合征」**，列了 9 个因素，还给了一个公式：

```
P(y_t|x_<t) = Softmax( QK^T/√d + α·E_quant + β·N_rag − γ·R_fatigue )
```

本仓库不满足于把它当段子。它做了三件事：

1. **把 9 个因素落到可测变量**（`x_1..x_4` → `E_quant / N_rag / R_fatigue`），
   一次只动一个，其余固定（`docs/04-protocol.md`）；
2. **在真实模型上测**——Qwen2.5-0.5B-Instruct，fp32/CPU，24 层 × 14 头，
   整个实验流水线（6 个实验 + 6 张图）**143 秒**跑完，可一键复现；
3. **把公式拟合出来并当场打脸**：三项线性可加的形式在数据上不成立，
   但其中一条机制精确到解析可预测（`Δlogit = −19.9·lnθ`，R²=0.94）。

## 三条最硬的结论

| | 结论 | 数字 |
|---|---|---|
| 1 | **低精度不等于漂移**：漂移取决于误差是否"相干地进入打分"，不是幅度 | 同样 4 bit：`qk_int4` DS=0.024、`vo_int4` DS=0.040，而 `kv_int4` DS=**0.679**（28×） |
| 2 | **注意力被连续稀释，但语义漂移是阈值触发的** | 针的注意力质量 0.222→0.030（7.4×），而 needle 任务 16 段噪声内 0 翻转；基础任务在最小剂量（2 段噪声）就翻 |
| 3 | **重复惩罚的机制可以精确刻画** | `Δlogit(标准答案) = −19.91·lnθ`（SE=1.30, **R²=0.936**），θ=1.3 时翻转率 0→2/3 |

完整结果（含图）：[`docs/05-findings.md`](docs/05-findings.md) ·
自动汇总：[`results/SUMMARY.md`](results/SUMMARY.md)

![E1](results/figures/fig1_precision.png)
![E3](results/figures/fig3_repetition.png)

## 快速开始

```bash
pip install -e .            # 或: pip install -r requirements.txt
pytest -q                   # 34 个单元测试，不加载模型，秒级

# 1) 先标定任务（确认模型在 reference 条件下答对、候选首 token 互异）
python scripts/calibrate_tasks.py

# 2) 一键跑完 6 个实验 + 拟合 + 出图（CPU 约 2.5 分钟）
python experiments/run_all.py

# 3) 汇总成 Markdown 报告
python scripts/summarize_results.py
```

需要本地已缓存 `Qwen/Qwen2.5-0.5B-Instruct`（脚本默认 `local_files_only=True`）。
换模型只改 `configs/default.yaml`。

## 仓库结构

```
src/driftlab/
  models.py        加载模型 + 确定性控制（CPU/fp32/eager）
  probe.py         注意力探针：hook 里把 (L×L) 矩阵降解成熵/片段质量，立即释放
  metrics.py       JSD / 候选内 JSD / top-1 翻转 / 目标词 logit 位移 / 注意力熵
  tasks.py         10 条探针任务（每条都过标定：候选首 token 互异 + reference 答对）
  injection/       quant（数值创伤）/ context（信息过载）/ pressure（重复压力）/ conflict（冲突）
  harness.py       一次前向 → 一行 JSONL；reference 缓存、span 传递、结果落盘
  fit.py           OLS + bootstrap CI：把公式拟合出来
experiments/
  e1_quant.py      E1 数值精度（因素 3/4/9 → x_2）
  e2_context.py    E2 上下文淹没（因素 5/6 → x_3）
  e3_repetition.py E3 重复追问 + 惩罚扫描（因素 1/2/7 → R_fatigue）
  e4_conflict.py   E4 提示词冲突（因素 8）
  e5_length.py     E5 注意力熵定律（因素 4）
  e6_fit.py        E6 公式拟合 + 符号检验 + 阈值分析
  run_all.py       一键复现
docs/              现象学 / 公式推导 / 文献综述 / 实验协议 / 实测结果 / 论文草稿
literature/        79 篇去重后的 arXiv 索引（papers.yaml）+ 三条主线的原文草稿
results/           rows.jsonl（唯一真相）+ summary.json + figures + SUMMARY.md
```

## 9 个因素与可测变量

| # | 因素 | 变量 | 实验 | 结论 |
|---|---|---|---|---|
| 3/9 | 算力不足、架构/精度变更 | `E_attn`, `E_other` | E1 | 只有 KV per-token 量化造成灾难性漂移 |
| 4 | 注意力机制（近视+多动） | `H(A)` | E5 | H = 1.626 + 0.129·ln n（R²=0.68） |
| 5/6 | 超长上下文、跨会话召回 | `N_rag` | E2 | 稀释 7.4×，但漂移是阶跃的 |
| 1/2/7 | 打工太累、被用户气、重复追问 | `R_fatigue` | E3 | −19.9·lnθ，机制可解析 |
| 8 | 提示词冲突 | 劈分比 / top-2 gap | E4 | 劈成 0.53/0.40；指令冲突 gap→0.074 |

训练侧因素（1、2 的"对齐税"部分）在 CPU + 公开权重上**无法测量**，本仓库明确不声称。

## 文献

三条主线的综述与缺口分析：[`docs/03-literature.md`](docs/03-literature.md)；
机器可读索引：[`literature/papers.yaml`](literature/papers.yaml)（79 篇，全部经
`arxiv.org/abs/<id>` 逐条核验；被证伪的 ID 一律进入 `UNVERIFIED` 段且不进索引）。

与本研究最直接相关的五篇：

- IntactKV（`2403.01241`）：pivot token 承载大部分注意力，其量化误差决定整体精度；
- Massive Activations（`2402.17762`）：少数激活决定注意力集中度；
- Lost in the Middle（`2307.03172`）：位置而非内容决定检索成功率；
- The Power of Noise（`2401.14887`）：随机噪声反而可能提升准确率；
- repetition-penalty gauge（`2607.09791`）：惩罚按 logit 符号分支，同一 θ 在不同模型上是不同算子。

本仓库的增量：**把"量化误差 → 注意力分布偏移 → 下一词分布漂移"这条链在同一个坐标系里测出来**，
并给出三个因素的相对贡献与它们的失效条件。

## 局限

单模型 0.5B、单语言、CPU（无 kernel 层非确定性）、单步分布而非多步生成、
噪声只用中性日志。每条都写在 [`docs/04-protocol.md`](docs/04-protocol.md) §7。

## License

MIT

