# 文献综述：前沿工作与本研究的位置

> 自动索引见 [`literature/papers.yaml`](../literature/papers.yaml)（去重后 79 篇）
> 与 [`literature/papers_table.md`](../literature/papers_table.md)；
> 三份带逐条说明的底稿在 [`literature/drafts/`](../literature/drafts/)。

## 0. 先澄清一个概念雷区

英文 "semantic drift" 至少覆盖四个互不相交的传统：

1. **历时语义学**：词义随时间变化（NLP 历史语义）；
2. **跨语言 / 跨域表征漂移**：embedding 空间对齐；
3. **增量学习中的概念漂移**（continual learning）；
4. **LLM 生成文本偏离其意图或参考分布**——只有这一支与本文同指。

本文使用最后一种，并把"语义漂移"操作化为：

> **在上下文与权重几乎不变的前提下，模型下一词分布相对参考条件的可测偏移。**

这样定义的好处是：可测、可复现、可与"能力下降"分开。坏处是它只覆盖"分布层面"，
不覆盖"长期人格漂移"。后者需要跨会话数据，本仓库暂不涉及。

## 1. 主线 A：数值精度与注意力（因素 3 / 4 / 9）

**A1 量化误差不是均匀噪声，而是结构性放大。**
`arXiv:2208.07339`（LLM.int8）发现离群维度承担了绝大部分量化误差；
`arXiv:2402.17762`（Massive Activations）进一步指出少数激活可达其他激活 `1e5` 倍，
且这些激活**直接决定注意力概率向哪些 token 集中**；
`arXiv:2412.00648`（DFRot）证明 W4A4 的精度差异几乎全部来自"携带 massive activation 的
极少数 token"。→ 本仓库 E1 的预测：`w_int4`/`kv_int4` 的漂移应显著大于 `w_int8`，且
注意力熵变化方向与漂移方向相关。**观测结果与预测一致**（见 `docs/05-findings.md`）。

**A2 attention 的数值误差只被当作 kernel 指标测过。**
`arXiv:2205.14135`（FlashAttention）的 "exact" 是实数意义下的精确，浮点路径不同；
`arXiv:2407.08608`（FlashAttention-3）报告 FP8 数值误差比基线低 2.6×；
`arXiv:2410.02367`（SageAttention）给出 attention 各中间量的分布诊断。
`arXiv:2403.01241`（IntactKV）是最接近"量化误差 → attention score"链条的工作：
它发现绝大多数 attention score 被分配给初始 token（pivot token），保留其 KV 可证上界下降。
**但它们的终点都是 PPL / 下游精度，没有一篇测量"注意力分布本身的偏移"与"语义漂移"的
方向性**（Gap 1）。

**A3 注意力熵是双向异常指标。**
过低 = entropy collapse（训练不稳，`arXiv:2303.06296` 给出熵随 logits 谱范数指数下降的紧下界）；
过高 = 上下文稀释 / 并行编码失效（`arXiv:2412.16545`）。
因此本文把"熵**漂移**"而非"熵**值**"作为 x_2 的代理——这也解释了 E5 为什么要拟合
`H = a + b·log n` 而不是比较绝对值。

## 2. 主线 B：上下文过载与检索（因素 5 / 6）

**B1 位置与干扰是两件事，而且都不单调。**
`arXiv:2307.03172`（Lost in the Middle）给出 U 形位置敏感；
`arXiv:2401.14887`（The Power of Noise）发现**随机**噪声反而能把准确率抬高最多 35%，
而"检索器高分但不含答案"的干扰项伤害最大（`arXiv:2505.06914`）。
→ 这对本研究是设计约束：E2 的噪声必须是"语义合法、与任务无关"的中性段落，
并区分"随机噪声"与"高分干扰"（本仓库目前只做了前者，列入 `docs/04-protocol.md` 的未来工作）。

**B2 稀释没有闭式公式。**
最接近的四种代理量化：ContextCite 的片段级贡献系数（`arXiv:2409.00729`）、
Distracting Effect 的段落干扰强度（`arXiv:2505.06914`）、固定-k 证据精度（`arXiv:2512.10787`）、
FILCO 的信息论上下文有用性（`arXiv:2311.08377`）。
**没有一篇给出"注意力质量按噪声比例稀释"的公式**（Gap 2）——本仓库 E2 直接测
`M(needle)` 与 `M(instruction)`，并把 `N_rag` 定义成噪声 token 占比，是这一缺口的低配补位。

**B3 检索能力集中在少数头。**
`arXiv:2404.15574`（Retrieval Heads）证明检索能力 <5% 的头，剪除即幻觉、剪除等量随机头无影响。
这为"噪声摊薄注意力"提供了机制落点，也提示后续可把稀释度定义在检索头子空间内。

**B4 跨会话记忆的干扰范式缺失。**
LongMemEval（`arXiv:2410.10813`）显示跨会话记忆约 30% 跌幅，含"知识更新"子任务；
但没人把 distractor 干扰强度迁移到记忆召回上。本仓库 E2 的 `history_turns` 是一个雏形
（多轮历史注入），仍不是严格的跨会话实验（Gap 3）。

## 3. 主线 C：退化、对齐税与服务化（因素 1 / 2 / 7 / 8）

**C1 重复惩罚会改变分布形状，且实现依赖原始 logit 符号。**
`arXiv:1904.09751`（The Curious Case of Neural Text Degeneration）指出似然最优 ≠ 解码最优；
`arXiv:1908.04319`（Unlikelihood Training）说明 PPL 对退化不敏感；
`arXiv:2607.09791`（repetition-penalty gauge）进一步证明：因为惩罚按原始 logit **符号分支**、
而 softmax 对整体平移不变，同一个 θ 在不同 checkpoint 上是**不同算子**，
在 200 个 JSON schema 上 θ=1.3 让合法输出率从 97% 掉到 23%。
→ 这正是 E3b 扫描 θ 并检验 `Δlogit(t*) < 0` 的直接动机；本仓库的实测斜率见 `results/fit.json`。

**C2 对齐税可以用分布退化度量。**
`arXiv:2603.24124` 用 single-cluster rate 在 TruthfulQA 上测得 40–79% 的样本塌缩到单一语义簇；
`arXiv:2310.13548`（Sycophancy）给出"人类偏好数据本身偏好顺从"的因果链。
→ 与 E4 的"冲突指令把分布劈成两半 / 塌成单峰"是同一现象的两端。

**C3 服务化本身是独立漂移源。**
`arXiv:2506.09501` 显示仅改 batch size / GPU 数即可造成 9% 准确率与 9000 token 长度差异
（浮点非结合 + 思维链级联放大）；`arXiv:2511.17826` 提供 TP size 逐位一致的对照组。
→ 本仓库在 CPU 上跑，**没有测量这一层**，但把它列为最重要的有效性威胁（Gap 4）。

## 4. 研究缺口（本文的直接增量）

| Gap | 缺口 | 本文的处理 | 状态 |
|---|---|---|---|
| G1 | 没有"量化误差 → 注意力分布偏移 → 语义漂移"的端到端测量 | E1：量化前后同一条 input 的注意力统计 + JSD | ✅ 已做 |
| G2 | 上下文稀释没有可拟合公式 | E2：`M(span)` vs `N_rag`，并给出 `H=a+b·log n` | ✅ 已做 |
| G3 | 跨会话记忆缺少 distractor 范式 | E2 的 history 注入只是雏形 | ⚠️ 部分 |
| G4 | 服务化并发/批不变性未纳入统一坐标系 | 明确列为局限与未来工作 | ❌ 未做 |
| G5 | 缺少"零假设 + 置信区间 + 跨模型可比"的漂移标量 | 用 JSD + bootstrap CI + 逐任务固定效应 | ✅ 已做 |

## 5. 引用纪律

- 只有逐条打开 `https://arxiv.org/abs/<id>` 或官方页面核对过标题/作者的条目才进入
  `papers.yaml`；三份底稿里的 `UNVERIFIED` 段（含 17 个被证伪的错误 ID）**一律不进索引**，
  `scripts/build_papers_index.py` 会自动跳过这些 section。
- 二手转述常见错误：`arXiv:2403.00445` 是拓扑学论文，不是 "Found in the Middle"
  （正确为 `2403.04797`）；`2402.01306` 是 KTO 不是 Safe RLHF；`2310.12773` 是 Safe RLHF。
- 本仓库的实验数字全部来自**本机实测**，与上述论文的结论对比时区分"引用"与"复现"。
