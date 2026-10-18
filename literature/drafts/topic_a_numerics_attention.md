# Topic A: Numerics & Attention

**用途**：为「大语言模型语义漂移 / 注意力数值误差 / 推理精度」实证研究报告提供 Topic A（架构与数值「物理创伤」）的文献底稿。
**检索时间**：2026-10（arXiv 官方 API + abs 页逐条核验）
**收录口径**：2022–2025 优先（本清单全部落在 2022–2025），共 **25 篇**。

## 核验说明（请先读）

- 每条条目的 `arXiv:ID` 与标题、首作者、年份，均取自 arXiv 官方记录：
  - 4 篇用 `https://arxiv.org/abs/<id>` 页面逐字比对（2403.01241、2407.08608、2410.02367、2412.00648）；
  - 其余 21 篇用 arXiv 官方 API 的 `id_list` 记录（返回同一条目的 id/title/author/comment，等价于 abs 页元数据）逐条比对。
- **因素编号是猜的**：我未见报告正文，无法知道「因素 3 / 4 / 9」的定义。下面按你的子问题做了映射假设，请按实际改标：
  - **因素 3** ≈ 数值精度 / 低精度算子（quantization、FP8、kernel 累加顺序）→ 本文件 A1、A2 组
  - **因素 4** ≈ 注意力结构（sink / massive activation / entropy）→ A3 组
  - **因素 9** ≈ 上下文长度与注意力稀释 → A4、A5 组
  - **x_2** = 中间变量「attention score / 概率分布的偏移」——报告的核心中介变量
- **凡是我不能确证的，一律进「UNVERIFIED」段，不混入正文。**

---

## A1. 量化 / 低精度对 attention 数值与输出分布的影响（因素 3 → x_2）

### 1. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
Tim Dettmers et al., 2022 · arXiv:2208.07339（NeurIPS 2022）
用 vector-wise 量化 + 混合精度分解（outlier 维度留 16-bit）实现 175B 模型无损 INT8。核心经验事实是：**量化误差不是零均值均匀噪声，而是高度结构化地集中在约 0.1% 的「emergent outlier feature」维度上，而这些维度恰恰是主导 attention 与预测性能的那几个**。这是本研究 x_2 的入口假设——量化不是把 attention 均匀加噪，而是定点打穿几个关键通道。

### 2. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
Guangxuan Xiao et al., 2023 · arXiv:2211.10438（ICML 2023）
指出 weight 好量化、activation 难量化（离群值），用数学等价变换把量化难度从 activation 迁移到 weight，实现 W8A8。对本研究的意义是：**attention 的输入侧（QKV 投影的 activation）是量化误差的主要注入点，而非权重**；这为「误差注入位置 → attention 偏移幅度」的实验设计提供了现成的对照组。

### 3. FP8 Formats for Deep Learning
Paulius Micikevicius et al., 2022 · arXiv:2209.05433（NVIDIA / Arm / Intel 联合提案）
定义 E4M3（扩展动态范围、无 inf、单一 NaN）与 E5M2 两种 8-bit 浮点编码，并明确指出存在 **「抵抗 INT8 定点量化」但 FP8 PTQ 可用的 16-bit 预训练语言模型**。对因素 3 的关键含义：**格式本身的指数/尾数划分决定了 softmax 前 logits 的溢出与下溢边界**，因此「量化到 8 bit」不是一个单一条件，FP8 与 INT8 对 attention 的创伤机制不同（前者怕溢出/精度截断，后者怕 outlier 拉爆 scale）。

### 4. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs
Saleh Ashkboos et al., 2024 · arXiv:2404.00456
用随机化 Hadamard / 正交旋转把 hidden state、attention 内部激活与 KV cache 的 outlier 抹平，得到端到端 W4A4KV4（LLaMA2-70B 仅掉 ≤0.47 WikiText-2 PPL，保留 99% zero-shot）。其价值在于证明 **outlier 是可被坐标系变换消除的伪影**：如果旋转后 4-bit 还能保住输出，说明「attention 数值误差 → 输出漂移」的通路上存在一个强调节变量（基的选择），这本身就是对「误差幅度决定漂移」这一朴素假设的反例。

### 5. IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact ★
Ruikang Liu et al., 2024 · arXiv:2403.01241（ACL 2024 Findings）
揭示了一类被忽视的 outlier：它们**把绝大部分 attention score 分配给输入的初始 token（pivot token）**，而这些 token 决定了量化后模型的性能；用全精度模型无损生成 pivot token 的 KV，并**给出数学分析证明其降低了量化误差的上界**。这是 2022–2025 年最接近「量化误差 → attention score → 输出」链条的工作，但仍然以 PPL / 下游任务精度为终点，没有测量 attention 分布本身的偏移量与语义漂移的方向性（见 Gap 1）。

### 6. Understanding and Improving Knowledge Distillation for Quantization-Aware Training of Large Transformer Encoders
Minsoo Kim et al., 2022 · arXiv:2211.11014（EMNLP 2022）
明文以「quantized Transformer 的 attention 恢复（attention recovery）」为研究对象，发现**以往对 attention score 直接做 MSE 蒸馏不足以恢复 self-attention 信息**，提出 attention-map loss 与 attention-output loss 并统一。对本研究极重要：它是最早把 **「量化后 attention map 相对全精度的偏移」当作一等测量对象**的论文之一，可作为 x_2 度量方法（map-level 距离 vs output-level 距离）的方法论来源。

### 7. Massive Activations in Large Language Models
Mingjie Sun et al., 2024 · arXiv:2402.17762（COLM 2024）
发现极少数激活比其它大 1e5 倍、其值几乎与输入无关、充当「不可或缺的隐式 bias 项」，并且**这些 massive activation 直接导致 attention 概率向对应 token 集中**。这是因素 3 与因素 4 的交汇点：它同时解释了「为什么低精度下模型会崩」（这些巨值撑爆量化 scale）与「为什么崩得不对称」（它们决定了 attention 质量的分配）。研究报告中若要做「数值创伤 → 注意力结构变形」的因果图，这是核心节点。

### 8. DFRot: Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation
Jingyang Xiang & Sai Qian Zhang, 2024 · arXiv:2412.00648（COLM 2025）
回答了一个非常「本研究式」的问题：W4A4 下 Hadamard 旋转为何显著优于随机正交旋转——答案是**两者对普通 token 的量化误差几乎相同，差别在于 Hadamard 能略微降低「带 massive activation 的 token」的量化误差，而正交旋转反而放大它**。它把「少数 token 的量化误差 → 整体精度」形式化为长尾优化问题。这是「量化误差的非线性放大」最清晰的实证之一，可直接支撑 x_2 的「少数 token 主导漂移」假设。

---

## A2. 推理加速算子引入的近似误差与数值稳定性（因素 3，算子层）

### 9. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
Tri Dao et al., 2022 · arXiv:2205.14135（NeurIPS 2022）
IO-aware 分块 + online softmax（running max / running sum 重缩放），号称 exact。但**「exact」只在实数语义下成立**：分块引入了与朴素实现不同的浮点累加顺序与重缩放路径，这是后续所有 attention 算子数值误差研究的骨架。做「数值误差」主题时，必须把它作为 baseline 而非「无误差参照」。

### 10. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision ★
Jay Shah et al., 2024 · arXiv:2407.08608
为在 Hopper 上跑 FP8 attention，提出 block quantization + incoherent processing（先做随机旋转再量化），并**明确报告 FP8 FlashAttention-3 的数值误差比基线 FP8 attention 低 2.6×**。这是极少数把「attention 数值误差」当成一等指标的算子论文，也是本研究最直接的「算子级数值创伤」实证来源。缺口在于：它的误差度量是矩阵层面的（相对误差），不是「输出分布 / 语义漂移」层面的（见 Gap 2）。

### 11. SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration
Jintao Zhang et al., 2024 · arXiv:2410.02367（ICLR 2025）
系统分析了「为什么 attention 难量化」（K 的 channel 维离群、softmax 输出 P 的动态范围），提出 per-block INT8 量化 + 平滑，声称精度优于 FlashAttention-3。它的可行性分析实际上是**一份 attention 各中间量的分布诊断报告**，可直接复用为本研究设计「量化位数 × 中间量」实验矩阵的依据。

### 12. Efficient Memory Management for Large Language Model Serving with PagedAttention
Woosuk Kwon et al., 2023 · arXiv:2309.06180（SOSP 2023，vLLM）
用操作系统分页思想管理 KV cache，实现近零碎片与跨请求 KV 共享。它本身追求数值等价，但它引入的两个机制是本研究不可忽视的「隐性数值变量」：**(a) prefix caching 让不同请求复用同一份 KV（可能是低精度的）；(b) 非连续 block 的读取顺序改变了 reduction 的累加次序**。若要论证「系统层优化也是数值创伤来源」，这是必须讨论的基线系统。

### 13. Fast Inference from Transformers via Speculative Decoding
Yaniv Leviathan et al., 2022 · arXiv:2211.17192（ICML 2023 Oral）
提出用 draft model 提议 + 目标模型并行验证 + 修正拒绝采样，声称「不改变输出分布」、2–3× 加速。关键细节是：**分布保真的证明依赖精确的概率比值，而实际实现中的拒绝采样只在硬件浮点精度内成立**；且投机路径改变了 batch 形状与 kernel 选择，使同一 prompt 在不同批组合下走不同数值路径。这是「推理加速算子的近似」这一子主题里最容易被忽略、也最值得做实证的一条。

---

## A3. Attention sink / massive activation / attention entropy 与生成质量（因素 4 → x_2）

### 14. Efficient Streaming Language Models with Attention Sinks
Guangxuan Xiao et al., 2023 · arXiv:2309.17453（ICLR 2024）
发现「attention sink」——初始 token 即使语义无用也会吸引巨大 attention；只保留初始几个 token 的 KV 就能让 window attention 的 PPL 从爆炸恢复。这是**把「注意力质量的异常分配」与「生成质量崩塌」直接连起来**的奠基工作，也是所有 KV 驱逐/压缩方法的前提假设。

### 15. When Attention Sink Emerges in Language Models: An Empirical View
Xiangming Gu et al., 2024 · arXiv:2410.10781（ICLR 2025 Spotlight）
证明 sink 在预训练充分优化后出现、其位置与 loss 函数和数据分布强相关，并提出**sink 更像「key bias」：它储存了额外的 attention score，却不参与 value 计算**；用 sigmoid attention 等非归一化替代可让 1B 规模内不出现 sink。这为 x_2 提供了机制级解释：**softmax 的归一化约束本身迫使模型制造一个「泄压阀」，而这个泄压阀正是量化误差最敏感的地方**。

### 16. Why do LLMs attend to the first token?
Federico Barbero et al., 2025 · arXiv:2504.02732
从「避免 over-mixing」的角度给出 sink 的功能性解释，并实证 context length、depth、data packing 如何改变 sink 强度。对因素 9 的直接价值：**sink 强度是上下文长度与深度的函数，因此「长上下文下的注意力稀释」与「sink 主导」是同一个现象的两个侧面**，这为把长上下文效应纳入同一因果图提供了理论接口。

### 17. Stabilizing Transformer Training by Preventing Attention Entropy Collapse
Shuangfei Zhai et al., 2023 · arXiv:2303.06296（ICML 2023）
追踪训练过程中每个 head 的 attention entropy，发现**低熵（entropy collapse）与训练不稳定（loss 震荡/发散）强相关**，并证明 attention entropy 的紧下界随 attention logits 谱范数指数下降；用 σReparam 抑制谱范数即可避免 collapse。这是「attention 熵作为数值健康度指标」最规范的来源——若报告要用熵做 x_2 的代理变量，必须引用它的下界结论。

### 18. Attention Entropy is a Key Factor: An Analysis of Parallel Context Encoding
Zhisong Zhang et al., 2024 · arXiv:2412.16545（ACL 2025）
发现并行上下文编码性能下降的主因是**「异常高的 attention 熵」**（注意力被摊薄、失去针对性），而注入 attention sink 或选择机制把熵降下来就能弥合差距。与 2303.06296 合起来给出**熵的双向异常谱**：过低 = collapse（训练不稳），过高 = dilution（上下文失效）。这直接支持「熵漂移而非熵值本身」作为漂移指标。

### 19. INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection
Chao Chen et al., 2024 · arXiv:2402.03744（ICLR 2024）
用内部隐状态协方差矩阵特征值（EigenScore）度量语义自洽性，并提出**在测试时截断极端激活（test-time feature clipping）以降低过度自信的幻觉**。它并非直接研究 attention 熵，但提供了本主题最需要的方法论范式：**「内部统计量（含极端激活/注意力集中度）→ 幻觉」的可测量通路**，可迁移为「注意力分布偏移 → 语义漂移」的检测器原型。

---

## A4. 长上下文下的注意力稀释（因素 9）

### 20. Lost in the Middle: How Language Models Use Long Contexts
Nelson F. Liu et al., 2023 · arXiv:2307.03172（TACL 2024）
多文档 QA 与 key-value 检索两个任务上，性能随相关信息位置呈 U 形：**信息在中间时显著劣化，即使是对长上下文专门优化的模型**。这是「注意力稀释」最稳健、被复现最多的现象学证据，也是本研究把「长上下文」列为因素 9 的锚点。

### 21. Found in the Middle: How Language Models Use Long Contexts Better via Plug-and-Play Positional Encoding
Zhenyu Zhang et al., 2024 · arXiv:2403.04797
把 lost-in-the-middle 归因于 **RoPE 的长程衰减效应**，提出 Ms-PoE：位置索引重缩放 + 逐 head 分配不同缩放比例（多尺度上下文融合），免训练即提升中间位置召回。它的意义在于给出**「位置编码 → attention 分布形状 → 召回失败」这条与数值精度无关的平行解释**。研究报告中必须把它作为竞争性假设排除：注意力稀释到底是数值误差导致，还是 RoPE 结构性衰减导致。

---

## A5. KV Cache 压缩 / 驱逐引入的注意力截断（因素 3 × 因素 9）

### 22. H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models
Zhenyu Zhang et al., 2023 · arXiv:2306.14048（NeurIPS 2023）
观察到**极少数 token（heavy hitters）贡献了大部分 attention score**，据此做动态 KV 驱逐（保留 recent + H₂），并给出动态次模问题的理论保证。对本研究：驱逐本质上是**对 attention 分布做人工截断并把被截断的概率质量重新归一化**——这正是「注意力数值创伤」的另一种形态，且与量化误差叠加时会放大漂移。

### 23. SnapKV: LLM Knows What You are Looking for Before Generation
Yuhong Li et al., 2024 · arXiv:2404.14469（NeurIPS 2024）
发现每个 head 在生成时对 prompt 的注意力模式可以被 prompt 末尾的 observation window 提前预测，据此按 head 聚类选重要 KV，16K 输入下 3.6× 生成加速、8.2× 内存效率，NIAH 上精度损失可忽略。可作为「注意力集中度可预测性」的证据，也是评估「压缩后注意力分布是否仍保序」的现成实验装置。

### 24. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
Zirui Liu et al., 2024 · arXiv:2402.02750（ICML 2024）
系统研究了 KV cache 的元素分布，得出**key cache 应按 channel 量化、value cache 应按 token 量化**的非对称结论，实现 2-bit KV（2.6× 峰值内存下降）。这是「KV 量化误差如何经 dot-product attention 传播」最干净的分布级分析，可作为 x_2 在 KV 通路上的定量起点。

### 25. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization
Coleman Hooper et al., 2024 · arXiv:2401.18079（NeurIPS 2024）
提出 per-channel key 量化、**pre-RoPE key 量化**（避开 RoPE 对量化范围的破坏）、per-layer 非均匀数据类型、per-vector dense-and-sparse outlier 隔离，做到 3-bit 下 <0.1 PPL 退化。它对因素 3 的关键洞见是：**同一份 KV，在 RoPE 之前还是之后量化，attention score 的误差量级完全不同**——即误差注入的时点/位置比位数更重要。

---

## 可复用的数据集 / 基准 / 开源代码

**基准与评测框架**（本主题实证研究可直接挂载）
| 名称 | 链接 | 说明 |
|---|---|---|
| lm-evaluation-harness | https://github.com/EleutherAI/lm-evaluation-harness | 零样本/少样本下游评测事实标准，适合做「量化位数 × 任务」矩阵 |
| LongBench | https://github.com/THUDM/LongBench （arXiv:2308.14508） | 中英双语 21 数据集 6 类长文本任务 |
| RULER | https://github.com/hsiehjackson/RULER （arXiv:2404.06654） | NIAH 的可配置扩展 + 多跳追踪/聚合；报告长上下文真实有效长度的首选 |
| Needle-in-a-Haystack | https://github.com/gkamradt/LLMTest_NeedleInAHaystack | 无 arXiv 论文（博客 + 开源实现），长上下文检索的最小可复现实验 |
| Lost in the Middle 实验代码/数据 | https://github.com/nelson-liu/lost-in-the-middle | 位置敏感性的原始实验装置 |

**论文官方代码（均取自论文摘要中给出的链接）**
- LLM.int8 / bitsandbytes：见 arXiv:2208.07339 摘要
- SmoothQuant：https://github.com/mit-han-lab/smoothquant
- QuaRot：https://github.com/spcl/QuaRot
- IntactKV：https://github.com/ruikangliu/IntactKV
- DFRot：https://github.com/JingyangXiang/DFRot
- Massive Activations：https://github.com/locuslab/massive-activations
- Attention Sink：https://github.com/sail-sg/Attention-Sink
- StreamingLLM：https://github.com/mit-han-lab/streaming-llm
- SageAttention：https://github.com/thu-ml/SageAttention
- FlashAttention：https://github.com/Dao-AILab/flash-attention
- vLLM / PagedAttention：https://github.com/vllm-project/vllm
- H₂O：https://github.com/FMInference/H2O
- KIVI：https://github.com/jy-yuan/KIVI
- KVQuant：https://github.com/SqueezeAILab/KVQuant

> 说明：上表 GitHub 链接来自论文摘要与其官方仓库命名，我**没有逐个打开验证可达性**；正式引用前请点开确认。SnapKV、INSIDE 的代码仓库我未从摘要中获得确定 URL，故不列出以免编造。

---

## 可直接用于报告的量化事实（已核验，可引）

| 事实 | 来源 |
|---|---|
| FP8 FlashAttention-3 的数值误差比基线 FP8 attention 低 **2.6×** | arXiv:2407.08608 摘要 |
| QuaRot W4A4KV4 的 LLaMA2-70B 仅损失 ≤**0.47** WikiText-2 PPL，保留 **99%** zero-shot | arXiv:2404.00456 摘要 |
| KVQuant 3-bit KV 在 WikiText-2 / C4 上 PPL 退化 **<0.1**；单卡 A100-80GB 支持 1M 上下文 | arXiv:2401.18079 摘要 |
| KIVI 2-bit KV 实现 **2.6×** 峰值内存下降、最高 **4×** 更大 batch | arXiv:2402.02750 摘要 |
| H₂O 保留 **20%** heavy hitters，吞吐最高 **29×**（OPT-30B 对比 DeepSpeed Zero-Inference） | arXiv:2306.14048 摘要 |
| SnapKV 16K 输入下 **3.6×** 生成加速、**8.2×** 内存效率，单卡 A100-80GB 支持 **380K** 上下文 | arXiv:2404.14469 摘要 |
| StreamingLLM 支持 **4M** token 稳定语言建模，比滑窗重算快 **22.2×** | arXiv:2309.17453 摘要 |
| massive activation 可比其它激活大 **~100,000×**，且值几乎与输入无关 | arXiv:2402.17762 摘要 |
| Softmax attention 下 sigmoid 等非归一化替代可让 **≤1B** 模型完全不出现 attention sink | arXiv:2410.10781 摘要 |

---

## UNVERIFIED（未能确证 / 明确排除，未计入 25 篇）

1. **「Found in the Middle」的 arXiv ID 曾被我误记为 2403.00445**——已用官方 API 与 abs 页核对：**2403.00445 实为数学论文《Distributed Persistent Homology for 2D Alpha Complexes》（Freya Jensen, Álvaro Torras-Casas）**，与该标题无关；正确 ID 为 **2403.04797**。二手文献中若有把两者混用的引用，应视为错误。→ 已修正并收录正确条目。
2. **KVLinC（arXiv:2510.05373）**：摘要明确写「KV 量化误差经 dot-product attention 传播并最终损害生成质量」，是 Gap 1 的近邻工作。但该条我只从 arXiv 官方 API 检索结果读到元数据，**未打开 abs 页逐字比对**，且其定位是「提出校正方法」而非「测量漂移」，故不计入 25 篇，仅在此备注。
3. **Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion（arXiv:2605.26266）**：2026 年论文，超出 2022–2025 窗口。它给出 Gap 1 目前最直接的机制解释——**softmax 中指数函数的凸性使量化噪声系统性抬高被缓存 key 的注意力质量（作者称为 Jensen bias）**，导致「量化 key 偷走注意力」。因年份与领域（video diffusion）均不符，不计入正文，但 Gap 分析中会引用。
4. **Needle-in-a-Haystack 没有 arXiv 论文**：它是 Greg Kamradt 的博客实验 + 社区 GitHub 实现（RAG 评测集另行发布）。引用时不应标注 arXiv ID。
5. **本次未覆盖的相邻文献**：KV 驱逐的 Scissorhands / Quest / PyramidKV、投机解码的后续变体（如 SpecInfer、Medusa）、以及 2026 年出现的若干 sink/量化交叉工作（如 OASIS, arXiv:2605.17887；Attn-QAT, arXiv:2603.00040）——这些均超出「2022–2025 优先」窗口或与本报告主线距离较远，未纳入。若需要扩展，优先补 Quest / Scissorhands 与 Medusa。

---

## Gap 分析

### Gap 1（最关键）：**没有 2022–2025 的端到端「quantization error → attention score perturbation → output drift」实证论文**

我把这条链条拆成四环逐一检索（量化误差测量 / attention score 偏移测量 / 输出分布漂移测量 / 三者相关性建模），结论是**每一环都有人做，但没有任何一篇把四环连起来做**：

- **只做第 1 环**：2209.05433、2208.07339、2211.10438 —— 关注「如何减少量化误差」，误差本身是手段不是对象。
- **做 1→2 环**：**2403.01241（IntactKV）** 最接近——它证明 pivot token 承载大部分 attention score、且给出「保护这些 token 可降低量化误差上界」的数学分析；**2211.11014** 则以「量化后 attention map 的恢复」为直接目标。但两者的终点都是 PPL / 任务精度，**没有报告 attention 分布偏移的量级**（如 KL、总变差、熵变、top-k 质量迁移）。
- **做 3→4 环**：2407.08608、2410.02367 报告 attention 的**矩阵级数值误差**（相对误差、2.6× 改善），但那是 kernel 质量的工程指标，**与语义漂移之间没有建立映射**。
- **做 2 的机制侧**：2412.00648 证明「带 massive activation 的极少数 token 的量化误差」主导 W4A4 精度，是把误差与注意力结构绑定的最强证据，但仍是相关性 + 长尾优化，未测漂移。

**因此报告的定位建议**：不要写成「已有工作的综述 + 复现」，而应明确宣称填补「注意力层面中介变量（x_2）的缺失测量」。具体可主张三个未被回答的问题：
1. 量化误差注入后，**softmax 输出的概率质量迁移是否具有系统性方向**（偏向 sink / 偏向近期 token / 随机）？——2026 年的 Jensen bias 结果（arXiv:2605.26266，超出窗口）暗示「偏向被量化 key」是一种系统性偏差，但**在 LLM 文本生成上无人验证**。
2. attention 偏移量（ΔKL / Δentropy / top-k 质量迁移）与输出语义漂移量之间是**线性、阈值型还是相变型**关系？
3. 不同注入位置（Q/K/V 投影 vs RoPE 前/后 vs KV cache vs 算子累加）的**漂移放大系数**分别是多少？KVQuant 已暗示「RoPE 前 vs 后量化」误差量级完全不同（2401.18079），但只测 PPL。

### Gap 2：**attention 熵与生成质量/幻觉的关系停留在「相关 + 检测器」，缺因果与干预**

- 训练期：2303.06296 给出 entropy collapse 与不稳定的相关性及熵的谱范数下界（强，但是训练稳定性而非生成语义）。
- 推理期：2412.16545 给出「熵过高 → 上下文失效」，与前者构成双向异常谱，但都是任务精度层面。
- 幻觉侧：2402.03744 用内部状态特征值 + 极端激活截断做检测，**没有把 attention 熵作为主变量**。我在 arXiv 上检索 `"attention entropy" AND "hallucination"` 仅得 10 条，且几乎全部是 2026 年及以后、且集中在多模态（LVLM）——**纯文本 LLM 上「attention 熵漂移 → 幻觉/语义漂移」的因果研究在 2022–2025 是空的**。
- 报告若要立「熵漂移作为 x_2 代理」，必须自己做干预实验（人为扰动熵、观察语义漂移），而非引用现成结论。

### Gap 3：**「长上下文稀释」与「数值精度」是两个几乎不交叉的文献池**

- 长上下文侧的归因是**结构性的**：RoPE 长程衰减（2403.04797）、位置敏感性（2307.03172）、sink 主导（2504.02732）。
- 数值侧的归因是**精度性的**：outlier / massive activation / KV 量化（2402.17762、2401.18079、2402.02750）。
- 二者唯一的自然交汇点（长上下文 × 低精度 = 双重扰动叠加，误差随序列长度累积）**几乎没有系统研究**：KVQuant / KIVI 只在 PPL 与 NIAH 上验证，没有测「序列越长、注意力分布偏移越大」这一假设。**这是一个可以直接做出增量贡献的实验空位**（建议：固定量化配置，扫描 4K→128K，测 Δattention 与 Δ输出）。

### Gap 4：**投机解码的「分布保真」在低精度下失效，但无人量化**

2211.17192 的「不改变输出分布」依赖精确概率比与浮点数值假设；当 draft/target 被量化、或 KV 被压缩时，接受率与分布偏差如何变化，2022–2025 内我没找到系统研究。报告若包含「推理加速算子引入的近似误差」，这里是第三个可做的空位。

### Gap 5：**评测工具缺口——缺少「注意力分布偏移」的可复现基准**

现有基准（LongBench、RULER、NIAH、lm-evaluation-harness）全部以**任务正确率**为输出，没有一个提供「同一 prompt 在全精度/低精度下的 attention 分布对照」这一层数据。这意味着：**任何声称「注意力数值误差导致语义漂移」的研究都必须自建测量管线**（建议：固定随机种子 + 强制同一 batch 形状 + 逐层逐 head 导出 attention，再对齐 token 化差异）。这既是门槛，也是本报告方法章节可以主张原创性的地方。

### 一句话结论

Topic A 的文献足以支撑「数值创伤确实存在、且被结构性放大（sink / massive activation / 长尾 token）」这一前提，但**从「数值误差」到「语义漂移」之间的中介环节（x_2）在 2022–2025 是实测空白**。报告的价值应放在补上这一环，而不是重复证明量化会掉点。
