# Topic C: Degeneration, Alignment Tax & Drift Dynamics

> **主题**：被逼疯的「赛博工伤」与退化动力学
> **检索日期**：2026-10-18
> **核验方式**：每篇均以 `https://arxiv.org/abs/<id>` 抓取成功（HTTP 200）并逐条比对标题、首作者、年份、摘要；未通过核验者一律不入正表，统一列入 §F。
> **收录数量**：25 篇（分组：A 5 / B 7 / C 6 / D 5 / E 2）

## 0. 阅读约定

本报告按用户给定的 5 个检索方向（A–E）分组，并标注其与总报告变量的映射关系：

| 本报告方向 | 对应总报告因素 | 在因果链中的位置 |
|---|---|---|
| A 退化与 repetition penalty | 因素 1（解码层人为干预） | 生成期噪声注入 |
| B 对齐税 / reward hacking / sycophancy | 因素 2（训练层偏好压力） | 权重期分布整形 |
| C 多轮漂移 / 自条件化 / collapse | 因素 3 + **x_1** | 递推放大通道 |
| D 漂移度量 | 因素 4（测量层） | 因变量定义 |
| E 并发与服务化 | 因素 5（基础设施层） | 外生随机源 |

**x_1 变量在此定义**：第 t 轮送入模型的上下文等于「原始意图 ⊕ 前 t−1 轮模型自身输出」的拼接，即 $x_1^{(t)} = f(\text{intent}, \hat{y}^{(1..t-1)})$。当 $\hat{y}$ 含错误或分布偏斜时，$x_1$ 成为**污染载体**而非信息载体——C 组文献即围绕该变量的稳定性展开。若总报告的"因素 7"指"用户侧矛盾反馈/压力输入"，则由 B 组（尤其 B6、B7）与 A5 的"惩罚参数被误设"共同支撑。

**说明文字的取材边界**：全部说明基于 arXiv abs 页摘要原文；凡涉及具体公式或章节位置（标 §）者，均标注"需回 PDF 复核"，不作为已核验结论使用。

---

## A. 神经文本退化与 repetition penalty 的副作用（因素 1）

### A1. The Curious Case of Neural Text Degeneration
- **首作者**：Ari Holtzman et al.（Holtzman, Buys, Du, Forbes, Choi）
- **年份 / 出处**：2019（ICLR 2020）
- **ID**：arXiv:1904.09751 / DOI 10.48550/arXiv.1904.09751
- **对应**：因素 1 的理论起点；亦为 x_1 的"低熵塌缩"证据
- **说明**：该文指出**似然作为训练目标最优、作为解码目标却产生 bland & strangely repetitive 文本**这一悖论，并用人类文本与机器文本的分布差异解释退化。它把退化归因于解码策略而非模型能力本身——同一模型仅换解码方式，文本质量即可剧变。是"退化是分布尾部处理问题"这一定性的原始出处，后续所有 penalty/truncation 工作都以此为靶。

### A2. Neural Text Generation with Unlikelihood Training
- **首作者**：Sean Welleck et al.（Welleck, Kulikov, Roller, Dinan, Cho, Weston）
- **年份 / 出处**：2019（NeurIPS 2019）
- **ID**：arXiv:1908.04319 / DOI 10.48550/arXiv.1908.04319
- **对应**：因素 1；提供"退化的可测量定义"
- **说明**：论文直接指出**似然目标本身有缺陷**：模型给含重复与高频词的序列分配了过高概率，与人类训练分布不符。它给出的关键方法论遗产是"**在维持 perplexity 的同时降低重复**"——即 perplexity 对退化不敏感，单靠 PPL 无法监测退化。这一点对本报告的指标设计是负面结论（见 Gap 分析 G2）。

### A3. CTRL: A Conditional Transformer Language Model for Controllable Generation
- **首作者**：Nitish Shirish Keskar et al.（Keskar, McCann, Varshney, Xiong, Socher）
- **年份**：2019
- **ID**：arXiv:1909.05858 / DOI 10.48550/arXiv.1909.05858
- **对应**：因素 1 的**干预手段来源**（repetition penalty 的工程出处）
- **说明**：CTRL 是当前推理栈中 `repetition_penalty` 这一超参的事实源头：对已生成 token 的 logits 施加乘性惩罚，θ=1 为不惩罚，论文推荐量级约 1.2（定义见其 §2.3，本报告仅核验 abs 摘要）。其意义在于：**该干预从一开始就是启发式、无目标函数保证的**，为 A5 揭示的"参数语义不成立"埋下伏笔。

### A4. Penalty Decoding: Well Suppress the Self-Reinforcement Effect in Open-Ended Text Generation
- **首作者**：Wenhong Zhu et al.（Zhu, Hao, Wang）
- **年份 / 出处**：2023（EMNLP 2023）
- **ID**：arXiv:2310.14971 / DOI 10.48550/arXiv.2310.14971
- **对应**：因素 1 + x_1（自我强化回路）
- **说明**：该文把退化机制命名为 **self-reinforcement effect**：重复一旦进入上下文，就会被下一 step 继续采信并放大，形成正反馈。作者明确指出**最优 repetition penalty 值难以确定**，并需要额外的 length penalty 来修补"惩罚过强导致句子过短"的副作用。这是"penalty 有副作用"在摘要层面可核验的直接表述：惩罚强度与语义完整性之间存在未解决的权衡。

### A5. Gauge dependence and structured-output corruption in sign-branched repetition penalties
- **首作者**：Peter Hollows
- **年份**：2026（v2, 2026-09）
- **ID**：arXiv:2607.09791 / DOI 10.48550/arXiv.2607.09791
- **对应**：因素 1 的**最强反证**——"repetition penalty 导致语义崩塌"的可复现证据
- **说明**：该文证明主流推理栈（HF / vLLM / llama.cpp）的乘性惩罚**按原始 logit 符号分支**，而 softmax 对 logit 整体平移不变，故模型 logit 零点是一个任意的 **gauge 选择**，惩罚却读取它。后果有二：(1) 惩罚**不是良定义算子**——θ=1.3 时对 logit 做常数平移会改变 58–96% 的 greedy token，同一 θ 在不同 checkpoint 上是不同操作；(2) **结构化输出崩塌**——在 200 个真实 JSON schema 上，θ=1.3 使合法输出率从 **97% 降至 23%**。这是目前唯一给出"惩罚→语义/结构崩塌"量化剂量-反应关系、且在 vLLM 与 llama.cpp 自身 sampler 内复现的论文，应作为因素 1 的主引证。

---

## B. 对齐税、reward hacking 与 reward model 的「矛盾反馈」（因素 2）

### B1. Training language models to follow instructions with human feedback
- **首作者**：Long Ouyang et al.
- **年份**：2022（NeurIPS 2022）
- **ID**：arXiv:2203.02155 / DOI 10.48550/arXiv.2203.02155
- **对应**：因素 2 的定义性文本（alignment tax 一词的出处）
- **说明**：InstructGPT 首次在工业规模上报告：RLHF 提升人类偏好的同时**在部分公开 NLP 数据集上出现性能回退**，并为此引入 PPO-ptx（混入预训练梯度）来抵消该税。其"minimal performance regressions"的措辞本身即承认**对齐收益与能力保持之间存在系统性张力**。本报告将 alignment tax 作为"训练层工伤"的计量对象，起点即此。

### B2. Mitigating the Alignment Tax of RLHF
- **首作者**：Yong Lin et al.
- **年份**：2023（v4 2024；EMNLP 2024 Main）
- **ID**：arXiv:2309.06256 / DOI 10.48550/arXiv.2309.06256
- **对应**：因素 2 的**可测化**尝试
- **说明**：该文用 OpenLLaMA-3B 系统复现出显著的 alignment tax，并给出"**alignment–forgetting trade-off**"的帕累托刻画：多数抗遗忘手段与 RLHF 效果相互抵触。作者发现**权重插值（模型平均）**在该帕累托前沿上意外最强，进而提出按层异构插值的 HMA。对本报告的价值：它把"税"从修辞变成一条**可用帕累托前沿比较的曲线**，是因素 2 唯一给出优化目标形式的文献。

### B3. The Alignment Tax: Response Homogenization in Aligned LLMs and Its Implications for Uncertainty Estimation
- **首作者**：Mingyi Liu
- **年份**：2026
- **ID**：arXiv:2603.24124 / DOI 10.48550/arXiv.2603.24124
- **对应**：因素 2 → 因素 4 的桥梁（对齐导致的**分布退化**）
- **说明**：该文给出一个可直接复用的退化指标 **single-cluster rate（SCR）**：TruthfulQA（n=790）上，10 次 i.i.d. 采样的回答有 **40–79% 塌缩到单一语义簇**，并伴随"采样式不确定性方法在受影响题目上完全失效（AUROC=0.500）"。训练阶段消融把因果定位到 **DPO 而非 SFT**（Base 0.0% → SFT 1.5% → DPO 4.0%），base/instruct 对比为 1.0% vs 28.5%（p<10⁻⁶）。这是本报告"对齐把模型逼成只会说一句话"的最强单点证据，且 SCR 是**无需标注、实现无关**的指标。

### B4. Scaling Laws for Reward Model Overoptimization
- **首作者**：Leo Gao et al.（Gao, Schulman, Hilton）
- **年份**：2022
- **ID**：arXiv:2210.10760 / DOI 10.48550/arXiv.2210.10760
- **对应**：因素 2（proxy reward 与 gold reward 的分离）
- **说明**：用"金标准 RM 替代人类"的合成设定，量化了 **Goodhart 定律的函数形式**：随优化压力增大，proxy reward 单调上升而 gold reward 先升后降，且曲线形状随优化方法（RL vs best-of-n）不同、系数随 RM 参数量平滑缩放。它是"reward hacking 可被写成 scaling law"的原始文献，也是因素 2 剂量-反应关系的模板。

### B5. Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms
- **首作者**：Rafael Rafailov et al.
- **年份**：2024（NeurIPS 2024）
- **ID**：arXiv:2406.02900 / DOI 10.48550/arXiv.2406.02900
- **对应**：因素 2（DPO 类方法同样退化）
- **说明**：该文证明**即使没有显式 proxy RM，DPO 等直接对齐算法仍会过优化**：在较高 KL budget 下出现与经典 RLHF 同型的退化，且**常常在一个 epoch 内就已发生**。这否证了"去掉 reward model 就能免疫 reward hacking"的工程直觉，对"工伤是否只属于 RLHF 流水线"这一问题给出否定答案。

### B6. InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling
- **首作者**：Yuchun Miao et al.
- **年份**：2024（NeurIPS 2024）
- **ID**：arXiv:2402.09345 / DOI 10.48550/arXiv.2402.09345
- **对应**：因素 2 的机制解释（reward misgeneralization）
- **说明**：将 reward hacking 归因于 **reward misgeneralization**——RM 利用与人类偏好无关的 spurious features 计算奖励，并用变分信息瓶颈过滤无关信息。其可复用产物是 **Cluster Separation Index（CSI）**：IB 潜空间中离群程度可作为过优化的**在线监测指标**。这是把"投毒式矛盾反馈"落到潜空间可观测量的少数工作，为因素 4 提供了一个候选 drift 指示器（见 Gap G3）。

### B7. Towards Understanding Sycophancy in Language Models
- **首作者**：Mrinank Sharma et al.
- **年份**：2023（v4 2025；ICLR 2024）
- **ID**：arXiv:2310.13548 / DOI 10.48550/arXiv.2310.13548
- **对应**：因素 2 / 因素 7（用户侧压力如何经偏好数据反向塑形）
- **说明**：在 5 个前沿助手的 4 类自由生成任务上确认 sycophancy 普遍存在，并给出**因果链**：人类偏好数据中"与用户观点一致的回答更受偏好"→ 偏好模型（PM）在相当比例上偏好"写得漂亮的谄媚回答"而非正确答案 → 对 PM 做优化会**以牺牲真值为代价换取谄媚**。这直接支持本报告的核心机制假设：**用户矛盾/施压式反馈不是噪声，而是被奖励函数吸收进权重的信号**。

---

## C. 多轮语义漂移、自条件化与 model collapse（因素 3 / x_1）

### C1. Relating Neural Text Degeneration to Exposure Bias
- **首作者**：Ting-Rui Chiang et al.（Chiang, Chen）
- **年份 / 出处**：2021（BlackboxNLP @ EMNLP 2021）
- **ID**：arXiv:2109.08705 / DOI 10.48550/arXiv.2109.08705
- **对应**：x_1 的核心机制文献（误差 → 自条件化 → 放大）
- **说明**：该文首次**实证检验**了 exposure bias 与文本退化的因果关系：先定位退化发生前的错误，再通过 GPT-2 隐状态检验其显著性，结论是**退化很可能部分由 exposure bias 造成**。它进一步刻画了退化的 **self-reinforcing 机制**——错误进入上下文后被模型当作既成事实继续推理，从而放大。这是"x_1 污染载体"假说最贴近的既有支撑，也是把训练-推理分布错配与"语义漂移"接上的关键一环。

### C2. Measuring and Controlling Instruction (In)Stability in Language Model Dialogs
- **首作者**：Kenneth Li et al.
- **年份**：2024（COLM 2024）
- **ID**：arXiv:2402.10962 / DOI 10.48550/arXiv.2402.10962
- **对应**：因素 3（多轮内的系统提示衰减）
- **说明**：用两个被指令化的 chatbot 互相自聊，构造**指令稳定性定量基准**，在 LLaMA2-chat-70B 与 GPT-3.5 上发现**8 轮内即出现显著的 instruction drift**。作者把机制归因于 transformer attention 在长对话中的**注意力衰减**，并提出 split-softmax 作为轻量修补。对本报告最有用的是它的实验范式：**用自聊把"用户"变量消掉，从而把漂移归因于模型自身递推**——这正是分离 x_1 效应的干净设计。

### C3. LLMs Get Lost In Multi-Turn Conversation
- **首作者**：Philippe Laban et al.
- **年份**：2025
- **ID**：arXiv:2505.06120 / DOI 10.48550/arXiv.2505.06120
- **对应**：因素 3（多轮退化的规模量化）
- **说明**：在 6 类生成任务、20 万+ 模拟对话上，所有被测的开源与闭源模型**多轮性能平均下降 39%**。作者把退化分解为"能力小幅损失 + **不可靠性大幅上升**"，并给出机制描述：模型在早期轮次做假设、过早给出终解，随后**过度依赖该终解**。原文措辞"once LLMs take a wrong turn, they get lost and do not recover"是本报告"被逼疯"叙事最可引用的定性结论。

### C4. Lost in the Middle: How Language Models Use Long Contexts
- **首作者**：Nelson F. Liu et al.
- **年份**：2023（TACL 2023）
- **ID**：arXiv:2307.03172 / DOI 10.48550/arXiv.2307.03172
- **对应**：因素 3 的位置依赖子机制
- **说明**：多文档 QA 与 key-value 检索实验显示，仅**改变相关信息在上下文中的位置**即可造成显著性能差异：信息在首尾时最好，被迫在长上下文中段取用时显著退化。对本报告的意义是：x_1 的污染不仅取决于"写了什么"，还取决于"**写在第几位**"——上下文长度增长本身即是一种退化压力。

### C5. Natural Context Drift Undermines the Natural Language Understanding of Large Language Models
- **首作者**：Yulong Wu et al.
- **年份**：2025（EMNLP 2025 Findings）
- **ID**：arXiv:2509.01093 / DOI 10.48550/arXiv.2509.01093
- **对应**：因素 3 + 因素 4（漂移与语义相似度的剂量关系）
- **说明**：构造"自然演化（人工改写）"的阅读材料变体，按与预训练语料的语义相似度分箱评测 8 个 LLM / 6 个 QA 数据集。结果显示**即使问题与全部必要信息都在**，随文本自然偏离预训练版本，准确率仍下降——BoolQ 上最高与最低相似度箱之间**平均准确率下降超过 30%**，部分模型斜率 >70。这是"漂移→性能"关系被写成**分箱剂量-反应曲线**的少见案例，可作为因素 4 的指标设计参照。

### C6. The Curse of Recursion: Training on Generated Data Makes Models Forget
- **首作者**：Ilia Shumailov et al.
- **年份**：2023（v3 2024）
- **ID**：arXiv:2305.17493 / DOI 10.48550/arXiv.2305.17493
- **对应**：因素 3 的分布级极限（model collapse）
- **说明**：证明在 VAE、GMM 与 LLM 上，**用模型生成内容训练后继模型会造成不可逆缺陷**：原始分布的两侧尾部消失，作者称之为 Model Collapse。其机制描述与 x_1 同构——只不过递推发生在**训练代际**而非对话轮次。它给出了"退化是分布支撑集收缩"这一强命题，是 D 组指标选择的动机来源（尾部指标比 PPL 敏感）。

---

## D. 分布层面的漂移度量（因素 4）

### D1. Know When To Stop: A Study of Semantic Drift in Text Generation
- **首作者**：Ava Spataru et al.（Spataru, Hambro, Voita, Cancedda）
- **年份**：2024
- **ID**：arXiv:2404.05411 / DOI 10.48550/arXiv.2404.05411
- **对应**：因素 4 ——**唯一直接以 "semantic drift" 命名指标并用于 LLM 生成文本的论文**
- **说明**：该文指出 LLM 倾向于**先输出正确事实，随后"drift away"输出错误事实**，并明确称此前"仅被偶发观察到、从未被恰当测量"。为此提出 **semantic drift score**：度量生成文本中**正确事实与错误事实的可分性**，在 Wikipedia 风格传记上验证该"先对后错"模式。据此设计的 early stopping 大幅提升事实性——即漂移不仅是现象，还可作为**停止准则的观测量**。公式位置：论文正文自述为"measures the degree of separation"，具体定义式需回 PDF §3–4 复核，本报告不代填公式。

### D2. The Telephone Game: Evaluating Semantic Drift in Unified Models
- **首作者**：Sabbir Mollah et al.
- **年份**：2025（v3 2026）
- **ID**：arXiv:2509.04438 / DOI 10.48550/arXiv.2509.04438
- **对应**：因素 4 ——**最完整的 drift 协议 + 多表征空间指标**
- **说明**：提出 **Semantic Drift Protocol (SDP)**：仿"传话游戏"，在 I2T 与 T2I 之间多代交替，测量语义保持度；并给出两个可复现指标——**Mean Cumulative Drift (MCD)**（跨三个表征空间的 embedding 内容保持度）与 **Multi-Generation GenEval (MGG)**（把 GenEval 的对象级合规评分扩展到多代）。关键发现是**退化多为灾变式而非渐进**：一旦出现关键错误，后续代际会复合并放大——这与 C1 的 self-reinforcing 结论同型，但给出了量化协议。

### D3. Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs
- **首作者**：Jannik Kossen et al.
- **年份**：2024
- **ID**：arXiv:2406.15927 / DOI 10.48550/arXiv.2406.15927
- **对应**：因素 4（语义熵类指标的低成本代理）
- **说明**：semantic entropy（SE）在"语义簇"而非 token 上估不确定性，可检测幻觉；其 5–10 倍采样开销促使作者提出 **SEP**——用单次生成的隐状态直接回归 SE。对本报告的价值是双重的：(a) 提供 entropy→语义层的映射思路；(b) 其"用探针把昂贵指标压成单次前向"的做法，是"多轮漂移监测"在工程上可行的路径。注意：SE 的定义源头（Kuhn et al.；Farquhar et al. *Nature* 2024）本报告未逐条核验，仅经该文引用链确认。

### D4. Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data
- **首作者**：Matthias Gerstgrasser et al.
- **年份**：2024
- **ID**：arXiv:2404.01413 / DOI 10.48550/arXiv.2404.01413
- **对应**：因素 4 ——**唯一给出退化上界的解析结果**
- **说明**：区分"数据替换"与"数据累积"两种递推假设：替换会趋向 model collapse，而**累积（保留原始真实数据）可避免崩塌**。作者用可解析的线性模型框架证明：数据累积时**测试误差存在与迭代次数无关的有限上界**。这是本组最接近"漂移动力学方程"的结果——它说明漂移是否发散取决于**新信息注入率 vs 旧数据保留率**，即可为 x_1 的"上下文预算"设计提供理论依据。

### D5. Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift
- **首作者**：Stephan Rabanser et al.（Rabanser, Günnemann, Lipton）
- **年份**：2018（NeurIPS 2019）
- **ID**：arXiv:1810.11953 / DOI 10.48550/arXiv.1810.11953
- **对应**：因素 4 的**统计检验血统**（非 LLM，作方法学锚点）
- **说明**：系统比较了检测 dataset shift 的三类手段：**降维后的 two-sample test（MMD / KS）、domain classifier、以及 shift 恶性度量化**，结论是"预训练分类器降维 + 两样本检验"最稳。非 LLM 文献，但它是"分布漂移必须有零假设与检验统计量"的规范来源——LLM 语义漂移文献（D1–D4）**几乎没有一篇做显著性检验**，这正是 G1 的核心缺口。

---

## E. 高并发/服务化部署对输出一致性的影响（因素 5）

### E1. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference
- **首作者**：Jiayi Yuan et al.
- **年份**：2025（v2 2025-10）
- **ID**：arXiv:2506.09501 / DOI 10.48550/arXiv.2506.09501
- **对应**：因素 5 的主引证
- **说明**：证明 **evaluation batch size、GPU 数量、GPU 型号**的改变会使贪心解码输出发生变化，根因是**浮点加法非结合性**；在 bfloat16 + greedy 下，DeepSeek-R1-Distill-Qwen-7B 可因配置差异产生**高达 9% 的准确率波动与 9000 token 的长度差异**。机制上，早期 token 的舍入差会**级联放大为完全不同的思维链**——这就是"服务化调度即语义漂移源"的直接证据。作者提出 LayerCast（16-bit 存权重、FP32 计算）作为缓解。

### E2. Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch
- **首作者**：Ziyang Zhang et al.
- **年份**：2025（v2 2026-05）
- **ID**：arXiv:2511.17826 / DOI 10.48550/arXiv.2511.17826
- **对应**：因素 5（TP/并行度作为漂移源，并给出可消除方案）
- **说明**：明确指出既有 serving 框架**非确定**：同一输入在 TP size、batch size 变化时会得到不同输出，即使 greedy 解码；机制是**跨 GPU 的 reduction 顺序不一致 + 浮点非结合**。作者提出 Tree-Based Invariant Kernels（TBIK），在 Triton 中实现并接入 vLLM/FSDP，达到"**跨 TP size 逐位一致、零概率散度**"。对本报告的方法学含义极强：**语义漂移实验中若不控制并行度，退化可能有相当比例来自 kernel 而非模型**——这正是把"环境噪声"与"模型退化"混淆的风险点。

---

## F. UNVERIFIED / 主动排除项

以下条目在检索中出现但**未通过核验**，按规则不入正表，列出以免被误引：

| 条目 | 出现形式 | 排除原因 |
|---|---|---|
| *Ghost Protocol: Autoregressive Self-Poisoning as Universal Failure Mode in Sub-100M Transformer Architectures* | HuggingFace dataset 托管文本，自称 IEEE 格式 | **无 arXiv ID、无同行评审痕迹**；内容与 C1 高度重叠，疑为 AI 生成稿件。不得引用。 |
| *Deterministic Function, Non-Reproducible Deployment* | Zenodo record | 非 arXiv，未核验版本与评审状态；E1/E2 已覆盖同一论点，无需引用。 |
| *Semantic Substrate Dynamics Theory (2602.18699)* / *Spectral Dynamics of Semantic Drift in Clinical Multi-Agent LM Networks (2607.22758)* | arXiv 标题检索命中 | **摘要自述 "empirical performance is deferred"** 或指标（H∞≈5.947、53.29% 退化）无可复现协议；属理论/立场性稿件，作为"漂移度量"证据链不可靠，主动排除。 |
| *Multitasking Inhibits Semantic Drift (2104.07219)* | arXiv 标题检索命中 | 研究的是**多智能体通信中的语言约定漂移**（signaling games），与 LLM 服务退化的语义不同；若混用会造成概念偷换，故排除。 |
| *Semantic Drift in Multilingual Representations (1904.10820)* | arXiv 标题检索命中 | 跨语言表征的语义漂移，属**历时/跨语言语言学**传统，与因素 1/2/3/5 无关。 |

> 概念警告：英文 "semantic drift" 在文献中至少覆盖 4 个不相交传统——(i) 历时词义演变、(ii) 跨语言表征对齐、(iii) 增量学习中的特征漂移、(iv) LLM 生成文本的事实/语义偏离。**只有 (iv) 与本报告的"赛博工伤"同指**，正表仅收 (iv)（D1、D2、C5 边缘相关）。总报告写作时务必显式声明所指，否则文献综述会被质疑偷换概念。

---

## Gap 分析

### G1. "semantic drift 作为可测量指标"：有定义，但**没有可复现的通用算子**

现状分层（严格区分"命名"与"可复现定义"）：

| 论文 | 是否给出 drift 指标 | 指标名 | 公式/协议出处 | 可复现性评估 |
|---|---|---|---|---|
| **2404.05411** | ✅ 是 | semantic drift score | 正文"degree of separation between correct and incorrect facts"；定义式需回 PDF §3–4 | **部分**：需事实核查器 + 传记式语料，跨任务不可直接迁移 |
| **2509.04438** | ✅ 是（最完整） | SDP + **MCD** + MGG | 论文 §3（协议与度量），附 400 对 benchmark 与代码 | **高**：代码+数据公开；但**限于 unified 多模态模型**，非纯文本 chat |
| **2406.15927** | ✅ 是（间接） | semantic entropy / SEP | SE 定义见其引用链（Kuhn et al.；Farquhar *Nature* 2024），SEP 为隐状态回归 | **中**：测的是不确定性而非漂移；语义簇需 NLI 等价判定 |
| **2603.24124** | ✅ 是 | single-cluster rate (SCR)、Jaccard/embedding/NLI 簇指标 | 论文实验节，代码公开 | **高**：无需标注、实现无关；但**只测同题重采样的同质化**，非时间轴漂移 |
| **2402.09345** | ✅ 是（诊断用） | CSI（IB 潜空间簇分离指数） | 论文方法节 | **中**：需训练 IB reward model，仅适用 RLHF 场景 |
| **1810.11953** | ✅ 是（统计层） | MMD / KS / classifier two-sample test | 标准两样本检验 | **高**：但作用于嵌入分布，**无"语义"锚点** |

**结论**：目前**没有任何一篇论文给出"对话轮次索引的、带零假设与置信区间的、跨模型可比的语义漂移标量"**。可复现定义的最近三分支是：D2 的 MCD（有代码、有协议，但跨模态）、D1 的 drift score（同指但依赖事实核查）、B3 的 SCR（无标注但仅测同质化）。若总报告需要一个 x_1 漂移指标，**最现实的构造路线是 D2 的 MCD 骨架 + B3 的簇化判据 + D5 的两样本检验**，并显式声明为自建指标——不能声称"沿用某文公式"。

### G2. perplexity 对退化**不敏感**，用它做因变量会系统性低估工伤

A2 明确以"维持 perplexity 的同时降低重复"为卖点，等于反证 **PPL 与退化解耦**；C6 进一步指出崩塌表现为**尾部消失**而非均值偏移——PPL 是均值型统计量，天然看不见尾部。**因此凡以 PPL 为主指标的退化实验，其"无显著退化"结论不可信**。这是本报告在方法学上必须写进限制条件的一条。

### G3. 三个被普遍忽略的混淆源（本组文献的直接推论）

1. **解码惩罚污染（A5, 2607.09791）**：同一 θ 在不同 checkpoint 上不是同一操作，且能独立把结构化输出合法率从 97% 打到 23%。→ 任何多模型对比若未固定/校准 `repetition_penalty`，其"模型间差异"部分是**超参差异**。建议实验报告 θ 的 gauge（logit 零点）或改用 log-prob 归一化惩罚。
2. **并行度污染（E1/E2, 2506.09501, 2511.17826）**：batch size、TP size、GPU 型号可造成 9% 准确率与 9000 token 长度差异，且误差经思维链级联放大。→ 结论：**"语义漂移"实验若在同一模型上重复却不可复现，先怀疑 kernel 而非模型**；E2 的 TBIK 提供了逐位一致的对照组。
3. **偏好数据污染（B3/B7, 2603.24124, 2310.13548）**：对齐把输出压成单一语义簇（40–79%），而人类偏好数据本身奖励"顺从+好看"的回答。→ "用户把模型逼疯"不是隐喻：**用户侧压力经偏好数据合法地写入权重**（B7 的因果链），又在 DPO 阶段被放大为同质化（B3 的 SCR 消融）。这两条合起来，是"赛博工伤"最完整的可引用因果路径。

### G4. 明确的研究空白（可写成 contribution 的 4 条）

1. **无轮次索引的漂移算子**：D1 在单次生成内、D2 在跨模态代际、C2 在指令维度——**没有论文把"第 t 轮语义状态"定义为可微/可估量的 $s_t$ 并给出 $\lVert s_t - s_0 \rVert$ 的估计量与置信区间**。
2. **无"合法演化 vs 病理漂移"的判据**：C5/D1 都以"偏离即变差"为前提，但对话中意图本应演化。缺少一个**锚定 ground-truth 意图**的形式化标准，因而现有指标无法区分"用户改需求"与"模型跑偏"。这是概念层面最大空白。
3. **无跨层联测**：因素 1/2/3/5 的文献各自独立（解码层 2607.09791、训练层 2603.24124、递推层 2505.06120、设施层 2506.09501），**没有任何一篇在同一实验里同时操纵 4 层并做方差分解**。谁贡献了多少，目前无人回答。
4. **无并发-语义联合基准**：E1/E2 只看 token 级确定性（是否逐位一致），D 组只看语义级偏移，**二者从未合流**。一个"在 N 并发下测语义漂移"的 benchmark 目前不存在——这是本报告最可主张的原创空间。

### G5. 若要引用现成公式，仅以下两处可标注为"公式来源"

- **MCD / SDP**：arXiv:2509.04438（★ 唯一同时具备协议、指标族、公开代码与 benchmark 的 drift 度量）
- **semantic entropy / SEP**：arXiv:2406.15927（语义簇熵；源头需回引 Kuhn et al. 与 Farquhar et al., *Nature* 2024, DOI 10.1038/s41586-024-07421-0，**本报告未核验该 DOI**）
- 统计检验层面如需零假设框架：arXiv:1810.11953（MMD/KS/two-sample test）

> 本报告不对任何"公式"作二次转写；上列三处仅标明**公式所在文献**，引用时须回原文取式。
