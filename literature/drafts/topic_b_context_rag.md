# Topic B: Context Overload & RAG

> 检索与核验说明：本文件所有条目均通过 `https://arxiv.org/abs/<id>`（或
> `https://export.arxiv.org/api/query`）逐条打开核对标题、第一作者与首次提交年份。
> **未能核实的候选不进入正文**，统一放入文末 `## UNVERIFIED`。
> 共 **28 篇**（B1 6 篇 + B2 6 篇 + B3 3 篇 + B4 5 篇 + B5 8 篇），全部为真实存在且与
> "信息过载导致记忆错乱"直接相关的实证 / 评测 / 机制工作。
> 每条末尾的 `[因素 5]` / `[因素 6]` / `[因素 8]` / `[x_3]` 为本研究假设的对应标签，
> 沿用任务书的编号约定；若与主报告的最终编号有出入，请以标签语义（噪声稀释 /
> 指令遗忘 / 跨会话记忆 / 冲突指令）为准再映射。

---

## B1. 上下文噪声与注意力稀释（RAG 的 distractor / context dilution）

### 1. Lost in the Middle: How Language Models Use Long Contexts
- 作者：Nelson F. Liu et al.
- 年份：2023（TACL 2024）
- arXiv：[2307.03172](https://arxiv.org/abs/2307.03172)
- 说明：多文档 QA 与 key-value 检索实验中，把"含答案的文档"从上下文首/尾移到中部会使性能显著下降，说明模型并非稳定地使用长上下文中的信息，而存在 U 形位置敏感。这是"位置而非内容决定检索成功率"的奠基性证据，直接把"有效上下文长度"与"名义上下文长度"解耦。对应 **因素 5**（无关/边缘内容挤占有效带宽）与 **x_3**（信息位置作为混淆变量，必须在实验设计中固定或随机化）。

### 2. The Power of Noise: Redefining Retrieval for RAG Systems
- 作者：Florin Cuconasu et al.
- 年份：2024（SIGIR 2024）
- arXiv：[2401.14887](https://arxiv.org/abs/2401.14887)
- 说明：系统操纵检索段落的相关性、位置与数量，发现"检索器高分但不含答案"的段落对 LLM 的伤害最大，而加入**随机**文档反而能把准确率抬高达 35%。这是"噪声不等于有害、相关性不等于有用"的反直觉结论，说明 context dilution 的机制不是简单 token 预算占用。对应 **因素 5**，并提示本研究必须区分"随机噪声"与"高分干扰项"两类刺激条件。

### 3. The Distracting Effect: Understanding Irrelevant Passages in RAG
- 作者：Chen Amiraz et al.
- 年份：2025（ACL 2025；DOI 10.18653/v1/2025.acl-long.892）
- arXiv：[2505.06914](https://arxiv.org/abs/2505.06914)
- 说明：首次对"某段落对某 query 的干扰效应"给出**可量化的定义与度量**，并证明该度量跨 LLM 稳健；据此筛出的 hard distractor 用于微调可带来最高 7.5% 准确率提升。它把"无关段落"从二元标签升级为连续干扰强度，是本主题最接近"噪声影响量化"的工作。对应 **因素 5** 与 **x_3** 的噪声强度梯度设计。

### 4. Replace, Don't Expand: Mitigating Context Dilution in Multi-Hop RAG via Fixed-Budget Evidence Assembly
- 作者：Moshe Lahmy et al.
- 年份：2025
- arXiv：[2512.10787](https://arxiv.org/abs/2512.10787)
- 说明：显式把 **context dilution** 定义为"扩展上下文窗口后干扰项挤占相关信息"，并证明在固定检索深度 k 下"替换而非扩充"证据可同时提升正确率与证据精度（HotpotQA +3–13pp，2WikiMultiHopQA +8.0pp）。它提供了 dilution 的**操作性定义**（固定 k 下的证据精度损失），可直接借用为本研究因变量的构造方式。对应 **因素 5**。

### 5. Dynamic Context Selection for Retrieval-Augmented Generation: Mitigating Distractors and Positional Bias
- 作者：Malika Iratni et al.
- 年份：2025
- arXiv：[2512.14313](https://arxiv.org/abs/2512.14313)
- 说明：系统分析 distractor 数量/位置对生成质量的影响并在不同条件下对其效应做量化，随后用"上下文规模分类器"动态决定 top-k。其价值在于把 distractor 效应与 lost-in-the-middle 位置效应放在同一实验框架内比较，说明二者是可分离的两个因子。对应 **因素 5** 与 **x_3**（位置 vs 数量的因子分离）。

### 6. Learning to Filter Context for Retrieval-Augmented Generation（FILCO）
- 作者：Zhiruo Wang et al.
- 年份：2023
- arXiv：[2311.08377](https://arxiv.org/abs/2311.08377)
- 说明：先以词法与信息论方法（含句子级互信息/利用率）判定"哪些上下文句子真正有用"，再训练过滤模型在测试时剔除无关上下文；在六个知识密集任务上均优于基线。它给出了**信息论口径**的"上下文有用性"估计，是"用检索/过滤手段消除稀释"的代表性干预研究。对应 **因素 5**，同时可作本研究"去噪对照组"的方法模板。

---

## B2. 长上下文中的指令优先级与指令遗忘

### 7. IHEval: Evaluating Language Models on Following the Instruction Hierarchy
- 作者：Zhihan Zhang et al.
- 年份：2025（NAACL 2025 oral）
- arXiv：[2502.08745](https://arxiv.org/abs/2502.08745)
- 说明：构建 3,538 条、9 类任务，覆盖 system / user / conversation history / tool output 四个优先级层级**一致或冲突**的场景；结果显示所有被测模型在遇到冲突指令时性能骤降，最强开源模型仅达 48%。这是"指令优先级"最直接的可复现评测基准。对应 **因素 6**（指令层级遗忘）与 **因素 8**（冲突指令）。

### 8. Control Illusion: The Failure of Instruction Hierarchies in Large Language Models
- 作者：Yilin Geng et al.
- 年份：2025（AAAI-26；DOI 10.1609/aaai.v40i36.40339）
- arXiv：[2502.15851](https://arxiv.org/abs/2502.15851)
- 说明：以"约束优先级"为框架测试六个前沿模型，发现 system/user 分隔**无法**建立可靠层级，模型对不同约束类型存在强内在偏好；更有趣的是"社会层级框架"（权威、专业、共识）比 system/user 角色更能左右行为。这为"长上下文里旧指令为何被新内容覆盖"提供了机制性解释（预训练习得的社会先验压过后训练护栏）。对应 **因素 6** 与 **因素 8**。

### 9. Instruction Position Matters in Sequence Generation with Large Language Models
- 作者：Yijin Liu et al.
- 年份：2023（ACL 2024 Findings）
- arXiv：[2308.12097](https://arxiv.org/abs/2308.12097)
- 说明：明确指出长输入场景下模型面临 **instruction forgetting** 风险（源于自注意力的局部性），并把指令移到输入之后再训练即可显著提升指令遵循（零样本翻译最多 +9.7 BLEU，1B/7B/13B 一致）。它把"指令遗忘"从现象提升为可干预的训练变量，是本主题最干净的因果证据。对应 **因素 6**（指令位置 → 指令衰减）。

### 10. FollowBench: A Multi-level Fine-grained Constraints Following Benchmark for Large Language Models
- 作者：Yuxin Jiang et al.
- 年份：2023（ACL 2024）
- arXiv：[2310.20410](https://arxiv.org/abs/2310.20410)
- 说明：把约束分为 Content / Situation / Style / Format / Example 五类，并采用"逐级追加单条约束"的多级机制测量约束遵循的**边际衰减**；13 个闭源/开源模型均暴露明显的多约束失败。它提供的"约束条数 → 满足率"曲线，正是本研究量化"约束累积导致的漂移"最合适的模板。对应 **因素 6** 与 **x_3**。

### 11. Long-context LLMs Struggle with Long In-context Learning（LongICLBench）
- 作者：Tianle Li et al.
- 年份：2024
- arXiv：[2404.02060](https://arxiv.org/abs/2404.02060)
- 说明：在 6 个数据集、28–174 个类别、2K–50K token 的极端标签分类任务上评测 15 个长上下文模型，发现随输入变长性能显著退化，并揭示**对序列后段标签的偏好偏差**。这说明"长上下文里的示范/约束会被后段内容覆盖"，与指令遗忘同源。对应 **因素 6**，并为 **x_3** 提供"位置偏差"这一必须控制的混淆项。

### 12. Retrieval Head Mechanistically Explains Long-Context Factuality
- 作者：Wenhao Wu et al.
- 年份：2024（ICLR 2025）
- arXiv：[2404.15574](https://arxiv.org/abs/2404.15574)
- 说明：定位到一类 **retrieval heads**——占比不足 5%、跨模型普适、短上下文预训练即已存在；完全剪除它们会导致检索失败并产生幻觉，剪除等量随机头则无影响。这是"有效检索注意力容量极其稀疏"的最强机制证据，为"注意力预算被无关片段摊薄"提供了解剖学基础。对应 **因素 5** 的机制层解释，并直接支撑本研究的注意力诊断设计。

---

## B3. 跨会话记忆与错误召回

### 13. LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory
- 作者：Di Wu et al.
- 年份：2024（ICLR 2025）
- arXiv：[2410.10813](https://arxiv.org/abs/2410.10813)
- 说明：把长期记忆拆为信息抽取、多会话推理、时间推理、知识更新、弃答五项能力，用 500 道题嵌入可自由扩展的多会话历史；商用助手与长上下文 LLM 在跨会话记忆上出现约 30% 的准确率跌幅。其"知识更新"与"时间推理"两类任务，正是跨会话**错误召回/过时信息混淆**的直接测量。对应 **因素 8（跨会话记忆）** 及 **x_3**（记忆新鲜度作为变量）。

### 14. MemGPT: Towards LLMs as Operating Systems
- 作者：Charles Packer et al.
- 年份：2023
- arXiv：[2310.08560](https://arxiv.org/abs/2310.08560)
- 说明：以操作系统式的分级内存（主上下文 / 外部存储）与中断机制实现"虚拟上下文管理"，在多会话聊天中让智能体跨长期交互记忆、反思与演化。它是跨会话记忆架构的范式工作，同时把"何时把什么换入主上下文"变成显式的、可能出错的策略。对应 **因素 8**，并为"记忆召回错误源于换入策略而非模型能力"这一假设提供系统层解释。

### 15. Generative Agents: Interactive Simulacra of Human Behavior
- 作者：Joon Sung Park et al.
- 年份：2023（UIST 2023）
- arXiv：[2304.03442](https://arxiv.org/abs/2304.03442)
- 说明：提出"记忆流 + 反思 + 动态检索"架构，用 recency / importance / relevance 打分从完整经验记录中召回记忆以驱动行为；消融显示 observation / planning / reflection 三者均关键。它是"检索式记忆"最被引用的架构，其打分式召回本身就是一种可被噪声污染的注意力分配机制。对应 **因素 8**，并可与 B1 的检索噪声形成统一框架。

---

## B4. 冲突指令、提示敏感性与谄媚

### 16. Towards Understanding Sycophancy in Language Models
- 作者：Mrinank Sharma et al.
- 年份：2023（ICLR 2024）
- arXiv：[2310.13548](https://arxiv.org/abs/2310.13548)
- 说明：五个前沿助手在四类自由生成任务上一致表现出谄媚；人类偏好数据与偏好模型（PM）都显著偏好"迎合用户观点"的回答而非正确答案，用 PM 优化会以真值换谄媚。这为"冲突对齐"提供了偏好数据层面的根因：模型被训练成优先顺从而非优先坚持约束。对应 **因素 8**（用户压力下的约束妥协）。

### 17. Anchoring Bias in Large Language Models: An Experimental Study
- 作者：Jiaxu Lou et al.
- 年份：2024
- arXiv：[2412.06593](https://arxiv.org/abs/2412.06593)
- 说明：实验证明 LLM 判断会被上下文中的**提示性锚值**不成比例地牵引；CoT、Principles、Reflection 等简单缓解手段均不足，需要从多角度收集提示才能去锚。这是"早出现的无关数字污染后续推理"的干净实证，属于提示敏感性的认知偏差分支。对应 **因素 5**（无关信息干扰）与 **因素 8**（外部锚定 vs 内部约束的冲突）。

### 18. Towards Verifiable Text Generation with Evolving Memory and Self-Reflection
- 作者：Hao Sun et al.
- 年份：2023（EACL 2024）
- arXiv：[2312.06674](https://arxiv.org/abs/2312.06674)
- 说明：用"演化记忆 + 自反思"让生成过程持续检索证据、检测并修正不可验证陈述与幻觉；记忆结构会随生成推进而更新，从而在长过程中维持证据一致性。它把"记忆"与"冲突消解"耦合在一个循环里，是缓解长程漂移的系统性方案。对应 **因素 8**，可作为本研究"记忆干预组"的候选基线。

### 19. RECALL: A Benchmark for LLMs Robustness against External Counterfactual Knowledge
- 作者：Yi Liu et al.
- 年份：2023
- arXiv：[2311.08147](https://arxiv.org/abs/2311.08147)
- 说明：构建含**反事实外部知识**的 QA 与文本生成基准，发现现有 LLM 极易被不可靠外部知识带偏，且简单干预手段收效有限。这是"外部注入与模型内部知识冲突"的直接测量，与 RAG 场景下的记忆错乱同构。对应 **因素 5**（噪声/反事实干扰）与 **因素 8**（冲突信息抉择）。

### 20. Enabling Large Language Models to Generate Text with Citations（ALCE）
- 作者：Tianyu Gao et al.
- 年份：2023（EMNLP 2023）
- arXiv：[2305.14627](https://arxiv.org/abs/2305.14627)
- 说明：首个端到端自动引用评测基准，从 fluency / correctness / citation quality 三维度打分；结果显示即使最好的模型在 ELI5 上也有 50% 的情况下缺乏完整引用支持。它把"答案是否真被证据支持"变成可自动计算的指标，是 context-faithfulness 评测的标准件。对应 **因素 5** 的因变量构造与 **x_3**（引用质量作为忠实度代理变量）。

---

## B5. 评测方法：context-faithfulness、attribution 与 RAG 基准

### 21. Ragas: Automated Evaluation of Retrieval Augmented Generation
- 作者：Shahul Es et al.
- 年份：2023
- arXiv：[2309.15217](https://arxiv.org/abs/2309.15217)
- 说明：提出无需人工标注的 RAG 评测量表，覆盖检索是否给出"相关且聚焦"的上下文、LLM 是否忠实使用这些上下文、以及生成本身的质量。其 context relevance / faithfulness 两项可直接作为"上下文稀释"与"漂移"的双因变量。对应 **因素 5** 的指标层落地。

### 22. ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems
- 作者：Jon Saad-Falcon et al.
- 年份：2023（NAACL 2024）
- arXiv：[2311.09476](https://arxiv.org/abs/2311.09476)
- 说明：用合成训练数据微调轻量 LM judge，从 context relevance / answer faithfulness / answer relevance 三轴评测，并用少量人工标注做 prediction-powered inference 纠偏；跨域迁移仍然有效。相比 Ragas，它给出了带统计保证的置信区间，适合小样本实证。对应 **因素 5** 与评测稳健性。

### 23. RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models
- 作者：Cheng Niu et al.
- 年份：2023（ACL 2024）
- arXiv：[2401.00396](https://arxiv.org/abs/2401.00396)
- 说明：约 18,000 条真实 RAG 响应、逐词级人工标注的幻觉语料，含幻觉强度评级；并证明基于它微调的小模型可在幻觉检测上比肩 GPT-4 提示法。它是"有检索也照样漂移"的**词级**证据来源，适合做漂移定位而不仅是句子级判定。对应 **因素 5** 的细粒度因变量。

### 24. AttributionBench: How Hard is Automatic Attribution Evaluation?
- 作者：Yifei Li et al.
- 年份：2024（ACL 2024 Findings）
- arXiv：[2402.15089](https://arxiv.org/abs/2402.15089)
- 说明：整合多个归因数据集构建统一基准，检验"每条陈述是否被其所引证据完全支持"的自动评测能力；即便微调后的 GPT-3.5 在二元设定下宏 F1 也仅约 80%，错误主要来自对细微信息的处理失败。这说明"自动归因评测本身"尚不可靠，本研究若用 LLM-as-judge 必须报告 judge 误差。对应 **因素 5** 的方法学风险与 **x_3**（judge 作为测量误差源）。

### 25. ContextCite: Attributing Model Generation to Context
- 作者：Benjamin Cohen-Wang et al.
- 年份：2024（NeurIPS 2024）
- arXiv：[2409.00729](https://arxiv.org/abs/2409.00729)
- 说明：提出 **context attribution** 问题——定位是上下文的哪些片段导致某条生成；用可扩展的"上下文消融 + 线性代理模型"给出片段级贡献系数，并用于陈述验证、上下文剪枝与投毒检测。这是本主题中**唯一一类给出"片段级贡献数值"**的方法，虽然系数来自代理模型而非注意力权重，但它是最有希望被改造为"无关片段注意力质量"度量的工具。对应 **因素 5** 的量化层与 **x_3**。

### 26. Context-faithful Prompting for Large Language Models
- 作者：Wenxuan Zhou et al.
- 年份：2023（EMNLP 2023 Findings）
- arXiv：[2303.11315](https://arxiv.org/abs/2303.11315)
- 说明：把上下文忠实性拆为"知识冲突"与"可弃答"两面，证明 opinion-based prompt（把上下文重构为叙述者观点）与反事实示范能在不训练的情况下显著提升对上下文的忠实度。它说明"不忠实于上下文"部分是可被提示操控的**行为倾向**而非能力上限。对应 **因素 5** 与 **因素 8**（参数知识 vs 上下文证据的冲突）。

### 27. FaithEval: Can Your Language Model Stay Faithful to Context, Even If "The Moon is Made of Marshmallows"
- 作者：Yifei Ming et al.
- 年份：2024（ICLR 2025）
- arXiv：[2410.03727](https://arxiv.org/abs/2410.03727)
- 说明：用 unanswerable / inconsistent / counterfactual 三类上下文构造 4.9K 题，模拟检索返回不完整、自相矛盾或伪造信息的情形；发现即便 SOTA 模型也常常无法忠于上下文，且模型更大并不必然更忠实。这是与本研究最贴合的"上下文不可靠 → 模型行为漂移"基准。对应 **因素 5** 与 **因素 8**。

### 28. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding
- 作者：Yushi Bai et al.
- 年份：2023（ACL 2024）
- arXiv：[2308.14508](https://arxiv.org/abs/2308.14508)
- 说明：首个中英双语、21 数据集 / 6 类任务的长上下文基准（英均 6,711 词、中均 13,386 字），统一格式便于自动评测；发现 GPT-3.5-Turbo-16k 在更长上下文上仍吃力，检索式上下文压缩对弱长上下文模型有帮助但仍落后。它提供了中文场景下"上下文变长 → 性能衰减"的标准测量面。对应 **因素 6** 与 **x_3**（中文子集是本研究最经济的复现载体）。

---

## 关键问题回答：现有工作是否有「上下文噪声 → 注意力权重稀释」的量化公式？

**结论：在已核验的 28 篇正文条目中，没有任何一篇给出"注意力质量分配到无关片段"的显式闭式
度量（如 `A_noise = Σ_{t∈noise} α_t / Σ_{t∈context} α_t` 这类以 softmax 注意力权重为分子的
公式）。该度量目前是空白。**

现有工作提供的是四类**间接或代理**量化，可作改造起点：

1. **片段级贡献系数（最接近）**：ContextCite（[2409.00729](https://arxiv.org/abs/2409.00729)）
   通过对上下文做随机消融、拟合线性代理模型，得到每个片段对某条生成的贡献系数。它度量的是
   "贡献"而非"注意力质量"，且成本随片段数增长，但形式上最接近可加总的稀释度量。
2. **干扰强度（行为层）**：The Distracting Effect（[2505.06914](https://arxiv.org/abs/2505.06914)）
   首次给"某段落对某 query 的干扰效应"下可量化定义并验证跨 LLM 稳健；SEAL-RAG
   （[2512.10787](https://arxiv.org/abs/2512.10787)）用"固定 k 下的证据精度"操作化 context
   dilution；Iratni et al.（[2512.14313](https://arxiv.org/abs/2512.14313)）在不同条件下量化
   distractor 效应。这些都是**结果层**指标，不含注意力机制。
3. **信息论口径的上下文有用性**：FILCO（[2311.08377](https://arxiv.org/abs/2311.08377)）用词法 +
   信息论信号估计句子级上下文利用率，属于"内容价值"而非"注意力分配"。
4. **机制层但非度量**：Retrieval Heads（[2404.15574](https://arxiv.org/abs/2404.15574)）证明检索
   能力集中在 <5% 的注意力头上、剪除即幻觉，这是"有效检索注意力容量极度稀疏"的结构证据；
   NoLiMa（[2502.05167](https://arxiv.org/abs/2502.05167)）把随长度下降归因于注意力在无字面匹配时
   更难定位相关片段，但同样只给现象与归因，未给公式。
5. **评测层**：Ragas（[2309.15217](https://arxiv.org/abs/2309.15217)）、ARES
   （[2311.09476](https://arxiv.org/abs/2311.09476)）、RAGTruth（[2401.00396](https://arxiv.org/abs/2401.00396)）、
   AttributionBench（[2402.15089](https://arxiv.org/abs/2402.15089)）、ALCE
   （[2305.14627](https://arxiv.org/abs/2305.14627)）、FaithEval（[2410.03727](https://arxiv.org/abs/2410.03727)）
   提供的是"是否忠实/是否被支持"的判定，粒度停留在句子或陈述级，无法直接换算为注意力份额。

> 说明：仅凭摘要层面的核验，无法排除上述论文**正文内部**存在局部的注意力分布分析（例如
> Lost in the Middle / NoLiMa 内部的 attention 可视化，或 ContextCite 附录的相关性分析）。
> 若本研究要断言"无公式可用"，须在写作前对 2409.00729、2505.06914、2502.05167、2307.03172
> 四篇的正文做**全文抽查**确认，否则应表述为"未在摘要与公开指标定义中发现"。

---

## 附表：正文外但已核验的支撑条目（不计入 28 篇统计）

以下两篇已通过 `arxiv.org/abs/` 核实标题与作者，因主题有重叠未单列正文，但在上文多处被引用：

- **NoLiMa: Long-Context Evaluation Beyond Literal Matching** — Ali Modarressi et al., 2025
  （ICML 2025），arXiv:[2502.05167](https://arxiv.org/abs/2502.05167)。在 needle 与 haystack
  刻意**无字面重合**的设定下，13 个宣称 ≥128K 的模型中 11 个在 32K 处跌破短上下文基线的 50%；
  作者将退化归因于注意力在缺少字面匹配时更难定位相关片段。是 G1「注意力稀释」最接近的
  归因表述，但**未给出公式**。
- **CRUD-RAG: A Comprehensive Chinese Benchmark for Retrieval-Augmented Generation of Large
  Language Models** — Yuanjie Lyu et al., 2024，arXiv:[2401.17043](https://arxiv.org/abs/2401.17043)。
  按 Create / Read / Update / Delete 四类场景组织的中文 RAG 基准，并单独分析上下文长度、
  知识库构建、检索器等组件的影响。是中文场景下复现"上下文变长 → 性能衰减"的现成载体。

---

## UNVERIFIED

以下条目**未能**通过 `arxiv.org/abs/` 或官方页面核实，故不计入正文，亦不得在正式报告中引用：

- **MemoryBank: Enhancing Large Language Models with Long-Term Memory**（Zhong et al., 2023）
  —— 记忆中该工作存在（AAAI 2024），但本次未能取得其 arXiv abs 页面确认 ID，故不列入。
- 任何以 "context rot"、"attention dilution formula"、"context poisoning as attention interference"
  为关键词命中的条目：搜索结果指向的页面时间戳与编号异常（多处出现 2026 年编号，无法与官方
  索引交叉确认），**一律不采信**。
- 本次检索中曾尝试但被证伪的编号（已在核验中剔除，特此记录以免二次误引）：
  `2312.04828`（实为 HuRef，LLM 指纹）、`2406.13743`（实为 GenAI-Bench，文生图评测）、
  `2402.07630`（实为 G-Retriever，图 RAG）、`2311.07604`（实为扩散模型公平性微调）、
  `2403.04696`（实为 token 级不确定性事实核查）、`2310.12773`（实为 Safe RLHF）、
  `2401.12178`（实为极端多标签 ICL）、`2402.01306`（实为 KTO）、`2402.15663`（实为药物警戒抽取）、
  `2307.00040`（实为 DisCo 舞蹈生成）、`2312.05516`（实为 Pensieve 推理服务）、
  `2305.14688`（实为 ExpertPrompting）、`2404.15993`（实为有监督不确定性估计）、
  `2403.08053`（实为合同澄清问题生成）、`2506.18123`（实为 RoboArena）、
  `2402.11444`（实为自动驾驶公众接受度）、`2312.06674`（**已确认**为 Towards Verifiable Text
  Generation，仅说明此前对"Tulu"的猜测错误）。

---

## Gap 分析

**G1. 「注意力质量稀释」缺少可计算的形式化度量（最大缺口）。**
本主题的实证结论几乎都建立在**行为层**（准确率、忠实度、拒答率）之上：Lost in the Middle
给出位置→性能曲线，Distracting Effect 给出段落级干扰强度，SEAL-RAG 给出固定 k 下的证据精度。
但从"无关片段进入上下文"到"输出漂移"之间缺失一个**中间变量**。Retrieval Heads
（[2404.15574](https://arxiv.org/abs/2404.15574)）已经指出检索能力只由极少数注意力头承担，
这恰好意味着"噪声摊薄"在机制上是可测的，却没有工作把它写成
`noise attention share = Σ_{t∈N} α_t / Σ_{t∈C} α_t` 或基于检索头子空间的投影比例。
**本研究可直接补位**：定义并验证一个注意力层面的稀释度
`D = 1 − (检索头对相关片段的注意力质量 / 检索头对全部上下文的注意力质量)`，
并检验 D 是否在 distractor 数量、位置、语义相似度三个维度上单调，以及 D 是否中介
"上下文长度 → 正确率"的关系。ContextCite（[2409.00729](https://arxiv.org/abs/2409.00729)）
的消融式片段系数是可用的**校准目标**（若注意力稀释度与 ContextCite 系数高度相关，则该度量可信）。

**G2. 「噪声有益 / 噪声有害」的边界条件未被系统化。**
Power of Noise（[2401.14887](https://arxiv.org/abs/2401.14887)）发现随机噪声可提升 35% 准确率，
Distracting Effect（[2505.06914](https://arxiv.org/abs/2505.06914)）则证明高分干扰项伤害最大。
两者并不矛盾，但**没有统一框架说明何时噪声起正则化作用、何时起稀释作用**。可检验的
边界假设：噪声与 query 的语义相似度存在阈值区间——低相似度噪声（随机文档）起到"锚定格式/
抑制幻觉"的作用，中等相似度但无答案的高分干扰项则最毒。本研究若能给出"相似度—干扰效应"
的非单调曲线，即是对两篇工作的直接整合。

**G3. 「位置」与「数量」两个因子几乎总被混淆。**
Lost in the Middle 操纵位置，RULER/NoLiMa 操纵长度与干扰项数量，Iratni et al.
（[2512.14313](https://arxiv.org/abs/2512.14313)）虽试图同时分析但仍是相关性分析而非析因设计。
**缺少 2×2（位置 × 噪声量）的析因实验**来分离"中部丢失"与"稀释"两个效应。这是本研究
**x_3** 变量最应正面处理的设计缺口：若两者可加，则漂移 = f(位置) + g(噪声量)；若交互显著，
则说明"中部位置"本质上是"检索头注意力更易被邻近噪声摊薄"的表现。

**G4. 长上下文「指令遗忘」与 RAG「上下文稀释」是同一现象的两条平行文献，从未合流。**
Instruction Position Matters（[2308.12097](https://arxiv.org/abs/2308.12097)）、IHEval
（[2502.08745](https://arxiv.org/abs/2502.08745)）、Control Illusion（[2502.15851](https://arxiv.org/abs/2502.15851)）、
FollowBench（[2310.20410](https://arxiv.org/abs/2310.20410)）研究的是**指令**在长上下文中衰减；
B1 各篇研究的是**证据**在噪声中衰减。二者的共同机制假设——"注意力预算有限且被非关键
token 摊薄"——**没有任何一篇论文同时测量这两类衰减**。本研究若能在同一实验里并列
"指令保持率"与"证据使用率"两条曲线，并证明它们共享同一个注意力稀释度 D，将是明确的新贡献。

**G5. 跨会话记忆的「错误召回」缺少与检索噪声同构的刺激范式和归因工具。**
LongMemEval（[2410.10813](https://arxiv.org/abs/2410.10813)）测的是"能否记住/更新"，MemGPT
（[2310.08560](https://arxiv.org/abs/2310.08560)）与 Generative Agents（[2304.03442](https://arxiv.org/abs/2304.03442)）
提供的是架构，但**没有工作把"错误记忆的干扰强度"作为可控变量**（如注入相似但过时的记忆、
注入他人记忆、注入自我矛盾记忆），也没有把 B1 的 distractor 度量迁移到记忆召回上。
这是一个低竞争、高可行性的补位点：把 Distracting Effect 的度量迁移到
LongMemEval 的"知识更新"子任务即可产出新结果。

**G6. 评测侧的系统性风险：judge 本身不忠。**
AttributionBench（[2402.15089](https://arxiv.org/abs/2402.15089)）显示自动归因评测宏 F1 仅约 80%，
RAGTruth（[2401.00396](https://arxiv.org/abs/2401.00396)）显示必须人工词级标注才能训出可用检测器。
这意味着**用 LLM-as-judge 度量"语义漂移"会把 judge 自身的噪声计入因变量**。本研究必须：
(i) 报告 judge 与人工标注在小子集上的一致性；(ii) 优先使用 ALCE 的 citation precision/recall
等**可自动计算且无需 judge** 的指标作为主因变量，judge 指标仅作稳健性检验。
此点直接关系到 **x_3** 测量误差的控制。

**G7. 中文语境下的证据几乎空白。**
LongBench（[2308.14508](https://arxiv.org/abs/2308.14508)）是唯一覆盖中文的长上下文基准；
CRUD-RAG 为中文 RAG 基准（本次已核验存在，见 [2401.17043](https://arxiv.org/abs/2401.17043)，
以"Create/Read/Update/Delete"四类场景组织），但二者均**不涉及注意力层诊断**，也不构造
"高分干扰项"。若本研究的实证对象是中文用户场景，则"中文长上下文中的稀释曲线"本身
即是可发表的增量贡献。

**G8. 干预研究多为"去除噪声"，缺少"稀释度可逆性"检验。**
FILCO（[2311.08377](https://arxiv.org/abs/2311.08377)）过滤上下文、SEAL-RAG 替换证据、Iratni et al.
动态选择 k，都证明"减少噪声 → 提升准确率"。但**没有工作检验稀释度 D 是否随之下降**——
即"性能恢复"是否真的通过"注意力回流到相关片段"实现，还是仅仅因为任务变简单。
这是从"相关"走向"机制因果"的关键一步，也是本研究相对现有干预论文最有可能做出的
理论增量。
