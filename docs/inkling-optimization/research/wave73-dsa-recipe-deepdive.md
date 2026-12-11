# wave73:稀疏路由训练配方一手文献深挖(DSA/NSA/Switch/STE/新颖性威胁)

- 日期:2026-12-07
- 服务对象:loom v7 stage-2 设计稿(loom-v7-stage2-design.md)§3/§4 修订
- 核验纪律:所有引用均为本机下载 arXiv PDF 原文逐句摘录,标注 arXiv 编号 + 章节 + 原文句子;未在原文读到的内容一律标"未查到",不转述博客。

---

## 1. DeepSeek NSA / DSA 的 sparse 训练配方

### 1.1 NSA(arXiv 2502.11089)

**原文证据**(§3.3.2 Token Selection;§3.3.3;§4.1):

- 重要性分数不来自独立 router,而是复用压缩分支的注意力分数:
  > "Computing block importance scores could introduce significant overhead. Fortunately, the attention computation of compression tokens produces intermediate attention scores that we can leverage to induce selection block importance scores"(§3.3.2,Eq. 8-10)
- top-n 硬选择确实存在(与 v7 同形):
  > "After obtaining the selection block importance scores, We retain tokens within the top-n sparse blocks ranked by block importance scores"(§3.3.2,Eq. 11)
- 但训练是全程端到端预训练,无两阶段、无 KL、无 warmup 期冻结:
  > "(2) We enable end-to-end training, reducing pretraining computation without sacrificing model performance."(abstract)
  > "Both Full Attention and sparse attention models are pretrained on 270B tokens of 8k-length texts, followed by continued training and supervised fine-tuning on 32k-length texts"(§4.1)
- 选择分支的梯度通路设计:选择本身是离散的,但重要性分数由 compression attention softmax 导出,反向传播经压缩 MLP φ 流动——即"打分器自身就是被 attention 训练的模块",不需要 STE。
- 防 shortcut 的结构性设计(对 v7 直接相关):
  > "In attention mechanisms, local patterns typically adapt faster and can dominate the learning process, potentially preventing the model from effectively learning from compression and selection tokens. To address this issue, we introduce a dedicated sliding window branch…we provide independent keys and values for three branches."(§3.3.3)
- 具体参数:compression block l=32,stride d=16,selection block l'=64,selected block count n=16(与 v7 top-16 同量级),sliding window w=512(§4.1)。
- 未查到:任何 auxiliary loss、任何探索噪声、任何温度退火。NSA 全篇无 router noise / aux balancing 字样。

**对 v7 的可执行翻译**:

1. NSA 的零 STE 配方 = "打分器就是某个被 LM loss 直接训练的注意力通路"。v7 无法直抄(我们的 router 不存在这样的天然通路),但 DSA(下条)解决了同样的问题且适用于 post-hoc continued training,优先级高于 NSA。
2. n=16 块数与 v7 top-16 同量级,可作为选择预算的先验合理性佐证(注意 NSA 的 16 是"块"不是实体,报告里别混用)。
3. sliding-window 独立分支的教训可映射到 v7:如果存在"总是容易被选"的实体类型(如 pass-0 原始流),应考虑把它移出候选集做固定保底,而不是让 router 学"永远选它"——否则会挤占学习信号(置信度:中,类比迁移)。

**置信度**:高(原文逐句)。不确定点:NSA 是 pretrain-from-scratch 设定,对 post-hoc adapter 的直接适用性弱于 DSA。

### 1.2 DeepSeek-V3.2 / DSA(arXiv 2512.02556)

**原文证据**(§2.1.1 Continued Pre-Training,全节):

- 两阶段结构,第一阶段:
  > "Dense Warm-up Stage. We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the t-th query token, we first aggregate the main attention scores by summing across all attention heads. This sum is then L1-normalized along the sequence dimension to produce a target distribution p_{t,:}. Based on p_{t,:}, we set a KL-divergence loss as the training objective of the indexer: L_I = Σ_t D_KL(p_{t,:} || Softmax(I_{t,:})). (Eq. 3)"
  > "For warm-up, we use a learning rate of 10⁻³. We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens."
- 第二阶段:
  > "Sparse Training Stage. Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set S_t: L_I = Σ_t D_KL(p_{t,S_t} || Softmax(I_{t,S_t})). (Eq. 4)"
  > "It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L_I, while the optimization of the main model is according to only the language modeling loss."
  > "In this sparse training stage, we use a learning rate of 7.3×10⁻⁶, and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens."
- indexer 架构:I_{t,s} = Σ_j w_{t,j}·ReLU(q_{t,j}·k_s),少数头、可 FP8、ReLU 激活 "for throughput consideration"(§2.1)。
- 未查到:任何 auxiliary balancing loss、任何探索噪声(Gumbel/temperature/jitter 在 DSA 部分均无)。DSA 的 router 对齐完全靠 KL,探索性问题由 warmup 期 dense 参照自然解决。
- 后训练(post-training)也全程稀疏,与稀疏续训同法(§3 首句)。

**对 v7 的可执行翻译**(全篇最重要的配方迁移):

| DSA 元素 | v7 对应物 | 落地动作 |
|---|---|---|
| freeze 主干 + dense warmup 1000 步 | v7 是 post-hoc adapter,主干本来就冻着 | warmup 期保持 dense 前向(现设计已如此),W 从 50 步上调——DSA 用 1000 步/2.1B token;v7 规模小但选择空间也小,建议 W>=200,确认轮做 W∈{50,200,500} 单维扫描 |
| KL:target = 跨头求和后 L1 归一化的主注意力分布 | v7 无单一"主注意力",但 dense softmax router 质量分布 q_dense 可直接作 target | v7 应增加显式 KL 项:L_idx = Σ D_KL(sg[q_dense] ‖ q_router)(target 侧 detach),替代或叠加于"纯 task 梯度经 λ_open 路径"。这比现稿"不加 KL"的注释更忠实于 DSA——现稿注释的理由("不存在独立于 router 的 dense 参照")在 warmup 期不成立:warmup 期前向就是 dense,dense softmax 本身就是参照 |
| 第二阶段 KL 只在 selected set 上算 | top-16 选中实体子集 | phase 2 的 KL 只覆盖 top-16 选中实体:D_KL(p_{t,S} ‖ softmax(I_{t,S})),归一化都在 S 内做。这给 STE 之外一条干净的 router 梯度通路,显著降低对 STE 的依赖 |
| detach indexer input | router 输入 hidden state detach | v7 同样应 detach router 输入,防止 router 梯度回流污染已冻结主干的统计;task loss 只训练 write 端/主适配参数,router 只吃 KL(置信度:高,DSA 原文明确) |
| warmup LR 10⁻³,sparse 期 7.3e-6 | — | warmup 期 router 用大 LR(1e-3 级),joint 期大幅下调;两个数量级落差是配方的一部分,不是细节 |
| 无探索噪声 | σg0=0.5 Gumbel(现稿) | 威胁:DSA/NSA 均无噪声,且 ST-MoE 证明噪声伤质量(§2.2)。建议 σg0 降为 0.1 或默认关闭,温度退火保留(温度不是噪声,是分布整形) |

**置信度**:高(逐句核验)。不确定点:DSA 的 indexer 是 sequence 轴打分,v7 是深度轴实体打分——KL 对齐的"目标分布"在 v7 里语义不同(不是真实注意力分布,而是 router 自造的 dense softmax),因此 v7 的 KL 更接近"自蒸馏一致性正则",防坍缩力弱于 DSA 原版。这是 v7 必须诚实标注的偏差。

---

## 2. MoE load-balancing aux loss:形式、变体与批评

### 2.1 Switch Transformer 原始形式(arXiv 2101.03961)

**原文证据**(§2.2):

> "Given N experts indexed by i = 1 to N and a batch B with T tokens, the auxiliary loss is computed as the scaled dot-product between vectors f and P, loss = α·N·Σᵢ fᵢ·Pᵢ (Eq. 4)"
> "where fᵢ is the fraction of tokens dispatched to expert i, fᵢ = (1/T)Σ 1{argmax p(x) = i} (Eq. 5), and Pᵢ is the fraction of the router probability allocated for expert i, Pᵢ = (1/T)Σ pᵢ(x) (Eq. 6)"
> "the P-vector is differentiable, but the f-vector is not"
> "throughout this work we use an α = 10⁻² which was sufficiently large to ensure load balancing while small enough to not to overwhelm the primary cross-entropy objective. We swept hyper-parameter ranges of α from 10⁻¹ to 10⁻⁵"

**对 v7 的可执行翻译**:hard top-N + STE 下的适用变体:
- fᵢ 在 top-N 下改为"实体 i 被选入 top-N 的 token 比例"(不可微),Pᵢ = router softmax 概率均值(可微)。梯度只经 P 项流动,这恰好与 v7 的 STE 通路同向叠加——即 aux loss 在 STE 设定下天然就是"软推"机制,不需要额外直通结构。
- 若启用,α=10⁻² 是原文档位;DeepSeek-V3 的 sequence-wise 版用到 10⁻⁴(见 2.2b),说明统计粒度越小系数应越小。

### 2.2 批评文献(2024-2026)

**(a) Wang et al. 2024,Auxiliary-Loss-Free Load Balancing(arXiv 2408.15664,DeepSeek)**——最核心的批评+替代方案:

> "a large auxiliary loss will introduce non-negligible interference gradients into training and thus impair the model performance"(abstract)
> "a small α causes routing collapse, affecting the model efficiency and potentially leading to some experts being insufficiently learned or exploited; while a large α keeps load balance under control but notably degrades the model performance."(§2,Figure 2 论述)

替代机制:
> "we add an expert-wise bias term {bᵢ} to the gating scores s_{i,t} and use the biased scores to determine the top-K routing"(§3)

每步更新 `bᵢ = bᵢ + u·sign(eᵢ)`(Algorithm 1);超参 "An appropriate choice is u = 0.001"(§4.3);sign 版与比例版几乎等效(PPL 9.50 vs 9.51)。

**(b) DeepSeek-V3 技术报告(arXiv 2412.19437)**——生产级配方最终形态:

> "Note that the bias term is only used for routing. The gating value, which will be multiplied with the FFN output, is still derived from the original affinity score"(§2.1.2)
> "we set the bias update speed γ to 0.001 for the first 14.3T tokens, and to 0.0 for the remaining 500B tokens. For the balance loss, we set α to 0.0001, just to avoid extreme imbalance within any single sequence."(§3.2 训练超参)

**(c) ST-MoE(arXiv 2202.08906)**——噪声批评:

> "Table 3 shows a stability improvement versus the baseline, but at the expense of lower quality. We also find that input-jitter, introduced by Fedus et al. (2021), diminishes quality at XL-scale, hence we ablate it in our models. Input-jitter multiplies the input logits to the router by a uniform random variable between [1−10⁻², 1+10⁻²]."(§3.2)

**对 v7 的可执行翻译**:

1. v7 现稿"α=0 默认关闭、二线启用 α=0.01"的方向与文献一致,但二线手段本身选错了。文献给出的更优二线手段是 auxiliary-loss-free bias 更新:每 eval 边界统计实体被选频率,对过载实体 bᵢ -= u、欠载 bᵢ += u(u=1e-3,sign 版即可),bias 只进 top-N 选择不进 softmax 加权——这与 v7"实体无容量约束、aux 只剩防坍缩职能"的分析完全兼容,且不引入干扰梯度。建议 v7 §3.2 修订:aux loss 整条删除,替换为 bias-update 机制作为二线,温度重启保留为一线。
2. sequence-wise 思想在 v7 无对应(实体选择本来就是跨 token 聚合的),不必引入。
3. 坍缩逃逸上,bias 机制与温度重启互补:bias 是慢速积分器(防漂移),温度重启是急救(破锁死)。

**置信度**:高。不确定点:routing collapse 一词的原始出处是 Shazeer 2017(arXiv 1701.06538)而非 2024+ 文献;"representation collapse"作为独立术语在上述 MoE 文献中未查到直接表述——批评集中在"interference gradients 伤性能"和"collapse 是欠均衡的后果",不存在"aux loss 导致 representation collapse"的一手证据。v7 报告里不要再写这个表述。

---

## 3. STE 渐近偏差对 v7 设定的适用性

### 3.1 Yin et al. 2019(arXiv 1903.05662,ICLR 2019;注意:正确编号是 1903 不是 1905)

**原文证据**:

> "We prove that if the STE is properly chosen, the expected coarse gradient correlates positively with the population gradient (not available for the training), and its negation is a descent direction for minimizing the population loss."(abstract)
> "we show that a poor choice of STE leads to instability of the training algorithm near certain local minima, which is verified with CIFAR-10 experiments."(abstract)
> "the identity STE is actually a poor choice in our case…A great STE like the clipped ReLU matches quantized ReLU at the extrema, otherwise the instability/incompatibility issue may arise."(§1)

收敛保证的条件苛刻:两层线性网络 + 二值化 ReLU + 高斯输入(§2 设定),且 Lemma 9 给出反例情形。

**适用性分析(直接判断)**:

1. 模型不匹配:Yin 2019 分析的是激活量化(逐元素二值/低比特非线性),不是 softmax 分布上的 top-N 硬选择。v7 的 STE 公式 `w = sparse.detach() − dense.detach() + dense` 实际是"用 dense 通路梯度近似 sparse 通路梯度",在 Yin 框架里相当于 identity-STE——正是被证明在局部极值附近不稳定的那类。警示成立,但不是判决。
2. "冻结目标+STE"误差界:未查到。检索范围内(Yin 2019 及其后续如 2505.18113 的 1-bit 量化样本复杂度分析)没有任何工作给出"前向目标已冻结、失配集中在 router 侧"设定下的误差界或成功配方。v7 预注册里"STE 渐近偏差风险"应保持为开放风险,不能引用文献声称已缓解。
3. 强反向证据比理论更硬:DSA/NSA 两个工业级硬选择系统都刻意绕开了 STE(KL 对齐 detach 训练 / 借道压缩注意力),MoD 也不用 STE 而用"router 权重乘进输出"(§4 威胁表)。三家独立做出同一规避选择,这本身就是对"裸 STE 作为主梯度通路"最强的经验性否定证据。
4. v7 的结构性缓解("实体值已算完冻结、失配集中在 router")真实存在但不充分:失配集中在 router 意味着 router 收的是错误方向的稠密梯度——比"梯度消失"更危险,因为它会自信地把 router 推向错误极值并锁死(与 v7 §3.3 温度重启机制针对的因果链一致)。

**对 v7 的可执行翻译**:
- 若采纳 §1.2 的 KL 通路,STE 从"唯一梯度来源"降级为"辅助通路",风险敞口大幅下降。建议 v7 §3 明确写成:router 主梯度 = KL(经 dense 参照),STE 只保留在 write 端/门控路径,并对"纯 STE 无 KL"臂做对照——这本身就是 v7 最有价值的消融。
- 引用修正:预注册里写的 "Yin et al. 2019" 若标了 1905.xxxx 是错的,正确编号 arXiv:1903.05662。

**置信度**:中高。不确定点:未做完整的 STE-for-discrete-routing 文献地毯式扫描(REINFORCE 对比、differentiable top-k 算子线等),如需在 v7 正文声称"无直接证据"应补一轮检索。

---

## 4. 新颖性威胁检索:cross-(layer/pass/head) hard top-N

**检索范围**:arXiv API 关键词(layer retrieval / recurrent-depth routing / looped transformer per-token / mixture of depths / cross-layer attention)+ 已知候选逐篇核验。结论:v7 的"cross-(layer,pass,head) 实体注册表 + per-(token,query-head) hard top-N"仍是零命中,但威胁边界需要精确划定:

| 文献 | arXiv | 它做了什么 | 与 v7 的距离 |
|---|---|---|---|
| Mixture-of-Depths (Raposo et al. 2024) | 2404.02258 | 每层 expert-choice top-k 决定哪些 token 过这个 block(深度轴 token 跳过);router 标量分,输出乘 router 权重进梯度路;辅助 BCE 损失以 top-k 选择为 target 使 router 因果化(影响 LM loss 约 0.2-0.3%) | 最近威胁#1。同为"深度轴 hard top-k + 可微门控",但选择对象是 token(是否计算),不是 KV 实体(从哪里读);无跨层实体注册表、无 pass 轴、无 per-head。v7 可借鉴其"router 输出乘进计算结果"的梯度通路作为 STE 替代 |
| MoDA:Mixture-of-Depths Attention (Zhu et al., ByteDance, 2026) | 2603.15619 | 允许每个 attention head 显式 attend 来自前面所有层同位置的 depth KV 对+本层序列 KV,硬件友好融合 kernel,1.5B 模型 PPL -0.2 | 最近威胁#2。"跨层 depth attention"概念已被占坑——v7 措辞必须避开"首次提出 depth-axis attention"类表述。划界:MoDA 是全量稠密 depth 流(所有前层全部可见,无 top-N、无 router、无学习选择),v7 是 hard top-N 稀疏选择+学习路由;且 MoDA 无 loop/pass 结构 |
| Multi-layer Indexer (Writer AI, NeurIPS 2026 WS) | 2611.03768 | 发现 DSA 相邻层选择的 token 几乎相同,于是跨层复用上一层 indexer 的 top-k 选择,免重训;compose GLM-5.2 的 IndexShare/IndexCache | 关键佐证而非威胁:工业证据表明 depth 轴选择高度冗余,正是 v7"跨 (layer,pass) 统一注册表+稀疏选择"的动机证据。但它不做学习路由,纯推理期复用 |
| CLA:Cross-Layer Attention (Brandon et al. 2024) | 2405.12981 | 相邻层共享 KV head(静态架构选择),KV cache 再省 2x | 跨层共享但静态稠密,无选择无路由。远 |
| Per-Token Fixed-Point Convergence in Depth-Recurrent Transformers (2026) | 2607.14427 | looped/depth-recurrent 模型上 per-token 收敛深度测量;训练得到的线性 router 几乎拿不到深度缩减("a linear router trained on convergence labels…requires nearly full depth and yields no reduction"),而 training-free 停机规则可以 | 对 v7 最重要的负面先例:looped 架构上"学习型 per-token 路由"有过明确失败记录(虽然任务是深度分配不是实体选择)。v7 必须在设计稿引用并回应:我们的路由有 KL 对齐+实体级监督信号,与其"无监督收敛预测"不同;但 v6 判决若 negative,此文献构成顺承证据链 |
| Loop-Count Schedules / Recurrent Looped Transformer | 2611.29704 / 2610.07591 | loop 计数调度、循环结构变体 | 无 hard routing,不构成威胁,背景引用即可 |
| Recurrent-depth scaling (Geiping et al. 2025) | 2502.05171 | 测试时 recurrent block 迭代扩深 | 无路由。背景 |
| Gated Sparse Attention / Block Sparse Flash Attention 等 | 2601.15305 / 2512.07011 | 序列轴稀疏 attention | 同 NSA/DSA 一族,序列轴,不涉及 depth 轴实体选择 |

**划界结论**:v7 的新颖点表述应精确为——"在 looped(fixed-pass)transformer 上,以 cross-(layer,pass,head) 统一实体注册表为选择域的、per-(token,query-head) 学习型 hard top-N 检索路由"。三个轴必须同时出现才零命中;单独说 "depth-axis routing"(MoD/MoDA 已占)或 "cross-layer selection reuse"(MLI 已占)都不新。

**置信度**:中高。arXiv 检索非穷尽(关键词组合有限),"layer retrieval"未检到独立文献。建议 v7 投稿/公开前补一轮 Semantic Scholar 引用链检索(MoDA 与 MLI 都是被引高危节点)。

---

## 5. v7 §3/§4 设计修订建议表

| # | 位置 | 现稿 | 修订建议 | 依据 |
|---|---|---|---|---|
| R1 | §3.1 warmup | W=50,无显式 KL,注释称"不存在独立 dense 参照" | warmup 期增加 L_idx = Σ D_KL(sg[q_dense]‖q_router),target 为 warmup dense softmax 分布(detach);W 上调至 200,确认轮扫 {50,200,500} | DSA §2.1.1 Eq.3(2512.02556);warmup 期 dense 参照天然存在,现稿注释不成立 |
| R2 | §3.1 phase 2 | topn 臂纯 STE | 增加 selected-set KL(只在 top-16 内归一化),router 输入 detach;STE 降级为 write 端辅助通路;设"无 KL 纯 STE"对照臂 | DSA Eq.4 + detach 原句;§3.1 STE 批评 |
| R3 | §3.1 噪声 | σg0=0.5 Gumbel | 降为 0.1 或默认关闭;保留温度退火(非噪声) | ST-MoE §3.2(2202.08906):jitter 噪声降质量;DSA/NSA 全无噪声 |
| R4 | §3.1 学习率 | 未区分阶段 | warmup 期 router LR 1e-3 级,joint 期降约 2 个数量级 | DSA:10⁻³ → 7.3×10⁻⁶ |
| R5 | §3.2 aux loss | α=0 默认,二线 α=0.01 启用 | 整条 aux loss 删除,替换为 aux-loss-free bias 更新(bᵢ ±= u·sign(eᵢ),u=1e-3,只进 top-N 选择不进加权),温度重启保留为一线 | 2408.15664 Algorithm 1 + §4.3;2412.19437 Eq.16 + γ=0.001 |
| R6 | §3 引文 | "Yin et al. 2019" | 补 arXiv 编号 1903.05662;删除任何"representation collapse"表述(未查到一手证据) | §2.2/§3.1 |
| R7 | §4 监控 | 熵监控 H̄ | 增加:实体被选频率分布的 MaxVio(2408.15664 §4.1 的量)与 per-token 选中实体 pass 分布直方图;前者驱动 bias 更新,后者是 depth 轴集中化证据的采集口 | 2408.15664;mHC 集中化先例 |
| R8 | §4 判决 | — | 负面先例登记:2607.14427(looped 上学习路由失败)必须在判决解读节引用;若 v7 negative 且 bias/KL 改造后仍 negative,顺承证据链闭合,应降级而非再加补丁 | §4 威胁表 |
| R9 | 全文措辞 | "depth 轴稀疏路由"类表述 | 新颖性 claim 必须三轴同现(layer+pass+head 统一注册表);单独 "depth-axis" 或 "cross-layer reuse" 均已被占 | MoDA 2603.15619;MLI 2611.03768 |

## 威胁文献清单(速查)

1. 2404.02258 MoD——深度轴 token 级 hard top-k 路由(选择对象不同,最近邻#1)
2. 2603.15619 MoDA——跨层 depth KV attention(稠密无路由,占 "depth attention" 概念坑)
3. 2611.03768 MLI——跨层复用 top-k 选择(推理期、无学习;冗余性佐证)
4. 2607.14427 looped 上 per-token 学习路由失败先例(判决解读必引)
5. 2405.12981 CLA——静态跨层 KV 共享(远)
6. 2408.15664 / 2412.19437——aux-loss-free bias 配方来源(是工具不是威胁)

## 附:本文全部 arXiv 编号对照

| 简称 | arXiv | 核验方式 |
|---|---|---|
| NSA | 2502.11089 | PDF 全文提取,§3.3/§4.1 逐句 |
| DeepSeek-V3.2/DSA | 2512.02556 | PDF 全文提取,§2.1.1 逐句 |
| Switch | 2101.03961 | PDF 全文提取,§2.2 逐句 |
| ST-MoE | 2202.08906 | PDF 全文提取,§3.2 逐句 |
| Loss-Free Balancing | 2408.15664 | PDF 全文提取,§2-4 逐句 |
| DeepSeek-V3 | 2412.19437 | PDF 全文提取,§2.1.2/§3.2 逐句 |
| Yin STE | 1903.05662 | PDF 全文提取,abstract/§1/§3 逐句 |
| MoD | 2404.02258 | PDF 全文提取,§3.4/§3.5 逐句 |
| MoDA | 2603.15619 | PDF 前 6 页提取,abstract/§1 |
| MLI | 2611.03768 | PDF 全文提取,abstract/§1-2 |
| CLA | 2405.12981 | PDF 全文提取,abstract |
| recdepth | 2502.05171 | PDF 全文提取,abstract |
| looped 路由失败先例 | 2607.14427 | arXiv abstract 页逐句 |
