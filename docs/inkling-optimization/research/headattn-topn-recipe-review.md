# loom headattn-topn 稀疏化训练配方深度核查(2026-12-07)

> 任务:为 Inkling-2-Mini looped MoE 的 `headattn-topn` 臂(深度轴 DSA 式硬 top-N + STE)核查训练配方。
> 方法:全部一手文献核验 —— 每篇均实际抓取 arXiv abs/HTML 全文页核对事实,不依赖记忆。核验版本与日期见每条引用。
> 纪律:LoFormer(2605.21646)/CARE(2605.20223)为已确认幻觉引文,本文禁止引用;DenseFormer 附录的"CLA++ 训练不稳"说法经核查**不存在于原文**(见 §3)。
> 证据分级:【实证】= 论文原文明确报告;【推断】= 本文从证据外推,标注推理链。
> 与预注册文档的关系:本文不改判决数学,输出为 v6/v7 payload 可直接对照的配方 checklist(§6)。

---

## 总判决(verdict first)

**v6 的 STE 裸配方(单一 lr、无 warmup、无噪声、无均衡机制)不是文献支持的最佳路线,但对 stage-1 的 250 步判决实验够用——真正的配方升级应落在 stage-2(可训练写端轮),且文献给出的最强信号有三条:**

1. **DSA/NSA 都不用 STE 训练选择器**。DSA(2512.02556)用 dense-KL 蒸馏 warmup + 联合稀疏训练;NSA(2502.11089)从压缩分支注意力分数免费导出选择分数、端到端反传。STE 是我们架构的简化必需,但"先蒸馏对齐、再稀疏联合训"的两阶段配方必须进 stage-2——这直接改变预注册 §九-4 的配方优先级。
2. **负载均衡 aux loss 在"检索选择器"语境下整条证据链都是负面或不需要的**:NSA 实证发现 aux-loss 选择器训得差;SwitchHead 实证 sigmoid 非竞争路由不需要任何正则;MoD 专家选择路由免 aux loss;DeepSeek-V3 实证 aux-free bias 法优于纯 aux loss。预注册 §九-4"aux loss 降级为可选小系数"的方向**正确且可以更进一步:默认不加,坍缩监控先行,确认坍缩后首选 bias 法而非 aux loss**。
3. **初始 N=16 对 E≈数百的注册表是合理的宽口径起点,但 N=8 更可能是甜点**;文献无小注册表宽度扫描(见 §5),必须自扫 {4,8,16,32}——这与预注册 stage-2 计划一致,本文给出每条臂的先验预期。

---

## 1. DSA(2512.02556)与 NSA(2502.11089)的选择器训练配方【实证】

arXiv 核验:2512.02556v1 "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"(abs+HTML 全文,2026-12-07);2502.11089v1 "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"(同上)。

### 1.1 DSA 精确配方(§2.1.1 Continued Pre-Training,原文逐句核对)

**两阶段,选择器(lightning indexer)始终不与主模型共享梯度:**

- **Dense warm-up 阶段**:保持 dense attention,**冻结除 indexer 外全部参数**。目标分布 = 主 attention 分数**跨全部 head 求和后沿序列维 L1 归一化**得到 p(t,:);indexer 训练目标为 KL 散度 L_I = Σ_t D_KL( p(t,:) ‖ Softmax(I(t,:)) )。warmup lr = **1e-3**,仅 **1000 步**(每步 16×128K tokens,共 2.1B tokens)。
- **Sparse training 阶段**:引入 top-k 选择,**所有参数联训**;indexer 继续用 KL 对齐,但**只在被选中的集合 S_t 上**:L_I = Σ_t D_KL( p(t,S_t) ‖ Softmax(I(t,S_t)) )。关键原文:"we **detach the indexer input** from the computational graph for separate optimization. The training signal of the indexer is from only L_I, while the optimization of the main model is according to only the language modeling loss." sparse 阶段 lr = **7.3e-6**,**k 固定 2048**(全程无 schedule),15000 步(480×128K/步,共 943.7B tokens)。
- **无 STE**:indexer 分数只决定"哪些实体被选中"(离散决策不进梯度图),选中后的 attention 本身正常反传;indexer 全靠 KL 蒸馏训练。**无负载均衡/利用率 aux loss**;选择宽度 k=2048/128K ≈ 1.6% 密度。

### 1.2 NSA 精确配方【实证】

- **选择分数零成本导出**:压缩分支的 attention 分数 p_cmp(t) = Softmax(q_t^T K̃_cmp) 直接作为(或空间聚合后作为)选择块重要性分数——**无需独立选择器、无需 aux loss、无需 STE**,选择分支天然处在端到端梯度图中,压缩分支承担"选择质量"的反传信号。
- **aux-loss 选择器的实证失败**(§6.1):NSA 在 3B 模型上对照了"辅助 loss 监督的神经重要性打分"(auxiliary loss-based)与"参数无关启发式"两种既有方法,原文:"both methods exhibited inferior loss"——且论文明确批评辅助 loss 路线"increases operator overhead and often degrades model performance"。
- 架构参数:压缩块 l=32、stride d=16、选择块 64、**选择块数 n=16(含固定激活的 1 个初始块 + 2 个局部块)**、滑窗 w=512;27B 参数模型从头预训 270B(8K 长度)/260B tokens。**无 warmup/无选择器单独 lr**;从头训稳。
- 分支隔离细节:压缩/选择/滑窗**三个独立分支**,输出经学习门控合并——防止局部分支"短路"压缩分支学习。
- 推理侧密度换算:64×16=1024 tokens / 8K ≈ 12.5%;但该数字受块粒度约束,不可直接转译。

### 1.3 对 headattn-topn 的转译【推断】

我们的处境与 DSA 不同:indexer 的蒸馏目标(稠密主 attention)在 DSA 里天然存在,在我们的 registry 里 **v6 的 dense 臂本身就是那个可蒸馏目标**。两条路线:

- **路线 A(STE 单阶段,即 v6 现状)**:适合 stage-1 判决实验,因为 zero-gated 注入使早期 hard 选择的信号污染被 gate≈0 缓冲;250 步尺度 warmup 占步数比例过大不值。【推断】
- **路线 B(stage-2 必做,DSA 式两阶段)**:先训 dense headattn(或复用 v6 dense 臂终态)得到 router 分布,topn 臂前 ~10% 步数冻结 backbone+write 端、用 KL 对齐 topn router 到 dense softmax,再联合稀疏训练。比预注册 §六-1 多一个原文依据的精确细节:**KL 只在 top-k 选中集上计算**是 DSA sparse 阶段的关键设计,防止尾部实体 logits 无界拉低。

---

## 2. MoD(2404.02258)深度轴 top-k 的选择器训练 trick【实证+转译】

arXiv 核验:2404.02258v1 "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models"(abs+HTML 全文)。

- **expert-choice top-k 免负载均衡 aux loss**【实证】:原文 "we decided to leverage expert-choice routing... First, it obviates the need for an auxiliary balancing loss." 深度轴硬路由**无 aux loss 训稳**——预注册 §九-4 的判断有此直接支撑。
- **router 权重乘在输出上进入梯度路径**【实证】:"we multiply the output of the function f by the router weights. This puts the router weights along the 'gradient path', thus subjecting them to the forces of gradient descent through the course of the language modeling task." 他们试过给 bypass token 也挂 router 权重,结论是只挂计算路径已 sufficient 且更便宜。→ **转译**:v6 headattn 的 w 已经乘在 value 加权和上(softmax 权重天然在梯度路径),这一条已满足;但其推论重要——**router 的学习信号来自 LM loss 对权重的敏感度,不来自选择决策本身**,这正是 STE 渐近偏差风险的来源(Yin et al. 2019,1903.05662,已核验标题 "Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets";其偏差分析语义对 STE 家族通用)。
- **因果性辅助任务与负载均衡无关**【实证】:MoD 的 BCE/MLP-predictor 辅助 loss 只为解决 autoregressive 采样时 top-k 非因果问题,BCE 版代价 ~0.2–0.3% LM 性能,predictor 版训练早期即达 97–99% 准确率。**对我们的转译是反向的**:headattn-topn 的实体注册表是**过去时**(只含上游实体),不存在 MoD 的未来 token 问题,因此这条路完全不需要。
- **宽度证据**:最佳变体 = 每隔一个 block 路由 + top-256/2048 tokens = **12.5% 容量**;"capacity 降到 12.5% 仍单调改善,再低才退化"【实证】。→ 深度轴稀疏性 ~1/8 密度甜点的一条独立证据(见 §5)。
- 反例警示【实证】:随机路由(router 权重换成高斯采样后取 top-k)"perform drastically worse"——选择必须是学出来的;这是 topn 臂输给 dense 时归因判读的基线对照语义。

---

## 3. DenseFormer(2402.02622)核查结果:问题前提不成立【实证否定】

arXiv 核验:2402.02622v1 "DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging"(Pagliardini & Mohtashami,EPFL;abs+HTML 全文逐节核查)。

**核查结论:该论文不存在"CLA++/DenseFormer+ 稀疏变体训练不稳"的内容。** 全文检索 sparse/CLA/unstable/instability/diverge,正文零命中相关表述。实际存在的稀疏相关内容只有两处,且结论方向相反:

1. **Dilated DenseFormer(§3.2)**:DWA 权重按 dilation k 周期性置零,k=2 或 4 时"**no noticeable performance degradation**",计算开销降为 1/k——结构化稀疏在该论文里反而是正面结果。
2. **训练期稀疏模式对照(§5 "Other sparsity patterns during training")**:"Last K"(只看最近 k 块 + 嵌入)与"Connect to Last"(只在最后一层放一个 DWA)两种稀疏模式**达不到 DenseFormer 的增益**——但这不是训练不稳,而是"小权重也携带真实收益"(作者结论:small weights matter)。其证据语义:**深度轴 dense 混合的长尾权重是有信息的**——这恰好是预注册规则 B"dense 赢 ⇒ 长尾实体携带真信息"的唯一文献先验,强度中等(固定标量权重语境,非 per-token 动态选择)。
3. 训练稳定性相关实证:DWA 权重 zero-init(等价 zero-gated additive),48 块尺度训练稳定、权重模式跨种子可复现("A stable weight pattern emerges")。"CLA++"一名出自 Cross-Layer Attention 系论文,DenseFormer 原文无此变体。**凡以"DenseFormer 附录稀疏变体不稳"为依据的配方推论一律作废**——此条与 LoFormer/CARE 幻觉同性质,应写入写作纪律。

**迁移性判断**【推断】:DenseFormer 的全部证据是标量稠密混合语境,对 per-token per-head 动态检索的迁移性弱;唯一可迁移的是预注册 §九-5 已吸收的 additive zero-init 先例,和"长尾权重有信息"的方向性先验。

---

## 4. MoH(2410.11842)与 SwitchHead(2312.07987)的 head top-k 经验【实证】

arXiv 核验:2410.11842v1 "MoH: Multi-Head Attention as Mixture-of-Head Attention";2312.07987v1 "SwitchHead: Accelerating Transformers with Mixture-of-Experts Attention"。

### 4.1 SwitchHead:与注册表检索最接近的实证点

- **非竞争 sigmoid 路由(σ-MoE)取代 softmax 竞争路由后,不需要任何正则/均衡手段**【实证】:原文 "with non-competitive selection, no regularization is required, and the predictive performance usually is superior to the original formulation"。**仅 2 个激活 head 的 SwitchHead(sigmoid)即以 170M MACs 打平/略超 dense Transformer-XL**(ppl 12.27 vs 12.31,Wikitext-103,同参数 47M)。
- **softmax 竞争路由的塌缩史**【实证】:MoA(Zhang et al. 2022)用 softmax 竞争选择,"requires complex regularization to prevent expert collapse",且原版对策是"**the gating function is trained only in some steps**"(间歇训练门控)——head 塌缩是 softmax 竞争路由的真实失败模式,且文献对策粗笨。
- sigmoid 归一化语义:σ-MoE 不对选中集重新归一化(非竞争:各 head 独立 sigmoid 打分)——与 DeepSeek-V3 的 sigmoid+选中集归一化(见 §4.3)是两种都被验证过的变体。【推断】对我们的 softmax-over-topN(v6 现状):它属于"竞争+重归一化"家族,文献中对应塌缩高风险;SwitchHead 证据支持 stage-2 加测 sigmoid 打分变体。
- 超参锚点【实证】:Adam lr 2.5e-4、大模型(>200K 参数,原文如此)warmup 4k 步——小型 LLM 从头训练语境。

### 4.2 MoH:负载均衡 aux loss 系数与 shared-head 对策

- **load balance loss 形式与系数**【实证】:L = L_task + β·L_b,L_b = Σ f_i·P_i(f = 选中频率,P = mean softmax 概率,Switch 系经典形式),**β 默认 0.01,跨 ViT/DiT/LLM 全部任务统一**。原文称其为 "mitigate the risk of routing collapse"——塌缩风险被显式命名。
- **shared heads 常开 + 两阶段路由**【实证】:一部分 head 恒激活(shared,承载通用知识)以降低被路由 head 的冗余;路由分数 = head 个体分 × head 类别分(α₁/α₂ softmax)两级。MoH-LLaMA3-8B 只用 **75% head** 即超 dense 基线 +2.4%(14 benchmark 平均 64.0%)。
- **预训练→稀疏化续训的平滑技巧**【实证】:continue-tune 时用**无参数 router(各 head query 的 ℓ2 范数打分)**避免随机初始化 router 破坏预训练模型;且他们发现给 head 输出加权显著改变 attention 输出分布、需要较多数据适应——**与我们 zero-gated + 随机键的 stage-1 处境直接相关:冻结/缓启动选择器是文献支持的保守路径**。
- head 粒度 K 值证据【实证】:50–90% head 激活区间都有效,75% 为报告甜点——但这是"算力税"语境(head 计算被跳过),我们是"读取已完成实体"语境,密度先验应低得多(见 §5)。

### 4.3 深度轴/注册表语境的均衡机制选择【实证+推断】

DeepSeek-V3(2412.19437v1,abs+HTML 已核验)aux-loss-free 配方事实:
- sigmoid 亲和度 + **bias 项只进 top-k 决策不进权重值**("the bias term is only used for routing"),每步末按负载 ∓γ 调整(overload 减 γ,underload 加 γ),**γ=0.001(前 14.3T tokens),末 500B tokens γ=0 退火**;
- 互补 sequence-wise 均衡 loss 系数 **α=0.0001(极小,仅防单序列极端失衡)**;
- ablation 结论(§4.5.2):aux-free bias 法性能优于纯 aux loss 模型【实证】。

**对 headattn-topn 的转译**【推断】:注册表实体无容量约束(不是 GPU 上的 expert,读多少都行),均衡的目的纯为**防键塌缩/死实体**而非算力均摊。优先级:bias 法(零梯度干扰)> 极小 α 的 Switch 式 aux loss > Gumbel 探索噪声。预注册 §九-4"aux loss 降级可选"成立,建议进一步明确:**首选 aux-free bias,aux loss 仅作对照臂**。

---

## 5. 初始 top-N 选取:E≈数百注册表的宽度证据【实证稀疏+推断】

**"类似尺度 registry 上的最优检索宽度扫描"在文献中不存在**——检索宽度实证全部来自大 registry(kNN/RETRO 系)或受算力约束的 head/expert 语境。可比数据点:

| 来源 | registry 规模 | 选择宽度 | 密度 | 语境 |
|---|---|---|---|---|
| DSA(2512.02556)| ~128K tokens | k=2048 | ~1.6% | token 轴检索式选择 |
| NSA(2502.11089)| ~125 选择块/8K | n=16 块(1024 tok)| ~12.5% tokens | 块粒度 token 轴 |
| MoD(2404.02258)| 2048 tokens | top-256 | 12.5% | token 轴计算路由 |
| Memorizing Transformers(2203.08913)| 最大数百万记忆槽 | **k=32 已与 128/256 持平**(附录 Table 15)| <0.001% | 大 registry kNN 检索 |
| SwitchHead(2312.07987)| 8 head experts | 2 | 25% | head 计算选择 |
| MoH(2410.11842)| 12–32 heads | 50–90%,甜点 75% | 高 | head 计算选择(算力税语境)|

解读【推断】:

1. **检索语境(token/kNN 轴)宽度证据一致指向低个位数到低两位数的绝对宽度,与 registry 规模基本无关**——Memorizing Transformers 在百万级 registry 上 k=32 饱和是最直接的"宽度不按比例增长"证据。按此先验,我们 E≈300–860 的注册表甜点大概率在 **N∈[4,16]**,N=32+ 预计边际收益近零而部署税线性增长。
2. **head 语境的 25%/75% 高密度甜点不可转译**:那是"跳过计算"语境,被跳过的是冗余算力;我们是"读取已完成实体"语境,被丢弃的是信息。两类任务的密度语义相反。
3. **mHC ~2 有效流 + Michel/Voita head 冗余先验**(预注册已核验为真)+ DSA 1.6% 密度 → 有效多样性可能远低于 E。**N=16/864 ≈ 1.9%,恰与 DSA 密度同量级**;N=8 ≈ 0.9%。
4. **结论:v6 的 N=16 作为首轮是合理的宽口径上限锚;stage-2 N 扫描 {4,8,16,32} 维持预注册计划,先验排序 8≈16 > 4 > 32。** 若 N=16 臂 diversity probe 显示 top1_share 高且 effective≪16,先怀疑键对比度不足(随机键混淆)而非 N 过大。

---

## 6. v6/v7 payload 对照 checklist

格式:`[v6 现状] → [文献依据的建议]`;标注 (stage-1 不必动) / (stage-2 启用)。

### N 值
- [v6] `--topn` 默认 16,全程固定 → **维持**;stage-2 扫描 {4,8,16,32},先验甜点 8–16(§5)。**不做 N schedule**——DSA/NSA/MoD 全部固定宽度,无 counter-evidence。【实证+推断】

### warmup
- [v6] 无 warmup,router 冷启动随机 hard 选择 → stage-1 不必动(zero-gate 缓冲;250 步 budget 内 warmup 成本占比过高)【推断】。
- (stage-2 启用) **DSA 式两阶段**:① 先训/复用 dense headattn 的 router 分布;② topn 臂前 ~10% 步冻结 backbone+write 端,KL 对齐 topn router 分布到 dense softmax(参考温度),loss 只在 top-N 选中集上计算(DSA 式 4 的直译);③ 联合稀疏训练。warmup 期 lr 用 adapter lr 即可——DSA 的 1e-3 是 128K-上下文 indexer 专用数值,不可直译。【实证配方+尺度推断】

### STE 细节
- [v6] `w = sparse.detach() − dense.detach() + dense`,sparse 为 top-N 内重归一化 softmax → 形式正确(文献标准 STE),**维持**。
- (stage-2 启用) 训练期 Gumbel 噪声加在 logits 上、随 warmup 结束衰减至零(探索防早塌缩;Gumbel-softmax 1611.01144 已核验存在);eval 确定性。【推断——噪声必要性无直接实证;MoD 随机路由反例只证明"选择必须 learned"】
- (stage-2 对照臂) sigmoid 非竞争打分变体(SwitchHead 证据:免正则、2/8 极端稀疏仍打平 dense),与 softmax-over-topN 对照。【实证转译】
- (stage-2 监控) STE 欠训判据:若 topn≪dense 且 router 熵坍缩(effective<4 或 top1_share>0.3),按预注册 §三-3 归因梯度失配;解药 = 温度重启(预注册 §九-4 已立)+ 补做 KL 蒸馏 warmup。

### 辅助 loss / 均衡
- [v6] 无任何均衡机制 → **维持默认不加**。证据链:NSA aux-loss 选择器实证劣化 / SwitchHead 免正则 / MoD 免 aux / DeepSeek-V3 bias 优于 aux。【实证】
- (stage-2 条件触发) 仅当 diversity probe 实锤死实体/塌缩时:首选 **aux-free bias 法**(每实体 bias 只进 top-k 决策、不进权重值,步末按选中频率 ±γ 调整,γ 量级 1e-3 起、退火到 0);对照臂可加 α≤1e-4 的 Switch 式 `L_aux = N·Σf_i·P_i`。**不用 MoH 的 0.01 量级**——那是容量约束均衡语境。【实证转译+系数推断】
- (stage-2 可选) MoH 式 shared 实体变体:本层/本地 head 输出作为固定必选项不进 top-N 竞争(类比 NSA 固定激活初始+局部块、MoH shared heads),降低 router 早期负担。【实证转译】

### lr 分组 / 优化器
- [v6] router/read_q/gate 全部同一 lr(3e-3,SparrowND+AdamW)→ stage-1 维持(跨臂对照纪律优先)。
- (stage-2) DSA 证据支持**选择器独立优化路径**(indexer 输入 detach、信号只来自蒸馏 KL);若走纯 STE 路线则无需独立优化器。router lr 起点与 adapter 其余部分相同(1×)——文献无精确比值证据,STE 梯度衰减是否需放大 router lr 属开放问题,列为可调项。【推断】
- backbone/写端冻结纪律沿用 DSA warmup 语义:蒸馏期只训 router。

### 注册表/键健康(预注册已立,本文仅补文献强度)
- 键 RMSNorm/单位范数化后打分【推断,通用检索实践 + delta-AttnRes 对比度证据,见预注册 §九-5】。
- 监控:实体选中计数、死实体比例、mean pairwise cosine、effective rank(预注册 §六-3/§七已覆盖,本文无新增)。

---

## 7. 幻觉与核查声明

- 本文引用全部经 arXiv abs 页(ID↔标题)+ HTML 全文正文双重核验(2026-12-07):2512.02556、2502.11089、2404.02258、2402.02622、2410.11842、2312.07987、2412.19437、2203.08913、1611.01144、1903.05662、2112.04426(RETRO,仅标题核验,未使用其配方细节)。
- **"DenseFormer 附录 CLA++/稀疏变体训练不稳"经全文核查不存在**(§3)——若任何上游文档引用该说法,按 LoFormer/CARE 同级幻觉处理。
- 未重新开页、沿用预注册 wave70/72 已核验为真的:mHC(2609.05309)、delta-AttnRes(2605.18855)、Loom(2611.30634)、Michel/Voita 2019。
- 数值转译警告:DSA 的 lr/k/步数均为 671B 模型 × 128K 上下文尺度,本文只转译**配方结构**(两阶段、input-detach、KL-on-selected、固定 k),不转译数值本身。
