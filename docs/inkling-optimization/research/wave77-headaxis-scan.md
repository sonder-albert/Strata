# wave77 文献侦察报告:head 轴注意力/路由的空白边界测绘

日期:2026-12-07 · 侦察员:wave77 · 扫描窗口:至 2026-12-07(arXiv 2612.xxxxx 段)
所有 arXiv 编号均经 arxiv.org/abs/ 摘要页一手核验(ID/标题/日期一致)。

---

## 1. 判决表(每条线索一行)

评级:**命中**=已做"跨层 head 级 input-dependent top-N 选择";**部分相关**=缺一项关键属性;**不同轴**=稀疏选择在别的轴上,不构成先例威胁;**无关**。

| arXiv ID | 标题 | 日期 | 评级 | 关键差异 |
|---|---|---|---|---|
| 2611.30634 | Rewirable Circuits in Transformers with Loom Attention | 2026-11-23 (v2 11-24) | **部分相关(最接近)** | 跨层 head 级 input-dependent 读写,但路由是**稠密 softmax**,无 top-N 稀疏;其 top-32 仅用于事后分析,不是计算机制 |
| 2606.05014 | Depth-Attention: Cross-Layer Value Mixing | 2026-06-03 | **部分相关** | query 对**前层同 token 的 keys** 做 per-head softmax 混合 values——input-dependent 跨层注意力,但混合发生在**层轴**且是稠密的,无 head 实体级 top-N |
| 2210.05144 | Mixture of Attention Heads: Selecting Attention Heads Per Token | 2022-10-11 | **部分相关(新颖性收窄主因)** | **input-dependent 每 token top-k 选 head 的精确先例**——但只在**单层内部**,不涉及跨层 head 实体检索 |
| 2607.06601 | TriRoute: Unified Learned Routing for Joint Adaptive Attention, Experts, and KV-Cache Allocation | 2026-07-07 | **部分相关** | 统一路由器每 token 联合决定注意力模式(skip/local/full)、FFN expert、KV 精度——multi-axis 联合路由的思想先例,但**注意力轴的粒度是"模式"而非跨层 head 实体** |
| 2606.06467 | You Only Index Once: Cross-Layer Sparse Attention with Shared Routing (CLSA) | 2026-06-04 | 不同轴 | 跨层共享的是 **token top-k 索引**(token 轴稀疏),选的是 token 不是 head |
| 2610.04635 | LatentIndex: Cross-Layer Sharing with Layer-Specific Selection for Sparse Attention | 2026-10-03 | 不同轴 | MLA latent 思想扩展到跨层 indexer;每层独立打分但选的还是 **token 集**,非 head |
| 2612.01233 | AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k | 2026-12-01 | 不同轴(注意:易误判) | 标题里的 "Per-Layer Head Allocation" 指 **indexer 自己的 head 数配额**(从 DSA 的 64 头砍到 ~15),top-k 仍在 token 轴。不是 head 轴稀疏选择 |
| 2608.01662 | LongCat Sparse Attention: Streaming-aware Hierarchical Cross-Layer Indexing | 2026-08-03 | 不同轴 | 跨层 indexer 层级化,仍是 token 轴 |
| 2512.16391 | Kascade: A Practical Sparse Attention Method | 2025-12-18 | 不同轴 | anchor 层算 exact top-k token 索引、中间层复用——token 轴跨层复用,免训练 |
| 2405.12981 / 2408.01890 | CLA / Cross-layer Attention Sharing | 2024 | 不同轴 | 静态 KV 跨层共享,无 input-dependent 选择 |
| 2502.12574 | HeadInfer | 2025-02-18 | 不同轴 | head 级 offloading(内存管理),不是选择机制 |
| 2607.15456 | Looped Latent Attention (LLA) | 2026-07-16 | 不同轴(但直接相关于 Inkling) | looped transformer 的跨 loop KV 压缩:K/V 沿 loop 轴呈低秩轨迹,SVD 初始化 + 蒸馏。压缩 codec,不是稀疏选择——**但对 Inkling 的 KV 成本是直接可移植的先例** |
| 2602.05605 | Shiva-DiT: Residual-Based Differentiable Top-k Selection | 2026-02-05 | 可训练性证据 | DiT 中的可微 top-k,证明 hard top-k 选择器可在生成模型中端到端训练 |
| 2407.10969 | Q-Sparse: All LLMs can be Fully Sparsely-Activated | 2024-07-15 | 可训练性证据 | top-k 稀疏激活 + STE 的可训练性先例(FFN/attention 激活轴) |

**未命中核查清单**(均无跨层 head 级 input-dependent top-N):`cross-layer head routing`/`inter-layer head selection`/`mixture of heads across layers`/`attention over heads` 组合检索零命中;Loom 论文自身的 related work 也只引用 DenseFormer/AttnRes/MUDDFormer/HC 等**稠密**深度轴聚合。

## 2. 新颖性声明最终建议措辞:**收窄,不撤回**

原声明 "exact-entity hard top-N post-hoc retrieval over cross-layer head outputs 文献零命中" **在技术层面仍然成立**——没有任何工作对跨层 head 实体做 input-dependent 稀疏选择。但"输入依赖的 head 选择"这个大帽子已被占:

- **MoA (2210.05144)**:input-dependent per-token top-k head 选择,层内。
- **Loom (2611.30634)**:input-dependent 跨层 head 读写,稠密。
- **Depth-Attention (2606.05014)**:input-dependent 跨层 value 混合,稠密、层轴。

三个属性(input-dependent、head 实体级、跨层)各有两两件先例,**加上稀疏 top-N 后四者交集为空**。建议措辞:

> "Input-dependent sparse selection over exact cross-layer head entities is, to our knowledge, unexplored: MoA (2022) selects heads per token but only within one layer; Loom Attention (2026) reads cross-layer heads input-dependently but densely; Depth-Attention (2026) mixes cross-layer values input-dependently at layer granularity. No prior work combines input-dependent routing, head-level entity granularity, cross-layer scope, and hard top-N sparsity."

风险提示:评审最可能用 MoA+Loom 的"组合显然性"攻击——防御点是 DSA 已证明 hard top-k 相对稠密 softmax 有**系统级收益**(解码 KV 读带宽),即稀疏不是修辞而是系统设计。

## 3. DSA indexer 移植到 head 轴的具体设计启示

DSA 一手机制(DeepSeek-V3.2-Exp 技术报告,GitHub 官方 PDF 核验;注意:**该论文不在 arXiv**,引用须用 GitHub/HuggingFace 链接):

- **Lightning indexer**:`I_{t,s} = Σ_j w^I_{t,j} · ReLU(q^I_{t,j} · k^I_s)`,少量 indexer head、FP8 实现;q/k 不共享主注意力的投影。
- **两阶段训练**:(1) dense warmup——冻结主模型,只用 `KL(p_t,: ‖ Softmax(I_t,:))` 蒸馏 indexer,目标分布是主注意力 softmax 沿 head 求和后 L1 归一化,仅 1000 步 × 128K tokens ≈ 2.1B tokens;(2) sparse training——引入 top-k、解冻全部参数,indexer 继续用**只在被选中 token 集上**的 KL 对齐。
- **关键设计决策**:indexer 的训练信号不来自主 loss 的反向传播(top-k 不可微),而是**蒸馏稠密注意力的分布**——这绕开了 hard top-k 的梯度问题。

移植到 head 轴的直接启示:

1. **head-indexer 打分函数**:query head 对候选前层 head 实体打分,可用同款低维 q/k + ReLU 结构,候选数 = 前层 head 总数(几十到几百,远小于 token 轴的 128K)——head 轴打分成本天然比 token 轴低 2-3 个数量级,**FP8 都可能不必要**。
2. **蒸馏目标的类比**:warmup 阶段用稠密 loom-style 读写的 softmax 权重作为蒸馏目标——即"先训稠密 loom、蒸馏出稀疏 indexer、再 hard top-N 微调"三段式,与 DSA 的 dense warmup → sparse training 完全同构。这给了一个干净的实验路线:**Loom 稠密基线 = warmup 起点**,而不是竞争者。
3. **head 轴不需要沿序列维度的因果掩码**,indexer 结构可以进一步简化(每个 (query head, source head) 对的分数只依赖当前 token 的 hidden,不依赖位置对)。

## 4. top-N 可训练性推荐方案

带文献依据的推荐排序:

1. **首选:蒸馏监督 indexer(DSA 方案)** — 避开梯度问题而不是解决它。稠密教师(loom-style 或主模型自身的 head 组合权重)→ KL 蒸馏 hard indexer。证据:DSA 技术报告两阶段训练、LongCat/AttnEx/LatentIndex 整个 DSA 生态均沿用此配方,是 2026 年事实标准。
2. **次选:MoE 式软门控 + hard top-k** — 只对被选中的 head 回传梯度(经 softmax 门控权重),未选中无梯度。MoA (2210.05144) 即在 attention head 上验证可行。注意 top-k 的 argmax 不可微不影响:梯度走门控值不走选择指示器。风险:未选中 head 饿死(富者愈富),需要 load-balancing aux loss(Switch Transformer 先例)。
3. **备选:STE** — Q-Sparse (2407.10969) 与 Shiva-DiT (2602.05605) 证明 hard top-k + straight-through 可端到端训练,但梯度有偏,在 indexer 这类"小参数大影响"模块上文献证据弱于蒸馏路线。
4. **不推荐:Gumbel-softmax** — 温度退火调度敏感,且在 top-N 实体检索场景没有明显优势先例,工程复杂度不配收益。

实践建议:方案 1 为主、方案 2 的 load-balancing loss 作为正则防塌缩,二者不冲突可叠加。

## 5. 封案 / 存活方向清单

**封案(不再扫)**:

- token 轴稀疏注意力的跨层复用(CLSA/LatentIndex/Kascade/LongCat/AttnEx)——已成熟且拥挤,与我们正交。
- 静态跨层 KV 共享(CLA/YOCO/CLLA)——无 input-dependent 选择,封案维持。
- Loom 跟进工作:截至 2026-12-07,2611.x / 2612.x 段**无任何引用或跟进 Loom Attention 的工作**(arXiv 全文检索 "loom attention" 仅原文一篇)——护城河窗口仍开着,但 v2 (11-24) 已发,需假设竞争者在复现。

**存活(本方向)**:

- 跨层 head 级 input-dependent hard top-N:四属性交集空白成立,声明收窄后存活。
- DSA indexer 移植 head 轴:有清晰的架构映射和训练配方,且候选集小使 indexer 成本近乎免费。

**新增高价值邻近方向(扫描副产品)**:

- **Looped Latent Attention (2607.15456)**:直接针对 looped transformer 的 KV 压缩——loop 轴低秩轨迹的实证结论,与 Inkling-2-Mini 的 KV 成本问题完全对口,建议优先精读。**修正(2026-12-07 精读后)**:本节原先的引申"flatter 暗示 head 输出冗余高、支持 top-N"**读反了谱方向,作废**——原文 "head/layer axes much flatter" 意指该两轴**接近满秩=冗余低、难压缩**(mla_head baseline 4× 掉 0.27 GSM8K 点是行为佐证),且测的是 KV cache 谱不是 head 输出实体。**LLA 不应作为 loom top-N 的支持证据引用**;其正确用法是 loop 轴压缩先例(与 head 轴稀疏判决无关)。详见 research/lla-deepread.md §5-6。附带一条反向真实证据:final-loop reuse GSM8K 0.000 @4× 证明跨 loop cache 功能不可互换——对任何跨 pass 状态合并/稀疏化方案是警示。
- **TriRoute 式统一路由**:如果 head 轴 top-N 成功,下一步自然是与 token 轴 DSA、expert 轴 MoE 的三轴联合路由——TriRoute 证明这条路有人开始走但还没走到 head 实体粒度。
