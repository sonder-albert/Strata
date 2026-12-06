# wave74 — Inkling-2-Mini prefill 架构改造文献深挖(YOCO/CED/转换证据/looped 特殊性)

日期：2026-12-07。性质：**纯文献研究，只读一手原文(arXiv HTML 全文),未改代码、未跑 GPU**。触发问题：用户想把 Inkling prefill 换成"类似 deepseek-v4.1-flash 的 YOCO 结构"提高吞吐。本文回答：它到底是什么结构、conversion 路线证据强度如何、在 looped 架构上语义是什么、三条候选路径怎么排。

引用纪律：每条一手核验给出 arXiv 编号 + 实际读到的章节/原句(paraphrase 到句级)。档案内交叉引用标注[档案]。

---

## 判决摘要(先给结论)

1. **用户方向记对了血统、记错了主体**:DeepSeek-V4.1-Flash 不是 YOCO，是受其启发的 **CED(Causal Encoder-Decoder)**;但 prefill 减半的机制核心正是 YOCO 式"decoder KV 从 encoder 末态投影、decoder 层整段跳过"。**用户没记错方向。**
2. **YOCO 论文零 conversion 证据**(纯 from-scratch);但 **SwiftKV(2410.03960)就是 YOCO 式 prefill 省算的 conversion 先例**,成本极低(680M token 蒸馏、Llama-3.1-8B 在 8×H100 上 <3 小时、质量损失 <1pp)。转换路证据链真实存在且很强——**对普通层叠架构**。
3. **Inkling 的 looped 结构同时砍断两条路**:U-MoLT 式无损 pass-skip 需要 cross-only decoder 在反馈路径外(我们没有，且 100B 级训练不可行，[档案]已封案);CED/SwiftKV 式 re-proj 跳层依赖"深层 hidden 相似"的实证前提，而 Inkling 跨 pass 同位置 K cosine ≈ 0.008-0.019、pass-2 是全新计算面——**浅 pass 的 hidden 顶不住深 pass 的 KV**。能走的只有**训练期的 gate-bias/last-KV 适配路线(已在排队)**。
4. **最高 ROI 不在架构**:Inkling prefill 在 500–750 tok/s 且按 wave53 证据已带宽饱和，参数 FLOPs 减半理论上限 ~2×;而 serving 侧真实痛点是 prefill 阻塞 decode(SWA bounded replay 思路在 Inkling 是**天然成立、免费的**——ring 缓冲本身就只留最后 1024)。

---

## 1. YOCO(arXiv 2405.05254)精确机制核验

### 一手证据(原文 §2/§2.3/§4/§4.4,HTML v2 全文)

- **结构**:"the first L/2 blocks are the self-decoder … the remaining L/2 blocks are the cross-decoder"(§2)。self-decoder 用**efficient self-attention(SWA 或 gated retention,cache 大小为常数)**;cross-decoder 用**global cross-attention 去读 self-decoder 最后一层输出的 KV**——"The key-value pairs of the cross-decoder are projected from the output of the self-decoder"(§2.2 公式区：每层 cross-decoder 有**自己的投影矩阵**作用在**同一个** self-decoder 输出 M 上)。"Both self-decoder and cross-decoder use causal masking"(§2/Figure 2 说明)。
- **"KV 只缓存一次"的精确语义**:全局 KV cache **只有一份**(由 self-decoder 末态一次性投影产生),被所有 cross-decoder 层共享读取;self-decoder 各层自身的 cache 是 O(1) 常数(SWA 窗口),大序列下可忽略。Table 2:Transformer O(LND) vs YOCO O((N+L)D)。
- **prefill early-exit 的精确语义**(§2.3，关键段原文):"because the cross-decoder reuses the outputs of self-decoder, we can exit early before entering the cross-decoder during the prefill stage … **First, only half the layers are needed for forward computation, i.e., at least half prefilling latency reduction. Second, the efficient attention modules of the self-decoder are usually fast.**" 也就是说：prefill 时**全部 prompt 位置只跑 self-decoder 一半深度**;decoder 各层的 KV 从 M 直接投影(矩阵乘，不需要 decoder 前向);decoder 前向只对**末尾少数预测位置**执行。**收益 = 少算(层数砍半 + 注意力从 O(LN²) 变线性),不是只少存。** 实测数字：32K 2.87×(纯砍半)、512K 180s→<6s(~30×,砍半 × O(N²)→O(N) 双红利)、1M 71.8×(§4.4 Figure 8 及正文)。
- **训练方式**:§4.1 Setup——"The total schedule is set to 5T tokens. We train the model with 400k steps (i.e., 1.6T tokens)" + scaling curve 实验 10B token 起步。**全文检索 fine-tun/convert/retrofit = 0 命中。YOCO 是纯 from-scratch 训练架构，论文不含任何 conversion/retrofit 证据或讨论。** [核验完成，置信度高]

### 对 Inkling 的翻译

- Inkling 已有"20 SWA + 4 global"的层内拓扑(arch-adaptation-design),与 YOCO 的"efficient 下半 + global 上半"表面相似，但**维度错了**:YOCO 的劈分轴是**深度**(下 L/2 vs 上 L/2),Inkling 的可劈分轴是 **pass**(同一物理层执行 3 次)。"encoder 输出"在 YOCO 是第 L/2 层 hidden;在 looped Inkling 上对应的自然候选是"pass-1 末态"——但 pass-2/3 的 hidden 是 pass-1 状态经 LoopMessage 门控反馈后的**新计算面**(wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019 [档案 molt-adaptation-analysis:185]),与 YOCO 依赖的"一份 hidden 投影全部 decoder KV"前提不相容。
- YOCO 的 prefill 收益大头(512K 30×/1M 72×)来自全局注意力 O(N²)→O(1)。**这个红利在 Inkling 已经吃到了**:48 visit 里 44 个是 SWA-1024(线性),全局注意力只剩 4 层×pass=16 visit 且 DSA 在做。Inkling prefill 的可压空间是**参数 FLOPs(MoE+投影，占主导)**,只能靠砍 visit 数，即"砍半"那一项——理论上限就是 visit 数比例。

## 2. 架构转换文献证据强度核验

### (a) MHA2MLA(arXiv 2502.14837)——conversion 配方细节

一手核验(HTML v1,§1/§4/Table 1):
- **配方**:partial-RoPE(按注意力贡献移除低贡献维度的 RoPE)+ joint SVD 低秩近似(预训练 K/V 参数联合分解)。**关键工程点是初始化:SVD 让转换起点就不是随机面。**
- **成本**:"the number of tokens required for fine-tuning is only about **0.3% to 0.6% of the pretraining tokens**"(§4.1)。具体:Llama2-7B 档 6B token(3.0‰),135M 档 2.25B(3.8‰)。
- **质量**:Llama2-7B KV cache -92.19%,LongBench **仅 -0.5pp**;MMLU 平均 -0.61~-1.26pp(d_kv 32/16 档)。
- 注意：这是**同层数、同深度、只换注意力参数化**的转换——不改变"哪些层算多少 token"。距离 prefill 跳层问题较远，但证明了"参数级 conversion + 短续训"范式的数据效率。

### (b) SwiftKV(arXiv 2410.03960)——本案最相关的 conversion 先例

一手核验(HTML v2,§3/§4/§B.1/Table 7):
- **机制(SingleInputKV)**:第 l 层输出直接投影出所有 j>l 层的 KV cache,"operations (i.e., QO projections, Attention, and MLP) of layers j>l **can be skipped entirely** … reduces the total inference computation to approximately l/L"(§3.2)。**这正是 YOCO early-exit 的 retrofit 版本，只不过没有 cross-attention——复用原注意力权重，纯改接线。** 依据是实证观察：深层 hidden 与更深层 hidden 相似度高("around half of the depth, the average similarity of x_l with x_{>l} is above 0.5",§3.2 动机段)。
- **成本**:"only a fraction of the model (**Q, K, and V projections of the affected layers**) trained on **680M tokens**, which takes **less than 3 hours on a single 8×H100 node for Llama-3.1-8B**"(§1)。训练数据 ultrachat+OpenHermes 共 ~160M token×2 epoch。
- **质量**:Llama-3.1-8B-Instruct,50% prefill 省算 + 4-way AcrossKV(62.5% cache 压缩)下 Avg **72.70→71.35(-1.35pp**,7 任务均值,Table 7);GSM8K 79.45→75.97(-3.5pp 最重);不叠 AcrossKV 的纯 SingleInputKV 几乎无损(摘要:"incurring minimum quality degradation")。70B 同档。端到端:vLLM 实测 2× 吞吐。
- **这是"freeze base + 短 alignment run 改 prefill 结构"路线的最强正例**。但它保留全参数、只训 QKV 投影的设定，恰恰依赖于**非 looped** 模型"深层 hidden 近似"的经验面。

### (c) Attention Editing(arXiv 2604.05688)——通用 conversion 框架

一手核验(HTML v1,§4/§5/§6):渐进蒸馏框架(Stage I 逐 block teacher-forcing 防冷启动误差积累 + Stage II 模型级 next-token 蒸馏),实例化 MLA 与 GateSWA(5:1 滑窗：全局混合)两个目标,**数据成本 Stage I 2B + Stage II 6B = 8B token("less than one-thousandth of that used for Qwen3")**,Ascend 910B。质量:Qwen3-8B-GateSWA MMLU 74.47→73.26(-1.2pp)、ARC-C -1.1pp;Qwen3-8B-MLA MMLU -3.4pp。GateSWA KV cache -80%。**证明全量参数参与的注意力转换在 ~8B token 量级可做，但质量损失随目标架构差异增大。**

### (d) dense→sparse(DSA)转换：DeepSeek-V3.2(arXiv 2512.02556)

一手核验(HTML v1,§2.1.1):dense warm-up 1000 步×16×128K=**2.1B token(只训 indexer,其余全冻)**;sparse adaptation 15000 步×480×128K=**943.7B token(全参数)**。质量"parity"——但成本是近 1T token 全参续训。**这是"全参数介入"转换的真实价格锚点：1‰ 级(MHA2MLA/SwiftKV 式部分参数)与 5-10% 级(全参数)差两个数量级。**

### (e) MHA→YOCO / cross-decoder retrofit 先例检索

- YOCO 论文本身：无(§1 已证)。
- **SwiftKV 就是事实上的 MHA→"YOCO-lite"retrofit**(无 cross-attention、KV 单源投影 + 跳层),且是开源生产级(Snowflake,vLLM 落地)。
- DeepSeek-V4.1-Flash CED:from-scratch(§4 见下),非 conversion。
- 未找到任何"在 looped/recurrent-depth 模型上做 cross-decoder retrofit"的先例。**该交叉格是空的。**

### 转换证据强度总评

| 转换 | 训练成本 | 质量损失 | 与本案距离 |
|---|---|---|---|
| MHA→MLA(MHA2MLA) | 3-6‰ pretrain token,部分参数 | -0.5~-1.3pp | 参数化转换，非跳层 |
| **跳层 retrofit(SwiftKV)** | **680M token,<3h×8H100,只训 QKV proj** | **-1.4pp(叠 cache 压缩)** | **机制同构，最直接先例** |
| GQA→MLA/GateSWA(AttnEditing) | ~8B token，渐进蒸馏 | -1.2~-3.4pp | 换注意力类型 |
| dense→DSA(V3.2) | 943.7B token 全参 | ~parity | 成本不可行域 |
| looped 架构 retrofit | **文献空白** | — | 本案所在格 |

## 3. looped transformer 的特殊性——YOCO 式改造在 Inkling 上的语义

### U-MoLT(arXiv 2611.34923)prefill skip 核验

一手核验(abstract + [档案] molt-analysis-2026-12-03 的 35 页全文精读，两处一致):U-MoLT 把层劈成 looped encoder(反馈路径内)+ cross-only decoder(**反馈路径外**),命题 2(附录 B.3)证明 decoder 在中间 loop 与非末尾 prompt 位置的遍历**精确无损可省**——"skips unused decoder traversals without changing predictions"(abstract 原句)。**无损的前提是架构原生分离：decoder 输出不回灌。** Inkling 全部 24 层都在跨 pass 反馈路径内(residual + LoopMessage 同位置耦合),pass-skip 天生有损[档案，已封案]。其 100B token 级 Qwen3.5 适配训练在我们预算下不可行(差 1-2 个数量级,[档案] §4 估算 8×10²⁰ FLOPs ≈ Kaggle 35+ 周)。

### "全局 KV 编码一次"在 pass 边界上的语义——三个结构性障碍

1. **编码主体不存在**:YOCO/CED 的"encode once"发生在**层堆叠中点**;looped 模型跨 pass 共享物理层，不存在"前半层 vs 后半层"的自然劈分。唯一能劈的是 **pass 轴**——但 pass-1 末态不是"encoder 输出"的语义等价物：它是**中间计算态**,pass-2/3 还要在其上做真正的深加工。Loop-Behind 归因(清华,[档案] PIPELINE-STATE L254):loop 收益 6.8/7.2 分来自**深层 KV 供后人读**——即 pass-2/3 的 KV 才是价值载体，用 pass-1 态投影替代它们恰恰砍掉价值本体。
2. **跨 pass hidden/KV 不相似**:wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019(接近正交)[档案]。SwiftKV 的前提(深层 hidden 相似度 >0.5)在**层轴**上成立与否未测，在 **pass 轴**上已证伪。YOCO 式 re-proj 若作用在 pass 边界，起点就是坏的。
3. **无损与有损的分界线在 decode 读什么**:U-MoLT 无损因为 decode 读的 decoder 不在反馈路径;Inkling decode 读 final-pass KV，意味着 prefill 浅 pass 的信息**必须**经由反馈通道(残差+message)流入 final pass——任何 pass 级跳过都改变了这条链的输入。**这不是工程量问题，是图论后果**(同 [档案] 对 MoL 的判词)。

### 与 loop 架构兼容/矛盾清单

| 机制 | 兼容性 |
|---|---|
| last-KV discipline(decode 只读 final-pass KV)+ gate-bias 适配 | **兼容**——不改变图结构，只训练模型在浅 prefill 输入面下工作。即现行 passskip/loopgate 路线 |
| SWA ring 天然 bounded replay | **兼容且免费**(见 §5) |
| pass 级无损 skip | **根本矛盾**——反馈路径内无计算可省 |
| re-proj 跨 pass KV 投影 | **与现状矛盾，训练后可重新评估**——若 last-KV 训练收敛，模型本来就只依赖一份 KV,re-proj 问题消失(被吸收而非解决) |
| YOCO/CED 层轴劈分 | **部分兼容**:Inkling 的 20 SWA/4 global 在层轴上已有劈分雏形，但 3-pass 重复执行让"上半层跳过"的省算被 pass 数稀释——砍掉的是 24 层里的一半 × 每个 pass,而不是 48 visit 的一半，除非与 pass-skip 叠加 |

## 4. DeepSeek-V4.1-Flash 的实际架构(arXiv 2609.19969)——纠正命名，精确机制

一手核验(HTML v1,§2/§2.2/§3.2.2/§4):

- **不是 YOCO，是 CED(Causal Encoder-Decoder),论文§2.2 原句:"inspired by YOCO (Sun et al., 2024)"**——用户说的"yoco 结构"血统正确、名字不精确。
- **机制**:40 层 = 20 causal encoder + 20 decoder。decoder(l>L/2)的**全局注意力 KV 不从自己的 hidden 投影，而是从 H_{L/2}(encoder 末态)用逐层独立投影矩阵 W_l^{KV} 产生**——"This design allows CED to compute only the first half of the layers during the prefill phase"(§2.2 公式 1 及正文)。**逐层独立 re-proj**——注意这正是 U-MoLT 消融 re-proj.>shared>self 的工业验证[档案互证]。
- **SWA 不走 re-proj**:每层 SWA KV 仍从本层 hidden 算("layer-wise computation"),这逼着 decoder 在 prefill 末尾必须回放——于是有 **Decoder SWA Bounded Replay**(§3.2.2):"at every prefill, we replay the last n_win tokens of the prompt … use the resulting decoder SWA KV only for decoding, not for prefix caching",并且"we additionally simulate the same replay during post-training for train-aware adaptation"——**即后训练期就把这个近似面训进去**。
- **总账**:prefill 复杂度 O(NL)→O(NL/2 + n_win×L/2)≈O(NL/2),**prefill 激活参数 8B vs decode 16B**;全局 KV cache 890 字节/token(V4-Flash 的 1/4,CSA2 跨层复用+FP4)。
- **训练方式**(§4):45T token **from-scratch** 多模态预训练,sparse attention 从头训、无 dense warmup。**CED 没有任何 conversion 证据;DeepSeek 自己也是从头训的。**
- 诚实边界(§6 原话):"approximate state reconstruction in SWA Bounded Replay may still cause capability degradation in untested boundary cases"——官方自己承认近似有未表征的鲁棒性边界。

## 5. 判决输入——三条候选路径排序

### 先定物理账:Inkling prefill 的钱花在哪

- 实测 prefill 500–750 tok/s(1K-4K 生产长度,M1 Max)[档案 wave53],且 wave53 给出关键证据：nanoattention 在 M3 Ultra 上 1219-1530 tok/s 按带宽归一到 M1 Max = 595-747,**与我们基本重合——prefill 已在带宽效率线上**。粗算交叉验证:1.26 GFLOP/token(48 visit、MoE top-8 主导)×750 tok/s ≈ 0.94 PFLOPS,恰在 M1 Max 实测矩阵吞吐区间——**prefill 是计算/带宽双饱和，参数 FLOPs 占绝对主导**(注意力二次项在 ≤4K 生产长度下可忽略,SWA 线性)。
- 推论：**砍 visit 数的收益近似线性**(SwiftKV 式 l/L 缩放在 Inkling 对应"少跑 pass × 层");32K+ 长上下文另有注意力二次项红利，但生产流量在 1-4K。

### 路径 A:训练适配的 prefill pass-skip(现行 passskip/loopgate 路线)——**ADOPT(已在队列，确认优先级)**

- 机制:decode 只读 final-pass KV(last-KV discipline),prefill 跑 1-2 pass,未写槽位为零面,gate-bias(1.33M 参数)训练模型在该输入面下工作[档案 prefill-passskip-design]。
- 理论收益上限:N=2 省 1/3 visit → **~1.5× prefill**;N=1 省 2/3 → **~2.4-3×**(设计文档预注册门 1.4×/2.2×)。换算:500-750 → 750-1100(N=2)/1200-2200 tok/s(N=1)。
- 成本:Kaggle 单卡 9h 窗口 probe(1000 步),payload 已写好在排队。**<20GB 约束满足**(adapter 1.33M 参数)。
- 风险：零和杠杆(MoLT Table 3:偏置末 pass 监督抬浅 pass CE)+ Loop-Behind 归因说深 KV 才是价值本体——N=1 档质量天花板未知，设计文档的退路条款已覆盖。
- **与 loop 兼容性：唯一根本兼容的训练路线。**

### 路径 B:SwiftKV/CED 式 cross-decoder retrofit(层轴+pass 轴混合跳层)——**MONITOR(文献空白格，前置依赖未满足)**

- 设想:pass-1 全算，pass-2/3 的 prompt 位置 KV 从 pass-1 末态 re-proj(U-MoLT/DeepSeek 双重背书的逐层独立投影),decoder 只对末尾位置全算。
- 理论上限：省 ~2/3 的参数 FLOPs,**与路径 A 同量级甚至更好**(因为 A 的零 KV 面是病态输入，B 的 re-proj 面至少是真实 hidden 的投影)。
- **但有三个前置问题全部未解**:(1) 跨 pass hidden 不相似(cos 0.008-0.019),SwiftKV 的 SimScore 动机在 pass 轴不成立——需要先测 pass-1 末态对 pass-2/3 各层 hidden 的**逐层**相似度/可预测性(q40 htap 数据已有部分素材);(2) 训练成本：SwiftKV 式只训投影 ~680M token,但 Inkling 是 MoE+looped,无先例，估计 1-10B token 区间,Kaggle 9h/槽 × 若干槽**边界可行**;(3) 与路径 A 的目标冲突:A 训练 decode 只用 final-pass KV,B 训练 decode 用 re-proj KV——**两者是竞争性的 last-KV 语义，不能同时训**。
- 触发条件：路径 A 的 N=2 判决落地后，若质量损失集中在"零 KV 面"而非"少算了 pass",则 B 是升级版;若 A 直接达标,B 的增量价值骤减。

### 路径 C:系统侧无训练优化(bounded replay 的 Inkling 版本)——**ADOPT 其子集(零成本)**

- **SWA bounded replay 在 Inkling 免费成立**:ring 缓冲(pos & 1023)结构上就只保留最后 1024 token 的 SWA KV——DeepSeek 花一篇文章 + 后训练模拟解决的问题，我们的架构天然免疫。**无需任何工作，记录即可。**
- 真正的系统侧收益不在 prefill 本身，而在**prefill 不阻塞 decode**:wave53 实测 1K prefill 1.3-2 秒内所有 decode 流退回 plain(31→~10 tok/s/流)。双槽优先调度已做(~50% 完成时间改善,[档案] Inkling-双槽并发预填充)。剩余子集:chunked prefill 与 verify 时间片化——serving 工程，非架构问题。
- 理论收益：不改单请求 prefill 速度，但混合负载下**消除 1.3-2s × 并发流数的 decode 停摆**——在真实 serve 流量上等效收益可能超过路径 A 的 1.5×。

### 矛盾/兼容矩阵

| | 路径 A | 路径 B | 路径 C |
|---|---|---|---|
| loop 架构 | 兼容 | 待证(前置测量缺失) | 天然兼容 |
| 与 DSA 路线 | 正交 | 正交 | 正交 |
| 彼此之间 | — | **last-KV 语义互斥** | 与 A/B 均可叠加 |

## 6. 判决建议与实验设计草案

### 分类

| 项 | 判决 | 理由 |
|---|---|---|
| YOCO 架构本体(from-scratch) | **REJECT** | 重训不可行；且其最大红利(O(N²)→线性注意力)Inkling 已由 SWA 吃到 |
| CED/SwiftKV 式 re-proj retrofit | **MONITOR** | 转换范式证据强(SwiftKV -1.4pp@680M token),但 pass 轴前提证伪、层轴收益被 pass 稀释、与路径 A 语义互斥；触发条件见 §5-B |
| U-MoLT 式无损 pass-skip | **REJECT(维持封案)** | 架构前提缺失 + 100B 级训练不可行，[档案]已判，本轮一手核验无新信息推翻 |
| **路径 A:passskip/loopgate 训练适配** | **ADOPT(维持队列，优先级确认)** | 唯一兼容路线，成本已在预算内，预注册门已写 |
| **路径 C:serving 侧 decode 保护** | **ADOPT(零训练子集立即做)** | bounded replay 免费；chunked prefill/verify 时间片化是纯工程 |
| loop forcing 损失加权(1:2/1:4 偏置末 pass) | **ADOPT(零成本配置项)** | MoLT Table 3 实测,[档案]已立项，本轮复核维持 |

### 实验设计草案(若要推进路径 B，预算内)

前置测量(零训练,<20GB 本地，1-2 天 GPU):
1. **pass 轴 SimScore 复测**:用 q40 htap 已有 tap 数据 + gen512 补采，计算 pass-1 末态 vs pass-2/3 各层 hidden 的余弦与 ridge 可预测性(逐层)。**判决门：若 pass-2 输入层 hidden 不可从 pass-1 末态线性预测(cos<0.5),路径 B 直接关闭，不再留 MONITOR。**
2. 若过门:Kaggle graft 实验——冻结全部主干，训练逐层 re-proj 投影(估 ~50-100M 参数)+ teacher forcing 蒸馏(SwiftKV 协议移植),500M-1B token 探针档,**预注册门:GSM8K ≤2pp 降、prefill tok/s ≥1.8×、且必须打赢路径 A 的 N=2 档同质量点**。
3. 失败即归档:SwiftKV 前提在非 looped 层轴成立、在 looped pass 轴不成立，即为可发表的负结果。

### 给主线的输入(一句话版)

prefill 架构改造的钱在**砍 visit**;唯一能砍 visit 又不违反反馈图论的路线是**训练适配的 pass-skip(路径 A,已在排队)**;YOCO/CED 是这条路线的 from-scratch 对照系与 re-proj 零件供应商，不是可移植的架构；swift 路径 B 留 MONITOR,判决钥匙是一天的 htap 测量。

---

## 附：本轮一手核验清单

| arXiv | 核验内容 | 状态 |
|---|---|---|
| 2405.05254 (YOCO) | §2/§2.3/§4.1/§4.4 全文精读；conversion 相关词零命中 | ✅ 一手 |
| 2410.03960 (SwiftKV) | §3.2/§3.4/§B.1/Table 7；成本与质量数字 | ✅ 一手 |
| 2502.14837 (MHA2MLA) | abstract/§1/§4.1/Table 1；3-6‰ 与 SVD 配方 | ✅ 一手 |
| 2512.02556 (DS-V3.2) | §2.1.1 dense warmup 2.1B + sparse 943.7B | ✅ 一手 |
| 2604.05688 (AttnEditing) | abstract/§5/§6/Table 3；2B+6B token,Qwen3-8B 质量表 | ✅ 一手 |
| 2609.19969 (DS-V4.1-Flash) | §2.2 CED 公式与正文/§3.2.2 bounded replay 原文/§4 45T from-scratch | ✅ 一手 |
| 2611.34923 (MoLT/U-MoLT) | abstract 核验 + [档案] 35 页精读交叉一致 | ✅ 一手+档案 |
| 2611.29704 (loop-count schedules) | abstract 核验(R 采样下界决定性、{2,3,4} 最优) | ✅ 一手(仅 abstract，未精读) |

档案交叉引用：molt-analysis-2026-12-03.md、molt-adaptation-analysis.md、prefill-passskip-design.md、arch-adaptation-design.md、wave53-cbserver.md、canonical-evidence.md(q38)、PIPELINE-STATE.md(L254 Loop-Behind)。未验证项:Inkling 跨 pass hidden 逐层相似度(路径 B 前置测量，本文已列为判决钥匙)。
