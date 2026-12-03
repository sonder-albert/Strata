# MoLT/MoLA(arXiv 2611.34923)适配 Inkling-2-Mini 判决研究笔记

日期:2026-12-03。依据:论文原文(arXiv 2611.34923v1,2026-11-25,35 页全文精读,含附录 B 证明与成本表)+ GitHub hustvl/MoLT 仓库核查(2026-12-02 更新)+ 本仓库档案(`arch-adaptation-design.md`、`swa-ring-audit-2026-12-03.md`、`glm54-loop-architecture.md`、q33 实测)。性质:**只读研究,未改代码、未跑 GPU、未动 git**。

**问题**:MoLT 的"KV 作为跨循环记忆 / U 形解耦 / 单遍历解码"对 Inkling-2-Mini(24 层×2pass looped MoE,128 专家 top-8,SWA-1024,M1 Max 带宽受限)是已有之物、可移植零件,还是训练侧不可达的架构?

---

## 判决摘要

1. **MoLA 的跨循环 KV 不是我们已经有的东西,反而是我们的反例**:Inkling 的跨 pass 耦合全部走**同位置**通道(pass-1 末态 hidden + LoopMessage 门控写入),KV 逐 pass 私有重算;MoLT-KV 恰恰靠**消灭同位置跨循环依赖**获得单遍历解码。两者方向相反,固定 checkpoint 上零可迁移性——但 MoLT-R 消融给"跨 pass 深度读取有真实收益"提供了独立证据,互证我们 attn_res×loop 路线。
2. **U-MoLT 的 prefill 跳过与我们自己的 prefill pass-skip 想法同构但前提截然不同**:它的跳过是**精确无损**的,因为 cross-only decoder 在反馈路径之外(附录 B.3 命题 2);我们 trunk 全在反馈路径里,pass-skip 天生有损,必须靠训练逼近。论文给的训练前提(loop forcing)恰好是我们 LoopFill/LoopAhead 死刑判决里缺的"all-depth supervision",**可拆出来单独立项**。
3. **推理侧无 training-free 零件**:单遍历 MoL 解码在 Inkling 上数学不成立(反馈含同位置项),这不是工程量问题是架构前提。训练侧 100B-token 持续预训练在我们的 Kaggle/Tinker/魔搭预算下**完全不可行**(差 1-2 个数量级,见 §4 估算)。
4. **意外收获**:论文 Table 3(loop 损失权重 1:1→1:4)是"每 pass 监督信号如何此消彼长"的稀缺对照实验,直接告诉我们浅 pass 质量与深 pass 质量是**零和但有杠杆**的关系——这是我们在 ctrlgate/loopgate 训练配置里可以零成本借鉴的超参先验。

---

## 1. MoLA 的"跨循环 KV"在 Inkling 里是不是已有之物?——判决:不是,而且结构方向相反

**论文证据(§3.1-3.2,Fig. 1/3,Table 1)**:

MoLT 家族三变体的反馈接口:
- **MoLT-R**:loop residual(pass-1 末态作为 pass-2 输入)+ MoLA 直接读**前一循环全部层在同位置 t 的 local KV**——残差保留,额外加同位置跨循环 KV 读取。
- **MoLT-KV**:**embedding 重启**(每个 loop 从 token embedding 重新开始,不继承上一 loop 的 hidden)+ 每层把前一 loop 的归一化输出 z^(r-1) 投影成 memory KV,只在 **j < t 严格前缀**位置读取。原文:"these rules remove same-position cross-loop dependence while retaining contextual feedback"(§3.1)。
- 纯 Loop Model baseline(论文 Fig. 3a):只靠残差流传递,"No direct cross-loop KV reads"。

**我们的结构事实(代码+档案核对)**:

Inkling-2-Mini 是 depth-loop(24 层应用 2 次,48 visit),不是 sequence 递归:
- pass-2 第 ℓ 层的输入残差流**直接来自** pass-1 第 ℓ 层在同位置 t 的输出(loop residual 家族)+ LoopMessage 门控(`Inkling2LoopMessageAttentionResidual`,每层 4 个学习 query 从上一 block 状态检索)——**同位置跨循环耦合是 Inkling 的核心计算图**,不可移除。
- pass-1 与 pass-2 的 KV 各自投影、各自存储(逐 pass 独立 ring,`swa-ring-audit` Q1 已核实写路径纯位置函数;LoopBridge fold 是 pass-1 ring → pass-0 ring 的显式拷贝)。**pass-2 的注意力从不直接读 pass-1 的 KV**;跨 pass 信息只能靠残差流和 message 门控间接流入 pass-2 hidden,再由 pass-2 自己重新投影 KV。
- 论文 Table 1 对照系里,Inkling 最接近的格子是"Loop Model"(residual state / current-loop sequence KV / no depth KV / N traversals),外加 attn_res 这个 **pass 内**的 depth 混合表面(对应 MoDA/`cur. layer` 一档,且是 learned-query 检索而非 KV 直读)。

**结论**:MoLA 的两个关键件——(a) 前一循环同位置 KV 直读(MoLT-R)、(b) 前缀 memory KV + embedding 重启(MoLT-KV)——**Inkling 一个都没有**。不是"已经有了",而是:Inkling 的反馈走同位置 hidden 通道,MoLT-KV 的省算前提恰恰是把这个通道删掉换成前缀 KV 通道。**对我们的实测档案而言这是负结果互证**:q33 显示 pass-2 重新路由到几乎全新的专家集(重叠 0.53-0.65/8),与"pass-2 是独立重算而非缓存回放"的结构事实一致;MoLT 论文则告诉我们,若想利用这种重算冗余,正确方向不是缓存 pass-1(我们已判死),而是**训练期就改变反馈接口**——那是架构手术,不是推理优化。

**互证项**:MoLT-R 消融(论文 Table 2,方法 (5)/(6) vs (2))显示**残差反馈之上再加跨循环同位置 KV 直读,零参数成本下 CE 降 0.013-0.015**。这是"跨 pass 中间表征有真实可读信息"的独立证据,与我们 attn_res×loop 路线(arch-adaptation-design §4)方向互证——Inkling 的 LoopMessage 检索 query 是 zero-init 的、每层仅 4 个 query 的窄通道,MoLT-R 的 dense 直读是它的全带宽版本。

## 2. U-MoLT 的 prefill 跳过 vs 我们的 prefill pass-skip——判决:同构但不同前提;唯一可拆零件是训练配方

**论文机制(§3.3、附录 B.3 命题 2)**:U-MoLT 把 L 层劈成 looped Encoder(L_E,记忆构建,在反馈路径内)+ cross-only Decoder(L_D,预测读出,**在反馈路径外**——decoder 输出不回灌 encoder,decoder 只读 encoder 输出的投影 KV)。命题 2 证明:decoder 在中间 loop 和非末尾 prompt 位置的遍历可以**精确省略而不改变任何被请求的预测**。这纯粹是图论后果:不在反馈路径里的计算,不跑就不跑。

**与我们想法的同构与差异(arch-adaptation-design §3)**:

- 同构:两者都想省 prefill 的冗余遍历,都建立在"预测只需要最后一个位置"的观察上。
- 差异(决定性):U-MoLT 的省略无损是因为**架构上预测读出与记忆构建已经分离**;Inkling 是单一 trunk,所有 24 层都在跨 pass 反馈路径内,pass-1 的每个位置都供养 pass-2。我们在固定 ckpt 上跳 pass-1 的任何部分都改变 pass-2 输入 ⇒ **有损近似**,只能靠训练把模型改造成"近似可分离"。这正是我们 loopgate 路线(last-KV discipline)的既定定位,MoLT 论文没有改变这个判决,但给了它**精确的架构对照系**:我们的 yoco/CED 式改造本质上是把 Inkling 往 U-MoLT 方向推半步(论文自己也承认 U-MoLT 灵感来自 YOCO/CED,§1/§2 引 [14, 55, 56])。
- **新信息**:论文 §5 讨论了为什么 U-MoLT 只循环一半层却比全层 MoLT-KV 质量更好——"representational decoupling":深层同时承担"向 next-token 分布坍缩(预测)"和"为未来 token 保真记忆"两个冲突职责,U 形劈开物理隔离。Inkling 的 20 SWA + 4 global(DSA 候选层 {4,8,…,92,93})拓扑恰好已有类似劈分的雏形;**这给"哪些层当 encoder 哪些层当 decoder"的适配设计提供了一个非平凡先验:不是越深越该当 decoder,而是按职责冲突劈**。

**训练侧前提(论文明示)**:

- loop forcing(§3.4):**每个 loop 都加 next-token 监督**,loss 加权 α_r 归一化;允许梯度跨 loop 回传(或 detach 也行,消融里 detach 版本质量不差——§4.4 用的是 detached checkpoint)。
- 三个配合设计(§3.4/B.2):shared-readout supervision(对齐各 loop 输出)、embedding restart 锚定、output/QK normalization 稳定激活。
- **注意**:即使有了 loop forcing,单遍历解码也只在 loop KV 接口(embedding restart + 严格前缀)下成立。在 Inkling 的 residual 反馈接口上,loop forcing 能给的是"浅 pass 变得可独立读出",**给不了**"pass-1 整体跳过"——后者必须额外改反馈接口(embedding restart 级手术)。

**Training-free 推理侧可拆零件:无**。逐项排除:
- MoL/MoL-Hybrid 单遍历解码:依赖严格前缀反馈,Inkling 不满足 ⇒ 数学不成立,非工程问题。
- decoder omission:Inkling 无 cross-only decoder ⇒ 无对象可省略。
- memory KV 缓存复用:Inkling pass-1 的 KV 不是 memory KV(投影源不同、位置语义不同),硬复用 = q33 已判死的跨 pass 复用家族。

## 3. "计算深度与信息传播深度分开控制"对我们魔改路线的优先级影响——判决:不翻盘,但给 yoco/dsa 路线加了两个设计先验

**论文证据(§3.5/B.3)**:MoL 解码下单次遍历并不等于单层深度——memory KV 跨 token 递归传播 + depth attention + U-MoLT decoder 共同保留了多 loop 的前缀计算,"even with an equal split L_E = L_D = L/2, U-MoLT reaches at least 3L/2 blocks of causal path depth over earlier tokens, compared with at most L in a non-looped L-layer Transformer"。即:**省的是重复遍历,不是逻辑深度**。

对我们四条路线的影响:

1. **yoco/prefill pass-skip(arch §3)**:优先级**确认不变**,新增设计先验——(a) decoder 用**逐层独立 KV 投影**(re-proj.)读 encoder 输出,论文 6 组对照全部 re-proj. > shared > self(CE 差 0.014-0.021,Table 2),我们 loopgate 适配若走到 cross-decoder 形状,投影层数不能省;(b) hybrid backbone 上 decoder 保留自身序列混合器反而更好(Qwen3.5 适配里 CT1 保留 decoder-state GDN 全胜 CT2 的纯 cross-only,Table 8)——Inkling 有 shortconv/attn_res 混合器,这条直接相关:**不要追求纯 cross-only**。
2. **dsa 路线(arch §2)**:MoLA 的"joint softmax 混合 sequence KV 与 depth KV、无单独学习门控"是 depth/sequence 混合注意力的又一个实例(承 MoDA),与 GLM-5.4 的 per-pass gate 证据并列,**互证 attn_res 家族方向正确**;不改变 DSA 适配本身。
3. **latentmoe/engram**:零影响。MoLT 完全不碰专家维度(其 3B MoE 只是载体)。
4. **新增一条反向信息**:论文 §5 "preliminary observations"称 MoLT-R 相对纯残差的增益**随有效计算深度增长而放大**("information dilution in a single residual stream becomes more severe")。Inkling 48 层有效深度比论文 12 层 S-size 深得多——**这意味着跨 pass 直读类适配(attn_res×loop)在 Inkling 上的潜在收益比论文小模型上更大**,是优先级的小幅上调信号(推断,非实测)。

## 4. 训练成本量级估算——判决:100B-token 级适配对我们不可行,差 1-2 个数量级

**论文实际预算**:Qwen3.5-0.8B-Base(dense,0.8B)持续预训练 100B token,global batch 1.05M token,AdamW(§4.5)。这是论文里**最小**的适配实验。400B-token 的 from-scratch 实验(700M/1.5B/3B-MoE)更远,不必算。

**换算到我们**(以下均为推断,误差 ±50% 内不影响结论):

- Inkling-2-Mini 2-pass decode 每 token 有效计算 ≈ 2×(attn trunk + top-8 专家激活)。以 660M-active 的论文 3B-MoE 为参照(其规模与 Inkling 激活量同量级),训练一步成本 ≈ 3× 前向。**100B token ≈ 100e9 × 0.66e9 × 6 FLOPs × 2(loop 加倍) ≈ 8×10^20 FLOPs**。
- Kaggle(P100/T4×2,周 30h,有效吞吐按 30 TFLOP/s 乐观估):≈ 3×10^13 FLOP/s 有效 → **约 7400 小时 ≈ 35+ 周连续**。且 Kaggle 单 session 限时、显存装不下 Inkling bf16(26GB ckpt 已超 /kaggle/working 20GB,实测档案已记),**实际上不可行,不是慢的问题**。
- Tinker/魔搭 Twinkle:均为 **LoRA 级**托管微调(且 Twinkle 免费层只 host Qwen3-27B 轮换单模型,档案已记)。MoLT 式适配需要动架构(embedding restart、memory KV 投影、逐层 decoder 投影)+ 全参数持续预训练,**超出 LoRA 服务的能力边界**,与算力多少无关。
- 结论:**MoLT-KV/U-MoLT 适配 Inkling 的训练路径在我们的预算下整体关闭**。可负担的只有 Kaggle 级 graft 小实验(engram/dsa/loopgate/latentmoe 队列现状),而那些实验的论证不依赖 MoLT。

**但有一个便宜的例外**:loop forcing 的**损失加权配方**(Table 3:1:1 / 1:2 / 1:4 对照)是纯训练超参,零架构改动。我们 loopgate/ctrlgate 训练本来就要决定"浅 pass 要不要监督、权重多少"——论文给了稀缺的对照数据:加重末 loop 权重(1:4)持续压低末 loop CE(3.279→3.272)但抬高首 loop CE(3.306→3.322),**两 loop 质量零和、杠杆可调**。若我们的目标是"pass-1 可当草稿/可跳过"而推理只用 pass-2,则应**偏置监督到 pass-2**(1:2 或 1:4),而不是朴素 1:1。这条直接进 loopgate 训练配置。

## 5. 零件清单(RIVET 格式)

### 不可移植主体(关闭)

| 件 | 关闭原因 |
|---|---|
| MoL/MoL-Hybrid 单遍历解码 | 架构前提缺失:Inkling 反馈含同位置依赖,严格前缀条件不满足。推理侧永久关闭,除非未来重训 loop-KV 接口模型。 |
| U-MoLT decoder omission | 无 cross-only decoder 可省略;trunk 全在反馈路径。关闭。 |
| MoLT-KV embedding restart 反馈接口 | 需要从头训或 100B 级持续预训练(§4:不可行)。关闭。 |
| memory KV 缓存复用 | 与 q33 死刑家族同源(跨 pass 复用在固定 ckpt 上无结构对应物)。关闭。 |

### 可移植零件(训练侧,成本低)

| 零件 | 内容 | 落点 | 证据等级 |
|---|---|---|---|
| **P1 loop forcing 损失加权** | 每 pass 加 next-token 监督,按 1:2/1:4 偏置末 pass;shared-readout 对齐(各 loop 共享 LM head 读出,Inkling 天然满足) | loopgate/ctrlgate 训练配置,零新增成本 | 论文 Table 3 实测 + B.2 分析 |
| **P2 U 形劈分的"职责冲突"先验** | 深层同时服务预测坍缩与记忆保真是冲突的;适配设计按职责劈而非按深度劈;hybrid 架构里 decoder 保留自己的序列混合器(不要纯 cross-only) | yoco/dsa 适配设计文档更新 | 论文 §5 + Table 2 re-proj 消融 + Table 8 CT1>CT2 |
| **P3 逐层独立 decoder KV 投影** | 若走到 cross-decoder 形状,每层独立投影(re-proj.),不要 shared,不要 self | 同上,设计约束 | Table 2 六组对照一致,CE 差 0.014-0.021 |
| **P4 跨 pass 深度直读的增益-深度正相关** | 48 层有效深度下 attn_res×loop 类适配收益预期比小模型更大,优先级小幅上调 | arch-adaptation-design §4 排序 | 论文 §5 preliminary observation(推断级) |

### 与已有判决的冲突/互证

- **互证**:LoopFill/LoopAhead 浅 pass 死刑的根源("没有 all-depth supervision")被论文反向确认——loop forcing 恰恰是补这个监督的训练机制,且论文显示它需要 feedback 接口配合才能走到单遍历。**我们的死刑判决对固定 ckpt 推理侧不变**(浅 pass 一致率 1.9-2.4% 是实测),但训练侧的路被论文点亮了:不是"浅 pass 预测不可能",而是"浅 pass 预测需要 loop forcing 训练,且即使训了也只在 loop-KV 接口下能换到单遍历收益"。
- **互证**:跨 pass router 复用死刑(q33)与 MoLT 设计哲学一致——论文也没有复用任何跨 loop 的计算,而是重投影 memory KV;冗余的利用方式在训练期决定,不在推理期打补丁。
- **无冲突**:RIVET 字节经济性判决、LoomKV 思路、ARLoop 6 层 attn_res 背书均不受 MoLT 影响(正交或同向)。

## 6. 与 GLM-5.4 的关系——判决:论文未提及,无核对对象;间接互证已在档案中

全文检索:**论文不含任何 GLM 引用**(35 页正文+附录零命中)。两者关系是结构趋同而非互相引用:GLM-5.4 的跨 pass DSA 索引复用 + per-pass 门控残差写入(见 `glm54-loop-architecture.md`)是"在 loop 架构内架构化跨 pass 复用"的旗舰先例,MoLT 是同一公理的学术化(训练原生)。对我们的增量信息已经在 §3/§5 零件 P2/P4 里吸收,无需另立项核对。

## 行动建议

**立项(低成本,进现有队列)**:

1. **loopgate 训练配置更新(零成本,立即)**:采用 loop forcing 加权 1:2 或 1:4 偏置 pass-2,shared-readout 已在(Inkling 共享 LM head)。写入 `train_loopgate_cloud.py` 的下一个 revision 的注释与配置默认值。证据:本文 §4 末段。
2. **arch-adaptation-design §3/§4 增补两段先验(纯文档)**:U 形职责劈分先验(P2)+ re-proj 约束(P3)+ 深度正相关信号(P4)。下一次该文档修订时并入,不单独开任务。

**关闭(记录即归档,不再勘探)**:

3. MoL 单遍历解码、decoder omission、memory KV 复用的推理移植:**关闭**,理由永久(架构前提)而非暂缓。
4. MoLT-KV/U-MoLT 接口的持续预训练适配:**关闭**,预算差 1-2 个数量级且超出 LoRA 托管服务边界(§4)。若未来出现 8×A800 月级算力或官方放出 loop-KV 重训的 Inkling 系 checkpoint,可重估——届时本文档是评估起点。

**仅需记录(不动任何计划)**:

5. hustvl/MoLT 仓库现状(2026-12-02 核查):仅放出 BlaGPT 上的最小 U-MoLT 实现 + Table 2 (26) 配置 + MoLA Triton kernel;**MoL-Hybrid 解码实现和大规模预训练配方在 TODO 里未发布**。即使将来想复现 loop forcing,当前仓库不够,需要等后续 release 或自己写(工作量约等于重写训练循环,再次印证训练侧关闭判决)。
6. MoLA Triton kernel(`libs/mola_triton`)是 GPU 实现,与我们 Metal 引擎无复用路径;若 attn_res×loop 适配真走到 dense depth-attention 形状,Metal kernel 要自写,但那是该适配立项后的事,不在本笔记范围。

---

## 附:关键数字速查

- 论文:U-MoLT vs OLMo3 3B-MoE(660M active):10 域 PPL 13.99→13.24,10 任务 acc +2.1pp;700M 1.7× token 效率(232.8B 匹配 400B);Qwen3.5-0.8B CT 100B:11 域全胜,mean CE 2.496→2.480,1.4× token 效率;MoL-Hybrid-1/2 vs fixed-2loop:S-size 总时延 -46.7%/-46.5%(MoLT-KV)、-31.5%/-28.0%(U-MoLT),ΔPPL ≤ +0.039;4,096 prompt + 64 decode:U-MoLT MoL-Hybrid-2 996.6ms ≈ OLMo3 1000.6ms(fixed-2loop 1974ms)。
- 关键消融:depth KV X-loop vs 无:CE 3.299→3.284(MoLT-R dense);re-proj > shared > self:CE 差 0.014-0.021 / 0.009-0.018;loop 损失权重 1:1→1:4:loop-2 CE 3.279→3.272,loop-1 CE 3.306→3.322(零和)。
- 我们的档案:跨 pass 专家重叠 0.53-0.65/8(随机 0.5);浅 pass 一致率 1.9-2.4%;Kaggle bf16 ckpt 26GB 已超 /kaggle/working 20GB。
- 成本量级:100B-token CT ≈ 8×10^20 FLOPs(Inkling 2-pass 口径)≈ Kaggle 35+ 周连续——不可行。
