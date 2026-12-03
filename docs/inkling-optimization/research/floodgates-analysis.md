# Floodgates 深度评估 — Inkling-2-Mini / strata Metal 移植判决

日期:2026-12-03(第二版,纳入门 A/门 B 实测与 LoopDelta-TQ 翻案证据;替代 12-01 初稿)。
论文:arXiv 2611.33896 *"Looped Models are Fast Multi-Token Predictors"*(Floodgates,Suleymanzade / McLeish / Kim / Kim / Bosselut,EPFL 系)。v1 单版本。
快照:`~/dageno-modelbench/research/floodgates/`(abs.html、paper.html、paper.txt、repo/ = `github.com/MisakiTaro0414/floodgates` depth-1 clone)。
标注约定:[论文] = 作者声明/测量,[代码] = 本地 clone 源码事实,[实测] = 我们自己在 Inkling/strata 上的测量,[推断] = 分析性外推。

## 判决(先给结论)

**GO(有条件)— 训练配方移植线,且必须先于训练做完 merged-verify 架构规划**。前置证据已全部落地且偏正面:

- 门 A(无训练线性通道):**全灭但非死刑** — pass-1 hidden 对未来 token 的线性可预测性不超过 persistence 基线(ridge cos 0.24-0.35 vs persistence 0.68-0.74,见 floodgates-gatea.md)。含义:LoRA 必须从头构建跨 token 动力学,不是"激发已有表征"。[实测]
- 门 B(无训练 deep-cache agreement,n=670):**rR_agree=0.9537 vs r1_agree=0.8299,deep cache 全程 0.91+** — Inkling 不存在 Ouro 综合征(未训练读 deep cache 反而从 88% 掉到 33%)。预注册判决命中第一档,LoRA 买的是 refinement 而非从零构建。[实测]
- cross-pass KV cosine 0.94-0.96(L11,修正配对后):LoopDelta-TQ 条目,12-03 翻案。[实测]

一句话:Floodgates 对 Inkling 的核心价值不是"又一个 drafter",而是**给 merged-verify 架构提供一个用全参数、读 deep KV、一次 loop 并行出 12 token 的 drafter** — 这正是 megakernel-zoo 实测的"最大单项 spec win"所需要的 drafter 形态。它不替代 merged-verify 架构工作,它**就是**该架构缺的最后一块。排期纪律不变:draft 对齐在路线图最后,门全开之后也排在 ctrlgate/engram/D-cut 收尾与 infra 重构之后。

## 1. 精确机制(论文 + 代码核对)

### 1.1 哪个 loop 做 draft、draft 几个 token

- draft 用 **shared block 的一次 loop 迭代**(R=4 模型上是 1/4 个 decode step,R=32 模型上是 1/32)。不是前 L 层,不是独立网络 — 是共享权重块本身,因此**用全部参数**。[论文 §3]
- 构造:最新 token x^t 之后追加 **k 个 mask token**(同一个可学习向量 m 复制 k 份,零初始化),形成 k+1 个 slot;一次前向并行算出所有 slot hidden,共享 frozen unembed head 读出 k 个分布,d^j = argmax q^j。k=12(thinking 模型 k=8),单 pass 出 12-13 个 draft。[论文 §3,Table 7;代码 drafter.py `mask_emb`]
- slot 间 attention **bidirectional**(非因果;repo `masks()`:slot block 内 block_diag 全 1),slot 同时 attend prefix;verify 仍是标准因果。[代码 drafter.py:153]
- **draft pass 不写正式 KV cache** — scratch pass,slot 的 K/V 只活在本次前向内,verify 后丢弃。[代码 engine 结构,draft(ctx_kv, ...) 只读不写]
- 可选 **Markov head**(借自 DSpark,rank-128 低秩 logit bias 条件于前一 draft token):τ 7.69→8.00,最高吞吐配置,零初始化。说明 floodgates 与 DSpark 思想可叠加。[论文 §9,Table 15]

### 1.2 LoRA adapter 加在哪

- **rank 64**,加在 shared block 所有层的 attention(q/k/v/o)和 FFN(gate/up/down)投影;prelude-core-coda 结构的模型还加在 input projection(融合 token embedding 与 recurrent state)上。adapter 与 mask embedding 全部零初始化,只在 drafting 时激活 → verifier 参数不变,严格 lossless。[论文 §7.2;代码 drafter.py LORA_TARGETS]
- 参数量:Ouro 1.4B 60.6M、Ouro 2.6B 121.1M、Recurrent 系 30.8-50.2M。对比他们训的 DFlash drafter 278M 参数,Floodgates 用 1/4.5 的训练参数拿到更高 acceptance。[论文 Table 3/7]

### 1.3 deep prefix cache 复用的确切含义

draft pass attend 的是 **target 模型 final loop(第 R loop)的 KV cache** — 上一轮 verify 顺带算出的深层 cache,"免费"获得,而不是自己的 pass-1 浅层 cache。Table 4:训练后 deep-cache 条件比 first-loop cache 多接受 0.5-1.5 token/step,快 10-32%(两模型一致)。[论文 §3/§4.2]

### 1.4 verify 怎么并行

标准 greedy speculative verify:线性链、k+1 位置一次 full-model(R loops)前向、accept to first mismatch、首失配处用 verifier 自己的 argmax 替换。sampling 用标准 Leviathan rejection sampling。**无树**。高 batch 时用 drafter 概率连乘估计各 slot 接受率 π,按预算 M* 只 verify 最有希望的子集(式 7)。[论文 §2/§3]

### 1.5 训练数据与成本

| 项 | 论文数值 [论文 §7.2,Table 7] |
|---|---|
| 数据 | target 模型自己 greedy 生成,4 域混合:GSM8K train 7473 + MATH train 7500 + CodeSearchNet 3000 + FineWeb-Edu 4000,共 ~22K 序列(thinking 模型 9.5K) |
| 采样 | 每序列均匀采 64 个锚点,每个锚点后放 k=12 mask slot;不同锚点的 slot 互不 attend;一次 frozen forward 算出全序列 deep cache |
| loss | slot j 预测 x^{t+j},权重 w_j ∝ e^{-(j-1)/4} 归一(指数衰减,优先近端) |
| 优化 | AdamW (0.9,0.95),wd 0,lr 4e-4 → 4e-5 linear,warmup 100,clip 1.0,batch 8 序列,32K steps(thinking 16K) |
| 精度 | frozen bf16,adapter fp32 |
| 时间 | 3.8-14.7 h 单卡(H100/H200/B300);Ouro 1.4B 6.3h@H200 |

### 1.6 elastic drafting —— 对 Inkling 明确不适用

R=32 深模型上用 pretrained loop(无 adapter、无额外训练)对 W≥k 窗口做 E=24 轮 Jacobi 式 refinement,τ 达 19-29。但 **R=4 的 Ouro 上 E=0 单 pass 最快,加 pass 全面变慢**(Table 8:5.04→3.75 等)。Inkling R=3,单次 loop 占 1/3 个 step,比 Ouro 更贵 — elastic drafting 直接排除,不用做。[论文 §3/§8.1]

## 2. 7.5× 的实验条件审计

- **语境**:batch 1、greedy、单卡 A100-80GB、bf16。7.5× 上限出现在 32-loop 模型 + E=24 elastic drafting(Recurrent TinyLlama HumanEval+ 8.2×,τ 27)。**与我们结构最像的 R=4 Ouro 系是 3.0-6.0×(τ 4.6-9.0),这才是 Inkling 的参考区间。**[论文 Table 1/2]
- **baseline 公平性**:大体公平。训练-free baseline(LoopSpec/WaveFront 用作者官方代码,DAS/DAS-Wave/JD/PLD 在作者引擎内同 verify step 复现);关键对照 Table 3 的 DFlash/EAGLE 独立 drafter 是**同引擎、同数据、同步数(32K)、同 loss** 训练 — 不是纸面抄数。引擎自身 plain decode 比 SGLang 还快 32%,基线是强基线。[论文 §7.3/§7.4]
- 残留疑点 [推断]:plain decode 未用推测时引擎已 heavily optimized(CUDA graphs+Triton),而"宽行几乎免费"是 A100 高算力余量下的事实;换到算力/带宽比差的硬件,绝对数字不可迁移,相对排序大概率保持。
- **大 batch 1.9× 的含义**:Ouro 1.4B Thinking 在 max batch 12 下系统吞吐是 plain 的 3.2×、最强 baseline DAS 的 1.9×;Ouro base 模型在 max batch 相对 plain 2.1-2.7×、相对 DAS 优势明显(DAS 只 1.2-1.5×)。机理:pipelined 方法(LoopSpec 系)要维护多深度 per-depth KV cache,大 batch 下 memory bandwidth 饱和;Floodgates 只读一份 final-loop cache。注意 Recurrent Llama 在 batch 128 时 DAS 反超(1.75× vs 1.65×)— **spec 方法在 compute-bound 大 batch 下收益天然衰减**,这是物理不是缺陷。对 M1 Max 单用户场景,batch 维度本来就无关。[论文 §4.4,Table 13]
- lossless 证据:greedy 下 accuracy 与 plain 差异 ≤3 分(bf16 并行 verify 舍入所致,非算法性);batched serving 用 batch-invariant kernel 时输出 bit-identical。[论文 §8.3]

## 3. 与 Inkling 的适配分析

### 3.1 cross-pass KV 0.94-0.96 高相关:双重利好,但有一个重要边界

[推断,基于实测] 需要区分两件事:

1. **KV 高相关 ≠ hidden state 连续**。one-loop probe 实测:pass 间 hidden state 几乎正交(within-token persistence 0.055),线性通道对未来 token 无预测力(门 A)。loop core 每 pass **整体重写** hidden state,不是连续动力系统。所以不能推出"shallow pass 的 hidden 本身已经是好的 draft 表征" — 不是。
2. **但 KV 高相关恰好是"deep-cache conditioning"免训练就 work 的解释**。draft pass attend 的 deep KV,其内容分布与 pass-1 自己写的 cache 接近(K cosine 0.94-0.96、alpha≈0.95),distribution shift 小 — 门 B 实测 rR=0.9537 直接证实。Ouro 上 deep cache 未训练反噬(88%→33%)是因为 Ouro 无此结构;Inkling 的跨 pass KV 收缩性(fixed-3-pass 训练的压力所致)让我们直接站在论文 Table 4"训练后"区间的起点上。
3. **边界**:KV 高相关只保证 attention 读到的**上下文**不失真;slot 自身的 hidden 演化、跨 token 前看的动力学,仍要 LoRA 从头训(门 A)。所以 LoRA 的任务是"学 mask slot 的读出动力学",不是"学如何读 deep cache" — 后者免费。这解释了论文 rank-64 零初始化几千步就 converge,也预示训练成本先验可以下修。

### 3.2 DFlash2/DSpark(独立 drafter)vs Floodgates(shallow-loop 自 draft)

论文 Table 3 是同引擎同数据同 steps 的干净对照(Ouro 1.4B):Floodgates 5.5×/5.5× vs DFlash 5 层 block drafter 4.3×/4.1×,τ 7.0-7.6 vs 4.4-5.1,训练参数 61M vs 278M。[论文] 注意 **DFlash 本身就是并行 block 多 token drafter** — Floodgates 的优势不来自并行性,而来自两点:全参数 shared block + deep cache conditioning。

| 维度 | 我们的 dspark(DFlash2 配方) | Floodgates 移植 |
|---|---|---|
| 网络 | 独立小网络(54 张量 0.23GB,KV-injection) | trunk 自己的一次 core loop + LoRA |
| 参数字节流 | 权重增量小但每次 draft 是独立流 | 与 verify 共享 trunk 权重流(merged-verify 下边际≈0) |
| 表征基础 | 从头学,容量上限低(论文对照 τ 天花板 ~5) | 全参数 + deep cache,τ 天花板 ~7-9 |
| 域错配 | 已实测踩坑:bf16-tap→SQ-10 漂移,teacher-forced acc ~0.42 但 live chain ≈ 0(Draft-OPD 框架解释) | 同坑同药:on-policy 自生成 + SQ-10 引擎内 frozen forward;无"独立小网络"额外失真,但 trunk 量化漂移仍在 |
| M1 Max 成本结构 | drafter 便宜但 acceptance 低,verify 宽行贵 | drafter 本身贵(1/3 step 权重流,未 merge 时)但 acceptance 高;**只有 merged-verify 下才成立** |
| message gates | 不适用 | draft pass 无 message 输入,需置零/学常数,trainer 与引擎必须一致(新工作模式,训练时定义) |

### 3.3 M1 Max 成本核算:为什么必须 merged-verify [推断]

未 merge 的教科书形态:每 cycle = draft pass(1 loop,k+1 行宽)+ verify pass(3 loop,k+1 行宽)。draft pass 单独流一遍 trunk+expert+unembed 权重 ≈ 1/3 个 decode step 的字节;τ=5-7 时理想 token/step 比 ~1.73,理论上限 ~3.5×,但 M1 Max 上宽行边际成本被 expert scatter 主导(~15ms/row 中 ~5.7ms 不可约 expert 字节),draft pass 的 9-13 行宽前向本身就要 100ms 量级 — 收益被吃掉大半。**独立 draft pass 形态不值得做。**

merged-verify 形态(megakernel-zoo 已在 M5 Max 实测为最大单项 win):下一步的 mask slot 作为额外行并入本 cycle 的 verify 前向,权重流共享,draft 的边际成本只剩行边际(expert scatter,且 ink_moe_plan 已做 unique-expert dedup)。Floodgates 恰好提供这个形态需要的 drafter:一次 loop、并行多 token、读 verify 写出的 deep KV — 零额外前向。这与我们 CB server 的 copy-prop merged-verify 规划同构,floodgates mask slot 与 copy 提案行可以共享同一 K-row pass。

风险提示 [推断]:宽行成本在 M1 Max 上不是免费的,τ 必须足够高才能 cover;论文 A100 数字不能直接搬。判决依赖实测,不是信仰。

### 3.4 训练成本估算(Inkling)

- 参数量:LoRA rank-64 加 attention 投影是直接的;**FFN 是 MoE(128 experts)— 是否给每个 expert 的 gate/up/down 加 LoRA 是开放问题**(论文模型全 dense,无先例)。起步方案:attention + router + shared expert(若存在)先训,experts 不挂 adapter — rank-64 总量估 15-40M。[推断]
- 数据配方与 dflash2_train.py 几乎逐条同构:on-policy 自生成、position-decay(论文 e^{-(j-1)/4} ≈ 我们 gamma 5-7)、frozen embed/unembed、Muon/AdamW 可复用。trainer 改动量小。[推断]
- 算力:训练主体是 frozen forward 算 deep cache。Inkling 每 token 训练成本约为 Ouro 2.6B 的 1.5-2.5×(active params/层-visit),**单卡 A800 估 15-30h(1-1.5 天),是 ctrlgate(已验证可行流水线)的 1-2 倍**。Kaggle T4 双卡内存算力都不够(Inkling bf16 26GB 起步);魔搭免费档不够。[推断]
- 量化漂移纪律:frozen forward 必须用 SQ-10 引擎内/等价精度做,数据用 SQ-10 服务生成 — 就是 INK_TAPDUMP 路线的延伸,不是新负担。[推断]

## 4. 与现有 dspark/dflash 路线的关系

**drafter 位置上是替代,系统组件上是叠加:**

1. 替代:论文 Table 3 已证独立小 drafter(含 DFlash)在同条件下输给 shallow-loop 自 draft ~25-30% 速度、~50% acceptance。若 Floodgates 训练成功,dspark 作为正式 drafter 退役。
2. 叠加/保留:
   - **训练配方资产全部复用**:on-policy 数据生成管线、position-decay loss、frozen embed/unembed、Kaggle/A800 流水线、live-acceptance 评估 harness — floodgates 训练就是在这个骨架上换 drafter 定义。
   - **Markov head 是 DSpark 思想**:论文自己借用(§9),τ +0.3-0.5,可直接移植。
   - **D-cut/confidence truncation 正交**:作用于 verify 宽度选择,与 drafter 是谁无关。
   - **copy-prop/n-gram merged-verify 正交且互补**:copy 提案行与 mask slot 行共享同一 verify pass;megakernel-zoo 实测 copy 是最大单项 win,floodgates slot 是它的室友不是对手。
3. 已投入 dflash 的沉没成本不亏:它换来的 live-acceptance 测量纪律、Draft-OPD 认知(teacher-forced acc 是错误的状态分布)、SQ-10 量化漂移修复路径,全部是 floodgates 训练的前置知识。
4. **增量价值一句话**:merged-verify 架构下 draft 行的边际成本趋近行边际成本时,drafter 质量的唯一指标是 acceptance;floodgates 用全参数把 acceptance 天花板从 ~5 抬到 ~7-9,这是独立小 drafter 结构性给不出的。

## 5. GO/NO-GO 与最小可行实验

**GO(有条件)**,条件与顺序:

1. ~~门 A:无训练线性 probe~~ — 已答,阴性但非死刑(LoRA 本就要训练)。[实测,已完成]
2. ~~门 B:untrained deep-cache agreement~~ — 已答,**阳性 0.9537**,Ouro 综合征不成立。[实测,已完成]
3. **门 C(新增,零训练、半天):shallow-logits 探针** — INK_TAPDUMP 管线把 pass-0 hidden 过 frozen unembed,测 next-token hit-rate 与 dspark 对照(LoopSkim 条目里已立项的同一探针)。校准"pass-0 的监督质量"——Inkling fixed-3-pass 无 all-depth supervision(LoopCD 判决:is_varloop=False),若 pass-0 hit-rate 极低,LoRA 任务更重,训练步数先验上调。[推断]
4. **门 D:MVX 小规模 LoRA 冒烟训练** — 论文 §9 ablation 显示 **8K steps 已接近满配**(Table 15 全部 ablation 用 8K):在 A800 上训 2-4K steps(几小时)、只挂 attention LoRA,离线测 per-position acceptance。acc@pos1 ≥ 0.85 且 acc@pos4 ≥ 0.5 → 全量训练 GO。这回答"不重训能否先测 acceptance"的精确版本:**完全零训练测不了**(mask embedding 未训练时多 token draft 无意义,这是机制性不是工程性),但十分之一训练成本就能拿到判决性信号。[推断]
5. 全量训练(15-30h A800)+ merged-verify 引擎集成(工程量 ≈ copy-prop 量级 ×2,是现有 verify/copy-prop 机制的重组非新研究)。

**明确不做**:elastic drafting(R=3 下单 pass 最贵,E=0 就是终点);独立 draft-pass 形态(M1 Max 宽行成本吃掉收益);给全部 128 experts 挂 LoRA(先验证 attention-only 是否够用)。

**排期纪律**(与现存路线图一致):draft 对齐排最后。当前顺序 = ctrlgate×LoopBridge 交互测试收尾 → engram 冷启动 → D-cut 校准 → infra/merged-verify 重构;floodgates LoRA 训练插在 A800 空档,**不抢占上述任一**。floodgates 的独特地位:它是 merged-verify 架构设计所需的 drafter 输入 — infra 重构的接口设计应按 floodgates slot 语义(deep-KV attend、不写 cache、bidirectional slot mask、GPU-side acceptance)定型,即使训练还没做。

## 6. 残余风险

- 论文 7 模型全 dense 无 MoE;expert scatter 对宽行 verify/draft 成本的影响无外部数据,只能靠 TPROF 实测。[推断]
- all-depth supervision 是论文自证的关键前提,Inkling fixed-3-pass 不具备;门 B 的 0.9537 是 next-token 单步 agreement,**多 token 前看能力仍完全未测** — 这正是门 D 要回答的。[推断]
- bf16→SQ-10 量化漂移对 adapter 的影响未测;纪律同 dspark 修复线(引擎内 frozen forward + on-policy 数据)。[推断]
- floodgates repo 是 depth-1 clone,train.py 与 engine 已核对关键语义(bidirectional slot mask、zero-init、LORA_TARGETS、draft 不写 KV),未全量审计。[代码]
