# Floodgates 深度评估 — Inkling-2-Mini / strata-inkling 移植判决

日期:2026-12-01。论文:arXiv 2611.33896 "Looped Models are Fast Multi-Token Predictors"(Floodgates,EPFL 等)。
快照:`/Users/sonder/dageno-modelbench/research/floodgates/`(abs.html、paper.html、paper.txt、repo/ 官方实现 depth-1 clone)。
参考实现关键事实均已在 repo 源码中核对(engines/engine.py、drafters/drafter.py、drafter_raven.py)。

## 判决(先给结论)

**ADOPT-candidate**,走"训练配方移植 + merged-verify 架构"路线,而不是论文原样的独立 draft pass。两个测量门先行:

1. **门 A(近零成本,本地 1 天内)**:在现有 INK_TAPDUMP 数据上训线性 probe,测 pass-1 hidden states 对未来 2-8 个 token 的预测力。Inkling 是 fixed-3-pass、无 early-depth supervision 的 checkpoint——Floodgates 论文的全部 7 个模型都有 all-depth supervision,这是它自己论证的前提条件。若 probe 全灭 → DEAD。
2. **门 B(近零成本)**:引擎侧 untrained-probe,一个 loop 读 final-pass(deep)KV vs pass-1 KV 的 next-token agreement。Ouro 在未训练时 deep-cache agreement 反而下降(88%→33%),训练后才反超——Inkling 的 message-gate/pass-conditioned 行为如何,需要直接测。

一句话理由:论文在 dense 模型 + A100 上证明了"用全参数单 loop + LoRA 并行多 token drafting"碾压独立小 drafter(含 DFlash,5.5x vs 4.3x,训练参数少 4.5x),且训练配方与我们已有 dspark-distill 流水线同构;但 Inkling 的 fixed-pass/MoE/M1-DRAM-bound 三重差异意味着必须走 merged-verify 移植并先过测量门。

## 1. 机制细节(论文 + 源码核实)

### 1.1 shallow loop draft 构造

- 最新已验证 token x^t 之后追加 k 个 **mask token**(同一个可学习向量 m 复制 k 份,零初始化),形成 k+1 个 slot,一次 shared-block 前向并行算出所有 slot 的 hidden states,用共享 frozen unembed head g 读出 k 个 draft 分布,d^j = argmax q^j。
- slot 间 attention **bidirectional**(非因果;repo `masks()`:own block 为 block_diag 全 1),slot 同时 attend 到 deep prefix cache。verify pass 仍是标准因果。
- 关键:**draft pass 不写 KV cache**。它是 scratch pass,slot 的 K/V 只活在本次前向内,verify 之后全部丢弃。verify pass 写正式 KV,rollback 语义与我们现有 O(1) ring rollback 一致。
- 推理时可选 **Markov head** 变体(DSpark 风格,rank-128 低秩 logit bias,条件于前一个 draft token),提升 tau 7.69→8.00(GSM8K),是最高吞吐配置。零初始化,训练时 teacher-forcing。

### 1.2 LoRA adapter 位置与 rank

- **rank 64**,加在 shared block 所有层的 attention 投影(q/k/v/o)和 FFN 投影(gate/up/down)上;prelude-core-coda 结构(Recurrent Llama/TinyLlama、Huginn)还加在 input projection(融合 token embedding 与 recurrent state)上。
- adapter 与 mask embedding 全部**零初始化**,只在 drafting 时激活,verifier 参数不变 → 严格 lossless(greedy byte-exact 语义与我们铁律一致)。
- 参数量:Ouro 1.4B 60.6M,Ouro 2.6B 121.1M,Recurrent 系列 30-50M。对比 DFlash drafter 278M。rank 减半(32)掉点但可用。

### 1.3 deep KV cache 复用的确切含义

draft 阶段 attend 的是 **target 模型 final loop(第 R loop)的 KV cache**——即上一轮 verify pass 顺带算出的深层 cache,"免费"获得,不是自己的浅层 cache。论文 Table 4:训练后 deep-cache 条件比 first-loop cache 多接受 0.5-1.5 token/step,快 10-32%。这与我们已排队的 last-pass-KV 纪律(LCS arXiv 2611.29704)方向完全一致。

### 1.4 verify

标准 greedy speculative verify(线性链,accept to first mismatch);sampling 时用标准 Leviathan rejection sampling。无树。论文自己的推理引擎(PyTorch+CUDA graphs+Triton)与 SGLang 对照,plain decode 比 SGLang 还快 32%——即基线是强基线,不是稻草人。

### 1.5 elastic drafting(对 Inkling 不适用)

R=32 的深模型上,用 pretrained loop(无 adapter)对 W>=k 窗口做 E 轮 Jacobi 式 refinement,无需额外训练;tau 可达 19-29 token/step。E=24 在 R=32 最快;**R=4 的 Ouro 上 E=0(单 pass)最快**——Inkling R=3 同理,elastic drafting 对我们无意义,不用做。

## 2. 与 DFlash/dspark 的关系

- **是替代,不是叠加**(drafter 位置的替代)。论文 Table 3 直接对比:Ouro 1.4B 上 Floodgates 5.5x vs DFlash 5 层 block drafter 4.3x/4.1x,EAGLE 1/4 层 2.6-4.1x。注意这是 vanilla DFlash 配方(5 层宽、attend target 5 层 hidden、16 mask token)在同引擎同数据下的对照,不是纸面抄数。
- 机理上碾压的原因与我们判断一致:独立小 drafter 从头学表征、容量受限;shared-block 单 loop 用全部参数 + 深 cache,接受率高一截(tau 7.0-7.6 vs 4.4-5.1)。
- **对我们已有 trained drafter 的增量价值**:
  - dspark 是 KV-injection 小网络,floodgates 路线是"给 trunk 自己加 draft 模式"。在 M1 Max 上 trunk 权重反正每步都要流一遍,draft pass 与 verify pass 共享权重流是最关键的架构红利(megakernel-zoo 已证明 merged-verify 的 copy/draft 合并是最大单项 win)。floodgates mask slot 完全可以作为 verify pass 尾部追加行 merge 进同一个 K-row pass——这正是我们 CB server 规划中的 merged-verify 方向,floodgates 提供了 drafter 训练配方。
  - 训练信号对齐性:floodgates 在 target 自身生成上训练(on-policy),与我们 DFlash 蒸馏配方一致;且不存在 bf16-tap→SQ-10 分布漂移问题中的"独立小网络"部分——不过 trunk 量化漂移依然存在,adapter 仍需在 SQ-10 生成的数据上训(见第 3 节)。
  - Markov head 变体说明 floodgates 与 DSpark 思想可叠加而非互斥:论文自己借用了 DSpark 的 Markov bias。
- 排队项无冲突:D-cut/confidence truncation 作用于 verify 宽度选择,与 drafter 是谁正交;ctrlgate/engram 是另一条线。

## 3. 训练成本

| 项 | 论文数值 | 说明 |
|---|---|---|
| 数据 | ~22K 条 target 自生成序列(4 域混合:GSM8K train 7473 + MATH train 7500 + CodeSearchNet 3000 + FineWeb-Edu 4000) | on-policy greedy 生成 |
| 每序列锚点 | 64 个均匀采样位置,每个位置 k=12 mask slot | batch 8 序列 |
| 优化 | AdamW (0.9,0.95),wd 0,lr 4e-4→4e-5 linear,warmup 100,clip 1.0 | 32K steps(Thinking 模型 16K) |
| 精度 | frozen bf16,adapter fp32 | |
| 时间 | 3.8-14.7 h,单卡 H100/H200/B300 | Ouro 1.4B 6.3h(H200) |

**Inkling 估算**:Inkling 24 层 x 3 pass,每层宽度 2304、MoE 8/128 experts。frozen forward(算 deep prefix cache)是训练成本主体。按 active params/层-visit 粗估,Inkling 每 token 训练成本约 Ouro 2.6B 的 1.5-2.5x → **单卡 A800 约 15-30 h(1-1.5 天)**,activation checkpointing + batch 8 可行(80GB 需要省着用:frozen 权重 bf16 ~20GB+ 或 nvfp4 原生 ~10GB,深 cache 小,激活靠 checkpointing)。T4(Kaggle 双卡)内存和算力都不够,魔搭免费档不够;**A800 现有流水线(dspark-distill 同簇)可行**。数据侧利好:distill-sq10 轨迹已存在或可再生,floodgates 配方与 dflash2_train.py 的 position-decay(gamma 5-7 vs 论文 e^{-(j-1)/4})、on-policy、frozen embed/unembed 几乎逐条对应,trainer 改动量小。

**量化漂移注意**:论文全部 bf16 训练 bf16 部署。我们部署是 SQ-10,adapter 训练时的 frozen forward 必须用 SQ-10 生成的数据(吸收 token 分布漂移),且最好在 SQ-10 推理引擎里做 frozen forward(吸收 hidden/KV 漂移)——这正好是已有 INK_TAPDUMP 路线的延伸,不是新负担。

## 4. Inkling-specific 证据评估

- **7 个模型**:Ouro 1.4B/2.6B 及其 Thinking 变体(整栈 x4 loop)、Recurrent Llama 3.2、Recurrent TinyLlama、Huginn 3.5B(prelude-core x32-coda)。**没有 Inkling、没有同族 message-gate 模型、全是 dense,无 MoE**。
- **关键差异 1 — all-depth supervision**:论文自己论证 floodgates 有效的前提之一是 looped training 监督每个深度(浅层 state 被迫编码未来 token)。Inkling fixed-3-pass、is_varloop=False、无中间层监督——此前提在 Inkling 上**未被验证**,这是门 A 存在的原因。弱化因素:LayerSkip 实验证明 early-exit supervision 有帮助但非全部,参数共享 + 深 cache 本身贡献大(Recurrent Llama 单 loop 只用 7% 层数就 4.9-5.8x,而非 looped Llama 用一半层数才 3.5-4.3x)。Inkling 单 loop 用 12/24 unique 层(50% 层-visit),容量侧问题不大。
- **关键差异 2 — MoE**:论文模型全 dense。Inkling verify/draft 宽行的边际成本由 expert scatter 主导(M1 Max ~15ms/row,其中 ~5.7ms 不可约 expert 字节)。A100 上"宽行几乎免费"的隐含假设在 M1 Max DRAM-bound 下**不成立**——这改变了 draft pass 的成本结构(见第 5 节)。
- **关键差异 3 — message gates / attn_res / ShortConv**:Inkling core loop 有跨 pass message 输入。draft pass 是"一次性"的,无前序 pass 的 message。floodgates 框架下这不是问题(draft pass 是重新训练的新工作模式,message 置零/学习常数即可),但需要在 trainer 里明确处理,且说明未经训练直接跑 shallow loop 的 agreement 可能很低(门 B)。
- **7.5x 的语境**:batch 1、greedy、A100-80GB、Recurrent TinyLlama(HumanEval+ 8.2x,τ 22-27,E=24)。Ouro 系(R=4,与我们结构最像)是 3.0-6.0x、tau 4.6-9.0,这才是我们的参考区间。batch 吞吐 1.9x 是 Ouro 1.4B Thinking(max batch 12 受限于长 reasoning chain)+ 相对最强 baseline DAS;Ouro base 模型相对 plain decoding 是 2.1-2.7x。

## 5. 移植路径(strata-inkling Metal)

### 5.1 论文原样架构的成本核算(M1 Max)

每 decode step 两次 trunk-width 前向:draft pass(k+1=9-13 行宽,1 个 loop)+ verify pass(k+1 行,3 pass)。两者都流全部 trunk+unembed 权重 → 每 step 权重字节约 (1 + 1/3)x 单步字节,加上宽行 expert scatter。tau=5-7 时理论 pass 折算 2.5-3.5x,但:

- draft pass 是 9-13 行宽的前向,边际行成本 ~15ms/row(未做 expert dedup 时)→ draft pass 本身可能 100ms+,吃光收益。
- **必须 merge**:把 verify 行与下一步 draft 的 mask slot 放进同一个 forward(megakernel-zoo chained-draft 已验证此架构,acceptance GPU 侧计数,1 host sync/cycle)。floodgates 的 canvas 位置依赖 verify 结果(第一失配点),需要 GPU-side acceptance → 动态 slot 布局,论文引擎正是 CUDA-graph + device-side control flow 这么做的。strata 已有 GPU tree-verify + ring rollback,合并是工程量而非研究风险。

### 5.2 引擎改动清单

1. **draft 模式前向**:一次 loop(12 core 层,或视实验含 prelude/coda 一次)过 k+1 行;bidirectional slot attention mask;不写 KV;读 final-pass KV(索引变换,格式不变);LoRA delta(rank 64,两个小 GEMV,字节可忽略,融合进现有 linear kernel 或独立小 kernel)。
2. **mask embedding + slot 输入路径**:输入 embedding 替换为 m(可学习向量)+ 位置编码按真实位置。
3. **message-gate 处理**:draft pass 无 message 输入(置零或训练时常数);controllers/attn_res 走 pass-index=0 或专用 index——trainer 与引擎必须一致。
4. **merged-verify 调度**:verify 行 + 下一步 draft slot 共享一次权重流;acceptance 在 GPU;这本来就是 CB server 的方向,floodgates 给它提供了 drafter。
5. **训练侧**:hf/transformers 参考实现 + LoRA(trainer 在 kaggle/A800 流水线),loss/采样配方照论文 7.2 节;导出 adapter 权重进 .strata manifest 新区段。

工作量评估:引擎侧是现有 verify/copy-prop 机制的重组(中等偏大,约等于 copy-prop 那次量级 x2),trainer 侧小改。**最大不确定性不在工程在门 A/B**。

### 5.3 与排队项的优先级关系

- D-cut/ctrlgate/engram 不变(正交)。floodgates-drafter 若过门,排在 merged-verify 架构工作**之中**而非之后——因为它就是 merged-verify 需要的 drafter。
- 若不 merge、只做独立 draft pass,预期收益被 M1 Max 宽行成本吃掉大半,**不值得单独做**。

## 6. 风险与开放问题

- Inkling pass-1 是否编码未来 token(门 A)——最致命未知。注意我们 LoopCD probe 已证明 pass1→pass3 NLL 单调变强(1.134→0.174),说明浅层 state 至少编码 next-token 信息且逐 pass 改善,这是温和正面信号;但 multi-token lookahead 是另一回事。
- SQ-10 量化漂移对 adapter 训练分布的影响——用 SQ-10 on-policy 数据缓解,残差未知。
- SWA 层的 deep-cache 含义:SWA ring 1024 深,draft slot attend deep cache 时 SWA/global 行为是否与训练一致——trainer/引擎对齐即可,无原理障碍。
- batch 场景:我们 CB server 还早;论文的 adaptive verify budget M*(pi 连乘选前缀)与 D-cut 思想同源,届时直接可用。

## 7. 行动建议(排序)

1. 门 A:tap-based 线性 probe(pass-1 hidden → t+1..t+8 token 预测),对照 pass-3。成本约半天本地 CPU/MPS。
2. 门 B:引擎 untrained shallow-loop agreement probe(deep vs shallow cache),需引擎加只读 probe 模式(约小半天)。
3. 过门后:floodgates-LoRA trainer 进 gpu_queue(A800,1-1.5 天),数据用 SQ-10 再生成。
4. 引擎 merged-verify + draft-mode 排进 CB server 工作流,不单独提前。

## 附:关键数字速查

| 指标 | 数值 |
|---|---|
| 最大加速 | 7.5-8.2x(Recurrent TinyLlama,R=32,E=24,tau 22-29) |
| R=4 模型加速(我们的参照) | 3.0-6.0x,tau 4.6-9.0,E=0,k=12 |
| vs DFlash | 5.5x vs 4.3x(Ouro 1.4B GSM8K),训练参数 61M vs 278M |
| deep vs shallow cache | +0.5-1.5 tau,+10-32% 速度 |
| batch 吞吐 | 2.1-2.7x vs plain(最大 batch),1.9x vs 最强 baseline(Thinking) |
| 训练时长 | 3.8-14.7h 单卡 H100/H200/B300;Inkling 估 15-30h A800 |
| LoRA | rank 64,q/k/v/o/gate/up/down(+input proj),零初始化,仅 draft 激活 |
| loss | 位置衰减 CE w_j 正比 e^{-(j-1)/4},on-policy 自生成,64 锚点/序列,32K steps |
