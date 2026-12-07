# TALA(Token-Anchored Latent Attention,2611.39694)深读 + Inkling 适配评估(2026-12-07)

> 触发:用户多次转推 TALA(12× KV 压缩、性能还更强)。上海 AI 实验室+上交,代码 github.com/ddshif/TALA。
> 全文(arXiv HTML v1)精读摘要 + 对 Inkling-2-Mini 适配路径的量化评估。登记进 KV 压缩方向台账,
> 与 depthkv v7(在训)、LoomKV(wave 入库)并列。

## 一、机制精读(一手核验)

**问题**:looped transformer 权重共享但 KV cache 随 recursion 深度线性增长——12 层×4 递归的模型
存 48 个 layer-execution 的 KV。Inkling 完全同构:24 物理层 3 pass,KV 按 72 个执行计(SWA/attn-res 结构缓解但未消除)。

**探索实验(动机)**:预训练中让每层每递归可微地组合因果可用的历史 KV + 存储惩罚,
学到:后期递归大量复用第一递归的 KV,但中间递归的表征仍有实质贡献。
⇒ KV 应拆成**共享 base + 紧凑 stage 特定 latents**。

**TALA 结构**:
- 每个 token 的**初始表征**(未经上下文建模!)导出单个 base latent,跨**所有层和所有递归**共享;
- 每个 layer-execution 从当前 hidden state 导出紧凑 stage latent;
- 解码:base 和 stage 各自经 MLA 式 up-projection 还原成 K/V,**相加**后进入 attention;
- 反直觉核心发现:**base 共享范围越大效果越好**——直接从未经上下文的 token embedding 构造全局 base 最强。

**成果**(pretraining 从头训练):
- ~12× KV 压缩、训练 FLOPs 少 28.4%、NLL 更低、commonsense/RULER-NIAH 更强;
- 92 组 IsoFLOPs 全面领先,scaling 曲线无交叉;匹配训练 NLL 时计算效率 1.92×;
- 递归数 2/4/8 全部领先;36× 压缩的 TALA 仍打过 6× 压缩的 LT-MLA;
- **可迁移到非循环 transformer**:显著优于 GQA/MLA/CLA/CLLA/YOCO-SWA(RULER-NIAH 最高 +49.91);
- 机理解释:共享 base 吸收"token 级静态匹配功能"(token identity/matching),减少重复编码,
  stage 容量全留给上下文建模——**计算深度与信息传播深度解耦**的又一实例(与 MoLT 互补)。

## 二、与 Inkling 栈的关系(关键判断)

### 1. 这是 pretraining 架构,但存在先例级的 post-hoc 适配路径

TALA 原文承认两类 post-hoc 先例:① 量化/稀疏/cache-reuse 无需训练(Yang & Liu 2026 等——LoomKV 即此类);
② **additional training to adapt models to shared KV caches(Conchello Vendrell 2026;Prairie 2026)**——
即"预训练模型适配共享 KV"已有文献先例。PLT/LPT/GLM-5.4 的 global-local 共享则是架构内生或 continued-training。
⇒ Inkling 走"适配训练"路线非首创、有据可依,但**工作量大**:需要新增 base latent 投影矩阵 +
改造每层每 pass 的 K/V 解码路径,属于**架构魔改**范畴(用户优先级第一位),不是免费 infra。

### 2. 与现有方向的分工(不冲突,互补)

| 方向 | 层位 | 与 TALA 的关系 |
|---|---|---|
| depthkv v7(在训) | 跨 pass KV 复用/压缩适配 | **同族先驱探针**:depthkv 测的正是"跨递归 KV 复用是否可行"的浅层版本;其判决结果直接先验 TALA 适配的可行性——若 depthkv 部分曲线正面,TALA 适配信心大增;若负面,需先诊断共享污染机制 |
| LoomKV(wave 入库) | 无训练 KV 量化压缩(0.71×) | 正交、可叠加:TALA 压缩的是**冗余结构**,LoomKV 压缩的是**数值精度**;12× × 0.71× 理论上可乘 |
| SWA→DSA 替换(用户 standing) | token 轴稀疏选择 | 正交:TALA 管深度轴/跨层冗余,DSA 管序列轴;两者叠加是"三维压缩"终态 |
| attn-res(已有)/loom headattn(在训) | 深度轴信息流路由 | 概念同族:TALA 的 stage latents 本质是"递归阶段的紧凑工作记忆",与 MoLT 的 KV-as-cross-loop-memory、loom 的垂直 attention 是同一大方向(深度轴信息组织)的三种实现 |

### 3. Inkling 侧收益量级估算(M1 Max,batch-1)

- KV 字节/token(fp16):36 个 attn 执行 × 8 KV heads × 128 dim × 2(K+V) × 2B ≈ **150KB/token**;
  ctx=8K 时 decode 每 token KV 读取 ~1.2GB 理论上限——实测 attn 占比约 15-25% pass 时间(短上下文几乎免费)。
- **结论:TALA 的收益曲线是上下文长度和 batch 的函数**。在 M1 Max batch-1 ≤4K ctx 主业场景,
  KV 不是当前 bottleneck(权重流占 75-80%);**真正的价值场景是:CB server 多槽并发(64 slots)+ 长上下文**——
  64 slots × 8K ctx 的 KV 总量 ~75GB 直接爆内存,TALA 12× 压到 ~6GB 才使大并发长上下文在 32GB 统一内存上可行。
  ⇒ **TALA 适配的立项挂钩 CB server v2 路线,不挂钩单流 decode 提速**。

### 4. 适配成本与决策门

- 新增参数:base latent down/up 投影(MLA 式)+ 每物理层 stage 投影——参数量小(百万级),但
  **K/V 解码路径要改模型 forward**,Metal kernel 侧需要 fused base+stage decode(或分解为两个 GEMV + add);
- 训练成本:属于 continued-training/适配训练,参考 depthkv 预算 T4 4-7h 级起跳;数据可复用 distill-windows 原料;
- **决策门(依赖序)**:① depthkv v7 判决(跨递归 KV 复用可行性先验)→ ② CB server 容量需求确认
  (多少并发长上下文是目标场景)→ ③ 立项。在 ①② 落地前不动工。

## 三、对 wave82 文献台账的修正

TALA 与 LoomKV、loop_share_cache(vLLM PR 69028)、PLT/LPT 属同一"KV 冗余治理"家族,
但 TALA 是其中**唯一在 scaling law 层面证明质量不降反升**的(IsoFLOPs 无交叉)——
这把它从"压缩技巧"升级为"架构改进",与 loom headattn 同级进入架构魔改候选池。
用户多次转推方向正确,证据链支持;排期受 depthkv 先验与 CB 需求双重门控。


## 四、外部证据追加(2026-12-07,wave84):CED-LoRA 落地实证

ISEEKYAN/Inkling-2-Mini-CED-LoRA(HF,12-07)是 TALA 门②③ 的第三方成本证据:
- **~45M token 解耦两相位 LoRA 自蒸馏**(纯 KL,ce_weight=0)完成全套 KV 架构手术:
  NoPE-MLA 吸收(2048d→1536d 联合 SVD,99.14-99.55% 方差)+ 冷前缀砍 pass-3(8→4 共享 KV)
  + cold/hot 分层(W_replay=2048)+ 冷 KV 再压(1536→1024)——合计 1M NVFP4 KV 2.25GiB(14.2× vs BF16);
- **质量证据**:RULER 100% 到 1M;668 短任务零漂移(85.74% vs 85.10%);LongBench-v2 持平;
  DFlash2 兼容性靠"V0..4 bit-exact 冻结"显式保持——draft 兼容性的教科书做法;
- **关键工程纪律**(必须进我们的适配):跨共享 loop pass 的能量均衡**联合** SVD
  (L11 一份 SVD 管 V11/23/35 三个 visit)——普通按层独立 SVD 会破坏 pass 间共享语义;
- **成本下修**:TALA 适配训练预算从"T4 4-7h 级起跳"下修到 **45M token 级 LoRA 参考系**
  (Kaggle T4 一夜或 Colab 单 VM 寿命外、但 supervisor 跨死亡环可覆盖);
- **正交叠加图**:CED(深度轴:哪些 pass 存)× TALA(表征轴:KV 怎么分解)× LoomKV(量化轴:bits 怎么压)
  三轴独立,立项评估按乘积上限估、按实验测实际交互;
- **注意点**:hot zone 2048 对长链 agent 轨迹(CB 主场景)偏小,tiered 参数需按轨迹分布重定。
