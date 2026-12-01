# Survey Wave 39 (2026-12-01) — looped/recurrent-depth transformer 推理优化新论文专项

Coverage: arXiv 2026-10-01 至 2026-12-01 全部 looped/recurrent-depth/universal-transformer
论文 126 篇(systematic API sweep,快照 `~/dageno-modelbench/research/wave39-sources/`:
arxiv_loop*.xml 全量列表、batch1/2.xml 摘要、5 篇关键论文全文 HTML)+ nanoattention /
oMLX / TensorFold / Splash / MTPLX 2026-11-27 后 commit 增量。GLM-5.4/DeepSeek V4.x
公开信息查新(HF API 超时未得,见工程小节)。
判决类别:ADOPT / ADOPT-candidate(带测量门)/ REFERENCE / WATCH / REJECT。
与 wave38 的分工:wave38 扫工程生态,本波扫学术文献 + 少量工程增量。

## 头条一:loop 推理优化的学术密度已经爆炸,且与我们撞线的论文成群出现

11 月一个月内:PackLoop(并发布局)、LoopSkim(管道深度即 verifier)、ExactLoop
(serving 速度测量学)、Towards One-Loop Inference(线性预测器跳 loop)、Floodgates
(已专文)、FlyingStart(线性 warm start)、Altum(LLM 改写权重)、LoopKV/LoopVQ/
ResidualQuant(loop 轴 KV 压缩四连)、DuoMI/Scaling-Looped-MoE(loop MoE 专门化)。
**业界已把"loop 模型的推理问题"当作独立学科在做,我们不再是孤独先行者——
这是利好(可抄)也是警告(每篇都要先查是否已被自己的实验否决)。**

## 头条二:ExactLoop 与 MacPaw 共同圈定了 bit-exact kernel fusion 的正确形态

MacPaw(2610.31479,wave 既有判决)否决了 persistent-grid megakernel;ExactLoop
(2611.05150)从正面回答了"那该怎么办":**rounding fences**——保持参考实现的
求和顺序、在融合边界固定舍入点、只在 CUDA-graph 内融合。结果:batch-1 融合小
kernel 提速 1.11-1.59x 且 1014/1014 请求逐位相同;近似融合**反而更慢**并踩穿
一分门(87 题 GSM8K 里 61/62 vs 64 正确),不发布。这给我们的 fused intra-layer
decode kernel(结构杠杆 #1)提供了**验收协议与可行性上界**:目标不是 megakernel,
而是"同序同舍入的图内融合",1.1-1.6x 是该技术在 batch-1 的现实收益量级。

## 判决表

### A. 推理优化核心(直接可移植)

| 条目 | 判决 | 机制与判决理由 | 预期收益 |
|---|---|---|---|
| **ExactLoop — What Sets the Serving Speed of Looped LMs ([arXiv 2611.05150](https://arxiv.org/abs/2611.05150))** | **ADOPT(方法论,本波最值钱的 serving 论文)** | looped 模型每 token 的 per-layer overhead 乘 T 倍;Ouro 每 token 5689 个小 kernel 才是真成本,batch-1 融合全部 loop submission 只有 0.99x(没用),fusing 小 kernel 并加 rounding fences 才到 1.11-1.59x 且全 bit-exact。另:dead KV slots 打包、per-plane prefix cache(Huginn 每 loop 独立 KV 平面,prefix 复用要逐平面对齐)、position-keyed noise 让 CPU cache 复用精确、PD 分离 3.1-3.3x。**与我们 iron rule/byte-exact 纪律完全同构,且用 1319 题的大规模验收证明 bit-exact 与性能不冲突** | kernel 融合 1.1-1.6x(batch-1);prefix/slot 工程 1.65-3.2x(多请求/agent 会话) |
| **Towards One-Loop Inference ([arXiv 2611.37142](https://arxiv.org/abs/2611.37142)) — affine 预测器跳 loop** | **ADOPT-candidate(门:同 token pass-1→pass-2 状态线性可预测性 probe,半天 tap 数据)** | 闭式拟合 affine map:第一 loop 输出 → 预测 penultimate 状态,再跑一次原生 final loop。系数极小(宽 2304 时单任务 4.7-10.6M 系数、4096 个 token 位置、56 秒拟合)。**论文实测用了 Inkling:synthetic CoT 任务上 final loop 作用于预测状态,正确数 77/128→115/128。** 四架构 12 设置内 ≤2 原生 loop 距 3-loop baseline ≤3pp,1.34-1.50x。**这是 FP-Solve 的闭式、免训、更便宜的竞争者/互补品**:FP-Solve 修 control plane 让任意 pass 数可用,此文不动权重、直接预测中间状态。注意与我们 gate-A 判决不冲突:gate-A 测的是**跨 token**动力学线性死亡,此文做的是**同 token 跨 pass**状态预测——后者有 our pass-convergence 证据(pass NLL 单调收敛)支持 | 若 probe 成立:skip 1 pass ≈ 1.3-1.5x decode,几乎零训练成本 |
| **PackLoop — Row-Packed Self-Speculative Decoding ([arXiv 2611.30205](https://arxiv.org/abs/2611.30205))** | **ADOPT(CB server 设计原则)/ REFERENCE(单 slot 期)** | 并发下失败的不是 speculation 而是布局:成本单位是 row(一次 KV/权重流),wavefront 把每个投机位置放不同 loop=每个位置独占一行,token 仍被读 T 遍;PackLoop 只在"反正要读的行内"投机——深 loop 把多个位置攒成一个块在一行内推进,copy proposal 并入第一 loop 已读的行,EOQ(库存论)闭式 admission 决定攒多久。FP32 下与 AR 逐 token 相同(含 sampling/early-exit)。164 个负载点中 161 个优于逐点最优基线,中位 1.25x、最高 1.76x,负载越高领先越大。**直接改写我们 merged-verify 的排布假设:不要为投机专门开 row,要把 draft/copy 塞进已读的行**。成本模型一次校准(per engine),与 Splash 启动实测 step cost、D-cut 在线 γ 三方收敛 | 并发 serving 1.25-1.76x(相对最优替代调度);单 slot 期无收益 |
| **LoopSkim — 管道深度即 verifier ([arXiv 2611.19896](https://arxiv.org/abs/2611.19896))** | **ADOPT-candidate(门:pass-1/2 readout 替换率测量,可用 INK_EE 计数器零成本测)** | pipelined self-spec 的免训练升级版:draft token 从 context copy(n-gram)进第一 loop 后,**每个后续深度的 readout 都检查它**,矛盾则在该深度替换,只有 full-depth readout 提交;固定每位置随机数→lossless 精确(含采样)。平均 1.73x 于 LoopSpec,加可选 draft head 1.99x。关键差异:LoopSpec 每步最多提交 1 token,LoopSkim 的链式 admit 无此上限。**对 Inkling 的可行性支柱:shared unembed 本来就解任意深度 hidden(INK_EE 已在 pass 间读 top-1),pass-1 readout 质量有 LoopCD probe 正面证据(单调收敛序列)。固定 3-pass、无 per-depth supervision 的风险真实存在,但 lossless 性质意味着错了只是没加速,不会错输出** | 训练-free 1.7-2.0x vs LoopSpec 类 pipeline(论文内部口径);我们对 LoopSpec 本身的收益尚无 Inkling 实测,需先立 pipeline |
| **LoopKV — loop 轴混合精度 KV 压缩 ([arXiv 2611.04137](https://arxiv.org/abs/2611.04137))** | **ADOPT-candidate(仅测量结论)/ 默认路径 REJECT——lossy** | Ouro per-loop KV:敏感性按 (loop,layer) cell 变化且损伤近似可加,后期 loop 更耐共享;离线 profile 一次,为每 cell 选 4-bit/2-bit/复用 final-loop KV;decode 先读高 2 bit、按 attention 权重需要才取低位(单 fused kernel,vLLM)。比 KIVI-4 省 35% KV 存储,SLO 下 goodput 1.7-2.2x。**注意:我们 KV 是 fp16 且 SWA-1024 有界、wave32 已实测 lossy KV flip 3.36%——这条线不能进默认路径;真正价值是"loop 轴损伤可加 + 后期 loop 耐共享"的测量结论,支撑 cross-pass KV sharing 训练方向** | 容量侧(KV-bound 时 goodput 1.7-2.2x);Inkling 4K ctx 下非 binding |
| **LoopVQ — sub-1-bit KV VQ 跨 loop 联合编码 ([arXiv 2611.05304](https://arxiv.org/abs/2611.05304))** | **REJECT(lossy 且收益场景不匹配)** | KV 沿 loop 轴高度冗余,多 loop 的 channel 联合向量量化 + codebook 微调;0.5 bit/元素下超标准 VQ 基线,32K ctx decode 延迟近半、SGLang 峰值吞吐提升。判决:32K 长上下文场景的收益在 Inkling 4K/SWA-bounded 下不存在;lossy 违反 iron rule;codebook 微调是额外训练负担。记录为"loop 轴 KV 冗余"的又一独立证据(第四个:crosspass-attn 实测、GLM-5.4 复用、LoopKV、本文) | 不适用 |
| **ResidualQuant — final-loop KV 为参考的 2-bit 残差量化 ([arXiv 2610.10381](https://arxiv.org/abs/2610.10381))** | **REJECT(lossy)/ REFERENCE(机制有创造性)** | 以 final-loop KV 为参考,其余 loop 存低比特残差——**与我们 cross-pass KV sharing 的"union/复用"方案是同一枚硬币的量化面**。存储 -80.7%,精度近 BF16(mixed-precision 配置)。判决同上:lossy 不进默认;但若 cross-pass sharing 训练线落地,残差表示是压缩 per-pass 差异分量的自然格式,那时可重开 | 不适用(当前) |
| **KV error 诊断 ([arXiv 2610.41825](https://arxiv.org/abs/2610.41825))** | **REFERENCE** | 每单位误差 V 占 94% Fisher 质量,但实测 KL 由 K 主导(更大量化误差);32 loop 下共享权重误差的二阶放大因子 1.65(INT8)-4.09(INT4)依赖误差方向;cell 级分配器 25-48% BF16 字节降 one-step KL,但 ledger 176 条标准 60 条失败、Ouro-2.6B 上测成本分配未胜 Fisher。**教训:KV 量化文献的内部口径互相矛盾,KV 压缩的任何决策必须在我们自己的 fp16 KV 上重测(与 LoomKV 死亡教训一致)** | — |

### B. 变深度/跳 loop 训练与改写(影响 FP-Solve 路线选择)

| 条目 | 判决 | 机制与判决理由 | 预期收益 |
|---|---|---|---|
| **Altum — LLM 改写权重实现深度 scaling ([arXiv 2611.38273](https://arxiv.org/abs/2611.38273))** | **ADOPT-candidate(门:hesitation token 在我们的 forced-4-pass collapse 轨迹里是否存在,离线轨迹分析半天)** | frontier LLM 作为 agent 在 sandbox 里拿权重 + 固定 forward 预算,逐 loop 诊断失败并把修复写进权重(零训练)。发现超训练深度后模型反复输出 "Wait"/"Hmm" 犹豫 token;最终编辑 = 增益缩放 + **只对 5 个 hesitation token 的可读 readout 编辑**(编辑 logits 侧)。Ouro 训深+1 loop 显著超原模型最佳 loop 数。**对我们的启示:(a) 变 pass 修复不一定需要训练管线,权重编辑是第三条路,且与 FP-Solve 的 168 个 control 矩阵目标同族;(b) Inkling 的 collapse 是 repetition 不是 hesitation,编辑目标不同,但"小权重编辑修 pass-count 行为"的可行性被独立验证** | 若通:变 pass 可用的最低成本路径(无 A800、无 trainer) |
| **Adaptive-Depth Is a Finishing Stage ([arXiv 2610.14252](https://arxiv.org/abs/2610.14252))** | **REFERENCE(训练侧)/ 降低 varloop 改造成本估计** | 前 67% 训练固定深度,只在最后阶段变深度:200M 省 45% compute、1B 省 31-37%,NLL 差 ≤0.8%。**含义:若未来要给 Inkling 训 varloop 能力(变 pass 推理的正统解),不需要从头重训,finishing-stage 即可——这把"varloop 重训"从不可行域拉到 A800 数周量级(虽然仍远)** | 长期路线成本重估 |
| **FlyingStart — 线性 warm start ([arXiv 2611.34492](https://arxiv.org/abs/2611.34492))** | **REJECT(机制前提不满足)** | fixed-point 迭代模型(Huginn 类)每 token 从噪声重启是浪费;上一 token 收敛状态经学习坐标变换可预测下一 token 的 fixed point,闭式线性拟合,<5% 单 loop 成本,省 14-19% 层数。**Inkling 是固定 3-pass 无收敛判据,无 fixed-point 语义,机制前提不存在**。记录因:与 One-Loop 论文同属"闭式线性方法打 loop 模型"家族,佐证该家族有效性 | 不适用 |
| **LoopFold — 并行化 recurrent depth ([arXiv 2610.35556](https://arxiv.org/abs/2610.35556))** | **REJECT(需联合训练)/ REFERENCE** | 轻量 predictor 估计后续 loop 的输入使它们提前开跑,corrector 用先完成 loop 的结果修正;全组件联合训练。9-loop 模型 5 个串行 stage,延迟 -46%。判决:训练成本与 floodgates-LoRA 同级但收益更小(46% vs 3-6x),且串行 stage 数减少在 3-pass 的 Inkling 上几乎没有压缩空间(R=3 最多折成 2)。同主题 One-Loop 论文是更便宜的替代 | 不适用 |
| **How to Loop Your Transformer ([arXiv 2610.40325](https://arxiv.org/abs/2610.40325))** | **REFERENCE** | ≤1B/155B token 系统实验:全 transformer loop 质量最强(iso-param),中段 loop 在 iso-FLOP 下回报更好(与 Inkling 中段三明治一致);loop 增益饱和/反转/不稳;**loop-specific 低秩 adapter 随 loop 数增加收益变大**——为 ctrlgate/adapter 路线提供外部依据;PLT 跨位置传 hidden 的并行推理增益随深度递减(支持 LoopFold 对 PLT 的批评) | — |

### C. Loop MoE 专门化(与 expert dedup 假设直接相关)

| 条目 | 判决 | 机制与判决理由 | 预期收益 |
|---|---|---|---|
| **DuoMI — 跨 round 专家复用的互信息正则 ([arXiv 2611.33952](https://arxiv.org/abs/2611.33952))** | **ADOPT-candidate(门:INK_TRACE_EXPERTS 实测跨 pass 路由相关性,这是 wave 既有排队项,此文把它升优先级)** | 训练时用 round 级边际 MI + token 级条件 MI 正则化路由,使跨 round 专家复用落在目标区间;零参数、推理不变,looped OLMoE 上 15 任务 +1.74pp。**这是"跨 pass expert dedup 可训练"的第一个直接证据:我们 wave 既有假设(pass 间路由相关→expert 流量最多省 3x)此前只有 GLM-5.4 间接证据,现在有了专门的训练方法。Inkling 是 fixed ckpt,需要先实测现状相关性,若不足则走短 adapt 训练加 DuoMI 损失** | expert 字节流最多 -50%~-66%(理论 3x 上限,MoE 主导成本的下大杠杆) |
| **Scaling Looped MoE under Matched Budgets ([arXiv 2611.34276](https://arxiv.org/abs/2611.34276))** | **REFERENCE(训练配方证据)** | 69B MLA / 51B KDA MoE 生产规模实验:gated inner-loop 状态更新 + 跨 stage 残差;**最优配置 = 单遍 Core 深度占 unrolled 总深度 25-35% + 节省参数重分配到每层的额外 routed expert**,零额外 compute 超非循环基线 1.16-2.29pp。Inkling core 12/(48 visits 折算)比例与 25-35% 区间相邻——佐证我们结构在正确区域;expert 重分配结论支持"MoE 容量是 loop MoE 的第一资源"判断 | — |
| **MoLT / Mixture-of-Loops ([arXiv 2611.34923](https://arxiv.org/abs/2611.34923))** | **REFERENCE** | KV 作为跨深度/跨 loop 的选择性复用记忆;MoLT-KV 消除同位置跨 loop 依赖 → 单遍历解码;400B token 预训练超 OLMo3 同档。训练侧架构演化参考,与 cross-pass sharing 思想同族但更深改造 | — |

### D. 量化与蒸馏(loop-aware)

| 条目 | 判决 | 机制与判决理由 | 预期收益 |
|---|---|---|---|
| **LoopQuant ([arXiv 2610.16368](https://arxiv.org/abs/2610.16368)) / Loopy ([arXiv 2610.05265](https://arxiv.org/abs/2610.05265))** | **REJECT(对当前 SQ-10/nvfp4-native 路线)/ REFERENCE(未来 PTQ 时重开)** | 共同核心:量化配置排名随 recurrent depth 改变,必须在目标部署深度以最终预测损失做选择(Loopy 的 progressive 校准窗口分配;LoopQuant 的 cross-loop canonicalization + loop-wise bit allocation)。**判决依据:Inkling 原生已是 NVFP4/MXFP8 生产格式,SQ-10 是 transcode 而非 PTQ,nvfp4 PR 方向是读 native——loop-aware PTQ 解决的是我们没有的问题。但若未来要对 fp32 master 做更低的 bit 档,这两篇是方法标准** | 不适用(当前) |
| **ELPSD — 超 loop 自蒸馏 ([arXiv 2611.32452](https://arxiv.org/abs/2611.32452))** | **WATCH(质量提升线,非速度)** | frozen copy 计算"第一 loop 外推到最后"的分布作 teacher,蒸馏 last loop——无需 reward/外部 teacher。与深度偏好写回 (2611.33468) 同属"用 loop 结构自己生成训练信号"。属 RL/质量线,超出本波推理优化范围,记录给训练线参考 | — |

### E. 理解性论文(改变先验,无直接行动)

| 条目 | 判决 | 要点 |
|---|---|---|
| **When do stored facts become available ([arXiv 2611.28808](https://arxiv.org/abs/2611.28808))** | REFERENCE | final-loop supervision 下单跳事实逐 loop 渐进可读,记忆负载越重可读越晚;**all-depth supervision 让近终信息第一 loop 即可读**——直接解释 Floodgates/LoopSkim 为什么在 Ouro/Huginn 上工作:那些模型的 per-depth readout 质量来自训练监督。Inkling fixed-3-pass 无此监督,这是所有 shallow-readout 类方法(LoopSkim/floodgates 门)的核心风险,与 gate-A 判决互证 |
| **Depth Portfolio Allocation ([arXiv 2611.12293](https://arxiv.org/abs/2611.12293))** | REFERENCE | 更深 recurrence 会丢失浅层已找到的正确解,深度间成功集非嵌套——"3-pass 是唯一正确深度"的隐含假设是错的,多深度组合扩大 oracle 覆盖。支持 pass-count 作为 serving 旋钮的长期价值 |
| **InfiLoop — loop-native attention residual 万级迭代 ([arXiv 2610.11570](https://arxiv.org/abs/2610.11570))** | REFERENCE | latent overthinking:噪声更新覆盖正确中间结论;InfiLoop 内容加权+学习时间衰减的流式聚合,常数内存下万级 test-time 迭代。Inkling attn_res 的同族远亲,验证"residual 需要专门设计"——但万级迭代场景与我们无关 |
| **Rectifying Latent Dynamics ([arXiv 2611.37814](https://arxiv.org/abs/2611.37814))** | REFERENCE | overthinking 双峰成因:第一 loop 过大更新直接进错空间 + 后期随机漂移;depth modulator/rectifier/clipping 三件套。对 Inkling marathon-thinking/重复问题的文献参考,属训练线 |
| **Looped Transformers: When Does Recurrence Pay Off ([arXiv 2611.35712](https://arxiv.org/abs/2611.35712))** | REFERENCE | 统一综述:参数共享收益依赖资源约束与评估指标,recurrent compute 减少不一定转化为实际效率——与我们 megakernel 教训(减少 loop ≠ 加速,overhead 才是瓶颈)一致的学术表述 |

### F. 工程增量(2026-11-27 后,wave38 之后的差量)

| 条目 | 判决 | 要点 |
|---|---|---|
| **oMLX 11-28~30 commits** | ADOPT-candidate(逐项见 wave38 已录部分)/ 新增关注:`82792e23` M1 3-4 行 verify qmv 扩展到 6/8-bit 权重(我们 SQ-10 dense 部分直接相关);`5eeb28dd` verbatim context copy 填充 16 行 verify(DeepSeek V4.1 上,merged-verify 宽行实践);`02ccda37` DeepSeek V4.1 routed expert streaming offload(专家 offload 生态成熟ing);`1862bd17` DSA index score kernel 按 head 数编译一次 | — |
| **TensorFold(ashhart/TensorFold,正确 repo 名)11-28 后** | REJECT(平台无关)/ REFERENCE | 无 Metal 新增量;重心在 HIP/ROCm 侧 Inkling 2 支持(extent tables、HIP-DOT-Q4 串行 dot baseline、attention contract 测试)与 CUDA GLM TP2 优化。**生态信号:Inkling 2 的第三方引擎支持在 CUDA/ROCm 侧快速成熟,Metal 侧只有我们和 nanoattention——strata 的 Apple Silicon 生态位无人竞争但也无人分担** |
| **nanoattention v0.3.4 后** | 无增量(wave38 已覆盖至 f90a5e8 arena hazard/auto-disable,此后无新 commit) | — |
| **GLM-5.4 权重 / DeepSeek V4.x 新公开信息** | **未验证(HF API 本轮超时)** | glm54-deepdive.md(11-29)的判决无新增证据推翻:权重未开源、无正式论文。oMLX 侧 DeepSeek V4.1 优化持续活跃(expert streaming、NAX kernel、verbatim copy verify),说明 V4.1-Flash 已是社区优化重心之一;YoCo/CED 细节无新公开。下一轮补查 |

## Top-3 值得马上验证

按(预期收益 × 验证成本倒数 × 与现有工作耦合度)排序:

1. **One-Loop affine 预测器 probe(2611.37142)——半天,纯 tap 数据**。
   在现有 INK_TAPDUMP pass-tap 上拟合闭式 affine map:pass-1 输出 hidden → pass-2
   输出 hidden(**同 token 跨 pass**,与 gate-A 的跨 token 死亡判决正交)。若 cos/相对
   误差显著优于 persistence 基线,则有了一条比 FP-Solve 便宜一个数量级的变 pass 路径:
   skip pass-2、闭式预测、只跑 pass-3(final loop 保留,正是论文证明的关键配置),
   理论 1.3-1.5x decode 加速且零训练。论文已在 Inkling 上做过 synthetic CoT 验证
   (77→115/128),我们要补的是真实分布 + SQ-10 + GSM8K 门。

2. **ExactLoop rounding-fence 协议落进 fused decode kernel 设计(2611.05150)——设计约束,零额外成本**。
   我们结构杠杆 #1(fused intra-layer kernel)的验收协议直接照抄:保持参考求和顺序、
   融合边界固定舍入、逐位验收 1000+ 请求、近似变体直接不发布。同时吸收其 negative
   result:batch-1 单纯合并 loop submission 只有 0.99x——**fusion 的价值全在小 kernel
   消除,不在调度合并**,这修正我们"45% dispatch bubble"的攻击顺序:先数 kernel 数与
   舍入边界,再谈 fusion。预期 1.1-1.6x batch-1,且这是 wave38 MTPLX ProofCache 之外的
   第二份独立 bit-exact 工程协议。

3. **LoopSkim 浅深度 verifier 可行性测量(2611.19896)——一天内,引擎只读 probe**。
   用 INK_EE 已有通路测:pass-1/pass-2 readout 与 final pass 的 token 一致率、替换率
   分布(自然流量 + copy-heavy 流量分开)。若 pass-1 一致率 ≥60%(Ouro 类模型该值很
   高,但 Inkling 无 per-depth 监督,完全是未知数),则 LoopSkim 的"pipeline 深度即
   verifier"成为我们 self-spec 路线的首选形态——免训练、lossless 精确、且天然兼容
   merged-verify(copy proposal 本来就在行内)。若一致率塌掉(<30%),则连同
   floodgates 门 B 一起坐实"shallow readout 在 Inkling 不可用",self-spec 路线收敛到
   纯 dspark/DFlash2 外部 drafter 方向,也是一个值钱的否定判决。

## 与其他在途线的关系(不改变既有判决)

- **Floodgates**:维持 ADOPT-candidate + 门 B 决定论;本波 One-Loop 论文提供了
  floodgates 之外的第二条 shallow-state 利用路径,两者共享同一个根本风险
  (Inkling 无 all-depth supervision,2611.28808 从机制上解释了为什么这是风险)。
- **FP-Solve**:One-Loop affine 是竞争者(更便宜但只解决"跳 pass"),FP-Solve 解决
  的是"任意 pass 数行为修复",若 Altum 式权重编辑 probe(hesitation 分析)为正,
  可能出现第三条路。三者共享同一个验证基础设施(pass-tap 数据 + GSM8K 门),不冲突。
- **cross-pass KV/index sharing**:DuoMI + LoopKV + ResidualQuant + LoopVQ 四篇新证据
  全部支持"loop 轴冗余可 exploit",训练侧怎么做已经有了具体方法(DuoMI 损失、
  HLA uptrain)。INK_TRACE_EXPERTS 与跨 pass index 重合度测量优先级上调。
- **DuoMI vs expert dedup**:expert dedup 假设从"未验证 hypothesis"升级为"有专门训练
  方法支撑的 direction",但 Inkling 现状相关性仍未测——测量先行。
- **merged-verify/PackLoop**:CB server 设计时,draft/copy 行必须并入已读的 row
  (PackLoop 原则),不要走 wavefront 式独立行——这条在 CB server 动工前必须进设计文档。

## 快照与可复核性

`~/dageno-modelbench/research/wave39-sources/`:arxiv_loop.xml/arxiv_loop2.xml
(2026-10/11 全量 126 条目)、arxiv_batch1.xml/arxiv_batch2.xml(32 篇重点摘要)、
html_2611.05150/2611.19896/2611.30205/2611.37142/altum(五篇全文 HTML)。
GitHub commit 列表经 API 拉取(2026-11-27 起),未存档 JSON。HF API 本轮超时,
GLM-5.4/DeepSeek 权重状态未复核,标注于工程小节。
