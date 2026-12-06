# Wave 71 — Fresh literature scan (2026-12-07)

Scope: 分配的五条未覆盖车道(continuous batching 小 batch 调度 / Apple Silicon 系统 / 训练免费双赢 / MoE decode-time expert reuse / 投机解码 cost-aware 非 ReFit 系)。窗口名义 2026-12-01 至今,个别晚 11 月条目因未在 wave30-70 任何 ledger 中出现而一并收录。
Dedup: 全量 grep 了 SKILL.md + research/*.md。命中不重扫:RIVET(2612.01990,rivet-adaptation-2026-12-03.md)、DuoMI(2611.33952,wave33)、Cadence(2612.04294,wave11 REJECT)、HeadStart/LOON/LoopD/Speculative Loop(wave61/63)、SealKV/MiniMesh/ReFit-SpecRouter(wave69)、Bergach SRFT 2611.29092(wave30 深读)。CurveK 2612.05252、CE-rate 2612.04869、Bi-SSD 2612.05672 三者出现在 wave64 的 ID ledger 但经查无任何实质分析文件,属于"登记未审理",本波补审。

---

## 结论 — Ranked actionable findings

1. **CE-rate sharpness 校准(arXiv 2612.04869, Dec 3)—— ADOPT,零训练零成本,本周性价比第一。**[摘要]
   信息论刻画:树宽 B 的接受长度 ≈ log B / C_T(q)(C_T 为 drafter 在 target 文本上的 cross-entropy),**预算决定最优 drafter sharpness;且"为 256-节点树校准的 sharpness 用在 8-节点树上只多花 <1% target calls,用在 8-token 链上多花 3-7%"——即按 serving 预算校准一次即可,无需逐预算重校**。最刺痛的实测:温度 1.5 下 Llama-3.2-1B drafter **采样草稿 1.94x 加速,greedy 草稿反而比自回归更慢**。10 条校准响应定 sharpness 即可砍树 verify 的 target calls 10-14%。
   对我们的直接含义:DFlash2/草稿链目前默认 greedy——这篇给出"greedy 在高温 serving 下可以是负收益"的一手证据。行动:在现有 harness 上扫 drafter 温度/指数锐化(纯推理时旋钮,无需任何训练),用 10-20 条代表性 prompt 校准;约 30 分钟实验,先于一切结构性改动。
   Batch-1 DRAM-bound 适用性:完全适用——减少的是 target 侧无效 verify 次数,verify 就是字节流。训练成本:零。
2. **CurveK(arXiv 2612.05252, Dec 3)—— ADAPT,直接命中 parallel-slot serving。**[摘要]
   免训练免改 verify 的在线 draft-length 选择:仅从 verifier 已返回的 accepted-token depth 统计估计"吞吐曲线"(候选 k 上的吞吐函数),取峰值 k。理论贡献:证明 arm-level reward/接受率均值等信号是粗的,不代表当前 batch 内逐位置的接受率。vLLM 8B/70B 混合负载实测优于基线。
   对我们的含义:parallel=N spec 的本质就是"异质 slot 共享一个 k"的 batched serving——wave60 的 parallel-spec inversion 分析正缺一个在线 k 选择器。行动:parallel-spec A/B 落地后,把 CurveK 统计量(accepted depth 直方图)接进 INK_SPEC_NDT 的 tier 选择,替代静态 tier 表。与 D-cut 是同一旋钮的两个实现,D-cut 先行、CurveK 作为 batch 维泛化。
   Batch-1 适用性:单 slot 时退化为普通自适应 k(意义较小);价值集中在 parallel>=2。训练成本:零。
3. **Bi-SSD / PADR(arXiv 2612.05672, Dec 3)—— TRACK,方法骨架可借,主体不适用。**[摘要]
   training-free 在 target 内部搜索 verifier-aligned draft 子网:block 级 + MLP channel 级两级裁剪,按"接受率 x 实测延迟"帕累托选子网,PADR 在候选子网间自适应路由。对我们:channel 级裁剪在 DRAM-bound 下**不省字节**(权重整行读取,跳 channel 不减读取量)——其收益主体是 FLOPs 型的,Apple batch-1 不适用。可借骨架:PADR 的"多个候选 draft 配置 + 在线按实测接受率路由"与 ReFit/SpecRouter 同一思想,且不需要 ReFit 的 0.58M 训练头——若 wave69 的 per-drafter 成本方差测量显示方差存在但不值得训练,PADR 式纯在线 routing 是更便宜的退路。
4. **Expert dedup 车道—— 新增证据全部是负面的,假设应降级。** 详见车道 4。无 actionable positive。

---

## 车道 1 — continuous batching / weight-bound 小 batch serving 调度

**空车道,诚实记录。** 三组检索(`continuous batching`、`memory bandwidth AND decode AND batch`、`small-batch AND decode`)返回的 12 月条目全部是别的 regime:DStreamer(扩散流式 serving)、RONDO(VLA 机器人 serving)、Berth(GPU 共享抢占)、Mind the Gap(流水线并行气泡)、Cadence(已 REJECT,多租户外部性)。**没有任何一篇针对 weight-streaming 主导的小 batch decode 做调度/内存分配优化**——学界默认该 regime"无事可做"(权重流是固定成本,调度无可调),与我们自己的架构认知一致。该空窗本身是信号:小 batch 优化几乎全部以投机解码/量化/核融合形式出现,而非调度形式。
旁证条目:Twice as Fast Until It Isn't(2611.04380,11-03,量化 serving 翻车分析)——量化在 serving 下收益反转的实证,与我们 MXFP4 0.90-1.01x 实测一致,作 negative-control 引用即可,无需行动。

## 车道 2 — Apple Silicon / consumer GPU 推理系统

### Strassen-Winograd / DropKS(2612.03052, Dec 2)—— TRACK[摘要]
Apple Silicon 上 prefill 运行时的 84-94% 是 GEMM;DropKS 用 Strassen-Winograd + dequant 折叠进相邻算子 + bos-peeling 数值误差修正,mlx-lm 端到端 TTFT -5.5~-12.3%(4/8bit 8B/27B 达 -8.5~-20%),ppl/token-agreement 保持。**纯 prefill/计算侧,decode 零相关**。收录原因:若长上下文 prefill 未来进入关键路径(1M ctx 愿景),这是唯一实测在 M 系芯片有效的 prefill GEMM 加速;decode 战场不变。旁注:与 2611.29092 的 M6 mini 数据互证社区已迁移到 M6,M1 Max 的带宽换算需自行重标定。

### UMLoad(2611.04253v2, 11-03)—— TRACK[摘要]
UMA 模型加载加速器:逻辑分配与物理页解耦、去权重拷贝、GPU 辅助页清零,加载时间 -36.6~-71.9%,多模型 routing TTFT -51~-59%。与 decode 无关;若 ink_serve 未来做模型热换或多 drafter 常驻,值得重看。当前无行动。

### StrataFlux(2611.08363, 11-05)—— REJECT[摘要]
低 bit 权重+KV 的精度回收框架,靠 host RAM/SSD 流式补充高精度分量。为离散 GPU 内存层级(VRAM/RAM/SSD)设计;Apple 统一内存下"offload 层级"不存在,且其收益前提是高精度数据的二次搬运——在我们 regime 是纯字节增加。名字撞车(strata)但无任何关系。

### Tideway(2611.14848, 11-10)—— TRACK[摘要]
consumer 设备 MoE 分层内存管理:host RAM+VRAM 统一池 + phase-aware layout(prefill/decode 访问模式不同分开布局)+ expert paging 下的 CUDA Graph,端到端 1.97x/TTFT 2.40x。离散 GPU 场景,机制不可直移;但其核心观察——"prefill 与 decode 的 expert 访问模式不同"——与 MiniMesh 的 prefill/decode 路由漂移(28.6%)互证,是第二条独立证据支持"decode 路由需要自己的预测器"。若未来做 expert 驻留/缓存,phase-aware 是设计约束不是优化项。

**车道判断:12 月无新的 Apple decode-side 系统论文;nanoattention/TensorFold 之外的学术产出集中在 prefill 与加载,decode 字节战场仍只有社区引擎在卷。**

## 车道 3 — 训练免费的推理时质量/速度双赢(非 draft、非 LoopCD 系)

**近乎空车道。** `training-free AND decode`、`logits AND accelerate AND training-free`、`verification AND training-free AND decoding` 三组检索的 12 月增量全部落入 spec-decoding 家族(即车道 5)或视觉/扩散域。CE-rate sharpness(2612.04869)是本车道与车道 5 交界上唯一的真双赢:在"同一温度目标下减少 target calls"意义上是严格的帕累托改进。logits 操作侧、采样侧无任何 12 月新机制。

## 车道 4 — MoE decode-time expert reuse/caching(关键车道)

### 背景:我们的未验证假设
Inkling 128-expert looped MoE:同 12 层重复 3 pass = 48 visits 中 36 次同层 revisit;若跨 pass 路由相关,expert 流量最多降 3x。

### 新增证据 —— 全部是负面的

1. **DuoMI(2611.33952,wave33 已录)在本视角下重读[全文级]:论文的存在前提就是"looped MoE 跨 pass 的 router 天然倾向不同 expert 子集"**——作者必须用双边互信息正则(round-level marginal MI 迫使聚合用量 round-invariant + token-level conditional MI 把跨 round 切换率约束进目标区间)才能**制造**复用,且即便如此目标也是"保留一部分、切换一部分"而非完全复用。这是对"跨 pass 路由相关性天然存在"假设的直接学术否定:**若天然相关,无需正则化**。与我们 12-01 一手实测(跨 pass Jaccard 0.50/0.47,phys17 仅 0.27,chance 0.03)完全一致且互相独立。
2. **Temporal Expert Caching for MoE Diffusion LM(2611.36634, 11-26)[摘要]:扩散 MoE 跨迭代 expert caching 有效——但那是扩散 LM 的去噪迭代,hidden 跨迭代连续(同一 token 的渐进细化);Inkling pass 间 hidden 近正交(persistence 0.055,已实测),该正迁移不成立。** 这条是"为什么不迁移"的边界证据。
3. **RIVET(2612.01990,已入 rivet-adaptation 档案)视角补充[摘要]:其训练免费 expert 稀疏化是"少读 expert"而非"复用已读 expert"——draft 路径裁剪影响 draft 成本而非 verify 成本,且接受率损失会反噬。** 已在档案中,不重复评估;仅指出它是本车道 12 月唯一与"减字节"方向一致的训练免费机制。

### 车道判断
跨 pass expert dedup 假设(最多 3x 流量削减)**没有任何新文献支持,反而新增一条训练侧反面证据(DuoMI 的存在性论证)+ 一条边界澄清(扩散 MoE 不迁移)**。结合自测 Jaccard 0.27-0.50,建议把该假设从"未验证"降级为"先验负面;trace 仪器化(CB queue tail 的 expert-id 记录)仍值得做,但目的转为 falsification 与 decode-time 路由预测器的数据基础,而非 dedup 验证"。替代方向的文献共识正在形成:MiniMesh prefill/decode 漂移(28.6%)+ Tideway phase-aware + DuoMI 正则化——**decode expert 局部性要么按 phase 单独预测,要么靠训练制造,不存在免费的跨 pass 复用**。

## 车道 5 — 投机解码 cost-aware(ReFit/SpecRouter 之外)

### CE-rate / sharpness(2612.04869)—— ADOPT,见结论 1[摘要]
### CurveK(2612.05252)—— ADAPT,见结论 2[摘要]
### Bi-SSD/PADR(2612.05672)—— TRACK,见结论 3[摘要]

### 引用勘误(重要)
wave69 称 2612.00644 为 "ReFit":摘要页标题实为 "**SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding**",但摘要内文明确定义 "We introduce ReFit"——同一论文,方法名 ReFit、系统名 SpecRouter。wave69 的分析结论不变,仅修正称谓;已检索确认不存在另一篇独立的 ReFit 论文。

### Native Draft Architectures(2612.05048,Dec 3)—— REJECT[ledger-only]
wave64 ledger 登记为 Spancast 但无实质分析;标题方向是训练侧 draft 架构,训练成本类别 + 已被 DFlash2/Floodgates 档案覆盖的设计空间,不重开。

**车道判断:12 月 cost-aware 的学术重心已从"选哪个 drafter"转向"预算感知的使用方式"(sharpness / k / 子网路由)——三个 actionable 全部零训练或近零训练,与我们的 regime 完全对齐。本波最富的车道。**

---

## 扫描方法说明

来源:arXiv API(https,按 submittedDate 降序),共执行 11 组检索查询 + 9 次摘要/全文核验 + research/ 全目录 dedup grep。标注:[摘要]=arXiv 摘要直读;[全文级]=对照既有深读档案;ledger-only=未深读。关键 ID(2612.00644/04869/05252/05672/01990/03052)均经 abstract-page ID-标题一手核验(wave68 幻觉引用教训后的纪律)。空车道已诚实记录,未凑数。预算内未查:HF 社区趋势(nanoattention/gmlx 属 wave69 车道,不重扫)。
