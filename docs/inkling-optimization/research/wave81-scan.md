# wave81 扫描(2026-12-10 台北,arXiv 12-09 批次)

> 检索轴:looped transformer / recurrent depth / speculative decoding(12-08 起 v1 提交)。
> 全部为摘要级一手核验(arXiv API 直读),未读全文者明确标注。

## 1. LoopDAS(2612.15005)——判决 CLOSE-BY-PHYSICS(结构性不适用本瓶颈)

**论文**:training-free delta-guided activation sparsity for looped LLM。DCU 按投影输入与缓存有效输入
的差分选择更新通道;CDCR 用跨步激活差分拟合正交旋转提升稀疏近似质量。Ouro-1.4B/2.6B、Huginn
上 40/50/60% 稀疏度下 PPL 优于既有稀疏基线(摘要口径)。

**判决:CLOSE-BY-PHYSICS,不立项。** 理由:
1. Inkling/strata decode 的瓶颈是**权重字节流 DRAM 流量**(M1 Max 467MB/pass、82GB/s 实测常数在库),
   不是激活计算。激活稀疏砍掉的是 FLOPs,而我们 M=1 decode 是 GEMV bound,FLOPs 本来就近乎免费。
2. 只有在 kernel 能**跳过对应权重列/行的读取**时稀疏才有字节收益——但激活稀疏选的是输入通道
   (input channels),跳过的是权重矩阵的列;dcu 的稀疏 pattern 随 token 动态变化,无法像静态稀疏
   那样做 packed layout,动态 gather 读取的字节成本与 dense 流式读取同量级甚至更差
   (gather 破坏 DRAM 行连续性;这与 LUT dequant gather 死刑同构)。
3. 数值证据链:STRIDE(摘要称其对比基线)类方法在 GEMM-bound 大 batch 才有意义;
   我们的 sk2/sk23 codec 已经把权重读压到 4-8bit,剩余字节流大头不是稀疏能动的。
4. 可迁移项仅一条思想:**cross-loop delta 复用**——用"与上一 pass 的差分"作为稀疏/近似信号,
   这与 depthkv v7 的跨-pass 差分设计家族同向,但作用对象是权重读取而非 KV,移植路径不存在。

**例外注记**:若未来 batch serving 形态进入 GEMM-compute-bound 区域(大 batch verify),可重估;
登记为 batch-dependent,当前 M=1 主打形态下关闭。

## 2. LoopDistill(2612.12385)——ADOPT 进 run 系训练配方(draft/续训阶段)

**论文**:student-aware KD for looped LLM——不同 recurrent depth 的 readout 产生不同长度/结构的推理
轨迹,用选定 depth 的轨迹构造 depth-specific 监督目标 + final-loop-anchored gradient alignment
防目标间干扰。Ouro-2.6B student、Qwen3-30B-A3B / gpt-oss-20B teacher,AIME24/25/26+OlympiadBench+
LCB v5,最强基线 +12.7pp/+3.5pp(摘要口径)。

**判决:ADOPT 进训练配方登记表。** 理由:
1. 直接解决我们续训的一个真实结构问题:Inkling 固定 3-pass,但 pass-1/pass-2 readout 缺乏监督;
   若有可变深度(loop-r6 类社区适配器已在 4 深度课程训练)更需要逐深度监督。
2. depth-specific supervision 是 loom v6/depthkv v7 蒸馏阶段的直接输入:无论哪条架构臂 win,
   最终续训都要面对"中间 pass 输出没有教师信号"的问题。
3. 与已 settle 的 tarat122/蒸馏配方立项权重互相加强(SKILL 10581 区)。
**边界**:教师模型 Qwen3-30B-A3B 是 MoE,轨迹采集成本大;摘要未报告 token 成本,
精读时核对。阶段归属:训练系,draft 对齐阶段之后,不进 12-12 点火序列。

## 3. HiDraft(2612.14420)——ADOPT 进 draft 矩阵(长上下文维度首个解)

**论文**:training-free、lossless,解决 sliding-window drafter 长上下文接受率崩跌(256K 时接受长度
最多掉 43%)。机制:每次 verify pass 由 **target attention 选出远距离 context 的 pages** 供 drafter
读取,分层 drafter KV 把未选页留 host DRAM、选中页在 verify 运行期间异步 fetch。
11 对 drafter-target:vs sliding window 最高 2.6×;DFlash2 相对 target 的加速从 2.82× 抬到 4.04×;
DSpark 256K 提速 45%;并发 serving 支持 2.2× 请求数。代码开源(sharar-project/HiDraft)。

**判决:ADOPT 进 draft 矩阵——长上下文起草维度直接吸收。** 理由:
1. **DFlash2 加速从 2.82× → 4.04× 是直接点名我们已在用的 drafter**(社区已在测 Inkling-DFlash2);
   且 training-free,零训练成本,纯推理期机制。
2. 与 LoopSeer 的吸收项正交互补:LoopSeer 解决 verify 调度(forest/survival-score),HiDraft 解决
   drafter 长上下文视野(SWA drafter 的接受率崩跌),两者作用在不同环节可叠加。
3. "target attention 选页 + verify 期间异步 fetch"与我们已验证的 overlap 思想同构
   (memory transfer overlap 已在 verify 设计里),Metal 层可行性初步无结构性障碍——
   host DRAM 驻留 + 按需 fetch 恰是 Apple 统一内存天然适合的形态(无需 PCIe 税)。
4. draft 矩阵更新:MTP+LoopSeer verify 基线仍先行;**HiDraft 机制进入 drafter 长上下文子项,
   与 LoopMax arm A/B/C 对照同评**。注意 draft 阶段仍未开,本条只登记不开工。
**边界**:256K 上下文数字是 long-context 口径,我们主打 4-8K,收益区间需按上下文长度重估;
但其 SWA-window 接受率崩跌机制在任何窗口外长度都成立。精读候选(draft 阶段开工时)。

## 4. 其余登记

- VistaSpec(2612.14598):多模态 agent 长 horizon 的投机退化防护,域外,不读。
- LoopChem(2612.14519):分子字符串生成域,域外。
- ELIAS(2612.13901):边云协同投机调度,infra 形态不匹配,不读。
- Scaling Latent Width(2612.14915):dynamic-width looped transformer,constraint satisfaction 域;
  dynamic width 思想与 dynamic depth 邻接但非我们架构轴,monitor 不精读。
- loom v6 新颖性窗口:无跨 head 通信新机制出现,持续零威胁。
