# wave83 扫描(2026-12-11 台北,arXiv 12-10 批次)

> 检索轴:looped transformer / recurrent depth / speculative decoding(12-10 v1 提交)。
> 摘要级一手核验(arXiv API 直读),未读全文者明确标注。

## 1. LoopExit(2612.17080)——ADOPT 登记(prefill 轴参照),loom v6 零威胁

**论文**:prefill early exit + cache sharing for looped transformers。核心:prefill 中途退出
(只有最后 w 个 prompt token 进入剩余 Core rounds,联合 attend 共享 midpoint KV + 宽度 w 的
局部窗口),Coda 与 Prelude 逆序配对只处理最终位置不存 KV;decode 保持全部 R rounds。
144M-770M dense 8-round:decode PPL 比 standard loop 还低 1.1-1.4%;retrofit 预训练 checkpoint
只需 2-10% 额外 token;51B KDA/69B MLA looped MoE 四 benchmark 平均 +2.78/+1.33;
128K TTFT 1.92-1.98×,decode 近持平。

**判决:ADOPT 登记,prefill 轴参照表。** 关键划界:
1. **与我们"跨-pass KV 共享死刑"不冲突**——死刑对象是 decode 期跨 pass KV 共享/冻结,
   LoopExit 的共享发生在 prefill 结构内(decode 完整保留 R rounds),且需要 retrofit 训练,
   恰与 frozen-KV 理论(2612.12433 contextualize-then-freeze)的判决一致:训练对齐的拓扑重构
   是唯一合法出口,LoopExit 正是这个家族的成功实例。**反向强化既有判决,勿重开 decode 共享。**
2. TTFT 收益是 128K 长上下文口径;我们 4-8K 主打形态 prefill 占比小,收益区间需按长度重估——
   登记为"长上下文形态出现时的 retrofit 候选",当前不立项。
3. **loom v6 新颖性零威胁**:机制正交(prefill 结构 vs 跨 head 通信)。
4. retrofit 2-10% 额外 token 的成本量级与 engram/loom 训练同一量级——若未来做 prefill 轴,
   可与 loom 训练合并为一轮 retrofit,登记入训练配方表。

## 2. Thinking is Talking(2612.16395)——MONITOR(机制划界登记)

**论文**:looped transformer 的 recurrent interface 原生支持 latent communication——模块输出
可被同模块另一实例直接消费,无需训练/对齐/文本生成;直接 recurrent 模型的 latent 通信
准确率与全文通信相当,且跨深度兼容;多实例通信可 token 更少而准确率更高。

**判决:MONITOR。** 这是**实例间**通信(多模型/多实例协作),不是 loom v6 的**模型内跨 head**
通信——实体完全不同;但它的核心证据"recurrent interface 的 latent 表征天然可被同构模块消费"
是 looped 模型表征界面可迁移性的独立佐证,与 Two Hops 的 interface failure 分析互为表里。
loom v6 新颖性零威胁(无人做跨 head 级)。若 headattn win,此文是"head 间 latent 通信为什么
work"的机制叙事外围支撑;登记不精读。

## 3. When Do Two Hops Suffice(2612.15632)——ADOPT 进训练配方(v7 级重要)

**论文**:looped transformer 深推崩溃的归因——**representation-interface failure 而非原子能力
缺失**:即使单步状态可解码出正确 token,hidden representations 跨 loop 漂移,污染的不只是
新写入的输出,**更关键的是尚未执行、必须等待前序 loop 输入到位的 waiting operations**。
解法:Waiting-State Consistency(Wait-CS)——无标签自监督目标,在干净/噪声扰动合成状态上
保持并局部收缩 waiting operations,围绕无约束执行前沿。≤2-hop 监督训练即可外推训练深度
的 1024×(2048 hops 99.92%),CoT/深监督/RL/以往 recurrent 目标全部撞墙。read-tolerance 探针:
泛化与失败 loop 的单步读容差几乎相同——当 waiting drift + write error 降到阈值以下(ρ<1)
深组合即"开启",饱和在局部收缩盆内。

**判决:ADOPT 进训练配方——loom v6 v7 stage-2 与 passskip 的直接输入,三条:**
1. **waiting-state drift 是深度自适应训练失败的精确机制名**——我们 passskip prescreen 的
   HARD 判决(cos-gap 0.725)观测到的正是 drift 现象;Wait-CS 是第一个对该机制对症下药且
   有极端外推证据(1024×)的训练目标。**passskip 12-19 点火前必须精读全文**,评估将 Wait-CS
   并入损失函数(当前设计只有执行对齐)。
2. **loom v6 通道训练的前置约束**:headattn/sidecar 引入新通信通道后,任何跨 loop 状态若不经
   Wait-CS 类目标保护,会被新通道的写操作污染——v7 stage-2 预注册应考虑在等待状态上加
   一致性正则(零额外标签成本,自监督)。
3. read-tolerance 阈值判据(ρ<1)给出了**可测量的成功预测器**——loom v6 收割时的 diversity/
   drift 探针可对照此框架解读:若某臂 loss 降但 waiting drift 不降,预测外推失败。
**边界**:合成任务(hop 推理家族),与真实 LM 预训练分布的距离未明;1024× 数字是合成域口径
严禁外推。loom v6 新颖性零威胁(训练目标不是架构机制)。

## 4. OPQSpec(2612.16478)——ADOPT-methodology 进 draft 矩阵

**论文**:面向接受率的 draft 量化框架:activation-weighted reconstruction + cosine + KL proxy
打分混合精度候选,保护敏感子层;empirical pre-verification window 让低位起草与 target verify
重叠减少拒绝浪费。Llama-2/CodeLlama/Vicuna 端到端最高 6.06×;PEARL 固定下 7B→70B
接受 token 5.76→6.48。

**判决:ADOPT-methodology。** 两条:
1. **"draft 必须按 acceptance × execution cost 双轴评估"** 与我们的 sq10 教训同构——
   Inkling trunk 量化已判死,但 **drafter 网络的量化不在死刑范围**(draft 阶段 DFlash2 摄入后,
   draft 侧混合精度是合法优化轴);评分函数三件套(reconstruction/cosine/KL proxy)直接可移植。
2. pre-verification overlap window 与 merged-verify overlap 设计同族,draft 阶段核对。
**边界**:对象是传统外挂 drafter(Llama 家族),非 looped 内生 MTP;6.06× 是小模型对口径。
代码开源(whucs21Mzy/OPQSpec),draft 阶段开工时精读。

## 5. 其余登记

- StackEvolve(2612.16914):coding agent 自动优化 AI 系统——元层级,与我们的 subagent 编队
  哲学同族但无直接技术输入,不读。
- RRSD(2612.16102):图像自回归生成的 relaxed resampling,域外。
- Beyond the Homogeneity Wall(2612.15798):加速器系统层视角,infra 宏观,不读。
- **loom v6 新颖性窗口:12-10 批次三件 looped 论文全部机制正交,连续第四批次零威胁。**
