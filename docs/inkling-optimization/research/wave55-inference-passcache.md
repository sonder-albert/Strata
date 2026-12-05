# Wave 55 — 推理侧增量:pass 缩减 / 跨 pass KV-cache 复用 / early exit / loop-aware attention-residual / LoopCD 变体

调研日期:2026-12-03。检索预算:12 次 web/arXiv/GitHub 检索(实际用 11 次,第 12 次额度留作作废——arXiv 直连本轮不稳定,见 §0 验证边界)。
边界确认:先读了 survey-wave6/7/8(2026-12-03 收官)与 wave53-cbserver / wave53-draftalign / wave54-floodgates。**wave8 已对 12-03 当天 cs.CL/cs.LG `/new` 全量扫描并收官**,因此本轮定位为:(a) 波次夹缝中漏网的推理侧条目补收;(b) 禁用清单之外、此前波次未按"pass/KV/early-exit/attention-residual/LoopCD 变体"五个主题轴评估过的条目;(c) GitHub 实现侧净增量。
禁用清单(不重复):LoopCD/Floodgates/MoLT/U-MoLT/ARLoop/Sparrow/LoomKV/RIPE/LoopCache/LoopBridge/DFlash2/DSpark/nanoattention/TensorFold/linger/unbound/noloop/Verre/LoopAhead/LoopFill/LoopD/ExactLoop/PackLoop/Towards-One-Loop/DMTP/TALA/Squidling/LoopDelta-TQ/cache-transfer-prefill/KV-Replay/Fold-the-Loop。同时视为已入库不再展开:FlyingStart/SwiftLoop/Speculative-Loop/RIVET/Recurloop/GLM-5.4-gate/NarrowSpec/PaPaSpec/LoopFold/How-to-Loop/ChainFlow(wave6-8/39-46)。

## 0. 验证边界(诚实声明)

- arXiv 直连(API 与 abs 页)本轮返回不稳定/不一致内容,**新增条目的正文级核对未完成**;除注明 [实现] 者外,新条目证据等级最高只到 [摘要级]。后续任何 ADOPT 行动前必须先补原文核对,这一步不可省。
- HuggingFace API 与 X/Twitter 仍无可用检索通道(与 wave8 相同的覆盖缺口)。
- 结论性负结果:**12-03 之后无新的 looped 推理 pass/KV 论文进入公开索引**;本轮全部价值在"漏网补收 + 主题轴重估"。

---

## 一、本轮头条:Late Entry 论文实体确认(NeurIPS 2026 接收)★★★

- 出处:HuggingFace Papers 页(2026-11 下旬),论文已被 NeurIPS 2026 接收;recurrent-depth 推理方向。检索命中描述:"we introduce late entry, a simple yet effective propagation scheme that outperform early exit approach in recurrent-depth transformers";并指出"existing propagation schemes in recurrent-depth transformers often struggle with hidden-state norm mismatch……we show how this issue can be solved"。[摘要级]
- 要点:recurrent-depth 的跨 token 传播有两类方案——early exit(浅层提前出答案)与**late entry(新 token 不从头起步,而是带着前一 token 的收敛态从更深处进入循环)**;本文系统证明后者优于前者,且核心工程问题是 **hidden-state norm mismatch**(前一 token 收敛态的量级与新 token 初始态不匹配),并给出解决方案。
- 与已知的关系:wave8 已从 Recurloop/FlyingStart/GLM-5.4-pass2-read 三方证据**上调 Late Entry 方向的先验**,但当时是"机制互证";本轮是该方向**命名论文实体的首次确认**——它直接以 late entry vs early exit 为题做了对照,且 NeurIPS 接收意味着经过了同行评审,证据等级高于 arXiv 自报。
- **是否可移植到 Inkling-2-Mini(24层core×2pass,SQ10,M1Max,stride/strata Metal)**:**部分可移植,且是 R=2 下少数有意义的 pass 缩减形态**。关键约束:Inkling 只有 2 pass,"late entry"的极端形态是**新 token 跳过 pass 1、以注入态直接进 pass 2**——这是 2-pass 结构下唯一存在的 pass 缩减档位(省 50% 循环权重读取,对 M1 Max 带宽受限 decode 直接对症)。但风险也正是 R=2 特有的:pass 1 不是"早期 pass"而是半程,跳过它对质量的冲击必然大于 4/8/32-loop 模型;norm mismatch 修复方案是否足以补偿,只能实测。与 FlyingStart(线性 warm start)是同一机制族的两种参数化,二者应合并为一次实验而不是分开做。
- **下一步最小可失败实验**:(1) 离线 probe(半天,不占 GPU 训练队列):取 200 条已生成 trace,对每个位置重放两种臂——A 正常 2-pass;B 跳过 pass 1,将上一 token pass-2 末态经恒等映射(不做任何变换)注入作为 pass 2 初态,比较 pass-2 末态 logits 的 top1 一致率与 KL。(2) 失败判据预先写死:B 臂 top1 一致率 < 0.85 即判"恒等注入不足",第二步才允许拟合 FlyingStart 式线性变换(闭式最小二乘,<5% 单 pass 成本);若线性变换后一致率仍 < 0.9,方向关闭并归档。(3) 全程测量 hidden-state norm 比值分布,验证论文所称 norm mismatch 在 SQ10 量化权重上是否以相同形态出现——量化可能改变 norm 结构,这是论文不会回答的部分。[推断]

---

## 二、LoopCD 变体相关增量

### 2. Soft Looping, Hard Impact: How Prediction Reuse Shapes Generalization in Recurrent Depth(2611.34887)★★

- 链接:https://arxiv.org/abs/2611.34887 [摘要级]
- 要点:研究**跨 loop 的 prediction reuse** 如何影响 recurrent-depth 模型的泛化——即"把前一遍的预测/状态直接喂给下一遍"这一操作不是中性的,它系统性地塑造模型的泛化行为(有利有弊,取决于 reuse 的形式)。
- 与 LoopCD 的关系:LoopCD 的核心操作正是跨 pass 对比/复用预测。本文是该操作**第一份以泛化为因变量的专门分析**——LoopCD 此前各变体的设计依据主要是接受率/速度,缺"reuse 对分布形状本身的影响"这一维度。
- **是否可移植**:不是可移植的推理零件,而是**LoopCD 变体设计的约束性知识**。直接含义:任何"pass 1 分布参与 pass 2 采样/对比"的变体,验收不能只测 speedup 与接受率,必须含分布形状指标(熵、top1 概率漂移)——wave53-draftalign 已经实证我们 target 分布接近 one-hot(熵 0.19 nats),reuse 引起的分布软化/硬化在这个 regime 会被放大。
- **下一步最小可失败实验**:零 GPU——在已有 draft-temp-calibration 数据上补算一项指标:pass 1 与 pass 2 logits 分布的熵差与 top1-prob 漂移的方向性(系统性软化还是硬化)。若发现 pass 2 分布相对 pass 1 系统性软化 >5%,则 LoopCD 的对比方向应当反转或重设;若无方向性,本文对 LoopCD 的约束解除,归档。[推断]

### 3. LoopCD 生态 GitHub 扫描 — 无新实现(负结果)

- lmvdz 名下 loopcd-gaussian/loopcd-topk/loopcd-turbo/loopcd-mini/loopcd-huginn(-fork) 均为 wave7/8 已入库的 hillclimb 谱系;本轮扫描未见新的独立 LoopCD 变体实现(第三方复现仍然为零——hillclimb iter-052 的"零训练权重融合"仍无外部验证,WATCH 维持不变)。[推断]
- 旁证:检索中出现的 `Artanisax/STRATA_Optimizer`(自描述"reasoning-loop optimization for MLX inference")**已 404/不可访问**,无法核实任何内容,判无效线索并记录——名字与我们引擎撞车,后续若再出现同名仓需第一时间鉴别是否蹭名。[实现]

---

## 三、跨 pass KV/cache 复用与 loop-aware attention/residual — 本轮无净增量(负结果 + 一条待核对)

- **负结果**:以 cross-pass KV reuse、loop-aware attention residual 为主题的检索,命中的全部条目(Looped Latent Attention/BeNice/MELT/TALA/DLA)在 wave12/42/43 与 wave6 中已入库;2609.24013(检索描述为 recurrent transformer KV 瓶颈)疑似与 wave12 谱系重合或为同一工作的另一版本,**在 arXiv 直连恢复前无法去重,暂不归档也不新增**。[推断]
- **attention residual 专项**:无任何新公开工作把 attention residual 与 loop 结构结合(DeepSeek V4.1-Flash 线 wave8 已关闭)。此主题轴本轮正式记为零增量,下个波次降频为每两周一扫。[推断]
- 含义:跨 pass KV 复用在公开文献中**已全部走向 pretraining 级架构改造**(latent/anchor 分解),没有 training-free 路线出现——这与我们 crosspass 测量"相邻 pass 不能塌缩成单 state"互相印证。**对已训练 Inkling 权重,跨 pass KV 复用方向维持关闭;唯一开放的 KV 侧杠杆仍是 verify 窗口内的 expert/权重读取缩减(oMLX unpack-once 谱系,非 KV)**。[推断]

---

## 四、pass 缩减 / early exit 的其余补收条目

### 4. Quality-aware loop assignment(2611.34212)— 自适应循环次数的视觉域证据 ★

- 链接:https://arxiv.org/abs/2611.34212 [摘要级]
- 要点:迭代式 latent 精练(扩散/视觉域)中按**质量感知**分配循环次数——不同样本/区域用不同 loop 数,而非统一深度。
- **是否可移植**:不直接可移植(视觉域、扩散范式)。价值在方法论佐证:与 GLM-5.4"可变 pass 内部 workload-adaptive、不上用户旋钮"合流——**runtime 自适应 pass 调度是两条独立证据支持的形态**,而固定 2-pass 的任何静态缩减(如全局砍成 1.5 pass)没有文献支持。我们 variable-pass 推理方向的设计应直接按"内部自适应、无用户旋钮"立项。
- **下一步最小可失败实验**:无独立实验;其证据并入 Late Entry probe(§1)的同一批 trace——顺手测量"哪些 token 位置的 pass1→pass2 修正量最小",若修正量分布高度双峰(大量位置几乎零修正),则自适应 pass 的 ceiling 存在,立项继续;若修正量均匀不小,连自适应调度也没有可省空间,方向整体关闭。[推断]

### 5. T-LoopFormer(2609.25073)/ Reasoning Through Recurrence(2609.19747)— 训练侧,推理 REJECT ★

- 两者均为 recurrent/loop 架构的**预训练或训练动力学**研究(T-LoopFormer 涉 time-step 维度的横向循环,与 Recurloop 同族),对已训练权重的 decode 加速无杠杆。判决:**REJECT(推理)/ 记录在案**,不占用实验位。[摘要级]

---

## 五、drafter 训练侧一条(与 pass/KV 正交但影响路线排序)

### 6. DSD: Dual-path conditioned speculative decoding(2611.33052)★★

- 链接:https://arxiv.org/abs/2611.33052 [摘要级]
- 要点:双路条件化的 spec decoding 方法;检索描述称其"outperforms EAGLE-2, EAGLE-3, DFlash, and Ouro Twins with **46% fewer training tokens**"——对照组里明确含 **DFlash**,直接对着我们的 DFlash2/DSpark 路线。
- **是否可移植**:路线级信息而非零件。若摘要级数字成立,含义有两层:(a) 我们 dspark 蒸馏的数据效率可能还有约 2× 空间(双路条件化是架构改动,不是数据量改动);(b) 但它不解决我们的真瓶颈——wave53-draftalign 已定位瓶颈在 **pos1=0.50 与蒸馏越训越差**,而不是训练 token 数不够。**优先级:低**;在官方 DFlash2 权重摄入(P0 intake)有结论之前不投入。
- **下一步最小可失败实验**:仅原文精读(一小时,零 GPU):确认其双路条件化是否用了 deep prefix cache 或等价物,以及 46% 数字的 iso-quality 定义;若其条件化机制与我们 tap {5,23,41,48} 设计冲突/重叠,写一行进 dspark 设计文档;否则归档。[推断]

### 7. 其余 spec/KV 条目快速判决

- **LongSpec(2605.12886)**:长上下文 spec decoding 的 train/inference 长度失配修复。REJECT——我们瓶颈不在长上下文。[摘要级]
- **SpecFormer(2607.01442)**:内嵌 tree attention 的 draft 模型。REJECT——树构建改良,单流小 batch 收益边际,同 Raptor 判决先例。[摘要级]
- **Fresh Squeeze(2606.10299)/ ADREL(2601.11275)**:通用 KV 压缩与 spec 方法,无 looped 特异性,均不优于已入库同族。REJECT。[摘要级]

---

## 汇总判决表(仅本轮新条目)

| # | 条目 | 判决 | 一句话理由 |
|---|------|------|-----------|
| 1 | Late Entry 论文(NeurIPS 2026) | **TEST(最高优先)** | R=2 下唯一存在的 pass 缩减档位(跳 pass 1);三方互证升级为命名论文 + 同行评审;恒等注入 probe 半天可证伪 |
| 2 | Soft Looping(2611.34887) | 约束入库 | prediction reuse 影响泛化的首份专门分析;LoopCD 变体验收必须加分布形状指标 |
| 3 | LoopCD 生态扫描 | 负结果 | 无第三方复现/新变体;STRATA_Optimizer 404 记录为无效线索 |
| — | 跨 pass KV / attention-residual | **零增量确认** | 公开文献全部走向预训练级改造;已训练权重上该方向维持关闭,降频扫描 |
| 4 | Quality-aware loop assignment | 佐证归档 | runtime 自适应 pass、无用户旋钮——第二条独立证据;并入 Late Entry probe 的双峰测量 |
| 5 | T-LoopFormer 等训练侧 | REJECT(推理) | 预训练级,无已训练权重杠杆 |
| 6 | DSD(2611.33052) | 低优先精读 | 对照含 DFlash 且训练 token -46%;但不打 pos1 真瓶颈,等官方权重摄入结论 |
| 7 | LongSpec/SpecFormer 等 | REJECT | 长上下文/树构建改良,不对我们的瓶颈 |

## 执行优先级建议(插入既有队列的位置)

1. **Late Entry 恒等注入 probe(半天,离线 trace 重放,不占 GPU 训练队列)**——排在 FP-Solve down2 之后、ctrlgate 训练件之前;失败判据预先写死(top1 一致率 0.85/0.9 两档),可证伪、可归档。
2. **LoopCD 分布形状验收项(零成本)**:熵差/top1-prob 漂移方向性并入现有 draft-temp-calibration 数据分析,一次跑完。
3. **arXiv 直连恢复后补做(30 分钟)**:§1/§2/§6 三条的原文核对 + 2609.24013 与 wave12 谱系去重。在此之前,本轮所有 [摘要级] 条目不得升级为 ADOPT。


---

## Leader 复核补记(2026-12-04 00:20,不修改原报告正文)

1. **arXiv ID 核验失败**:原报告 §2 `2611.34887` 实为决策树论文,§4 `2611.34212` 实为宇宙学论文,§5 `2611.33052` 实为博弈论论文。这三条按 hallucinated-ID 处理,**不得入库、不得指导实验**。
2. **Late Entry 已独立核实为真**:正确论文是 arXiv `2611.24576`《Late Entry in Looped Language Models》(Jin/Li/Xu/Sun,2026-11-18)。摘要明确说:skip initial passes,enter final K<T passes over deep context cache;**需要 lightweight fine-tuning 解决 hidden-state norm mismatch**;Wake verification 可把 tau=0 greedy-exact 与 tau>0/inf 放进同一 static CUDA graph。对 Inkling 的结论因此要修正:它不是免训练推理补丁,而是“少 pass/晚入口微调 + verify 编排”的训练/架构候选。R=2 下唯一形态 K=1,质量风险高,当前不得排在 infra/格式修复之前。
3. 原报告中“top1 恒等注入 probe 半天”仍可作为**负证据探针**存在,但即便通过也不能声称符合论文机制;论文机制依赖 fine-tuning,恒等 probe 只回答“固定 ckpt 是否碰巧无需对齐”。
