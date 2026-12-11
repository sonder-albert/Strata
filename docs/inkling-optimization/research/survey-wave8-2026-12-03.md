# 文献扫荡 Wave 8 — 2026-11-29 ~ 12-03 增量收官
检索日期:2026-12-03。数据源:arXiv API + cs.CL/cs.LG `/new` 全量列表(12-03 当天 150+398 篇逐题扫描)、GitHub API 一手 commit/PR、GLM-5.4 技术报告、社区独立调研。
与既有波次关系:wave6/7/36-46 已覆盖 11-24~12-02 的几乎全部论文与生态(LoopAhead/LoopFill/LoopD/RIVET/Speculative-Loop/ReFit/Cadence/DLA/TALA/Altum/MoTA/DuoMI/Shallow-Training、nanoattention v0.3.4-0.3.6.1、nib v0.5.1、hillclimb iter-000~049、llama.cpp #32694/#32695 等),本轮**只收录增量**:12-02 晚~12-03 新出条目 + 此前漏网/错判修订 + 用户指定专项(Muon/Sparrow、GLM-5.4 报告细节、DeepSeek V4.1-Flash)。重复方向只写增量,不重复全案。

边界声明:HuggingFace API 本次不可达(网络层超时,GitHub/arXiv 均正常),HF 新量化/GGUF 转换目录未扫;X/Twitter 无可访问检索通道。两处为已知覆盖缺口。

---

## 一、本轮头条:oMLX 12-03 单日三个 perf 合并(均 bit-exact 验证)

oMLX(jundot/omlx,24k★)在 12-03 当天连续合并三个 decode hot-path perf PR,且全部带 bit-exact parity 测试。这是本轮对我们最直接可用的工程增量。[代码+作者声称]

### 1. PR #5836/5838/5837 — verify gather 直接吃 2-bit/3-bit 权重,不再先解量化 ★★★(本轮最佳)
- 链接:https://github.com/jundot/omlx/pull/5838 (merge 2026-12-03)
- 发现:MoE verify gather 的 Metal kernel 直接以 2/3-bit packed 权重为输入做 gather+matmul,expert 权重每行只解包一次服务所有 verify rows;此前 gate 在 3-bit 截断导致 2-bit 模型回落到 stock gather_qmm(先解量化后算),本次把门打开。验证:bits 2/3/4/5/6/8 全参数化 bit-exact,400 次交替计时对比。
- 判决:**GO(抄机制)**。与 wave38 已入库的 `m1_verify_qmv.py`(M=2..4 unpack-once)是同一原理在 MoE expert 维度的扩展——**合并到一起就是我们 verify row 成本模型的完整形态:attention trunk、unembed、expert gather 三处都该 unpack-once-per-weight-tile 而不是 per-row**。对 M1 Max(g13)带宽受限 verify 是直接对症。交互:**确认并强化** wave38 ADOPT 条目,补充了 expert 维度的实现先例。

### 2. PR #5845 — fused sampler + 复用 log-density 进 MTP 验收;DFlash2 predraft 的 target hidden states 存 4-bit ★★
- 链接:https://github.com/jundot/omlx/pull/5845 (merge 2026-12-03)
- 发现:(a) top-k/top-p/min-p 过滤+采样+log-density 单 kernel,且 MTP acceptance 复用该 density,省掉 full-vocab logsumexp 与 Python 端 sort/cumsum;(b) batched DFlash2 predraft,保留的 target hidden states 以 **4-bit** 存储。
- 判决:**GO(两个零件)**。(a) 我们 draft/verify 循环里 Python 端采样与 acceptance 各算一遍 logsumexp 的重复开销可以直接消掉;(b) hidden state 4-bit 存储对我们 dspark 蒸馏管线同样适用(带宽减半、对 acceptance 无损——他们敢于默认开启说明实测过)。交互:确认 single-sync pipelining(wave46b)之外的第二块同步消除零件。

### 3. PR #5874 — DFlash2 config 缺 num_target_layers 时静默退化为无投机(反面教材)★★
- 链接:https://github.com/jundot/omlx/pull/5874 (fixes #5413, merge 2026-12-03)
- 发现:**incoai 官方 DFlash2 checkpoint 的 config 只有 `dflash_config.target_layer_ids` 没有 `num_target_layers`**;DFlash2Config(v2)不像 v1 那样自动推导,校验直接失败,engine 记一条 warning 然后**以完全无投机的方式继续服务**——用户感知不到。
- 判决:**GO(写入我们 loader 检查表)**。修法一行:`num_target_layers = max(target_layer_ids)+1` 缺失时自动补齐(与 Inkling 2 loader 的 inline 处理一致)。交互:与 wave46b"官方 DFlash2 权重 direct-load"评估直接相关——这是 direct-load 路上的第一个已知坑,且是静默失败型。教训同 wave7 的 d2_gate race:**speculative 系统的故障模式大量是"静默退化到无加速"而非报错**,cb-server-v2 设计里 drafter 加载失败必须 hard fail 或 metrics 显式可见。[代码]

---

## 二、12-02 晚 ~ 12-03 新出/漏网论文

### 4. Local Affine Quantization for KV Caches(2612.03029)— 为 LoopDelta-TQ 归档补上了机制级解释 ★★
- 链接:https://arxiv.org/abs/2612.03029 (12-02,2 作者独立研究)
- 发现:4-bit KV 量化在某些模型灾难性失败的机制定位:**persistent channel offsets 消耗共享量化范围**——固定 offset 在精确 softmax 下会抵消,但量化舍入把它变成位置变化的误差;两个 biased 架构中 rotated key-projection bias 占第一层 key energy 的几乎全部。量化前减除 bias、之后还原即可修复严重退化;2-bit 时 token-grouping 优于 channel-grouping。另有关键警示:**局部重构误差和 attention divergence 改善时,prediction loss 反而可能变差**(移位坐标归因实验)。
- 判决:**ARCHIVE(佐证归档)+ 参考**。对我们是双重确认:(a) 我们 LoopDelta-TQ 归档原因"V 通道 attention 误差 5 倍于 fp8"与本文机制(channel offset → 舍入误差位置化)同族——归档判决被独立论文的机制分析加强,无需翻案;(b) 其修复手段(减 bias)针对的是直接量化,**不适用于 delta-of-anchor 编码**(delta 编码的误差结构不同),所以 LoopDelta-TQ 维持归档、不 reopen。真正的增量价值在方法论:"局部误差指标改善 ≠ 预测质量改善"这条警示应写进我们 fp8/4-bit KV 任何未来实验的验收标准——必须以 end-to-end 任务/困惑度为准,不接受局部 reconstruction 指标。[论文]

### 5. Recurloop Transformer(2612.03907)— 横向 cross-token loop 首次与纵向 loop 统一,但需预训练 ★
- 链接:https://arxiv.org/abs/2612.03907 (12-03 当天,北大系作者群,113M-1.3B 全面对照)
- 发现:沿两个正交维度复用共享权重——纵向(层循环)+ **横向(每个 token 的最终态传给下一个 token 作为初态)**;naive 单流组合有"token identity vs carried history"表示冲突,解法是 gated RMS-rescaled feedback + 双流复用 + 周期性多 pass 调度。1.3B 上超过 Qwen3.5-2B-Base 的十任务均值;推理侧 Full-prefix decoding + Parallel KV caching 对齐训练,保留单 pass decode 速度的 87-93% 同时 +7.6 分。
- 判决:**REJECT(推理)/ 记录在案(训练)**。需从零预训练,对已训练权重无杠杆。两点增量信息:(a) "横向传递 final state"与我们待开采的 **Late Entry**(新 token 跳过早期 pass)是同一问题的两种回答——Late Entry 省计算靠跳过,Recurloop 靠 warm start 注入历史,两者的机制核心都是"前一个 token 的收敛态对下一个 token 有价值",与 FlyingStart(wave6 #5)三点互证,**Late Entry 方向的先验信心应上调**;(b) 推理侧的 Parallel KV caching(横向 loop 的 KV 结构)是 looped 推理系统设计的又一个上游参照。[论文]

### 6. cs.CL/cs.LG 12-03 `/new` 全量扫描 — 无其他 looped 推理新论文(负结果)
- 方法:12-03 当天 cs.CL 150 篇、cs.LG 398 篇逐标题扫描 + 关键词复核(loop/recurr/speculat/draft/verify/KV/expert/depth)。
- 命中但已入库:LoopD、DLA、Cadence、Far-Not-Just-Long(wave6)。命中但无关:LinearSpec(VLM 长上下文)、ReAgent(closed-loop agent,非 looped 架构)、KV eviction 综述等。
- 判决:负结果确认——**looped 推理论文潮在 12-02 达到峰值后暂缓,本轮波次已收官**。arxiv listing 扫描方法本身比 API 关键词检索更可靠(后者漏了 MoTA 这类不自称 speculative 的),后续 wave 沿用 `/new` 全量扫。[推断]

---

## 三、GLM-5.4 技术报告细读 — ctrlgate 参数化的官方答案 ★★★(训练侧本轮最重要)

- 链接:技术报告 https://huggingface.co/zai-org/GLM-5.4/resolve/main/GLM-5.4.pdf ;架构引用自 raschka.com/llm-architecture-gallery/models/glm-5-4/(11-28 独立调研,非官方营销)
- 新增细节(glm54-loop-architecture.md 的"未验证项"本轮补齐):
  1. **per-pass gate 的确切参数化**:`g(x) = sigmoid(W(RMSNorm(x)) + b)`,per-token、向量维、可学习 bias;pass 1 初始化偏正向(更新更激进),pass 2 偏保守。报告原话:pass 2 的 gate 值在训练中下降,**部分层接近零 — pass 2 几乎不重写 residual stream,主要贡献是读**。[论文/官方报告]
  2. **可变 pass 官方确认存在但不上用户旋钮**:"variable loop counts are not exposed as a user-facing control. Z.ai states that loop scheduling is handled internally and depends on workload"(11-28 独立调研转述)。
  3. **优化器分工**:主权重 Muon、embedding 用 Adam(W),"Engram" 单独 3e-3 lr——**旗舰 looped 模型的训练配方明确按模块分优化器/分 lr**。
  4. MLA 结构细节:QK-rope 维度 64 小于 MQA 头维 128;KV cache 只存 latent 不存 K(vLLM 确认);q_norm/k_norm。DSA top-2048,indexer 4 层跑一次、后续 3 层复用(IndexShare)。
- 判决:**GO(直接对齐 ctrlgate 训练件)**。三条交互:
  - **确认**:ctrlgate 零初始化 per-pass bias 设计方向正确,且 GLM-5.4 给出完整参数化先例(RMSNorm→Linear→sigmoid+bias);其"pass 2 gate 值趋零"的实证意味着**旗舰模型自己学出了"第二遍主要读不写"**——与我们 pass 间 hidden state 几乎正交(floodgates-analysis 门 A)、pass-0 logits 与答案零相关(LoopSkim)的测量合流:第二 pass 的功能定位本来就是 refine-read 而非 rewrite。
  - **替代性信息**:我们 ctrlgate/engram 训练件的优化器选择应复核——Muon for main + Adam(W) for embedding/控制面、控制面单独 lr(3e-3 量级)是旗舰验证过的分工,不要一刀切 Muon。
  - **命名冲突警示**:GLM 的 "Engram" 是 loop-control 模块族名称,**与我们项目内 engram 训练件同名不同物**——后续文档引用必须消歧。
  - LoopCD 封判决再确认:官方可变 pass 是**内部 workload-adaptive** 而非用户旋钮,证明固定 3-pass 无旋钮确是死路;可变 pass 推理(待开采方向)的正确形态是 runtime 自适应调度。

---

## 四、Muon/优化器新证据(用户专项)

### 7. Muon Makes the First MoE Layer Harder to Balance(2610.37914)— 波及 engram/latentmoe 训练 ★★
- 链接:https://arxiv.org/abs/2610.37914 (10-27 首版,v2 11-10;此前波次漏网,本轮因用户专项补入)
- 发现:55M/108M 激活参数 MoE 实测:**Muon 使第一层 MoE 的 routing-bias span 在每个种子上增长(约翻倍),其余层几乎不变**——且无论 router 本身用哪个优化器,是网络其余部分的 Muon 更新造成的。机制:warmup 后第一层 router 输入共享一个方向,最忙 expert 达公平份额的 4-7 倍。修复:router 输入减 batch mean 可消除过载且 loss 几乎不变;Muon lr 减半在小模型上去掉大部分 span 增长且略改善 loss。**router 挪去 AdamW 反而更差 — 该尺度下 router 应留在 Muon**。
- 判决:**TEST(训练件检查表)**。交互:**潜在冲突预警**——我们 latentmoe/engram 训练含 routing 结构且默认 Muon;DuoMI(wave36/40,已确认进训练候选)的正则目标恰是专家均衡,若不处理 Muon 的一阶效应(第一层过载),DuoMI 在与优化器对抗。行动:训练 payload 加一项零成本监控——每层 routing-bias span 曲线;若第一层 span 异常增长,先试 batch-mean 减除(几乎免费)。[论文]

### 8. The Best Optimizer Depends on Batch Size(2610.08975)— Muon 超参不可跨 batch 迁移 ★
- 链接:https://arxiv.org/abs/2610.08975 (10-06,v2 10-12;同因专项补入)
- 发现:Muon 不存在跨训练设置一致有效的 batch-size scaling rule;最优优化器随 batch size 变化(即使充分调参);方向依赖的曲率-噪声比决定从平方根到线性的过渡。batch 增大 16× 时,只对最尖锐 0.001% 方向保留小 batch 更新可消除 59.5% loss gap。
- 判决:**REJECT(不行动)/ 记录在案**。对我们是约束性知识:ctrlgate/engram 的小 batch 微调与任何大 batch 实验之间**超参不可搬运**,换 batch size 必须重调 lr——写进训练协议即可,无需实验。[论文]

### 9. Sparrow — 本轮无新证据(负结果)
- 时间窗内 arXiv/GitHub 无 Sparrow 优化器(loop-aware lr 调度系)的新版本、新复现或新对照。维持既有判决。[推断]

---

## 五、生态跟进(增量)

### 10. hillclimb iter-050~053 — 转向垂直域 + "零训练代数合成"正交控制权重 ★
- 链接:https://github.com/lmvdz/inkling-loopcd-hillclimb (history.json,iter-053 @ 2026-12-03)
- 发现:wave7 入库后四天内三次迭代,方向明显转向 smart-contract 安全垂直域(H100/L4 上 RSIL sidecar)。有一个方法论增量值得注意:**iter-052 的 Omni-11D-v2 是"零训练合成"——Norm-Budgeted Spherical Gram-Schmidt Cayley-Lie SO(d) 融合多个已训 sidecar 权重,无需额外训练即合并出全能型 loop-control 权重**,自报 Python coding 83.33%(20/24)创新高;iter-053 又在其上做 closed-loop CEGIS 自改进。注意证据等级:全部数字为单作者自述的 write-once JSON,无第三方复现,且任务集窄(24 题套件)。[作者声称]
- 判决:**WATCH(方法论)/ REJECT(数字)**。交互:**替代路径提示**——我们 ctrlgate 路线默认"控制面必须训练"; hillclimb 的实验暗示正交化控制变换的合成/融合可以纯代数完成(正交约束在 FP64 下可机器验证,max orth err 2.7e-14)。即使数字打折,"sidecar 权重融合不需要再训一轮"这一点若成立,对多任务 ctrlgate 的组合是直接降本。判 WATCH 而非 ADOPT:先等第三方复现或我们自己在 ctrlgate 权重上做半天融合实验。

### 11. llama.cpp #32695 open-looped-arch 一周无进展;#32694 已 merged 的增量确认 ★
- 链接:https://github.com/ggml-org/llama.cpp/pull/32695 (updated 12-01,仍 open);#32694 已 11-20 merged。
- 判决:**WATCH 维持**。上游窗口期判断不变:#32694 合入的是 Mini 特化,#32695(通用 looped 架构)一周未动——fork 差异化窗口仍在,但**我们 PR 切入点决策(wave7 行动项 3)不应再等上游**,因为上游自己也在观望。[代码]

### 12. 生态负结果清单(本轮关闭项)
- **Squidling**:12-03 新 commit 全是 vision tower/optical-circuit/Modality Bus——作者已转向视觉方向,LoopDelta-TQ 谱系与我们归档判决一致地无后续。ARCHIVE 维持。[代码]
- **nanoattention**:v0.3.6.1 后无新 commit(12-02 后静默),语言 decode 无新加速;关闭维持。[代码]
- **TensorFold**:主仓 12-01 后无 Inkling 相关新 commit(EXL3 PR 线 wave42/45 已收官);无增量。[代码]
- **DeepSeek V4.1-Flash**:技术报告细读确认——DSA/MLA 均为 serving 吞吐向设计,**无任何 looped/pass 结构内容**;其 router load-balance 创新与 batch 推理绑定,对单流 decode 无可移植物。attention residual 与 loop 配合:**无新细节**。REJECT,关闭此线除非 v2 报告。[论文]
- **Qwen3.5 loop**:时间窗内无官方 loop 化工作;oMLX 的 Qwen3.5 GDN verify megakernel(#5845)是 gen≥17(M5+)专用,对 M1 Max 不可移植,且 GDN 非 looped 结构。REJECT。[代码]

---

## 汇总判决表(仅本轮新条目)

| # | 条目 | 判决 | 一句话理由 |
|---|------|------|-----------|
| 1 | oMLX verify gather 2/3-bit | **GO** | unpack-once 原理补齐 expert 维度,verify row 三处成本模型完整化,M1 Max 直接对症 |
| 2 | oMLX fused sampler + hidden 4-bit | GO | logsumexp 重复消除 + predraft hidden 4-bit,两个零件均可直接抄 |
| 3 | oMLX DFlash2 config 静默退化 | GO(防御) | direct-load 官方 DFlash2 的第一个已知坑,静默失败型故障必须 hard fail |
| 3b | GLM-5.4 gate 参数化+优化器分工 | **GO** | ctrlgate 参数化官方先例 + per-module 优化器分工;pass2-gate→0 实证与我们三点测量合流 |
| 4 | LAQ KV 量化(2612.03029) | ARCHIVE 佐证 | channel-offset 机制确认 LoopDelta-TQ 归档正确;方法论警示入库:局部误差≠预测质量 |
| 5 | Recurloop(2612.03907) | REJECT(推理)/记录 | 横向 warm-start 与 Late Entry/FlyingStart 三点互证,Late Entry 先验上调 |
| 7 | Muon 第一层 MoE 失衡 | **TEST** | latentmoe/engram 训练加 routing-bias span 监控,batch-mean 减除为首选修复 |
| 8 | 优化器 batch 依赖 | 记录 | 换 batch size 必须重调 lr,写入训练协议 |
| 10 | hillclimb 零训练权重融合 | WATCH | 正交控制变换可代数合成若成立,多任务 ctrlgate 组合降本;证据等级不足先观察 |
| 11 | llama.cpp #32695 停滞 | WATCH | 上游窗口仍在,但 PR 切入点不再等上游 |
| 12 | DeepSeek V4.1-Flash loop | REJECT 关闭 | 无任何 loop 内容,router 创新绑定 batch serving |

## 执行优先级建议(与既有队列的关系)
1. **新增本周项:oMLX 三个 PR 的移植评估**(半天)。verify gather unpack-once、fused sampler/density 复用、DFlash2 config 规范化——全是小颗粒、独立、bit-exact 可验证的零件,不占 GPU 队列,直接进 cb-server-v2 零件清单。
2. **训练协议两项更新(零成本)**:routing-bias span 监控进 latentmoe/engram payload;"换 batch 必重调 lr"写入训练 SOP;GLM-5.4 的 per-module 优化器分工对照我们 Muon/Adam 现状复核一次。
3. **Late Entry 优先级上调半档**:Recurloop/FlyingStart/GLM-5.4-pass2-read 三方证据合流,"新 token 的早期 pass 可省"方向的先验信心增强;排在 FP-Solve down2 之后做 probe 设计。
4. **维持不动**:LoopDelta-TQ 归档(LAQ 佐证加强)、LoopCD 封存(GLM 官方确认内部自适应才是正解)、cb-server-v2 第一优先级不变。
5. hillclimb 权重融合观察项:若下周仍无第三方复现,降级为纯记录;若在 ctrlgate 上有半天空闲,可做一次代数融合 probe 提前结案。

## 覆盖缺口(诚实声明)
- HuggingFace API 本轮不可达:Inkling-2-Mini 新 GGUF/量化/微调 artifact 未扫(11-29~12-03 窗口)。下一 wave 补扫,或网络恢复后单独补一次。
- X/Twitter 无检索通道,社区讨论动态仅靠 GitHub commit 与 awesome-inkling(11-22 后未更新)间接覆盖。
