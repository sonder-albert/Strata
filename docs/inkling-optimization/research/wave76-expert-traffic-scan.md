# wave76 — MoE expert 流量削减与 latentmoe 适配文献扫描

日期:2026-12-07。性质:**纯文献研究,未改代码、未跑 GPU、未动 git**。前置档案(已先读):latentmoe-analysis.md、lorexperts-delta-probe.md、dequant-redundancy-scan.md。
leader course correction 已并入:latentmoe 全线关闭、跨 pass expert 复用两轮实测已死(p01=0.66/p02=0.55/p12=0.61 ≈ 随机基线)、窗口内 distinct 33-36% 已拿满——**这三条按档案封案入账,本报告不重新推荐**。报告重心按修正后范围:Q3 verify-dedup 无训练版、Q4 sub-4bit 量化、Q5 prefetch/pipeline、新增 Q-B(expert 计算层容量本质下的流量机制)、Q-C(W4A8/W4A16 服务侧实证)。
检索纪律:每篇经 arXiv.org 摘要页 ID-标题一手核验;关键数字摘录自 HTML 全文(本机缓存 `/tmp/wave76-scan/`)。**幻觉纪律本轮再次实战验证:输入侧携带的高置信 ID 清单大面积幻影(10+ 个错配,包括 leader 提供的 MiniMesh 编号 2612.04031 实为商品期货论文——正确编号经反向检索确认为 2612.03838),全部经摘要页比对拦截或纠正。LoFormer/CARE 继续禁用。** 一手核验 13 篇采用 + 错配登记若干,上限内。

---

## 判决摘要(verdict first)

**已封案(档案证据,本报告不重开):latentmoe 训练侧 graft 超预算、免训练转换 lorexperts 探针 NO-GO 终局、跨 pass expert 复用两轮实测死亡、verify 窗口内 dedup 已拿满。本报告价值在:(X) sub-4bit 量化出现一条直接命中 looped 架构的新证据链(LoopQuant/RTAQ),其中可移植件是"非均匀精度分配 + 误差跨 pass 递归传播"的机理认知而非具体方法;(Y) prefetch 方向可以永久封案——本轮证据表明它依赖的"未来路由可预测"前提是结构性死路而非工程问题,且即使预测准确,预取在带宽守恒场景也不省字节;(Z) per-pass expert 特化/流量塑形在文献中是真实空白,而所有现存的 expert 流量机制都要么需重训要么需存储层级,Inkling 冻结 checkpoint + UMA 全驻留双约束下,文献没有提供任何可直接执行的新杠杆。**

1. **Q4 sub-4bit:出现第一篇 looped 架构专用 PTQ,外加 2.0bit MoE 的正证据——但两者的可移植件都是"认知"不是"方法"。** LoopQuant(2610.16368)是**首个 looped transformer 专用 PTQ**:确认 looped 架构低比特化的三大失效机理——跨 loop 激活分布漂移、**loop 间敏感度异质且早期 loop 误差递归传播**、局部量化目标与递归任务行为失配;其 W4A4 在 Ouro-2.6B 上超过所有 W4A8 基线、内存 -65.3%、decode 1.7× vs BF16。RTAQ(2611.37751):MoE near-2bit 崩坏主因是**推理不终止**(~2% routed expert 承载 end-of-thinking 决策、标准敏感度度量漏检),termination-aware 非均匀 bit 分配 + GPTQ 式重校准(每 expert <1s 纯 PTQ)在平均 2.0bit 下保 94-98% 全精度表现。**对 Inkling 的翻译:expert 已是原生 NVFP4(实测等效 2-3bit),再 PTQ 是量化噪声上再量化、文献零先例;但两条可移植认知成立——(a) "关键少数 expert/位置保高位、其余极低位"的非均匀分配有独立正证据;(b) LoopQuant 的 early-pass 误差递归传播机理意味着 Inkling 任何 expert 再压缩实验必须按 pass 分别测质量,pass-0 敏感度大概率最高,uniform 评估会漏掉致命伤。**[一手,置信度高]
2. **Q5 prefetch/pipeline:结构性死路,永久封案。** 三条独立证据链:(a) **前提不成立**——MiniMesh(2612.03838,已纠正编号一手核验)实测 prefill top-16 expert 只覆盖 decode dispatches 的 **28.6%±4.5%**(35B-A3B 128-expert 级 MoE,40 prompt),prefill-informed pinning/prefetch 的信息基础在 128-expert 规模上不存在;跨 pass 路由相关性已被本仓库两轮实测否决(档案),层间路由外推因此失去全部已知的预测支点。(b) **预测类 prefetch 本身被证伪**——Bevy(2611.04794)关键负结果:"prefetching can be harmful when there is an expert cache in GPU memory"——cache 越准、预测越不准(自噬),错误预取白白消耗带宽;其替代方案 runahead 调度**完全不预测路由**而是让就绪请求先跑、暴露真实需求再取。(c) **带宽守恒**——Inkling decode 是带宽饱和(实测 ~145GB/s 上限约束),prefetch 不减少总字节只改变读取时序,在守恒约束下时序重排零收益;UMA 全驻留更没有 host-device 层级可供"提前搬运"。**结论:这不是工程实现问题,是"未来路由不可预测(结构)× 带宽不可摊销(物理)"的双重死路。运行时按实际路由流式加载(router-aware streaming)在 Inkling 语境下就是现状本身(megakernel gather),无文献增量。**[一手+推断,置信度高]
3. **Q3 verify 期 dedup 无训练版:文献有、全部不适用,封案维持。** Cacheable-by-Design(2608.18261)§7.1 training-free cache-aware rerouting(top 不在 cache 时 τ 容忍内改投 resident expert)零训练换 ~30% miss 减少 @ +0.8% PPL——前提是**存储层级**(resident vs not 的价差),UMA 无此结构;且它改路由=改输出语义,Inkling 不接受。PuzzleMoE(2511.04805)training-free 元素级 merging 50% 压缩 MMLU 超此前 +16.7pp——前提是 expert 权重元素级相似性(A.6),lorexperts 实测两两余弦 max 0.003-0.012 已先行否决。S2-MoE(2608.15018)reuse-aware gating 需训练,不适用冻结权重。**verify distinct 33-36% 已实测近下限(档案),本方向无任何增量。**[一手+本仓库实测,置信度高]
4. **Q-B(expert 计算层容量本质下的流量机制):文献空白,且空白本身有解释——所有流量塑形机制都需要训练期介入。** 检索覆盖 per-pass/round-aware expert 特化、pass-conditioned routing、expert 子集划分:零命中"利用 looped-MoE 路由重洗现象做推理期流量削减"的工作。最接近的三家反而证明该现象需要**训练期**塑造:DuoMI(2611.33952,跨 round 复用/分化靠互信息正则训练,15 任务 50.08→51.82)、LOOM(2610.01153,per-loop router 训练期分化)、Foil(2609.35751,flatten+untie 纯 pretrain)。**含义:Inkling 冻结 checkpoint 上,"每个 pass 只用 expert 子集"无法实现——router 是共享的且已定型,任何 pass 特化都是重训。这条杠杆面对 Inkling 不是"没人做过"而是"结构上做不了"(不重训前提下)。**[检索阴性+一手,置信度中高]
5. **Q-C(W4A8/W4A16 服务侧实证):无直接命中 MoE 服务侧的 W4A8 证据;间接证据表明 activation 高位不是 decode 带宽瓶颈的解。** LoopQuant 的 W4A4>W4A8 基线(在 looped 上)说明 activation 位宽在 looped 架构有真实质量价值;但 Inkling 热路径审计(dequant-redundancy-scan)已核销:activation 全程 FP32 直通、无精度往返,decode 流量主导项是**权重字节**而非 activation 字节——W4A8/A16 问题对我们不是开放问题而是**已经是最优形态**(权重原生低比特 + activation 高位,正是 W4A32 级)。无需行动。[一手+档案,置信度高]

---

## Q1/Q2(封案复核,仅占位)

- latentmoe:训练侧 graft = pretrain 规模超预算(latentmoe-analysis §4);免训练转换 lorexperts-delta-probe 实测终局(余弦 max 0.003-0.012 近正交、delta r90≈730-750 vs 门槛 64 差 11×、与随机配对零差异)。本轮补强:新核三家 depth-sharing 系(Tying-the-Loop 2606.16825 跨层 tying ~2× 内存无损;MoRE 2609.18176 共享 expert 池+depth embedding;Foil 2609.35751 flatten+untie)**全部纯 pretrain,conversion 检索零命中**——该家族不存在 post-hoc 路径,封案证据链完整。Foil 另登记为未来重训时的架构参照。
- 跨 pass 复用:两轮实测死亡(档案),不重开。本轮文献侧补一条解释性证据:Sparse-Loop(2605.09165,k=2/E=8 玩具)报跨 pass 25-53% disjoint,LOOM 报 shared-router collapse——文献双向矛盾,但 Inkling 实测已落锤(≈随机),矛盾无需裁决。**DuoMI 的训练期塑形证据(双向可调)解释了为什么文献矛盾:跨 pass 重合度是训练产物不是架构常数——Inkling 的值恰好落在随机侧,这就是最终答案。**

## Q4 详录:sub-4bit 证据链

**LoopQuant(2610.16368,2026-10)一手要点:**
- 三大 looped 特有失效机理(§1/Fig.1):(1) 跨 loop 激活分布漂移(动态范围、outlier 幅度/通道随 loop 变);(2) **loop 敏感度异质——早期 loop 量化误差递归传播放大**,uniform 精度浪费预算;(3) 局部量化误差小 ≠ 递归任务行为好(hidden state 移位改变后续 loop 输入分布)。
- 方法三件(CLDC/ILPA/LCTC)均围绕 activation 精度分配与校准,**权重侧仍是 uniform 低位**。
- 数字:Ouro-2.6B W4A4 超所有 W4A8 基线;内存 -65.3%;decode 1.7× vs BF16。
- 对 Inkling 的翻译:权重已 NVFP4 原生,LoopQuant 方法本身不可用(它 PTQ bf16 checkpoint);**可移植的是评估纪律——任何 Inkling 精度干预必须 per-pass 分层测量,early-pass 权重误差的代价非线性放大**。原生 NVFP4 训练实际上已经"消化"了这个问题(量化噪声在训练分布内),这正是二次 PTQ 比原生量化危险得多的原因:二次扰动不在训练分布内,且按 LoopQuant 机理会被递归放大。

**RTAQ(2611.37751,2026-11-27)一手要点:**
- near-2bit MoE 崩坏主因是推理不终止而非知识损失:发出 </think> 的回答准确率接近全精度;GPTQ 高达 47% 的残余错误来自永不闭合的推理轨迹。
- 终止决策由 ~2% routed expert 承载(end-of-thinking 位置一致选中),标准敏感度度量漏检。
- 三阶段全 PTQ(无重训):activation-weighted DP 码本 + 终止感知 knapsack bit 分配 + GPTQ 式重校准(每 expert <1 秒);routed expert 平均 2.0bit 保 94-98% 全精度表现。
- 对 Inkling 的翻译:二次 PTQ 叠加误差无先例(§判决 1);可移植件 = **"关键少数 expert 识别需要激活统计"**——该统计设施(routedump/trace)在跨 pass 复用封案后失去原主用途,若 Q4 方向未来立项,它是前置依赖。收益上限粗估:expert 流 ~1.07GB/token,4bit→2bit 理论省 ~0.5GB/token——**但这是文献中最乐观数字,原生量化再压缩的实际可及值未知,且质量风险非零;对比窗口 dedup/ELR 等零风险项,优先级天然靠后**。

**未精读登记:** BitsMoE(2606.00079,频谱域 cost-aware bit 分配)、MODE(2606.17118,多模态 expert 混合精度)——同族混合精度,若 Q4 立项需补读。

## Q5 详录:prefetch 结构性死路的三条证据链

**链 1(前提不成立):** MiniMesh(2612.03838v2,2026-12-02/03,一手核验——注意 leader 提供的编号 2612.04031 实为商品期货论文,正确编号经 arXiv 反向检索确认):7×M4 Mac mini 集群服务 35B-A3B(4-bit)实测,**prefill top-16 expert 只捕获 decode dispatches 的 28.6%±4.5%/prompt(40 公共 prompt 池化 12.5%)**——且这是 prefill→decode 这种"同一段文本、相邻时间"的最有利场景。Inkling 场景更弱:跨 pass 路由 ≈ 随机(本仓库实测),层间、pass 间、prefill-decode 间全部没有可用的路由连续性。**预测的信息论基础不存在。**

**链 2(预测机制自噬):** Bevy(2611.04794):关键发现"prefetching can be harmful when there is an expert cache"——cache 命中越多,剩余 miss 越难预测(可预测的模式已被 cache 吸收),错误预取浪费带宽与显存;其方案 runahead 调度**放弃预测**,靠并发请求交错暴露真实需求。对 Inkling 的翻译:带宽守恒场景下"错误预取的代价"是直接挤占有效读取的带宽配额——预取错了不是无害是负收益。

**链 3(带宽守恒+无层级):** PSR(2610.34721)/SPICE(2608.21240)/CoMoE(2508.09208)等全部 prefetch 文献的场景定义=模型放不进 GPU、host-device PCIe 搬运主导延迟。Inkling UMA 9.75GB 全驻留 DRAM:没有"搬运"只有"读取",每次读取都付全额带宽,提前读不省钱。decode 带宽饱和下时序重排零增益(带宽是守恒量不是延迟管线)。**PSR 自己的一阶教训也印证前提脆弱:它让路由条件化于"逻辑 cache"恰恰因为物理预取时序不可控——文献自己都在逃离预测范式。**

**残余合法形态:** megakernel 内 gather 流水(按已确定的 top-8 流式读,计算与读取重叠)——这是现状(ink_moe_plan),无文献增量,无需动作。

## Q-B 详录:流量塑形文献空白的原因分析

检索词:per-pass expert subset、round-aware expert specialization、pass-conditioned routing、loop-aware expert allocation、expert subset partition looped。命中零。**解释:表示不变+路由重洗(KV cosine 0.94-0.96 与路由随机并存,档案实测)意味着 expert 分化是训练涌现的计算分工,推理期没有任何"免费"的 pass 身份信息可供利用——router 输入里不包含 pass 索引,pass 特化只能来自训练期注入(Foil 的 untie、LOOM 的 per-loop router、DuoMI 的正则全是这个逻辑)。Inkling 冻结 checkpoint 的 router 不感知 pass,因此 per-pass 流量削减在结构上 = 重训,出局。** 这是本轮最重要的阴性结论:expert 流量方向在冻结权重约束下,除 ELR 式首 loop 复用(已知未实装)外,**文献不存在任何未试过的机制**。

## 行动映射

| # | 动作 | 依据 |
|---|---|---|
| 1 | **latentmoe 适配正式结案归档**:latentmoe-analysis.md 增补三家 depth-sharing pretrain 系引用(Tying/MoRE/Foil)作"conversion 无先例"补强;不再投入 | Q1 复核 |
| 2 | **expert prefetch/offload/prediction 方向永久封案**,写入 SKILL.md 不做清单:预测前提不存在(MiniMesh 28.6% + 跨 pass 随机)、机制自噬(Bevy)、带宽守恒(UMA)三重死刑 | Q5 三链证据 |
| 3 | verify dedup/rerouting/merging 维持封案,不做清单追加 PuzzleMoE(lorexperts 正交性先行否决)与 cache-aware rerouting(UMA 无层级) | Q3 |
| 4 | **Q4 登记为唯一存活的文献级候选方向**(低优先级):"非均匀 bit 分配再压缩探针"——立项前置条件:(a) routedump/激活统计设施落地(RTAQ 式关键 expert 识别依赖它);(b) 评估协议必须 per-pass 分层(LoopQuant 机理);(c) 先做单层单 expert 的 NVFP4→2bit 叠加误差探针(离线 numpy,半天)再谈系统投入。不排期,等 ELR/引擎侧零风险项做完 | Q4 |
| 5 | Q-B 阴性结论写入研究地图:"冻结权重下 expert 流量塑形 = 文献空白且结构不可行",防止未来重扫 | Q-B |
| 6 | 幻觉纪律:登记 leader 渠道 ID 也需核验(2612.04031→2612.03838 实例);MiniMesh 正确条目入证据表 | 检索记录 |

## 检索记录与空白声明(备查)

- arXiv 摘要页一手核验采用 13 篇:2605.09165 Sparse-Loop、2606.16825 Tying-the-Loop、2609.18176 MoRE、2609.35751 Foil、2610.01153 LOOM、2611.33952 DuoMI、2608.15018 S2-MoE、2608.18261 Cacheable-by-Design、2511.04805 PuzzleMoE、2611.37751 RTAQ、2610.16368 LoopQuant、2612.03838 MiniMesh、2611.04794 Bevy(+2608.21240 SPICE、2610.34721 PSR、2611.31094 LoopRes 摘要级)。HTML 全文精读 8 篇。
- 错配/幻影登记(部分):2612.04031(实为商品期货——leader 渠道 MiniMesh 编号错误,正确 2612.03838)、2607.03630/2607.17285/2607.28085/2608.13316/2611.25959/2610.14524/2610.14991/2606.26149/2609.20401/2608.19563/2603.14525/2602.04989/2502.10287/2604.12476/2605.11379/2605.10796(会话缓存幻影,全部摘要页拦截)。
- 空白声明:(a) BitsMoE/MODE 未精读(Q4 立项时补);(b) 原生 NVFP4 上二次 PTQ 文献零先例(预期内);(c) W4A8 MoE 服务侧直接实证未命中(Q-C 判决依据的是间接证据+本仓库热路径审计,证据强度中等);(d) StickyMoE 未直接核验(对冻结 Inkling 无操作含义)。

## 附:一手核验清单(关键条目)

| arXiv | 核验内容 | 状态 |
|---|---|---|
| 2610.16368 LoopQuant | 三大 looped 失效机理;W4A4>W4A8 基线;-65.3% 内存;1.7× decode | ✅ 一手全文 |
| 2611.37751 RTAQ | ~2% 终止 expert;2.0bit 保 94-98%;PTQ 无重训 | ✅ 摘要+全文扫 |
| 2612.03838 MiniMesh | prefill top-16 仅覆盖 decode dispatches 28.6%±4.5%;编号纠正记录 | ✅ 一手摘要+全文 |
| 2611.04794 Bevy | "prefetching can be harmful when there is an expert cache";runahead 不预测 | ✅ 一手摘要+全文 |
| 2610.34721 PSR / 2608.21240 SPICE | 逻辑 cache 条件化路由;低秩 surrogate 投机——均 offload 场景 | ✅ 一手摘要 |
| 2611.33952 DuoMI | 跨 round 复用为训练期塑形产物;50.08→51.82 | ✅ 一手全文 |
| 2610.01153 LOOM / 2605.09165 Sparse-Loop | collapse vs divergence 双向证据(解释性,不改档案判决) | ✅ 一手全文 |
| 2606.16825 / 2609.18176 / 2609.35751 | Tying/MoRE/Foil 全部纯 pretrain,conversion 零命中 | ✅ 摘要+全文扫 |
| 2608.18261 Cacheable / 2511.04805 PuzzleMoE / 2608.15018 S2-MoE | rerouting 需层级;merging 需元素相似;gating 需训练 | ✅ 一手全文 |
