# wave93 三篇+重名消歧:CopyLoop / FlyingStart / DAS / LoopAhead×2(2026-12-07 20:15)

arXiv recurrent-depth×speculative 交叉查询命中,一手摘要页核验。重要消歧:**存在两篇同名 LoopAhead**——
- 2610.21594(Liu Zixuan 等,2026-10-15,v2):lookahead drafter(LAD)+ deep-loop feedback 去劣分支。
- 2611.40037(Ma Ziyang 等,2026-11-29):online draft automaton + block wavefront(wave92 已判决的那篇)。
引用时必须带 arXiv ID,否则歧义。

## 1. CopyLoop(2610.38822)— ADOPT 为直接证据,立即改写 copy-prop 路线先验

**论文声明**:training-free,**从重复上下文提案多 token 后缀(context-copy proposals)+ 浅层 loop
初筛过滤错误分支 + continuous recurrent scheduling**(新块与深层 verify 流水线重叠)。Ouro 系
6 checkpoint 实测。这正是 strata INK_COPY_PROP 的学术独立同源:copy 提案 + 浅层验证组合。

**判决意义**:
1. copy-prop 机制获得独立学术验证(非本仓独创幻觉);其 paper 的"浅层 screening"对应本引擎
   copy 提案过 verify pass 的自然形态。
2. **continuous recurrent scheduling 是 CopyLoop 论文的核心加速器**——新块并发推进,
   这恰好是本仓 copy-prop 与 parallel-4 merged-verify 饱和互斥(86 腿实测 copy_paths=0)的反面:
   CopyLoop 的调度器刻意保留 copy 窗口。若 draft 阶段采纳其调度形态,copy-prop 收益域可能
   从"仅 batch-1"扩展到连续批处理——93 腿(单槽速度)落地后重估。
3. 注意适用边界:copy 提案价值密度随输入重复度变化,真实流量实测 26% 请求有 live 提案
   (86 组 note),重复序列 44%——非均匀收益,发布叙述必须带分布限定。

## 2. FlyingStart(2611.34492)— REJECT for Inkling(前提不适用),机理入 skill

**论文声明**:recurrent-depth 模型每 token 迭代至 hidden 收敛;token 的不动点可由上一 token
停机状态经**闭式拟合的线性坐标变换**预测(warm start),成本 <5% 单 loop,迭代与停机判据不变,
Huginn-0125 上省 14-19% loop 且精度不降。
**判决:REJECT**——前提是 fixed-point/收敛式 recurrence(Huginn 类);Inkling 是 fixed-3-pass
无收敛判据无停机规则,不存在"省 loop"的杠杆,线性 warm start 无可作用对象。
**但机理入 skill**:跨 token 的 hidden 轨迹可线性预测这一事实,与 SpecZip hidden 压缩方向
互证——pass 内 hidden 演化存在低维结构;若未来自训带收敛判据的 ckpt(CED-Loop 三件套方向),
FlyingStart 是第一个可嫁接的推理期加速件。MONITOR 触发:自训 ckpt 立项时重开。

## 3. DAS / Shallow Queries Mature Values(2609.34538)— ADAPT,verify 窗口工程直接受益

**论文声明**:**Q/K 比 V 更早收敛到最终深度表征**;浅层 query 检索深层(成熟)value 显著改善
草稿预测;DAS 解耦起草计算深度与所读 prefix 表征深度,Mature-V 原语无额外 recurrent 计算。
**判决意义**:这是 verify 窗口内深度异步读取的第一篇机理证据,直接回答本仓 wave 系
"verify pass 的 KV 该读哪一层/哪一遍"的设计问题。**DSpark++ 免训练增益路线新增候选原语:
浅层起草时用深层已验证 prefix 的 V(顺带复用深层 KV cache,零额外计算)**。
Inkling 3-pass 结构下 pass3 的 V 对 pass1 起草可见——若 tap 管线能暴露该通路,
属于纯推理工程、无需训练。进 draft 阶段设计文档;当前不动 GPU(排队纪律)。
与 Floodgates"复用深层 KV"声明互证,方向收敛。
