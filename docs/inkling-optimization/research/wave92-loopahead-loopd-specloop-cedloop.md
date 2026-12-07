# wave92 四篇判决:LoopAhead / Speculative Loop / LoopD / CED-Loop(2026-12-07 20:00)

arXiv listing 扫描命中,全部一手摘要页核验(ID/标题/摘要一致)。扫描窗口 2611.39xxx-2612.07xxx。

## 1. LoopAhead(2611.40037)— ADAPT(draft 阶段输入),调度器设计立即入 skill

**论文声明**:training-free 自投机框架,early bonus logits 续长草稿 + 在线 draft automaton
(首阶段 top-k 预测在最终 verify 完成前就喂入紧凑 draft tree)+ shallow verification 的
block wavefront 流水线(drafting 与 verification 重叠)。6 模型 5 bench greedy 3.75-7.97× vs SGLang。
代码 github.com/whucs21Mzy/loopahead 存在(HTTP 200,内容未核)。

**Inkling 映射(本地推断,未实测)**:fixed 3-pass 的深度轴只有 Huginn(4-32)的零头,
wavefront 跨 loop 流水线空间小;但**draft automaton + top-k 早期 logits 喂 draft tree**
与 pass 数无关,直接适用于 DSpark/DFlash2 对齐阶段的调度器设计。training-free 属性
符合"draft 对齐最后 + 优先免训练增益(DSpark++)"的既定排序。
判决:ADAPT——draft 阶段开工时第一个对照设计;现在只做调度器机理入库,不开 GPU 实验。
风险注:3.75-7.97× 是相对 SGLang autoregressive 基线,非相对已有投机管线;对比口径弱,
真实增量需对 DSpark 现状 A/B 才有意义(禁止外推)。

## 2. Speculative Loop(2612.00989)— ADOPT(证据输入),直接改变 draft 阶段 A/B 先验

**论文声明**:native 自投机(少 loop 起草、全深度 verify)在 Huginn/Parcae/Ouro 三 checkpoint
vLLM 实测 1.85/1.93/1.83×;**但训练过的 EAGLE-1 drafter 在 depth-8 比 native drafting 更快,
尽管 native 保留更长 prefix 且不需额外参数/训练**。

**判决意义**:这是"draft 阶段复训 DFlash2 vs 免训练自投机(Floodgates 式)"A/B 的最直接外部证据——
**cost per committed token 上训练型 drafter 即使接受长度更短也可能赢**(与 Lan 判据 ū(n)<r(n) 同向)。
draft 阶段先验更新:DFlash2 复训/蒸馏路线的胜率上调,Floodgates 式纯 native 路线需要
在自己的成本表上重新证明,不能凭"免训练"默认优先。
注意口径:目标深度 4-32 的模型,Inkling 3-pass 的 native 起草成本占比更高(单 pass=33%/步),
native 路线在 Inkling 上只会比在 Huginn 上更差——方向性外推成立但幅度不得引用。

## 3. LoopD(2612.03418)— MONITOR(draft 阶段候选技术),需轻量训练

**论文声明**:浅层 loop 加 LoRA 作 diffusion drafter 并行起草整块 tokens;token-tree 调度器
把起草嵌入深层推进的同一 forward step,early-exit 预测作 fallback 分支,拒绝的草稿不浪费。
**映射**:Floodgates 的并行多块起草 + LoopAhead 的调度重叠 + fallback 保底的合体;
需要 LoRA 训练(违反纯免训练,但在 draft 阶段本就计划复训)。MONITOR——draft 阶段技术选型时
与 DFlash2 复训/Floodgates 三方对比,现在不动。触发条件:LoopAhead 免训练路线实测不足时。

## 4. CED-Loop(2612.07005)— REJECT(retrofit)/ adopt(训练方向设计输入)

**论文声明**:CED(因果编码器-解码器)减半 prefill 计算,looping 压缩 decode 权重驻留 r 倍,
两者正交互补;CED-Loop 合并独立 decoder 层为少量物理块原地执行 r 次,配 per-step
normalization/residual scaler/共享 loop embedding 防迭代坍塌,单 global KV projection。
**映射**:from-scratch 预训练架构,对已训练 Inkling ckpt 零可移植(同 TALA 判决族)。
但它是"用户 yoco 式 prefill 重构 + loop 结合"方向的第一篇直接学术背书——
**CED(yoco 类)× looping 正交互补**的论点进训练方向远期规划文档,与 TALA/LoopRes 并列。
防坍塌三件套(per-step norm/residual scaler/loop embedding)是 Inkling fixed-pass ckpt 没有的
训练期构件,解释了为什么 post-hoc pass 削减必死(decode pass 削减 TERMINAL-DEATH 判决的机理补证)。

## 扫描纪律备注

arXiv API 查询 "looped transformer" 按提交日期排序,本次覆盖到 2612.07574。
2611.40948(What Survives a Loop)/2611.41582(Mixture of Looped Modalities)相关性低未展开,
如后续社区引用再补。蒸馏/vision 类(LoopDrive/IGGLoop/BiLoopFormer)与 LLM 推理无关,忽略。
