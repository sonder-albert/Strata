# wave94 四篇:RIVET / CCAMoE / DWC / Recurloop(2026-12-07 20:30)

arXiv MoE×speculative 与 KV×looped 交叉查询命中,一手摘要页核验。

## 1. RIVET(2612.01990)— ADOPT 为 draft 阶段参照设计,MoE 自投机当前唯一直接对标

**论文声明**:training-free + lossless 的 MoE 自投机:三级决策层级——
(1) 历史 verifier 反馈识别低影响 FFN 层供后轮跳过;
(2) router 统计分配逐层 expert 预算;
(3) router score 选出活跃 expert。全模型标准投机验收规则 verify。
**关键性**:Inkling 是 looped **MoE**——绝大多数 loop 投机文献(Huginn/Ouro/Parcae)是 dense,
RIVET 是唯一同时命中 MoE expert 稀疏轴的;且 training-free 符合 draft 阶段"DSpark++ 免训练增益优先"排序。
**映射注意**:FFN 层跳过在 Inkling 语义=pass 内模块级跳过,与 pass 削减 TERMINAL-DEATH 判决不冲突——
跳的是 verify 内的 draft 路径(有损草稿、无损验收),不是目标模型本身。draft 接受率是唯一代价变量,
成本表驱动(Lan 判据)。进 draft-alignment-plan.md 选型清单;实测前不外推任何数字。

## 2. DWC / Distillation Without Completion(2612.07748)— ADOPT 为 Draft-OPD 效率升级直接输入

**论文声明**:on-policy 蒸馏不需要全词表 KL 也不需要完整 rollout——
student 采样子集上的 restricted forward KL 足以承载 teacher 监督(两侧都省 dense 输出投影);
固定长度窗口早提交 + 随机边界截断去长尾,更新不等 rollout 完成。
**判决意义**:本仓 draft 阶段已定"Draft-OPD 在线重采集优先"(SpecZip PCA 判决后),
DWC 恰好回答 OPD 的两个最大成本项(全词表投影 + 长尾 rollout 等待)。**直接并入 Draft-OPD 设计:
candidate-restricted KL + windowed early submission 作为默认实现假定**,除非复验发现不适用细节。
这是 wave94 最高行动密度的一篇。

## 3. CCAMoE(2611.28550)— REJECT-前提 / adopt-机理碎片

**论文声明**:offloaded MoE(专家在 CPU/内存层级间搬运)场景:cache-only drafting(复用常驻专家起草)、
draft-guided cache 预热(预测专家需求重叠传输)、cost-aware 草稿长度控制。
**判决**:前提是专家 offload;Inkling/strata 在 Apple 统一内存上 3072 专家全驻留(vram_experts=3072
实测,STATS 证据),无搬运瓶颈,主框架不适用。**可迁移碎片**:cost-aware draft-length control
的"接受期望 vs 执行成本"平衡就是 Lan 判据的运行时化,draft 阶段动态窗长设计可参考其形式化。
router hint 预热思路在统一内存下无对象,不迁移。

## 4. Recurloop Transformer(2612.03907)— MONITOR(训练方向),架构假设与 Inkling 冲突

**论文声明**:垂直深度 loop + 水平跨 token loop(位置终态传给下一 token)统一叠加;
朴素单流组合因 token 身份与携带历史的表征冲突而落后 plain Looped; gated RMS-rescaled feedback +
asymmetric two-stream multiplexing + periodic multi-pass schedule 解决冲突。
**判决**:水平跨 token 循环改变推理语义(每 token 依赖前 token 终态—— Inkling 无此通路),
纯训练方向;但"token 身份 vs 携带历史的表征冲突"的机理分析对 loom v6/headcar 的垂直信息流设计
有直接警示价值:**往残差流里注入跨深度信息时,未受扰动的 token 通路必须保留**——
loom v6 的 zero-init gate 设计直觉与此一致(zero-init 保证开局等价于无注入)。进 loom skill 作设计约束。
