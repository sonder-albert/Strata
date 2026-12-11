# wave92/93 勘误:all-depth-supervision 门重裁(2026-12-07 20:45)

触发:wave92/93 落账后回查发现 wave15d(2026-12-02)已有先验判决——**Inkling 浅层读出与终局一致率
实测仅 2.13%(n=1267,pass-convergence probe),Inkling 不是 all-depth-supervised 模型;
整个 training-free loop-spec 文献家族预设 all-depth supervision,因此零训练迁移按构造不适用**。
wave92/93 未引用该门,判决过宽,逐条重裁如下(原条目保留作扫描记录,以本勘误为准)。

## 重裁表

| 条目 | wave92/93 原判 | 勘误后 | 理由 |
|---|---|---|---|
| LoopAhead 2611.40037 | ADAPT | **DEAD(零训练)** | wave15d 已判死,同一篇。wavefront 调度工程存档为 dflash2-retrain 设计参考,非 infra 动作 |
| Speculative Loop 2612.00989 | ADOPT-证据 | **维持**(重复登记,wave81 已入库) | 其 EAGLE-1>native 证据不依赖 all-depth supervision,属成本结构证据,有效 |
| LoopD 2612.03418 | MONITOR | **维持**(重复登记,wave83 候选E) | 需训练,不受该门影响 |
| CopyLoop 2610.38822 | ADOPT-证据 | **拆分**:copy 提案机制互证有效;**shallow screening 判死** | copy-from-context 提案不依赖浅层读出语义(提案本身就是目标上下文的重复片段);但浅层 filter 在 2.13% 一致率的 ckpt 上无筛选力,filter 必须发生在全深度 verify——退化为本仓现有 copy-prop 形态。continuous scheduling 的洞察保留 |
| DAS 2609.34538 | ADAPT | **DEAD(零训练)/存档机理** | Q/K 早收敛是 all-depth-supervised 模型的测量;Inkling pass1 读出 2.13% 直接否决浅层 query 的意义。若 trained drafter 存在,mature-V 读取可作设计参考归档 |
| FlyingStart 2611.34492 | REJECT | **维持**(理由补强) | fixed-point 前提不适用 + 非 all-depth-supervised 双杀 |
| CED-Loop 2612.07005 | REJECT-retrofit | **维持** | from-scratch 架构,与 supervision 门无关 |
| RIVET 2612.01990 | ADOPT-参照 | **拆分**:MoE expert 稀疏轴参照有效;**training-free 声明判死** | router 统计选专家/eager 预算是架构层机制,不依赖浅层读出;但 verifier 反馈跳层 drafting 的零训练可用性同样预设浅层有意义。draft 阶段若复训 DFlash2,expert-tailoring 可作 draft 侧结构设计参考 |
| DWC 2612.07748 | ADOPT | **维持** | 蒸馏方法论,与 supervision 结构无关,candidate-restricted KL+windowed submission 并入 Draft-OPD |
| Recurloop 2612.03907 | MONITOR | **维持** | 训练方向,不受影响 |

## 元教训(进扫描纪律)

**扫描落账前必须先过既有判决门清单**:all-depth-supervision 门(wave12/15d)、pass 削减 TERMINAL-DEATH、
统一内存无 offload 前提、fixed-pass 无收敛判据。一个 mechanism 再漂亮,命中任何一门即死或降级。
wave92/93 的返工成本就是跳过这一步的代价。loop-research-to-experiment skill 的 stop conditions
已覆盖此义,执行时漏查——今后每篇判决表首列必须标注"过门检查:全深度监督/收敛判据/offload/量化路径"。
