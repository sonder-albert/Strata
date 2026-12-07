# wave95 两篇 FP4 量化:CHALICE / ZenMargin(2026-12-07 21:00)

过门检查:均为量化方法论/数值方法,不依赖 all-depth supervision/收敛判据/offload 前提——门全过。

## 1. CHALICE(2612.04850)— ~~ADOPT~~ **当日实锤关闭**(见 chalice-lite-verdict.md)

**论文声明**:NVFP4/MXFP4 的 scale(E4M3+FP32 multiplier)不能先连续优化再舍入——
scale 改变 code 边界、code 又改变最优 scale,耦合。CHALICE 在冻结二次目标(层输出)下
联合优化可部署配置(codes+stored scales+global multiplier):global multiplier 闭式求解、
增量 verifier 按 move support 的二次成本精确打分、coupled sweep。
**映射**:strata nvfp4 路径(currently GGUF block_nvfp4 repack + per-16 E4M3 scale + amax/denom)
的 scale 选取若目前是简单 amax 裁剪,CHALICE 提供质量无损口径下的更优 scale/code 联合选择——
**直接受益面:骨干 trunk SF4 GEMV 的 P3 spot 质量余量 + nvfp4 PR 的量化保真叙述**。
行动:~~dense SF4 PR 落地后评估~~ **2026-12-07 21:15 已实锤关闭**(chalice-lite-verdict.md):
weight-MSE sweep 增益 1.001x,误差被 E2M1 网格主导;scale 精细化不值得实现。
质量余量在 native QAD/GPTQ 式 output-aware,repack 维持 naive amax 不变。

## 2. ZenMargin(2611.39144)— ADAPT 为长上下文 KV FP4 化设计参考(远期)

**论文声明**:4-bit attention 长程检索失败的两个根因——量化误差沿少数 dominant key 方向集中
(强相关 score 误差)+ retrieval head 的 score margin 窄(噪声翻转 winning key)。解法:
causal centering+轻量 Hadamard 平滑 keys,每 KV 对拆 primary 4-bit + residual 4-bit(two-limb NVFP4,
共享 scale),prefill 期 online margin gate 95-99% 块只读 primary limb。无需 FP16 备份 KV。
**映射**:Inkling KV 当前 fp16(STATS kv=fp16),长上下文 KV 字节是 ruler4k+ 场景的容量瓶颈
(LoomKV 无损压缩已在库)。ZenMargin 是有损但 margin-gated 的互补路线:**LoomKV 保无损容量,
ZenMargin 供"可接受数值风险换 4×"的备选**。两-limb 结构意味着 fallback 仍是 NVFP4 而非 FP16,
与 strata nvfp4 kernel 复用潜力高。判决:ADAPT——等 nvfp4 权重路径落地+长上下文成为实测瓶颈后
(ruler4k 已 87.39,瓶颈未实锤),作为 KV 量化专项立项的参考设计。注意 per-head/per-key 方向的
margin 统计需要 attention 输出侧仪表,当前 INK_TRACE 不覆盖,属新增测量成本。
