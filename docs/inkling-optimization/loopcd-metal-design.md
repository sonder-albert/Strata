# LoopCD Metal 集成设计（2026-12-02，wave44 解剖落地）

目标：在 strata Metal 引擎实现训练-free Loop Contrastive Decoding，opt-in（默认 off，
omega==0 必须 bit-identical to off）。依据：nanoattention 生产实现解剖（survey-wave44.md §一）
+ apple-loopcd-off-the-shelf 负证据边界（§二）。

## 语义冻结（不可协商的正确性合约）

1. z' = softcap(z_R) + ω·(softcap(z_R) − softcap(z_weak))。**softcap 在对比之前**，
   两侧各自先 softcap。weak 默认 pass-1（`--loopcd-weak-pass` 后续再加，首版固定 1）。
2. 采样/argmax/verify 全部消费对比后的 logits。verify acceptance 必须在对比后分布上
   评估——这是集成第一陷阱。
3. omega==0 ⇒ 输出与 LoopCD-off 逐 bit 相同（vacuity gate，A/B 的第一验证）。
4. logits 模式需要 weak-pass 的 final hidden + 完整 depth-attention blocks 快照
   （Inkling 的 unembed 前还有 attn_res depth 混合——nanoattention 也一样，
   weak 侧要重放 `depth` + 两次 norm + unembed）。

## 引擎现状（实证，非推测）

- 每次 decode 是一次 48-visit 全 loop forward，单一 Metal command buffer
  （`ink_metal_runner.h:1413`），visit 循环 `run_visit(ip, visit, pass_idx)`。
- 最终 logits 三条产出路径（backend.mm）：
  a) **fused unembed+argmax**（greedy verify 行， logits 从不物化，一行权重读）
  b) **fused unembed+topk**（5-16 行，mm8 GEMM）
  c) **物化 logits**（n_want ≤ 4 或 SCORE/tap 路径，b_logits fp32）
- hidden 在最终 pass 结束后流经：norm → depth attn_res 混合 → norm → unembed → softcap。
- SQ10 生产权重 unembed 是 FMT_S6（6-bit）/Q8ROW/BF16 三种格式之一。

## 集成设计（三阶段，按风险递增）

### 阶段 A：hidden 模式（先做——零 unembed 改动）
- 在 pass-1 最后一层 core visit 结束后，把 residual stream hidden 拷进
  `b_loopcd_weak`（2304 fp16/bf16，9KB——成本忽略不计）。
- 最终 pass 同位置：hidden' = hidden + ω(hidden − weak)，一个 elementwise kernel
  （几十行 MSL，或复用现有 axpy pattern）。
- **优势**：不动 unembed/argmax/topk 三条路径中的任何一条——对比发生在 hidden 空间，
  下游所有 fused kernel 无感知。spec-verify 交互天然正确（verify 消费的 logits 已经
  隐含对比效果）。
- **语义差异**：hidden 外推 ≠ logits 对比（norm/depth/unembed 的非线性）。apple 负证据
  提醒我们这不是免费近似——canonical A/B 必须两种模式都测。
- env: `INK_LOOPCD=hidden`, `INK_LOOPCD_OMEGA=0.4`（linger 的 Q2 配方强度起点）。

### 阶段 B：logits-fixed 模式（核心收益模式——融合双投影）
- weak hidden + weak depth-blocks 快照：pass-1 结束时存 hidden(2304) + blocks
  （attn_res 深度混合输入，count×h ≈ 6×2304 fp16 ≈ 27KB）——内存成本仍然忽略。
- weak 侧重放：depth 混合 + norm（小 kernel，已有）→ weak_normed。
- **融合双投影 unembed kernel**：仿 nanoattention `mk_bf16_linear_4x2_softcap_loopcd`——
  一次读 unembed 权重 tile，同 kernel 内算 strong/weak 两个投影 + softcap + 对比 +
  （M=1 时）argmax。权重流量 1×，FLOPs 2×，DRAM-bound decode 下近零成本。
- 我们的 unembed 是量化格式（S6/Q8）——需要写量化版双投影变体。工作量集中在
  ink_metal_codecs.metal 的 unembed 家族复制+改造。先做 BF16/Q8ROW，S6 后续。
- env: `INK_LOOPCD=logits`；不适用 fused 路径时退化：物化两侧 logits 后 host/device
  elementwise 对比（正确但多一次 unembed 权重读——只用于正确性参考实现 A/B）。

### 阶段 C：logits-adaptive（linger/论文的强项模式）
- w = ω(1 − (p1 − p2))，p1/p2 是 strong softcap 后 top-2 softmax 概率。
- 两阶段归约：200k vocab 的 top-2 + 归一化和，树形 parallel reduction
  （nanoattention `mk_loopcd_adaptive_part/apply` 可直接移植结构）。
- 依赖阶段 B 的双投影先落地。env: `INK_LOOPCD=logits-adaptive`。

## 验证协议（canonical 纪律）

1. **vacuity**：`INK_LOOPCD_OMEGA=0` + 各模式 ⇒ 输出与 baseline byte-identical
   （greedy，32 token 多 prompt）。
2. **wire-probe**：omega=1.0 时输出必须与 baseline 不同（证明注入活着——不能失败的
   gate 不是 gate）。
3. **canonical A/B**（质量门，q-chain 排队）：GSM8K strict/number 双评分 + math500，
   baseline vs hidden(ω 0.2/0.4/0.8) vs logits-fixed 同 omega 网格。**不用 MMLU**
   （apple 负证据：选择题收益在噪声内）。参照系：nokeep stock GSM8K strict 67.1%。
4. **spec 交互**：dspark 开启时 acceptance rate 对比——LoopCD 改变 verify 分布，
   draft 未变，预期 acceptance 略降；若 acceptance 崩 >5pp，需要评估净吞吐是否仍为正。
5. **低 bit 恢复场景**（linger 主张）：SQ10 vs SQ10+LoopCD 的 KLD 漂移测量
   （依赖 torch-stream teacher 落地后）。

## 内存/性能账

- 快照成本：hidden 模式 9KB，logits 模式 ~40KB——忽略不计。
- logits 模式额外成本：weak 侧 depth+norm（小）+ 融合双投影的额外 FLOPs（权重流量
  不变）。预期 decode 开销 < 2%（M=1）。nanoattention 的 152 tok/s 含 LoopCD 可用
  佐证此量级。
- **禁止**非融合参考路径进生产：两次独立 unembed = +100% unembed 流量 ≈ -15-20% tok/s，
  只用于一次性正确性对拍。

## 风险与开放问题

1. attn_res depth 混合的 weak 重放需要 blocks 快照的内部布局细节——实现前读
   runner 的 depth 调用确认块排布（count×h 中 count 是几次深度混合输入）。
2. verify 路径的 fused argmax：logits 模式下 argmax 要在对比后——融合 kernel 内部
   先对比再 argmax，天然满足；但 5-16 行 fused topk 路径也要对应变体。
3. CB server 多 row 场景：weak 快照是 per-slot 状态，连续批处理每 slot 一份——
   内存仍小，但 kernel 需要 per-row weak 指针。阶段 A 先行验证单流，CB 兼容在
   cb-server-v2 集成时一并设计。
4. omega 敏感性：linger 报告 Q2 ω0.4、Q3 ω0.2；apple 用 ω1.0。我们 SQ10 起步网格
   0.2/0.4/0.8，canonical A/B 定稿。

## 交付顺序

1. 本设计文档（本文件）
2. 阶段 A hidden 模式实现 + vacuity/wire 验证（mock 先行，GPU 窗口后排）
3. canonical A/B（排队进 gpu_queue 链尾）
4. 阶段 B 融合双投影（unembed kernel 改造）
5. 实验报告 → SKILL.md wave 段 → 上游 PR 证据包素材
