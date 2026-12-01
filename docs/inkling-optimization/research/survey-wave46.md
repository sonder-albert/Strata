

---

# Wave 46b 补充（2026-12-02 04:00, leader 一线调研）: nanoattention v0.3.4 深度核对

**事件**: 社区声称 "Inkling 2 Mini 152 tok/s token-identical on one Mac"。逐行核对仓库
（refs/nanoattention, commit b5f3089 + benchmarks/inkling-eval-v034.md）后的真实图景:

## 数字的真实性分解

1. **152 tok/s 真实但不是单机单流可比的**: M3 Ultra（内存带宽 ~800GB/s 是 M1 Max 的 2 倍）+
   DFlash2 draft + 短任务集（6 个 prompt，169-3990 in / 232-780 out，短输出任务接受率偏高）。
   **相同条件下的公平对比是 base decode 57 tok/s (M3U) vs 我们 sq10 31-37 tok/s (M1 Max)** ——
   带宽比 2× 下我们并不落后。
2. **真正的威胁数字是 mean_step 4.64**（平均每个 verify step 产出 4.64 token）——
   我们 q53 实测 U(r*) ≈ 2.1。差距 2.2×。**且这是在 base NVFP4 原 checkpoint 上**，
   不是量化退化版。我们 pos0 acceptance 0.707 vs 隐含他们的 ~0.85-0.9。
   假设拆分：(a) 他们的 draft 是 incoai 官方 DFlash2 权重直读 MXFP8 无损耗，
   我们的 dspark 是 NVFP4 重打包+蒸馏补丁链；(b) single-sync pipelining 消除了
   draft/verify 交替的 CPU-GPU 同步（他们 v0.3.4 的核心工作）；(c) 测试集短输出偏有利。
   **(a) 和 (b) 都是可移植的工程收益**。
3. **single-sync DFlash2 pipelining 机制（已读源码 diff）**: 预填 mask_token 占位 +
   ring KV 容量 block_size 扩展 + pipe_state GPU 侧状态机 + readDraftOutput 一次性读回。
   draft 提交提案后不等 CPU 确认就开始下一轮 draft，verify 与 draft 重叠。
   与我们 cb-server-v2 设计的 PassComposer 方向一致但他们已经落地。
4. **Lean 4 证明**: 环槽注入性/接受前缀等式的形式化验证——对 reviewer 是强信号，
   对我们的直接价值低（工程正确性靠 byte-identity 测试）。

## 对我们的行动输入

- **draft 对齐阶段的标杆重置**: 不是我们 pos0 0.42-0.5 已经"够好"——官方 DFlash2 在
  无损耗 MXFP8 下接受深度 4.6+。DFlash2 对齐（用户排序的最后一步）的天花板远比
  我们当前实现高。提前评估官方权重 direct-load 的可行性（dflash2-arch-spec 已对上了）。
- **single-sync pipelining 是 cb-server-v2 的验证过的架构参照**——PassComposer 设计
  可以直接参考他们 pipe_state 的 GPU 侧状态机做法。
- **M3 Ultra/M5 带宽优势是不可复制的**——跨硬件 tok/s 对比必须按带宽归一。

## 不做的事
- 不切引擎: Zig 重写没有我们的 SQ-10/SQ 生态、ctrlgate、fp8 KV、serve 协议。
- 不追他们的 suffix-history speculative（SPECULATIVE.md 自述真实负载只有 22.8 tok/s）。
