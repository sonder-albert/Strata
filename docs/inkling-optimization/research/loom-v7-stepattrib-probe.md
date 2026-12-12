# loom v7 步时归因微探针预注册：stepattrib-probe（2026-12-12 23:00）

## 目的

loom v6 session-1 实测 154 s/step（b4×s512, T4），比设计假设 12s 慢 13 倍。
在任何 v6 重做/v7 点火前，必须知道这 154s 花在哪。本探针用**纯原语微基准**
（不加载模型、不依赖 dataset、~10-15min GPU）在 T4 上分离四个嫌疑源。

## 预注册判决规则（可证伪，点火前锁定）

按嫌疑排序，每条对应一个实测观测量和一个明确的后续动作：

1. **H1: bf16 dense GEMM 在 T4 上无 tensor core 路径（SM75），退化为非 TC 实现**
   - 观测：`gemm_bf16.tflops` vs `gemm_fp16.tflops` vs `gemm_fp32.tflops`
   - 判决门：bf16 tflops < 20（fp16 一半以下）→ H1 CONFIRMED
   - 若 CONFIRMED：loom/depthkv/engram 全部云训练必须迁移到 bf16 原生卡
     （魔搭 V100 / 百度 A800 / Colab A100）；T4 只配跑 inference 级任务。
     fp16-on-T4 变体仅在 bf16 原语主导且 fp16≥2.5×bf16 时才值得做保真度对照实验。
   - 若 REJECTED（bf16 tflops ≥ 30）：dense 计算不是瓶颈，矛头转向 H2/H3。

2. **H2: torch.compile 因 "Tesla T4 does not support bfloat16 compilation natively,
   skipping" 静默失效，dequant 链退回 eager**
   - 观测：`nvfp4_chunk8_eager` vs `nvfp4_chunk8_compiled`（同一 chunk）
   - 判决门：compiled ≥ eager（无加速）→ compile 失效 CONFIRMED
   - 推论：A10 实测 74ms→3.7ms 的 20× 加速在 T4 上不存在；eager 链按
     full-128 估计（`est_full128_ms`）若为每 firing ~20ms+，12 loop 层 × 3 pass
     × (fwd+bwd 双 dequant) × w13+w2 两张量 ≈ 步时的主要构成。
   - 后续动作：不依赖 inductor 的修复——triton fused kernel（已存在但 fp8 scales
     数值错误，需修）或 fp32-CUDA-graph-free 手工融合。

3. **H3: causal_conv1d reference PyTorch fallback**
   - 观测：`conv_reference_like` vs `conv1d_native` vs `conv_unfold_matmul`
   - 判决门：reference ≥ 5× native/matmul → CONFIRMED，修复为零成本替换
     （bitexact 由 `conv_bitexact.max_abs_diff` 核验，4-tap bf16 应严格为 0）。

4. **H4: JIT expert 量化字节 H2D（每 firing 每张子量化表 ~340MB 从 CPU 搬运）**
   - 观测：`h2d_w13q_pageable/pinned` 的 ms 与 gbps
   - 判决门：单次 w13 H2D > 30ms → 在 fwd+48 loop-firings 规模下为重要贡献。
   - 注：该数字是每 firing 一次的传输；若 uniq<n 或跨 step 复用存在则摊薄，
     探针只测原语成本，摊薄系数由 loom v7 设计的 expert-reuse 探针另测。

5. **汇总内检**：fwd+bwd 步时成分表用探针数字重构，若重构总时长与实测 154s
   相差 >2×，说明存在探针未覆盖的成分（attention SDPA、lm_head CE chunk、
   optimizer）——此时补做全模型单步 torch profiler 探针（预设计，不预点火）。

## 探针内容（kernel 已构建，CPU 烟雾通过）

`kaggle-stepattrib/stepattrib_kernel.py`（189 行，纯 torch，无 dataset 依赖）：
- §1 GEMM：2048×2304×2304 × {bf16,fp16,fp32}，fwd-only 与 fwd+bwd 两口径
- §2 expert bmm：n∈{32,128} uniq experts × [n, m, 2304] @ [n, 2304, 2304]
- §3 nvfp4 dequant chunk8：eager vs torch.compile（bf16-exact 链，与生产逐位一致）
- §4 H2D：340MB w13 量化字节，pageable vs pinned
- §5 causal conv：reference vs conv1d_native vs unfold-matmul + bitexact 核验
- §6 compile bf16 smoke

**CPU 烟雾测试已抓到一个真 bug**：初版 E2M1 LUT 只有 8 项（漏了符号位），
生产实现是 16 项——已修复。这验证了探针先冒烟再点火的纪律价值。

## 点火纪律

- **不预点火**。当前槽位：depthkv-adapt-v2 QUEUED + engram 等重推，双槽已满。
- 触发条件（满足其一即可）：
  1. depthkv v8 进槽后前 3 步显示步时 >100s/step（此时探针优先级升为最高，
     因为 depthkv 的 5.5-6.5h 预算数学同步崩塌）；
  2. 任意 GPU 槽空闲且当周配额余量 >2h；
  3. 魔搭/百度任一车道解锁（此时探针改到 bf16 原生卡跑对照组，
     T4 结果与 V100/A800 对比可直接量化迁移收益）。
- 成本上限 0.5h 周配额（预期 10-15min）。
- 探针结果不入 SKILL.md 的"settled verdicts"，只进 research/ + loom v7 重设计输入；
  H1-H4 各自 CONFIRMED/REJECTED 才进 settled。

## 与 depthkv v8 的关系

depthkv v8（QUEUED 中）共用 JIT-expert + causal-conv fallback + bf16 compile-skip
三个嫌疑路径。它进槽后的实测步时是**免费的第一证据**：若也是 ~150s/step 量级，
H1-H3 至少其一坐实（但不能区分是哪一个——这正是本探针存在的理由）。
