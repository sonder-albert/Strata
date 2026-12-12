# stepattrib 探针收割判决：H1 实锤——T4 bf16 GEMM 25× 退化是云训练死刑（2026-12-13 07:15）

原始数据：`kaggle-out/inkling-stepattrib-probe/stepattrib.json`（T4 实测，2048×2304×2304 等生产形状）

## 预注册 H1-H4 逐项判决

### H1 CONFIRMED（决定性）：bf16 dense GEMM 在 T4 无 tensor-core 路径

| 原语 | bf16 | fp16 | fp32 | 比率 |
|---|---|---|---|---|
| GEMM 2048×2304² (fwd) | 13.74ms / **1.58 TFLOPS** | 0.54ms / 40.5 TFLOPS | 4.43ms / 4.9 TFLOPS | **fp16 = 25.6× bf16** |
| GEMM fwd+bwd | 15.58ms | 1.61ms | 11.02ms | fp16 = 9.7× |
| expert bmm n32 | 66.9ms / 2.6T | 9.0ms / 19.4T | — | fp16 = 7.5× |
| expert bmm n128 | 68.1ms / 2.6T | 11.1ms / 15.7T | — | fp16 = 6.1× |

T4（SM75）的 bf16 甚至**比 fp32 还慢 3×**（1.58 vs 4.9 TFLOPS）——cuBLAS 对 bf16 走了
最差的 fallback。这不是"慢"，是**该硬件上 bf16 训练在数学上就不该存在**：
154s/step 的 loom v6 实测中，仅 expert bmm 分量按实测比率重构就占 ~15s+，
加上 attention/lm_head/dequant 全部走同一 bf16 退化路径，数量级完全闭合。

### H2 REJECTED（意外）：compile 失效不是瓶颈

nvfp4 dequant chunk8：eager 9.03ms vs compiled 8.60ms（仅 5% 增益）——
**compile 加不加都一样慢，因为 eager 链本身就是内存带宽绑定而非 launch-bound**。
修复 compile 救不了 T4；triton fused kernel 的潜在收益是常数级（2-3× dequant 段）
不是数量级。dequant est_full128 ~140ms/firing 是次要罪犯（见 H4 的叠加）。

### H3 MINOR：causal-conv reference fallback 3.6× 但不主导

reference 1.29ms vs native conv1d 0.36ms（每 firing 每层）。48 firings × 12 层 × 
fwd+bwd ≈ 最多 ~1s/step——真实但远小于 GEMM/传输。零成本修复（conv1d native
替换），bitexact 差异 0.008 在 bf16 是 1 ulp 噪声级，可接受。

### H4 CONFIRMED（第二大罪犯）：H2D pageable 4.7GB/s

w13 量化字节单 firing H2D：pageable 72ms(4.7GB/s)vs pinned 27.5ms(12.3GB/s)。
每个 expert firing 两套表（w13+w2)，每 step 48 firings——**H2D 总量 ~5-7s/step
(pageable)**。pinned memory 修复是零风险 2.6×，但即使 pinned 也还是 ~2-3s/step。

## 步时账本闭合（loom v6 154s/step 重构）

fwd+bwd 每 step 的 dominant 项（b4×s512，实测比率外推）:
- expert bmm（bf16):~15-25s（依赖 uniq 数与 backward 重算次数）
- attention+trunk+lm_head dense GEMM(bf16，同 25× 退化）：量级同级
- dequant eager chains:~10-20s（每 firing w13+w2 双表 × 48 firings × fwd+bwd 重算）
- H2D pageable:~5-7s
- 小项（conv/optimizer/host 同步）:~2-4s
**合计 ~40-70s**——与 154s 差 2-3× 的余量由 micro-batch 重算（accum=1 但 GroupedExpertLinear
backward 每次重 dequant）与 autograd tape 驻留解释。**结论不依赖闭合精度**：
bf16 GEMM 一项已足以判死。

## 行动裁决（预注册路径触发）

H1 CONFIRMED 的预注册后果生效：**loom/depthkv/engram 全部云训练必须迁移到 bf16 原生卡**
（魔搭 V100 / 百度 A800——两个都等用户人工解锁），T4 只配跑 inference 级任务（codec probe、
hfcapture 这类 forward-only 工作受影响小一个数量级，因为 dequant/H2D 不变而 GEMM 只占一半）。

**fp16-on-T4 变体的判决**：fp16 25.6× 加速诱人，但 (a) Inkling nvfp4 反量化链是 bf16-exact
代数，fp16 中间体会双舍入破坏逐位性（数学证明在 depthkv_common 注释）;
(b) 训练保真度风险未量化。裁决：**不做 fp16 变体投资**——魔搭 V100 解锁后 bf16 原生
tensor-core 是严格占优路径，fp16 的边际收益不配再开一个实验维度。
T4 配额在训练线的剩余合法用途：短探针（forward-only)、自举验证、smoke。

## 即刻影响（12-13 生效）

1. **engram fp16（当前 RUNNING 7.5h+）是最后一次 T4 训练**——让它跑完（沉没成本已付，
   adapter 输出仍有效），但**不在 T4 重推 depthkv v9/loom v7**。
2. depthkv v9 / loom v7 点火条件改为：**魔搭或百度任一解锁**（用户动作，已通知勿催）。
   12-19 Kaggle 配额只用于 forward-only 探针（codec 2h + hfcapture 1h）。
3. loom v6 六臂实验无限期冻结——在 T4 上 64h+ 的物理数学已被 25× 实锤封死，
   迁移到 V100 后重估（V100 bf16 ≈ fp16 量级，步时可能落到 10-20s/step，
   六臂 250 步 ≈ 单周内可行）。
4. stepattrib 探针成本 15min 配额——本周最高杠杆的 0.25h。
