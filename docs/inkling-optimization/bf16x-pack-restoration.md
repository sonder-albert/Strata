# BF16X pack-side restoration — controller/router 恢复原生 BF16 收尾交付

日期：2026-12-04 · 分支：inkling-metal-opt · 状态：**pack 侧恢复落地，全链路 GPU-free 验证通过**

## TL;DR

nanoattention port 表 #2 的引擎侧（exact-order BF16W kernels + FMT_BF16X + repack
工具）在 0d627c978 / 7c95c807b 已落地并经端到端 bit-identity 验证（bf16x-kernel-fix.md）。
本交付补齐**缺失的 pack 侧**：`pack_unbound_strata.py` 现在对原生 BF16 的
controllers.* / mlp.gate.weight 直接写 BF16X（verbatim 字节拷贝），新产 pack 不再需要
事后 repack 即获得 ~113-198 MB/token 的无损 DRAM 节省。CPU backend 补上了 BF16X
decode 分支（此前按 SkCode 误解码）。全部验证 GPU-free、无权重加载。

## 事实核查（简报要求的"误升 F32"定位与字节复算）

- 误升位置：`pack_unbound_strata.py` 原 `else` 分支——所有非 attn/非 unembed 的
  trunk 张量（含 controllers/router）无条件 widen bf16→f32 存 F32。
- sq10.strata manifest 实测：168 个 ctrl/router 张量全部 F32；
  **每 token fp32 流量 396.4 MB**（controllers 仅 12 个 core 层 ×3 passes = 36 visits；
  router mlp.gate.weight 24 层按实际 visit 计）。转 BF16X 后满额节省 **198.2 MB/token**
  （基线 2.5 GB/token 的 ~7.9%）。
- 无损子集（down_weight 48/48 + router 24/24 为精确 widening）节省 **113.2 MB/token**
  ——与简报 "~112MB/token" 一致（复算通过）。
- **勘误**：PIPELINE-STATE 中 "40.5MB/token DRAM saving" 系 pack 文件静态尺寸差
  （10471526400 - 10429059072 B）被误标为单位，不是每 token 流量。
  sq10-bf16ctrl.strata 实测 per-token stream 283.1 MB vs sq10 的 396.4 MB，
  差值恰为 113.2 MB/token。
- sq10 的 96 个 gain/forget_weight 带逐张量 scale 校准（非 bf16 网格值），
  不可无损 BF16 化——repack 工具正确地保持其 F32。但对**新产 pack**（从 HF 原生
  bf16 checkpoint 直接打包）全部 168 张量都在 bf16 网格上，全部无损。

## 无损论证（构造即无损 → 默认 ON，无需 env 门）

引理 1（widening 精确）：bf16 的位级结构是 f32 的前 16 位截断。映射
widen(x) = bits(x) << 16 对每个 bf16 编码产生唯一的 f32 值且无任何信息丢失
——16 位原样搬入高 16 位，低 16 位补零。对全部 2^16 个编码穷举验证
（含 subnormal、inf、nan payload）：widen 后 truncate 逐位还原，且 widen 单射。

引理 2（逆变换精确）：对任意本身就是 widening 的 f32 值 w（即 w 的低 16 位全零），
truncate(w) = w >> 16 精确恢复原始 bf16 编码。

引理 3（存储等价）：HF checkpoint 的 controllers.*/mlp.gate.weight 为原生 bf16
（hf-orig header 144/144 BF16 已核）。SQ10 的 F32 存储 = widen(bf16)。pack 侧
verbatim 拷贝 bf16 payload（BF16X）= truncate∘widen = 恒等，故 widen(BF16X)
逐位等于 F32 存储。

定理（端到端 bit-identity）：exact-order BF16W kernels 对 F32 参考 kernels 的
唯一差异是权重加载处做了寄存器内 widen（bf16x4_to_f32 = as_type<float>(u<<16)）。
由引理 3，widen 后的权重值与 F32 参考路径的权重值逐位相同；lane 分配、归约顺序、
FMA 序列逐指令镜像 → 每个输出 bit 逐位相同。**不依赖任何统计/抽样论证，是构造性
恒等**；实证确认见 bf16x-kernel-fix.md（ink_bf16w_bitwise_check M∈{1..8,9,16,17,
32,33,64,65} 全 BITWISE-EXACT；端到端 draft-on 400 token first_divergence=-1）。

因此按铁律"构造即无损可以直接默认 ON"：**无 INK_CTRL_BF16 门控，格式本身即契约**。

## 改动文件

- `tools/pack_unbound_strata.py` — 新增 `is_bf16x_target` 分支：原生 BF16 的
  controllers.*_weight / mlp.gate.weight 写 BF16X verbatim 字节拷贝；
  F32 源（已 scale 校准的 trunk）保持 verbatim F32，不默认有损窄化。
- `engine/src/inkling2/ink_cpu_backend.cpp` — `decode_section1_tensor` 与
  `decode_packed_row` 补 F_BF16X 分支（此前落入 SkCode else 会误解码；
  语义 = 与 F_BF16 相同的精确 widening，X 仅约束 GPU kernel 选择）。
- `tools/test_bf16x_lossless.py` — host 侧合成 harness（穷举 round-trip、
  lossless gate、kernel 结构审计、pack manifest 扫描；不读任何权重 payload）。

## 验证证据（全部 GPU-free，无权重加载进程）

| 检查 | 结果 |
|---|---|
| 穷举 bf16 widen→truncate round-trip（65536 码含 subnormal/inf/nan） | PASS |
| lossless gate 双向声性（零低 16 位 ⇔ 无损） | PASS |
| BF16X verbatim-copy 解码 == legacy F32 存储（全码域逐位） | PASS |
| kernel 结构审计（三件套 + ctrl_gf_64_bf16 + dispatch 镜像） | PASS |
| mock 回归 test_shared_prefix.py（独立 build 目录 inkling-ctrlbf16-build） | **79/79 OK** |
| metal lib + ink_cpu_backend 编译（inkling-ctrlbf16-build） | 清洁通过 |
| sq10-bf16ctrl.strata manifest 扫描：72 BF16X + 96 F32，113.2 MB/token 节省在位 | 确认 |

注：mock 二进制不加载真实权重（合成 mock backend）；metal 侧仅编译不执行
（GPU harness 实证已在 7c95c807b 完成，本轮无 metal 源码改动）。
在役 `engine/build/inkling-mac` 二进制未触碰。

## A/B 测量建议

端到端 A/B 素材已就位：`sq10.strata` vs `sq10-bf16ctrl.strata`，same-binary、
same prompt/seed、draft-on parallel=1/4。判定分两层：

1. **正确性**（已证，可作 sanity 复跑）：first_divergence = -1。
2. **速度**：113.2 MB/token ÷ ~2.5 GB/token ≈ 4.5% 的字节份额；按 M1 Max DRAM-bound
   模型折算预期 **tok/s +3-5%**（满额 pack 或 prime-step90 全 168 张量 BF16X 时
   ~198 MB/token ≈ 7.9% 份额，上限更高）。注意 prior 教训（SF4 trunk）：字节节省
   在 dispatch-bubble 主导的工况下只兑现一部分，用 TPROF/TIMELINE 口径对照，
   并同会话重测 baseline 抵消 ±10% 机器状态漂移。

新产 pack（unbound-runN / noloop-v2 重打）从今往后天然带全量 BF16X，无需 repack。
