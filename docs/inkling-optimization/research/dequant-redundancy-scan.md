# Strata Metal decode 热路径 dequant/redundancy 静态审计

- 审计对象：`~/dageno-modelbench/strata-fork/engine/src/inkling2/metal/` 下 `.metal` / `.mm` / `.h` 及 runner host 代码。
- 方法：纯静态分析。未运行任何权重/推理进程，未改动任何代码。
- 对照原则：llm.asm 的"量化只发生一次"——压缩值应在消费 kernel 内联解码，不应先落到中间精度 buffer 再被下游二次转换。

## 结论先行

**默认 M=1 decode 热路径干净。** 权重 dequant 全部在 kernel 内联完成，没有 dequant-to-scratch 步骤；activation 全程 FP32；logits 走 fused argmax 不落盘；MoE expert 权重在 matvec 内联消费压缩字节。唯一发现的 dequant→requant 链在 **kv_fp8 模式下的 tree-KV 提交路径**（opt-in，非默认），见 Finding 1。另有一处 opt-in 大-M MPP 路径的 activation fp32→f16→fp32 往返，见 Finding 2。

---

## 1. 权重路径（SF4/NVFP4/Q8）：核销，无冗余

所有权重格式（SF4、NVFP4/S6、Q8_ROW 等）均在消费 kernel 内联解码：

- `ink_metal_codecs.metal`（346 KB，codec 内联解码的主体）、`ink_metal_ops.metal`、`ink_metal_mpp.metal`、MoE kernel（约 `ink_metal_ops.metal:5019-5946` 区间）均直接从压缩字节解码后参与计算。
- Host 侧没有任何"先把整块权重 dequant 到 scratch buffer、再让 matvec 读 fp32"的步骤。全仓搜到的 host 端 dequant 只有 `ink_metal_main.cpp:606,655` 的 selfcheck 参考实现（`[SF4-CHECK]` host double-precision 参考点积），不在推理路径。

**核销。**

## 2. Activation 路径：核销，无精度往返

- 主 activation buffer 全部 FP32（`ink_metal_runner.h:841-855` 分配 hidden/residual 等；attention 输入 ~`:968-984`、MoE 输入 ~`:986-1017` 均为 fp32 buffer）。
- 对全目录的 fp16/bf16/fp8 转换扫描，命中全部是 kernel 内联的**权重** dequant 代码，不存在"为复用某个量化 kernel 而把 activation 量化又解回"的模式。
- Logits/unembed：fused greedy argmax 在 kernel 内直接消费 unembed 权重并 argmax，**从不物化 logits**（`ink_metal_backend.mm:751-830`）；top-k 草稿路径走 `ink_topk_pass1/merge`（`ink_metal_ops.metal:2053,2085`），同样不产生全词表 fp32 logits buffer。

**核销。** 无 fp32→低精度→fp32 往返。

## 3. KV cache：默认 FP16 干净；kv_fp8 模式下 tree-KV 有一处冗余（Finding 1）

### 3a. dtype 边界

- Metal backend 显式拒绝整数 KV 量化：`ink_metal_backend.mm:113-114`（`--kv k8v4/k8v8` 报错退出）。
- `kv_dtype_` 默认 `KvDtype::FP16`（`ink_metal_backend.mm:1417`）；`kv_fp8` 标志在 `ink_metal_runner.h:461` 由 `kv_dtype_fp8` 派生。
- FP8 触发条件（入口在 `engine/src/inkling2/ink_main.cpp`，非 metal 目录）：`--kv fp8` 显式指定（`:892-896`），或 `kv_dtype_auto && parallel >= 16`（`:1037-1038`）。**默认单 slot decode 为 FP16。**

### 3b. 主 cache 读写路径：干净

- 写入：`ink_kv_norm_store_f16`（`ink_metal_ops.metal:821-857`）单次 fp32→fp16/fp8 store；`ink_qkvr_fused` 非 tree 分支直接 store（`:971-981`），fp8 分支 `:851-852,972,981` 是 fp32→fp8 单次量化。
- 读取：decode attention（`ink_metal_ops.metal` ~`:1194-1218`）fp8 cache 经 `ops_fp8x4_to_f32` 在 load 时**一次性**内联解码回 fp32；K scale 折叠进 Q 一次（`:1194-1196`）。fp16 路径 `half4→float4` 同理。
- 量化只发生一次，方向正确。

### 3c. Finding 1 — kv_fp8=1 时 tree-KV scratch 是 FP16，commit 时 fp16→fp32→fp8 二次量化

**位置链：**

- Scratch 分配：`ink_metal_runner.h:808-810` — `tree_k[v]`/`tree_v[v]` **无条件按 FP16 分配**：`32 * n_kv * head_dim * sizeof(uint16_t)` = 32×8×128×2B = **64 KiB/个 × 2(KV) × 48 visits ≈ 6 MiB**，即使 `kv_fp8=1` 时主 cache 已是 fp8。
- 写入：`ink_kv_store_tree_f16`（`ink_metal_ops.metal:2242-2264`）把 fp32 K/V（经 L2-clip / RMSNorm）存成 `half`：`:2262-2263`。
- 读取：`ink_qkvr_fused_tree`（dispatch `ink_metal_runner.h:2989-3010`，gated `qkvr_fuse && is_tree`）与非 fused `p_kv_store_tree_f16`（`~:3030-3045`）均以 `device half*` 消费 tree buffer。
- 提交：`ink_kv_tree_commit_f16`（`ink_metal_ops.metal:2271-2297`）。`kv_fp8 != 0` 分支在 **`:2291-2292`** 执行 `ops_f32_to_fp8e4m3(float(tree_k[src_off]) * (1.0f/INK_KV_FP8_KSCALE))` —— 即 **fp16 → fp32 → fp8 的双重量化**（先舍入到 fp16，再升精度量化到 fp8）；fp16 目标分支 `:2294-2295` 是纯 half 拷贝。kernel 注释（`:2266-2270`）自己承认了这点："double rounding … differs … by at most the fp16 rounding error (~0.05%), negligible against the fp8 quantization error (~3%)"。
- 调度频率：`commit_tree_path()`（`ink_metal_runner.h:5117-5179`）每次 tree visit 调用，循环 `n_visits=48`；`p_kv_tree_commit_f16` dispatch 在 `:5131-5143`，`kv_fp8` 实参在 `:5142`。另有每 visit 4× `p_sconv4_tree_commit` 与每 dspark 层 `p_dsp_ctx_kv_tree_commit`。

**转换链：** fp32 K/V →(store_tree_f16)→ fp16 tree scratch →(qkvr_tree attention 读)→ fp32；同时 fp16 tree →(commit, kv_fp8=1)→ fp32 → fp8 main cache。

**是否冗余：** 是，但属"精度降级两段式"而非严格的 dequant→requant 数值错误源——fp16 中间步引入的额外舍入 ~0.05%，作者已论证相对 fp8 本身 ~3% 量化误差可忽略。真正的代价是**存储与流量**，不是精度。

**流量估算：** tree scratch 每 visit 128 KiB（K+V）。commit 每 visit 沿 path 读 L≤32 节点 × 8头×128维×2B×2(KV) ≈ 上限 ~128 KiB 读 + ~64 KiB fp8 写；×48 visits/token ≈ 数 MiB/ token 的中间 buffer 流量，外加 attention 对 tree 祖先子集的 fp16 读取。若 tree scratch 直接存 fp8（与主 cache 同格式），tree 读写流量减半，且消除双重舍入。

**触发范围：** 仅 `--kv fp8` 或 `kv_dtype_auto && parallel>=16`（`ink_main.cpp:892-896,1037-1038` → `ink_metal_backend.mm:128` → `runner.h:461`）。**不影响默认 M=1 fp16 decode。**

**修复方向：** 当 `kv_fp8=1` 时让 `tree_k/tree_v` 按 `uchar` 分配，`ink_kv_store_tree_f16` 在归一化系数（kfac/vfac）上预乘 `1/INK_KV_FP8_*SCALE` 后直接 `ops_f32_to_fp8e4m3` 落盘；commit 变成 uchar→uchar 拷贝（或直接内联 fp8 拷贝）；attention tree 读取复用已有的 fp8→fp32 内联解码（与主 cache 同路径）。改动集中在 ops.metal 三个 kernel + runner.h:808-810 分配与 dispatch 参数。

## 4. Expert / MoE 路径：核销

MoE expert 权重（SF4/NVFP4 等压缩格式）由 matvec kernel 内联解码消费（`ink_metal_ops.metal` ~`:5019-5946` 的 expert kernel 区间），不存在"每 token 每 expert 先 dequant 到 scratch 再读"的模式。gate/top-k 选择在 fp32 域完成。

**核销。**

## 5. DSpark：核销（两处各一句话）

- **M_eff_q8**：init 时一次性量化。`ink_metal_runner.h:~1098-1141` 把 `hidden_out.weight`（f32/bf16/q8row 三种源格式统一转 f16 `w_hout_t` scratch）后在 init graph 内 dispatch `p_dsp_build_meff_q8`（kernel 在 `ink_metal_dspark.metal:692`），产物 `bd_meff_q`/`bd_meff_sc` 之后只读，消费端以 `char4`+scale 内联解码（`dspark.metal` ~`:812-834`）。**quantize-once，正确。**
- **ctx KV tree commit**：FP16 就是存储格式本身，`dspark_ctx_kv_tree_commit`（`ink_metal_dspark.metal:1244-1262`，核实为纯 `half→half` 拷贝 `:1260-1261`），buffer 按 `sizeof(uint16_t)` 分配（`runner.h` ~`:1040-1046`）。**无精度转换，核销。**

## 6. MPP 路径：权重 init 量化干净；activation staging 有一处 opt-in 往返（Finding 2）

- **权重侧**：`use_mpp_trunk_f16` 由 `lib_mpp>=0` 与显存门槛（`ws >= 24 GiB`，`ink_metal_runner.h:1147-1148,1195`）开启；所有 `w_*_f16` 转换（`cvt_tensor`/`cvt_dsp`）都在 init graph（`runner.h:1196-1290`）一次完成。**quantize-once，核销。**
- **Finding 2 — per-forward activation staging**：`push_f32_to_f16`（`ink_metal_runner.h:1881-1889`）在每次 `push_mpp_gemm`（`:1891+`）前把 activation 从 fp32 转 f16，GEMM 输出再转回 fp32。调用点 `:2585,2595,2719,3196,3299,3303,4807+` 等三十余处。这是 **fp32→f16→fp32 往返**，但仅存在于 opt-in 大-M 路径：trunk 要求 `use_mpp && use_mpp_trunk_f16 && M>=阈值`（`:2488,2583-2599,2715-2731,3195-3197`），attention 要求 `use_mpp && n_active_slots==1 && M>=32`（`:3086-3091`），MoE 有独立 `mpp_moe_min_m`（`:3366-3368`），DSpark MPP 为 M=8 固定草稿批（`:4806-4870,5237-5300,5616-5679`）。**默认 M=1 decode 不经过。**
  - 转换 kernel 在 `ink_metal_mpp.metal`：`f32_to_f16:227, bf16_to_f16:240, q8row_to_f16:255, sf4_to_f16:272, sk_to_f16:310`；MoE direction kernel 内联消费压缩权重（`:669,767`）；rel-pos attention 有 FP8/FP16 分支（`:916-1090`）。
  - **性质**：这是"激活降精度换吞吐"的有意取舍，不是 bug；fp16 中间精度对大-M GEMM 属常规做法。若要消除，方向是让上游直接产出 f16 activation（把 norm/残差输出留在 f16），收益是省掉每层两次全宽 activation 的 fp32↔f16 往返流量（量级 ~hidden×M×2B×2×层数/forward）；但会改变数值契约，属于精度-速度权衡而非纯冗余。

## 7. 总结论

- **默认 M=1 decode 热路径干净**，符合"量化只发生一次"原则：权重内联 dequant、activation FP32 直通、logits fused argmax、KV fp16 单次转换、MoE/expert 内联消费压缩字节。
- **唯一实质发现是 Finding 1**：`kv_fp8` 模式下 tree-KV scratch 无条件 FP16（`runner.h:808-810`），commit 时 fp16→fp32→fp8 双重量化（`ops.metal:2291-2292`），属 opt-in 路径（`--kv fp8` 或 auto+parallel≥16）。消除方向明确：kv_fp8=1 时 tree scratch 直接存 fp8，commit 变拷贝，attention 复用现有 fp8 内联解码。预期收益是 tree 路径流量减半 + 消除 ~0.05% 额外舍入。
- **Finding 2**（MPP activation f16 staging）是 opt-in 大-M 路径的有意精度换吞吐取舍，非冗余 bug，列出备查。
- Host 侧无 dequant-to-scratch；`ink_metal_main.cpp:606,655` 的 host dequant 仅是 selfcheck 参考。
