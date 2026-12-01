# BF16X "kernel bug" 调查终报：root cause 是 repack 丢张量，不是 kernel

日期：2026-12-02 · 分支：inkling-metal-opt · 状态：**wave31c 交付物恢复可交付**

## 结论（TL;DR）

`sq10-bf16ctrl.strata` 的 token-116 确定性发散**不是 BF16W Metal kernel bug**，
而是 `inkling_bf16x_repack.py` 的打包腐败：它重写 Section 1 时只写 `trunk_tensors`，
**54 个 dspark（draft 头）张量的字节从未被拷贝进新 pack**，但 manifest 里的 dspark
偏移元数据原样保留。引擎按旧偏移读取的是 Section 1 之外的垃圾字节——
draft 头整体是 NaN 噪声（实测 `input_layernorm.weight` 28 个 NaN，
`fuse_weight` absmax 2.5e31），draft 提议垃圾 token，verify/rollback 循环被推向
病态工况，输出发散。

修复后（repack 拷贝 dspark + 新增 integrity gate）：**draft-on parallel=1 与
parallel=4、同 prompt/seed 400 token，sq10 vs sq10-bf16ctrl 完全一致
（first_divergence = -1）**。BF16W kernel 在所有 M 形状上本来就是 bit-exact 的。

## 证据链（每步可复现）

1. **pack 数据全量校验**（python 直读 .strata，zstd manifest）：
   - 72 个 BF16X 张量 widen 后与 sq10 F32 原值逐位一致（0/294912×72 失配）——
     trunk 数据本身无罪。
   - 但 54/54 个 dspark 张量与 sq10 **全部不同字节**，与 dsparkdistill/dsparkft/
     noloop 等所有现存 pack 也全不同——不是"另一个合法 draft"，是坏数据。
   - 统计证实：`dspark.layers.0.input_layernorm.weight` 含 28 NaN，
     `dspark.layers.2.dflare_norm.weight` 31 NaN，`fuse_weight` absmax 2.5e31
     （合法值域 absmax≈2.2）。
2. **端到端二分**（parallel=1、seed=99、essay prompt、400 token）：
   - sq10 vs bf16ctrl（旧 pack）draft-on：token 116 确定性发散（复现原报告）。
   - sq10 vs bf16ctrl draft-off 400 token：**完全一致**——prefill/decode 通用路径清白。
   - sq10 vs bf16ctrl parallel=4 draft-off 200 token×4 slot：**全部一致**——
     batched decode（M=2..4 行 GEMM）清白。
   - sq10 vs sq10-dsparkdistill（同 trunk、不同 draft）draft-on：**完全一致**——
     spec decode rollback 正确性独立于本调查成立。
   - HTAP 隐藏态对比：pos 12-21（首个 verify 批，输入前缀逐位相同）**逐位一致**；
     pos 28+ 的大规模差异由 22-27 垃圾 draft token 的注意力输入差异合法解释。
     **真实多行 verify GEMM 用真实权重跑出了 bit-exact**——这是 kernel 无罪
     最有力的单条证据。
3. **kernel 层面**：
   - 逐指令 diff（python difflib）：`ink_linear_bf16w`/`_mm`/`_exact_mm` 与 F32
     参考的唯一差异就是 bf16→f32 精确 widening；lane 分配、归约顺序、tile、
     grid/tg 配置完全镜像。`ink_ctrl_gf_64_bf16` 同理（且 sq10 的 gain/forget
     带 scale-calibration 永远不会是 BF16X，该 kernel 在本 pack 根本不触发）。
   - dispatch：`push_linear` 的 BF16X 分支逐项镜像 F32 分支；没有路径把 BF16X
     落入 tuned bf16 mm8 家族。MPP trunk-f16 转换对 BF16X 是逐元素 bf16→f16，
     与 f32→f16 值流一致（在 fp16 范围内无损）。M1 Max 非 Apple10，
     verify 的 M≤5 本就不触 MPP。
   - 扩展后的 `ink_bf16w_bitwise_check`：M ∈ {1..8} 全族 + 奇数形状
     (N=62/K=4606, N=130/K=2302) + M ∈ {9,16,17,32,33} 的 fp16-staged tiled +
     M ∈ {64,65} exact-mm + ctrl-gf M ∈ {1..8}，**全部 BITWISE-EXACT**。
4. **root cause 定位**：repack 工具 `for t in trunk` 循环结束后直接 `pad_4k` +
   `finish`——Section 1 在缩短后的 trunk 末尾（1,602,418,816）即关闭，
   而 dspark 元数据偏移从 1,644,886,144 开始。所有 dspark 读取越界。
   原 pack 的 garbage draft 把 spec 循环推进病态工况（parallel=4 acceptance≈0），
   且在 greedy verify 下暴露了"垃圾 draft 下输出不再等于 trunk  greedy"的
   引擎鲁棒性问题（独立议题，见下文"遗留"）。

## 改动文件

- `terminal/tools/inkling_bf16x_repack.py`
  1. dspark 张量随 Section 1 重写逐字节拷贝到新偏移（修复 root cause）。
  2. 新增 post-repack integrity gate：重读输出 pack，逐张量验证
     非 BF16X 字节一致 / BF16X widen 精确 / 全部 in-section，失败即 return 1
     并明示不可上队列（本次腐败若有此 gate 根本不会出仓库）。
- `engine/src/inkling2/metal/ink_bf16w_bitwise_check.cpp`
  M>1 盲区补全：verify 窗口全 M（1-8，含 beam depth 4-7）、奇数 N/K 触发
  标量尾循环、tiled 路径 M=9/17/33 奇数尾、exact-mm M=65 grid-tail、
  ctrl-gf M 全族。
- pack 处置：`sq10-bf16ctrl.strata`（旧，腐败）→ `sq10-bf16ctrl.broken-dropped-dspark.strata`
  保留取证；integrity-pass 的重打包版本就位为 `sq10-bf16ctrl.strata`
  （dspark 54/54、非 BF16X trunk 574/574 与 sq10 逐字节一致，BF16X 72/72 widen 精确）。

## 验收证据

| 检查 | 结果 |
|---|---|
| repack integrity gate | **PASS 700/700**（重跑验证） |
| draft-on parallel=1，sq10 vs sq10-bf16ctrl，400 token | **first_divergence = -1（完全一致）** |
| draft-on parallel=4，400 token | **first_divergence = -1** |
| ink_bf16w_bitwise_check（扩展版） | **全部 BITWISE-EXACT** |
| mock 回归 test_shared_prefix.py | **70/70 OK** |

## 遗留（独立于本修复，不阻塞 wave31c）

1. **spec decode 垃圾-draft 鲁棒性**：正确的 greedy spec decode 应当输出=draft-off
   输出，无论 draft 多差。旧 pack 的发散说明存在某条 draft-dependent 路径影响
   committed 输出（rollback 边界、beam-tree 垃圾 token id 越界 embedding、
   或 tree 路径）。之前 distill A/B 一致只证明常见 acceptance 模式下正确。
   值得一个独立探针：人为损坏 draft + 对照 draft-off。这不是 BF16X 的交付门槛。
2. q46/q46redo 的历史发散数据全部作废，需用修复后的 pack 重测 wave31c 的
   DRAM/速度收益证据链（40.5MB/token 节省的端到端 tok/s 验证）。
3. 任务简报中"harness 只测 M=1"的描述不准确——原 harness 已覆盖 M∈{1,2,4,8,16,32,64}；
   真正的盲区是奇数 M、奇数 N/K 尾路径与 beam-depth 4-7，本次已补齐。

## 教训

**"pack 完整性"与"kernel 正确性"是两个独立验收层。** 这次 kernel 层（合成 harness）
和端到端层之间的鸿沟不是 kernel 形状盲区，而是**数据腐败**：一个逐位正确的 kernel
读到的是越界垃圾。任何重写容器布局的工具都必须自带"重读输出、逐字节对照源"的
integrity gate——repack 类工具的 PASS 不应该由下游 GPU 实验来发现。
