# Apple7/8 几何审查:InkSplash(Apple7/8 调优分支)vs strata(Apple10 调优)kernel 假设对比

- 日期:2026-12-04。纯静态分析,未编译、未运行、未修改任何文件。
- 动机:同 M1 Max 32GB 上 InkSplash DFlash2 decode 几何均值 67.1 tok/s,strata SQ-10 是 31-42 tok/s。
  已结案排除:ANE split 是 prefill-only;verify 小 kernel 串行链两边同病(~21%)。本审查只列 kernel 层几何假设差异。
- 材料:
  - 我方 `/Users/sonder/dageno-modelbench/strata-fork/engine/src/inkling2/metal/ink_metal_codecs.metal`(下称 `codecs`)、`ink_metal_runner.h`(下称 `runner`)
  - 对方 `/Users/sonder/dageno-modelbench/inksplash-m1/runtime/`(下称 `IS/`)+ `inksplash-m1/docs/internals.md`(下称 `IS-internals`)
  - 参照 `research/nanoattention-v034-harvest.md`(compile-time 常量几何,M1 可编译,证实该类差异在 Apple7 上成立)

---

## 0. 总判断(先给结论)

**(a) 我方没有任何"在 Apple7 上根本跑不动或 spill"的 Apple9+ 硬编码几何** —— 所有 MPP/`mm8`-unembed/int8 路径都正确地被 `is_apple10` 闸掉(`runner` L383、L1561、L2089、L2315、L2726、L2943)。危险不是"错的几何",而是**回退后的几何**:Apple7 上我们落到逐行 GEMV 平面,而 InkSplash 把这个平面整体换掉。差距方向指向**计算/延迟利用率,不是字节流**——与 megakernel-zoo 的 floor 校准一致(M1 31 tok/s ≈ SQ-10 DRAM floor 的 75-80%,残余 ~20-25% 是利用率空洞;IS 的 67 tok/s 用的是明显更小的原生 NVFP4 字节流 + 接近 floor 的利用率,两条因素都存在,本审查只覆盖 kernel 几何那一半)。

**(b) InkSplash 为 Apple7/8 建了一整套专用 MMA 子系统**(不是"少做了几件事",是另写了一套 kernel):
`IS/runtime/metal/kernels/common/gguf_mma_tile.h`、`shared/gguf_linear_mma.metal`(210 行)、`shared/moe_gguf_mma.metal`(381 行)、`common/gguf_column_tile.h` + `ops/KernelCalibration.hpp` L286-333 的一行专用校准表。判据写在 `IS/runtime/metal/DeviceCapabilities.hpp` L10-13:"Apple7(fp32-only)的 MPP 路径远低于 simdgroup MMA 速率";`IS/runtime/ops/KernelCalibration.hpp` L381-382 把 Apple7 整类切到 `kApple7Projection{simdgroupMma=true}`。对照:`gguf_mma_tile.h` L11-13 明确写 MPP staged tiles **"stall the GPU for minutes on an M1 Max"**——这反证我方 `is_apple10` 门是必要的、MPP 侧没有可偷的收益。

**(c) verify 窗口 expert 读取:两边都按 expert 分组共享权重字节**(我方 `ink_moe_plan` counting-sort,对方 grouping kernel),字节下限相同;真正的差异在 **compute-tile 形状和 live-row 自适应**(详见 §3)。

---

## 1. 差异清单(按预期收益排序)

### D1. MoE:live-row 自适应 tile 高度 + 每 expert 单遍流式 MMA(对方)vs 固定行批重复点积(我方)—— 收益大

**对方**:
- tile 描述符 `MoeTileDescriptor{expert, rows, first_row}`(`IS/runtime/metal/abi/MoE.h` L36-43),按 expert 分组、一个 expert 的命中行打包进连续 tile,每个 tile 的 matmul 高度取"能装下 live rows 的最小 8/16/24/32 行片段":`moe_mma_live_rows`(moe_gguf_mma.metal L94-103;注释含 M1 Max 实测:24 行片段让 Inkling 285/633 行 prefill 591→581ms、1105→1093ms)。
- tile 内 MMA 的 M 维浪费最多 7 行(8 行片段),权重每 tile 只流一遍,B 片段一次加载喂全体行。

**我方**:
- 生产路径 `ink_moe_gu_sk23_mm`(codecs L3917,tile body L3830-3915):每 expert 的 n 行按**固定 8 行一批**(`for t0 += 8` L3861)循环,每批把同一权重的 32-lane GEMV 完整重跑一遍;n<8 时浪费比例同上。每行权重由一个 simdgroup 串行走完整个 K(`r = tgp.x*8+sg` L3837-3838)。
- dn 侧更差:`ink_moe_dn_sk23` 按 **t0 += 2** 行批(L5587/5600 区),同一 expert 的 dn 权重最多被 4 遍独立点积(字节靠 L2 接住,但 fp32 FMA 工作量 ×4,且每遍带 `simd_sum` 归约尾延迟)。
- 实验 MMA 路径 `ink_moe_gu_sk23_mma`(codecs L4348)/`dn`(L4504)已存在但**默认关闭**(`runner` L3179-3196,`INK_MOE_MMA` env,注释自标"experimental numerics plane, NOT the GEMV bits");且其 tile 高度**固定 16 行**(`t0 += 16` L4384),无 live-row 自适应,权重舞台化为逐线程一行的 `sW[256*32]`(L4376-4401)。

**影响方向**:verify 行成本中字节两边相同;差异是 compute——对方 MMA 把每权重字节的行数成本摊进矩阵片段,我方 GEMV 方案是**每权重字节 × n 行的 fp32 dot**。M1 Max 上 fp32 FMA/DRAM 比值比 M5 Max 紧张得多(带宽只有一半、FMA 峰值差距小),这正是 moe_gguf_mma.metal L127-129"staged 8-row steps and their per-step stage barrier bound a one- or two-row tile, not DRAM"的我们版本。
**质量风险:低**——行内 chain 固定顺序即可保逐位;**难度:中高**,但约六成已躺在 `ink_moe_*_sk23_mma` 里,缺的是 live-row 分档(FM=1/2/3 分派)与 SK2/SK3 的 MMA-order staging;字节共享前提(counting-sort binning)已满足(nanoattention-harvest §4b 已确认),纯 compute-tile 工作。

### D2. 稀疏 tile(1-2 行/expert,verify 常态)走 column-GEMV 逃逸口 + 格式专属 K-split —— 收益大,M1 Max 实测在源码注释里

**对方**:
- `moe_column_tile`(`IS/runtime/metal/abi/MoE.h` L58-64):一个 expert 只有一个 tile 且 live rows ≤ 2 时改走 `column_dot_rows` 寄存器 GEMV(`gguf_column_tile.h` L9-16:无舞台、无 barrier、每行独立 chain),理由原文:"the staged MMA tile's padded 8-row steps and their per-step stage barrier bound a one- or two-row tile, not DRAM";decode 稀疏路由 tile"几乎总是这种 tile"(moe_gguf_mma.metal L129-130)。
- **M1 Max 实测数字**:一行 decode expert 在 staged 8-row MMA 上只跑到 ~120 GB/s,column tile 上 affine-4bit gate/up 0.093ms vs 0.208ms(MoE.h L72-73);Q5K/Q8 coda 0.234ms vs 0.363ms(MoE.h L77-78);`column_dot_rows` 逐行单 chain 又省 12%(gguf_column_tile.h L88-93,0.169 vs 0.193ms)。
- **MOE_MMA_SPLIT=2**(MoE.h L88-97):gu tile 的列按 K 拆 2 份给两个 threadgroup,实测 3 行 cycle 11.39(4 拆)/11.16(2 拆)/12.04(8 拆)ms——K-split 并行度本身就是 M1 Max 上的可测收益。

**我方**:n==1 与 n>=2 走同一个 32-lane 一行 GEMV(codecs L3842-3853),expert 内 K 方向**无任何 split**;gu grid 144×n_uniq 个 256 线程 TG 看似多,但单 expert 内 DRAM 延迟隐藏全靠 TG 数量——对方的实测表明这不够(所以才发明 MOE_MMA_SPLIT)。

**影响方向**:verify M=2..4(D-cut 后的常见行数)时几乎每个 expert 都是 1-2 行 tile——**恰好是采纳 D-cut 后我方的主工况**,对方在这条工况实测快 ~2x(0.093 vs 0.208ms/层)。
**质量风险:低-中**——column chain 与 MMA 求和顺序不同,对方接受 batch-dependence 并用 grouping atomics 固定 tile 顺序兜底(moe_expert_slab.h L6-19);我方可固定成单一自洽平面。**难度:中**——`column_dot_rows` 形状与我方 sk_w13 相近,缺的是"≤2 行 column / ≥3 行 MMA"分派器与 chain 一致性设计。

### D3. MMA stage 布局:stride-40 反 bank-conflict + 双缓冲单 barrier vs 我方 stride-32 双 barrier —— 收益中,是移植 MMA 时必须带的几何

**对方**:`gguf_mma_tile.h` L24-27:`kStride = kStep + 8 = 40`(halfs),"a fragment's 8 columns hit distinct banks"——显式非 2 幂 stride 规避 bank conflict;per-column 系数共享 staging 的对照实测在同文件 L120-123(0.38/1.0ms vs 0.46/2.2ms on M1 Max);prefill tile 双缓冲舞台、**每步一个 barrier**(L196-244 注释"one barrier per step suffices"),且 `accumulate` 显式软件流水"loads the next step's weights before the multiply"(L120-121)。

**我方**:`ink_moe_gu_sk23_mma` 的 `sW[256*32]`/`sA[16*32]`(L4376-4377)全部 stride-32 half(64B,2 的幂)——教科书式 bank-conflict 形状;`ink_linear_bf16_mm8`(L276-277)、`ink_linear_bf16_mm`(L401-402)、`ink_linear_sk6_mm8` 同形状;每 32 输入步**两个 threadgroup_barrier**(L4414/L4432),无跨步流水。

**影响方向**:不改一字节 DRAM 流量,纯 SMEM 吞吐/占用率,对方对照量级 ~1.2x on MMA tile。
**质量风险:零(pure layout);难度:低(stride 常数)/中(软件流水)**。

### D4. dense decode 的 Apple7 平面:F32 register-tile MMA + Table16 激活表 + 激进 K-split,我方逐行 GEMV 无 K-split —— 收益中(verify 的 trunk 窄投影)

**对方**:Apple7/8 dense decode 走 register tile 的 **F32 实例**(`KernelSelection.cpp` L188-204;`linear_gguf_sgmatrix.metal` L29-36:权重 exact half/fp32、激活 exact fp32,"replaces the staged MMA tile, whose per-element dequantization through threadgroup memory bounds MLX 4-bit decode"):
- **Table16 fp32 激活转置表**(`Gguf.h` L56-64 + `gguf_sgmatrix.h` L44-58):激活由生产方写一次成 X^T 布局(zero-point seeds/sums 都预算好),kernel 内不再按行从 device 重读 x。
- **K-split 激进**:`kApple7AffineRegisterLaw`(KernelCalibration.hpp L301-305)partitionInputs=1024、maximumSplits=16、resident=12 TG/core;`kMmaTiers{{24,512}}`(L286-292)注释是 M1 Max 实测:Q4_K 5120x17408 S8 0.369ms vs S4 0.433ms、17408x5120 S4 0.331 vs S1 0.353——**K-split 在 Apple7 上是 10-30% 级实测收益**。split_reduce 用 device-scope fence + atomic arrive,求和顺序固定逐位确定。

**我方**:verify M=2..8 的 dense trunk 全部走 `ink_linear_q8row_mv`/`_bf16_mv`/`_sk_mv`(`runner` push_linear L1487-1561;注意 `FMT_S6 mm8` 被 `is_apple10` 闸掉,Apple7 上 unembed 也回落逐行 GEMV)。几何:1-2 行/SG、每 SG 串行扫完整 K、**无 K-split**、x 按行从 device 直读。N=2304-4608 的窄投影 grid 只有 72-288 个 TG——对方校准要求 ~12-24 TG/core × 32 核 = 400-768 TG 才填满,**窄投影只有 1/3 甚至更低**。unembed(N=200k)无此问题,这与"观测上 trunk 窄投影的利用率空洞藏在逐层串行链里"一致。

**影响方向**:dense trunk 字节不变(Q8_ROW 已是字节下限),收益全在窄投影的波前填充;48 visit × 每层多个窄投影叠加,是 verify 边际 ~5-9ms/row 利用率空洞的主要候选成分之一。
**质量风险:中**——K-split 改变求和顺序;tree-verify 要求 M=1 与 verify 行 bitwise 一致,**必须 M=1/verify 同平面一起切,这是全清单唯一需要 numerics 决策的差异**。**难度:中**(保守版只做 split-reduce 不动 Table16)。

### D5. tile 高度含 24 行档 —— 收益小-中,作为 D1 附带项

**对方**:decode MMA tile 高度 8/16/24/32,24 行档有 M1 Max 实测依据(`KernelSelection.cpp` L213-215:17-24 行的 chunk 在 32 行 tile 上 330ms vs 24 行 260ms);MoE 侧 `moe_mma_live_rows` FM=3 档同理(L101)。
**我方**:verify 行数 ≤8,24 行档直接相关性在 prefill/宽 batch;原则是"tile 高度贴着 live rows 走",与 D1 同源。单独做无意义。

### D6. attention:Apple7/8 强制 register tile + split 数动态补到 ~32 TG/core —— 收益小-中(仅长 history)

**对方**:`ExecutionPlans.hpp` L88-90"Apple7/8 have no bfloat arithmetic: their prefill and verify attention run the register kernels";`PagedAttention.cpp` L143-160:`tiles × splits × kvHeads ≈ 32 × gpuCores`。
**我方**:`runner` L2726 `splitk_min_p = is_apple10 ? 64 : 256`——方向一致但更保守(固定 8 路、pos≥256 才启用)。SWA-1024 下长 history verify 才拉开差距。**零质量风险(已有固定顺序 reduce),难度:低**。

### D7. 不构成差异/已排除项(防止误移植)

- **128 行 prefill tile multiples**(`IS-internals` Prefill and decode scheduling 节):是 prefill 命令打包对齐(ANE/128 行 tile),decode 路径无此物,与本差距无关。
- **MPP/matmul2d**:对方明确 M1 Max 上"stall the GPU for minutes"(gguf_mma_tile.h L11-13);我方 `is_apple10` 闸门正确。**反向结论:任何"在 Apple7 上启用 MPP"的想法应直接否决。**
- **int8 activations/queries**:Apple10+ 专属,Apple9/7 实测更慢(KernelCalibration.hpp L239-244),双方都不用,无差异。
- **byte-LUT dequant**(nano T2):已结案——我方 constant-memory LUT 更便宜,SQ-10 codec 布局不兼容(nanoattention-harvest §4b)。
- **跨 TG 原子融合 MoE**:我方 INK_MOE_FUSE 0.44x 实测否决(q30);对方也不做跨 TG 同步(静态 tile 表 + indirect dispatch)——殊途同归,非差异。
- **256 线程/TG 本身不是 Apple9+ 误配**:对方 prefill MMA 128 线程、decode MMA 64 线程、column 256 线程——差异在 TG 数量 × K 方向拆分,不在单 TG 尺寸。

## 2. 回答 (a):我方是否有 Apple9+ 硬编码几何在 Apple7 上掉 occupancy/spill?

**没有"硬编码 Apple9+ 特性导致 Apple7 退化"的直接证据**——MPP/mm8-unembed/int8 全被 `is_apple10` 正确门控(`runner` L383、L1561、L2089、L2315、L2726、L2943)。但有三处**几何假设源自 Apple10 调优、从未在 Apple7 重新校准**的次级问题:

1. **门控造成平面缺失**:`runner` L1561 `FMT_S6 && M in [2,8] && is_apple10` 才用 `ink_linear_sk6_mm8`——Apple7 上 unembed verify 行回落逐行 GEMV。unembed 是字节主导(358MB/tok)影响小,但方向是"Apple7 的 simdgroup-MMA 路径从未被尝试",而对方证明它是 Apple7 主力。
2. **校准常数全部来自 M4/M5 Max**:`ink_linear_bf16_mv1` 注释"peak M5 Max BW"(codecs L220);verify 成本模型注释"Apple M5 Max measured"(runner L5222);`mpp_moe_min_m = is_apple10 ? 10 : 16`(L2943)的 16 是回退拍值非测量值。`ink_moe_gu_sk23_mm` 的寄存器重量形态(ag/au 各 8 累加器,codecs L3866-3913)按"registers pinned"的 M4/M5 假设写,**Apple7 上是否 spill 静态不可判,列为待测量项**(占用率若掉,直接影响 D1/D2 的真实收益上限)。
3. SIMD 宽度 32 在 M1-M5 一致,安全;`sW[256*32]` 16KB 在 Apple7 的 32KB TG memory 限制内,**但 256 线程大 TG 的 2 TG/core vs 对方 64 线程小 TG 的 10-24 TG/core 差一个数量级**——不是溢出,是粒度错配(见 D4)。

## 3. 回答 (c):verify 窗口 expert 读取策略逐项对比

| 维度 | 我方(生产路径) | InkSplash Apple7/8 | 出处 |
|---|---|---|---|
| 分组 | counting-sort 按 expert(ink_moe_plan),等价 | grouping kernel 打包 tile 表 | runner L3100-3112;IS MoE.h L36-43 |
| 权重字节 | 每 expert 每 visit 一遍(去重生效) | 同(每 tile 一遍,tile 内多行共享) | 双方相同——字节下限一致 |
| tile 内行共享 compute | gu 8 行/批、dn 2 行/批,行间独立 FMA 链 | MMA FM=1..4 自适应,B 片段一次加载喂全体行 | codecs L3861/L5587;IS moe_gguf_mma.metal L94-103 |
| 1-2 行 tile | 同路径(32-lane 单行 GEMV) | column-GEMV 逃逸(无 barrier)+ MOE_MMA_SPLIT K 拆 2 | IS MoE.h L58-97;gguf_column_tile.h L9-16 |
| 激活 x 读取 | 每行每 lane 从 device 直读 | tile 内 MMA 复用 threadgroup 舞台行块;column tile 16B 对齐读、行间共享 cache | codecs sk_w13_chunk_mm;IS gguf_mma_tile.h L64-81 |
| K 方向并行 | 无 split(expert 内) | MOE_MMA_SPLIT=2(gu、4bit 格式) | IS MoE.h L88-97 |
| numerics 契约 | M=1 与 verify 同平面(逐行 GEMV 一致) | 接受 batch-dependence,grouping atomics 固定 tile 顺序兜底 | IS moe_expert_slab.h L6-19 |

## 4. 移植优先级汇总(预期收益排序)

| # | 差异 | 预期收益方向 | 质量风险 | 难度 |
|---|---|---|---|---|
| 1 | D2:稀疏 tile column-GEMV + gu K-split(MOE_MMA_SPLIT=2) | verify M=2-4 expert 层 ~2x(对方实测 0.093 vs 0.208ms/层);直击 D-cut 后主工况 | 低-中(numerics 平面决策) | 中 |
| 2 | D1:live-row 自适应 MMA tile + 每 expert 单遍流 | verify M=4-8 expert compute 摊薄;消 dn 2 行批 ×4 FMA | 低 | 中高(六成已在 INK_MOE_MMA 实验内核) |
| 3 | D4:窄投影 K-split(q8/sk GEMV + split-reduce) | 48-visit 窄投影波前填充,10-30%/投影(对方 M1 Max 实测) | 中(必须 M=1/verify 同平面一起切) | 中 |
| 4 | D3:stride-40 + 双缓冲单 barrier(移植 MMA 时必带) | SMEM 吞吐 ~1.2x on MMA tile | 零 | 低 |
| 5 | D6:attention splitk 阈值动态化(32 TG/core) | 长 history verify only | 零 | 低 |

**一致性检查**:不与 nanoattention-harvest §4b(字节下限不可约、tile 表移植降级)冲突——这里移植的不是字节共享(已有),而是 **compute 形态**(MMA 摊薄 + 稀疏 tile 逃逸 + K-split 波前),正是 §4b 留下的 "~5-9ms/row 利用率/串行化空洞"的 kernel 层成分。串行 dispatch 链(48-visit 相位 barrier)属调度层,不在本审查范围,仍是并行第一优先级(T4 single-sync/concurrent-encoder)。

## 5. 关键源引用索引

我方:
- `strata-fork/engine/src/inkling2/metal/ink_metal_codecs.metal`:L220-262(bf16 GEMV)、L265-308(mm8 staging)、L2347-2461(sk_mv)、L3830-3916(gu_sk23_mm 8 行批)、L4348-4659(实验 MMA,固定 16 行、stride-32 舞台)、L5540-5674(dn_sk23 2 行批)
- `strata-fork/engine/src/inkling2/metal/ink_metal_runner.h`:L383(is_apple10)、L1487-1600(push_linear 分派)、L1561(S6 mm8 apple10 门)、L2726(splitk_min_p)、L2943(mpp_moe_min_m)、L3179-3196(INK_MOE_MMA 默认关)、L5222-5247(M5 Max 校准注释)

对方:
- `inksplash-m1/runtime/metal/DeviceCapabilities.hpp` L7-13(GPU 类划分)
- `inksplash-m1/runtime/ops/KernelCalibration.hpp` L129-133(simdgroupMma)、L286-305(kMmaTiers/kApple7AffineRegisterLaw)、L312-333(kApple7Projection)、L377-383(行选择)
- `inksplash-m1/runtime/ops/KernelSelection.cpp` L171-215(MMA prefill/24 行档)、L320-326、L360-385(selectMoe、kMmaRoutesPerExpert=6)
- `inksplash-m1/runtime/metal/kernels/common/gguf_mma_tile.h` L11-27(契约/stride-40)、L120-146(accumulate 流水)、L196-280(prefill 双缓冲)
- `inksplash-m1/runtime/metal/kernels/shared/moe_gguf_mma.metal` L94-131(live rows/column 逃逸)、L200-260(gate/up 单遍)
- `inksplash-m1/runtime/metal/abi/MoE.h` L58-97(column tile 判据、M1 Max 实测数字、MOE_MMA_SPLIT)
- `inksplash-m1/runtime/metal/kernels/common/gguf_column_tile.h` L9-40、L88-93(行独立 chain 实测)
- `inksplash-m1/runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal` L29-36(F32 实例)
- `inksplash-m1/runtime/metal/abi/Gguf.h` L16-64(tile 几何常数、Table16)
- `inksplash-m1/runtime/ops/PagedAttention.cpp` L143-160(attention 32 TG/core)
- `inksplash-m1/docs/internals.md` Kernel selection/GGUF tiles 节(wave law、dispatch 融合 16-56%)
