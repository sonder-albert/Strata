# llm.asm `02-baremetal-os` 审计报告 — 对 Strata Metal 推理的可移植性

- **来源**: [github.com/alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)，clone 于 `/tmp/llmasm-audit/llm.asm` @ `c0372a5e255bcbebd15d56d469c97ef58cc9cb0a`
- **性质**: 纯阅读研究。未改生产代码，未运行权重进程
- **审计对象**: `02-baremetal-os/`（boot/runtime/kernel/smp/drivers/fbcon/cpupm/uefi_loader）+ 实际推理核心 `shared/`（matmul/matmul_sse2/transformer/ctxshift/math/threads/constants.inc）+ 权重导出 `scripts/ASMBIN_V3.md`、`scripts/export_weights.py`
- **结论先行**: 该仓库的"极致"在于**零抽象的极致流式读取**与**少分配、少拷贝、少同步**。我们在 Strata Metal 上已有同类设计（mmap→NoCopy、单 command buffer、多根 fused dispatch），所以**大部分技术是"已经命中"而非"新增收益"**；真正新增的只有对齐验证和 KV 池化纪律两条低成本线索。

---

## 1. 技术清单与可移植性 verdict

| # | 技术（原仓库做法） | 原环境前提 | M1 Max + Metal 移植形式 | 对 DRAM-bound decode 的预期收益 | verdict |
|---|---|---|---|---|---|
| 1 | **零拷贝权重绑定**：整文件 mmap → `newBufferWithBytesNoCopy` | baremetal 物理 RAM 常驻 | **已实现**：`ink_metal_common.h` mmap `.strata` 全量 + sec1/sec4 NoCopy；GGUF_RAW experts 单独 anonymous mmap arena | 若已做则 0；缺则省一次 GB 级拷贝 + 省几秒启动 | **ADOPT（已完成，验证即可）** |
| 2 | **64B 对齐 tensor 起始 + 行 stride**：`.asmbin` 头 256B、tensor 64B-aligned、行 stride 整数对齐 | 自定义格式可控 | Metal buffer/kernel 读 burst 对齐 | 中：权重流 2.1–2.8 GB/token 是主瓶颈，对齐差 → cache line 浪费 + DRAM burst 衰减 | **参考→可能 ADOPT**：loader 未显式校验 64B 对齐（仅页对齐 chunking），需先验证再决定是否强制对齐 |
| 3 | **量化激活一次**：`quantize_x_q8_0` 在进 matmul 前一次性写 L1D scratch，整条 matmul 链共用 | x86 L1D scratch 可控 | Metal：检查是否每层 matmul 前重复量化 activation | 小：若已 fused 则 0；若有多余 dequant/quant kernel 则省 dispatch 数 | **参考**：Metal 侧未见 per-matmul 重复量化模式，activation 量化已融入 fused dispatch |
| 4 | **行主序 Q8 布局** `[K int8][K/32 fp16 scales]`，row stride 2176B（K=2048） | AVX2 `vpmaddubsw` 需要连续 int8 行 | Metal coalescing 与 CPU 不同；Strata 已用 SF4/NVFP4 更激进 | 低：权重字节数已是 4-bit 级，行内布局收益被 quantization 压缩 | **参考**：布局思想对，具体 format 不照搬 |
| 5 | **软件 prefetch 下一行**：`prefetcht0` 在 GEMV 行间预取 | x86 有显式 prefetch 指令 | Metal 无显式 prefetch；靠 threadgroup 内访问模式 + `memoryBarrierWithScope` 隐式 | 负向结论：Metal 上不可移植，且 GPU 硬件 prefetcher 已覆盖 streaming | **不适用** |
| 6 | **2 MiB huge page identity map** | x86 page table + 自管 MMU | Metal buffer 不暴露 hugepage；M1 统一内存 TLB 压力小 | 低：2–3 GB 权重流对 TLB 影响有限 | **不适用/参考** |
| 7 | **分页 KV block 池 + 复用前清零**：`KV_BLOCK_SHIFT=5`→32 tok/block，pool 全局共享，`CTX_KV_BLOCK_BYTES` 固定块，**zeroed before reuse** | 自定义 paged allocator | Metal：`MTLBuffer` 子分配或多个 fixed-size buffer pool；SWA ring 已有 | 中（长上下文）：KV 流量占比小，但长上下文 attention 会放大；清零纪律防脏数据 | **参考→ADOPT（长上下文场景）**：当前 `swa_ring=1024` 已是 ring，但 paged block 池 + zero-on-reuse 未见 |
| 8 | **显式 KV 行预取**：`KV_PF_ROWS=16`，GQA attention 通过 block table 提前 16 行抓 KV | 分页 block table 破坏硬件 prefetch，需要软件补偿 | Metal：检查 SWA ring / KV layout 是否同样破坏 coalesced prefetch；若是，可在 kernel 内调访存顺序 | 仅当 attention 成为瓶颈时有效；当前 decode KV 流量占比小 | **参考**：先确认 attention 是否真 bound，再决定是否值得加 SW prefetch hint |
| 9 | **cache-line 隔离 completion 数组 + 静态 4-row 对齐分区** | x86 SMP spin barrier | Metal：dispatch grid sizing 对齐 SM 数 / DRAM channel；避免 false sharing 类 dispatch 尾延迟 | 小–中：若 dispatch 间负载不均会拉长尾延迟 | **参考**：映射为"dispatch grid 静态分区对齐硬件并行度" |
| 10 | **prefill 分块后 `transformer_forward_batch`**：大 batch 切块保证 bit-identical | CPU GEMM 需控制中间精度 | Metal prefill kernel 已有 auto-slice 逻辑 | 对 decode 无直接收益；对 prefill 质量一致性有意义 | **参考** |
| 11 | **in-place KV slide/turn-drop**（`ctxshift.asm`）：paged strip + RoPE rollback，不移动整块 | 自定义 KV 布局允许原地 strip | Metal：ring buffer 索引或 offset 调整；长上下文特性 | 仅长上下文/多轮对话场景 | **参考（特性向）** |
| 12 | **arena bump alloc + 启动期 page-touch**：`sys_mmap_anon` 对齐零页 bump 分配；`munmap` no-op 但靠 alloc hygiene | baremetal 无 OS allocator | host 侧：启动时 parallel page-touch 已在 `ink_metal_common.h`（`pg=16384` touch loop） | 启动可靠性 + bench 稳定性；对 decode 吞吐 0 | **参考（已部分实现）** |
| 13 | **cpupm MSR / 纯 x86 汇编 / IDT/PIC/SMP init / VGA/COM** | baremetal x86 | 无对应物 | 0 | **不适用** |
| 14 | **spin-then-block 等待**：`threads.asm` 混合自旋→futex；completion array cache-line 隔离 | x86 用户态线程 | Metal：`mtl_rt.mm` 已有 `STRATA_METAL_SPIN` 20ms spin-then-block | 已实现；收益已兑现 | **ADOPT（已完成）** |
| 15 | **SMP 静态 4-row 对齐分区**：确定性切分避免动态调度抖动 | x86 多核 | Metal：dispatch grid 固定尺寸匹配 threadgroup 数 | 小：减少 dispatch 尾部不均衡 | **参考** |

---

## 2. 明确剔除（不浪费篇幅）

以下技术**纯 x86/baremetal 特有**，对 Metal+Apple Silicon 无可移植形式：

- `boot.asm` / `uefi_loader.asm` / `kernel.asm` 的 IDT、PIC、GDT、SMP bootstrap
- `cpupm.asm` 的 MSR 直接读写（Metal 无对应暴露）
- `fbcon.asm` / `drivers.asm` 的 VGA text mode、COM 串口
- `matmul_sse2.asm` / `matmul.asm` 的 `vpmaddubsw`/`vpmaddwd`/`prefetcht0` 指令级优化
- `smp.asm` 的 x86 原子 barrier 原语（`lock cmpxchg` 等）

---

## 3. 已在 Strata Metal 中命中的设计（避免重复造轮子）

| llm.asm 技术 | Strata 对应实现 | 状态 |
|---|---|---|
| 零拷贝权重 | `mmap` → `MTLBuffer newBufferWithBytesNoCopy`（`ink_metal_common.h` ~493–524, ~744–804） | ✅ 已实现 |
| 单 command buffer + fused dispatch | `run_graph` 单 encoder + `memoryBarrierWithScope`（`mtl_rt.mm` ~459） | ✅ 已实现 |
| spin-then-block | `STRATA_METAL_SPIN` 20ms spin（`mtl_rt.mm`） | ✅ 已实现 |
| activation 量化一次 | fused dispatch 内融入，无 per-matmul 重复 quant kernel | ✅ 已实现 |
| 元素级 kernel 融合 | `ink_attn_res_mix_norm`, `ink_ctrl_cat_rms`, `ink_rms_norm`, `ink_sconv4_*`, `ink_qkvr_fused` 等 | ✅ 已实现 |
| 量化查表 | `INK_SF4_TGLUT` threadgroup SRAM fp4 LUT；`ink_mpp_sf4_to_f16` NVFP4 E2M1+E4M3 | ✅ 已实现 |
| MoE 融合 | fused MoE + `simdgroup_matrix` MMA kernel（`ink_metal_mpp.metal` ~3602） | ✅ 已实现 |
| SWA ring buffer | `swa_ring=1024` | ✅ 已实现 |

---

## 4. Top-5 可执行清单（按收益/成本排序）

| 排名 | 行动项 | 预期收益 | 成本 | 依据 |
|---|---|---|---|---|
| **1** | **验证并强制 `.strata` tensor 64B 对齐**：检查 `export_weights.py` 输出格式 + `ink_metal_common.h` loader 是否保证每个 tensor body 起始 64B 对齐；若否，在导出端补齐 padding 或 loader 端校验 | 中：权重流 2.1–2.8 GB/token 是主瓶颈，DRAM burst 效率直接影响 decode 带宽利用率 | 低：纯 loader/export 校验，无 kernel 改动 | llm.asm `.asmbin` 明确 64B 对齐 tensor + 行 stride；我们目前只验证页对齐 chunking，未验证 tensor 级对齐 |
| **2** | **审计 decode dispatch 链中是否存在冗余 dequant/quant kernel**：对照 llm.asm "activation quantize once" 原则，检查 `ink_metal_runner.h` dispatch list 是否有多余的 weight dequant → activation re-quant 回环 | 小–中：每省一个 dispatch 省一次 kernel launch + 可能的中间 buffer 写读 | 低：纯代码审计 + dispatch 计数 | llm.asm 在 matmul 前一次性量化 activation 到 L1D scratch；我们已 fused 但需确认无遗漏路径 |
| **3** | **KV/SWA 引入 paged block 池 + zero-on-reuse 纪律**：当前 `swa_ring=1024` 是 ring，但 paged block 分配 + 复用前清零未见；对长上下文/多轮对话，脏 KV 数据会导致 attention 读到无效值 | 中（长上下文）：KV 流量占比小但长上下文会放大；清零纪律防正确性 bug | 中：需设计 buffer pool + 生命周期管理 | llm.asm `KV_BLOCK_SHIFT=5` + pool 全局共享 + `CTX_KV_BLOCK_BYTES` fixed + **zeroed before reuse** |
| **4** | **decode dispatch grid 静态分区对齐硬件并行度**：参考 llm.asm 4-row 对齐静态分区，检查 Metal dispatch 的 threadgroup 数是否匹配 M1 Max 的 SM 数 / DRAM channel 数；若 dispatch 尾部不均衡，考虑固定 grid 尺寸 | 小–中：减少 dispatch 尾延迟，提升 bandwidth 利用率稳定性 | 低–中：需 profiling 确认 dispatch 不均衡是否真实存在 | llm.asm 用确定性 4-row 对齐分区避免动态调度抖动；`mtl_rt.mm` 已有 `run_graph_range`/`run_graph_seg` 变体可复用 |
| **5** | **bench 卫生 + `INK_EARLY_FLUSH`/`INK_EF_PROF` A/B 评估**：llm.asm 的 arena bump alloc + page-touch 启动纪律启发——确保 bench 环境无后台干扰，用 `powermetrics` 确认 DRAM 带宽基线，用已有的 `INK_EARLY_FLUSH`/`INK_EF_PROF` 做 flush 策略 A/B | 间接：提升测量可信度，使上述优化的真实收益可观测 | 低：纯 bench 流程 | llm.asm `cpupm.asm` MSR 读写虽然不可移植，但其"控制变量"思想适用于我们的 bench 卫生 |

---

## 5. 诚实结论

`llm.asm` 的 `02-baremetal-os` + `shared/` 展示的是**"极致流式读取"**哲学：权重常驻、激活量化一次、分配极少、同步极简。这些原则我们在 Strata Metal 上**已经大部分命中**。该仓库的真正增量价值在于：

1. **对齐纪律**（64B tensor + 行 stride）——我们缺验证，值得补；
2. **KV 池化 + 清零纪律**——长上下文场景的正确性保障；
3. **"先量化再计算"的顺序纪律**——值得审计确认无遗漏。

其余技术要么已实现，要么因 x86/Metal 架构差异不可移植。**不要指望从中找到 decode 吞吐的 step-change**；预期收益集中在对齐优化和长上下文稳定性，而非单 token 延迟。
