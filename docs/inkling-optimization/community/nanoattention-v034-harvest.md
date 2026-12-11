# nanoattention v0.3.4 技术收割清单 — 面向 strata Metal 引擎的移植评估

来源:`/tmp/nanoatt-probe2`(github.com/justrach/nanoattention,浅克隆,HEAD `f90a5e8`,v0.3.4)。
分析日期:2026-12-01。全部为静态源码+文档分析,未编译未运行。

## 0. 先校准两个叙事

**107→152 tok/s 的真正构成。** v0.3.2(107.9)→ v0.3.3(149.8,+38.9%)→ v0.3.4(152.2,+1.6%)。
这个提升**几乎全部投机路径内部**:同一份 eval 里 base(non-spec)decode 一直在 55-60 tok/s 没动。
驱动因子是两个:`mean_step`(平均每 cycle 接受 token 数)从 4.18 涨到 4.70(+12%),加上逐 cycle 成本下降
(verify 侧 MMA 化、MoE 分组平铺、draft 侧 Q8 化)和 host 往返消除(v0.3.4 single-sync)。
对我们 M1 Max 的直接推论:**这些技术不改变 M=1 地板(我们已确认 31-33 tok/s 是 SQ-10 DRAM 地板),
它们的价值全部在 verify 窗口(M=2..8)和 host/GPU 流水线上** —— 恰好是我们 dspark/tree 路径目前
expert scatter ~15ms/row 的痛点所在。

**硬件无关性基本成立。** 除两处 M3-Ultra 专属门槛(two-head KV reuse 只在 ≥16K resident、GQA8 全局层
自动启用;ICB replay 实验)外,所有 kernel 几何都是 compile-time 常量,M1 Max(Apple7)可直接编译。
真正要注意的是 M1 Max 带宽只有一半,所以 verify 窗口的字节节省收益在 M1 上相对**更大**,
而 occupancy 类收益相对更小。

## 1. 技术清单(按预期收益排序)

### T1. AngelSpec D-cut 自适应 verify 深度截断 —— 收益大,难度低
- **机制一句话**:draft 侧 kernel(`df_top16_part/merge/select_path`)顺手输出每个 proposed token 的
  post-selector top-1 softmax 置信度 c_t;host 端维护 EMA(α=0.25)校准的 t_draft 和 t_verify(r) 曲线,
  每 cycle 计算存活率 surv[k]=surv[k-1]·c_k^γ 和期望效用 U(r)=Σsurv,选
  r* = argmax U(r)/(t_draft+t_verify(r)),直接砍掉低置信尾巴。
- **瓶颈**:MoE 目标的 verify 成本随行数近线性增长(nano 实测 r=1 16.8ms vs r=8 45.6ms = 2.72×),
  而尾部置信度低的行几乎必然被拒 —— 固定 r 在浪费 verify 算力。
- **移植难度**:**低**。纯 host 逻辑 ~80 行(`dflash2.zig` DCutState L177-260),置信度只需要 draft
  unembed 后顺手读 top1 softmax 概率。我们的 tree-verify 是 GPU verify,接入点是 host 侧决定本 cycle
  提多少行。training-free,token-identical 不影响(被拒的行本来就不在输出里)。
- **注意**:γ=1.0、verify_ms 初值用 ratio 表 {0.598...1.000}×base_8,首次观测后自校准;
  `NANO_DFLASH_DCUT_RMIN` 可设下限。README 声称这是"every workload improves"的主要因素之一。
- **源**:`src/mega/dflash2.zig` L177-270(DCutState),`src/mega/dflash2.metal` `df_top16_part` L1593/
  `df_select_path` L1916,`src/mega/knobs.zig` L75。
- **收益预估**:**大**。我们 verify M 固定时 expert scatter 15ms/row 是纯浪费当行被拒时;
  nano 的 mean_step 4.18→4.70(+12%)大部分可归因于此(配合 v0.3.3 recalibrated curves)。

### T2. Hoisted grouped MoE NVFP4/MXFP8 decode —— 收益大,难度中高
- **机制一句话**:一个单-TG kernel(`mk_route_topk_group_tiles`,256 线程)融合完成 sigmoid top-k 路由
  (含 correction bias、deterministic tie-break、renorm)**和** counting-sort 按 expert 分组,产出
  compact tile 表(tile_e/tile_r:每个 tile = 一个 expert × 1..4 个命中它的 (row,slot) 路由);
  后续 decode kernel 按 tile 调度,**每个 distinct expert 的权重只读/解一次,同时喂 n_cur 个 accumulator**。
  NVFP4 dequant 用 **byte-indexed LUT**(256 项 half2 fp4-pair + 256 项 half e4m3 放在 threadgroup memory),
  完全替代位运算(`mk_fp4_pair_h2_lut`/`mk_e4m3_h_lut`)。
- **瓶颈**:verify M 行时朴素实现每行独立读 expert → 同一 expert 重复从 DRAM 拉权重。
  rows=8/top_k=8 时 64 个路由撞到 ~64/128 distinct(实际更少),共享后 expert 字节流接近去重下限。
  这正是我们 M1 Max 上 verify 边际 ~15ms/row 的成因。
- **移植难度**:**中高**。我们已有 `ink_moe_fused_sk23` 的 park/drain 原子协议(已验证正确但 AGX 风险设计),
  而 nano 的方案**完全不同且无跨 TG 同步**:静态 tile 表 + 每个 tile 独立 SIMD/sub-SIMD 组,零原子零排序 —
  与 megakernel-zoo 的 slots-of-N 设计同族(那边实测 16 行 -5.6%)。LUT dequant 部分独立可拆,
  megakernel-zoo 实测 32.6→30.4ms@16rows。注意 nano 的 NVFP4 布局是原始 checkpoint 格式
  (interleaved nibbles + e4m3 scales 每 16 元素),与我们 SQ-10 的 SF4 转码不同 ——
  若走 nvfp4 原生 PR 这是直接参照;若留在 SF4,LUT 思想依然适用(e4m3 scale LUT 通用)。
- **细节**:up 用 16-lane sub-SIMD(每 SIMD 2 pair=4 行),down 用 8-lane sub-SIMD;
  `mk_moe_finish_tiles<2u>` 同时产出 quad(1..4 行)和 pair(1..2 行)两张表,up_nv16 用 pair 表、
  down/mx 用 quad 表 —— 因为 up 的 k 维度短,4 行共享收益被 x 重读抵消。v0.3.3 称 "Hybrid Dual-Table bm=4"。
- **源**:`src/mega/inkling_fast.metal` `mk_route_topk_group_tiles` L5153、`mk_expert_grouped_up_nv16_pair_impl` L2900+、
  LUT 表 L1685-1900、`mk_expert_combine_mm_bf16` L5199;常量契约 `src/mega/inkling_plan.metal`。
- **收益预估**:**大**(verify 路径)。这是 107→152 中逐-cycle 成本下降的主件之一,
  且与 megakernel-zoo 独立证据交叉验证。M=1 无收益(distinct=全部)。

### T3. 统一 rows=1..8 direct-read BF16 MMA verify 线性层 —— 收益大,难度中
- **机制一句话**:rows≤8 的所有 verify GEMM(QKV、o、gate/up、down、unembed)用 simdgroup_matrix
  8×8×8 MMA,**权重 fragment 直接从 device memory `simdgroup_load` 进 MMA,不 staging**;
  行数 1 和 2..8 走**同一个 kernel、同一 accumulation 顺序**(不足 8 行零填充进 threadgroup tile),
  因此 rows=1 base 与 rows=8 verify 的 FMA 顺序逐位一致。
- **瓶颈**:(a) verify 窗口 GEMV 化带宽浪费 —— 8 行共享一次权重读;(b) **数值一致性**:
  不同行数走不同 kernel 路径就是 accumulation 顺序不同,near-tie argmax 翻转后历史分叉
  (我们 block-verify M>1 misalignment 的同类陷阱;megakernel-zoo 也撞了 MLX mx.matmul 多行路径的同一堵墙)。
  nano 的解法是从一开始就用**一个** kernel 统一,零填充保证位序。
- **移植难度**:**中**。我们 MMA 经验有(fused unembed+topk mm8),但没做 rows-unified。
  关键移植点:unembed `mk_bf16_mma_m8n32_softcap_direct`(softcap tanh 直接做在 epilogue,
  vocab padded 200064);激活 tile 用 bf16 staging(8×72 threadgroup),权重列块 n16/n32 tile。
  注意这个设计的前提是**权重本身是 BF16**(他们 target trunk 是 bf16)。我们 SQ-10 trunk 是 Q8_ROW/SF4 ——
  要么先 dequant 到 bf16(多一遍读,失去意义),要么照 `df_q8_mma_m8n32`(dflash2.metal L2088+)的
  in-kernel dequant 进 threadgroup b_tg 再 MMA。draft 侧 Q8 版本已经给了完整模板。
- **源**:`src/mega/inkling_fast.metal` `mk_bf16_mma_m8n32_direct` L1018、softcap 版 L1044、
  实现 template L940-1005;`src/mega/dflash2.metal` `df_q8_mma_m8n32` L2110+。
- **收益预估**:**大**(对 verify 行成本),但必须绑定 T2 一起做才有意义 —— 单独 MMA 化 trunk 而
  expert 还是 per-row scatter,瓶颈不动。

### T4. Single-sync speculative pipelining(v0.3.4 主件)—— 收益中,难度中高
- **机制一句话**:把 verify(k) + accept + draft-commit(k) + propose(k+1) 编进**一次 Metal wait**:
  accept 由单线程 GPU kernel `df_accept_and_prepare` 在 device 上完成(写 pipe_state:
  kept 数、bonus token、新 ctx_pos),draft 的 KV commit 用 `d2_concurrent` 与 accept 并行,
  下一轮 draft proposal 的 `_dyn` 变体 kernel 直接读 pipe_state 里的 pos/token ——
  host 一个 cycle 只 sync 一次拿最终 token 流,不读 logits 不读 accept 计数。
  ring_cap = sliding_window + block_size 保证投机写不覆盖窗口内活数据(有 Lean 证明)。
- **瓶颈**:每 cycle 2-3 次 host sync(nano 实测 commit→GPU start ~580us + finish→wake ~200us)。
  我们 tree 路径 accept 已在 GPU,但 draft/verify 之间的 host 协调仍在。
- **移植难度**:**中高**。需要 `_dyn` 参数化(pos/anchor 从 device buffer 读而非 host constant)
  + ring 容量重设计 + accept kernel。机制本身不复杂但是动静脉手术。
- **注意**:`d2_concurrent` 不是 in-kernel overlap,是**新开 MTLComputeCommandEncoder 不插 barrier**,
  让无依赖 kernel 在同一 CB 内并发 —— 安全前提是 host 静态知道依赖关系
  (`exec.zig` 用 `plan.independentLaunches` 做活性分析)。K norm+rope+ringstore 与 V store 并行是最典型用法。
- **源**:`src/mega/dflash2.metal` `df_accept_and_prepare` L952;`src/mega/dflash2.zig` L1778-1805
  (forwardAsync/nextTokenView/finishWaitSplit);`src/mega/gpu.zig` L242;`src/mega/exec.zig` L4190+。
- **收益预估**:**中**。M3 Ultra 上 v0.3.3→v0.3.4 只有 +1.6%,但他们的 host 开销本来就小。
  我们 M1 上 host encode ~0.3-0.5ms/cycle vs GPU 32ms,占比小 —— 收益取决于我们 accept/commit 链路
  目前几次 sync。诚实说:**对我们可能只有小-中**,先量化自己的 sync 次数再决定。

### T5. LoopCD fused dual-unembed —— 收益中(条件性),难度中
- **机制一句话**:`mk_bf16_mma_m8n{16,32}_softcap_loopcd_direct` 用**一次权重 fragment 读**
  (`simdgroup_load(bf, ...)` 一次)喂两个 accumulator(acc_s strong, acc_w weak),
  softcap tanh 和 ss+ω(ss-sw) 都在 epilogue —— dual-unembed 的 DRAM 流量与单次 unembed 相同。
- **瓶颈**:unembed 是 SQ-10 第二大字节流(358MB/tok),naive dual-unembed 直接翻倍。
- **移植难度**:**中**(T3 的增量工作)。但与我们的现实核对:LoopCD pass-reduction 已证 OOD,
  INK_LCD_W=0.3 全深度 speed+quality neutral 默认关。nano 自己 v0.3.1 数据也显示 3p_logits/3p_adaptive
  **打不过** 3p_hidden 纯速度。所以这不是"移植即收益",是**如果**重启 LoopCD logits-adaptive 方向
  (SKILL.md 里 2026-11-28 的方向),这是必备 kernel。
- **源**:`src/mega/inkling_fast.metal` L1100-1270。
- **收益预估**:**中,条件性**。不重启 LoopCD 则为零。

### T6. Q8 draft 权重量化(on-load,group-32)—— 收益中,难度低
- **机制一句话**:draft 全部权重加载时在线量化到 Q8 group-32(`df_quantize_bf16_to_q8`),
  MMA kernel(`df_q8_mma_m8n32`)在 kernel 内 dequant 进 threadgroup half 再 simdgroup_matrix;
  v0.3.3 起默认开(`dflash_quant: 1`)且 6/6 parity 不破。
- **瓶颈**:draft 成本 = 每 cycle 固定开销,draft 权重 bf16→q8 流量减半。
- **移植难度**:**低-中**。我们 s5k draft 已是低配版本;这个证据证明 8bit + group-32 对 draft 完全够
  (verify 保 exactness,draft 只管 propose)。同时反向印证我们 nvfp4-draft 的负面结论:
  不是越狠越好,q8 是质量/速度甜蜜点之一。
- **源**:`src/mega/dflash2.metal` L1984-2326,`src/mega/dflash2.zig` L690-720。
- **收益预估**:**中**。draft 在我们 cycle 成本中占比有限,但难度低,性价比高。

### T7. zero-barrier rmsnorm_rope(_ring_store)—— 收益小,难度低
- **机制一句话**:**"zero-barrier" = 一个 SIMD group 独占一个 (row,head)**,head_dim=128 时
  每 lane 一个 float4,rms 归约是 `simd_sum` 纯 warp 内操作,RoPE pair 交换用 `simd_shuffle_xor(·,16)`
  拿 peer lane 的另一半 —— 整个 kernel 没有任何 threadgroup barrier,grid = ceil(rows×heads/4) 个
  128 线程 TG(4 SIMD)。ring_store 变体顺手把 bf16 结果写进 KV ring。
- **瓶颈**:launch 数(原来 norm/rope/store 三个 kernel)和 barrier 延迟。
- **移植难度**:**低**。我们 rope/norm 是分开的,直接照抄结构即可。注意它要求 dim=128、rot=128
  (full rotation),我们 Inkling 是 partial rope 的话要用 zero-frequency 表技巧(他们 rope op 支持)。
- **源**:`src/mega/dflash2.metal` L1017-1185。
- **收益预估**:**小**。draft 侧微优化,但几乎是免费的。

### T8. batched short-conv ring store + copy_slots4 —— 收益小,难度低
- **机制一句话**:`mk_store_inkling_short_conv_ring_batch` 把 M 行的 conv 输入写 ring 和 taps 卷积
  融进一个 dispatch:行内 back≤r 的 tap 直接从 arena 读**未写 ring 的** in-batch 值(规避行间顺序依赖),
  其余从 ring 读 —— 0-ULP 且行并行无依赖。`mk_copy_slots4` 把最多 6 个 trace slot 的拷贝合一个
  dispatch 并 vectorize float4。
- **源**:`src/mega/inkling_fast.metal` L1547-1610。
- **收益预估**:**小**。纯 launch-count 削减;我们 Inkling shortconv 每 visit 都有, verify M 行时
  确实省 M-1 倍 dispatch,但 conv 本身字节小。

### T9. d2_gate host-behind-GPU 预编码 —— 收益小-中(我们场景待定),难度中,有风险
- **机制一句话**:token k 还在 GPU 上跑时,host 已把 k+1 的整个 forward 编码好 commit 进队列,
  第一个 kernel `mk_d2_gate_packed` 是**单线程** bounded spin(默认 20 万次 atomic load),
  host 读完 token k 后写 gate 字(generation<<20|token),门开后 embed kernel 直接从 gate 字读 token。
  门超时未开 → embed 写 NaN → argmax 哨兵 → host 同步重算(正确性不依赖门成功)。
  消除 commit→GPU-start ~580us 和 finish→wake ~200us 的气泡。
- **与我们 GPU WEDGE 教训的核对**:这个 spin 是 **1 个线程** spin 等 **host 写**的字,
  有 bound,且 host 永远会写(settle 路径),不存在跨 TG 互相等待 —— 与我们 v1 dn-spin 的
  TG-on-TG 无界等待本质不同,**风险低**。但 AGX 上原子 spin 的功耗/调度代价应有实测。
  nano 自己的 decode-hillclimb 里 busy-wait completion(host 侧 spin)被拒绝过(CPU 代价换不来速度),
  不要混淆 —— d2_gate 是 GPU 侧门,host 该睡还是睡。
- **移植难度**:**中**(异步 commit 基建 + 代际字协议 + NaN-redo 路径)。
- **收益预估**:**小-中**。M3 Ultra 每 token GPU 时间 ~17ms,780us 气泡约 4%;
  我们 M1 32ms/token 同气泡约 2.4%,但如果并行 decode 的 host 开销占比更高(CB server 场景)收益放大。
- **源**:`src/mega/decode2.metal` L26-37,`docs/MEGAKERNEL.md` §4a,`src/mega/exec.zig` L4190+。

### T10. GQA4/GQA2 KV 共享 attention —— 收益小-中(长上下文才显著),难度中
- **机制一句话**:一个 TG(8 SIMD)处理一个 (row,kv_head):K/V ring 每个 key 只从 DRAM 读一次,
  寄存器里同时喂 4 个 query head 的 online softmax;长上下文版本(K>16K)进一步 2 个 query head 共享
  一份 K/V 寄存器 tile。
- **核对**:README 没吹 —— target130-hillclimb 实测 16K +10.1%、32K +14.7%,短上下文基本无收益
  (KV 不是瓶颈)。Q4/Q8 更宽的 query 打包被拒(register pressure)。Inkling 是 GQA3(24q/8kv),
  ratio 3 不是 4,几何要重做。**对我们短-中上下文 workload 优先级低**,>8K 才值得。
- **源**:`src/mega/dflash2.metal` `df_attention_gqa4` L1187;`benchmarks/target130-hillclimb.md`。
- **收益预估**:**小**(现在),**中**(长上下文 roadmap)。

### T11. splitk_vec8 / in-TG splitK MMA —— 收益小,难度低
- **机制一句话**:K 方向切 4 段,4 个 SIMD 各算一段 MMA partial,threadgroup memory 里固定顺序归并
  (red[0]+red[1])+(red[2]+red[3]) —— 单 dispatch 完成原本 splitk+reduce 两个 kernel。
- **核对**:平凡但实用。对外层维度小、K 大的 skinny GEMM(如某些 proj)把占用率拉起来。
  我们的 trunk GEMV 已够宽,价值主要在 draft/unembed 边角。
- **源**:`src/mega/dflash2.metal` `mk_bf16_mma_m8n8_intg_splitk` L413。
- **收益预估**:**小**。

### T12. Early async commit + encoder 缓存 —— 收益小-中,难度低
- **机制一句话**:不按 op 等 GPU,而是攒 ~100/600 个 dispatch 就 flush 一次异步 CB,让 GPU 始终有活;
  Metal pipeline/buffer binding 去重(`src/metal.m`)。
- **核对**:我们 host encode 已测得不是瓶颈(0.3-0.5ms vs 32ms GPU),但 **dispatch 边界的 GPU 气泡**
  是我们 45% gap 的主要嫌疑 —— 这个大粒度 flush 思想和 T4 是同一方向的低成本版本。
- **收益预估**:**小-中**,取决于我们是否还有 per-dispatch barrier(他们有;并发改造见 T4)。

### T13. LSA(multi-head learned sparse attention,长上下文)—— 不移植(现在)
- **核对**:`inkling_lsa.metal` 1652 行的 coarse/fine pooling + 选择注意力。README 声称 needle parity true,
  但仔细读:**needle parity 是检索正确性,不是 bit-exact logit parity**——它改注意力模式,是近似方法。
  我们已确认 Inkling 无 indexer/DSA 是 SWA+global 混合,LSA 等于重写注意力语义,属于质量实验不是 kernel 优化。
  短上下文无意义。**不建议投入**,除非长上下文成为目标且接受质量 A/B。

## 2. 负面证据(别踩的坑,nano 已付费)

- **ICB(indirect command buffer)replay 被拒**:CPU 省 10ms/256tok 但 GPU 慢 4%,净负。dispatch 重放不是免费午餐。
- **busy-wait host completion 被拒**:烧一个核换 0.5% 速度,不值(已删除)。
- **Q4/Q8 query 宽度 attention 被拒**:register pressure,87-93 tok/s vs Q2 117。
- **expert tile 1 / 并行 expert-down 组合被拒**:103.48 vs 103.72 tied,更多 dispatch(503→550)吃掉收益。
- **fixed-column INT4 unroll、stripe 打包**:bit-exact 但 slower。微优化陷阱。
- **2-pass 彻底死**:32K needle 0/3,与我们的证据一致,3-pass 是地板,不用再试。
- **speculative ngram 在真实 coding fixture 只有 22.8 tok/s**(接受率 192/2660)—— nano 的 ngram 是
  独立 suffix-match 管线,与 megakernel-zoo 的 merged-verify copy 提案**不是一回事**;我们的 copy-prop
  已按 merged 路线落地,这个负面证据不适用,但要警惕"suffix match 在高熵文本上接受率崩"的普适性。

## 3. 归因分解(诚实版)

| 因子 | 证据强度 | 贡献估计 |
|---|---|---|
| mean_step 4.18→4.70(D-cut recalibrate + Q8 draft 提速使长尾可探) | 强(eval 直接数字) | ~+12% |
| verify MMA 化 + MoE grouped tiles(逐 cycle 成本降) | 中(无单独 A/B 公开) | ~+15-20% |
| draft Q8 化(draft 成本降) | 中 | ~+5% |
| single-sync pipeline(v0.3.4) | 强(版本间隔离) | +1.6-2% |
| host 侧 early-commit/encoder cache | 弱(捆绑在 v0.3.3) | 未分离 |

注意:**没有任何 v0.3.2→v0.3.4 技术提升 base decode**(55-60 没动)。base 侧的提升全部发生在
v0.2.x(Qwegn 六件:expert_fp_lut、expert_compact_tiles、expert_bf16_io、fuse_qkvr_prep、
relative_inline_bias、fuse_merge_norm —— 这些我们多数已有对应物)和 MLX 基线对比上。
对我们来说,这反而聚焦了:**nano 对我们的价值 = verify 窗口工程 + 投机协议工程,不是 M=1 魔法。**

## 4. 如果只做三件事

1. **T2 grouped MoE tiles(pair/quad dual-table)+ LUT dequant** —— 直击我们 verify 边际 15ms/row 的
   expert scatter,有 megakernel-zoo 独立交叉验证,无跨 TG 同步(规避 AGX wedge 教训),
   且是 nvfp4 原生 PR 的直接参照实现。这是唯一"大收益 × 有独立证据 × 架构安全"的交集。
2. **T1 D-cut 自适应 verify 深度** —— 80 行 host 逻辑,training-free,token-identical 零风险,
   在 MoE verify 成本超线性的前提下必然正收益;先做它甚至能为 T2/T3 的效果测量提供更干净的 baseline。
3. **T3 rows-unified MMA verify 线性层(Q8 版,照 df_q8_mma_m8n32 模板)** —— 与 T2 配套解决
   verify 窗口 trunk 部分的带宽共享,顺带用"统一 accumulation 顺序"根除 M=1/M>1 数值路径分叉
   这一类隐患(block-verify 教训)。

刻意不选:T4(single-sync)—— 先量化自己 cycle 内 sync 次数与气泡占比再决定,可能应该做但证据不足;
T5(LoopCD dual-unembed)—— 质量方向未重启,重启时它是第一优先;
T9(d2_gate)—— 收益占比小且异步基建成本不小,排在 T4 评估之后。

## 4b. ERRATA(2026-12-01,Rawls 源码逐行核对后 —— research/moe-tile-gap-analysis.md)

本节推翻 §1-T2 和 §4 的核心归因,以这里为准:

- **T2 归因错误**:grouped tiles / 按 expert 去重**我们已经有**(`ink_moe_plan` binning + counting-sort,
  `sk23_mm` gu 批 8 行共享一遍权重流),且字节层比 nano 的 pair/quad dual-table 更优——nano 把命中 8 行
  的 expert 拆成多个 tile,权重实际流 2-4 遍,那是 M3 Ultra(800GB/s)用字节换并行的取舍。
  实测边际递减(M1→M4 16.3ms/row → M4→M8 8.25ms/row)就是去重生效的直接签名。
- **15ms/row 的正确分解**:~5.7ms/row 是新增 distinct expert 权重的物理字节下限(830MB/row ÷ 145GB/s),
  任何 tile 实现都省不掉;残余 ~5-9ms/row 是**利用率/串行化空洞**(gu→dn 相位 barrier + 48-visit
  串行 dispatch 链),不在 tile 层。
- **LUT dequant 死胡同**:我们已是 constant-memory LUT(比 nano threadgroup 拷贝便宜),
  且 SQ-10 混合 codec 与其 fp4-pair 布局不兼容。
- **`INK_MOE_FUSE` 实测否决**(q30,2026-11-30):fuseoff 30.56 tok/s vs fuseon 13.58 tok/s = **0.44×
  显著回退**,witness 非空——park/drain in-kernel 串行化代价远超相位 barrier 节省。消 barrier 的正解是
  T4 式静态依赖并发调度,不是原子协议。
- **修正后优先序**:**T1 D-cut 第一**(每行边际 ~6ms 物理成本不可约,少提一行省一行,是唯一绕过
  字节下限的路;前置 q53 acceptance-by-position 校准)→ **T4 single-sync/concurrent-encoder 第二**
  (nano 真正领先项;前置 INK_TIMELINE/SEGPROF 气泡量化)→ T3 MMA 第三(字节层 trunk 已摊薄,
  价值在数值一致性而非带宽)。T2 标记为**已完成/勿倒退**。

## 5. 关键源文件索引

| 主题 | 文件:行 |
|---|---|
| NVFP4/MXFP8 LUT dequant | src/mega/inkling_fast.metal L1685-1900(mk_fp4_pair_h2_lut, mk_e4m3_h_lut) |
| fused router+tile builder | src/mega/inkling_fast.metal L5153(mk_route_topk_group_tiles) |
| grouped expert decode | src/mega/inkling_fast.metal L2900+(pair impl),L2773-2860(宏生成全家族) |
| MMA verify 线性层 | src/mega/inkling_fast.metal L940-1060(m8n16/32 direct),L1100-1270(loopcd dual) |
| Q8 draft MMA | src/mega/dflash2.metal L2088-2237 |
| D-cut | src/mega/dflash2.zig L177-270 |
| single-sync accept | src/mega/dflash2.metal L952(df_accept_and_prepare);dflash2.zig L1778-1805 |
| zero-barrier norm-rope | src/mega/dflash2.metal L1017-1185 |
| batched conv store | src/mega/inkling_fast.metal L1547-1610 |
| gqa4 attention | src/mega/dflash2.metal L1187-1490 |
| d2_gate | src/mega/decode2.metal L26-37;docs/MEGAKERNEL.md §4a |
| concurrent encoders | src/mega/gpu.zig L242;src/mega/exec.zig L4190-4242 |
| 版本归因 | README.md L271-430;benchmarks/inkling-eval-v03{1,3,4}.md |
| 负面证据 | benchmarks/target130-hillclimb.md, benchmarks/decode-hillclimb.md, benchmarks/speculative-hillclimb.md |
