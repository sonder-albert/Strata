# nanoattention 内核解剖报告:为 strata CB-server-v2 提供的可移植情报

- 侦察对象:https://github.com/justrach/nanoattention @ `56a44b9`(main,2026-12-03 clone 于 /tmp/nanoattention-ref)
- 对照对象:`/Users/sonder/dageno-modelbench/strata-fork/engine/src/inkling2/metal/`(只读)+ `engine/metal/src/mtl_rt.mm`
- 方法:纯静态阅读,未运行任何权重/GPU 实验。
- **可信度纪律**:该仓库 152 tok/s(以及 134-147 tok/s 区间)数字全部来自 **DFlash2 block-diffusion 投机解码** 的自测报告(`benchmarks/inkling-eval-v034.md`),**非投机基线只有 55-58 tok/s(M3 Ultra,4K 上下文)**,且无人能复现其 v0.3.4 声明。因此本报告把以下内容一律当**设计参考**而非**性能承诺**:标注"声称"的数字不得外推到 M1 Max/strata。代码本身(文件:行号)是事实证据,设计模式是否在我们的硬件上有效仍需自测。

## 0. 一页架构图

模型无关 IR 前端(`src/mega/inkling2_loop.zig`)把 inkling2_loop 降级成「权重表 + 状态表 + 扁平 op 列表」(`docs/MEGAKERNEL.md` §1-2);`plan.zig` 做模式匹配融合成 launch steps;`exec.zig` 把每个 step 编码进**一个 command buffer**;所有张量住在三类地方:
1. 权重 = safetensors mmap 零拷贝包成 `MTLBuffer`(`src/weights.zig:141-148` → `src/metal.m:450` `newBufferWithBytesNoCopy` + `src/metal.m:578` `mmap(MAP_PRIVATE)`),NVFP4/MXFP8 **原格式字节直接进 kernel 解码,永不解包**(`src/mega/packed.zig:42-58`,注释 `packed.zig:1-2` "binds these bytes as-is");
2. 激活 scratch = **单个连续 arena Metal buffer**,所有 tokens/scratch state 以 word 偏移量编址进同一 buffer(`exec.zig:406-431`);
3. KV/conv 持久态 = 每个 state 一个独立 buffer(`exec.zig:417-422`),按 **logical visit**(48 个)而非物理层分配。

---

## a. Decode step 的 command buffer / encoder 组织

### 事实

- **一个 forward(T tokens)= 一个 command buffer**,op 逐个 dispatch 编码进去,默认每个 dispatch 之间插 `memoryBarrierWithScope:MTLBarrierScopeBuffers`(`src/metal.m:519`),encoder 复用、pipeline/buffer 绑定做了去重(`metal.m:520-530`)。docs 原话:"the reference executor issues one dispatch per operation into one command buffer per forward"(`docs/MEGAKERNEL.md` 开头表格下注)。
- 融合后的 inkling.json preset 每 token 仍有 **约 1,259 次 dispatch / 1 次提交**(M3 Ultra 实测 `docs/MEGAKERNEL.md` 末尾表格,`2,436→1,924`/`1,643→1,259`)。即:"megakernel" 是营销词,**不是单 kernel 全模型**,是"单 command buffer 逐 op"。
- **双层 GPU 气泡消除机制**(`docs/MEGAKERNEL.md` §4a):
  1. **d2_gate(核心武器)**:`exec.d2GatedForward`(`exec.zig:4123`)在 token k 还在 GPU 上跑时,就把 token k+1 的整个 forward 编码并 `commitAsync`(`exec.zig:4151/4161` 每 token 2 次 commit),其第一个 launch 是 `mk_d2_gate_packed`(`decode2.metal:26`):**一个 GPU 线程自旋**等待 host 把 `generation<<20 | token` 写进共享内存;embedding kernel `mk_d2_embed_gated` 直接从该字读 token(`decode2.metal:37-66`)。host 侧不等 `waitUntilCompleted`,而是**自旋读 GPU 写回的 argmax sentinel**(`exec.zig:4176` `gpu.spin`,`decode2.metal` 注释 "the argmax word is written about 2us before GPU end time")。gate 超时(give up)→ embedding 产 NaN → argmax 返回 sentinel → host 同步重算,**永不产错 token**(`exec.zig:4184-4199`)。
  2. **early-flush**:`T<=8` 时编码满 100 个 dispatch 先 `flushAsync` 提交一截、满 600 再提交一截(`exec.zig:1254-1259, 1334-1339`),让 GPU 在 host 还在编码后半段时已开工。
- **并发重叠**:`concurrent_scratch` 时 planner 静态分析每个 step 的读写(`plan.zig:234-330` `LaunchAccess`,6 读 6 写位),无写重叠的相邻 step 用 `MTLDispatchTypeConcurrent` encoder 发射、跳过 inter-dispatch barrier(`exec.zig:1297-1304`,`metal.m:615`)。
- **无整条 pass 的单 kernel 融合**——没有 persistent megakernel,文档自己承认(`docs/MEGAKERNEL.md` §8 "Limits":"there is no persistent single-dispatch interpreter")。

### 与 strata 的关键对比(a)

strata 也是「一个 forward 一个 command buffer,逐 dispatch 编码」(`engine/metal/src/mtl_rt.mm:459-520` `run_graph`),甚至默认就是 concurrent encoder。**但 strata 每 token host 阻塞**(20ms spin + `waitUntilCompleted`,`mtl_rt.mm:512-518`),而 nanoattention 用 d2_gate 把**下一 token 的 forward 提前预编码预提交**,GPU 几乎无 idle 气泡。strata 里 `INK_EARLY_FLUSH` 已经抄了 nanoattention 的 early-flush(`mtl_rt.mm:467-477` 注释明写 "nanoattention early-flush, exec.zig:1283-1294"),但 **d2_gate 这个更大的鱼还没抄**。注意他们量的账:commit→GPU 启动约 580µs、GPU 结束→host 被唤醒约 200µs,而背靠背 command buffer 间只隔 0.6µs(`docs/MEGAKERNEL.md` §4a)——d2_gate 消灭的正是这约 780µs/token。在 M1 Max 31 tok/s(约 32ms/token)上占比约 2.4%,但对 CB 的 M=1 fallback 和投机 verify 的小批次 step(毫秒级)占比会放大到 10-30%。

**strata 可借鉴**:d2_gate 全套(GPU 自旋门 + gated embed + spin-read argmax + 失败重算路径)。
**不适用点**:d2_gate 假设单序列 greedy(host 必须知道下一 token 才能开门,但**预编码不需要知道 token**——这是精髓)。CB-server 的多 slot 场景下"下一 token"来自不同 slot,门的语义要重设计(可以做成 per-slot gate 数组);且投机 verify 本身已是批量 forward,气泡占比不同,需先测 EFPROF 再决定。

## b. Fused kernel 清单与粒度划分逻辑

### 融合模式(plan.zig 静态模式匹配,非手写调度)

| 融合 family | kernel 例 | 融合内容 | 证据 |
|---|---|---|---|
| 多头投影打包 | `mk_multi_bf16_4x1_vec8` / `mk_multi_bf16_2xR_vec8` | 共享同一输入的最多 6 个 BF16 投影(wq/wr/gate/sink/wk/wv)一次发射,共享输入行读取 | `inkling_fast.metal:247-254` |
| QKVR+conv prep | `mk_inkling_qkvr_sconv_fused` / `mk_inkling_qkvr_dyn_prep_fused` | Q/K/V/rel 投影 + short-conv store 链一条链融合 | `inkling_fast.metal:4347-4357` |
| attention 门类 | `mk_relative_long_keys_fast` + `mk_relative_long_merge_gated` | 64-key stripe online softmax(fast::exp2)+ sigmoid gate 并入 merge epilogue | `inkling_fast.metal:4505,4826-4836` |
| relative bias inline | `mk_relative_long_keys_inline_fast` | 单 token 的 distance bias 投影直接折进 attention kernel(省一个 grouped_project dispatch) | `inkling_fast.metal:4516` |
| controller merge | `mk_bf16_controller_merge[_rows/_mma]` | forget/gain 投影 + message merge 融合 | `inkling_fast.metal:13-125` |
| merge+norm | `mk_inkling_merge_norm_vec` | controller merge + 后续 RMSNorm + BF16 cast | `inkling_fast.metal:5786` |
| sandwich norm | `mk_add_norm_vec` / `mk_d2_norm_add_norm` | residual add + RMSNorm(+下一个 pre-norm)寄存器常驻 | `inkling_fast.metal:1463`,`decode2.metal:69` |
| depth attention | `mk_depth_attention_reg` / `mk_depth_norm_2304` | 跨 pass depth-attention 寄存器常驻版,576 线程=18 SIMD 对 hidden=2304 | `inkling_fast.metal:1374-1419` |
| KV store | `mk_store_pack_bf16` | KV store 同时写 f32 + 打 bf16 镜像 | `inkling_fast.metal:1504` |
| MoE | 见 d 节 | topk + 分组 + gate/up + down + combine 流水 | — |
| LM head + LoopCD | `mk_bf16_linear_{4x2,1xR}_softcap_loopcd[_vec8]` | unembed matvec(强+弱两路共享权重读)+ tanh softcap + contrastive combine,全部一个 kernel | `inkling_fast.metal:442-560` |

粒度划分逻辑:**每个融合都由 `plan.zig` 的结构模式匹配驱动**(`matchHeadSoftcapLoopCd` 等,`plan.zig:1042`),对任何模型通用;每个变体都在 knob 后面,默认全关,bitwise 验收走 QD admission(bit-for-bit 对 reference,`docs/MEGAKERNEL.md` §4-5)。**Exactness 铁律**:每行的表达式树(reduction 顺序、lane 所有权)必须和 reference 完全一致,只许省 launch/死中间体/重复 load(`docs` §4a "Adding a variant" 第 1 条)——这和我们的 bitwise-greedy 铁律同构。

### 与 strata 的关键对比(b)

两边融合覆盖面其实**高度重合**(strata 的 `ink_mpp_ctrl_fuse_gf_norm`、`ink_mpp_split_qrsg` 等 mpp 管线对应 nano 的 controller/qkvr 融合)。最关键差异在 **LM head**:
- nanoattention 把 unembed(200064×2304 BF16)的**强/弱两条 hidden 共乘一份权重读**(`mk_bf16_linear_1xR_softcap_loopcd_impl`,`inkling_fast.metal:466-541`:同一权重加载循环里同时累加 `ps[r]`(strong)和 `pw[r]`(weak)),softcap 与 `strong + ω(strong-weak)` 全部在 kernel 尾部完成;
- strata 的 LoopCD(hidden 模式)是先对 hidden 做对比再进一次 unembed(省一半 head 计算但对比在 hidden 空间),或(logits 模式)两次独立 unembed。nanoattention 的 **dual-read 单次权重流** 是 logits 模式下零额外权重带宽的正确做法。

注意:他们 v0.3.4 实测 `3p_hidden`(hidden 对比)比 `3p_off` 还慢(134 vs 147 tok/s,`inkling-eval-v034.md`),说明 hidden 模式在他们 pipeline 里净收益存疑——**这印证了我们 wave 调研里 hidden-LoopCD 收益不稳的结论,移植优先级应低于其他项**。

**strata 可借鉴**:dual-stream 单权重流 unembed(logits 模式 LoopCD 零带宽惩罚);`relative_inline_bias` 式"小投影内联进大 kernel"的思路可以推广到 controller/router 小矩阵。
**不适用点**:他们的 fused 变体以 bitwise-exact 为准绳写死了 reduction 顺序;strata 的 mpp/neural-accelerator 路径已经是另一套算术,直接搬 MSL 源没意义——**搬的是融合边界的选择**,不是代码。

## c. 权重内存布局(我们瓶颈的直接参照)

### 事实

- **mmap 零拷贝直进 GPU**:`metal.m:578` `mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE)`(MAP_PRIVATE 是 `newBufferWithBytesNoCopy` 的前置要求,`metal.m:573-577` 注释),`metal.m:450` 包成 `MTLStorageModeShared` 零拷贝 buffer。分片 safetensors 每个 shard 一个 mmap+一个 buffer(`weights.zig:141-152`)。`Store.resident` 可显式 `ctx.resident` 把权重钉进 resident set(`weights.zig:153-155`)。
- **NVFP4 专家权重原格式消费**:`packed.zig:48-53` NVFP4 payload = `[experts, n, k/2] u8` + scales `[experts, n, k/16] f8_e4m3` + amax `[experts] f32` + outer scale denominator `[1] f32`,**bind 时无任何解包/转置/重排**(注释 `packed.zig:88-89` "No tensor is expanded, affine-dequantized, or silently converted")。kernel 内 `inkling_nvfp4_decode4` 位运算解包(`inkling_plan.metal:54-61`:构造 `0x3f000000 + mag<<22` 的 float 位 + 符号位移位,**纯 ALU 无查表无分支**);另有 LUT 变体把 FP4 pair 解码表放 threadgroup memory(`inkling_fast.metal:1740-1795`)。
- **激活全在一个 arena**:`exec.zig:406-431` 一个 `ctx.alloc(total)` 的 f32 word arena,所有 scratch/token state 是编译期算好的偏移量;`scratch_reuse` 时 lifetime 不重叠的 scratch 共用同一批 word(`exec.packScratch`,`exec.zig:4313` 起)。**decode 全程零 alloc**。
- KV/conv 持久态每 state 一个 buffer,init 时一次性分配(`exec.zig:417-422`),RoPE 表一个共享 buffer(`exec.zig:433-441`)。

### 与 strata 的关键对比(c)

strata 加载时做 `parallel_run` 转码 GGUF 原始 expert 到 S_K 布局(`ink_metal_runner.h:698-768`,`transcode`)+ zero-copy wrap Section 1 trunk(`ink_metal_runner.h:376,537`)。差异核心:**nanoattention 证明 NVFP4/MXFP8 原格式可以被 kernel 原位高效消费,根本不需要加载期转码**。转码的代价是内存里同时存在/或完整替换为另一份权重拷贝(对 32GB M1 Max 是硬约束),而原位消费的代价是每个 matvec lane 多做几次 ALU 位运算——decode 是权重带宽 bound,ALU 是免费资源。**strata 的分配不合理瓶颈**若来自转码双份/碎片化,方向应该是向"原格式原位消费 + 单 arena 激活"靠拢,而不是继续优化分配器。

**strata 可借鉴**:(1) 原格式 NVFP4 直接 kernel 解码 + `inkling_nvfp4_decode4` 这个数条指令的位 trick;(2) 单 arena + 编译期偏移 + lifetime packing(`packScratch`)彻底消灭运行时分配;(3) bf16 mirror 思路(`relative_stripes`):既然 f32 存储的上半 16 位就是 bf16,**uint16 镜像写一次带宽减半读**,这是位精确无损。
**不适用点**:他们 KV 是 f32(`decode-hillclimb.md` 自己承认 "Our KV is currently FP32"),strata 的 FP8 KV 反而领先。mmap MAP_PRIVATE 的写语义对权重只读场景无差异,无需顾虑。

## d. MoE expert gather/scatter

### 事实(两条路:单行 decode vs 批量 prefill/verify)

**单行 decode(rows==1)**:不做任何重排。`mk_expert_gate_up`(`inkling_ops.metal:450-467`)按 `(slot, output_col j)` 直接 dispatch,每线程从 `routes` 读 expert id、用连续 `ulong(expert)*p.n + j` 偏移直接索引权重;fast 路径 `mk_expert_gate_up_nv16` 是 **16-lane sub-SIMD**(128 线程 TG 塞 8 个 expert-slot 的 n/4 列),`mk_expert_down_nv8` 是 8-lane sub-SIMD(`exec.zig:1964-1985`,`docs` "Sub-SIMD MoE decode")。down 的 mixture 是**固定 slot 顺序串行累加**(`inkling_ops.metal:469-487` `for slot < top_k`)+ 末尾 `mk_expert_combine_sum4` float4 向量化求和(`inkling_fast.metal:5218-5232`)。**无任何 dedup**——rows=1 时 dedup 本就无意义(8 个 slot 通常 8 个不同 expert)。

**批量(rows 2-8/更大)**:`mk_route_topk_group_tiles`(`inkling_fast.metal:5153-5217`)**单 kernel 融合**:sigmoid+correction topk 选择(每行一个 SIMD,迭代选 8 个)→ threadgroup atomic 计数各 expert 被多少行选中 → 前缀和生成 tile 偏移 → 按 expert 排序的 compact route list(`tile_e/tile_r`,tile 大小自适应 16/32/64:`inkling_plan.metal:62-73` `inkling_moe_tile_block`)。然后 tile 化 matvec(`mk_expert_block_*_m64` simdgroup_bfloat8x8)按 (expert, tile) 处理,`inkling_moe_max_tiles` 给 dispatch 上界(`inkling_plan.metal:71-73`)。**排序而非 dedup**:同一 expert 的多个 (row,slot) 合并进同一 tile 批处理,行间权重读自然 amortize;但单行的 8 个 slot 即使撞同一 expert 也分开算(他们没做这种 dedup——数学上 gate/up 输入相同其实可以合并,这是他们的遗漏或刻意保守)。

### strata 对照与借鉴

strata 有 `ink_mpp_moe_plan`/`ink_mpp_moe_gather`(`ink_metal_runner.h:129-130`),已在做类似 plan/gather 分离。**可借鉴点**:(1) 单线程组 fused topk+计数+排序+tile 布局,把 MoE dispatch 的 host 决策完全消灭(E=128、top_k=8 时一个 256 线程 TG 搞定);(2) tile 尺寸自适应(16/32/64)对部分填充 tile 的取舍逻辑简单可复制;(3) sub-SIMD 16/8-lane 用满小矩阵的占用率。**不适用点**:他们 whole-batch tiles 面向 prefill,CB-server 的 M=1..8 decode 步其实更接近他们的 rows≤8 compact 路径;另外 strata CB 的多 slot 各有独立 expert 分布,跨 slot 合并 tile 是他们没做过的事(他们单序列),是 CB-v2 的差异化机会而非移植项。

## e. KV cache:跨 3-pass 的组织

### 事实

- **每个 logical visit 独立 KV/conv state,零共享**:`inkling2_loop.zig:61-89` `visitSchedule` 把 24 物理层展开成 48 logical visit(6 prelude + 12×3 loop + 6 coda),`cache()` 以 `v.state_slot`(=visit index)命名 `visit.{slot}.keys`(`inkling2_loop.zig:439-441`)。sliding 层是 ring state(horizon = window-1),global 层是 sequence(`inkling2_loop.zig:440` `kind = if (horizon > 0) .ring else .sequence`)。测试断言 48×6 个独立 store 槽(`inkling2_loop.zig:704-712`)。
- 语义上这是**必须**的:pass p 的 attention 输入依赖 pass p-1 的输出,K/V 内容天然 per-pass 不同。**不存在"跨 pass 共享 KV"的省内存 trick**——这对我们是重要负面情报:任何想压缩 looped KV 的方案必须改语义或利用跨 pass 相关性(他们自己的 crosspass 方向也是 depth-attention 而非 KV 复用)。
- ring 容量 = `min(horizon + batch, context)`(`docs/MEGAKERNEL.md` §1),保证 batch 内写不踩读,也支撑 d2_gate 的安全性(`d2GateSafe`,`exec.zig:4228-4236`:容量必须 ≥ horizon+2,预跑的 forward 重写的行不会踩掉重算还要读的行)。
- **fp32 KV,外加可选 bf16 镜像**:`relative_stripes` 时 store kernel 同时写 f32 KV 和 uint16(bf16 高位)镜像,attention 读镜像,带宽减半、内存 +50%(`docs` 长上下文节,`mk_store_pack_bf16` `inkling_fast.metal:1504`)。

### strata 对照与借鉴

strata 已经是 FP8 KV(`ink_metal_runner.h:35-36` 常量 scale),内存上领先。**可借鉴点**:(1) ring 容量 horizon+batch 的形式化论证——CB 的 verify window 场景正好需要同样性质"批量写不踩读",strata 若手工管理 slot 可对照这套容量公式审计;(2) 镜像式双精度存储(主精度+廉价镜像)可以推广:FP8 KV + bf16 镜像用于长上下文注意力的粗读/细读分层,是他们思路的合法延伸。**不适用点**:48 份独立 KV 的内存账单在 M1 Max 32GB 上是硬伤——他们没有解法,我们也没有,这条路堵死(不要浪费时间找"他们的 KV 压缩术")。

## f. LoopCD 低开销的实现

### 事实

- 三种模式:`hidden`(pass 边界 hidden 对比)、`logits`/`logits_adaptive`(双 unembed + logits 对比)(`inkling2_loop.zig:598-665`)。
- weak 流取自 `loopcd_weak_pass` 边界(`inkling2_loop.zig:598-606`):hidden 和 attention blocks 各 copy 一份到 scratch,forward 末尾对 weak 流**只跑 norm+depth+unembed**(不重跑层),即代价 = 一次 unembed matvec 的权重读。
- **关键优化在 head**:`head_softcap_loopcd` 融合 step(`plan.zig:1042` `matchHeadSoftcapLoopCd`)选中 `mk_bf16_linear_4x2_softcap_loopcd`/`1xR` 系列:strong/weak 两条 hidden **共用同一趟权重流**(`inkling_fast.metal:483-509`,每 lane 载入权重后同时累加 ps/pw),尾部 `tanh` softcap 后 `ss + eps*(ss-sw)` 一步出对比 logits(`inkling_fast.metal:534-540`)。**权重带宽是 unembed 的全部成本,双路几乎免费**——这是 logits-LoopCD 开销接近零的根本原因。
- adaptive 变体:先 partial 算每路 argmax/统计再 apply(`exec.zig:2708-2714`,`mk_loopcd_adaptive_part/apply`),2-3 个小 kernel。
- v0.3.4 实测(声称,未复现):`3p_off`(LoopCD 关)147.79 tok/s vs `3p_hidden` 134.74——**hidden 模式在他们 pipeline 里是净负面**(尽管质量分相同)。logits 模式的数字没出现在这份表里。

### strata 借鉴

**可借鉴点**:dual-stream fused unembed 是唯一明确可移植的工程点;bitwise 保护方式(softcap 顺序、`mk_bf16` 舍入位置)有现成参考实现可逐行对。**不适用点/警告**:hidden 对比模式连作者自己的机器上都跑不出收益,不要再投入;他们的 omega 固定、weak_pass 默认 1,无深入调参证据。

## g. Zig host 侧:同步点与气泡消除

### 事实(同步点的完整清单)

1. **decode 稳态**:零 `waitUntilCompleted`。host 自旋读 GPU 写回的 argmax sentinel(`fm_d2_spin`,`metal.m:678` 起;`exec.zig:4176`);pending command buffer 队列用 reap 回收已完成的(非阻塞,`gpu.zig:291`),`drain` 只在 settle/出错路径用(`metal.m` fm_d2_drain)。
2. **预编码管线**:每 token encode 2 个 command buffer(当前若无 + 下一个 gated),GPU 永不等 host(`exec.zig:4148-4168`)。实测账:编码 59µs vs GPU 3281µs vs 气泡约 800µs(ungated 时),gate 后气泡降到 0.6µs 级(`docs` §4a)。
3. **non-gated 路径**:`forward(wait_finish=true)` 末尾 `finish` 等全部 pending;`forwardAsync` 不等,供 DFlash2 draft 管线叠跑(`exec.zig:1186-1196`)。
4. **失败毒化**:任一 forward 失败 → engine poisoned 直到 `reset`;`reset` 是纯逻辑重置(所有 slot 写先于读,stale 行不可见),**不重新分配任何 buffer**(`docs/MEGAKERNEL.md` §2 末)。
5. gate 自适应熔断:redo≥2 或连续 3 个慢 token → 自动禁用 d2_gate 回退 ungated(`exec.zig:4213-4221`)——生产级的自我保护。
6. DFlash2 投机引擎用 `exec.Capture`(GPU 直捕 hidden 到目标 buffer)+ `rewind`(逻辑位置回退)接口与 target engine 解耦(`dflash2.zig:1-4`)。

### 与 strata 的关键对比(g)

strata `run_graph` 每步 host 阻塞(spin 20ms + waitUntilCompleted,`mtl_rt.mm:512-518`),已经意识到 wake 成本并做了 spin 窗口,但**结构上没有预编码下一 token**。DSpark 多步 zero-sync 是 strata 自己更强的点(drafter 全在 GPU),nanoattention 的 DFlash2 反而走 host 协调。**可借鉴点**:d2_gate 的"预编码 + GPU 线程自旋门 + sentinel 自旋读 + 失败重算"四件套是纯 host/GPU 协议层技术,与 kernel 无关,可整体移植到 CB 的单 slot fallback 路径;`d2GateSafe` 的 ring 容量论证直接适用。**不适用点**:CB 主战场是 M≥4 的批量 step,预编码节省的是固定约 800µs/token 的 commit+wake 开销,批量越大摊得越薄——M=1 fallback 和小批次 verify 才是甜点;且 Metal queue 顺序执行语义让"预编码无依赖 batch"在 CB 下需要按 slot 依赖图谨慎重排。

---

## 移植清单 Top10(按预期收益排序)

| # | 项 | 收益 | 工程量 | bitwise-greedy 影响 |
|---|---|---|---|---|
| 1 | **原格式 NVFP4/MXFP8 kernel 原位消费,消灭加载期转码**(c 节)。`inkling_nvfp4_decode4` 位 trick 可直接搬。解放 32GB 上的内存双份压力,加载时间也省。 | 高 | 中(改 kernel 权重寻址+删转码路径) | 无影响——解码出的 float 值逐位相同(纯位运算重构同一数值),但需逐 kernel 对拍 |
| 2 | **d2_gate 预编码管线用于 M=1/小批量 decode 路径**(a/g 节)。消灭约 780µs/token commit+wake 气泡。 | 高(M=1);中(小批) | 中-高(gate 协议+重算路径+ring 容量审计) | 无影响——算术不变,仅调度;他们已有 QD 实证 bit-identical |
| 3 | **early-flush 分段提交**(a 节,exec.zig:1334)。strata 已有 INK_EARLY_FLUSH 骨架但未启用;配合 EFPROF 数据决定分段阈值。 | 中 | 低(已有代码,调参+A/B) | 无影响(queue 顺序保序,需 exact-match gate 验证,两边注释里都写了) |
| 4 | **scratch 单 arena + lifetime packing**(c 节,exec.zig:4313 packScratch)。消灭 CB 每步 alloc;scratch_reuse 后 Inkling 512 行内 batch 才装得下。 | 中-高 | 中 | 无影响——纯地址分配 |
| 5 | **concurrent_scratch 静态依赖分析**(plan.zig:234-330):读/写位集分析相邻 step,无冲突则 concurrent encoder 免 barrier。strata 目前几乎每个 dispatch 前都插 barrier(`run_graph` 里 `ds[i].barrier` 默认 true,`mtl_rt.mm:507`)。 | 中 | 中 | 无影响——不改变任何 kernel 的输入,只改重叠;需逐对验证读写集 |
| 6 | **bf16 高位镜像 K/V**(e 节 relative_stripes):f32 存储的上 16 位即 bf16,镜像写一次、attention 读半带宽。若 strata 保留 f32 路径可无损引入;FP8 KV 主路径下可类比做 FP8+bf16 分层。 | 中 | 低-中 | 无损(位精确——bf16 值本来就是这么存的);但仅当保留 f32 KV 时"无损"成立 |
| 7 | **MoE fused topk+group+tiles 单 TG kernel**(d 节)。CB 的 M=4-8 decode 直接对应其 rows≤8 compact 路径;消灭 host 侧 expert 调度。 | 中 | 中 | 无影响——topk 顺序/归一化 arithmetic 他们保持 bit-exact,照搬即可 |
| 8 | **dual-stream 单权重流 unembed for logits-LoopCD**(f 节)。仅当我们决定做 logits 模式 LoopCD 时;hidden 模式勿碰(连原作者都跑亏)。 | 低-中(取决于 LoopCD 路线) | 低-中 | 影响可控——kernel 内含 `mk_bf16` 舍入点,需逐位对拍;本质是新增 fused kernel |
| 9 | **relative_inline_bias 式小矩阵内联**(b 节):把 router/controller/rel-bias 的小投影折进消费者 kernel,每个省一次 dispatch+一次激活往返。1259 dispatch/token 里小 op 占比不小。 | 低-中 | 低(逐个点做) | 无影响——reduction 顺序需保持,照他们的 QD 纪律 |
| 10 | **depth attention 寄存器常驻版 mk_depth_attention_reg**(b 节,18 SIMD×32 lane 对 hidden=2304):cross-pass depth attention 是 Inkling 特有热 op,寄存器化省多趟 arena 往返。 | 低-中 | 中 | 有 1-ULP BF16 tie 风险(作者自己记录了 trace3 翻转,`docs` 末段)——**违反严格 bitwise 的场景慎用,需 QD 式验收** |

**明确不移植**:(1) hidden-LoopCD(作者自测负收益);(2) 他们的 FP32 KV(我们 FP8 更好);(3) 任何"152 tok/s"外推——那是 DFlash2 投机 + M3 Ultra 的自报数,设计参考而已;(4) DFlash2 引擎整体(我们已有 DSpark/DFlash2 自有路线,且其 block-diffusion 集成是另一个课题,不在本次 kernel 解剖范围)。

## 附:关键文件速查

| 主题 | 文件:行 |
|---|---|
| d2_gate 主流程 | `src/mega/exec.zig:4123-4226`(gated forward),`4239-4286`(encode),`4104-4121`(熔断) |
| gate/embedding kernel | `src/mega/decode2.metal:16-66` |
| early flush | `src/mega/exec.zig:1254-1259, 1334-1339` |
| dispatch/barrier 桥 | `src/metal.m:500-560`(barrier/encoder 复用),`605-660`(d2 并发/pending/spin/drain) |
| mmap 权重 | `src/metal.m:444-455, 567-585`;`src/weights.zig:141-155` |
| NVFP4 布局+解码 | `src/mega/packed.zig:42-58`;`src/mega/inkling_plan.metal:54-61` |
| arena/scratch | `src/mega/exec.zig:406-431`(init),`4313` 起(packScratch) |
| MoE decode | `src/mega/inkling_ops.metal:450-487`(参考),`exec.zig:1964-1985`(nv16/nv8 选择) |
| MoE batched tiles | `src/mega/inkling_fast.metal:5153-5217`(fused topk+tiles),`inkling_plan.metal:62-73`(tile 几何) |
| KV per-visit | `src/mega/inkling2_loop.zig:61-89`(schedule),`439-441`(cache 命名) |
| LoopCD | `src/mega/inkling2_loop.zig:598-665`(graph),`inkling_fast.metal:442-560`(fused kernels),`exec.zig:2686-2714`(encode) |
| 设计文档 | `docs/MEGAKERNEL.md`(全文骨干,含 exactness 规则与实测 dispatch 数) |
| strata 对照 | `engine/metal/src/mtl_rt.mm:459-520`(run_graph 阻塞),`engine/src/inkling2/metal/ink_metal_runner.h:698-768`(转码) |
