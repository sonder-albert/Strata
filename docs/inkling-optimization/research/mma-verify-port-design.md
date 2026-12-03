# simdgroup-MMA expert GEMM 移植设计:verify 窗口专家投影的 numerics 平面重构

日期:2026-12-04。性质:设计先行 + compile-gated 实现,零 GPU 执行(GPU 全部被 eval 占用)。
分支:`inkling-metal-opt`。参照实现:InkSplash/paperniuk(Apache-2.0,`~/dageno-modelbench/inksplash-m1/LICENSE` 已核对——license 允许抄思路也允许抄代码,本设计只借鉴机制不搬代码,因为 codec/布局完全不同)。

---

## 0. 结论先行

1. **与现 GEMV 逐位 bitwise 等价在数学上不可能**,且不需要。两条独立的壁垒:
   - accumulation 顺序:现有 `sk_w13_chunk_mm` 是 lane-strided fp32 链 + `simd_sum` 蝶形归约;MMA 是 simdgroup 8×8×8 fragment 累加,硬件内部归约树不同。任何 MMA 实现都不可能与 SIMD-tree GEMV 逐位相同。
   - 操作数精度:`simdgroup_matrix` 的输入必须是 fp16。现有 GEMV 的激活是 fp32 直读、权重 sk2/sk3 经 LUT 出 fp32-grade 半格点值;MMA 要求**激活量化到 fp16**。这不是实现选择问题,是 ISA 约束。
2. **正确的等价性目标不是"与旧路径逐位一致",而是 StepBatch per-row 数值一致性协议的满足**:同一行 token 在 rows=1(no-spec decode)与 rows=2..8(verify)下必须走**同一 kernel、同一 K 序、同一填充几何**,使该行的全部 expert 投影位级相同。这是 nanoattention(T3)与 megakernel-zoo 解决 near-tie 分叉的同一机制,也是本项目铁律(spec-check BITWISE-EXACT)在 kernel 层的真实含义。
3. **该协议可以满足,且权重侧零新增量化噪声**(sk2/sk3/sf4 的反量化值全部 fp16 无损可表示,scale 在 fp32 epilogue 乘)。唯一的噪声通道是激活 fp16 化——这是新 numerics 平面的固有性质,不是实现缺陷。部署裁决必须经 GPU 空闲后的 A/B,**默认 OFF 的 `INK_MOE_MMA=1` env 门控**。
4. 实现范围:sk2/sk3 gu + dn 两条 MMA kernel(覆盖 SQ-10 专家的主体 codec);sf4/mx8 在本版走既有 fallback(平面不一致但不违约,因为 fallback 分支同样 M-invariant)。sf4 的 MMA 扩展在 §7 列为后续。

---

## 1. 为什么是这个方向:归因链复核

- `INK_SKIP_MOE` 消融(SKILL.md 2026-11-27,决定性):M8 verify 76.8 → 23.5ms,**expert 相 53ms = 69%**;M1 27.1 → 17.5ms。expert kernel 有效带宽只有 ~28% DRAM 峰值(~90GB/s 有效 vs 152 微基准),而 trunk/unembed 已接近带宽。
- 已证伪的修复空间:访问模式、字节布局(lane-run 全量 repack)、预取、宽加载、staging、dispatch 融合——**七个 bit-exact 变换全部性能中性**。"不要再在 LUT decode 的 kernel 微结构上打磨"是入库结论。
- InkSplash(同 M1 Max 32 核 GPU):expert 投影 26.4ms @ 6 行 verify,**~300GB/s over used experts**;我们 M8 verify 53ms @ ~2.1GB 去重流量 ≈ **40GB/s over used experts**。同芯片 7 倍有效带宽差。
- 机制归因:InkSplash 的 `moe_gguf_mma` 用 simdgroup MMA 把权重流的解码+乘加压进矩阵单元;每个 fragment 8×8 乘加是单条指令,寄存器内累加,权重字节一经进 SIMDgroup 立即转化为 in-flight MAC。fp32 SIMD LUT 链的每 lane 算术强度被编译器/占用率双重压低,MMA 的算术强度由 ISA 保证。这与"compute 不是成本(WONLY 消融)、但利用率空洞真实存在"的实测不矛盾:MMA 不减少字节,它把**同一字节流的消费速率**从 GEMV 的 ~28% 带宽推向带宽上限。

## 2. 数值等价性论证(逐 accumulation-order)

### 2.1 现有平面的 M-invariance(被替换对象的行为)

`sk_w13_chunk_mm<F,MM>`:每个输出条带 r、每个路由行 i,累加器 `ag[i]`/`au[i]` 是 lane-strided fp32 链:`for unit = lane; unit < 288; unit += 32`,`ag[i] = fma(eff, dot(w0,x0)+dot(w1,x1), ag[i])`;lane 归约 `simd_sum` 蝶形。**关键性质:MM 只决定寄存器分配与循环展开,不改变每行的 fp32 op 序列**——`sk_w13_chunk_mm<3,1>` 与 `<3,8>` 对同一行的 FMA 顺序逐位相同。这就是现有平面为什么能通过 spec-check bitwise:rows=1 与 rows=8 共享同一逐行数值。

MMA 平面要保持的正是这个性质本身,而不是这些具体比特。

### 2.2 MMA fragment 的逐行 M-invariance

设计核心里程碑(与 InkSplash `gguf_mma_tile.h` 相同的论证,独立推导):

- 输出元素 (r, row) 的完整 K 和由**固定次序的 `simdgroup_multiply_accumulate` 调用链**产生:K 按 8 列小步(§3 的 32 列 step 内 4 个 fragment 步)严格升序,每个元素恰好参与一次乘加。
- 该次序**不依赖 tile 内有多少活行**:非活行(padding)的激活以零填充进 fragment,padding 行的乘加只影响 padding 行自己的 fragment 元素;fragment 内行与行之间无数据通路(8×8 MMA 的数学定义就是逐元素独立的点积归约)。
- 因此:rows=1(7 个 padding 行)与 rows=8(0 个 padding 行)对**同一活行**产出逐位相同的 fragment 元素。epilogue(scale 乘、situ、inv_sq)全部逐元素 fp32,无跨行归约。Q.E.D.

对照检查:现有 GEMV 的 `mm` 分块(`for t0 in steps of 8/2`)同样逐行独立,所以旧平面也 M-invariant——两个平面各自内部一致,**跨平面逐位不同**(§0.1)。协议要求的是平面内一致。

### 2.3 权重无损性(sk2/sk3)

- sk2:LUT 值 ∈ {±0.5, ±1.5};sk3 = sk2 + {±2.0} hi 位。全部是 fp16 精确可表示的小整数倍。
- superblock 结构:256 输入列 = 4 组 × 64 列,`eff = fp16_block_scale × (group_byte / 255)`,fp32 计算。**scale 不进入 fragment**:MMA 累加未缩放的整数码点积,scale 在每 64 列组边界的 fp32 epilogue 乘入。
  - 代数上:`eff·(w·x)` 与"先乘 eff 再加"不同 bit;但新平面只要求自洽。组边界的折叠顺序固定(K 升序,每 4 step 一组,MMA 平面定义),跨 M 不变。
  - 这避免了把 eff 乘进 fp16 权重的噪声——eff 含 1/255 因子,乘积一般不是 fp16 可表示的。
- sf4:e2m1 ∈ {0,±0.5..±6} fp16 无损,e4m3 scale 同理可 epilogue 化;**mx8**:e4m3 值(如 1.125×2^e)有 4 bit 尾数,fp16 无损(1.125 = 9/8 精确)——修正:fp16 有 10 bit 尾数,e4m3 全部 fp16 无损。mx8 的障碍不是精度而是 scale 每 32 列一换带来的 epilogue 碎片,留后续(§7)。

### 2.4 激活通道:新平面的固有噪声(如实登记)

- `x_in`(gu 输入,fp32,残差流)与 `h_act`(dn 输入,fp32,situ 输出)进 MMA 前量化 fp16。
  - 幅度:隐态激活典型 |x| ≤ 数百,远在 fp16 max 65504 内,溢出不是风险;**次正规/小值**:fp16 最小正规 6.1e-5,激活小于 ~6e-5 的分量被截断到次正规或零,相对误差最高 2^-11。
  - 对比 InkSplash:其 activation 全程 bf16(8 bit 尾数),MLX-4bit 权重数值平面本就建立在 bf16 激活上,top-1 21/21 一致、mean KL 0.0012。我们的 fp16(10 bit 尾数)比其 bf16 **多 2 bit 尾数**,噪声上界更小。这是"同类平面已在同模型同硬件验证"的旁证,不是我们平面的证明——**部署前必须 gsm8k canonical + spec-check A/B**。
- dn 的特殊性:`h_act` 自身由 MMA gu 的 fp32 epilogue 产出(situ 输出),即 dn 的输入量化只发生一次,无累积循环。48 visit 的循环放大风险真实存在,这正是 A/B 要测的东西。

### 2.5 不等价的边界(诚实声明)

- **跨平面**:INK_MOE_MMA=1 的输出流不会与默认路径逐位一致,会与服务历史输出在 near-tie 处分叉。env 门控的意义正在于此:默认平面不变。
- **fallback codec**:sf4/mx8 专家走既有 fp32 GEMV tile(与 MMA 专家混在同一 verify 窗口)。这不违反 M-invariance——**每种 codec 的 kernel 选择只取决于 expert 自身属性(编译期/加载期常量),不取决于 M**。同一行同一 expert 在任何 M 下永远命中同一 kernel。
- **M>16 及 prefill 合批**:MMA kernel 只做 ≤16 活行的 tile;n 更大的 expert 或 M≥48 走 mm_gen/pre-fill 路径(既有边界,merged continuous-batch 本就跨 numerics 平面,cb-server-v2-design.md 风险 #0 已登记)。

## 3. MMA tile 几何设计

### 3.1 gu(gate/up + situ):`ink_moe_gu_sk23_mma`(已实现,几何与初稿有两处修正)

- grid:`(x=9, y=n_uniq)`,TG = 256 线程 = 8 SIMDgroup。每 TG 处理 1 expert × 128 个输出中间行(x 块),9×128 = 1152 精确覆盖。
- SIMDgroup 分工(实现期简化,优于初稿):**每个 sg 同时计算同一组 16 个输出列的 gate 和 up**(各 2 个列 fragment),situ epilogue 在寄存器内闭环,省掉了初稿的 8KB threadgroup 交换区和一轮 barrier。代价:每 sg 每 step staging 32 权重行(16 gate + 16 up)。
- K 循环:2304 列 = 72 step × 32 列。每 step:
- 权重 staging:thread `tid` 拥有权重行 `wr = tid`(256 线程 × 32 k/step),解码 32 个整数码进 threadgroup half(`sW`),格式即 sk2/sk3 LUT 直查,**无 scale**。
  SK 布局经代数证明(host 脚本,四条全过):原始 unit 映射 `j = (g<<6)+((u&7)<<3)` 在代入 `u=pos/8, g=pos/64` 后**恒等简化为 `j = pos & ~7`**——即 8 个连续输入列就是 8 个连续 pos,字节对与 hi nibble 索引与原 decode 逐字节一致。初稿曾误写过这个映射,实现已修正。
  - 激活 staging:16 行 × 32 列 fp32→half(`sA`),活行外零填充。行源 `pair_list[off + i]` 的 `pid >> 3`(token 行)。
  - 4 个 8×8 MMA fragment 步/ step,`simdgroup_multiply_accumulate` 升序。
- scale 折叠:g = pos/64 → 每 2 step 一组(64 列);每 4 组一个 superblock。fp32 部分和按组序折叠:`partial = fp32(acc)`,zero fragment 继续——**折叠顺序 K 升序固定**,跨 M 不变。
- epilogue:`h_act[pid*1152 + r] = situ_act(gate_sum, up_sum) * inv_sq`,全部 fp32 逐元素;`inv_sq` 读取与现状逐字节相同(dn 为 sk codec 时的 per-r 半精度 scale 倒数)。
- 行容量 v1:tile 内活行 ≤ 16(FM=2)。n>16 的 expert 极端罕见(c 均值 ~1.3),v1 直接按 16 截断循环 t0 += 16,重复读权重——与现状 mm 批宽 8 超出后重读同构,DRAM 仍近一遍。

### 3.2 dn(down + topk_w 缩放):`ink_moe_dn_sk23_mma`(已实现,映射修正)

- grid:`(x=9, y=n_uniq)`,每 TG 8 sg × 32 列 = 256 输出列,9×256 = 2304 精确覆盖。
- K = 1152 = 36 step。**修正初稿**:交织布局的真实结构不是"两行各半程 + 零填充湮灭",
  而是 K 维全局 0..1151 对两个输出行有**逐位双射**——输出 outcol 的 `parity = outcol & 1`、`rp = outcol/2`,unit = `parity*144 + k/8`(host 脚本证明:288 个 8-wide 组无碰撞、scale 组恒定)。行体基址 `pr = dn_off + rp×9×SB`(parity0 与 parity1 共享同一 strided body,这正是 `sk_w2_paired2` 的 `2rp/2rp+1` 共址语义)。
  MMA 按全局 K 升序 36 step 直接步进,无需零填充;scale 组每 64 列(2 step)一折,组内 scale 恒定性由 pos 对齐证明。
- epilogue:`y_pairs[pid*2304 + outcol] = sum × topk_w[pid]`,fp32 逐元素。
- sf4/mx8 dn:fallback 到既有 `ink_moe_dn_sk23_tile` 的非-sk 分支(16-lane sf4/mx8 路径),通过 per-expert `dn_code` runtime 分支,同 §2.5 的不变量论证。

### 3.3 与 InkSplash 几何的对照(为什么不照抄)

| 轴 | InkSplash | 本设计 | 理由 |
|---|---|---|---|
| 活行高度 | 8/16/24/32 自适应 fragment 数 | 固定 16(FM=2) | verify 窗 ≤ 8 行×top8 去重后单 expert c≤8 是常态,c>8 极少;24/32 高度是为其 prefill 64 行 chunk |
| 权重 staging | lane-per-column + simdgroup_barrier | 同机制 | 这是 Apple7/8 上被实测验证的唯一可行结构,机制相同但 codec 解码完全不同(GGUF vs SQ-10 SK) |
| 激活 | bf16 原生 | fp32→fp16 量化 | 我们 numerics 平面不同,§2.4 |
| 列块/sg | 32 | 32 | 一致:4 fragment × 8,寄存器压力与占用率的平衡点 |

## 4. 预期收益估算(诚实区间)

- 物理字节不变:verify 去重后 expert 流量 ~2.1GB @ M8。差别全在消费速率。
- InkSplash 参照:300GB/s over used experts(其权重 MLX-4bit,单 expert 字节更大,机制同族)。我们 SQ-10 expert 均 2.8MB、SK codec 解码更轻(LUT 直查 vs GGUF 多块反量化),**带宽利用率上限不低于对方**。
- 情景估算(M8 verify expert 相 53ms 基线):
  - 保守:28% → 50% DRAM 利用率(152×0.5 = 76GB/s):2.1GB → 27ms,**省 26ms/verify**;
  - 中性:→ 65%(~100GB/s):21ms,省 32ms;
  - 对标 InkSplash 300GB/s 不现实——那是 M1 Max 全芯片带宽的近乎全部,单 kernel 阶段吃不到;但只要 expert 相进入 20-30ms 区间,verify M8 总成本 77 → 45-55ms,**等效 acceptance 不变下 tok/s +40-70%**。
- 风险对冲:寄存器压力是首要 performance 风险(FM=2 × FN=4 × fp32 acc = 16 fragment = 32 float2/线程常驻 + LUT/地址)。若占用率被压垮,回退 FM=1(8 行)牺牲 c>8 尾部。A/B 时以 `INK_MOE_MMA` TIMELINE 分段为准。

## 5. host 侧数值正确性证明(零 GPU 验收门的内容)

GPU 全占,本设计的验收门是编译通过 + 以下 host 侧可检查性质,逐条对应实现中的可静态验证结构:

1. **布局证明**:sk 字节映射(sbi/pos/u/g/j/字节对/hi 位)与 `sk_w13_chunk_mm` 的逐位对照——用 host Python 重放同一索引算术,对合成 superblock 验证 MMA staging 顺序产生的 (col, k) → half 值序列与原 decode 逐元素一致。这不依赖 GPU,是纯索引代数。
2. **accumulation 序证明**:K 升序 × fragment 步升序 × scale 组折叠序在 kernel 源码中是显式三层 for 循环,无 runtime 分支影响顺序;M-invariance 由 §2.2 的 fragment 独立性给出。
3. **epilogue 等价**:scale/situ/inv_sq/topk_w 的 fp32 算术逐元素复制现有表达式。
4. **编译验证**:`ninja` 全绿 + Metal JIT(host 侧编译,不需要 GPU 执行)无错误。

**不能**在 host 证明的:simdgroup MMA 硬件归约树的具体比特(与 GEMV 不同,也不需要相同)、性能。两者都列入 GPU 空闲后的 A/B 方案(§8)。

## 6. 调度集成(host,ink_metal_runner.h,已落地)

- `INK_MOE_MMA=1` env 门控(默认 OFF),只替换 `use_moe_mm == false` 分支(M<48)的 gu/dn dispatch,且**只在同质 sk2/sk3 层**(`layer_homog_*[ip] ∈ {2,3}`,既有 bitmask 设施)启用;混合层(sf4/mx8 掺入)逐层落回原路径,M-invariance 逐矩阵保持(§2.5 的不变量逐矩阵而非逐层亦成立)。
- indirect grid:`ink_moe_plan` / `ink_router_topk8_plan_m1` 增写 `meta[14..19]` = (9, n_uniq, 1)×2;`b_moe_meta` 分配 16→20 uint;gu `ind_off = 14*4`,dn `ind_off = 17*4`。既有 meta[2..13] 槽位零改动。
- 覆盖面的已知限制:同质层占比未在本任务量化(zstd manifest 解析成本);混合层专家不受益。A/B 若证明有效,下一步是 per-expert runtime fallback 或 sf4/mx8 MMA 化(§7)。
- fused(`INK_MOE_FUSE`)与 MMA 不组合:v1 互斥,MMA 优先(融合是 0.44× 已证伪回退,勿重启——ERRATA 约束)。

## 7. 遗留与后续

1. sf4/mx8 MMA 化:sf4 机制直接(16 列 scale 组,epilogue 碎片翻倍);mx8 scale 每 32 列一换,fragment 内跨组,需要 8 列级 epilogue 拆分或接受 scale 进权重半精度(噪声)——设计未决,不在本版。
2. 激活 fp16 vs bf16 选择:fp16 尾数更宽(噪声更小)但范围窄;若 A/B 显示溢出/饱和(理论上不可能但需实测),切换 bf16 staging 只要改 sA 量化一行。
3. 与 single-sync 流水线(nano T4)的关系:正交,可叠加。MMA 缩小的是 kernel 内时间,T4 缩小的是 kernel 间时间。
4. 若 A/B 显示质量回退超阈值:回退方案是只在 verify(M≥2)启用 MMA 而 M=1 保持 GEMV——**这违反 M-invariance,不可接受**;真正的回退是关闭 INK_MOE_MMA(默认 OFF 的意义)。

## 8. GPU 空闲后的 A/B 测量方案(预登记)

1. 正确性门:`--spec-check`(B=1 vs tree bitwise **within-plane**——注意:MMA 平面应与自身一致而非与 GEMV 一致;判定标准改为:MMA on 时 spec-check 内部一致,MMA off 时维持现状)+ gsm8k canonical n150 双跑(容忍带 ±1.3pp 噪声,参考 ctrlgate 协议)。
2. 性能门:INK_PASSLOG CSV,M ∈ {1,2,4,8} 纯 verify 桶,expert 相 TIMELINE 分段;预注册判读:M8 expert 相 < 35ms 为成功(相对 53ms -34%),< 28ms 为对标 InkSplash 利用率区间确认。
3. 噪声控制:同机同 session ABBA,swap 噪声带 ±3%,服务重启隔离 TPROF 累积。
4. 否决条件:M1 decode 回退 > 2%(M1 的 expert 相只有 ~10ms,MMA 固定开销可能净负——若如此,MMA 门加 M≥2 下限并重新审查 M-invariance:这将迫使 M=1 也走 MMA 或放弃平面统一,届时以实测数据重开本节)。

## 9. ERRATA 合规自查

- grouped tiles 去重:未动(ink_moe_plan 原样复用)。✔
- INK_MOE_FUSE 0.44× 回退:未重启,MMA 与其互斥。✔
- LUT dequant constant-memory:未改,kS2Lut/kS3Hi 原样引用。✔
- ink_serve.h 调度逻辑:零改动。✔
- GPU/进程/队列:零执行。✔
