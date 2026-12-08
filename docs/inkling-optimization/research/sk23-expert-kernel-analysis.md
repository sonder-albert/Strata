# sk23 expert kernel 冷读带宽分析：瓶颈归因与改造候选

> 日期：2026-12-08（台北）。性质：只读 kernel 归因分析，未跑任何新测量（GPU 纪律）。
> 任务：判断 sk23 冷读 ~200GB/s（vs M1 Max DRAM roofline ~300GB/s）是否有提升空间，
> 输出归因 + 按预期收益排序的改造候选。所有引用数字标明出处；推理依据与推断明确分离。

---

## 0. 结论先行

1. **微基准层面：200GB/s 已近 sk2/sk3 LUT-decode 的指令吞吐上限，纯 decode slimming 只有
   ~1.2-1.4× 的头部空间——但这不是该出手的地方。** 每 lane-unit 的解码负载约
   40-50 条非乘加指令/32-64 flop（n=1），按 4B/权重字节的指令密度与 SF4 mv1 死刑判决
   （SKILL.md 10920 行段）同构：指令吞吐，不是 DRAM，是微基准天花板。
2. **生产层面：sk23 在生产中根本不在 200GB/s 运行**——M1 decode 有效 ~107-172GB/s、
   M8 verify 低至 ~40GB/s（INK_SKIP_MOE 消融换算）。微基准与生产的 2-5× 差距不是
   decode 指令数能解释的；产出差距的变量是**内存级并行（每 byte 的在飞 load 数）与
   短 kernel 串行链**，而不是单 lane 的指令成本。
3. **因此"200GB/s 能否提"要拆成两个不同问题**：微基准 ceiling 能不能抬（能，有限），
   生产达成能不能逼近 ceiling（能，空间 2-4×，这才是收益所在）。改造候选全部针对后者。
4. **最重要的一条反例纪律**：2026-11-27 已有七个 bit-exact kernel 变换全部性能中性
   （prefetch/宽载/staging/融合/lane-run repack），且 INK_MOE_WONLY 消融证明
   decode 算术 <5% 成本。**任何"同一 load 结构上做指令微调"的候选预期收益上限就是
   这七次实验测出来的零**；只有改变 load 粒度/在飞字节数的结构变换才有非零先验。

---

## 1. 字节与结构账（源码一手）

### 1.1 SQ-10 expert body layout（ink_gguf_loader.h:920-958 + ink_metal_codecs.metal）

sk2/sk3 gate/up body：
- 头 2304B = 1152 个输出行 × fp16 scale half（`inv_sq` 用它，非 sk dn 时）。
- gu payload：2304 行（gate 偶行、up 奇行交织）× 9 superblock × SB 字节。
  `sk_sb_bytes(F)`：sk2=70B，sk3=102B / 256 输入列（codecs.metal:56）。
  superblock 内：fp16 block scale @0-1，4 个 group byte @2-5，payload @6
  （sk2 64B packed；sk3 64B + 8 hi byte @+64）。
- 每行字节：sk2 = 9×70 = **630B**，sk3 = 9×102 = **918B**。
- gu 每 expert：sk2 ≈ 1.45MB，sk3 ≈ 2.12MB。
- dn：`dn_off` 后区段（`ink_gguf_loader.h:935-941`），w2 区为 2304 输出列 × K=1152
  的 sk superblock 打包（`sk_w2_2pair_coalesced_mm` 按 rp0/rp1 行对读 9×SB），
  体量与 gu 同量级减半（K 减半）。**合计每 active expert 全投影流量 ~2.2-3.2MB**
  （混合 codec）。两个历史口径对账：verify probe 的 ~420MB/token = 8×1.46MB×36 层-pass
  是 **gu-only、sk2 均值**口径；verify-cost 分解的 ~1.07GB/token = 48 visits×8×2.8MB
  是 gu+dn 全口径。本文件生产带宽换算一律用 gu+dn 口径。

### 1.2 生产路径（ink_metal_runner.h:3689-3786）

M<48 默认 `ink_moe_gu_sk23_mm` / `ink_moe_dn_sk23_mm`（INK_MOE_MM 默认开）：
- gu grid = (144 tiles, n_uniq)，TG=256 线程=8 simdgroup，`r = tx*8+sg` 每 SG 一行对
  （gate+up 同一 SG），tile 满覆盖 1152 行无浪费。
- n=1 快速路径；n≥2 时按 8 行一批 `sk_w13_chunk_mm<F, MM>` 编译期展开，
  counting-sort 去重保证每 distinct expert 权重单遍流（SKILL.md:4528）。
- dn grid = (72 tiles, n_uniq)，每 SG 两行对（rp0/rp1 交织 superblock 0-4/5-8）。
- INK_MOE_FUSE（gu+dn ticket 融合）已判死刑（-50%，fused 强制 generic tiles）；
  INK_MOE_MMA 死刑（质量 -5.3pp strict + 速度 0.84×）；sparse 是独立实验平面，
  与本案无关。

### 1.3 每 lane-unit 的指令/负载解剖（sk_w13_chunk_mm，codecs.metal:3581-3652）

288 unit = 9 superblock × 32 lane，每 lane 9 次迭代（`unit += 32`）。每迭代（gate+up 两行）：

| 类别 | 内容 | 每 lane-unit 计数（MM=1） |
|---|---|---|
| scale head | `ld16` = **2×byte load** ×2 行 | 4 byte-load（仅 4 个 distinct 2B 地址/8 lane） |
| group byte | `bg[2+g]` uchar ×2 行 | 2 byte-load |
| payload | `uchar2` = **2 条独立 uchar load** ×2 行（+sk3 hi ×2） | 4-6 byte-load |
| x 向量 | float4 ×2 ×MM，gate/up 共享 | 2×MM vector-load |
| LUT | kS2Lut 常量查表 ×4（sk3 +kS3Hi ×4） | 4-8 constant-load |
| 算术 | 2×(dot+dot+fma) ×MM ≈ 32 flop×MM | 16 vec4-flop 指令×MM |

- **权重量化效率**：每 lane-unit 解 16 权重（gate 8 + up 8）耗 ~10-14 条字节粒度 load
  + 数十条 shift/and/LUT/组装——**每权重 ~3-5 条非乘加指令**，与 SF4 判决
  （"每权重 4-6 条非乘加指令、数学上不可达带宽 bound"）同族，只是 2-3bit 格式每字节
  打包更多权重，略微摊薄 per-byte 密度。
- 负载粒度全部 ≤2B 的离散字节读：跨 lane 在 64-70B 窗口内 scatter，warp 级每笔
  transaction 利用率低，MSHR/outstanding-slot 占用效率差。

---

## 2. 三层证据对账：微基准 vs 生产 vs 消融

| 口径 | 数值 | 出处 |
|---|---|---|
| M1 Max 纯流读 roofline | 287-339 GB/s | ink_roofline（verify-kernel-utilization-probe.md §1） |
| sk23 GEMV 微基准冷读（E=48, n=1, flush 后） | **~200 GB/s**（热 576） | 同上 §7/§8 |
| strided uchar2 微基准 | 130-143 GB/s | SKILL.md:397-398（修正后的构造） |
| M1 decode expert 相 | ~10ms/27ms，~1.07GB/token（gu+dn 口径）→ **有效 ~107GB/s**（含 dispatch 间缝隙）；若只计 gu ~420MB 则 kernel 内达成 ~42-107GB/s 区间未定 | SKILL.md:387 行段 INK_SKIP_MOE |
| M8 verify expert 相 | 53ms，~2.1GB 去重流量 → **~40GB/s** | 同上（"~28% DRAM BW"） |
| 并发 bwtest | 推理中另跑流读仍 110GB/s —— **DRAM 未被占满** | 同上 |
| INK_MOE_WONLY（去 x-load+全部点积 FMA） | 74 vs 78ms，**<5%** | SKILL.md:334 行段 |
| 七次 bit-exact 变换（prefetch/宽载/staging/融合/lr-repack…） | **全部性能中性** | SKILL.md:461 行段 closure |

### 2.1 对账推出的三个硬结论

**(a) 生产不是指令吞吐受限。** WONLY 把每 unit 的 32×MM flop 和一半 load 全删了，
时间只降 <5%。如果生产在指令 ceiling 运行，删一半以上 issue 压力不可能看不见。
生产在 40-107GB/s 运行，而指令模型 ceiling 在 ~126-310GB/s（见 §3）——生产离
ceiling 还有 2-3×，这个空间是**延迟/并行度**的，不是指令的。

**(b) 微基准的 200GB/s 本身带水分，不能直接当 kernel ceiling。** ink_sk23_gemv_bench
的 x buffer 只有 48×3×8×2304×4B ≈ 10.6MB，n=1 时每 lane-unit 的 2 条 float4 x-load
几乎全中 L2；更重要的是**x-read 放大**：MM=1 时每 lane-unit x-load 32B vs 权重
4.375B = **7.3× 放大**，MM=8 时 58×。微基准报的"GB/s"只按权重字节计，实际设备
load 流量是它的 8 倍量级（虽然命中 L2）。生产里 x 同样命中 L2，这一点两边一致；
但**微基准 E=48 的 TG 并行度（48×144=6912 TG）远超生产单层（n_uniq=8-40），
且没有 gu→dn→sconv 串行依赖**——200GB/s 是"高并行、无依赖、L2 热 x"的上界读数。

**(c) 字节流模型对 expert 相依然部分成立——这是 expert 相与 trunk 的关键区别。**
INK_SKIP_MOE 判别腿（12-08 成本归因收官）：2 槽 18.7→25.0 tok/s，expert 占边际行
成本 ~4ms/row 约一半，且明文标注"是真实 DRAM 流量（不是字节模型幻觉区）"。
原因猜测：expert 是**冷读独占字节**（每 token/每行真正新增），而 trunk 是重复流，
结构开销已被摊薄。所以 expert kernel 的有效带宽提升有真实兑换通道——这与
trunk/unembed 三次字节模型证伪不矛盾。

---

## 3. 瓶颈归因

### 3.1 微基准 ceiling（n=1）：指令+MSHR 双受限，不是 DRAM

- 每 lane 9 迭代 × ~10-14 字节 load = ~90-126 条字节粒度 load / 行对 / lane。
  按 ~140B 权重/lane（sk2）计，**每权重字节 0.6-0.9 条内存指令**；加上 LUT/组装/算术，
  每字节 ~4-6 条非乘加指令。M1 Max 32 核 GPU 的 issue 能力换算带宽 ceiling
  ~200-300GB/s —— **200GB/s 读数就在这个区间，ceiling 吻合**。
- uchar2/ld16 的字节粒度 load 还意味着 MSHR（在飞 cacheline 请求槽）被低效占用：
  每条 load 占一个 outstanding slot 但只取 1-2B。延迟隐藏需要的在飞**字节**数固定
  （B×latency ≈ 300GB/s×~600ns ≈ 180KB），字节粒度 load 需要 9 万 slot 而宽载只需几千。
  **load 粒度本身是 M1 Max 这类有限 MSHR GPU 的带宽乘数上限**——这解释了为什么
  纯流读（宽载）287-339 而 strided uchar2 模式即使无算术也只有 130-143。

### 3.2 生产 M=1（主形态）：短 kernel + 串行链 + 每 SG 工作量太小

- 每 SG 一行对 = 1260-1836B 权重 + ~90-126 字节 load。DRAM 延迟 ~400-600ns 下，
  单 SG 的流在 ~1-2µs 内结束；kernel 总时长被"延迟 ramp × TG 波数 + dispatch 边界"
  主导，达不到稳态流。
- 36 层-pass × gu/dn 串行，dispatch 间有依赖气泡（barrier 0.5-1.5µs/dispatch，
  bwtest5）。10ms 的 expert 相里 kernel 执行之外的结构缝隙不可忽视。
- **M1 的 107GB/s 有效值里到底多少是 kernel 内、多少是缝隙，现有证据未分离**——
  这是归因上最重要的未定数，见 §5 测量方案。若 TPROF 的 18ms/2×kernel-call 数字
  属实（kernel 内 ~172GB/s），则缝隙是主犯、kernel 内已近 ceiling，改造优先级整体降档。

### 3.3 verify 窗 M=2-8：寄存器压力 × 在飞字节收缩

- `sk_w13_chunk_mm<F,8>`：每线程 16 个累加器 + 8 个 tk + 展开的 x/权重寄存器，
  估计 80-120+ 寄存器/线程 → 每核驻留 simdgroup 数被压到低位。**MM 越大，
  权重字节摊薄越好，但驻留并行度越差、在飞字节越少**——这是 40GB/s@M8 与
  107GB/s@M1 反差的最可能单因（与 closure 文档 "occupancy-limited MLP" 的残留
  假设一致，且至今无反证）。
- 同时 MM=8 的 x-load 放大 58×：虽然 WONLY 证明删除它们收益 <5%，但那是**在生产
  已低速运行**的前提下测的——x-load 占用的 LSU issue slot 与 weight load 竞争，
  在低并行度下可能是延迟链的一部分而非吞吐瓶颈。此机制未分离，标记为开放问题。
- dn 侧每 SG 两行对、grid 仅 72 tiles：verify 大窗时 dn 的 tile 并行度是 gu 的一半，
  且必须在 gu 完成后启动（非 fused 路径）——串行段叠加。

### 3.4 判决式总结

**sk23 的 200GB/s 微基准读数不是"没跑满的带宽"，而是 LUT-decode 结构在字节粒度
load 下的指令/MSHR ceiling；而生产达成（40-107GB/s）距这个 ceiling 的 2-5× 差距
是驻留并行度与串行结构问题。两个层面各有独立改造空间，但收益几乎全在后者。**

---

## 4. 改造候选（按预期收益排序）

### C1. 寄存器/占用率减负 + MM 分档收窄（预期收益：高；风险：低；bitwise：安全）

**做什么**：把 verify 路径的 MM=8 单 kernel 拆成 MM=2-4 的多次循环（权重仍单遍流——
MM 分档只改寄存器分配不改权重读取次数，因为 tk[i] 循环在 unit 循环内）。
或者直接降 `t0 += 8` 为 `t0 += 4`，用 `sk_w13_chunk_mm<F,4>` 编译。
**推理依据**：§3.3 的寄存器-占用率链条是当前对 M8 40GB/s 唯一有反证支持的解释
（closure 文档残留假设 + MM=8/4/1 的实测 marginal 递减签名 M1→M4 16.3ms/row、
M4→M8 8.25ms/row 也说明宽批已经在吃并行度亏）。**禁止外推声明**：收益幅度无法
从现有数据推出，必须先做 §5 的寄存器计数 + occupancy 测量；若 occupancy 不变或
变化后无效，候选立即死亡，沉没成本 < 1 天。
**bitwise**：`sk_w13_chunk_mm<F,4>` 与 `<F,8>` 对同一行的 FMA 链逐位相同
（MM 只改寄存器分配/展开，不改 per-row op 序列，mma-verify-port-design.md §2.1
已论证）——**bitwise 安全，无需新正确性门**。
**风险**：低。若 M8 verify 增益为正但 M=1 无变化，可仅对 n≥3 tile 启用。

### C2. payload 宽载化：对齐 ushort/uint 装载替代字节对（预期收益：中高；风险：中；bitwise：安全）

**做什么**：`j>>2` 对 8 对齐的 lane 恒为偶数（j 恒为 8 的倍数 → j>>2 偶数），
payload uchar2 可证是**对齐 ushort**；进一步按 lane-run 思想（不重排 pack！）
把每 lane 固定的 2B payload + hi nibble 在同一个 superblock 内能用一次 uint/ushort
装载取出，shift/mask 在寄存器内完成。`ld16` 的 2×byte load 同理合并为对齐 ushort
（body_off 对齐可证：pack 构造 `dn_offset`/`body_bytes` 全部 32B 对齐，
superblock 链 9×SB stride 为偶数）。
**推理依据**：字节→半字/字装载把内存指令数砍半到三分之一，同时每条 load 的在飞
字节翻倍——MSHR 占用效率提升是**微基准 ceiling 本身**的抬升（§3.1）。这是七个
中性实验没有做过的事：lane-run repack 改了布局但**仍是字节 load**；prefetch/宽载
实验动的是 x 或调度，没动 payload 装载粒度。**禁止外推声明**：ceiling 抬升幅度不可
预知；MSHR 模型若错误（Apple GPU 是按 cacheline 合并且无 slot 惩罚）则收益归零——
先用 microbench 单变量验证再谈集成。
**bitwise**：装载的是同一字节、LUT/算术序列不变，**bitwise 安全**。
**风险**：中。对齐证明必须对全部 codec/层成立（sf4 fallback 路径不动）；编译器可能
已经在合并部分 load（需要看反汇编/SASS 等价物——Apple 无公开 ISA 文档，
验证手段是 microbench A/B 本身）。

### C3. 合并行对：每 SG 处理 2 行对（gu）拉长流（预期收益：中；风险：低；bitwise：安全）

**做什么**：gu tile 从 8 SG × 1 行对改为 8 SG × 2 行对（r = tx*16 + sg*2），
每 SG 流 2×630-918B×2 = 2.5-3.7KB，TG 数减半（72 tile）。
**推理依据**：§3.2 的短流 ramp 问题——每 SG 在飞迭代从 9 升到 18，kernel 时长中
稳态流占比上升。成本是 tile 并行度减半，但 M1 decode 每 expert 仍有 72 TG × 8 =
576 SG 驻留候选，远超 32 核 × 驻留上限，并行度不亏。**禁止外推**：若瓶颈其实是
dispatch 间缝隙而非 kernel 内 ramp，收益趋零；与 C1 叠加可能互相干扰，A/B 需
单变量。
**bitwise**：行对内部 op 序列不变；simd_sum 归约每行独立——**bitwise 安全**。
**风险**：低。改动局限在 tile 索引算术。
**备注**：这是 2026-11-27 closure 文档列出的 "split-unit parallelism" 开放方向的
逆向（合并而非拆分）——closure 时代未测；方向选择取决于 §5 的 ramp vs 并行度
测量，两个方向只做一个。

### C4.（不建议现在做）nano 式 pair/quad dual-table、dedup 架构、MMA/MPP 迁移

- **明确禁止**：nano pair/quad dual-table 在 M1 Max 上是字节换并行的倒退（SKILL.md:4528
  死刑）；INK_MOE_FUSE/MMA/mpp 小窗迁移全部已有死刑判决（-50%/质量速度双输/leg96 REJECT）。
- expert dedup 是**第一杠杆但不在 kernel 层**（12-08 成本归因收官已升级其为路线级
  杠杆）；它砍的是真边际字节，与本文件任何 kernel 候选正交、不冲突。
- trunk 侧 nvfp4/int4 已暂停；x-read 寄存器缓存（MM 循环内 hoist）寄存器代价
  每 lane +8 寄存器/行，与 C1 方向冲突，**不推荐**。

---

## 5. 出手前的判决性测量（半天内，GPU 空闲时可做）

归因链上有两个未定数直接决定 C1/C2/C3 的取舍，测量成本极低：

1. **kernel 内 vs 缝隙分离**：TPROF/passlog 对 M1 decode 的 gu/dn kernel 执行时间求和，
  与 10ms expert 相对比。若 kernel 内已 ~170GB/s+，C1-C3 全部降档，改造重心转向
  串行链（dispatch 融合/megakernel，属别的路线）。
2. **occupancy 探针**：编译期宏打印 `sk_w13_chunk_mm<3,1>` vs `<3,8>` 的
   `maxTotalThreadsPerThreadgroup`（MTLComputePipelineState 属性，host 侧零成本查询，
   不需要 GPU 时间）——直接证实/证伪 §3.3 寄存器压力链条。
3. **microbench 单变量 A/B**：ink_sk23_gemv_bench 已有 cold-flush harness
   （/tmp/ink_sf4gemv_bench 同构可复用），C2 的 ushort-load 变体在 microbench 上
   先于集成验证 ceiling 是否抬升。**注意 microbench 的 E=48 并行度水分（§2.1(b)），
   生产形状 n_uniq=8-24 必须纳入扫描**。

---

## 6. 既有判决纪律核对（本分析不违反任何一条）

- 不做 LUT decode 微结构打磨的"第七次重复"：C1-C3 全部是结构变量（寄存器分配/
  装载粒度/流长度），不是 prefetch/staging/布局重排的同族重试。C2 与 lane-run repack
  的区别已论证（装载宽度 vs 布局）。
- 不改数值路径：C1-C3 全部 bitwise 安全（per-row op 序列不变），无需新正确性门；
  任何改变激活精度/归约树的方案（MMA/sparse 平面）不在本文件推荐范围。
- 字节流模型三次证伪的约束已内化：所有收益论证只挂在 expert 相的**实测边际成本**
  （~4ms/row/token，INK_SKIP_MOE 判别腿）上，不挂在字节账外推上。

## 7. 读过的关键代码/文档

代码（~/dageno-modelbench/strata-fork/engine/src/inkling2/metal/）：
- `ink_metal_codecs.metal`：`sk_sb_bytes`/`ld16`/`sk_w8`（L56-230）、`sk_w13_chunk`/
  `_tg`/`_mm`/`_mm_xstg`（L3397-3800）、`ink_moe_gu_sk23_tile`/`_mm`（L3827-3960）、
  `sk_w2_paired2`/`sk_w2_2pair_coalesced_mm`/`ink_moe_dn_sk23_tile`/`_mm`（L4230-4440）、
  `ink_moe_gu_sk23_stg`/`_lr`（L5340-5560）、`ink_moe_plan` binning（L3340-3396）
- `ink_metal_runner.h`：MoE dispatch 链/mm 阈值/env 门控（L3600-3860）
- `ink_gguf_loader.h`：expert body layout/`dn_offset`/`body_bytes`（L920-960）
- `tools/ink_sk23_gemv_bench.cpp`、`tools/ink_sf4gemv_bench.cpp`（microbench 构造与水分审计）

文档（~/dageno-modelbench/strata-fork/docs/inkling-optimization/）：
- `research/verify-kernel-utilization-probe.md`（§1-§11 全量：200GB/s 出处、roofline、
  14.04ms/row、leg96 REJECT、字节账）
- `SKILL.md`（定位阅读：L68 kernel 优先级、L240-470 verify 分解/closure/七次中性实验、
  L4528 sk23_mm 去重签名、L7487 MMA 死刑、L7608 sparse 平面、L7623 MMA 证据链闭合、
  L10875-10962 SF4 判决+字节模型证伪、L10962 成本归因收官）
- `research/mma-verify-port-design.md`（§0-§3：M-invariance 论证、InkSplash 对照）
- `research/wave90-verify-econ-scan.md`（§1：dedup 经济学与 re-read 吸收判据）
