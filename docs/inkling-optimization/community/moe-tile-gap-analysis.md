# MoE tile 差距分析:verify ~15ms/row 的边际成本到底浪费在哪里

日期:2026-12-01。纯静态源码分析(未编译未跑 GPU)。
对照材料:
- 我们:`strata-fork/engine/src/inkling2/metal/ink_metal_codecs.metal`(ink_moe_plan L2722,gu/dn tile L3218/L3549,fused worker L3674)+ `ink_metal_runner.h` 调度 L2560-2760
- nanoattention v0.3.4:`/tmp/nanoatt-probe2/src/mega/inkling_fast.metal`(grouped up/down L2900+,route+group L5153,LUT L1685+)+ `exec.zig` kernel 选择 L1698-1762

---

## 0. 裁决(先给结论)

**权重共享这件事我们已经做对了,而且做得比 nano 更省字节。** verify 边际 ~15ms/row **不是**"同一 expert 被多行重复读权重"造成的——`ink_moe_plan` 的 GPU binning + `sk23_mm`/`sf4`/`mx8` 全部 kernel 变体都按 expert 分组、按 pair 批喂寄存器,每个 distinct expert 的权重在 DRAM 层面只流一遍。

按字节流量核算,15ms/row 的分解大约是:

| 成分 | 估算 | 性质 |
|---|---|---|
| 新增 distinct expert 权重(不可约) | ~5.5-7 ms/row | 物理下限,任何实现都省不掉 |
| KV/attention 边际(多 slot 场景) | ~0.5-1.3 ms/row | 不可约,随 ctx 长度 |
| **残余:利用率/串行化空洞** | **~5-9 ms/row** | **这才是真正可攻的部分,但它不在 tile 共享层** |

关键证据:拟合实测曲线 M1→M4 边际 16.3ms/row、M4→M8 边际 8.25ms/row——**边际随行数递减**,这正是去重生效的签名(若每行独立读权重,边际应为常数 ~12ms/row 且不递减)。nano 自己在 M3 Ultra 的 marginal 是 4.1ms/row(r=1 16.8ms → r=8 45.6ms),其专家是 nvfp4 ~6.1MB/expert(我们 SQ-10 混合 codec 平均 ~2.8MB),按各自带宽折算后"实测/理想字节"比率都在 1.6-2.3 区间——**我们与 nano 的利用率差距为零,他们并没有在 tile 层领先我们**。

因此:harvest 报告 T2 里"这正是我们 M1 Max 上 verify 边际 ~15ms/row 的成因"一句**需要修正**——grouped tiles 我们已经有了,15ms 的成因一半是物理字节,一半是利用率空洞。nano 真正值得搬的东西在别处(见 §5/§6)。

---

## 1. 问题一:每个 distinct expert 的权重是否只读一次?——是,且批宽优于 nano

### 我们的实际逻辑(逐行核对,不是注释)

`ink_moe_plan`(L2722):128 线程 TG,线程 e 扫全部 P=M×8 个路由,按 expert counting-sort:
- `tiles[pos_t + ti] = (e << 16 | rem, pos_p + ti*32)`,tile 按 **32 行**切分;
- verify M≤8 时 P≤64,单 expert 命中数 c 的均值只有 64/50≈1.3,c>32 的概率实际是零 → **每个 distinct expert 恰好 1 个 tile**;
- `pair_list` 把同一 expert 的所有 (row,slot) 路由连续排布。

`ink_moe_gu_sk23_tile`(L3218,verify 默认路径):grid = (144, n_uniq),每个 TG = 1 expert × 8 个输出条带:

    for (t0 = 0; t0 < n; t0 += 8) { mm = min(8, n - t0); ... sk_w13_chunk_mm<F,MM>(...) }

权重在 k-chunk 循环里**每次迭代加载一次、喂 mm 个寄存器 accumulator**。c≤8 时**单遍**读完该 expert 全部权重;即便 c>8,重复读也发生在秒级相邻的周期间(L2/SLC 命中),DRAM 流量仍是 1 遍。`sf4`/`mx8`/非 mm 的 `ink_moe_gu_sf4` 等所有变体结构相同(批宽 4)。dn 侧 `sk_w2_2pair_coalesced_mm` 批宽 2,c≤8 时 ≤4 遍 L2 级重读、DRAM 仍 1 遍。

**所以:一个 expert 命中 8 行时,是 1 个 tile、8 行共享同一遍权重流(gu 批 8、dn 批 2)。不是多行各读。**

### nano 的语义(对照)

`mk_route_topk_group_tiles` 产出 pair(≤2 行)/quad(≤4 行)两张表(`exec.zig` L1698-1762 三种 tile_mode);up 用 pair 表、down/mx 用 quad 表。**一个 expert 命中 8 行时,up 被拆成 4 个 tile、权重流 4 遍**,down 拆 2 个 tile、流 2 遍。

这不是缺陷而是**刻意的字节换并行**:tile 越小并发 sub-SIMD 组越多。M3 Ultra(~800GB/s)带宽便宜、并行度贵;M1 Max 相反。nano 的 dual-table 是带宽富机器的取舍,**我们按 8 行一批是字节最优,方向正确,不应向 nano 看齐**。

### 这解释了什么、没解释什么

不可约边际:第 m 行新增 distinct expert 期望 = 8×(120/128)^(m-1)(top8/128 均匀),rows 2-8 平均 ~6.2 个/行。每 expert 每 visit 全权重 ≈ 8.60GB/(24×128) = **2.80MB**,48 个 layer-visit(12 非循环 + 12 循环层×3 遍):

    6.2 × 2.80MB × 48 ≈ 830MB/row → 145GB/s 下 ≈ 5.7ms/row

实测平均 ~11.7ms/row(M1→M8)。**即约一半的边际成本是物理字节,去重再完美也省不掉;且 12 个循环层×3 遍独立路由是这 48 里面 36 的来源——跨 pass 的 expert 复用才是字节层的下一个大头(另有专档跟踪)。**

---

## 2. 问题二:dequant 是 LUT 还是位运算?——我们已经是 LUT,且形式更便宜

- nano:`mk_fp4_pair_h2_lut`(256×half2)+ e4m3 `mk_e4m3_h_lut`(256×half),constant 表在 kernel 启动时拷入 **threadgroup** memory(`tg4`/`tg8`),decode 全表查。他们实测 32.6→30.4ms@16rows 的收益是**相对他们自己的位运算版**。
- 我们:SK2/SK3 用 `kS2Lut`/`kS3Hi` **constant memory** LUT(一次字节查表出 float4);SF4 用 `kE2M1` constant LUT。constant memory 在 Apple GPU 上有专用缓存,不需要 threadgroup 拷贝,形式上更便宜。仅 `e4m3_to_f32`/`ue8m0_to_f32` 是少量位运算(scale 每 16 元素一次,占比极低)。

**裁决:死胡同,不用搬。** 且 SQ-10 是 2-3bit 混合 codec 而非 nvfp4,nano 的 fp4-pair LUT 布局根本不适用;若未来走 nvfp4 原生 PR,直接照抄其 LUT 即可,无研究成本。dequant 是 ALU 层优化,而 MoE 是 DRAM-bound,即便白送也只在个位数百分比。

---

## 3. 问题三:跨 TG 同步——park/drain 不在默认路径的成本里

- 我们的 fused worker(`ink_moe_fused_sk23`,L3674)是 **`INK_MOE_FUSE` env opt-in,默认关**(runner L2650)。默认 verify 路径是 gu/dn 两个独立 dispatch + barrier——**与 nano 完全同构**(他们也是 router/group、up、down、combine 顺序 dispatch)。
- nano 的"零同步"准确含义是 tile 间无生产者-消费者依赖、无 in-kernel 原子排序;这一点**我们的非 fused 路径天然同样成立**(tile 全部独立)。双方都有 gu→dn 的相位 barrier。
- 所以:park/drain **不是** 15ms/row 的既有成本。反过来,它是我们已经建好但**尚未打开**的优化:消除 gu/dn 相位 barrier(dn(A) 与 gu(B) 重叠),理论上是利用率空洞的一部分解药。协议已审计闭环(2026-11-29),AGX 安全性靠 ticket+park 而非 spin,缺的是 A/B 实测。**第一优先实验:`INK_MOE_FUSE=1` 在 M=4/8 verify 下的 TIMELINE 对比。**

---

## 4. 问题四:tile 形状——meta[4..13] 配置没错,但 x/h_act 的未分块重读是两边共同的原罪

meta 配置核对:gu 8-row/TG(sk23)、dn 32-pair(16 输出对)/TG、mm tiles 36 列——与权重行数 1152 的整除关系都是精确设计的(144×8=1152、72×16=1152、36×32=1152),几何上没有浪费 lane。与 nano pair/quad 的比较见 §1:**我们的形状字节更优,不构成差距**。

真正值得点名的是**激活侧流量放大**(两边都有,nano 一样没解):
- gu:每个输出条带 r(1152 个)的 k-loop 会把该 pair 的 x 行(2304×4B=9KB)完整读一遍 → 单 expert 单 pair 的 x 读取量 = 1152×9KB ≈ **10.6MB,是其权重的 ~4-5 倍**;
- dn:同理,h_act 行 4.6KB × 1152 输出 ≈ 5.3MB/pair;
- 这些命中 L2/SLC 而非 DRAM(x 行全 visit 只有几十 KB,常驻),但消耗的是同一内存系统的片上带宽。
- **然而**:M=1 时这个放大已经存在(x 放大 ~5.5×),而 M=1 的 expert 时间 ~7.4ms 与"1.09GB÷145GB/s=7.5ms"的纯 DRAM 字节账吻合——说明 M=1 时片上放大**没有**构成瓶颈。M=8 时放大率仅从 ~5.5× 升到 ~7×,不构成边际剧增的解释。
- 结论:x-staging(`INK_MOE_XSTG` 变体已存在但只 stage mm≤2 且默认关)是**正确的方向、未知的收益**,值得一次 A/B,但静态证据不支持它是 15ms 的主因。nano 没做这件事,megakernel-zoo 做了(slots+smem)且实测 -5.6%——量级预期就是几个百分点。

---

## 5. 那么残余 ~5-9ms/row 在哪里?——静态分析能给到的最诚实答案

字节账之外的残余,按嫌疑排序:

1. **gu→dn 相位 barrier + 48 次 visit 的串行 dispatch 链**(每 visit: router→plan→gu→dn→red8/sconv,4-6 个互相依赖的 kernel)。每个 kernel 的启动/收尾气泡在串行链上不可隐藏,verify 行越多链上各 kernel 越大、尾部越明显。nano 的解法不是 tile 而是 **single-sync 流水线(T4)+ `d2_concurrent` 无 barrier 并发 encoder**——把无依赖 kernel 编进同一 CB 并发、每 cycle 一次 host sync。**这是 nano 相对我们真正领先的地方,也是 harvest T4 应该上调优先级的原因。**
2. **c 很小时每 expert 固定成本不摊薄**:c=1 与 c=8 的 expert 权重字节相同——这是物理,不是浪费;但 kernel 内 k-loop 的 lane 利用率在 c 小时有 ALU 层损失,DRAM-bound 下应为二阶。
3. **dispatch 级利用率尾巴**:gu grid = 144×n_uniq 足够大;但 dn 之后 red8/sconv 是小 kernel,48×~5-10µs 级依赖气泡累计可达毫秒级/步。注意这部分与行数无关的成分在 M=1 已付过,对"边际"的贡献有限,主要解释绝对时间。

诚实边界:静态分析无法区分 1/2/3 的占比。两个廉价判别实验(都不需要新代码):
- `INK_MOE_FUSE=1` A/B:若 M=4/8 marginal 显著下降,则相位 barrier 是主项;
- `INK_TIMELINE` 对 verify step 做分段,看 gu/dn/red8 各段占比与 M 的缩放曲线。

---

## 6. 移植决策矩阵

| nano 技术 | 裁决 | 理由 |
|---|---|---|
| grouped tiles / 按 expert 去重 | **已有,且我们更优**(批 8 vs pair2/quad4) | §1;勿向 pair 表倒退 |
| pair/quad dual-table | **不搬** | 带宽换并行,适配 800GB/s 的 M3 Ultra;M1 Max 上会放大 DRAM 重读 |
| byte-LUT dequant | **不搬** | 我们已是 constant-memory LUT,形式上更便宜;ALU 层非瓶颈 |
| 零同步静态调度 | **已有**(默认路径同构) | park/drain 是 opt-in 增强,不是负担 |
| fused gu+dn(park/drain) | **打开并实测**(已建好) | 消除相位 barrier,对准残余空洞主嫌疑 |
| **single-sync 投机流水线 + concurrent encoder(T4)** | **搬,优先级上调** | nano 真正领先项;攻击串行 dispatch 链 |
| MMA 化 verify trunk(T3) | 选择性搬 | 我们 trunk 已用 `mv` 寄存器 GEMV 按行共享权重(已核实 q8row_mv M≤8 路径一次权重读喂 8 行),字节层已摊薄;MMA 的价值在数值一致性与计算密度,不在字节——优先级低于 T4/fuse |
| x-staging | 小修后 A/B | xstg 变体 mm≤2 的局限先补;量级预期个位数百分比 |
| AngelSpec D-cut(T1) | **搬,收益最直接** | 直接砍掉低置信 verify 行——每行边际物理成本 ~6ms 不可约,少提一行就省一行,这是唯一绕过物理下限的路 |

---

## 7. 修正 harvest 报告的一处归因

`nanoattention-v034-harvest.md` T2 中"rows=8/top_k=8 时 64 个路由撞到 ~64/128 distinct……这正是我们 M1 Max 上 verify 边际 ~15ms/row 的成因"——前半的数学也有误:64 路由在 128 expert 下的期望 distinct 是 128×(1-(120/128)^8) ≈ **50** 而非 64;且我们的实现已经按 expert 去重。T2 作为"移植项"降级为**已完成项**;T2 的位置应由 T4(single-sync)与 fused-MoE 实测接替。

---

## 附:关键数字速查

- SQ-10 expert 平均大小:8.60GB/(24 层×128) = 2.80MB/expert/层(w13+w2 混合 S2/S3/SF4)
- nano nvfp4 expert:~6.1MB/expert/层(w13 4.15MB + w2 1.93MB,按 2304→1152→2304 nvfp4 核算)
- 新增 distinct expert/行(rows 2-8 平均):~6.2;边际权重字节 ≈ 6.2×2.8MB×48 ≈ 830MB/row
- 机器有效带宽(既有流量模型):145GB/s → 不可约边际 ≈ 5.7ms/row
- 实测边际:M1→M4 16.3ms/row,M4→M8 8.25ms/row,平均(M1→M8)~11.7ms/row
- nano 参照:r=1 16.8ms → r=8 45.6ms,marginal 4.1ms/row @ M3 Ultra;按字节和带宽折算后与我们是同一利用率水平