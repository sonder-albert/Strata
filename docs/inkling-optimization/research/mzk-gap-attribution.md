# megakernel-zoo MLX 引擎 ~8ms/token vs strata Metal ~31ms/token:4× 差距归因

日期:2026-12-04。分析人:推理引擎矿工(deep-research 子任务)。
一手来源(全部本地核对,非转述):
- `~/dageno-modelbench/refs/megakernel-zoo/runs-mac/fable-c-m5max-{1,2}/`(progress.md、notes/summary.md、run.json)
- `~/dageno-modelbench/refs/megakernel-zoo/runs-mac/final-eval-20261123/result.json`
- `~/dageno-modelbench/refs/megakernel-zoo/runs-mac/baselines-mlx/`(machine.txt + results.txt)
- strata 侧数字:SKILL.md 流量模型 + `community/moe-tile-gap-analysis.md` + `community/nanoattention-v034-harvest.md` §4b ERRATA

**一句话归因:这 4× 里几乎没有"MLX kernel 魔法"——它是 ①投机摊薄(13.2→8.1ms,mzk 自己的数字)× ②硬件有效带宽差(M5 Max 实测 450-530GB/s vs M1 Max 实测 ~145GB/s,~3.5×)的乘积,再被 ③SQ-10 字节压缩(2.45 vs 5.6GB/token,反向 ~2.3×)抵消掉一部分;逐字节利用率两家在同一档,mzk 真正的工程领先在 verify 窗口的串行化空洞治理,而这正是我们已知的痛点。**

---

## 1. 8ms/token 的测量条件还原(先纠正问题的前提)

| 条件 | 实际值 | 出处 |
|---|---|---|
| 硬件 | **Apple M5 Max**(40 核 GPU,48GB,macOS 26.6.2),不是 M1 Max | runs-mac/baselines-mlx/machine.txt |
| 数字本身 | final-eval: **8,205 us/tok(synthetic HTTP)/ 5,173 us/tok(natural)**;run2 六次复测 8040-8333 / 5124-5300 | final-eval-20261123/result.json;fable-c-m5max-2/notes/summary.md |
| **是否投机** | **是。Track C = DSpark draft + copy(n-gram)提案 merged-verify 投机解码**,按"收到的 token"计时的 ms/token | run.json track=C;README Track C 定义 |
| 非投机对照 | 同一引擎 **one-token step ≈ 13.1-13.2ms**,greedy loop ≈ 12.4ms | run2 summary:"One-token step about 13100 us" |
| batch | B=1(投机只在单序列下工作;8 序列退化为 track-A 每 pass 一 token) | README limitations |
| 精度 | **无精度作弊**:experts 原生 NVFP4/MXFP8、trunk bf16(后改无损 12-bit 重编码,bitref 逐位验证);numeric gate rel_l2 median 0.024 vs fp64(上限 = HF BF16 实现的 2×),top1 与 fp64 一致率 1.0,token 与自身逐步 greedy 逐序列相同 | final-eval result.json gates;run2 summary §1 |
| 上下文/工作负载 | 64-token prompt、1024 greedy tokens、HTTP streaming 端到端;synthetic=三条合成 prompt 中位数,natural=散文/代码/应用题 | eval 协议(README benchmarks 节) |
| 基线对照 | 同机 oMLX-oq4e+DSpark 13,767/8,307 us;mlx-lm native 30,359;llamacpp-q4 25,130 | baselines-mlx/results.txt |

**关键纠正:"8ms vs 31ms 的 4×"是拿投机摊薄后的数字比我们的非投机数字。** 同口径对比:
- 非投机对非投机:**13.2ms(mzk)vs ~31ms(strata)= 2.3×**
- 投机对投机:**8.1ms(mzk)vs ~24ms(strata dspark tree 42 tok/s)= 3.0×**

投机对投机的差距反而更大——说明除了硬件,mzk 的 verify 窗口工程确实领先(见 §3)。

## 2. 逐字节对比:MLX 原生格式 vs SQ-10 每 token 权重流量

| | mzk(原生格式,M5 Max) | strata(SQ-10,M1 Max) |
|---|---|---|
| trunk dense | bf16 2.6GB/pass-read → 无损 12-bit 重编码后 ~1.95GB(6B/4 权重,19% 行有窗口外 outlier 保留 bf16 侧数组) | Q8_ROW ~110MB + 其余(SF4 实验 trunk 更小) |
| experts | NVFP4 ~6.1MB/expert;M=1 每 token 8 distinct × 48 visits ≈ **~2.3GB** | 混合 codec 平均 ~2.8MB/expert;每 token ≈ **~1.07GB**(8.6GB×16/128 上界估计) |
| unembed | bf16→8-bit draft 副本 + exact shortlist 重算;verify pass 读 0.46GB(8bit) | S6_K 358MB/tok |
| **M=1 合计必读** | **~5.6GB/token**(他们自己 modelinfo 的 must-read;100% MBU@565GB/s = 9.9ms) | **~2.1-2.8GB/token**(含 KV/ShortConv;SKILL.md 流量模型) |
| 实测达成带宽 | 5.6GB/13.2ms ≈ **425GB/s**(summary 自报 450-530GB/s 区间;MBU 0.70) | 2.45GB/31ms ≈ **79-90GB/s**;按本机实测有效带宽 145GB/s 折算 = 地板的 75-80% |

三个直接推论:

1. **SQ-10 的字节布局本身已经比 mzk 的原生格式紧凑 ~2.3×。** "SQ-10 打包不是最优、MLX 格式更小"的假设方向相反:mzk 根本没有压缩权重(12-bit 还是无损重编码),它快不是因为读得少。
2. **8ms 确实主要是 verify/投机摊薄 + 硬件带宽,不是精度或格式把戏。** 权重流在非投机路径每 token 全量读一遍,13.2ms 就是 mzk 的"DRAM 地板型"数字,和地板测算 9.9ms 差 33%(利用率 0.70-0.75)。
3. **strata 的 M=1 也已在地板的 75-80%**(SKILL.md 已定论)。两边非投机路径的"逐字节效率"差距只有 ~1.1-1.3×,**不是 4× 的载体**。

差距的乘法分解(非投机口径,2.3×):

```
时间比 2.3× = 字节比(2.45/5.6 = 0.44,我们占优)× 有效带宽比(530/145 ≈ 3.5-3.7×,mzk 占优)× 利用率比(~0.9-1.1,基本打平)
```

投机口径(3.0×)多出来的一段 = verify 窗口工程差距:他们 16 行 verify 的 expert 时间 28.5ms vs 字节地板 ~25ms(**88% 利用率**);我们 verify 边际 8.25ms/row(M4→M8),其中 ~5.7ms/row 是物理字节、**残余 ~5-9ms/row 是利用率/串行化空洞**(moe-tile-gap-analysis 的既有结论)。按字节比(我们 expert 2.8MB vs 他们 6.1MB)折算后,他们每字节 verify 效率约为我们的 2-2.5×——**这才是 4× 里真正"可移植"的部分。**

## 3. 可移植件清单(按 预期收益 × 证据强度 排序)

### P1. verify 窗口串行化空洞治理(single-sync / 静态依赖并发 / glue 融合)—— 收益大,证据强
- mzk 证据:整条 hillclimb 链的最大单项来源。胶合 kernel 融合(depth-mix+norm 折叠、message gates、k/v conv+clip、shortconv+residual)pass K=1 18.4→16.3ms、K=8 36.2→32.7ms(s0005);draft 链进 verify 图后每 cycle 一次 host sync(run2 s0002,~1%);他们最终仍有 ~860 个相关小 dispatch 占 cycle 的 ~3.4ms——**这是他们也没吃完的部分**。
- 我们的对应物:INK_EARLY_FLUSH 已落地待 A/B;intra-layer megakernel fusion(gridbar 探针)是 SKILL.md 点名的主结构杠杆;moe-tile-gap §4b 修正后 T4 排第二优先。
- 移植成本:**高**(动静脉手术)但方向已被两个独立引擎验证。预期收益:verify 边际的 5-9ms/row 空洞部分,量级 ~30-50% verify 成本。
- 注意他们 run2 的反面证据:"再进一步减少 host 往返需要固定行数,固定行数亏掉的和气泡省下的差不多"——**不要追求零 sync,追求无依赖 kernel 并发**。

### P2. merged-verify copy(n-gram)提案 —— 已落地(INK_COPY_PROP,5ac8704),此处作为确认记录
- mzk 消融证据(对照实验,同一机器状态):copy 提案值 **synthetic 8-12%、natural 25%**(DSpark-only 对照 8808/6847 vs 最终 8096/5124);tokens/event natural 3.77→6.69。匹配长度 ≥5 优于或等于 ≥8(run1 证据支持 5;s0014/s0015 改 8 后打平回退)。
- 关键架构点(与我们落地一致):copy 提案必须**并入 verify pass 共享一次权重读**,独立 ngram 管线(nanoattention 的 22.8 tok/s)是死路。
- 剩余工作:确认我们的 copy 行与 DSpark 行共享同一 K-row pass 的字节流(mzk 是 16 行 copy-verify 与 draft-verify 各自编译的静态形状图)。

### P3. 在线校准的 draft 深度成本模型 —— 收益中,证据强,成本低
- mzk:P(accept|depth, draft-prob bucket) 按请求在线校准+衰减,行数验证到"整前缀接受率 ≥ row_ms × 请求近期 tok/ms";synthetic -5.3%,natural 无差(其一半时间在 16 行 copy pass)。他们的替代结论同样有用:"任何在 ~25-35% 接受率截断的规则都在最优 1% 以内"。
- 我们的对应物:D-cut(q53 acceptance-by-position 校准前置,SKILL.md 定论"完整 c_k-confidence port justified,不能简化")。mzk 证据支持这个方向且给出量化上限:**别指望超过 ~5%**。
- 成本:低(host 逻辑 + 校准统计)。

### P4. 小 kernel 的延迟链 vectorization(保序前提下)—— 收益中,证据强(他们引擎内),成本中
- mzk s0012(纯 bit-identical A/B,最干净的证据之一):单线程长依赖链每次 load-iteration ~0.3us;把 conv/scale 计算摊到 32 lane、norm 由单 lane 保序求和、attention value 链每次迭代预载 4 key、小 pass 用 512 线程,bitref K=1/3/8/16 逐位不变,pass K=1 15.9→14.3ms(-10%),HTTP -7%。
- 我们的对应物:L13 rms_norm 等 TPROF 时间线上的小 kernel 群。**这条对我们 M=1 比对 verify 更相关**(M=1 是小 pass 极限)。
- 方法论赠品:他们证明了"保序 vectorize"是可行的——归约顺序不动,只动加载宽度和 lane 分布。

### P5. expert slots-of-4 + uniform pair-count branch + 每 simdgroup 一个 gate/up row pair —— 收益小-中,证据中,成本中
- mzk run2 s0011:16 行 pass expert 31.3→28.5ms(-9%),3 行 8.8→8.35(-5%);HTTP -1.7%/-3.0%。关键教训:run1 曾测 slots-of-4 更慢,**病因是 padding pair 和每 lane 16 个 accumulator,不是 slot 数本身**。
- 与 moe-tile-gap §4b 的关系:字节层去重我们已有且更优(8 行一批);这条的残值在 simdgroup 几何和 x-staging(他们做了我们没做的 smem staging,笔记估计就值几个百分点)。**排在 P1 之后,不是独立方向。**

### P6. exact-argmax 8-bit shortlist unembed —— 收益小,证据强但对我们可能不迁移,成本低-中
- mzk:8-bit unembed 副本给每行 argmax 出严格误差界,只有仍可能取胜的 1-2 个(文本)/~100 个(随机)vocab 行用精确 GEMV 重算,1344 行 0 失配;K=1..8 pass -0.6ms。
- 对我们:unembed 已是 S6(每 token 358MB,比他们 8-bit 副本还小),且 M1 上 GEMV 是字节 bound 不是算力 bound——**省的是算力不是字节,预期收益接近零**。记录为避免重复尝试。

### P7. fp16(IEEE half)激活替代 bf16 —— 数值质量件,不是速度件
- mzk s0004:同样的字节数、11 位尾数 vs 8 位,median logit error vs fp32 降 12×。这对 near-tie argmax 稳定性(我们 M=2 分叉问题)有潜在价值。
- 注意:这是质量/数值一致性投资,**不产生速度**;且需核对 strata 当前激活精度(我们 SF4 dequant 目标是 f16,大概率已满足)。

## 4. 不可移植件及原因

| 项 | 为什么不可移植 |
|---|---|
| **M5 Max 有效带宽 450-530GB/s vs M1 Max ~145GB/s** | 纯硬件差,占非投机差距的大头(带宽比 ~3.5× > 时间比 2.3×)。M6 级别机器才是解。这也意味着:**mzk 数字不能直接当 M1 Max 的目标函数**,我们 31-33 tok/s 的地板测算不受它动摇 |
| **12-bit 无损 dense 重编码** | 方向相反:SQ-10 trunk 已经是 Q8_ROW/SF4,比他们的 12-bit 更小。他们做这件事是因为原生 trunk 是 bf16。对我们是倒退 |
| **NVFP4 byte-table LUT dequant** | ERRATA 已定:我们已是 constant-memory LUT(更便宜),且 SQ-10 混合 codec 与其 fp4-pair 布局不兼容。死胡同,勿重启 |
| **MLX 框架本身(mx.compile / mx.fast.metal_kernel)** | 框架不是赢的原因:mx.compile 的静态形状 trace 消除的是 host 侧 graph 重建开销和 dispatch 间隙,我们 C++/Metal 引擎本来就没有 lazy-graph 开销——我们的对应问题是 dispatch 边界气泡,解法在手写融合+并发编码(P1),不在引入 MLX。反面证据:他们编译后仍有 ~860 dependent dispatches / 3.4ms |
| **fp64/bf16 无损性叙事** | 不构成速度差异,但构成质量差异的提醒:mzk 全程近无损(native formats + lossless 12-bit),我们 SQ-10 是有损转码(q43 已量化 termination damage)。**字节压缩是我们用质量换的,且在 2.3× 里只贡献 0.44 一项**——nvfp4 原生格式 PR 的价值因此反而是"质量回溯+格式原生",不是速度 |

## 5. 对 SKILL.md 既有结论的修正/确认

1. **确认**:SKILL.md "数值重校准"节的方向正确——mzk 非投机 13.2ms、spec 8.1/5.1ms 与记录一致;"M1 31tok/s 是 SQ-10 地板的 75-80%"维持不变。
2. **修正一处表述**:SKILL.md 写 "~8.0-8.1 ms/token on M5 Max = 1.5-1.6x oMLX+DSpark"——final-eval 实为 synthetic 8,205/natural 5,173 us,对 oMLX+DSpark 是 1.70×/1.62×;"8ms" 单指 synthetic HTTP 数字,natural 是 5.1ms,引用时应区分。
3. **新增量化锚点**:mzk 16 行 verify expert 利用率 ~88%(28.5ms vs ~25ms 地板)vs 我们 verify 边际含 5-9ms/row 空洞——verify 窗口利用率差距 ~2-2.5×/字节,是投机口径 3.0× 里硬件解释不了的部分,也是 P1 的目标函数。
4. **不要重启**:INK_MOE_FUSE 0.44× 否决、LUT dequant 死胡同、pair/quad dual-table 不搬,mzk 证据均不与之冲突(expert slots 是几何不是字节去重)。

## 6. 如果只做一件事

把 P1(verify 空洞治理:无依赖并发编码 + glue 融合 + single-sync)作为下一个结构杠杆立项,目标函数不是 mzk 的 8ms,而是 **verify 边际从 8.25ms/row 压向 5.7ms/row 物理字节线**——这是唯一同时被 mzk、nanoattention、我们自己的 moe-tile-gap 三方证据指向的同一堵墙。P3(D-cut 类在线深度校准)成本最低先行落地,它同时为 P1 的效果测量提供干净的 baseline。
