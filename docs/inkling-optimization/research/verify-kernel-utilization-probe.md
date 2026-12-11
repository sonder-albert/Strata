# verify kernel 带宽利用率探针:边际行成本是真带宽瓶颈,达成率仅 ~25% DRAM 峰值

> 日期:2026-12-08 01:45-02:00 台北。触发:wave91 ubar 判决"verify kernel 投资转向 per-slot
> re-read 调优"后的第一步测量。工具:/tmp/vkbench/ink_verify_kernel_bench.cpp(生产
> ink_mpp_moe_gu/dn_dir SF4 kernel,合成 expert 字节,纯计时无数值验证)+ ink_roofline
> 纯流读对照。GPU 空闲期测量,无权重进程并存。**工具待入库 strata-fork/tools/**。

## 1. 判决三数

| 量 | 值 | 出处 |
|---|---|---|
| M1 Max 纯流读 roofline | **287-339 GB/s**(64MB-1GB 扫描) | ink_roofline.metal |
| 生产 SF4 moe_gu/dn_dir 达成带宽 | **74-85 GB/s**(TM16 生产形状,E=32 冷数据) | ink_verify_kernel_bench |
| 利用率 | **~25%** roofline;**理论余量 3.5-4×** | 比值 |

结论:**verify/decode 的 MoE 权重流是真 DRAM 瓶颈,但 kernel 只吃到了约四分之一的
可用带宽。per-row re-read 调优空间巨大且不需要改架构——tile 组织/流水化/占用率是出手点。**

## 2. 对 wave91 ubar 判决的修正(数据稀疏性勘误)

93-ubar-capture 的 vf 成本拟合 **ms = 31.9 + 12.84·rows 不可信**:
行分布严重偏斜(rows=8 占 246/263,rows=16 仅 4 个高杠杆点),R²=0.89 是杠杆伪影。
更诚实的对照:rows=8 中位 133.8ms vs rows=16 中位 255.7ms ⇒ 隐含边际 **~15ms/row**
(区间 10-15ms/row,与拟合同量级但置信度低)。**uba  ū(n) 测量本身不受此影响**,
REREAD-TUNE/CONDITIONAL 分桶判决维持,但"12.84ms/row"这个数字不应再引用,
应以"~10-15ms/row,M∈[4,16] 区"表述,并注明需要宽行距扫描腿补数据。

## 3. 机理链(闭环)

1. verify 行窗口 M 典型值 4-9(nd 扫描上限),M1 Max=Apple7 ⇒ `mpp_moe_min_m=16`,
   **典型 verify 窗口永远走不进 mpp moe_dir 分组 GEMM 路径**,
   落在 sk23 GEMV 平面(ink_moe_gu_sk23,n≥2 时 threadgroup 内 4-row 复用 tile)。
2.  ū(n) 低(n=2 仅 0.94,n=9 降至 0.57)⇒ 每行大部分专家 distinct,
   **每行 ~48MB 权重流量结构性不可去重**——dedup 架构冻结判决维持正确。
3. 但 48MB @ 340GB/s 应只要 ~0.14ms/row/层-pass 全摊后约 ~5ms/rows=8 窗口;
   实测 rows=8 窗口 133.8ms。差距来自:kernel 达成仅 ~85GB/s(4× 损失)
   × 36 层-pass 串行 × attention/trunk 串行依赖。
4. kernel 内损耗的可能来源(未逐项分离,列为调优假设):
   SF4 逐权重 LUT 解码的指令开销、K-loop 双 barrier 无流水(权重解码与 MMA 串行交替)、
   threadgroup 数少时占用率不足(E×36 tile 在窗口小、层内并行度受 tile 计数限制)。

## 4. 出手点排序(按期望收益/成本)

1. **GEMV 平面带宽利用率调优**(sk23/sf4 GEMV 内核: wider lanes per row、
   K 拆分多 threadgroup、减少 barrier 串行)——目标 85→250+ GB/s,
   预期 verify 窗口成本降 2-3×,纯 kernel 工作不动架构,逐位性按 plane 纪律单独验收。
2. **INK_MPP_MOE_MIN_M=2 实验**(env 已存在):让 M∈[2,15] 窗口也走 mpp dir 路径。
   注意:matmul2d 数值平面 ≠ GEMV bits,属"自洽实验平面",速度 A/B 可作,
   正确性门按 serving-exactness per-request 口径单独验收;若带宽或占用率更优,
   值得一次 A/B。**已入队 leg 96**(下方)。
3. dedup 架构:维持冻结。除非 kernel 调到 roofline 后重测 r(n) 翻转。

## 5. 验证腿 96 结果(2026-12-08 01:49 落地,2.8min):mpp-dir 小窗迁移 REJECT

实测(单槽 parallel=1,draft on,4 prompt × 2 轮):
| 臂 | tok/s | 接受率 |
|---|---|---|
| A 默认 sk23 GEMV(min_m=16) | **42.42** | 83.7% |
| B INK_MPP_MOE_MIN_M=2(mpp dir) | 36.74(**慢 13.4%**) | 86.7% |

**判决(预注册命中第二分支):mpp 分组 GEMM 路径在小 M 窗口是负优化**——
tile 分桶/plan/gather/combine 的固定开销在 M=4-9 下超过 GEMM 收益。
逐位性:8 请求中 5 一致、3 发散(essay@116/code@318)——按实验平面纪律
(两平面 reduction 几何不同)+ batchinvar 新口径,不构成腐败证据,不阻断判决。
**路线修正:带宽利用率调优必须落在 sk23 GEMV 平面本身**(wider lanes/K-split/
barrier 流水化),mpp-dir 迁移分支关闭。

## 6. 局限

- 微基准用随机字节合成 expert,SF4 LUT/scale 数值分布真实但无非均匀性;
  计时语义不受数值影响(无数据相关分支),成立。
- 未分离 gu vs dn 的流水线重叠贡献;未测 INK_MOE_FUSE 路径。
- roofline 是顺序读;expert 体重定向下的行内 stride 模式可能略低,但 25% 差距
  远超 stride 惩罚量级。


## 7. 探针第二轮:判决翻转——带宽不是 verify 边际成本的主因(2026-12-08 02:10)

**关键反转数据(timeline-collect 生产测量,gpu 时间轴,n≥76/行):**

| M | gpu ms/forward | 隐含边际 |
|---|---|---|
| 1 | 30.7 | base |
| 4 | 86.5 | +18.6ms/row |
| 8 | 119.9 | +12.7ms/row |
| 10 | 161.4 | +14.5ms/row |

拟合 **ms = 25.0 + 14.04·M**——与 ubar 的 ~12.8ms/row 独立吻合,这个数字是真的。

**但流量账对不上**:边际行的 distinct expert 字节(ū≈0.6-0.9 × 8/128 × 1.46MB × 36 层-pass)
只有 **~2-4MB/row**,按生产 sk23 GEMV 冷读实测 ~200GB/s(n/exp=1, cache-flush 后)只要
~15-20μs/层-pass、全 forward ~0.6-1ms——**MoE 权重流只占 14ms/row 的 5-8%**。
即使 trunk/mpp-dir 流的 85GB/s 按全量 48MB 上界算也只解释 ~4ms。
**~8-10ms/row 的成本至今未归属**——候选:attention KV 行读取、逐行无分摊的串行 kernel 链、
dispatch/同步开销(scatter 于 36 层-pass 的数百次 dispatch)。

**修正 §1 判决**:mpp kernel 25% 利用率是真测量但**不影响主干判决**——
verify 窗口根本不走 mpp 路径(min_m=16),走的 sk23 GEMV 平面冷读 200GB/s 够用。
**调优重心从"kernel 带宽"转向"M-scaling 成本归属分析"**:
下一步=timeline probe 在 M=1 vs M=8 下的 per-pipeline 对比,找出随 M 线性增长的
kernel 家族(attention? KV store? unembed?),那才是真正出手点。
EcoSpec 的含义反向加强:既然每行边际成本 90%+ 不是 expert 字节而是**行本身的存在**,
减少 verify 行数(提高 draft 精度/cost-aware selection)的价值上限比 expert dedup 大得多。

## 8. 当前有效数字汇总(勿引用已废弃值)

- ~~12.84ms/row(ubar 杠杆拟合)~~ → **14.04ms/row(timeline n≥76 拟合,两源互证)**
- mpp matmul2d SF4 达成 74-85 GB/s(真,但只在 M≥16 路径,非 verify 主战场)
- sk23 GEMV 冷读 ~200GB/s(n=1),热缓存 576GB/s(生产权重大小热不了,取冷值)
- leg 96:mpp 小窗迁移 REJECT(36.7 vs 42.4 tok/s)


## 9. segprof 探针+全局账目:真正的风暴中心是 decode 主干而非 verify(2026-12-08 03:10)

**segprof_probe 落地**(tools/segprof_probe.py,6 prompt × 192 tok):M-scaling 斜率
多为噪声(prefill M=17-23 混入),但两个常驻正斜率值得记录:
ink_embed_q8row +0.97ms/row、ink_unembed_argmax_m_sk6 +0.59ms/row(M2-4 区 5-7ms/段,
即 unembed 确实按行付费但量级只有 ~1ms/row 而非 9.8ms——§7 的 T10 读数是
prefill 混合伪影)。归因到个体 kernel 的路线在此打住:**段归因粒度(barrier 首个
pipeline)+ prefill 污染使其不可信,不再深挖**。

**决定性的是全局流量账(纯计算,无任何新测量):**

| 口径 | 每 token 权重流量 | @300GB/s roofline |
|---|---|---|
| loop 3-pass 全量重读 | ~1416MB(trunk 646+unembed 350+MoE 8×1.46×36) | **4.7ms** |
| loop 权重跨 pass 缓存命中 | ~1136MB | 3.8ms |
| **实测 fwdM1 gpu** | — | **30.7ms** |

**decode 离 roofline 差 6.5-8.6×。** 按 kernel 分族校准:SF4 matmul2d 实测 74-85GB/s
(3.5-4× 损耗)、sk23 GEMV 冷读 ~200GB/s(1.5× 损耗)——若 trunk GEMM(q8/bf16/sk6 混合)
也在 85-150GB/s 区间,整体加权正好落在 6-8× 区间,账目闭合。
**结论:30ms 的 decode 成本大头是 kernel 层带宽损耗,不是架构性必然。**

**路线含义(优先级重排,这是本轮探针的最终判决):**
1. verify 边际成本 14ms/row 之谜降级——它很可能就是"decode 低效内核在更多行上
   重复"的同一件事,不是 verify 特有的病。
2. ** decode 主干的 kernel 带宽利用率(85-200GB/s → 250+)是 M1 Max 上最大的
   单点优化,潜在 2-3× 端到端,远超任何 spec/draft 技巧的收益上限。**
3. EcoSpec/draft 精进的价值比重估:verify 频率降低的收益被 decode 低效放大,
   但如果 decode 修好了,spec 的相对收益反而回到 acceptance 经济学本体。
4. kernel 出手的具体顺序:先量 trunk GEMM 各族(q8row/bf16/sk6/mm8)的达成带宽
   (微基准同构于 ink_sk23_gemv_bench,成本半天),找到最痛的一族再重写。
   MoE 冷读 200GB/s 已接近可接受;SF4 mpp 的 85GB/s 只在 M≥16 路径,优先级降档。


## 10. trunk GEMV 带宽实测 + 精确 manifest 账(2026-12-08 03:50,判决再修正)

**精确 manifest 审计(sq10.strata 一手字节)——每 token decode 权重流:**

| 组成 | 字节/token | 编码 |
|---|---|---|
| loop trunk(L6-17 × 3 pass,attn+ctrl 主导) | **1365MB** | 几乎全 Q8_ROW |
| unembed(每 forward 一次) | 358MB | S6_K |
| outer trunk(L0-5/18-23) | 354MB | 混合 |
| MoE 活跃 expert(8×1.46MB×36 层-pass) | ~420MB | sk2/3+SF4 |
| **合计(无跨 pass 缓存)** | **~2077MB** | roofline@300GB/s = **6.9ms** |

**trunk Q8 GEMV 达成带宽实测(ink_q8gemv_bench,冷 DRAM 流,~940MB 工作集):**

| 形状 | mv1 | wide | vs roofline |
|---|---|---|---|
| 2304×2304(5.3MB/矩阵) | 228 GB/s | 208 | **76%** |
| 9216×2304(21MB) | 297 | 310 | **99-103%** |
| 2304×768(1.8MB,wk/wv 形状) | **157** | 144 | **52%** |

**判决修正:kernel 在production 形状下并不差(52-103% roofline),没有单一重写
目标。** 实测 30.7ms vs 混合达成带宽口径理论 ~11-13ms 的剩余差距是**结构性分散
损耗**:小矩阵(wk/wv)52%、逐 kernel launch/同步开销摊在数百次 dispatch 上、
draft 自身的 5.5ms/step(draft 只有 606MB,自身也在低效区)、以及 pass 间权重
不命中缓存(loop trunk 467MB/pass > SLC,pass2/3 全 miss)。

**最终路线判决(覆盖 §9 的乐观表述):**
1. decode kernel 重写**不是** 2-3× 杠杆——带宽侧至多 ~1.2-1.4×(小矩阵形状优化+
   launch 开销),属于渐进改良不是风暴中心。
2. **真正的结构性杠杆是字节/token:2077MB 里 loop trunk 1365MB 占 66%。**
   - 跨 pass 权重复用是唯一架构自带的免费午餐,但 467MB/pass 超过 SLC 必然 miss;
     除非 trunk 进一步量化(nvfp4/int4 trunk → 流量减半 → 232MB/pass 进 SLC 射程
     → pass2/3 缓存命中正反馈)。**这是 nvfp4 PR 的隐藏第二收益,值得在 PR 跟进
     和后续量化工作中显式计入。**
   - draft 侧 EcoSpec/acceptance 价值重估回常态。
3. verify 14ms/row 与 decode 30ms/token 同根:都是 ~2GB/token 字节流在 150-300GB/s
   有效带宽下的必然结果。**spec decoding 的收益上限因此被字节流硬约束**:
   verify 行再便宜也要流 trunk 权重(行内分摊),每行 expert+KV 是真边际。
   剩余可压缩空间主要在 trunk 量化与 pass 缓存命中,不在 kernel 重写。


## 11. 缓存命题证伪尝试失败记录(2026-12-08 04:10,勿重复)

ink_passcache_probe(sweep1/2/3 同 arena 复扫+1GB flush 对照)数据不可判:
235MB arena sweep2 反而比 sweep1 慢 2×、467MB flush 后比 flush 前快——
测量被 CPU flush 共享缓存一致性、频率/热噪、dispatch 链编码开销污染,
**该探针形态对 SLC 容量标定无效,勿在此方向上继续投入**。
跨 pass 缓存命中问题转为:在 nvfp4 trunk pack 落地后直接做生产 tok/s A/B
(量化收益与缓存收益自然捆绑,无法也无需分离),不做单独标定。
§10 路线判决维持不变——其依据是字节流硬约束,不依赖缓存标定。
