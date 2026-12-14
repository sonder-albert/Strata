# x-quant 缓存架构设计（I4G64S mv1 算术瓶颈破解 · H2 速度门关键路径）

2026-12-14 冻结（设计态，未动工）。上游依赖：
- `design/trunk-int4-quality-gate-prereg.md`（H1≥99% / H2≥1.35× 双门）
- `design/i4g64a-metal-kernel-spec.md` ERRATUM 2026-12-14（封顶撤销：真瓶颈是 kernel 算术非字节流）
- SKILL.md 2026-12-14 竞速判决：fp32-x 0.138ms → xq8-pergroup 0.088ms（精度 FAIL，worst_rel 7.14，形态错误）→ **xq8-prequant 0.065ms（2.1×，形态正确）**

**投资前提（显式声明）**：本架构只在 H1 质量门有活路时值得实现——vanilla 过 H1，或 GPTQ 救援过 H1。
若 H1 双形态全死，int4 trunk 线关闭，本文档归档不实施。设计先行不违此前提（GPU-free）。

---

## 0. 问题陈述

I4G64S mv1 kernel 实测与 Q8 基线持平（29.8 vs 30.29 tok/s），字节流减半而速度不涨：
瓶颈在 **每权重字节的 ALU 操作**——nibble 展开后与 **fp32 激活** 做 fp32 点积，
乘加宽度没有随权重位宽下降。竞速实验证明破局形态：把激活预量化成 int8 并缓存，
GEMV 内层改 int8×int4 整数点积（idot），单 kernel 2.1×。
**但激活量化本身有成本**：若每次投影现算（xq8-pergroup 变体），quantize 循环
吃掉大部分收益且 per-group amax 形态精度 FAIL。唯一正确形态是
**按消费点缓存 prequant 结果**——b_in3 三槽输入被 6-8 个投影共享，
量化一次、全部投影复用，prequant 成本摊薄到近零。

## 1. 量化格式（与竞速 kernel 逐字对齐，已实测）

- `ink_i4_xquant_row`：**全行对称 int8**。qs = max(amax/127, 1e-12)，xq[c] = clamp(round(x[c]/qs), ±127)。
  per-row 单 scale，K=2304 一行一组（**不做 per-group**——竞速已判死刑）。
- 布局：XQ int8[K] + QS fp32 单值，per (slot, m-row)。
- GEMV 消费数学：`contrib = sc_w * qs * (idot - zn * isum)`，其中 idot=int8·int4 整数点积、
  isum=Σxq per group、zn/sc_w 是权重侧的 zero/scale——与 I4G64S 权重格式契约不变。

精度预算：x int8 RMS 噪声 ~0.4%（竞速 kernel 注释实测口径），
相对 int4 权重噪声（19-21dB SNR）从属。注意叠加语义：噪声是相加不是相消，
H1 门的 bench 必须在 **x-quant 开启态** 下跑才有判决力（见 §5 验收协议）。

## 2. 缓存对象与生命周期

消费点现状（ink_metal_runner.h 逐行核实）：
- b_in3 [3 slots, M, 2304]，per visit 写入链：attn_res_mix_norm / ctrl_fuse / apf_rms fold
  的全部 norm writer **之后**、投影 dispatch **之前**有唯一序点——
  与 INK_ACTCAP tap 点同位置（2931-2941 行注释语义）。
- 消费映射（xins[8] 实测）：wq/wr/sink/gate_attn 吃 slot0（in_q），
  k_sconv 吃 slot1（in_k），v_sconv 吃 slot2（in_v）；
  **SWA && !has_msgs 层三槽合一（in_k=in_v=in_q=slot0）——prequant 只算 slot0，省 2/3 成本**。
- nproj = is_swa ? 6 : 8，所有投影共享同一（至多 3 条）量化行。

缓存结构：
```
b_xq  int8 [3, MB, 2304]      （对齐 b_in3 形状，MB=max_batch）
b_xqs fp32 [3, MB]
```
生命周期 = 单 visit 内：norm writer 完成 → prequant dispatch → 投影消费 → visit 结束失效。
无跨 visit/跨 step 复用（b_in3 每 visit 重写）——**不要幻想跨 pass 缓存激活量化，
它是每 visit 重算的点对点摊薄，不是记忆化**。

## 3. dispatch 序列（per visit，M 变体）

```
[norm writers ...]  (既有, 不变)
prequant: grid = (shared_qkv ? 1 : 3) * M 个 threadgroup × 256 threads
          每 tg 量化一行（K=2304，两轮 amax reduce + quantize，竞速实测 ~µs 级）
          barrier = true（串行在 norm 写之后，与 ACTCAP copy 同序位）
[projections ...]   ink_attnproj_fused_mv1_xq8p / ink_linear_i4g64s_mv1_xq8p 系
```

M 分派（与既有三档对齐）：
- **M==1**（decode 主路径，H2 成败所系）：xq8p mv1 形态已竞速验证。
- **M ∈ [2,16]**（verify 窗）：需要 mv 变体的 xq8p 版——**新 kernel 工作**，
  每 m-row 独立 quantize，int 点积行内语义不变。
  注意 INK_VERIFY_ROW_CAP=16 与 TKD2 门 M<=16 一致。
- **M>8 且走 MPP**（prefill）：**不在范围**。MPP 路径已有 f16 转换 kernel
  （push_f32_to_f16），Metal4 NA GEMM 吃 f16 无 int8 收益；prefill 占比小。
  边界声明：x-quant 缓存只为 mv 族服务，MPP 路径原样。

## 4. kernel 改动清单

1. `ink_i4_xquant_row`：原样搬入生产（竞速版已就绪，非泛化——K 模板化即可）。
2. `ink_attnproj_fused_mv1_xq8p`（**新**）：fused 版 xq8p——8 投影单 dispatch 共享
   XQ/QS 读，保持 fused 的 warp 交织收益。这是生产主 kernel；unfused
   `ink_linear_i4g64s_mv1_xq8p` 已存在作对照/回退。
3. `ink_attnproj_fused_mv_xq8p`（M 2-16，**新**）。
4. runner：b_xq/b_xqs alloc（3·MB·2304 + 3·MB·4 B，MB=16 时约 110KB，零成本）、
   prequant dispatch 插入（序点同 ACTCAP）、push_linear/attnproj 分支按 fmt==I4G64S
   选 xq8p 路径。
5. 格式门禁：xq8p 路径只在 **全部** trunk 投影为 I4G64S 时启用；
   混合格式（Q8/F32 残留投影）回退 fp32-x 路径，不做半吊子混合——
   混合的 op 序分叉会破坏 fused kernel 的单 dispatch 结构。

## 5. 验收协议（预注册增补，不搬门）

1. **合成 bitwise harness**：fixed-seed I4G64S blob + fixed-seed x →
   kernel 输出 vs CPU 参考同 op 序 memcmp（int 点积确定性天然可 bitwise）。
2. **per-request 内部一致性**：同输入两次 greedy 输出逐 token 相同（预注册既有要求）。
3. **H1 复测**：五件套 bench 在 x-quant 开启态重跑——这是增量测量，
   与 fp32-x H1 结果（math500 收尾中）的差异单独归因 x-noise。
   判决门不变（≥0.99 / <0.97 REJECT），但**允许 x-quant 开启态独立成臂**：
   若 fp32-x 过门而 xq8 破线，说明激活量化噪声不可吸收，x-quant 死，
   int4 线退回 fp32-x kernel（H2 随之死亡——如实记录双门结局）。
4. **H2 速度门**：specpath nodraft 臂同负载 tok/s ≥1.35× Q8 基线。
   预算核算：完美 kernel 上界 1.53×，裕度 13%——prequant 摊薄后每投影净成本
   ~0.068ms vs fp32-x 0.138ms，理论落在门内但**无余量给任何额外 dispatch 开销**；
   fused 化不是可选项是必需项（unfused 8 dispatch 的 drain/refill 气泡会吃掉裕度）。

## 6. 明确不做

- 不做 per-group x 量化（竞速精度 FAIL 已结案）。
- 不做 MPP/prefill 路径（§3 边界）。
- 不做跨 visit/跨 pass 激活缓存（§2 末段）。
- 不在 H1 死刑落地后实施（§0 投资前提）。
- 不碰 GPTQ 救援链——两条线正交：GPTQ 改权重侧误差，x-quant 改激活侧算术，
  若双活则叠加（bench 在组合态跑），若 GPTQ 死 vanilla 活则 x-quant 配 vanilla 权重。

## 7. 工作量与点火顺序

1. kernel 两件套（fused mv1/mv xq8p）+ runner 接线：1-1.5 天当量。
2. bitwise harness + mock 回归：半天。
3. smoke + specpath 速度腿：GPU 窗口 1-2h。
4. H1 复测五件套：又一整轮 bench 链（~10-14h GPU，与首轮同量级）——
   **这是本架构的真实成本大头，点火前确认 GPU 队列预算**。
顺序建议：math500 收割 → GPTQ 实捕/转换（GPU 间隙 CPU 重活）→
GPTQ 二轮 bench 排队期间写 kernel → kernel 就绪后插速度腿 → H1 组合态复测排最后。


---

## 2026-12-14 实现落地 + kernel 级验证（harness 全 PASS）

**实现**：三 kernel 入 ink_metal_codecs.metal（ink_xquant_rows / ink_attnproj_fused_mv1_xq8p /
ink_attnproj_fused_mv_xq8p），runner 接线 use_xq8p = all_i4 && !INK_NO_XQ8P && !apf_rms；
MPP/prefill 不做；混合格式回退 fp32 fused。

**验证（ink_xq8p_check，GPU 实测）**：
- test1 ink_xquant_rows int8 位级一致 0/6912 mismatch、qs rel 0.0 → PASS
- test1b unfused xq8p 参考 kernel rel 7.29e-08 → PASS（数学与 packing 契约正确性锚点）
- test2 fused mv1 xq8p 双投影 rel 7.29e-08/4.54e-08 → PASS
- test3 fused mv xq8p（M=3 verify 窗路径）rel 7.82e-08 → PASS

**验收过程抓到的致命 copy-paste 缺陷（已修复）**：
初版 fused mv1 xq8p 的 r2p/r3p 行指针写成 `(h2?1:0)`/`(h3?1:0)`（应为 2/3）——
行 2/3 静默错读行 1 权重。数值法医鉴定路径：unfused PASS（隔离 math/packing）→
行级 pattern（每 simdgroup 前两行对后两行错）→ struct-free probe（地址算术逐字节正确）→
per-lane 累加 dump（row0 全 lane 精确、row2 全 lane 偏离）→ 排列鉴定命中
"gpu row2 = row1 权重 × row2 sc/zn"（max dev < 0.005）→ 源码复核定位。
教训：多行 kernel 的行指针守卫写法 `(hN ? N : 0)` 是 copy-paste 高危区，
正确性 harness 必须覆盖到每个 r 槽位（行 0/1 通过不能推断 2/3）。
此缺陷若带进 bench，H1 会拿到假阴性判决——quantizer 无罪而 kernel 有罪。

**剩余验证项**：smoke + specpath nodraft A/B 速度腿（INK_NO_XQ8P 对照）+ H1 组合态复测。
投资前提不变：H1 二轮 GPTQ 判决是前置闸门。
