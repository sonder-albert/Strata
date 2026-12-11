# LoopDelta-TQ Metal 移植立项调研(2026-12-03)

状态:SCOPING(未立项)。前置证据已齐,本文件回答"值不值得做、做什么、先验证什么"。

## 证据基础

1. 跨 pass KV 相关性实测(SKILL.md 17:50 条目):L11 full-attention K cosine
   0.94-0.96(+11dB 预测增益),V 0.74-0.90。Squidling LoopDelta-TQ 的核心前提成立。
2. 离线 codec 复刻(tools/ld2_codec_test.py):K 2-bit delta == 4-bit 独立量化 SNR;
   V 的 p2 delta 只有 13.3dB 是短板。
3. Squidling CUDA 参考实现已精读(/tmp/squidling-ref,native/src/kernels/common/
   loopdelta.cuh + tq4.cuh,FWHT128+Rademacher 旋转,Lloyd-Max centroid 表全部拿到)。
4. 他们的端到端验证(CUDA/RTX4090):96.2% top-1 agreement,KL 6.7e-3——
   注意这是 vs 他们 BF16 engine 的 agreement,不是 bitwise,也不是质量 bench。
   **我们的验收标准更严:gsm8k canonical 不劣化 + spec-check bitwise 路径不回归。**

## 收益测算(M1 Max 32GB,decode DRAM-bound ~400GB/s 理论/实测 ~340)

decode 每 token 流量 = 权重 ~9.75GB(sq10repack)+ KV 读取。
KV fp16 现状:8 个 global visits(L5/L11×3/L17×3/L23)每 token 32KB,
SWA 层封顶 1024 窗口 ≈ 40 visits × 4KB × 1024 ≈ 164MB/步 恒定(已是成本大头之一!)。
等等——SWA 部分需要实测分解,见 §4 缺口。

| ctx 长度 | global KV/step | 占总流量比(权重 9.75GB) | LD2 后 |
|---|---|---|---|
| 2K | 64MB | 0.7% | 可忽略 |
| 16K | 512MB | 5% | ~2% |
| 64K | 2GB | 17% | ~7%(4.3× 压缩) |
| 256K | 8GB | 45% | ~11% |
| 1M | 32GB | 77%(直接不可行) | ~25%(可行!) |

**结论 1:对短 decode(<16K)零收益,不值得为此投入。**
**结论 2:对长上下文(64K+)是线性强项,对 1M 是可行性解锁项。**
**结论 3:M1 Max 32GB 上 1M ctx 即便压缩后 KV=6.4GB+权重 10GB+激活,勉强可行;
现实甜点位是 64K-256K(agent 长会话/长文档),这正是用户的业务场景。**

## 工程范围(Metal/strata)

组件清单:
1. **codec kernel(写路径)**:decode 时 pass-1/2 的 global visit 不写 KV,改为
   从 anchor(pass-0)预测 + 存 2-bit delta;pass-0 anchor 存 TQ4。
   FWHT128 在 Metal 上无 warp shuffle——但 head_dim=128 可完全放进一个
   threadgroup 的 simdgroup(32 lanes × 4),Metal 有 simd_shuffle_xor,
   移植直接。prefill 路径同样要改(大批量写)。
2. **读路径(attention)**:global attention kernel 读压缩 KV,内联解压:
   anchor 4-bit centroid + alpha + 2-bit delta centroid,一次 fma。
   关键优化:解压可以在 rotated space 做,Q 旋转一次,内积直接在 rotated
   space 算(FWHT 正交),V 累加也在 rotated space,输出反旋转一次——
   **零内循环变换**(Squidling 的核心 trick,直接照搬)。
3. **mixed V 策略**(差异化):V 的 delta-pass 用 TQ4 而非 LD2(或 3-bit 变体),
   预算 7.4KiB/token,避免 13dB 短板。最终档位由端到端 bench 定。
4. **tree verify / copy-prop / rollback 兼容**:KV compaction/spec verify 的
   行搬移逻辑(tree_verify_rollback 类)需要按行字节搬运——压缩格式是
   self-contained 行(288B/528B,16B 对齐),搬移逻辑不变,只要按新 row stride。
   prefill scratch / dump 工具(INK_KV_DUMP)需要感知格式。
5. **SWA 不动**(窗口封顶,无收益)。

范围外的坑:
- INK_KV_FP8 已有 fp8 KV 路径(0.5×,质量中性已验证)——LD2 的对比基线是 fp8,
  不是 fp16!**LD2(0.19×) vs fp8(0.5×):压缩率 2.6× 优势,质量需 A/B。**
  fp8 已经质量中性,LD2 必须打平才算赢。
- KV pool 布局:现在 kv_k/v 是 per-visit buffer 数组,LD2 引入混合行宽
  (anchor visit 528B,delta visit 288B),alloc 和 stride 逻辑要改。
- RoPE 不存在,位置兼容天然成立(rel.bias 在 query 侧现场算)——比 CUDA 版简单。

## 验证计划(分阶段,每阶段独立可停)

- **P0 离线界(已做一半)**:codec SNR 已测。补:attention 输出扰动界——
  用 dump 的 KV + 真实 Q(需要扩展 dump 抓 Q 或重算)模拟 softmax 后误差传播。
  若 attention 输出相对误差 <1%,进入 P1。
- **P1 kernel 单测**:MSL 移植 fwht/quant/dequant,CPU reference bit-exact 对照
  (ink_linear_sf4 同款验证套路,--lin-sf4-check 模式可复用)。
- **P2 端到端 A/B**:gsm8k canonical(n=150,temp 0.6,seed 42)+ niah-80 长腿
  vs fp8 KV 基线。质量打平且长上下文不掉 → adopt。
- **P3 长上下文实测**:niah @ 32K/64K ctx,测 TPROF decode 流量分解,
  验证理论加速比兑现率。

## 决策

**立项为"PR 之后的下一个 kernel 项目"**,排在:
1. nvfp4 PR(等 canonical 腿)→ 2. noloopv2 采纳 → 3. cache-transfer 关闭(已判死)
4. **本项目 P0 补测 + P1**。预计 P1 工程量 2-3 天(kernel + 布局改造),
P2 一晚 bench。**不做的情况**:P0 扰动界 >1% 或 fp8 在长上下文的实测差距 <1.5×。
