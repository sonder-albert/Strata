# QKVR mega-fusion 结案 verdict：已交付、bit-exact 已证、速度中性 —— 及 fusion 路线的整体推论

日期：2026-12-04 · 分支：inkling-metal-opt · 结案人：infra agent（继任核查）

## 状态裁定：Target A 在本简报发出前已完整交付

逐项对照任务要求，全部为存量事实（本核查无任何新 kernel 改动）：

| 简报要求 | 现状 | 证据 |
|---|---|---|
| ops_tg_sum shuffle+smem cross-simdgroup tree 复制 | 已实现 | qkvr-fusion-design.md §2.3；kernel `ink_qkvr_fused` ink_metal_ops.metal:877 |
| sconv taps 括号顺序 + (cur+acc)*scale 尾部 | verbatim 复制 | design doc §2.1；逐表达式拷贝 |
| rows 2-8 in-batch tap-read（back<=r 分支，镜像 sconv4_tree） | 已实现 | 线性批次用 per-slot TG 内串行 token 序（§5.1，比 nano 分支更保守的 bit-identity 论证）；tree flavor `ink_qkvr_fused_tree` ink_metal_ops.metal:1027 |
| 默认 OFF + env 门控 | `INK_QKVR_FUSE=1`，未设/0/off = 原 unfused 路径逐字节不变 | ink_metal_runner.h:2579-2594 |
| 无跨 TG 同步/自旋 | 设计上零跨 TG 交互 | design doc §3.1 |
| bitwise harness 全过 | 既有 harness 11/11；**本核查在当前 HEAD（含 LoopBridge ops.metal 改动后）重跑：11/11 BITWISE-EXACT** | 2026-12-04 复跑输出 |
| mock 回归 | **79/79 OK**（inkling-ctrlbf16-build @ HEAD） | 2026-12-04 |

落地 commits：d1e158944（linear kernel+harness 8/8）、b12280122（tree 3/3）、
b16842b87（runner 集成 INK_QKVR_FUSE）、5d6b90c6c（wave32 集成）。

## 端到端 A/B 已有结论：byte-identical，speedup 1.0016（中性）

`research/qkvr-fuse-ab2.json`（q47redo，8/8 请求逐字节一致，gate byte_identity=true）：
A(unfused) 9.893 tok/s vs B(fused) 9.909 tok/s —— **speedup 1.0016，无回归也无收益**。
按 verdict 惯例默认 OFF 保留 env 门（不删——它是验证通过的备用件，也是未来
dispatch-bound 平台（更小核 GPU）的可移植件）。

## 中性结果的因果分析（这是本轮最重要的增量认知）

逐层排除后，fusion 不提速的解释链条：

1. **dispatch/launch 开销本就微小**：bwtest5 实测 noop kernel 0.09-0.11 µs/dispatch
   （SKILL:250 区）。融合省 144 dispatches/step ≈ **省 15µs/32ms 步 = 0.05%**。
2. **barrier 成本同样微小**：~0.5-1.5µs × 96 个 ≈ 0.05-0.15ms/step ≈ 0.5%。
   两项合计上限 ~0.6% —— 与实测 1.0016 完全一致，**A/B 结果反过来定量证实了
   "dispatch 计数不是 M1 Max decode 的成本驱动项"**。
3. **原本就不存在跨 visit 并行可恢复**：decode 是严格层序的，visit L+1 依赖 visit L
   输出；unfused 链在 concurrent encoder 里也没有跨 visit 重叠空间。fusion 没有
   "释放"任何被 barrier 压制的并行性——barrier 本来就是正确性所需的顺序点，
   不是多余的序列化。
4. **sconv 中间数据 round-trip 字节量太小**：b_k/b_v 每 visit ~8KB×M，
   48 visits ≈ 0.4-3MB/token，对 2.5GB/token 流量是千分之一量级。
5. 旧归因 "依赖空洞 8-13ms（SKILL:247-252 时代）" **被本实验证伪**。
   与 apple7-geometry-audit（d18ba452f）的新归因一致：M1 Max decode 缺口是
   **compute-tile 形状/利用率**（GEMV 平面 vs InkSplash 的 simdgroup-MMA 平面），
   加 DRAM floor，不是 dispatch 调度。

## 对 port 表其余 fusion 项的推论（判决建议）

- **Target C（controller chain fusion）应当重估，大概率不值得做**：同属
  elementwise glue 融合、同一成本模型。若 QKVR（每 visit 4 dispatch/3 barrier
  的最长串行链）都是 0.16% 级，ctrl 链 ~2-3 倍 dispatch 量的理论上限也只有
  ~0.5-1%，且 bit-exactness 风险更高（gate GEMV 归约复制难度大）。
  建议：除非 T4/timeline 探针给出相反的 segment 级证据，**Target C 关闭或降级为
  "仅当与 BF16X kernel 顺带合并时零成本才做"**。
- **真正有价值的 fusion 只剩改变计算形状的**：megakernel-zoo/InkSplash 路线的
  整层/多 visit mega-fusion 之所以在 M5 Max 有效，是因为它们同时换了 MMA
  compute 平面（增加算术强度/权重字节利用率），不是省 dispatch。
  M1 Max 方向应追 apple7-geometry-audit 的 D1/D2（live-row adaptive MMA tiles、
  sparse column-GEMV 逃逸口），而非继续 elementwise glue 融合。
  （注意 ce2aaa4c0 的 INK_MOE_MMA A/B 首读 0.84x 阴性——说明 MMA 移植的
  Apple7 调优本身是难点，不是方向否定。）

## 剩余尾巴（低价值，记录在案不阻塞）

1. b_k/b_v write elision：融合 kernel 仍写镜像（保持 unfused 输出契约）。
   attention 只读 cache，理论可省写，但每 visit ~8KB×M —— 按上面的账是
   千分之一流量级，**不值得单独动**。
2. M>=16 prefill 明确排除（ink_sconv4_prefill 是另一形状，prefill 不 dispatch-bound）——
   设计内排除，非缺口。
3. 服役二进制无需重建：本次核查对 runner/kernel **零改动**；
   inkling-mac 二进制已是集成后版本（b16842b87 之后重建过），INK_QKVR_FUSE 未设 = 行为不变。

## 给 leader 的一句话

Target A 工程上完美交付（11/11 bit-exact、端到端 byte-identical），但物理上是
**阴性结果**：dispatch/barrier 融合路线在 M1 Max 的天花板 ~0.6%，已被实验钉死。
建议 port 表 #3（controller fusion）按同一逻辑关闭，infra 线算力转向
apple7-geometry-audit D1/D2 的 compute-shape 工作。
