# Sparse column-GEMV (D2) numerics 论证 — rows-unified plane 的构成、边界与当前缺口

日期：2026-12-04 · 分支：inkling-metal-opt · 作者：infra agent
对象：`INK_MOE_SPARSE`（22b8d0b12，gu 侧 column-GEMV escape + K-split，默认 OFF）

## 0. 结论先行

1. column chain 与生产 sk23 GEMV **不可能逐位一致**——归约结构本质不同（lane×serial-K
   加法链 + simd_sum vs serial-K 加法链 + 固定 part0+part1 加法）。这不是实现缺陷，
   是两条求和几何。复制生产 GEMV 的归约树进 column kernel 需要每线程持有全部
   32-lane 部分和（寄存器爆炸），与 column 化的动机直接矛盾。⇒ **sparse 必然是一个
   再基线化的实验 numerics 平面**，与 INK_MOE_MMA 同级。22b8d0b12 已经按此落地并标注
   （leader 本人 commit——视为再基线化已被默许，env 门后生效，默认 OFF）。
2. **真正可在稀疏平面内成立的位级性质不是"与生产一致"，而是 row-invariance**：
   同一逻辑行（token）的 gu 输出 bits 与其所在 batch 的宽度 M、同 batch 的其他行
   无关。spec decode 的 greedy 一致性只需要这个性质（见 §2）。
3. **当前 22b8d0b12 有一个违反铁律 1 的缺口**：runner 的 sparse 分支按 `M <= 2` 门控，
   M=3..8 回退 GEMV 平面——这正是简报明确禁止的"decode 走 column、verify 走 GEMV"
   的按宽度混面。在 M>2 工况（当前生产的 verify 常态 M=2..8）下，同一 token 在不同
   cycle 遭遇不同 numerics 平面，--spec-check 的 BITWISE-EXACT 必然破缺（near-tie 级，
   但 spec 契约不容）。修复 = 稀疏平面扩展到全 M（kernel 内 row-pair 循环 + hpart
   容量修正），成本与风险分析见 §5。
4. dn 侧**不需要** column 化来保全平面性：dn 输出 = f(topk_w, h_act)，乘法/非线性
   的位级传播链是"输入相同则输出相同"；只要 h_act row-invariant，dn 在生产 kernel 上
   即保持 row-invariant（其 simd_sum 归约逐行独立，batch 无关）。D2 的 dn 收益（若有）
   是独立的性能问题，不是 numerics 义务。

## 1. 两种求和几何的精确对照（为什么不能 bit-identical）

生产 GEMV（`sk_w13_chunk_mm<F,MM>`，codecs L3581-3648）对输出列 r、行 i：

    lane l 负责 unit = l, l+32, ..., l+256   （288/32 = 9 个 unit/车道）
    ag[i] = Σ_unit fma(eff, dot(wg0,x0)+dot(wg1,x1))   —— 9 项 lane-local 加法链
    最终：g2 = simd_sum(ag[i])   —— simd_width=32 的硬件树形归约

column sparse（`ink_moe_sparse_column_accum`）对输出列 r、行 i：

    单线程负责全部 18 个 grp（K 的一半，part 0/1 各 18 grp）
    ag0 = Σ_grp fma(effg, sg0)   —— 18 项严格串行加法链
    最终：g = part0 + part1      —— reduce kernel 内固定一次加法

差异点：(a) 加法链的分组与顺序完全不同；(b) 树形归约 vs 串行链；(c) part 合并
多一层 rounding。浮点加法不结合 ⇒ 除退化输入外必然不同 bits。**无实现级修复路径**
（复制生产树的代价即放弃 column 化的全部动机）。这个判断是结构性的，不是实证性的。

## 2. spec decode 真正需要的位级性质：row-invariance

greedy spec-decode 等价性（--spec-check BITWISE-EXACT）成立当且仅当：对任意输入
序列，verify 批次中每行的 hidden/logits bits 等于该行若在 M=1 decode 中逐 token
计算的 bits。推理链：

- verify 与 decode 共享同一 numerics 平面（单平面前提）时，逐位等价归约为**每行
  计算不依赖 batch 宽度与其他行内容**。
- 生产 GEMV 平面满足此性质：`sk_w13_chunk_mm<F,MM>` 用 **MM 模板特化**（mm=1..8
  各自实例化），行 i 的 lane 累加链只含该行自己的项——没有零填充行参与加法。
  （对照：megakernel-zoo 的零填充 MMA 行不满足无加法恒等式的位级不变性，
  0.0*x 加法在常规数值下是恒等但 NaN payload 下不是；模板特化是更严格的做法。）
- column sparse 内核当前同样逐行独立：`row1` 分支只影响是否计算/写第二行，
  row0 的链不含 row1 的任何项。⇒ **在 M≤2 域内 sparse 平面是 row-invariant 的**。

## 3. K-split（part0+part1）的位级地位

K-split 不改变单平面性：part 划分是几何固定的（grp 0..17 / 18..35），partials 经
固定表达式 `h_sparse[elem] + h_sparse[16*2304+elem]` 合并一次——对每一行每一位
输出是**同一个确定性加法**。行不变性不受 K-split 影响。拆成独立 env 门（简报要求 6）
与位级语义无关，纯性能对照轴；当前实现中 split=2 与 kernel 几何耦合，若要独立门控
需要 no-split 变体（18→36 grp/线程，临界路径×2），建议作为后续性能对照项而非
numerics 验收项。

## 4. dn 侧与 situ_act 的位级传播

- `situ_act` 是纯元素级确定性函数（exp/tanh/clamp 序列，无规约）——输入 bits 相同
  则输出 bits 相同。plane 差异的传播点是 gu 输出本身，不是 activation。
- `inv_sq`（MACaQ smoothing scale 倒数）逐列逐 expert 相同，无规约。
- dn `sk_w2_2pair_coalesced`：lane 累加 + simd_sum，行 i 的链与 mm/其他行无关
  （与 gu 生产 kernel 同构）⇒ 生产 dn kernel 在 sparse h_act 输入下保持 row-invariant。
  ⇒ **D2 的 dn 侧没有 numerics 义务**；column 化 dn 是可选的性能项。

## 5. 当前缺口与修复设计

### 缺口 G1（违反铁律 1，已修复）：M≤2 门控 = 按宽度混面
runner 原 `sparse_gu = use_sparse_gu && M <= 2 && homog`：M=3..8 回退生产平面，
平面选择成为 M 的函数 = 按宽度混面。**已修复（本轮，env 默认 OFF 不变）**：
- kernel：`ink_moe_gu_sk23_sparse` 改为 `for (base = 0; base < n; base += 2)` pair 循环，
  去掉 `n > 2 return`；行链与配对位置无关（无跨行算术），row-invariance 保持；
- 容量修复：`b_moe_hpart` 按 `MB * top_k` worst-case 分配（env 门未开时分配 1-pair
  占位，默认二进制零成本）；pair stride 经 `meta[26]` 发布；
- **副产物发现**：M=1 decode 走 `ink_router_topk8_plan_m1`（ops.metal）而非
  `ink_moe_plan`——原实现根本没发布 meta[26]，M=1 下 stride 是垃圾值。
  已补 `meta[26] = 8u`（M=1 恒 8 pair）。这是继承实现里一个真实的潜伏 corruption；
- runner：gate 不再含 M 条件，witness 文案同步；
- 验收：ink_sparse_bitwise_check P2 row-invariance 覆盖 n∈{1,2,3,4} 含 odd tail
  与乱序配对，全 BITWISE-EXACT。

### 缺口 G2（性能语义，不阻塞 numerics）：n 大时 column 化代价
n=8 时 kernel 内 4 对循环，权重字节重读 4×（L2 接住部分），串行 K 链长度不变——
column 几何的收益随 tile 行数衰减。M=1 decode（n=1）与 D-cut 后 verify（M=2..4，
n=1-3）仍是正收益区；M=8 深 verify 可能为负。**但这只影响是否默认开启的决策，
不影响平面自洽性**——位级验收不依赖 tile-size 专门化（这正是与 nano/IS 的区别：
我们的 plane 不做 count-specialized 数值路径）。

### 缺口 G3（已补）：GPU bitwise harness `ink_sparse_bitwise_check`
最终采用的探针设计（比原拟方案更强）：(a) raw K-part partials（hpart，pre-SITU）
上的 exact-value 探针——构造使浮点算术坍缩为结合律无关的可精确表示值，
零超越函数参与，bit-level pin 住 body layout / group-superblock 映射 / part split /
pid-ucnt-pair_list 接线 / eff scale 装配；(b) 结构零探针（situ_act(g,0)≡0 的
解析性质用于验证 zero 传播，避免依赖 host-vs-metal 的 tanh/exp 位级一致）；
(c) row-invariance 跨 batch 宽度与配对位乱序实证。**全部 PASS（2026-12-04）**。
调试过程副产物：S3 编码 hi=0 解码为 -2.0 偏移（符号-幅度网格，非零）——
首轮探针失败的根因是探针自身的错误预期而非 kernel 缺陷。

## 6. 与 InkSplash 参考实现的对应

`inksplash-m1/runtime/metal/kernels/common/gguf_column_tile.h` 的 column 所有权 +
MOE_MMA_SPLIT=2 K 分割几何已移植（part×128-col TG，18 grp/part）；差异：IS 面向
GGUF 格式与 MMA 平面混排，我们是 SQ-10 sk2/sk3 行格式 + 单一 column 平面。
IS 在 M≤2 工况实测 ~2x（0.093 vs 0.208ms/层，apple7-geometry-audit D2）——这个
数字是**对方引擎内自洽平面**的数字，与我们采用的平面纪律一致。
