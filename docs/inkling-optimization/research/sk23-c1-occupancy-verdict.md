# sk23 C1 候选判决：驻留并行度（mm 分块降寄存器 → occupancy → ceiling）——死刑，expert kernel 线关闭

> 日期：2026-12-08（台北）。性质：microbench 单变量判决实验，未动引擎生产代码。
> 承接 Nash C2 死刑文档与 SKILL.md 13:55 判决链：C1 是 expert kernel 线最后一个判决实验。
> harness 源码 ~/dageno-modelbench/strata-fork/tools/ink_sk23_c1_bench.cpp（未 commit），
> shader 变体副本 /tmp/ink_c1/ink_sk23_c1.metal，二进制与两轮原始 log 在 /tmp/ink_c1/。

## 0. 预注册判决标准（先写下后测量，leader 指定）

变体定义：强制 verify 路径 mm 分块降到 2（`_mm2r`）和 1（`_mm1r`），**tk/pid/ag/au 数组
宽度同步缩到 2/1**——Nash C2 的 `_mm2` 旁证变体数组仍是 8 宽、寄存器分配未变，不构成
C1 检验，本实验的变体才是真正降寄存器版本。对照组 = 生产 `ink_moe_gu_sk23_mm`（t0+=8
分块，数组 8 宽）。

判决逻辑（三选一）：
1. occupancy 不升（±10% 以内）→ C1 死；
2. occupancy 升但 ceiling 不升（rows=2 同流量主判 cell lift <+20%）→ 在飞字节不足的
   根因不是驻留并行度，C1 死；
3. occupancy 升且 ceiling 升 ≥20% → 进集成评估。

测量协议：production kernel grid 144×n_uniq、TG=256；n_uniq ∈ {8,16,24} × rows ∈ {1,2,4}；
冷读副本轮换（R=24，~1.7GB 缓冲）；ABCABC 同 rep 交织，24 reps 中位数；sk2 codec。
附加数据点：`_mm2l`（ld16 hi/lo 寄存器内重排）只记录 occupancy。

## 1. 判决：**死刑（第二分支），expert kernel 线关闭**

**occupancy 显著上升**（host 探针 + harness maxTT 一致，M1 Max）：

| kernel | maxTT | 相对 base |
|---|---|---|
| ink_moe_gu_sk23_mm（生产） | 384 | — |
| mm2r（数组缩 2） | **448** | +16.7% |
| mm1r（纯标量 mm1） | **640** | +66.7% |
| mm2l（ld16 重排） | 384 | +0% |

寄存器压力链方向**证实**——分块宽度确实是 occupancy 约束变量，且 ld16 重排数据点
（见 §4）证明解包链书写方式可以瞬间吃掉全部收益。但 **ceiling 判决失败**：
rows=2 主判 cell mm2r 负 1.5-1.9%、mm1r 仅 +9.3~13.9%，无人达到 +20% 集成线。
按预注册第二分支：在飞字节不足的根因**不是**驻留并行度单一变量，C1 死刑。

## 2. 逐 cell 结果（第二轮，ms/GB-s 中位数，24 reps，ABCABC 交织；第一轮同符号同量级）

| n_uniq | rows | ms_base | ms_mm2r | ms_mm1r | GB/s base | GB/s mm2r | GB/s mm1r | lift2 | lift1 |
|---|---|---|---|---|---|---|---|---|---|
| 8  | 1 | 0.179 | 0.158 | 0.120 | 65.0 | 73.7 | 96.7 | +13.3% | +48.7% |
| 8  | 2 | 0.241 | 0.245 | 0.212 | 48.1 | 47.3 | 54.8 | -1.6% | +13.9% |
| 8  | 4 | 0.342 | 0.501 | 0.406 | 33.9 | 23.2 | 28.6 | -31.7% | -15.8% |
| 16 | 1 | 0.332 | 0.291 | 0.227 | 69.9 | 79.8 | 102.2 | +14.1% | +46.2% |
| 16 | 2 | 0.457 | 0.466 | 0.414 | 50.8 | 49.9 | 56.1 | -1.9% | +10.5% |
| 16 | 4 | 0.658 | 0.972 | 0.804 | 35.3 | 23.9 | 28.9 | -32.4% | -18.2% |
| 24 | 1 | 0.481 | 0.421 | 0.334 | 72.5 | 82.8 | 104.3 | +14.2% | +44.0% |
| 24 | 2 | 0.673 | 0.683 | 0.616 | 51.8 | 51.0 | 56.5 | -1.5% | +9.3% |
| 24 | 4 | 0.975 | 1.444 | 1.205 | 35.7 | 24.1 | 28.9 | -32.5% | -19.1% |

第一轮复核：rows1/2/4 全部同符号同量级（唯一例外 n8rows1 base 0.317 vs 0.179 是
冷启动时钟效应，第一轮首个 cell；交织中位数的 lift 方向两轮一致）。

## 3. 机理分析：为什么 occupancy 升了 ceiling 却升不够

1. **rows=1 的 +44~49% 是"纯 occupancy"对照**：所有变体走同一 n==1 快路径（MM=1
   编译期特例），循环体完全一致——唯一差别是 whole-kernel 寄存器分配由最坏路径决定。
   base 被 mm8 路径钉在 384，mm1r 640 驻留直接把 rows1 ceiling 从 ~65-72 抬到
   ~97-104GB/s。**寄存器-occupancy-带宽链条在 rows=1 上完整证实**。
2. **rows=2 是判决 cell，它死了**：mm2r 与生产 mm=2 chunk 的内存操作逐字节相同
   （同 traffic、同 x-load 放大、同在飞字节/thread），唯一差别是数组宽度 2 vs 8 和
   外层循环开销——结果 **-1.5~1.9% 净零**。occupancy +16.7% 没有变成任何带宽。
   mm1r（occupancy +66.7%）在 rows=2 付出 2× 权重重读 + 2× x-load，仍净 +9~14%——
   这是 occupancy 收益的上界估计，**离 +20% 集成线差近一半**。
3. **非单调性证明无配置可双全**：x-load 流量随 mm 线性放大（mm2 时 x 字节 ≈ 权重
   字节的 55%，mm4 时 ≈110%），它走同一批 MSHR/LSU 资源。高 occupancy 需要低 mm，
   低 x 放大需要高 mm——两个方向互相吃掉对方收益。rows=4 重读惩罚（-16~-32%）
   进一步封死高 rows 侧。ceiling 65-75GB/s@rows1 / ~50GB/s@rows2 是 x-load 放大 ×
   解包链延迟 × 驻留三者乘积的结构性上限，**不存在单一寄存器改造能突破**。
4. **ld16 重排附加数据点（ occupancy-only ）**：mm2l 把 hi/lo 字节显式分离再组合，
   occupancy 从 mm2r 的 448 跌回 384——编译器寄存器分配对解包链书写方式极度敏感，
   即便不动 mm 分块，"优化"解包链也可能瞬间吃掉全部分块收益。此数据点与 C2 死刑
   同向：micro 层面的 load/store 书写变换在 Apple GPU 编译器下不可控，方向关闭。

## 4. 对路线图的最终影响（expert kernel 线收官）

1. **C1 死刑落定**：kernel 内所有 slimming/restructure 候选（C1 寄存器、C2 宽载、
   以及更早七次微观变换）全部证伪。sk23 expert kernel 的 65-75GB/s@rows1、
   ~50GB/s@rows2、~35GB/s@rows4 定性为**结构性 ceiling**，不是某个可改变量的欠优。
2. **expert 成本转入"固有流量 + 结构开销"账本**：INK_SKIP_MOE +33% 与 94% gpu-busy
   并存的问题不在 kernel 内可改维度。剩余杠杆只剩 kernel 外：expert dedup（verify
   窗口重复 expert 免重载，真实边际字节）与逐行结构开销（~4ms/row 的 50+ kernel/层
   序列化）。expert kernel 线正式关闭。
3. **rows=1 的 mm1r 97-104GB/s 数据点留档**：它是"如果 verify 恒 rows=1 且专家不共享"
   假设下的上界。生产 verify 的 rows/expert 分布决定它无集成路径（rows≥2 即跌破
   集成线，rows=4 净负）。若未来 expert dedup 把 rows 分布压向 1，可重开此数据点
   重新评估——但那属于 dedup 线的集成细节，不是 kernel 线。
4. 方法学遗产：whole-kernel 寄存器分配由最坏路径决定——任何多分支 kernel 的
   occupancy 改造必须裁剪**所有**分支的最坏路径，单改热路径无效（base rows=1 慢
   48% 就是 mm8 死路径的税）。

## 5. 产物位置

- harness 源码：`~/dageno-modelbench/strata-fork/tools/ink_sk23_c1_bench.cpp`（未 commit）
- shader 变体副本：`/tmp/ink_c1/ink_sk23_c1.metal`（含 mm2r/mm1r/mm2l 三变体）
- occupancy 探针副本：`/tmp/ink_c1/ink_occ_probe_c1`（kernel 名单已改）
- 两轮原始 log：`/tmp/ink_c1/run1.log`、`/tmp/ink_c1/run2.log`
- 复跑命令：`/tmp/ink_c1/ink_sk23_c1_bench /tmp/ink_c1`
