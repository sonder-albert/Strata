# wave91 — ū/r 测量规格(Lan 2610.34440 方法论移植,decide dedup 建还是删)

2026-12-07。来源:research/wave90-verify-econ-scan.md ranked#1。判据原文(abstract 一手核验):
"Deduplication is faster exactly where its share ū(n) of the per-slot bytes is below its ratio r(n)
of the per-slot bandwidth." r = dedup kernel 有效带宽 / per-slot kernel 有效带宽(论文测得
llama.cpp Metal 0.32–0.75,即 per-slot 总是更快,dedup 只在 n≥5-8 rows 才划算或永不)。

## 我们要回答的问题

Inkling merged-verify kernel 目前为每个 verify row 付全额 expert 字节(实测 ~48MB/row 边际,
~15ms/row)。两种可能:
- (a) re-read absorption 不存在/未生效:同一 expert 被第 2+ 行重复读取时 DRAM 字节照付。
  → 修复方向 = 把 per-slot kernel 调到 re-read 免费(L2/SLC/DRAM row-buffer 局部性),
  工作量是调现有 kernel 而不是建 dedup。
- (b) 已尽力仍付费 → dedup(union-read)在窗口 ≥5 rows 时是正解。

判据:ū(n) < r(n)。ū(n) = dedup 读取字节 / per-slot 读取字节(由 expert 路由重叠决定,
纯组合量);r(n) = 两个 kernel 的有效带宽比(纯 kernel 性质)。

## 测量设计(三期,每期独立可判读)

### 期 1:per-slot kernel 的边际成本曲线(现有 harness,零新引擎代码)

驱动:`tools/verrow_cost_probe.py`(parallel-4 混合流量,INK_VERROW_DUMP 捕获 vf 行)。
分析:`tools/dcut_costfit.py` 拟合 ms = a + b·rows。
- b 就是 per-row 边际成本(ms)。除以 expert bytes/row(~48MB,清单可算)= per-row 有效带宽。
- 控制变量:INK_SPEC_ND=1..7 扫链深,强迫 rows 分布拉开;same seed 重复 3 次取中位。
- **产出 P1**:b(ms/row)与 per-slot kernel achieved GB/s,以及 a(每 forward 固定成本)。

### 期 2:expert 路由重叠 ū(n) 统计(现有 INK_TRACE_EXPERTS/INK_TOPK_DUMP,零新引擎代码)

限制:INK_TOPK_DUMP 只在 M==1 单 slot 捕获——但 ū(n) 是**路由分布的组合性质**,与 verify
窗口内行如何排列无关:对连续 n 个 decode 位置的单 slot 轨迹,计算每层每 pass 的
top-8 union/per-slot 字节比(每层:per-slot bytes = n×8×expert_bytes;dedup bytes =
|∪ experts|×expert_bytes)。滑窗 n∈{2..9} 统计分布。
- **产出 P2**:ū(n) 分布(per-layer 与聚合),中位/p90。注意 q33 已测跨 **pass** 重叠 ≈ 随机;
  这里测的是**同 pass 相邻 token** 的重叠(EcoSpec 论文赖以成立的那个效应),两者不同。

### 期 3:判决计算(纯分析)

对 n∈{2..9}:若 ū(n) < r(n) 则 dedup 在该窗口划算。r 我们没有 dedup kernel 无法直接测,
但论文给出 engines 区间 0.32–0.75;用保守上界 0.75 与下界 0.32 各算一次:
- ū(n) < 0.32 → dedup 肯定划算(建);
- ū(n) > 0.75 → dedup 肯定不划算(不建,转投 re-read-free per-slot 调优);
- 中间 → 需要真 dedup kernel 原型才能判(决议推迟,记录为 conditional)。

### 反 vacuity 门(全部预注册,达不到即测量失败如实上报)

1. vf 行数 ≥ 100 且 rows 分布至少覆盖 3 个不同桶(否则 b 拟合不可信);
2. topk 轨迹 ≥ 2000 个 decode 位置(否则 ū 分布尾部不稳);
3. 拟合 R² 报告原始值,不美化;a、b 的 95% 区间由 bootstrap(1000 次)给出。

## 执行注记

- 期 1/2 可并入同一次 serve 运行(INK_VERROW_DUMP + INK_TOPK_DUMP 同开)。
- 排队位置:86a-bpdiag 之后、任何 D-cut/megakernel 重活之前——它决定后者的方向。
- 与 EcoSpec 的关系:若 ū(n) 中位本来就低(重叠高),EcoSpec-style cost-aware drafting 的
  收益空间被压缩;若 ū(n) 高(接近 1),EcoSpec 收益上限大。本测量同时给两条线定价。

## 引用

- Lan: https://arxiv.org/abs/2610.34440(abstract+HTML 一手核验 2026-12-07)
- 方法论载体:tools/verrow_cost_probe.py、tools/dcut_costfit.py、INK_TOPK_DUMP(runner.h:2448)
- 决策影响:research/wave90-verify-econ-scan.md final verdict 表
