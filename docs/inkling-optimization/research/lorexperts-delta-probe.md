# LorExperts delta 频谱探针：Inkling-2-Mini 判决（2026-12-03）

**判决：NO-GO（彻底封死）。** expert 压缩转换路线（含 LorExperts 社区聚类+delta 修正这最后一个活分支）在 Inkling-2-Mini 上不成立。两条独立证据链都指向同一结论：

1. **expert 在权重空间近乎正交**——全配对余弦相似度 mean ≈ 0.001、max ≈ 0.003（L16 最高也只有 0.012）。不存在"功能社区"可供聚类；聚类出的 cluster 是噪声分组。
2. **delta 频谱与随机配对完全相同**——聚类内 delta 的 r90 ≈ 随机配对 delta 的 r90（全部 6 层、两个投影、k∈{8,12,16} 全部一致）。聚类相对随机对照**零改善**，delta 与原始 expert 一样 flat。

`latentmoe-analysis.md` §5 实验 B 的翻案条件（delta r90 ≤ 64/1152）距离实测值 ~730-750 有 **11 倍**差距。路线 (ii) 免训练转换就此永久关闭，不再需要任何变体复查。

## 1. 实验设计

探针代码与原始数据：`~/dageno-modelbench/lorexperts-probe/`（`lorexperts_probe.py`、`results/L{4,8,12,16,20,23}.json`）。

- **权重**：`hf-orig/model-00001-of-00001.safetensors` 在线 dequant（NVFP4 层 0-19：E2M1 权重 × E4M3 scale ×16 组 × amax/denom；MXFP8 层 20-23：E4M3 × E8M0 ×32 组）。w13 张量 dequant 后 `[128 experts, 2304, 2304]`，前 1152 行 gate、后 1152 行 up（对照 transformers 5.24.1 `Inkling2LoopExperts` 建模代码确认：gate/up 是 **chunk 非 interleave**）。不触碰 w2/down。
- **层选择**：4、8、12、16（NVFP4，含 loop 核心层 8/12/16）+ 20、23（MXFP8 coda）。两种量化格式的噪声模式独立，结果一致即可排除量化伪影。
- **频谱计算**：所有 delta 从不物化。用协方差恒等式 `Cov(Wm−Wd) = Sm + Sd − Xmd − Xdm`（`Xij = Wi Wj^T/K`），数值验证 rel err 5.7e-7；特征分解 scipy `eigh` fp32。
- **聚类**：Ward hierarchical clustering，单位化 flatten 后 [gate|up] 向量的余弦几何（`||vi−vj||² = 2−2cos`），k=12 为主，k=8/16 敏感性。dominant = cluster 内平均余弦最高者。
- **三组对照**：
  - raw：原始 expert 自身频谱（128 个/层/投影）；
  - randpair：同层随机不重复配对 64 对的 delta 频谱——**关键对照**，只有显著优于它才算正证据；
  - rand-in-cluster：同一 cluster 内随机选 dominant（每成员 3 个），隔离"centroid 选择"的贡献。
- **附加变体**：scalar scale-fit（`α = ⟨Wm,Wd⟩/⟨Wd,Wd⟩`，最优幅度对齐后再算 delta）——LorExperts 的实际部署会做某种幅度对齐，给它最有利条件。
- r90/r95/r99 = 保留 top-r 奇异值能量达到 90/95/99% 所需 rank；err64/err128 = 只保留 top-64/128 后的残余能量占比。

**标注惯例**：〔实测〕本探针数据；〔推断〕推理；〔文献〕latentmoe-analysis.md 已核文献。

## 2. 核心数据

### 2.1 expert 间余弦相似度（flatten [gate|up]，全配对）

| 层 | 量化 | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|
| 4 | NVFP4 | 0.0011 | 0.0011 | 0.0017 | 0.0022 | 0.0030 |
| 8 | NVFP4 | 0.0008 | 0.0008 | 0.0015 | 0.0020 | 0.0028 |
| 12 | NVFP4 | 0.0007 | 0.0007 | 0.0013 | 0.0019 | 0.0027 |
| 16 | NVFP4 | 0.0017 | 0.0016 | 0.0029 | 0.0043 | 0.0118 |
| 20 | MXFP8 | 0.0013 | 0.0013 | 0.0020 | 0.0027 | 0.0034 |
| 23 | MXFP8 | 0.0013 | 0.0012 | 0.0025 | 0.0050 | 0.0076 |

零假设参照：128 个独立同分布高斯随机 expert（同维度）的余弦分布 max ≈ 0.0016〔实测，本探针模拟〕。Inkling 的 max（0.003-0.012）略高于纯噪声地板，即**存在极微弱但真实的方向重叠**，然而最相似的 expert 对共享能量也只有 ~1%——离"功能冗余"差两个数量级。LorExperts 在 Qwen3-30B 上报告的共激活社区结构，在 Inkling 权重空间里完全不存在。

### 2.2 r90 对比表（gate / up，median，k=12 聚类）

| 层 | raw r90 | randpair delta r90 | cluster delta r90 | rand-in-cluster r90 | delta err64 |
|---|---|---|---|---|---|
| 4 | 729 / 729 | 742 / 742 | **742 / 742** | 742 / 742 | 0.842 |
| 8 | 727 / 726 | 739 / 739 | **738 / 738** | 739 / 739 | 0.833 |
| 12 | 723 / 723 | 736 / 736 | **735 / 736** | 736 / 736 | 0.826 |
| 16 | 716 / 716 | 732 / 732 | **729 / 729** | 733 / 733 | 0.821 |
| 20 | 748 / 748 | 754 / 754 | **754 / 754** | 754 / 754 | 0.847 |
| 23 | 736 / 736 | 748 / 748 | **746 / 746** | 747 / 747 | 0.835 |

读法：
- cluster delta 与 randpair delta 在所有层、所有投影上**中位数差距 ≤ 4/1152，方向不定**——聚类相对随机对照没有任何可测量的改善。rand-in-cluster 与 randpair 也相同，说明"centroid 选择"同样无贡献。
- delta r90（~730-755）甚至略高于 raw r90（~716-748）——这正合理论：对近正交的 Wm、Wd，`Cov(Wm−Wd) ≈ Sm + Sd`，两个 flat 谱相加还是 flat 谱，且能量翻倍。
- err64 ≈ 0.82-0.85：把 delta 压到 rank-64 会丢掉 **82-85% 的 delta 能量**。判决阈值 r90 ≤ 64/1152 与实测 r90 ≈ 730-750 之间是 11 倍鸿沟，不是边缘判决。

### 2.3 敏感性（gate，k 扫描）

| 层 | k=8 r90 | k=12 r90 | k=16 r90 | k=16 最小 cluster sizes |
|---|---|---|---|---|
| 4 | 742 | 742 | 742 | [4,5,5,6,...] |
| 16 | 732 | 729 | 729 | [2,3,4,4,...] |
| 20 | 754 | 754 | 754 | [4,4,5,5,...] |

k 从 8 到 16（cluster 更细、成员理论上更相似）r90 不变〔实测〕。cos_to_dom 均值 ~0.002、max ~0.003-0.012 在所有 k 下成立——**cluster 内最相似的对也只有千分之几的重叠**，细分聚类捞不出结构。

### 2.4 scale-fit 变体

最优标量对齐 α 的中位数 ≈ 0.001-0.003〔实测〕——即对齐后 dominant 分量几乎缩为零，等价于"成员与 dominant 无可共享成分"。sf_err64 ≈ 0.80-0.84，相对不对齐的 0.82-0.85 改善 ~1 个百分点，不改变任何结论。

## 3. 机制解释与边界

**为什么 flat 是结构性的**〔推断〕：delta 分解要工作，需要 cluster 内成员在某个共享子空间上高度重叠（成员 ≈ dominant + 小修正）。Inkling expert 两两余弦 ~0.001 意味着每个 expert 的 1152×2304 权重占据近乎互不相关的方向——这不是"谱不够低秩"，而是**expert 之间根本没有可共享的方向**。结合 per-expert flat 谱（r90≈730/1152，与此前 2026-11-27 探针一致，注意当时口径是 /256 子矩阵采样，本次全矩阵口径数值更高但结论同向），压缩转换面临的是双重死局：单个 expert 内无低秩结构，expert 之间无冗余结构。

**遗留 caveat（不改变判决）**：
- 聚类用的是权重相似度而非 LorExperts 原论文的共激活——本仓库没有任何激活 trace（已检查 traj-analysis/ 与 /tmp，无 INK_TRACE_EXPERTS/routedump 数据）。但这是**下限证据方向正确的** caveat：权重空间正交意味着两个 expert 对任意输入向量的响应都几乎不相关（`Wm x` 与 `Wd x` 活在近乎不相交的输出子空间里），共激活聚类能救回来只当输入分布极端各向异性且 router 系统性地把相似输入同时发给"正交"expert——即便如此，delta 压缩的对象是**权重**不是激活，权重正交本身已足以杀死 delta 低秩假设。
- 量化噪声（NVFP4 ~2-4bit、MXFP8 8bit）会给权重加上独立噪声，**压低**观测余弦。但两种格式噪声模式独立、结果一致，且量化噪声同样抬高 delta 的 flat 程度——真实 bf16 权重的结构只可能更少不可能更多地藏在噪声里。即使把全部观测重叠都归为噪声、假设存在 cos~0.1 的真实共享方向（比观测 max 高 30 倍），delta 残余能量仍有 ~99%，rank-64 依旧只捕获零头。

**数值可靠性**：协方差恒等式 rel err 5.7e-7；dequant 路径与 `convert_nvfp4_to_bf16.py` 同一套已验证逻辑；bf16 缓存中间精度（RNE）相对 NVFP4/MXFP8 的量化步长是可忽略的高阶误差。

## 4. 判决与后续

**路线 (ii) 免训练 expert 压缩转换：NO-GO，永久关闭。** 包括 LorExperts 社区+delta、D²-MoE/MoLE 共享基、RFID-MoE 变秩分配——它们全都依赖 expert 间冗余或 expert 内低秩，两者在 Inkling 上都不存在。

对 latentmoe-analysis.md 路线的最终影响：
- 路线 (i) 训练侧 graft：NO-GO（超预算），不变。
- 路线 (ii) 转换：**从 CONDITIONAL NO-GO 升级为 NO-GO（探针判决已下，无翻案途径）**。
- 路线 (iii) 加载/调度优化（跨 pass 复用 + INK_ROUTEDUMP）：成为 expert 流量方向**唯一存活**的杠杆，优先级相应提升。注意本探针的一个副产出对 (iii) 有参考意义：权重近乎正交意味着"近似命中"没有价值——跨 pass 复用的收益完全取决于**精确命中**同一 expert id 的频率，路由相关性统计（实验 A）因此更加必要，不能用什么"相似 expert 可替代"的假设来放宽。

**不做清单更新**（追加到 latentmoe-analysis.md §5）：
- 不再做 LorExperts 的任何变体（含激活共激活聚类重试——权重正交已先行否决）。
- delta 探针本身不需要扩展到 w2/down 投影或更多层：6 层 × 2 格式 × 3 种 k × 3 组对照全部一致，w2 面对同样的正交性前提。

## 5. 数据与复现

- 探针：`~/dageno-modelbench/lorexperts-probe/lorexperts_probe.py`（CPU-only，~3 min/层，峰值 RSS ~5.4GB）。
- 逐层完整数据：`~/dageno-modelbench/lorexperts-probe/results/L{4,8,12,16,20,23}.json`（每成员每投影的 r90/r95/r99/err64/err128、scale-fit α、cluster membership、全部对照组）。
- 聚合表：`results/summary.json`；dequant 缓存 `cache/w13_L*.u16`（bf16，7.8GB，可删）。
- 运行环境：M1 Max 32GB，torch 2.10 fp32 CPU（Accelerate），scipy 1.17.1；总耗时 ~20 min（预估 2-4h 的上限主要花在第一版全量 [E,E,R,R] 协方差设计上——该设计峰值 ~8GB+ 会触发系统内存压力杀进程，pairwise 流式重写后既快又安全）。
