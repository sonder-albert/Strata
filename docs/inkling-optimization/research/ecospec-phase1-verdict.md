# EcoSpec Phase-1 判决：draft-latent 特征通道死刑（2026-12-13）

**判决：DOWNGRADE-chain-heuristic** —— EcoSpec(2607.12696) 的 cost-aware 候选选择机制，
按本项目的 DSpark 架构**不可移植**。设计档内置回退路径触发：不做候选选择（接受全部
窗口），无回归。证据链完整，管线无罪，负在特征。

## 实验链路（全部入库，可复用）

| 组件 | 位置 | 状态 |
|---|---|---|
| TKD3 per-row verify 标签格式 | engine ink_metal_runner.h (INK_TOPK_DUMP v3) | 生产可用 |
| DLD1 draft latent 特征格式 | 同 (INK_DRAFT_LATENT_DUMP, chain+tree 两路径) | 生产可用 |
| 三流对齐捕获 | tools/ecospec_capture.py + chain.sh | batch-1 协议实证 |
| 反空转验证 G1-G5 | tools/ecospec_capture_validate.py | 全 PASS |
| join+数据集 | tools/ecospec_build_dataset.py | 22,350 行零残留 |
| predictor 训练 | tools/ecospec_train_predictor.py | 训练收敛，判决负 |

数据规模：nd(1/3/6) 三轮 × 24 prompts × 256 tokens,join 行 4011/7149/11190，
latent unconsumed=0（join 口径逐位精确）,top8↔latent 覆盖率 100%。

## 判决证据

**主证：recall@k 全线低于随机基线。** held-out（连续块切分，防窗口内泄漏）：

| nd | recall@8 | recall@16 | recall@32 | 随机基线@8/16/32 |
|---|---|---|---|---|
| 1 | 0.218 | 0.355 | 0.548 | 0.403 / 0.656 / 0.900 |
| 3 | 0.247 | 0.390 | 0.586 | 同上 |
| 6 | 0.303 | 0.451 | 0.637 | 同上 |

随机基线 = 128 选 k 命中 per-row 8 个真值专家的期望覆盖 1-(1-k/128)^8。
预测器比掷骰子差——256 维 draft-time latent 对 trunk expert routing **不携带信息**。
recall@k 曲线随 k 平滑单调上升是典型噪声谱（若含真信号，曲线在真容量附近转折）。

**辅证：marginal 成本标量有部分信号但成分可疑。** marginal MAE 17-18 vs 常数基线
65（nd3/nd6,~3.8×）。但 nd1 拆解（MAE 12.8 vs 14.2）揭示主要学习的是"窗口深行 reuse
多"的位置先验而非内容依赖成本。此信号可并入 cost model 常数项，不构成 predictor 立项依据。

## 机理归因

与 q33 翻案互洽：expert 选择由 trunk hidden 决定（同层跨 pass 重叠 4.83/8 sep-1，
token 身份驱动）。DSpark 的 256 维 Markov RNN latent 是为 **token 预测**压缩的
bottleneck——routing 决策所需的句法/语义细节在压缩中丢失。EcoSpec 论文原版的
drafter 是 trunk 的 early-exit 分支，与目标模型**共享表征**；我们的 DSpark 是独立
小模型，分布偏移防线正确，但特征通道选错了对象。

## 过程中的两个修正（教训记录）

1. **首轮评估语义 bug**：对累计 union 测 recall@8——true set 随窗深膨胀，
   recall 结构性封顶 ~1/rows，0.7 门数学上不可达。修正为 per-row 目标后重测，
   结论方向不变且判决力更强（有了随机基线对照）。
2. **join 窗口丢弃 bug**：row 0（锚行）结构性无 latent，初版直接丢整窗导致
   nd1 join 率 24%。修正为锚行只喂 union 演化不出训练样本后 join 率 100%、
   unconsumed=0——口径精确性的实证。

## 后果与开放路线

- **EcoSpec cost-aware 选择：死刑，不追加投资。** chain-only heuristic 为现役行为。
- marginal 常数项发现并入 verrow cost model（a=31.9+12.8·rows 的行均值修正）。
- 唯一诚实的重启路径：verify-time trunk hidden 作特征。但这把"预测"变成"测量后
  重放"——收益结构根本不同（字节已读、成本已付），需要重估它到底还能省什么
  （也许只剩跨窗 prefetch 排序，价值量级小一个档次）。**未立项，需新 Phase-0。**
- beam4 lattice 谱系捕获、tree-verify per-row-pos（TKD4）两个引擎侧延期项不变。


## 修正 join 后的复核（2026-12-13 19:50，判决加强且口径干净）

反空转纪律在首轮判决发布前抓到 join 差一：verrow 实证 verify row i 位于
cur_pos+i,而 chain token 的配对必须是 latent(apos,i) ↔ row m=i+1（row 0 锚行消费
next_tok 无 latent)。初版 m=i 配对是系统性一行错位——特征标签构造性噪声。
修正后 join 行数与 latent 记录逐数一致（3048/5931/9927,口径自洽强证据），重训判决：

| nd | recall@8 | recall@16 | recall@32 | 随机基线@8/16/32 |
|---|---|---|---|---|
| 1 | 0.251 | 0.403 | 0.609 | 0.403 / 0.656 / 0.900 |
| 3 | 0.276 | 0.429 | 0.628 | 同上 |
| 6 | 0.324 | 0.491 | 0.692 | 同上 |

**较错位版全面改善但仍全线低于随机基线**——这是正确口径下的干净死刑，无 vacuity 残留。
教训链完整：① 评估目标语义（累计 union 不可达）② join 行配对差一（verrow 实证裁决）
——两道防线各自抓住一层错误，最终结论在干净数据上成立。

## 修正后的 marginal 成本结构（独立于死刑判决的正资产）

| 窗内行 | marginal 新 expert 均值 |
|---|---|
| 1（首个 draft 行） | 137 |
| 2 | 113 |
| 3 | 96 |
| 4 | 84 |
| 5 | 73 |
| 6 | 64 |

锚行 384,nd=6 全窗实际 distinct expert 总成本 ~951 vs 线性估计 2688(**0.35×**)。
含义：行内/跨行 expert reuse 使 verify 窗口远比"rows×384"便宜;深窗口的经济性
被线性成本模型系统性低估。这是 nd 选择与 verify-row 预算分配的实测修正输入
（与 wave91 的 ms 级拟合 a=31.9+12.8·rows 互补：ms 拟合含 reuse,expert 计数分解
揭示了 reuse 的结构来源）。


## 终章：token-identity 对照实验——死刑最终确认（2026-12-13 20:50）

wave97 补扫发现 arXiv 2612.13265（已核验真实，AMD/Rutgers/UMD）：16 个 MoE 模型上
~90% 的下一 token expert 激活**可预测**，64 步后衰减到 18%；关键原文：
"the remainder depends on tokens not yet sampled"。这提示了死刑的机制假设——
q33 已证 routing 由 token 身份驱动，而初版特征**没有 token 身份**。投机解码里
draft token 是 drafter 自产的合法 draft-time 信息，立即做三臂对照（同架构同切分）：

| nd | A latent-only r@16 | B token-only r@16 | C latent+token r@16 | 随机基线 |
|---|---|---|---|---|
| 1 | 0.398 | 0.378 | 0.378 | 0.656 |
| 3 | 0.437 | 0.410 | 0.444 | 0.656 |
| 6 | 0.491 | 0.450 | 0.467 | 0.656 |

**token 身份不带来任何增益（B、C 均不优于 A，全部低于随机基线）。**
机制结论由此收紧：routing 依赖的是 **trunk hidden 的逐层演化轨迹**——它既不是
token 身份的函数（否则 B 臂应有信号），也不在 draft 侧的压缩表征里。
2612.13265 的 90% 数字是在"已知完整 trunk 前向"的测量口径下取得的；
draft-time 条件下可预测性的信息论上界就是远低于此。**EcoSpec 的 cost-aware
选择在 DSpark 架构下没有诚实的特征来源，此案终结，不再重启。**
（正向移植：该论文的 expert-prefetch 窗口规划 12-14% decode time 节省是
给有 expert 缓存层级的系统——我们流式读取无缓存层，不适用，记录备查。）
