# AIMuon LoRA-规模验证 — 预注册(2026-12-07,wave87 top-2 行动项)

日期:2026-12-07。状态:**预注册,未点火**。前置:AIMuon 已入库 train_engram_cloud.py
(CPU 单测 9/9:幅值比 0.800、toy loss 1.19→0.00017);纪律=正式实验不换优化器,
先跑本对照。

## 0. 为什么需要这个实验(本地测量点)

wave87 一手核验:AIMuon(arXiv 2611.27077)在 GPT-2-small/medium/Qwen3-0.6B dense
训练上达到 Muon 最终 validation loss 的 step 数 -8.98%/-10.05%/-6.49%。但我们的
全部训练都是 **LoRA/adapter 低秩子空间**——residual matrix-sign 修正的收益依赖
梯度-动量残差在参数子空间里的谱结构,低秩子空间的谱与全参数 dense 训练**没有
先验理由一致**。收益可能缩水甚至为负。6.5-10% 是 dense 数字,不是我们的数字。

## 1. 配方声明(单变量)

- **任务载体**:EngramAdapter 训练(train_engram_cloud.py),seed-layer 2,序列长 512,
  batch 4,数据=engram mixture v1(36k 行,已建)。选它的理由:这是当前最近端的
  真实训练任务,损失曲线有公认形状(50-step eval 间隔),且 adapter 秩=LoRA 典型规模。
- **arm-S(对照)**:SparrowND + 标量 AdamW(wd=0)——现行冻结配方,逐字不动。
- **arm-A(实验)**:AIMuon(c=0.045, β=0.9,双 NS5)+ 标量 AdamW——唯一差别是
  矩阵参数优化器。
- **冻结**:lr schedule/warmup/steps(2000)/种子/数据顺序/eval 协议。单变量主张:
  两臂唯一差别是 matrix-param 优化器。
- **预算**:每臂 ≤ 3M tokens(约 1500 steps)。两臂可并行(魔搭双实例)或串行(Kaggle)。

## 2. 预注册验收门

| # | 指标 | 门槛 | 判读 |
|---|---|---|---|
| G1 | 达到 arm-S 最终 validation loss 所需 step 数(arm-A vs arm-S) | 削减 ≥ 5% | **采用判决的主指标**;<5% 则收益不敷切换成本与风险 |
| G2 | arm-A 最终 validation loss ≤ arm-S + 0.5% | 不劣化 | 速度不能以终点质量为代价 |
| G3 | step-time overhead | ≤ 5% | 双 NS5 的迭代成本;超过则净收益重算 |
| G4 | 训练稳定性 | 无 loss spike > 3× 运行中位(arms 同口径) | spectral-nuclear 加权的激进修正不得引入不稳定 |

**判读树**:
- G1≥5% + G2-G4 全过 → ADOPT:后续所有 Muon 系训练默认 AIMuon,提交上游 note
- G1<5% 或 G2 不过 → REJECT 进正式配方,AIMuon 保留为实验分支,draft 蒸馏另评
  (drafter 是 dense 小头,谱结构更接近论文条件——若 LoRA 上缩水而 drafter 上不缩,
  这本身就是有价值的谱结构证据)
- G3 超但 G1 过 → 净收益 = step 削减 − overhead,按算术判决,阈值仍 5%

## 3. 执行依赖

- 魔搭免费实例(用户 token 待重生成)或 Kaggle 12-12 配额刷新——**纯执行依赖,
  不影响设计冻结**。
- int8 tables dataset(int8up 上传中,ETA 今日)是 engram kernel 的前置,两臂共享。
- 对照臂 arm-S 若与 engram 主训练计划重合,可直接复用其 loss 曲线前 1500 步——
  只需 arm-A 单臂实跑,预算减半。该复用必须在点火时显式声明并冻结比较窗口。

## 4. 不是这个实验的内容

- 不改 loss/数据/模型结构(单变量纪律)
- 不测 dense 全参数训练(与论文条件重复,无信息增量)
- 不在主训练里直接启用(那是本实验判决之后的事)
