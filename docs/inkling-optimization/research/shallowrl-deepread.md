# Shallow Training, Deep Gains 精读报告 — arXiv 2612.03067

日期：2026-12-07 · 精读员：Codex · 证据基础：arXiv abstract 页核验 + arxiv.org/html/2612.03067v1 全文逐节精读(正文 §1-§5 + 附录 A-D 全部读完)
**编号核验通过**:`2612.03067` = "Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models",Boshi Zhang, SiYuan Ma, Yudong Gao, Yutian Zhang, Fenghua Zhang, Xiaojin Huang, Runhan Huang(部分作者单位 USC / 浙江大学),Submitted 2026-12-02,v1(本报告基于 v1)。任务给的中文转述"浅层 reward 微调可迁移到深 loop 部署"与论文主张一致,但"匹配训练预算下浅训**几乎全胜**"略有夸大——实际结论是"几乎全部主实验更好或打平",存在明确反例(见 §6)。

---

## 0. 一句话定位

在 **wall-clock 训练时间匹配**的前提下,用浅 loop rollout 做 reward 微调(GRPO/DiffusionNFT)、部署时恢复全深度,在 6 个 looped 模型的几乎所有语言/图像主实验上**打平或超过**全深度训练;成立的必要条件是**浅层 rollout 已经能给 reward 提供有信息量的信号**(κ 判据),否则可能负迁移。**对 Inkling(fixed 3-pass looped MoE)的判决:方向可迁移、ds=1 不可行(message gate 结构性不吃梯度),只有 ds=2→D=3 一条 1.5× 窄路,须先测 κ(2) 再决定。**

---

## 1. 精确的实验设置:浅训含义与迁移矩阵形状(§3, Table 2, 附录 A Table 9)

### 1.1 定义

模型分解为共享 recurrent block F_ϕ + 其余参数 ψ(§3.1, Eq.1):h_ℓ = F_ϕ(h_{ℓ−1}, c),ℓ=1…d。**Shallow = 训练 rollout 只跑 d_s 次共享 block;Full = 跑满部署深度 D;两者都在 D 上评测,无任何跨深度蒸馏损失**(§3.3:"without an added cross-depth loss")。迁移度量是 G(d→D) = S_D(θ_d) − S_D(θ_0)(Eq.3)。

**关键:训练与部署的深度语义是"每次网络调用内的循环次数",不是 denoising step 或 token 数。** 扩散侧每个去噪步内 block 跑 1 vs 4 遍;LM/VLM 侧每个 token 的 recurrent block 跑 d_s vs D 遍。rollout 是**完整完成**的(图像出成品、答案写完整),奖励打在最终输出上——不是中间态打分(§2 与 LRM/SURE 的区别)。

### 1.2 迁移矩阵(实际测过的格子,Table 2 / Table 9)

| 模型 | 类型 | 训练深度 d_s | 部署 D | 单 pair 预算(GPU·h) |
|---|---|---|---|---|
| Looped-DiT B/16 & B/32 | T2I | 1(另有 8 深度对照) | 4 | 10 / 5 |
| Ouro-1.4B | LLM | 1, 2 | 4 | 20 |
| Dory-4B | LLM | 1 | 2 | 20 |
| Huginn-3.5B | LLM | 4, 8, 16 | 32 | 20 |
| SenseNova-9B | VLM | 1 | 2 | 20 |
| LoopVL-1B | VLM | H2L2(outer2×inner2) | H2L3 | 5(H800×2) |

**矩阵形状是"每行一对浅→深",不是全矩阵**:除 Ouro/Huginn 测了多个 d_s 档(Table 8)外,没有密集迁移网格,也没有任何 d_s ≥ D 或跨模型迁移。所有格子共性:**d_s < D 且部署深度固定,迁移靠共享权重被每个 pass 复用**。

### 1.3 训练配方(附录 A Table 11)

- **LM/VLM:GRPO(DAPO loss),无 KL 正则**;每 prompt 8 条采样(LoopVL 16),每 update 32 prompt;Ouro/Dory lr 1e-6、warmup 5 步、训练温度 0.6/1.0;Huginn/SenseNova lr 5e-5、温度 0.6。
- **参数化**:Looped-DiT/Dory 直接全量更新 recurrent block;**Ouro 除 exit gate 外全参数**;Huginn/SenseNova/LoopVL 用 LoRA(rank 32, α=64)。Huginn 反传只穿过最后 min(d,8) 次 recurrence(附录 A)。
- 奖励:语言任务用 verifier 正确性(截断答案也打分);GenEval 用 0.5·二值判定 + 0.5·部分分(graded);另测 PickScore/HPSv2.1/Aesthetic/VQAScore/CLIPScore/BLIP-VQA 六种奖励各训一对(Table 4)。

---

## 2. 是否覆盖 fixed-pass 模型:覆盖,且几乎全员 fixed(§1, Table 2)

**6 个模型全部是部署深度固定的 fixed-pass 用法,没有任何一个按"收敛式/自适应早退"评估。** 原文(§1):looped 模型 "depth is chosen at inference rather than fixed at training"——深度是推理期**手动选择**的旋钮,不是收敛判据自动决定。评测协议固定 D(4/2/32/H2L3),比较同一 D 下的质量。

逐模型结构对照 Inkling:

- **Ouro-1.4B(D=4)、Dory-4B(D=2):纯权重共享 recurrence,每 pass 计算同构**——最接近"朴素 fixed-pass"设想。Ouro 只有 4 pass,与 Inkling 的 3 pass 量级相当。**这是论文对 Inkling 最直接的支持证据:Ouro ds=2→D=4 七任务均值 76.8 vs Full 75.6(Base 69.5,Table 3/16);Dory ds=1→D=2 全面胜(91.7 vs 90.4)。**
- Huginn-3.5B(D=32):fixed-point 收敛式架构,但训练/部署仍按固定整数 pass 跑,评测固定 32。
- LoopVL 的 H2L2/H2L3:outer×inner 两级循环,迁移维度是 inner loop 数——"循环轴"可以是嵌套结构的一部分。

**varloop vs fixed 的边界结论:论文全部证据在 fixed-depth 部署一侧;对"训练深度可变、部署按收敛早退"的设定没有直接证据。Inkling 恰好落在覆盖侧。**

---

## 3. 奖励类型覆盖:GRPO 直接覆盖;rejection sampling 没有(§3.3, 附录 A)

- **GRPO 类:完整覆盖,是全部 LM/VLM 结果的训练算法**(DAPO loss、无 KL)。论文明确分析了机制约束(§3.2):"within-prompt reward differences; equal-reward groups provide no reward-advantage signal"——**组内奖励无差异 = 零梯度**,这是所有失败模式的统一解释。
- **二值 verifier(数学/代码/指令跟随)与 graded 奖励(GenEval 部分分、PickScore 等连续 scorer)都测了**。graded 在浅层更有韧性:二值奖励下浅层偶尔成功才有学习方向;graded 连"对象画对但位置错"都给分(§4.4)。
- **rejection sampling / best-of-n 过滤式训练:未测。** Loopie(verifier-based outcome rewards)只在 Related Work 出现(Table 1),论文没有 rejection/RAFT 臂。若 Inkling 对齐管线含 rejection 阶段,其浅层可行性**不在本文证据范围**;机制上可推断:rejection 依赖浅层分布里存在可筛出的好样本,与 κ 判据同源,但门槛比 GRPO 更硬(没有任何部分信用)。

---

## 4. 成本核算:怎么算"匹配预算",实际省多少(§3.3, §4.2.2, 附录 A)

### 4.1 预算定义

**Primary 全部匹配 wall-clock GPU 时间**(不是 update 数、不是 FLOPs):"Primary budgets match training GPU time"(§3.3)。图像侧预算 = 400 次 1-pass update 的(rollout + reward + update)总时间 ×GPU 数,深臂跑满同样时间即停(附录 A)。语言侧用固定 per-model 预算(20 GPU·h,Table 9)。配套对照:**equal-update 消融固定 400 次 optimizer update**(Table 5a/17b)——此时 Shallow 在 B/16 仍全胜(GenEval 83.60 vs 82.79;CoReBench 46.21 vs 44.28),B/32 互有胜负。**浅训优势不全是"同时间多跑了更多步",同步数下主力 backbone 上依然更好。**

### 4.2 实际省钱比例

论文**没有给"浅训成本 = 全训 ×%"的单值数字**,可提取的硬件事实:

- 扩散侧 **4-pass/1-pass 单次 update 时间比只有 1.6(B/16)/ 1.4(B/32)**(Table 11a)——远小于深度比 4,因为 reward 评估、优化器、IO 开销与循环深度无关。**论文的节省叙事是"同预算更多 update + 每 pass 复用放大收益",不是线性 4× 省钱。**
- 语言侧未给 per-update 成本比。LM rollout 自回归解码占大头,循环深度只影响每 token 前向成本;Inkling 式 3-pass vs 2-pass 的前向节省上限 ~1.5×,wall-clock 比值会更低(采样、verifier、通信摊薄)。

**对 Inkling 成本模型的正确读法:证据支持"固定 wall-clock 预算内浅训部署质量 ≥ 全训",等价于"达到同等部署质量所需预算更低";换算节省倍数时必须用真实 per-update 时间比(≪ 深度比),不能用 D/d_s。**

### 4.3 部署期外推收益

跨评测深度曲线(Fig.5):**1-pass 训练的 B/16 在 2-pass 部署即追平 4-pass Base**;8-pass 部署时 Shallow 仍高于 Full(B/16)。权重替换实验(Table 7):训练后的 block **放任意单位置都有增益,但全 pass 复用 > 任何单位置**(Ouro 全用 75.1 vs 最佳单位置 73.1;B/16 83.6 vs 81.7);前缀扫描显示增益随复用 pass 数单调上升。**迁移机制是"每次复用都受益"而非"第一遍状态变好"——对 Inkling 意味着浅训收益在 3-pass 部署的每个 pass 上兑现,但前提是这些 pass 的计算形态在训练深度内出现过(见 §7 的警示)。**

---

## 5. 何时有效:κ 判据(Table 8, Eq.5, §4.4)

唯一可操作的选择规则:κ(d) = S_d(θ_0)/S_D(θ_0),即**未训练 base 在浅深度的得分占全深度得分的比例**:

| 模型 | d_s | κ(d_s) | Shallow vs Full @ D |
|---|---|---|---|
| Ouro(D=4) | 1 | 21.6% | 75.0 vs 75.6(略逊) |
| Ouro(D=4) | 2 | **85.7%** | **76.8 vs 75.6(胜)** |
| Huginn(D=32) | 4 | 11.8% | **13.7 vs 31.7(灾难性负迁移,低于 Base 21.1)** |
| Huginn(D=32) | 8 | 38.4% | 30.2 vs 31.7(接近,未胜) |
| Huginn(D=32) | 16 | **98.6%** | **35.3 vs 31.7(全场最佳)** |

**经验阈值:κ ≳ 85% 时浅训稳定打平或超过全训;κ ≲ 40% 有真实负迁移风险。** 机制(§3.2/§4.4):GRPO 靠组内奖励方差出梯度,浅层答对率太低 → 全错组零信号;graded 奖励缓解但不消除。Huginn d_s=4 是全文最重警告:**低能力深度训练会把模型训得比不训还差,且损伤在恢复全深度部署后依然存在**——不是白训,是训坏。

---

## 6. 失败模式完整清单(§4.2.1, §4.4, Fig.6, Table 14/16)

1. **低 κ 负迁移**:Huginn d_s=4(κ=11.8%)训完均值 13.7,**低于 Base 21.1**(Table 16)。
2. **任务间不均衡——SenseNova Geometry3K**(Table 14, Fig.6):joint 训练中 1-pass 模型 chart 上赢 Full(88.7 vs 87.2)但 geometry 输(64.0 vs 68.7),**联合均值 Full 反超(77.9 vs 76.3,唯一 match=× 的主对)**。机制:1-pass base 在 geometry 几乎全错(0.5%);训练后 1-pass 分布里正确答案变多,**但 2-pass 部署反而解得更少**——浅层学到的"捷径"分布挤压深层推理(Fig.6:Base 原本答对的角度题,Shallow 丢了)。
3. **跨奖励/跨评测者不完全一致**:B/32 上 DPG-Bench Full 更高(79.9 vs 79.5,Table 17a);BLIP-VQA、HPSv2.1(部分 backbone)个别格子 Full 胜(Table 4);B/16 seed-2 的 paired interval 只支持打平(§4.2.1)。
4. **行为副作用**:Huginn Shallow 准确率更高但**回答长度翻倍**(775 vs 364 tokens @4k cap,Table 6/20)、截断率 15-16%(Base 2-3%);Ouro/Dory 方向相反(更短更省)。
5. **训练配置敏感**:B/16 seed-2 的 Full 在 lr 3e-5 下崩到比 Base 低 5 分,降 1e-5 才可用(附录 B.1)——对照臂本身有调参负担。

---

## 7. 对 Inkling 的外推风险:三条结构性边界

Inkling = fixed 3-pass looped MoE,residual feedback + **message gates**。逐条对照:

### 7.1 覆盖内的部分(可直接借用)

- **fixed-small-pass 设置**:Ouro(D=4)/Dory(D=2)与 Inkling(D=3)同族——部署深度固定、pass 数各位数、纯共享权重复用。论文最强证据恰在此象限。
- **GRPO(DAPO)算法**:正是 Inkling 对齐要用的;二值/graded 奖励都测过。
- **LoRA 与全参数两条路线都有浅训胜例**,Inkling 走哪条都不缺先例。
- **looped MoE 本身**:Related Work 提到 looped MoE 模型存在(引 [7]),但**六个受试模型没有一个是 MoE**——专家路由在浅深度下的行为(路由分布未收敛、专家复用模式不同)**不在证据内**。这是静默空白,不是反证。

### 7.2 覆盖外的结构差异(外推风险本体)

1. **Message gates 在 pass 1 没有输入**(pass1 无 messages 可消费;Inkling 侧既有结论:gate 权重在 1-pass 下结构性无梯度)。论文所有模型的 pass 间接口是**同构状态回传**,d_s=1 训练覆盖与部署完全同构的单步计算。**Inkling 在 d_s=1 时 gate 路径整块不激活、不吃梯度——论文的 d_s=1 证据对 Inkling 无效,最低可行浅训深度是 2。**
2. **pass-3 特有行为(gate 的后期形态、第三遍专家复用模式)在 d_s=2 训练中从未出现**。论文 Table 7 前缀扫描支持"已训 pass 的复用单调有益",Ouro ds=2→D=4 的 pass 3/4 也从未在训练出现却结果良好——算间接支持;但那是同构 pass 模型,**Inkling pass3 有独特 gate 输入分布(依赖 pass1/2 产出的 message),外推链条多一环未验证假设**。
3. **κ 判据对 Inkling 要先测再信**:κ(2) = base 在 2-pass 截断的任务得分 ÷ 3-pass 得分,目前未知。message gate 意味着 pass2 输出本就不是设计终点,**必须用真实 verifier 在目标任务分布上实测,不能从 pass 数比例猜**。

### 7.3 判决

**Inkling 的 GRPO/RL 对齐可以用浅 loop 训练省钱,但通道只有一条:ds=2 → D=3(前向节省上限 ~1.5×,wall-clock 更低)。ds=1 因 message-gate 结构性无梯度不可行——这是 Inkling 特有约束,论文测不出来。** 行动前两个硬门槛:

- **门槛一(κ 测试)**:在目标 RL 任务的训练分布上,测 base 2-pass 截断得分 ÷ 3-pass 得分。κ(2) < ~0.5 → 高风险(参照 Huginn d_s=8 接近但不胜);κ(2) < ~0.3 → 不要训(参照 Huginn d_s=4 负迁移)。graded/dense reward 可放宽,纯二值 verifier 从严。
- **门槛二(小样验证)**:跑一个小预算 pair(ds=2 vs ds=3,等 wall-clock),3-pass 部署 + held-out 任务比较,并**单独检查 pass-3 专属 gate 行为是否退化**(message 利用率、pass3 相对 pass2 的增量收益)——这是论文框架测不到、Inkling 必须自验的项。

---

## 8. 与既有内部结论的接口

- 与 LLA 报告(lla-deepread.md)正交:LLA 解决 KV 存储,本文解决 RL 训练成本,可叠加(浅训 + KV codec 互不干扰)。
- 与 LoopCD/投机解码线无冲突:本文只动训练期 rollout 深度,部署期 pass 结构不变。
- 与 FP-Solve 修复方向有一处互证:FP-Solve 认为 pass-2 是 gate 权重首个可编辑位置,与本文"最低训练深度 2"的推论独立吻合——两条证据链指向同一结论:**pass 1 在 Inkling 里不是合法的学习/编辑界面**。

---

## 引用

- 本文: https://arxiv.org/abs/2612.03067 (v1, 2026-12-02);HTML 全文: https://arxiv.org/html/2612.03067v1
- 关键引文位置:方法 §3.1-3.3(Eq.1-5);主结果 Table 3(§4.2.1);多奖励 Table 4(§4.2.2);等 update 对照 Table 5a/17b;权重复用 Table 7 + 附录 C;κ 判据 Table 8(§4.4);失败案例 Fig.6 + Table 14;训练配方附录 A Table 9-12;预算定义附录 A "Models and budgets";per-update 时间比 Table 11a;response-budget 对照附录 B.4 Table 18-20。
- 相关方法(论文 Related Work,未复测):RLTT、LSRL、Loopie(引文 [29][27][7],looped MoE 出处)、Flow-GRPO/DiffusionNFT(扩散侧)。
- 内部参照: lla-deepread.md(KV codec 线)、skills/loop-model-inference-optimization §FP-Solve(pass1 gate 无梯度约束)。


---

## 判决执行(2026-12-07):κ(2) 已有实测,ds=2 车道正式关闭

本文 §立案条件要求"必须先测 κ(2)=2pass/3pass 得分比,<0.5 高风险、<~0.3 不要训"。
该测量**不需要新实验**——SKILL.md 档案中已有同协议同基座的 INK_PASSES 对照:

| 测量 | 协议 | 结果 |
|---|---|---|
| base 3-pass(`/tmp/gsm8k_base33_n150.json`) | gsm8k n150, sq10.strata, temp0.6/seed42, chat 0.9, boxed | strict 65.3% / number 94% |
| bare 2-pass(`/tmp/gsm8k_bare2pass.json`, INK_PASSES=2) | 同协议同模型 | **acc 7.3%**(fp16 修复后复测 3.3%,见 SKILL.md:4012) |
| bare 1-pass(`/tmp/gsm8k_bare1pass.json`) | 同 | 0.0% |

**κ(2) = 7.3/94 ≈ 0.078(strict 口径同量级)——比"不要训"阈值 0.3 低近 4 倍,比 Huginn 负迁移反例的 0.118 还低。**
即便宽严口径全部取最宽松值,κ(2) 也不超过 0.11。ds=2→D=3 浅层 RL 车道对 Inkling **正式关闭**:
ds=1 因 message gate pass1 无输入结构性无效(本文 §3)+ bare1pass 实测归零双重封死;
ds=2 被 κ(2)≈0.08 封死——pass 缩减对 Inkling 不是"近似无损的便宜前向",而是质量坍缩,
Shallow-RL 赖以成立的"浅层信号与深层部署对齐"前提在此架构上不成立。
后续任何"浅层训练省钱"提案必须先解释为什么能绕开 κ(2)≈0.08 这条实测,否则不予立案。
