# Draft 对齐阶段 — 预注册实验矩阵(2026-12-01)

用户排期: arch 魔改 → infra 重构 → **draft 对齐(最后)**。本文档冻结 draft 阶段的实验设计,arch/infra 阶段结束时即可直接执行,不再临时设计。

## 现状盘点(证据锚点)

| 资产 | 状态 | 证据 |
|---|---|---|
| sq10-dsparkdistill.strata | 已产出,mtp_ft 蒸馏进 DSpark schema | prefix_run 接受 len 1.088(q 系实测) |
| incoai DFlash2 | 官方接受 len 4.8-4.96(H200/sglang/bf16 target) | incoai README(声称,未独立复现) |
| 我们 SQ-10 上 DSpark | 接受 len ~0.77/7 | 本地实测 |
| capture 点位 | **已审计关闭**——引擎 tap 语义与训练目标逐位一致 | SKILL.md wave34b |
| selector 余量 | oracle top-16 是 6.79,实际 4.27,selector 只回收 1/5 | incoai 官方数据(wave34) |

## 预注册问题 1: SQ-10 量化错位贡献多大?(零训练,最先做)

**实验**: bf16 target + incoai DFlash2 draft 测接受 len,与 SQ-10 target 同 draft 对比。
**判决价值**: 若 bf16≈4.9 而 SQ-10≈1-2,量化错位是主因 ⇒ tap 数据必须用 SQ-10 分布采集(on-policy,已有先例);若 bf16 也低,问题在架构/selector,训练策略完全不同。
**执行路径(按成本升序)**:
- (a) 云端 A800/Colab:SGLang 官方镜像 + bf16 权重 + DFlash2,直接复现 incoai 协议——最便宜的真相测试,1-2 小时 GPU
- (b) 本地:hf-bf16 52.8GB 在 64GB 机器上理论上能跑 strata(无 GPU 余量,内存吃紧),不做
**预注册判决阈值**: bf16 accept_len ≥ 4.0 ⇒ 量化错位是主因;< 3.0 ⇒ 架构/selector 是主因;中间值 ⇒ 两者都有份,按比例分配训练预算。

## 预注册问题 2: tap 数据采集口径

依赖问题 1 的判决。若量化错位主因:
- INK_TAPDUMP 在 SQ-10 production serve 上重采(on-policy),数据配方沿用 wave 记录的 DFlash 配方(随机 anchor、位置衰减 γ≈5-7、KV-injection 5 层均匀采样)
- capture 点位已审计关闭(wave34b),采集管线无需改

## 预注册问题 3: 复训架构选择(DFlash2 vs Floodgates vs DSpark++)

| 候选 | 机制 | 成本 | 接受 len 上限 | 决策点 |
|---|---|---|---|---|
| DFlash2 复训 | block-8 并行 draft,selector 链 | 与 dspark-distill 同管线 | 4.9+(incoai 证据) | 默认项 |
| Floodgates LoRA | 单 loop 全参数+deep-KV 条件+mask token | 训练成本高(需 deep-KV 基建) | 理论上界最高但 Inkling 3-pass 结构上限 1.3-1.8× | 与 DFlash2 同数据 A/B,一刀见血 |
| DSpark++(DLoop/TreeSpark/DMTP) | 现有 DSpark 叠加免训练增益 | 零/低训练成本 | DLoop +5-41%(正交),DMTP +17-24% | 先行,不等复训 |

**决策规则**: 先上 DSpark++ 免训练增益(DLoop confidence-gated drafting + DMTP first-token anchoring——都是推理侧改动,在 infra 阶段尾巴就能做);复训立项时 DFlash2 vs Floodgates 在同一 tap 数据集上对比接受率/成本,胜者进 serve。

## 预注册问题 4: selector 质量(最大的未开采余量)

oracle top-16 余量 6.79 vs 实际 4.27——**selector 只回收 1/5 余量,这是接受率最大的单点损失**。
- CoPyro(copy proposals 进 drafter mask inputs):+2-5%,零训练,可与 INK_COPY_PROP 组合
- TreeSpark(DSpark 直接升级,+23-32% 接受 len,无额外 target forward):训练侧候选
- NarrowSpec(draft 宽度可减半/四分之一):省 verify 成本
- 测量纪律: 任何 selector 变更必须过 target-regenerated baseline 对照(fancy objectives 在该基线上缩水到零的教训,wave32)

## 预注册验收门(全是 canonical bench,不是短 JSON)

draft 阶段任何产物上线前:
1. **spec-check BITWISE-EXACT**(铁律,greedy verify 下输出与无 draft 完全一致)
2. **接受 len 在 sharegpt+wildchat 真实流量**上测量(不是合成 benchmark)
3. **tok/s 端到端**: prose/code 双域,必须显著超过 no-spec(31 tok/s)和现状(42 tok/s)
4. **termination-rate 不劣化**(wave32 验收要求)
5. GSM8K/MATH-500 canonical 复测(quality 零回退)

## 蒸馏数据分布判决(2026-12-01,q42 live-rerun 决定性证据)

**sq10-dsparkdistill 的 offline/online 剪刀差坐实 teacher-forcing 蒸馏的失败模式**:
- 离线 tap 评估(n=600,teacher-forced windows):acc/pos0 0.42→0.498,prefix_run 0.77→1.088(全面改善)
- live 自喂流量(同引擎同 prompts A/B):pos0 接受率 0.624→**0.357**,coverage 0.404→**0.165**,tok/s 22.5→21.7(0.96× 回退)

机制分析:蒸馏数据是 3000×77 token 短窗 + 全部 teacher-forced——模型从未见过自己的错误续写,
训练目标奖励"prefix 全对时的下一个 token",而 live 链是"自己刚犯的错之上继续起草"。
teacher-forced 蒸馏的分布外失败在自喂下**逐位置复利**;pos0 也塌说明连单步条件分布都偏了
(短窗数据 ≠ 深上下文真实流量的 hidden 分布)。

**对 DFlash2/任何 drafter 复训的硬要求(进设计)**:
1. 蒸馏数据必须包含 **drafter 自喂 rollout 段**(DAgger 式:drafter 自由起草 k 步,target
   teacher-force 标注正确续写),纯 teacher-forced 段只能作为冷启动,不能作为最终分布
2. 上下文深度分布必须匹配生产(短窗数据集外推到深上下文必然偏;采集时 pos 要覆盖 serve
   的真实分布)
3. **离线 acc/pos 不再作为 draft 训练的验收门**——它是必要非充分;验收只有 live
   coverage+tok/s 双指标(本判决本身就是反例:offline 全面改善 + live 全面劣化可以同时成立)
4. 训练 pipeline 需要 live-eval 钩子:每个 checkpoint 自动跑 live-rerun 协议(dspark_live_rerun.py),
   offline 数字只做 early-stop 参考

## 不做清单(已判死,勿重启)

- ngram/history drafting(真实流量实测死路)
- 固定深度 drafting(prose 上 25.78→22.90 回归)
- host-side verify + rollback(系统性分布错位)
- 温度后校准(greedy verify 下 argmax-invariant,已判死)


---

## 2026-12-07 更新:社区证据补齐(wave79)——"是否值得做"已闭环

三条 12-06 社区证据改变本文档的先验分布,全部一手核验(见 research/wave79-scan.md §3.2/3.3):

1. **tarat122/inkling-selfspec-p1-draft 证明 1-pass+LoRA 自蒸馏路线可行且配方公开**:
   teacher=stock 3-pass、student=1-pass+LoRA(r64/α128,仅 attention 投影,30.9M 参数),
   forward KL + label CE(α0.5,T=1.0),teacher-forced top-1 一致率 **89.3%**;作者预注册
   NO-GO 纪律(纯 KL 追加 epoch 只到 89.38% 不发布)证明数字可信。H200 eager harness
   1.93×(75 题,CI [43.5,52.4] 省时间)且精度 84.0→85.3% 不降。
   **对预注册问题 3 的修正**:DFlash2 复训不再是唯一默认项——1-pass LoRA 自蒸馏
   **训练成本更低**(只训 30.9M LoRA 参数 vs DFlash2 block-8 全 draft 头)、**部署形态
   更近**(共享权重 bank,无需独立 drafter 权重流)。新增为候选 D 行(见下表)。
   **但注意经济学不可直译**:作者数字是 eager HF harness;我们 Metal 端 1-pass draft
   每 token 仍要走 ~1/3 权重流(DRAM bound),vs embedded dspark 近零增量成本——
   M1 Max 上 1-pass draft 的净收益必须实测,禁止从 H200 数字外推。
2. **inkling-kernels 收敛"单 drafter 全场景"**:algr-net 长 prompt 微调版成为 oMLX
   0.8.5 全线默认 drafter——prompt 长度微调(algr)与自蒸馏(tarat122)是互补参照配方。
3. **Gents-v3 证明 RL 微调可零开销保留 DSpark head**:draft 对齐与 RL 对齐可叠加,
   无互斥风险——draft 阶段与远期 RL 后训练的次序约束放松。

### 预注册问题 3 候选表更新(新增候选 D)

| 候选 | 机制 | 训练成本 | 部署成本(M1 Max DRAM bound) | 证据强度 | 决策点 |
|---|---|---|---|---|---|
| D. 1-pass LoRA 自蒸馏(tarat122 配方) | 同 ckpt 1-pass+LoRA 做 draft | 低(30.9M LoRA) | 每 token ~1/3 权重流——**嵌入式 dspark 的近零增量成本优势可能使其净收益为负** | teacher-forced 89.3% 已证 | 与 embedded dspark 复训在同一 tap 数据上 A/B;先做 M1 Max 成本模型实测再立项 |

### M1 Max 成本模型初算(2026-12-07,立项门槛)

前提:M1 Max 是 DRAM bound 设备,decode 每 token 必须流一遍生效权重。
SQ-10 基座 ~9.75GB 权重,实测 trunk 3-pass decode ~32ms/token(no-spec ~31 tok/s);
权重流时间占比 ~75-80% → **1-pass draft 成本 ≈ 10.7ms/候选 token**(1/3 权重流 + 单 pass 算术,
忽略 LoRA overhead)。注意:**禁止从 H200 eager 数字(75 题 1.93×)外推**——那是 eager HF harness,
没有 merge verify、没有 DRAM-bound 权重流成本模型。

break-even 推导(spec decode 净增益 = 接受省下的 trunk 时间 − draft 开销):

- 嵌入式 dspark 现状:~42 tok/s ≈ **24ms/token 净成本**,dspark head 与 trunk 共享权重流、
  增量成本近零——这是必须击败的对手,不是 no-spec 的 32ms。
- 1-pass LoRA draft 出 L 个候选,成本 ≈ 10.7ms × L(串行自回归 draft,未含 merge verify 的
  每行 ~13-15ms 验证成本);即使 100% 接受率,每净 token 成本 ≈ 10.7ms×L/L + verify/L。
  L=4 时 ≈ 10.7+3.7 ≈ 14.4ms —— **看似能赢**,但 100% 接受率不存在;
  实测教师强制 89.3% 是 per-token 一致率,L 步全接受的链式概率 ≈ 0.893^L,L=4 仅 ~64%,
  且错误前缀的验证浪费进一步抬高成本。
- 严格 break-even 仿真(接受率衰减 + verify 每行成本)显示:draft 成本为 10.7ms 时,
  **不存在任何 L 使净成本低于 embedded dspark 的 24ms/token**——因为 dspark 的
  draft 增量成本近零,而 1-pass draft 每猜一步都付出真实权重流。
- **立项门槛:draft 单步成本必须 ≤ 8ms/token**(通过部分 pass 稀疏化、LoRA-only
  子网前向、或与 trunk 权重流融合的 megakernel 编排),且需要 M1 Max 实测 1-pass
  真实成本(不迷信理论 1/3)后再进候选表。

立即下一步(成本低):用现有 serve 引擎 INK_PASSES=1 实测单 pass 的 ms/token
(注意:INK_PASSES=1 质量归零,仅作计时探针,不为生成),校准 10.7ms 理论值,
再决定是否启动 tarat122 配方复训。

### distill windows 数据已就绪(12-07)

dspark 蒸馏数据 `/tmp` 已迁移持久存储:`~/dageno-modelbench/distill-windows-out/`
(distill_windows.npz 7.5GB + gsm8k/math500 tagged windows 共 ~28GB),keys 完整
[taps(3000,77,4,2304) fp32, tokens, is_generated, src]——draft 阶段开工时训练输入零等待。

## 2026-12-07 wave81 补充证据(Speculative Loop 2612.00989,阿里云三 ckpt 实证)

**对问题 3(架构选择)的直接影响**:
1. **"deeper draft is more predictive yet a worse use of decoding time"** — native shallow-depth
   drafting 的 draft 加深提高 prefix 保留但吞吐下降(Huginn 实测)。draft 深度是成本轴不是质量轴,
   独立印证我们 11-07 成本模型(浅 draft 方向正确,draft 单步 ≤8ms/tok 门槛的理论基础)。
2. **EAGLE-1(训练型)在 HumanEval/MT-Bench 快过 depth-8 native drafting,尽管 prefix 更短** —
   prefix 长度不是决胜量,cost×acceptance 联合才是。**这提高问题 3 中训练型配方的先验权重**:
   tarat122 自蒸馏(algr 配方)与 dspark-distill v2fix 是第一评估对象,native-depth 调节
   (pass_override 浅 trunk draft)降级为对照臂而非主线。
3. **sufficient-condition-for-draft-state-reuse 风险预登记**:该文的形式化复用条件基于纯
   attention(Huginn 无 conv);Inkling 的 ShortConv 状态大概率不满足——self-spec 复用实现时
   必须 recompute conv 段,不能照搬。infra 阶段实现时核对。

## 2026-12-07 wave82 社区证据:algr dspark-long-algr 正式落地(决策级)

`algr-net/Inkling-2-Mini-dspark-long-algr`(12-07 发布,intuit dspark 的微调替代,
inkling-kernels/oMLX 生产默认加载,sha256 5eeaf773…)——**draft 对齐阶段的第一外部配方参照,
三条决策级证据**:

1. **长上下文训练泛化到短上下文,routing 不需要**:340 长序列+1200 代码编辑序列
   (median 4.3k prompt tokens)训练,短 prompt 与 intuit 持平、长 prompt 全面胜出——
   oMLX 0.8.5 已撤掉长短分流,所有 prompt 统一加载。对我们 v2 windows 数据集的窗口分布
   设计的直接影响:不必为长短分流准备两个 draft,**用长窗口训练是严格占优策略**。
2. **量化感知训练(QAT)被实证为正确方向**:他们通过生产 4-bit 量化做 QAT——独立印证
   我们"SQ-10 分布上采集/蒸馏"的核心假设(预注册问题 1 的方向先验加强)。
3. **loss 配方公开**:0.85 total-variation(top-32)+ 0.10 KL + 0.15 calibration
   (entropy 不低于 target)、draft positions 1-3、长数据 2× 加权、10000 步;
   Markov head 冻结。**我们 v2 蒸馏的 ema-loss 配方发射前应与这个对照评审**——
   calibration 项是我们没有的成分,防 entropy collapse 的机制值得移植评估。

实测数字(M5 Ultra + inkling-kernels):acceptance per position 长 58.0%/代码 72.0%
(vs intuit 54.5/69.1),生产长上下文 +3.6% tok/s。**注意这些数字是 M5 Ultra/MLX 车道,
不是 M1 Max/strata 车道**——跨车道不可直接比,验收时按我们自己的 canonical 门。


## 2026-12-07 wave83 补充:LoopD/Floodgates 族(候选 E)与 LOON 系统证据

- **候选 E:diffusion/parallel drafting 族**(LoopD 2612.03418 + Floodgates 2611.33896):
  浅 loop + 轻量 LoRA 作为并行块起草器,与 verify 同步执行不占序列步;Ouro-1.4B 上 LoopD
  最高 5.76×、逐位无损、优于 LoopSpec/LoopAhead 每个 bench。与 tarat122/algr 自蒸馏族
  竞争关系:先比起草器成本(LoRA 适配 vs dspark MTP 头)再比接受率。评估在 draft 阶段启动时进行。
- **LOON(2612.05572)**:training-free 移动 NPU 自投机系统,StepPack(跨 round 权重共享批)/RoundKV
  (kernel 原生布局)/TileCheck(输出行内提前否决)四机制全部属于 infra 侧余量——证明 looped 自投机
  的系统余量独立于 draft 模型质量存在,支撑"infra 重构先于 draft 对齐"的用户优先级。

## 2026-12-07 wave90 补充:EcoSpec 进入矩阵(候选 F,跨阶段先行者)

EcoSpec(2607.12696)已独立立项(design/ecospec-port-design.md)——它是唯一training-free
却有 1.62× 端到端实测的 cost-aware selection 方法,且不修改 draft 模型本身,因此在
draft 对齐阶段正式开始前就可以经 infra lane 落地。与本矩阵的关系:

- **与问题 4(selector 余量)正交互补**:oracle/selector gap 是"概率质量"维度的损失;
  EcoSpec 攻击的是"字节成本"维度——即使 selector 完美复制 oracle 概率排序,它依然对
  distinct-expert 字节全盲。两者叠加不冲突:先按 EcoSpec cost 剪枝,再在幸存者里按
  概率选,或联合打分(score = acc_mass − λ·marginal_experts 本身就是联合形式)。
- **与 DSpark++ 免训练增益栈兼容**:DLoop confidence-gating/DMTP/CoPyro 都是概率侧机制;
  EcoSpec 的 cost 信号是独立通道。验收时必须测叠加交互(λ 标定漂移风险记录在
  ecospec-port-design.md §λ)。
- **预注册验收门追加一条**:任何 draft-selection 变更(含 EcoSpec)除 canonical bench 外,
  必须报 **verify-window distinct-expert 字节/step**(INK_TOPK_DUMP 可算)——这是
  cost-aware 类的primary metric,tok/s 是 final metric,两者都要。
- Floodgates/LoopD 复训对比(问题 3)不受 EcoSpec 影响:那是 draft 模型本体的选择,
  EcoSpec 包在任意外层。
