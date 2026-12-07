# wave89 — Prefill pass-skip / loop reduction 训练配方调研（research track D）

2026-12-07。触发：今日实测 decode 侧减 pass 在 M1 Max 永不回本（1-pass/3-pass
decode 成本比 0.843 vs 理论 0.333，per-token 成本被 pass-invariant 权重流式
读取主导）→ 减 pass 的唯一有价值战场是 **prefill**（并行 token 摊薄权重流，
减 pass 直接减算术量）。本文件回答：fixed-3-pass Inkling 如何让 prefill
跑更少 pass、decode 保持 3 pass、且无质量损失。

**先纠正输入简报中的一处数字**：LoopDuet 论文的 prefill-vs-decode 敏感度比
**不是 2.7×**。论文实测的 threshold ratio 是 **2.22（p90 distance）/ 2.15（mean）/
1.11（median）**（Appendix G，44 个 prefill-depth + 28 个 uniform-depth 配置拟合）。
2.7 这个数字在论文里出现的位置是 GSM8K layer-pass ratio 1.52–2.71（算术比，
不是敏感度）。结论方向不变——prefill 确实比 decode 不敏感约 2 倍——但引用
时用 2.22×。

---

## 1. LoopDuet（arXiv 2611.07211，Duke，2026-11-04）— 核心一手证据

URL: https://arxiv.org/abs/2611.07211 （HTML: https://arxiv.org/html/2611.07211v1）
全称 *"Not All Loops Cost the Same: Phase-Dependent Depth for Serving Looped
Transformers"*，Zhixu Du, Yuhan Cheng, Hai Li, Yiran Chen（Duke ECE）。

### 机制（training-free serving，不是训练论文）

- 联合选择 prefill 深度 P 与 decode 深度 S，P ≤ S。**关键工程设计：每个
  prompt chunk 的 endpoint（最后一个位置）永远跑满 S**——因为末位置的 coda
  输出产生第一个 answer token，短答案任务里第一 token 往往就是答案。
  消融：末位置降到 16 而不是 32 loops，Huginn HotpotQA EM 掉 1.74 点
  （vs (32,16)）。这是全论文最便宜的 1.74 点。
- KV 布局：shared/overwrite layout——每次 recurrence **覆盖**同一物理层的
  KV plane，prompt 位置留下的 KV 是它**最后一次被计算的 loop** 的 KV。
  decode 因此不需要执行被省略的 prefill loops 也能 attend 全部 prompt
  上下文。"We evaluate task accuracy under this approximation to
  full-depth context."
- Compact execution：P loops 后 gather 每个 request 的末 query 成 B×d
  tensor，跑剩余 S−P loops 再 scatter 回去——vLLM 实现，不需要新 kernel。

### 实测数字（全部单卡 A100-80GB, vLLM 0.14.1, bf16）

- Huginn-0125 HotpotQA（全量 7405 条）：(S,P)=(32,16) 吞吐 1.822 req/s vs
  均匀 (32,32) 的 0.976，**+87% 吞吐，EM 代价仅 −0.09 点**（33.69 vs 33.79，
  Table A6）。同准确率判据下比最快均匀配置高 19% 吞吐。
- OLMo r32 HotpotQA：(11,4) 51.85 req/s vs (11,11) 24.30，**2.13× 吞吐，
  EM −0.22 点**；(32,8) EM −0.07。
- GSM8K：OLMo r32 (32,4) 准确率 48.29 = (32,32) 完全持平；均匀 (4,4) 42.53
  （−5.76）。**同 prefill 深度下保 decode 深度 +3.18~11.68 点**（三个
  checkpoint 一致）。
- **Amdahl 警告（对我们直接相关）**：GSM8K 长回答 wall-time 比只有
  0.98–1.01，尽管 layer-pass ratio 1.52–2.71——prefill 收益被 decode
  占比稀释。HotpotQA 式长 prompt/短 answer 才是主战场（prompt 占 layer
  applications 99%+）。
- 任务依赖性强：ARC 上 Huginn (14,8) 相对 (14,14) **掉 4.44 点**；
  上下文越长代价越大（Huginn (24,12) 2 段 −0.43 EM vs 10 段 −1.92 EM）。

### 敏感度方法论（Appendix G，可照抄的测量协议）

replay 协议：先用参考深度生成答案，再把 prompt+recorded answer 重跑，
固定 answer token、记录每个 loop 的 hidden state。距离度量
d_i(P;S) = ‖h_i^P − h_i^S‖₂/‖h_i^S‖₂，取 p90。质量判据与 state distance
的分离阈值：**prompt 侧 q.9 ≤ 0.241 时 18/22 配置质量保持，> 0.241 时
19/22 掉质量**；decode 侧阈值只有 ~0.11——同样的状态偏移，prompt 侧容忍度
约为 decode 侧 2.22 倍。这个 replay+threshold 协议**不需要训练**即可用来
给 Inkling 的候选 P 做预筛。

### 对 Inkling 的关键限定（论文不会替你说的部分）

LoopDuet 是 training-free，但它的实验对象 Huginn-0125 和 recurrent-OLMo
都是**变深度训练**的模型（Huginn 训练时随机采样 loop 数）。fixed-R 模型
不在其证据范围内——见下节，loop-count schedules 论文明确证明 fixed-R
训练出来的模型**只在训练深度可用**。Inkling 恰恰是所有 pass 等强度使用
的 fixed-3-pass。结论：**LoopDuet 的方向判断（phase 不对称性存在且大）
适用于 Inkling；其 training-free 属性不适用。Inkling 必须训练适配——
这正是 CED-LoRA 和 passskip-bias 两条本地线存在的理由。**

## 2. UpLoop（arXiv 2610.25004，Ant Group/SJTU，2026-10-18）— 训练配方一手证据

URL: https://arxiv.org/abs/2610.25004 （HTML: https://arxiv.org/html/2610.25004v1）
**简报给的 arXiv id 2603.24024 是错的**——那个 id 是一篇 mmWave 波束对齐
论文。正确的 post-training UpLoop 是 2610.25004（另有一篇 pretraining 版
"Beyond the R=2 Ceiling" arXiv 2610.41720）。

### 配方细节（精确参数化）

- **场景是反向的**：UpLoop 把**非 looped** pretrained LLM（Qwen3-4B Base）
  通过 SFT upcycle 成 looped——我们不是这个场景。但三件套可移植：
- **门**：g^b_{i,r} = σ(s·θ^b_{i,r}) ∈ (0,1)^d，hidden-channel-wise 向量，
  分支 × 层 × loop 各自独立（b ∈ {attn, mlp}），logit scale s=8.0，
  初始化使有效门 = 0.3。pass 1 不动（保持 pretrained 计算）。
  **对照 Inkling：我们已有 forget/message tanh 门（LoopMessageGate），
  passskip 设计在其 logit 上加 pass-count-conditioned bias——机制同族，
  且零初始化等价于"不改变现有行为"，比 UpLoop 的 0.3 初始化更适合
  fixed-checkpoint 适配。**
- **Depth-aware supervision**：ℒ = ℓ_R + 0.3·ℓ_int + 5.0·ℓ_imp，
  ℓ_int = 中间各 loop 的 CE 均值（浅层状态必须可直接被 head 读出），
  ℒ_imp = hinge(ℓ_{r+1} − ℓ_r + m)，margin m=0.05（后一个 pass 必须
  比前一个至少好一点）。**这是"train once serve any depth"的最小配方。**
- **训练规模**：BF16，global batch 128，Muon，约 3000 step，staged
  curriculum（R=1 起步，step 300→R2，700→R3，1000→R4）。结果：20
  benchmark 平均 R=3 比非 looped +6.17 点，且打破 R=2 饱和。
- **KV 复用表（对我们最重要的一张表）**：R=3 时 pass-3 复用 pass-2 的 KV
  （保留自己的 Q/O/MLP）20-benchmark 平均 **−0.03 点**（58.04 vs 58.07）；
  pass-2/3 都复用 pass-1 KV 代价 −2.57。跨 loop KV 相似度实测：1→2 时
  K cosine 0.9656，**2→3 时 0.9907**——相邻 pass 的 KV 几乎相同，越远越不像。
- 外推：R=3 训练的模型推理时跑 R=4（复用 r=3 门）平均 58.55 vs native
  R=4 的 58.70——gated 后 loop 动力学稳定到可以外推。

### 对 fixed-3-pass Inkling 的兼容性判断

UpLoop 本身不可直接移植（它从零造 looped 模型，我们是现成的 fixed looped
模型）。可移植的三件事：(1) hidden-wise sigmoid 门 + logit scale + 小值
初始化的参数化形式——若未来不满足于 scalar/vector bias 可以升级；(2)
**depth-aware supervision 的 ℓ_int 思想**——浅 pass 状态必须保持 decodable，
这正是 prefill pass-2 状态要支撑 decode 的数学化表述；(3) **相邻 pass KV
近似免费的实测证据**——直接支撑下面的 KV-alias 变体。

## 3. Loop-count schedules（arXiv 2611.29704，Kolokolov，2026-11-22）— 约束条件

URL: https://arxiv.org/abs/2611.29704 （HTML: https://arxiv.org/html/2611.29704v1）
46M–110M 参数、2B token、controlled ladder，代码/权重/traces 全开源。

- **fixed-R 训练的模型只在 R 处可用**：fixed R=2 训练从未在任何其他深度
  计算过 loss，超过训练深度后 residual stream **方向几何收敛但 loss 发散**
  （norm 每 pass 涨 ~9%，方向收敛到 output projection 没见过的状态）。
  → Inkling fixed-3-pass 在 R=2/R=1 没有任何质量保证，training-free
  pass-skip 必然崩塌，与引擎注释和本地预期一致。
- **"train once serve any depth"的充要条件**：训练中 R 的采样区间**下界
  不能含 1**。含 R=1（有些 step 单 pass 就算 loss）→ 门塌缩到 0.1–0.5，
  每个额外 pass 退化成小修正；下界从 2 起（{2,3,4} 采样）→ 门保持
  0.6–0.9 全强度，且可在 2 到两倍训练深度任意深度服务，val loss 在最佳
  值的百分之几 nats 内（2.909 vs 参数匹配 plain 模型 2.951；两倍深度只
  退化 0.038 nats）。**对 Inkling 的含义：passskip 训练中 decode 永远跑
  3 pass、loss 永远在全深度 decode 上——恰恰满足"下界不含浅深度"的
  anti-collapse 条件，门塌缩风险不适用于我们的不对称设计。这个论证
  应该写进实验 pre-registration。**
- 门参数化：α = σ(θ)，标量 per-block per-branch（attn/ffn 分开），
  0.5 初始化（θ=0），weight decay 豁免。
- **Static KV（pass-1 的 K/V 被后续所有 pass 复用）代价 0.012–0.026 nats**
  （表 4，所有 regime），且使 per-token iteration 一致收缩（ratio 0.7–0.9）、
  推理 cache 减半。训练吞吐只涨 2–8%（head 主导 FLOPs）——**但在推理侧
  cache 减半是真收益**。注意代价是"token 失去读彼此 refined state 的能力，
  需要该能力的任务未测"。

## 4. 2026 不对称深度/早退的其他证据

- **POP/SwiftKV/SPEED 谱系**（LoopDuet 引用 [31][52][50]，标准 transformer
  的 prefill 早退）："decoding is more sensitive to reduced computation
  than prefilling" 是被反复验证的 asymmetry。SwiftKV 蒸馏 Q/K/V projection，
  POP training-free 但保守，SPEED 砍掉 deep-layer KV 需微调——三者在
  **物理层**维度做的事 = LoopDuet 在 **loop** 维度做的事。Inkling 的对应
  物明确是 loop 维度。
- **GLM-5.4（本地 wave39/40 已核实，z.ai/blog/glm-5.4）**：pass-2 attention
  = 复用 pass-1 的 DSA sparse index + 128-token 局部窗——旗舰 loop 模型把
  **跨 pass 不对称**直接架构化，且 per-pass gate 控制 residual 写入强度。
  对 prefill pass 不对称没有直接论述，但"pass 之间本就不需要对称"是
  旗舰级设计公理。权重未开源，细节不可核实。
- **CED-Loop（arXiv 2612.07005，wave87 已 MONITOR）**：looped decoder +
  单一全局 KV 跨 iteration 复用，train-from-scratch 不可移植，但"单份
  跨 pass KV 可训练且 serving 有效"是同方向第二份证据。

## 5. 综合：Inkling 实验设计（pre-registered spec）

### 5.1 机制选择：在哪些参数上调制

**主路径不变，且被本次调研加强**：pass-count-conditioned controller bias
（本地 `research/prefill-passskip-design.md` + `passskip/train_passskip_cloud.py`，
已 py_compile 未上 GPU）——bias 加在现有 forget/message tanh 门的 pre-tanh
logit 上，n_cond ∈ {0,1,2} 按 prefill pass 数条件化，1.33M 参数，推理零新增
ops。三个调研增量要吸收进去：

1. **Endpoint 修正（LoopDuet 最便宜的 1.74 点）**：部署现实中 prefill 末
   位置也只跑 N pass（INK_PREFILL_PASSES 对整个 prompt 生效），而 LoopDuet
   证明末位置跑满深度值 1.74 EM。两个选项：(a) 引擎侧把每个 prefill chunk
   末位置单独跑满 3 pass——成本是每 chunk 一个位置的 2/3 extra pass，
   约 1/L 的 prefill 开销，几乎免费，但需要引擎改动；(b) 训练就按部署
   现实（末位置也浅）适配，把 endpoint 损失吃进去。**预注册建议：v1 先按
   (b) 部署忠实训练（训练协议已经是这样的），测量 endpoint 归因——把
   gsm8k 第一 answer token 的 CE 单列——若第一 token CE 退化显著大于
   后续 token，再立项 (a) 的引擎改动。** 这是数据驱动决定，不是预先设计。
2. **ℓ_int 式中间监督不需要**：UpLoop 需要它是因为浅 loop 状态要直接被
   head 读；我们的浅状态只出现在 prefill（永远不被 decode head 直接读），
   decode 全是 3-pass。本地设计"loss 只算 answer 段"已经是正确的不对称
   版本。**不要加 prompt 段 CE**（本地设计文档论证一致）。
3. **anti-collapse 论证**：loop-schedules 论文的塌缩机制（loss 在浅深度
   上计算 → 门塌缩）在我们设计中不存在——loss 永远在 full-3-pass decode
   上。bias 容量小（1.33M vs checkpoint 全量）+ 零初始化 + 主干冻结，
   塌缩通道被三重关闭。写进 pre-registration 作为风险分析。

### 5.2 KV-cache-per-visit 交互（核心问题：decode 读哪个 pass 的 KV）

事实链（本地已审计）：Inkling 是 depth-indexed per-visit KV——每个 pass
写自己的槽（pass-1: ids 24–35，pass-2: ids 36–47）。浅 prefill 不写的槽
保持**精确的零**（Metal alloc memset 0），decode pass-2/3 attention 读到
q·k=0 → softmax 分母膨胀 + 零 value 无贡献 + conv taps 读零。与 LoopDuet
的 overwrite-shared layout 不同，我们没有"自动留下最后计算的 KV"的福利。

三条路线，按工程量排序：

- **路线 Z（零面训练，现状设计）**：接受零面作为固定输入条件，bias 训练
  decode 各 pass 在被衰减的 prompt 上下文上的利用方式。零引擎改动。
  风险：零面是病态面，bias 容量（1.33M 向量）能否完全补偿未定——这正是
  probe 要测的。
- **路线 A（KV-alias，调研新增候选）**：prefill 结束时把 pass-1（或 pass-2）
  已计算的 KV **拷贝/别名**进被跳过 pass 的槽位。证据支持：UpLoop
  KV-share(3←2) 平均 −0.03 点；loop-schedules static-KV +0.012–0.026
  nats；跨 pass K cosine 0.99（相邻 pass）。引擎成本：12 loop 层 ×
  prompt 长度的 KV memcpy，O(L·d_kv) 一次性，相比省掉的整 pass 计算
  微不足道。**质量先验显著优于零面**（alias 的 KV 是真实内容，只是不是
  该 pass 自己算的；零面的 q·k=0 是结构性破坏）。缺点：要动引擎 +
  训练协议的 cache 手术从"写零"改成"拷贝前一 pass KV"。
- **路线 H（混合）**：cold prefix 走 alias，hot tail（最后 W 个 token）
  在 prefill 就跑满 3 pass——借鉴 CED-LoRA cold/hot 分层。工程量最大，
  v1 不做。

**预注册决定：v1 probe 两臂并行——arm-Z（零面，现行 payload 原样）与
arm-A（alias 面，训练侧手术改一行：把零替换为 detach 的前一 pass KV；
引擎侧改动另行立项）。同一 bias 参数化、同数据、同步数，gsm8k answer-CE
+ first-token-CE 分位数对比。alias 几乎必然更好（先验来自两篇论文），
arm-Z 的价值是隔离"零面本身有多少可训练补偿空间"——若 arm-Z 也能打平，
则连引擎 memcpy 都可以省掉。**

### 5.3 数据规模与训练配置

- 先例：CED-LoRA 两阶段 LoRA 45M token（ISEEKYAN/wave84，冷前缀 pass-3-skip
  在 Inkling 上已被社区验证可行——**注意 CED-LoRA 改的是架构+KV 压缩，
  我们的 controller-bias 不动架构，两者正交可叠加**）。
- probe 规模（go/no-go 用）：1000 step × 2 行/step × ~1k token/行 ≈
  **2M token**，Kaggle 9h 窗口内（本地设计估算 5–7.5h，偏紧，建议先行
  1000 步）。probe 的目的不是收敛，是回答"bias 能不能动这个面"。
- 全量（probe 通过后）：按 CED-LoRA 先例 **45M token 量级**，n_cond 采样
  分布 {N=1: 0.35, N=2: 0.35, N=3: 0.30} 保持，N=3 腿锚定全 pass 条件
  （防 catastrophic forgetting of the deployable-at-N=3 behavior）。
- `--init-bias-from ctrlgate_adapter.pt` 统一训练（设计文档选项 A）——
  避免两个 additive bias 的 pre-tanh 干扰无归属。

### 5.4 Go/No-go 测量（预注册判据）

按重要性排序：

1. **probe go/no-go（1000 步后）**：gsm8k answer-only CE，n_cond=1（prefill
   只 1 pass）条件下，bias 训练后 vs 零初始化 bias 的 CE 差 ≥ 0.1 nat
   **且** n_cond=2（full）条件下 CE 不退化超过 0.02 nat（兼容性锚）。
   达不到 → bias 容量不够，升级到 LoRA-on-gate-proj 或直接判 REJECT。
2. **全量 go/no-go（45M 后）**：engine 实测（INK_PREFILL_PASSES=1/2）——
   gsm8k 准确率相对 INK_PREFILL_PASSES=3 掉 ≤ 1 点（对照 LoopDuet 的
   −0.09~−0.22 水平；Huginn ARC 的 −4.44 是任务依赖警告，gsm8k 是我们
   的 canonical）；q54 canonical 全套不退化超过 noise floor。
3. **速度验证（必须实测，不许外推）**：M1 Max prefill tok/s at N=1/2/3，
   prompt ∈ {512, 2048, 8192}。prefill 是并行权重摊薄区，理论期望接近
   算术比 N/3——但 MoE expert 流式和 conv 态有固定成分，**实测前不信
   任何比例数字**（decode 侧 0.843 的教训就是这项目存在的理由）。
4. **诊断性测量（照抄 LoopDuet Appendix G，不需训练）**：replay 协议测
   Inkling 的 d_i(P;3) 距离分布——若 p90 距离在 N=2 时就远超 0.24 阈值
   类比值，预示 bias 适配难度大；这是 probe 之前就能做的零成本预筛，
   **建议排在 GPU 排队之前**。

### 5.5 与 decode 侧结论的一致性检查

本方向不违背今日实测：decode 保持 3 pass，per-token decode 成本不变；
省的是 prefill 算术量（权重流被 L 个并行 token 摊薄，减 pass 直接减
attention+FFN+expert 计算）。收益大小取决于 workload 的 prompt/decode
比——LoopDuet 的 Amdahl 分析直接适用：gsm8k 式长生成场景收益小，
长 prompt 场景（RULER、长文档、agent 上下文）收益接近理论。M1 Max
单用户场景 prefill 占 TTFT 全部——**TTFT 就是收益本身**。

## 6. Verdict

**ADAPT**——方向被三篇一手证据独立支撑（phase asymmetry 存在且 ~2×、
固定深度模型必须训练适配、相邻 pass KV 近似免费），但 LoopDuet 的
training-free 属性明确不可移植到 fixed-3-pass Inkling。具体含义：

- **不新立项**：本地 `prefill-passskip-design.md` + `train_passskip_cloud.py`
  已经是正确方向的本任务实现，本次调研是对它的增强而非替代。
- **吸收三个修正**：(1) arm-A（KV-alias）并行臂加入 probe，质量先验显著
  优于零面；(2) first-token CE 单列作为 endpoint 效应归因测量，决定是否
  立项引擎 endpoint-at-full-depth 改动；(3) anti-collapse 论证 + replay
  距离预筛写进 pre-registration，replay 预筛排在 GPU 排队之前。
- **不做的**：不加 prompt 段 CE（UpLoop ℓ_int 不适用），不做 cold/hot
  混合（v2 候选），不动 decode 任何 pass（已被实测否决）。
- CED-LoRA（社区已验证）与本线正交：它做架构手术+KV 压缩，我们做
  gate 面适配，叠加无冲突，但叠加实验等单线各自 canonical 通过后再说。

### 风险登记

- bias 容量不足（1.33M 向量修病态零面）→ probe 判据 1 就是为此设的；
  若失败升级路径是 LoRA-on-gate-proj（CED-LoRA 量级）。
- 任务依赖性（ARC 类任务 prefill 深度敏感，Huginn −4.44 点）→ canonical
  必须含非 gsm8k 任务；若 gsm8k 过而 ARC 类掉，判决降级为"按任务类型
  服务器侧可选开关"而非默认开启。
- 长上下文代价放大（LoopDuet: 2 段 −0.43 vs 10 段 −1.92 EM）→ 全量
  go/no-go 必须在生产 prompt 长度分布上测，不只是短 prompt gsm8k。

## 引用

- LoopDuet: https://arxiv.org/abs/2611.07211 (v1 HTML https://arxiv.org/html/2611.07211v1)
- UpLoop (post-training): https://arxiv.org/abs/2610.25004 (v1 HTML https://arxiv.org/html/2610.25004v1)
- UpLoop (pretraining companion): https://arxiv.org/abs/2610.41720
- Loop-count schedules: https://arxiv.org/abs/2611.29704 (v1 HTML https://arxiv.org/html/2611.29704v1)
- CED-Loop: https://arxiv.org/abs/2612.07005
- 本地：`research/prefill-passskip-design.md`、`research/passskip/train_passskip_cloud.py`、`research/wave84-scan.md`、`research/wave87-fresh-scan-2026-12-07.md`、`research/glm54-loop-architecture.md`
- 注：简报中 UpLoop 的 arXiv id（2603.24024）指向一篇 mmWave 波束对齐
  论文，系误植；正确 id 为 2610.25004。LoopDuet 敏感度比为 2.22×（p90）
  而非 2.7×。
