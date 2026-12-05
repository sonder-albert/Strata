# wave54 deep-dive — Floodgates 论文精读 + looped-spec-decode 家族全景(探针前备战文档)

日期: 2026-12-04。定位: 为 INK_FG_PROBE(commit 077d69943,队列 fg-probe-full/nd1)的判决解读提前备料。判决门已冻结(探针设计文档 §2): h1<0.36 CLOSED / 0.36-0.60 GRAY / >=0.60 ACTIVE。本文档在探针出数前冻结 ACTIVE/GRAY 两分支的 payload 设计,跑后只做填空,不做设计移动。

前置阅读(不重复): `research/floodgates-analysis.md`(机制+门A/B 实测)、`research/floodgates-maskrow-probe-design.md`(探针工程)、`research/wave54-floodgates.md`(R=2 成本判决与四件可迁移物)。本文档的补充面: 论文数字全表、对照公平性审计、官方代码核验、ACTIVE/GRAY payload、上游状态扫描。

标注约定: [论文] 作者声明 / [代码] 官方 repo 源码事实 / [实测] 我方 Inkling 测量 / [推断] 分析外推。

---

## 1. 论文关键数字(备查全表)

### 1.1 主结果(Table 1/2 抽取,A100 bs=1,greedy,括号内 tau)

| Model | R loops | Floodgates speedup | 最佳对照 |
|---|---|---|---|
| Ouro 1.4B | 4 | 5.04x GSM8K (t7.5) / 4.69x MATH-500 | 2.77x LoopSpec |
| Ouro 2.6B | 4 | 5.56x GSM8K (t8.2) / 6.04x MATH (t9.0) | — |
| Ouro 1.4B Thinking | 4 | 3.70x GSM8K (t5.6) | — |
| Ouro 2.6B Thinking | 4 | 同量级(Table 2) | — |
| Rec. Llama 3.2 | 32 | elastic E=24: 5.2x @32 loops,7.4x @64 | — |
| Rec. TinyLlama | 32 | 同族 ~5x | — |
| Huginn 3.5B | 32 | elastic: 4.6x @32,6.9x @64 | — |

宣称上限 7.5x 仅出现于 32-loop 模型 + elastic drafting(24 个额外 pretrained-loop pass)。**4-loop Ouro 上 E=0 全胜,E=1 全面变慢**(Table 8 无例外)——elastic drafting 是 R 很大时的专属工具,与 Inkling 无关。[论文 Table 1/2/8]

### 1.2 训练配方(Table 7,全模型同配方,只 k/steps 有别)

| 项 | 数值 |
|---|---|
| LoRA rank | 64(ablation rank-32 更差) |
| 挂载面 | shared block 全部 attn(q/k/v/o)+FFN(gate/up/down) 投影;prelude-core-coda 结构另加 input projection |
| 零初始化 | adapter + mask embedding m 均零初始化 → 训练起点=无 drafting 行为,lossless 由构造保证 |
| 参数量 | 30.8M(TinyLlama)-121.1M(Ouro 2.6B);Ouro 1.4B 60.6M |
| 数据 | target 模型 greedy 自生成,4 域: GSM8K train 7,473 + MATH train 7,500 + CodeSearchNet 3,000 + FineWeb-Edu 4,000 约 22K 序列(thinking 模型 9.5K) |
| 采样 | 每序列均匀 64 锚点 x k=12 mask slot(thinking k=8);不同锚点 slot 互不 attend;一次 frozen forward 出全序列 deep cache |
| loss | slot j 预测 x^{t+j},权重 w_j 正比 e^{-(j-1)/4} 归一化 |
| 优化 | AdamW(0.9,0.95) wd0,lr 4e-4→4e-5 linear,warmup 100,clip 1.0,batch 8 序列;32K steps(thinking 16K) |
| 成本 | **3.8-14.7h 单卡**(H100/H200/B300):Ouro 1.4B 6.3h@H200,Ouro 2.6B 9.2h@B300,Huginn 14.7h@B300 |

### 1.3 ablation(Table 15,Ouro 1.4B,8K steps,default t=7.69 GSM8K)

| 变更 | 效果 |
|---|---|
| k=12→16 mask | t 7.69→**8.26**(接受涨,行数成本也涨) |
| +Markov head(rank-128 logit bias 条件于前一 draft token,借自 DSpark) | t 7.69→**8.00** GSM8K,6.46→6.98 MATH,最高吞吐 482 tok/s |
| k→8 / rank→32 / 16 锚点 / mask 换随机噪声 | 全部 t↓ 且吞吐↓(噪声代替可学习 mask 这条最关键:mask embedding 本身是必要容量) |

### 1.4 关键反直觉事实(本文档最重要的输入)

**未训练状态下 deep cache 不是免费午餐,方向依模型而反**(Figure 4 + §4.1):

- 32-loop 模型: untrained 单 loop 读 first-loop cache 一致率 86-88%,读 final-loop cache 升到 93-94%(Huginn 41%→70%)。
- **Ouro 1.4B(整体堆栈 4 loop): 读 first-loop cache 88%,读 final-loop cache 暴跌到 33%**——"Ouro 综合征":整体循环模型的第 1 loop 没学过读 final-loop 的 KV。
- 训练后反转: Ouro deep-cache 条件比 first-loop 条件多接受 0.5-1.5 token/step,快 11-22%;Rec. Llama 快 10-32%(Table 4)。

**Inkling 的实测坐标**: 门 B n=670 已测出 rR_agree=0.9537 / r1_agree=0.8299,deep cache 全程 0.91+,**Inkling 不患 Ouro 综合征**——fixed-3-pass + attn_res 架构让 deep cache 可读性显著好于 Ouro(注意门 B 测的是"当前位一致"而非"跨位外推",后者才是探针 h1 测的东西)。[实测 floodgates-analysis.md]

**但门 A 已死**: pass-1 hidden 对未来 token 的线性可预测性(ridge cos 0.24-0.35)远低于 persistence 基线(0.68-0.74)。信息在 cache 里 ≠ 提取免费;LoRA 要买的恰是"跨位提取"能力。这是 h1 先验落灰色区的原因。[实测 floodgates-gatea.md]

---

## 2. 与 DFlash/MTP 类外置草稿的对比公平性审计

结论: **论文的 DFlash 对比是公平的,但对 Inkling 不可直接引用**,原因有三。

1. **同数据同步数**: 独立 drafter 对照(EAGLE 1-layer 56M / 4-layer 210M / DFlash 5-layer 278M)与 Floodgates 用相同四域数据、相同 32K steps 训练,DFlash 用作者自己的 optimizer settings——不是弱化稻草人。Table 3: Floodgates 单 loop 5.48x vs DFlash 4.32x,参数量 61M vs 278M。[论文 §4.2/7.4]
2. **但对照跑在 Ouro(R=4, all-depth-trained)上**——Floodgates 前提最强的模型。论文自己承认(Figure 3):全深度监督使 shallow loop 有外推压力。Inkling fixed-3-pass **无 all-depth 监督**,pass-1 从未被训练去预测——这使论文 acceptance 数字对 Inkling 是不可达上界。
3. **成本分母不可比**: 论文里单 loop = 1/R 个 decode step,R=32 时 drafting 几乎免费,R=4 时 25%。Inkling R=3(生产)单 pass = **33%** 个 step,elastic drafting(E=24 贡献了全部 7.5x 级数字)在 R=3 上死透(E=1 就 +33%)。wave54-floodgates.md 的裸移植死刑判决同族延续——**唯一让等式翻盘的架构事实是 merged-verify:mask 行作为 verify forward 的额外 row 共享权重流,边际成本是 row 级(~1.4ms/row,M1 Max D-cut 实测口径)而不是 pass 级**。这是 Inkling 移植相对论文成本模型的结构性优势,也是探针挂在 merged-verify 内的根本原因。[推断,基于 SKILL D-cut 经济学]

**树 vs 链**: Floodgates verify 用线性链(非树),高 batch 用概率连乘 pi 选 slot 子集(式 7)。与我方 tree+spec 不冲突,链条口径下 acceptance 数字可直接比。

---

## 3. 分支 payload 设计(判决门冻结后的两路预案)

### 3.1 如果 ACTIVE(h1 >= 0.60):训练 payload 设计

前提解读: h1>=0.60 意味着未训练 mask 行已接近训后 DFlash2 的 pos1 命中(~60% 口径),LoRA 只需 refinement。训练 ROI 成立的条件是 merged-verify 内 row 边际成本 << 独立 drafter forward。

**payload 配置(映射论文配方到 Inkling 几何)**:

| 项 | 设计 | 依据 |
|---|---|---|
| LoRA 挂载面 | looped core(L6-17 物理层)x 全部 attn(q/k/v/o) + expert FFN(gate/up/down) 投影;**含 prelude/coda 侧的 input-projection 等价物**(Inkling 有 attn_res/message 融合层,对应论文"input projection 也加 adapter"条款) | [论文 §7.2] 无裁剪证据——ablation 显示 rank/挂载面缩水直接掉 t |
| rank | **64 起步,32 作 cheap-leg 对照** | 论文 ablation rank-32 差于 64;但门 B 显示 Inkling 起点高、refinement 任务可能更浅,两条腿成本差 2x,值得并行评估 |
| k(mask 数) | **8**(对齐 thinking 模型;Inkling 是 reasoning 型),第二变体 12 | [论文 Table 7] thinking 系全部 k=8 |
| Markov head | **必须含**(rank-128 低秩 logit bias 条件前一 draft) | 论文 Table 15 最高吞吐配置;我方 dspark 已有 rank-256 recurrent Markov head,机制同源、训练基建可复用 |
| 数据 | target 模型 greedy 自生成 ~22K 序列: GSM8K train + MATH train + 代码 + 散文四域。**run9/INK_TAPDUMP rollout harvest 管线已有的东西**——run9/10/11 think_ids 轨迹直接是第一域 | [论文 §7.2] 自生成是硬成分(门 A 已证 off-policy 线性通道不存在);wave54-floodgates.md 三源确认 |
| 采样/loss | 每序列 64 锚点 x k slot,w_j 正比 e^{-(j-1)/4};frozen bf16,adapter fp32 | 照抄 [论文 §7.2] |
| 优化 | AdamW lr 4e-4→4e-5,32K steps 主 run(thinking 变体 16K 先行) | 同上 |
| 成本估计 | Inkling 26.9B total / 3.5B active:forward 成本约 Ouro 2.6B 的 2-3x;rank-64 x 12 物理层 x 7 投影参数量估 **80-130M**;32K steps x batch 8 x 64 锚点,**A800 80G 估 15-30h**。[推断] 省钱点:论文 14.7h@B300 是 Huginn(非 MoE);须先测 baseline step time 再外推 | — |
| SQ-10 偏差审计项 | 训练用 bf16 HF 权重,部署是 SQ-10 pack:同一 adapter 需配对测 hf 自评 vs strata SQ-10 实跑 acceptance | 我方独有,论文无此问题 |
| 验收门 | 训后 merged-verify 内实测 tokens/step >= DFlash2 同流量 t + 15% 才替换(否则 278M 成熟路线不该被 100M 新路线替换——替换理由只能是 row 成本优势兑现) | 预注册,防挪动 |

**排期纪律**: 即使 ACTIVE 也排在 ctrlgate/engram/D-cut 收尾之后——draft 对齐在路线图最后(floodgates-analysis.md 既定)。探针 ACTIVE 只解锁"训练评估文档"撰写,不自动点火训练。

### 3.2 如果 GRAY(0.36 <= h1 < 0.60):layer-depth 变体设计

灰色区含义: 信息部分可读但提取不稳。探针设计文档已定第一动作(attention tap 分层诊断),此处补全诊断后的分层变体矩阵:

**变体 0(零成本,先行)**: probe 行 attention 质量分层——tap dump 离线分析 probe 行在 loop 各层的 attention 分布。
- 失败集中在上层(pass 尾部层): 信息进了 cache 但读出投影不匹配 → LoRA 上限高,训练评估排**队尾**(非队首)。
- 全程均匀失败: 跨位动力学根本不在,LoRA 要从零构建(门 A 同款结论) → **关闭**,按 CLOSED 处理。

**变体 1(pass-数缩减 drafting,成本换接受率)**: draft 行不跑完整 core,在 verify forward 的 pass-1 阶段读出。成本约 0(行已在 verify 里),但读的是 pass-1 浅层状态——Inkling pass-2 logits 一致率 ~2% 已给免训练死刑。此变体**只有配合 LoRA 才有意义**,退化为 ACTIVE 的 cheap-leg;独立无价值。LoopD 的 low-rank 适配同族。[推断]

**变体 2(深度分层 mask,k 递减)**: 近端 slot(pos+1/+2)给行,远端 slot(pos+5..8)接受率指数衰减、不给行——k 8→4,行数成本减半,观察 t 损失曲线。论文 ablation 只有 k=8/12/16 的 acceptance 侧没有成本侧(Inkling 行成本结构不同)。纯 engine 侧实验,零训练。[推断]

**变体 3(elastic 等价物核查)**: Inkling 无 elastic drafting(R=3,E=1 成本 +33%),唯一近似是**verify 自身免费更新**:被接受 token 在 verify forward 里过全深度,其 deep cache 免费喂下一轮 probe——merged-verify 里已自动成立,非新工作。列出以示已考虑。[推断]

**GRAY 判决输出**: 变体 0 诊断 + 变体 2 成本曲线(均可纯 engine/离线完成),据此决定"训练评估排队尾"还是"关闭写死刑记录"。**不允许**在 GRAY 状态直接点火训练——灰色区 LoRA 倍率未知,训练 ROI 不成立。

### 3.3 如果 CLOSED(h1 < 0.36)

按探针设计文档 §4: Floodgates/LoopD 同族关闭,写入 SKILL 死刑记录;门 B 的 deep-KV 高一致率(0.9537)重新解释为 ctrlgate kv-remap 训练方向的证据,不再作为投机解码资产。LoopD 一并死亡的原因:其 shallow-loop+low-rank 适配前提与 Floodgates 相同,免训练基础不存在时适配成本只会更高。

---

## 4. 上游扫描(2026-12-04,全部实证)

### 4.1 Floodgates 官方代码: **已存在**

`github.com/MisakiTaro0414/floodgates`——Apache-2.0,非 fork,含完整 `train.py` / `floodgates/`(engine+drafter)/ `baselines/`(LoopSpec/WaveFront/DAS 复现)/ `datagen/` / `traces/`,pushed 2026-11-26。wave53 的问题"2611.33896 有官方实现吗"答案: **有,且结构完整可抄**。ACTIVE 分支若启动,数据生成与 loss 实现可直接对照移植。[代码,本地 clone ~/dageno-modelbench/research/floodgates/repo/]

### 4.2 vllm PR #69028: **已 merged(2026-11-21)**

`[Model] Add Inkling 2 Mini`——`loop_share_cache` 不是独立 PR,是该 PR 内 varloop checkpoint 的 hf-override 选项(`loop_num_passes: N, loop_share_cache: true`,fixed-loop checkpoint 被拒绝)。关键运行事实:

- **vllm 官方路径 DSpark 实测**: GSM8K 97.0% @ mean acceptance length **3.58**(TP1, GB200);DSpark validation 全套通过。
- 3.58 acceptance length 说明 DSpark 机制在官方引擎工作正常——我方接受率差距在 engine/量化/tap 侧而非机制死刑,与 wave53-draftalign 的 P0 归因测试互为输入。
- "DSpark requires the checkpoint's pass count"——fixed-3-pass 语义 vllm 与 strata 一致。

### 4.3 家族全景状态(12-04 快照)

| 项目 | 状态 | 判决 |
|---|---|---|
| LoopSpec(kaist-flexml-lab/loopspec) | 官方 repo 存在但 **9-24 后无更新**,SGLang-recurrent 修改版 | WATCH 不变。论文对照数字可引用,工程无新物 |
| SpecLoop(arXiv 2512.02830) | **至今无代码**,GitHub 同名 repo 全是无关 agent 工具 | WATCH 降级风险:下一 wave 仍无代码则按 abstract-only 处理 |
| LoopD(arXiv 2612.03418) | abstract-only,零复现,无官方 repo | WATCH。与 Floodgates 同前提,fg-probe 判决对其同样有约束力 |
| z-lab/dflash | 最新 12-02:PR #183(hybrid-target Gated DeltaNet partial-acceptance rollback + conv-short-block 修复 + MLX block-8 确认) | 已入库(wave53);rollback 独立验证 INK_SPEC_DEFER_REPAIR |
| 2DSD / DLoop | 官方 repo 存在,11 月底小幅更新,无 looped-MoE 新内容 | 背景条目 |
| Shallow Training Deep Gains(2612.03067) | 浅深度 reward 训练收益传播到深 pass | 直通可用(wave56 已收):ACTIVE 训练启动后可考虑浅深度 rollout 降本,**顺序不能反**(先训 adapter) |

---

## 5. 与既有判决的关系(不覆盖,只对齐)

- wave54-floodgates.md 的"R=2 裸移植死刑"**不变**——ACTIVE 路径不是裸移植:它依赖 merged-verify 的 row 成本结构(论文成本模型里没有的东西),这正是需要探针而非纯纸面判决的原因。
- floodgates-analysis.md 的 GO(有条件)**不变**——本文档是其"训练评估"部分的展开预写。
- draft 对齐排期在路线图最后的纪律**不变**——ACTIVE 解锁文档,不点火车。

## Cross-links

`floodgates-analysis.md` / `floodgates-gatea.md` / `floodgates-maskrow-probe-design.md` / `wave54-floodgates.md` / `wave56-survey.md` §A1(LoopD)§A2(浅深度训练)§A4(SpecLoop 实证) / `wave53-draftalign.md`(P0 归因)
