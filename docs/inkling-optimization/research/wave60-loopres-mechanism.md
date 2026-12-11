# Wave 60 机制精读:LoopRes(2611.31094v3)+ Final-Loop Mixtures(2612.04683)对 Inkling 跨-pass 通道的裁决依据

日期:2026-12-05。性质:只读调研,未改代码、未动 GPU/eval 队列/screen 进程。两篇均从 arxiv.org 官方源复核(arXiv 编号、版本、日期与 PDF 一致)。
标注约定:**[原文]** = 论文明写;**[代码]** = 官方仓库;**[本地]** = 我们仓库/引擎档案;**[推断]** = 我的分析。

## 证据快照

| 来源 | 标识 | 本地快照 |
|---|---|---|
| LoopRes 论文 v3 | arXiv:2611.31094v3,提交 11-23,v3 修订 12-03,18 页 | `~/dageno-modelbench/research/loopres-sources/loopres.pdf` + `loopres-pages.txt` + `loopres-abs.html` |
| LoopRes 代码 | github.com/NUS-HPC-AI-Lab/LoopRes,**已开源,MIT License**,含 README/kernel/train/eval 线索(论文首页明写链接)[原文+代码] | 网页快照核验(未 clone) |
| FLM 论文 v1 | arXiv:2612.04683v1,提交 12-02,38 页 | `flm.pdf` + `flm-pages.txt` + `flm-abs.html` |
| FLM 代码 | 全文无仓库链接、无 release 声明,**未开源**[原文] | — |
| 对照档案 | molt-adaptation-analysis.md(含 12-03 勘误)、glm54-techreport-audit.md | strata-fork / dageno-modelbench |

---

## 1. LoopRes 精读(arXiv:2611.31094v3)

### 1.1 机制精确描述 [原文 §2.2/2.4,Fig.9 伪代码]

LoopRes 把 AttnRes(Kimi Team 2026 的 block 级 attention residual)搬进 Huginn 式 prelude/core/coda 循环结构的 **core** 内:core 层分 B=2 个 block,每个 sub-layer 的输入不是残差流,而是对**源集合**做 softmax 加权混合,源 = prelude 输出 p + 之前各 loop 的各 block 输出 + 本 loop 已完成 block 输出 + 当前 block partial sum。prelude/coda 保持普通残差流。两个关键改动:

1. **loop-aware key 初始化 [原文 §2.4]**:每个源配一个可训练向量 `k_loop`,per block per loop,`初始化 N(0,I)`;打分 = `q_loop·k_loop + q·RMSNorm(v_s)`,两个 query(q_loop 与 content q)**都零初始化**,使每个 sub-layer 从均匀权重起步。loop-aware key 的双重作用:(i) 按结构坐标区分同一层的不同 iterate;(ii) 被直接优化,连接模式不必再通过 hidden state 间接调整——解决"query norm 在微调前 1/3 就收敛、之后内容 key 来不及分化"的 early-convergence 问题(Fig.3c)。**注意 loop-aware key 是 per-token 无关的结构先验,content key 才携带逐 token 信息。**
2. **residual window W**:每层只读最近 W 个 loop 的 block 输出,老 loop 整块丢弃(Fig.9 L34-36)。三重作用:禁止跳到遥远 loop(消除 shortcut)、防止源积累稀释当前 loop 权重、把开销 cap 在 `(W+1)B+1` 个源。

### 1.2 residual window 宽度消融 [原文 Table 5/Table 10]

Qwen3-1.7B-Base,7 benchmark 平均(2×/4× compute):

| 变体 | 2× compute | 4× compute |
|---|---|---|
| **LoopRes(W=1,完整)** | **55.8** | **57.8** |
| Huginn+AttnRes(裸) | 53.9(−1.9) | 55.0(−2.8) |
| W=2 | 55.2(−0.6) | 57.5(−0.3) |
| W=3 | — | 57.7(−0.1) |
| 仅 loop-aware key | 54.9(−0.9) | 57.5(−0.3) |
| 仅 content key(=W=1 的 AttnRes) | 54.9(−0.9) | 55.8(−2.0) |

判读:W=1 全胜,窗口越大越差但幅度小;**关键交互是"仅 content key 在 4× 下崩到 55.8(=裸 AttnRes 水平)"而"仅 loop-aware key 在 4× 下几乎无损(57.5)"**——loop 越深,iterate 内容越相似,结构 key 成为区分 pass 的主通道。Shapley 分解证实:loop-aware key 贡献 87-90%(loop 3)/84-87%(loop 7)的源选择,content key 只占 10-16% 但提供逐 token 自适应(简单 token "But/Wait" 偏浅层输出,数字/数学符号偏深层)[原文 Fig.7/8]。

### 1.3 pass-skip 正例机制的具体消融——**结论是否定的,而且是本文最硬的负面证据** [原文 §1/2.3,Fig.3e]

wave59 期望的"pass-skip 训练侧正例"在精读下**不成立,方向相反**:

- 现象:裸 AttnRes 下"attend 全部早期 loop"确实让层跳过中间 loop——穿过全部 loop 的路径权重占比从 loop-3 的 33.7% 掉到 loop-7 的 **0.05%**,最可能的路径根本不经过后期 loop[原文 Fig.3e];
- 作者的判决:这是**问题不是特性**——"suggesting that deeper loops add little effective depth",于是他们**用 window 强制禁止跳过**,W=1 全胜证明禁止跳过是对的;
- 唯一正向的"逐 token 深度自适应"证据是 content key 的微观调节(难 token 偏深源),**不是 loop 级跳算**,且论文把 adaptive loop depth 只列为 future work[原文 §5]。
- 附带证据:loop 加深增益饱和,L=5(3×)56.8、L=7(4×)57.8、L=11(6×)56.8 平台期[原文 Table 11]——串行深度的边际收益快速递减,与 FLM 的核心观察互相印证。

### 1.4 训练成本 [原文 §3.1/A.4/Table 2/C.3]

- 配方:12,000 步 × batch 16 × seq 16,384 packing ≈ **3.1B tokens**[推断:16×16384×12000=3.146B,与正文"totalling 572K samples and 3.1B tokens"吻合],AdamW lr 3e-5 cosine,全参数微调 Qwen3-1.7B-Base(数据为 Qwen3-8B 蒸馏的数学/代码 thinking 回复);12k 步的 LoopRes(2× 推理算力)对比 24k 步 SFT(等训练算力对照)仍 +12.6 vs +6.3 avg[原文 Table 15]——**收益不是"训练算力多"的伪影**。
- 机制开销:训练 step time **+4.8%**、峰值激活显存 **+0.7%**(16k seq,fused Triton kernel);loop-aware key 本身"近乎免费";**naive PyTorch 实现 +54.9% 时间 +47.5% 显存**——fused kernel 是必需品不是优化[原文 Table 2]。
- 规模外推:Qwen3-4B/8B/30B-A3B(MoE!)2× compute 分别 +9.2/+8.6/+5.5 avg 点,Llama-3.2-1B +5.4、Qwen3.5-2B +12.0——**含一个 MoE 受试者,跨三家族成立**[原文 Table 3/6]。
- token 效率:每题输出 token 数比 SFT 少 15.1%,每个正确答案少 36.4%[原文 Table 4]。

### 1.5 开源与局限

- **已开源**:github.com/NUS-HPC-AI-Lab/LoopRes,MIT License,论文首页即链接,含 fused Triton kernel 与训练/评估代码线索[原文+代码]。
- 局限(作者自承):仅数学/代码 SFT,未验证通用指令遵循与开放生成;未与 RL 交互;主表 L=3/7;无 seed 误差棒[推断,论文未报告多 seed]。
- 对我们最关键的不匹配:**全部 backbone 都是"从非循环预训练模型改造",而 Inkling 天生就是 3-pass loop 模型且已有 MessageAttentionResidual 跨-pass 通道**——LoopRes 解决的是"给没有跨-pass 通道的改造模型造通道",我们的问题是在已有通道上修死监督/加区分度,起点不同[推断]。

---

## 2. Final-Loop Mixtures 精读(arXiv:2612.04683v1)

### 2.1 机制精确描述 [原文 §3,附录 A]

- 结构:loop 1..L−1 正常串行;最后一个 loop 跑 K=2 个**并行分支**:branch 0 从原始状态 h,branch 1 从 h+δ(h),δ(h)=W_out·SiLU(W_in·RMSNorm(h)) 是全秩 d×d 学习偏移网络;读出后由门控 π(h)=softmax(W_g·u+b_g) **在概率空间混合两个 next-token 分布** `p_mix = Σπ_k p_k`。训练把 progressive loss(w_l=2l/L(L+1))的最后一项替换为 mixture 的 log-loss −log p_mix,分支无独立 loss(Lmix 是 soft best-of-K,梯度使分支专精化)[原文 §3.1]。
- **初始化 [原文附录 A]**:`W_in ~ N(0,1/d)`(预激活单位方差);`W_out` 按 SiLU 二阶矩缩放使偏移初始 RMS=0.1,即初始偏移为状态 RMS 的 8-13%;**故意非零**——K≥3 时零初始化各分支梯度相同会永远对称;门控零初始化 → 分支初始权重 1/K。偏移网络+门控 +4.7M 参数(150M 模型的 2.9%)。新参数独立 AdamW 组,wd 0.2,lr 100 步 warmup。
- 分支 attend 各自的历史(各自独立 KV cache),作为单批次并行,**串行深度保持 L 个 loop**。

### 2.2 核心结果 [原文 Table 1/2,Fig.1/3,§6-7]

- 从头预训练 150M/250M/500M(3/6/15 层 block),10B tokens FineWeb-Edu;K=2 混合体的训练成本 = plain (L+1)-loop 模型(±0.2-0.9%)。
- **add-a-loop 对决(同 token 数)**:混合体胜 5/6 ID、6/6 OOD;领先优势随深度增长(ID lead 150M −0.15% → 500M +0.91%;OOD +1.60% → +2.61%)。grown-reference 对照(同 checkpoint 同终 loop 权重长出的 (L+1)-loop)8/8 全胜[原文 §6.1/Table 9]。
- **生成速度**:batch 1 每 token 时间比 (L+1)-loop 模型少 **14-29%**(深度越大省越多),KV cache 体积相同;**但 batch 128 时 150M 慢 15-20%、250M 慢 4-5%,只有 500M 仍快 4-5%**[原文 Table 7]——速度优势是小 batch/大模型限定。
- **推理 FLOPs 反而增加**:vs plain (L+1) 模型 +4.3%(500M 4-loop)~**+23.3%(150M 2-loop)**——readout 在宽度 1536 下几乎等于一个 loop 的成本,第二个 readout 是主开销[原文 §3.2/B]。
- **增益分布**:全部来自难/罕见 token(最难 60% token 降 loss、最易 40% 反而升);LAMBADA/cloze 涨 +0.48~+1.02 点,**知识/推理 QA 基本不动(−0.22~0.00 点)**;不是 hedging(熵在增益区更低,temperature 拟合不能复现)[原文 §7]。
- 消融:frozen random offset **输给 plain**(ID 差 0.78%/0.99%);uniform gate 保留 53-58% ID 增益;readout mixture(不重跑 loop 只混合输出)只保留约 1/3 ID 增益——**重跑最后 loop 是主要贡献,分支位置必须在最后 loop 之前**[原文 §5]。
- 局限(作者自承):单 seed、lr 未调、最大 511M 参数、组件消融只到 250M、速度只测 A100、**layer-loop 不适用**(机制依赖"最后 loop 是从状态到分布的训练好的映射",layer-loop 无此对象);未开源。

### 2.3 与 Inkling 的直接相关性

论文 §2 直接把 Inkling 2 Mini 列为 model-loop 家族例子("Inkling 2 Mini runs the middle 12 of its 24 layers three times")[原文]——**这是对我们架构的准确引用,说明作者认为 FLM 适用域包含 Inkling 形态**。但注意:Inkling 的 loop 输入是 pre-loop hidden restart + message 通道,不是 FLM 假设的 h+e 残差注入[本地+推断]。

---

## 3. 对照分析:对 Inkling fixed-3-pass 架构

前提校准 [本地 glm54-techreport-audit]:Inkling 已有 **MessageAttentionResidual**(每层 4 个学习 query 对上一 pass 的 block-states + 当前 partial state 做注意力检索,rank-64)——**Inkling 已经有 LoopRes 形态的跨-pass attention 通道,只是源集合更小(仅上一 pass)、无 loop-aware identity key、ctrlgate 证明其监督信号已死**。这改变了全部三方的适配账。

### 3.1 LoopRes 形态对 Inkling [推断]

| 维度 | 评估 |
|---|---|
| (a) 架构改动面 | **比表面小**:不必从残差流改造起——Inkling 的 message 通道已是"attend earlier-pass block outputs"的窄版。最小适配 = 给 message 检索加 (i) 逐 pass identity key(N(0,I) 初始化、零初始化 loop query,几乎零成本),(ii) 源集合从"仅 pass r−1"扩到"窗口内全部 pass"(3-pass 下窗口问题几乎 trivial:L=3 时最多 2 个历史 pass,W=1 即现状——**窗口消融对我们信息量有限,W 只在 L≥4 才咬人**),(iii) 死监督修复后让 content query 真正学起来。大适配(完整 AttnRes 化:每层输入改为 block 输出混合)则要重写引擎正向且 naive 实现 +55% 时间——fused kernel 需自写 Metal 版,训练侧可先接受 naive 开销 |
| (b) 训练成本 | 论文配方 3.1B token 是 Kaggle 预算的 ~1000 倍,**不能照抄**;但论文是"全参数微调 + 从零学连接模式"。Inkling 场景只需训 message 通道的新参数(identity keys + 解冻的 query),参照 ctrlgate 3M token 出 +4pp 的先验,合理预算 10-50M token 级微调[推断] |
| (c) 推理开销 | 每 sub-layer 多读若干源向量加权求和:3-pass 下每 token 每层额外读数个 D 维向量。M1 Max DRAM-bound decode 下这是纯带宽税,但 D 维向量 vs 1.07GB/token 专家流量占比 <1%[推断];训练侧 naive +55% 不可接受,fused kernel 移植或仅在 GPU 训练时忍受 |
| (d) 与 ctrlgate 关系 | **互补且分层**:ctrlgate 修的是门控 logit 的 pass-条件偏置(监督信号能不能到达),LoopRes 的 identity key 修的是源混淆(监督到达后能不能区分 pass)。死监督不除,identity key 学了也没用——**ctrlgate 是前置条件;LoopRes 元素是 ctrlgate 修复后的容量升级**。两者可同训:ctrlgate bias 是向量,identity key 是向量,都不动矩阵 |
| 关键证据强度 | 6 backbone×9 benchmark、含 MoE(30B-A3B)、含等训练算力对照、含机制可视化因果链;**短板:全部从非循环模型改造,无天生 loop 模型证据;L≥5 饱和** |

### 3.2 FLM 形态对 Inkling [推断]

| 维度 | 评估 |
|---|---|
| (a) 架构改动面 | 新偏移网络(全秩 d×d×2 + 门控)+ 双分支引擎支持(分支独立 KV cache、概率空间混合读出)。引擎改动大:Metal runner 要支持最后一 pass 的双路并行与概率混合,decode 循环、KV 管理、logit 输出路径全要动 |
| (b) 训练成本 | **死刑项**:全部证据是从头预训练 10B tokens(150-500M dense);混合体从 plain 模型 2B checkpoint 续训 8B tokens。无任何 finetune-into-mixture 证据;Inkling 规模按比例需数十 B token,超预算 2-3 个数量级。无开源代码,需自行复现 |
| (c) 推理开销 | **对我们反向**:作者自报推理 FLOPs +4.3~23.3%,速度优势仅 batch-1 A100;M1 Max DRAM-bound 下,双分支 = 最后一 pass 的 unembed 读两遍(Inkling unembed ~358MB/token 是第二大流量项[本地])+ 分支 KV 多一份;batch>1 时作者实测更慢。DRAM 不省反增,**decode tok/s 预期净负** |
| (d) 与 ctrlgate 关系 | 正交互补但不互斥——FLM 只替换最后 loop 的训练目标,不碰跨-pass 通道;但增益分布(难/罕见 token、cloze)与我们的目标(gsm8k/AIME 推理链)**错位**:作者实测知识/推理 QA −0.22~0.00 点 |
| 关键证据强度 | 干净的 equal-FLOP 对照设计是方法论亮点;**但 511M 上限、单 seed、无开源、dense 无 MoE、无推理任务增益** |

### 3.3 damp-gate(GLM-5.4)回顾定位 [本地 glm54-techreport-audit]

per-token 门控写回,750B 规模 iso-parameter 受控验证(+10% 训练算力),设计哲学与 Inkling "查"(检索)相反的"写"(门控写入)。作为第二形态,优势是极简 + 规模化证据;劣势是与 Inkling 已有 message 检索通道**设计方向冲突**——上 damp-gate 约等于承认 message 通道路线失败另起炉灶。

### 3.4 三方与 ctrlgate 的互补/互斥矩阵 [推断]

| | 解决什么 | 与 ctrlgate | 与 Inkling 架构距离 | 推理净效果(M1 Max) |
|---|---|---|---|---|
| ctrlgate 修复 | 死监督(信号到达) | — | 零(已在做) | 零 |
| **LoopRes 元素** | 源混淆(pass 区分度) | 互补,ctrlgate 是前置 | 小(增强已有 message 通道) | ~中性(<1% 带宽税) |
| damp-gate | 跨-pass 写回幅度 | 互斥(替代 message 路线) | 中(推翻现有通道) | 中性 |
| FLM | 最后 pass 集成多样性 | 正交 | 大(引擎重改) | **净负**(unembed×2,batch>1 更慢) |

---

## 4. 裁决建议

**裁决前提**:ctrlgate Kaggle 修复后增益 <+5pp。

### 排序:LoopRes 元素 > damp-gate ≫ FLM(不做)

1. **首选 LoopRes 元素的最小适配**(不是完整移植):给 MessageAttentionResidual 加 per-pass identity key(N(0,I) 初始化、配套零初始化 loop query)+ 解冻 content query 联合训练,预算 10-50M token。理由:
   - Inkling 已经有跨-pass attention 检索通道,适配面是三方案中最小的[推断];
   - 论文最硬的机制证据——L≥4 时仅 content key 崩溃、identity key 单独几乎无损、Shapley 87-90%——精确命中我们的死结:3-pass 下 pass 区分本就是通道的核心任务,而 ctrlgate 若 <+5pp 说明偏置注入的表达力不够,**容量升级的下一步就是结构 key**[推断];
   - 唯一含 MoE 受试者(30B-A3B +5.5)且三家族泛化,证据强度最高;
   - MIT 开源,训练代码可对照。
2. **次选 damp-gate**:仅当最小适配也失败、且诊断确认 message 检索通道本身不可救(而非监督问题)时,作为路线替换。它有 750B 规模证据但与现有通道方向冲突,切换成本高[推断]。
3. **FLM 不做**:训练成本(8B+ token 续训、无 finetune 证据、无开源)超预算 2-3 个数量级;推理侧对 M1 Max DRAM-bound 是净负(unembed 双读);增益分布在 cloze/罕见词,与 gsm8k/AIME 推理目标错位(作者实测推理 QA 不动)。**但它留下两条必须吸收的情报**(见 §5)[推断]。

### ctrlgate ≥+5pp 的分支

若 ctrlgate 修复达标,LoopRes 元素降级为"容量升级候选"排入下一波,优先消化 ctrlgate 收益并做 p1-weight 扫描(MoLT MVE-0)[推断]。

---

## 5. pass-skip 训练侧路径可行性重估

**重估结论:从"wave59 期望的第一个训练侧正例"下调为"两论文合起来构成更强的负面证据,但保留一条窄缝"**[推断]。

负面证据链(全部 [原文]):

1. **LoopRes Fig.3e**:给层 attend 全部早期 loop 的自由,层自发跳过中间 loop,全路径权重塌缩到 0.05%(loop-7)——深度是假的;作者的对策是**禁止**跳过(W=1 window),而禁止后性能全胜。**这是"自由跳过 = 有效深度塌缩"的受控证据**。
2. **FLM 深度报酬递减**:第 3 loop 的 PPL 增益从 150M 的 4.89% 掉到 500M 的 1.05%;500M 内最后 loop 的读出相对前一 loop 仅好 0.28%——**深模型的最后 loop 本来就接近无效,砍掉它(=pass-skip)在浅层任务上无损,但那是因为它本来就没用,不是因为跳过被学会了**。
3. **FLM progressive loss 的取舍**(Table 4):加重后期 loop 权重使 final loop 更好但第一 loop 更差(35.32 vs 32.53)——浅 pass 质量与深 pass 质量零和,与 MoLT Table 3 一致[本地 molt-adaptation-analysis]。
4. LoopRes 作者把 adaptive loop depth 明确列为 future work——两篇都没有给出跳过的训练侧正例。

窄缝(仍支持 MVE-0 式侦察)[推断]:

- LoopRes 的 content key 逐 token 自适应(难 token 偏深源、易 token 偏浅源)证明**token 级深度需求差异真实存在且可被学习**——这是 pass-skip 的需求侧证据;
- Inkling wave18 实测 prefill passes=1 在 gsm8k 不崩(74.7% vs 68.7%)[本地]——短输出场景浅 pass 已有部分可用性;
- 因此 pass-skip 的正确定位不是"训练模型学会跳过"(证据全部为负),而是**"训练浅 pass 成为可独立交付的产品,把跳过决策外置为推理期策略"**——这正是 ctrlgate `--p1-weight` loop-forcing 扫描要回答的问题,而 FLM Table 4 的 progressive-vs-uniform 对照给了直接的超参先验(渐进权重优于均匀,但对浅 pass 是净损——**若目标是浅 pass 可用,均匀甚至前重的权重反而可能是对的,需要按目标函数定价**)。
- 维持既有判决:decode pass-skip OOD 不可恢复不变;本重估只影响 prefill pass-skip 的训练侧路径,且 MVE-0 证据出来前不上调优先级。

---

## 附:关键数字速查(全部 [原文] 除非注明)

**LoopRes**:+29.1% vs SFT(1.7B 2×)、+33.7%(4×);W=1 全胜;identity-key-only 4×=57.5 vs 完整 57.8;content-only 4×=55.8;Shapley loop-aware 87-90%;训练 step +4.8%/mem +0.7%(fused),naive +54.9%/+47.5%;12k 步×16×16384 ≈ 3.1B token[推断];30B-A3B +5.5;输出 token −15.1%/正确答案 −36.4%;全路径权重 loop3 33.7% → loop7 0.05%;MIT 开源。
**FLM**:add-a-loop 5/6 ID + 6/6 OOD 胜;batch-1 快 14-29%;推理 FLOPs +4.3~23.3%;推理 QA −0.22~0.00 点;frozen offset 输 plain;readout mixture 只留 1/3 增益;偏移初始 RMS 0.1(状态的 8-13%)、门控零初始化;+4.7M 参数;10B token 从头训练;未开源;单 seed。
