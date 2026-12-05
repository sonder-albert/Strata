# MoLT(arXiv 2611.34923)精读与 Inkling-2-Mini 适配分析

日期：2026-12-03。性质：只读调研，未改代码、未跑训练、未动任何服务进程。写作依据全部为本次抓取的原文与源码快照，不凭印象。

## 证据来源与快照

| 来源 | 标识 | 本地快照 |
|---|---|---|
| 论文 PDF v1 | arXiv:2611.34923v1,2026-11-25,35 页,SHA256 `f9e4c2511760…0ca230b` | `research/molt-sources/molt-2611.34923.pdf`,逐页文本 `molt-2611.34923-pages.txt` |
| 摘要页 | arxiv.org/abs/2611.34923 | `research/molt-sources/molt-2611.34923-abs.html` |
| 代码 | github.com/hustvl/MoLT @ `0e84679db5cd18a032ce4119fbc88f23c6730e28`(2026-12-01) | `research/molt-sources/MoLT-repo/` |
| Inkling 结构 | `~/dageno-modelbench/hf-orig/config.json` + transformers 5.24.1 `models/inkling2_loop/modeling_inkling2_loop.py` | 本机环境 |
| 本仓库档案 | `docs/inkling-optimization/SKILL.md`、`arch-adaptation-design.md`、`swa-ring-audit-2026-12-03.md`、`kaggle-train/payload/train_ctrlgate_cloud.py` | strata-fork checkout |

标注约定：**[论文]** = 论文页码/章节明写;**[代码]** = 仓库文件:行号;**[本地]** = 我们仓库/引擎实测档案;**[推断]** = 我的分析,不当作证据。

先说两个校准性更正,因为它们改变整份分析的量纲:

1. **Inkling 不是“24 层跑 2 遍 = 48 次”**。`hf-orig/config.json`:`num_hidden_layers=24`,`loop_config={core_start:6, core_end:18, num_passes:3, is_varloop:false}`。真实结构是 6 层 prelude + 12 层核心循环 **3 pass** + 6 层 coda = 48 个有效 block visit(20 层 SWA + 4 层 global,核心层重复 3 次)[本地]。下文所有测算按 3-pass。
2. **Inkling 没有 RoPE**。注意力位置信号是 hidden-conditioned relative position bias(`Inkling2LoopRelativePositionBias`,modeling L239-270)+ per-token sink + log scaling;q/k 走 L2-clip 不走 rotary(modeling L458-530、L546-720,全文件无 rope/rotary)[本地]。MoLA 论文机制以 RoPE 为默认位置编码,适配时“位置怎么处理”这个问题在 Inkling 上的答案与论文不同——后文 §1.3。

---

## 0. 判决摘要

1. **MoLA 的核心省算前提(embedding restart + 严格前缀 memory KV)在 Inkling 上不成立,而且是结构性不成立**。Inkling 的跨 pass 耦合是**同位置** message 门控(q/k/v/mlp 四路,modeling L1115-1119、L1143-1144),pass r 的 hidden 直接依赖 pass r−1 同 token 的输出——正是 MoLT 论文要消掉的那条对角线依赖。固定 checkpoint 上 MoL/MoL-Hybrid 单遍历解码数学不可用,这不是工程量问题。
2. **“我们已经有了 cross-pass KV 物理路径”这个前提不成立,按当前实现纠正为:有的是训练期模拟器,不是推理期注意力通路**。HF 语义与 Metal 引擎都是逐 pass 独立 KV 存储(每 visit 私有 ring/linear 缓冲,runner.h L231-235 的 40 SWA visits + 8 Global visits 按 visit 分配);pass-2 的注意力**默认读不到** pass-1 的 KV。跨 pass KV 只以三种受控形式存在:(a) ctrlgate 训练里的 KVRouter remap(训练期模拟);(b) INK_GATEB 诊断探针(env 开关,pass-0 读 final-pass KV 的 Floodgates 复现臂);(c) LoopBridge fold(一次性显式拷贝,不是注意力)[本地]。wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019 接近正交——**即使物理打通了,内容也不可互换**。所以缺的不只是训练,还有真实的推理通路设计。
3. **值得做的是训练侧最小件:loop forcing 式每 pass 监督(1:2/1:4 偏深),它已经写进了 ctrlgate payload 的 `--p1-weight` 默认 0.25**——这是论文 Table 3 的直接移植,零架构改动、纯损失超参。**不值得做的是 MoLT-KV/U-MoLT 整体架构移植**:论文自己的 Qwen 适配实验用 100B token 持续预训练,超出我们预算 1-2 个数量级;且收益口径是 token 效率而非 compute 效率(§3)。
4. **推理期测算结论**:设想的“cache-transfer prefill(pass2/3 只算 KV 投影)+ U-MoLT prefill skip 叠加”**不可叠加,且前者本身在 Inkling 上不可实现**——pass-2 第 ℓ 层 KV 由本 pass 前 ℓ−1 层 hidden 决定,不存在跳过中间层只投影 KV 的捷径;U-MoLT 的 skip 无损是因为 decoder 在反馈路径外,Inkling 全 trunk 都在反馈路径内(§5)。M1 Max DRAM-bound decode 的真实收益路径仍然是既有路线(last-KV discipline → prefill pass-skip + KV 1×),MoLT 给的是训练配方先验和架构对照系,不是新的免训练零件。

---

## 1. MoLA 的精确机制

### 1.1 三种反馈接口:谁读谁的 KV [论文 §3.1-3.2,p.6-8;Fig.1/3]

**MoLT-R(loop residual + MoLA)**:loop 输入 = 上一 loop 归一化输出 z^(r−1)(残差流保留);每层注意力联合读:
- 当前 loop 本层 sequence KV(j ≤ t,由本层输入 X^(r,ℓ) 投影,Eq.3);
- depth KV = 当前 loop 更浅层的 local KV(同位置 t)+ **前一 loop 全部层的 local KV(同位置 t,不重投影)**。
同位置跨 loop 直读,是表达力路线;推理仍 N 次遍历/token,N 份 KV cache。

**MoLT-KV(loop KV + MoLA)**:效率路线的关键手术,两条规则缺一不可:
- **embedding restart**:每个 loop 从 e(x_t) 重新开始,不继承上一 loop hidden(Eq.2,X^(r,0)=e(x_t));
- **严格前缀 memory KV**:sequence 源改为前一 loop 归一化输出 z^(r−1) 的**逐层独立重投影** memory KV,且只允许 j < t(Eq.4);
- depth KV 只含当前 loop 的 local KV(含本层 own KV,补回被严格前缀排除的当前 token 信息)。

**[论文 p.7]:“these rules remove same-position cross-loop dependence while retaining contextual feedback”**——这是全部推理收益的源泉:依赖图变成跨 token 严格三角(附录 B.1 命题 1,r ≥ t+2 稳定),才能做 token 顺序单遍历解码。

**U-MoLT**:encoder 用 loop KV,decoder 见 §2。

### 1.2 MoLA 注意力本身 [论文 §3.2 Eq.5;代码 u_molt.py L169-196]

- **单一联合 softmax**:sequence KV 与 depth KV 拼接进同一个注意力分布,无单独学习的跨 loop 门控——query 自己决定权重分配(论文 Eq.5 后文:“with no separate learned gate over loops”)。
- **QK normalization**:每个 q/k head 独立 affine RMSNorm,再做位置编码(论文 p.8;代码 L221-222、L235-242)。
- **GQA 原生支持**:q heads / kv heads 分组重复(代码 L176-177 `repeat_interleave`)。
- depth KV 是 writer 的**层输入**投影(不是 block 输出、不是 memory KV),写一次多 reader 复用(代码 L313 注释;README_UMOLT “Local depth source” 行)。

### 1.3 位置编码处理 [论文 p.8;代码 L151-160;推断]

论文机制:memory/local key 投影后逐 head RMSNorm,再按**源 token 的绝对位置 j** 做 RoPE_j(Eq.3/4);query 按 RoPE_t;depth key 保留 writer 当初的旋转,reader 不重归一化不重旋转。含义:跨 loop 复用的 KV 与新鲜 KV 在位置几何上同构,复用不需要位置修正——这是“cache-transfer”在 MoLT 世界成立的几何前提。

**对 Inkling 的直接推论 [推断]**:Inkling 无 RoPE,相对位置信息不进 K 向量本身,而是 attention 打分时的加性 bias(且该 bias 由 query hidden 经 d_rel=16 低维投影逐 token 生成,masked_fill 窗口外为 0,modeling L261-270)。这意味着:
- 跨 pass/跨层复用 KV **没有 RoPE 失配问题**(这点反而比论文设定简单);
- 但位置区分能力**不在 KV 里**,而在 relbias 通路——pass-2 若读 pass-1 的 K,位置几何是 query 侧现场算的,不会错;真正的问题是 **K/V 内容语义**:wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019(接近正交)[本地 SKILL.md wave27],即两个 pass 的 K 装的是不同信息。几何兼容、语义不兼容——**这正是“缺训练”的准确含义,也是跨 pass Key 近零余弦实测数据的解释框架**。
- 另一个坑:Inkling 的 K 经过 per-head L2-clip(22.6274)+ shortconv(k/v 投影前还有动态/静态短卷积,modeling L478-530),K 是 hidden 的**非线性**函数,不是单纯线性投影——后文 §5 的“只算 KV 投影”成本账要包含 sconv+clip,且这些算子有 3-lag 状态,跨 pass 复用状态又是另一层状态管理问题。

### 1.4 训练监督:loop forcing [论文 §3.4 Eq.8,p.9-10;附录 B.2]

- 每个 loop 都算 next-token CE,加权归一化:`L = Σ α_r L_r`,α 可偏置(Table 3 对照 1:1/1:2/1:4);
- 类比 teacher forcing:feedback loop 在**并行**位置上训练,条件是前一 loop 的严格前缀 memory,而不是顺序解码出来的前缀——训练保持序列并行;
- 梯度可以穿过 memory(open)或 detach——论文 §4.4 主评估用 detached checkpoint,Table 2 消融用 open,两者都工作(论文 p.16;代码默认 `detach_loop_memory=true`,umolt_s.json 复现 Table 2(26) 用 `false`);
- 三个稳定器 [论文 B.2]:shared-readout(各 loop 共享同一 prediction head/decoder,迫使 z¹ 与 z² 对齐——递归解码时 memory 源从 z¹ 漂移到 z² 不自爆)、embedding restart 锚定、output/QK norm 有界性。

---

## 2. U-MoLT 的 U 形结构与省算精确账

### 2.1 结构 [论文 §3.3,p.8-9;Fig.4]

- L 层劈成 **L_E 层 looped encoder(记忆构建,在反馈路径内)+ L_D 层 cross-only decoder(预测读出,在反馈路径外)**;主实验等分 L_E=L_D=L/2(700M 实际是 19+19=38,附录 A.1)。
- decoder 第 d 层以 raw encoder 输出 X^(r,L_E) 为残差起点,query 从自己的 decoder 状态投影,**K/V 逐层独立地从归一化 encoder 输出 z^r 重投影**(Eq.6,re-proj.),因果 j ≤ t;**decoder 无自注意力、无 decoder-to-encoder 回灌**(代码 L317-334;README:“no decoder self-attention, no decoder depth bank, or decoder-to-encoder feedback”)。
- 关键消融 [论文 Table 2,p.12-14]:decoder KV 的 re-proj.(逐层独立投影)> shared(共享一次投影)> self(decoder 自注意力),6 组对照全部同序,re-proj. 比 self 低 CE 0.014-0.021,比 shared 低 0.009-0.018。**跨 decoder 设计不能省投影,这是论文里最硬的架构消融结论之一。**

### 2.2 prefill 跳过什么、为什么无损 [论文 附录 B.3 命题 2,p.32;Table 12]

命题 2:固定 encoder schedule 时,cross-only decoder 在**未被请求的 loop 和未被请求的 prompt 位置**的全部计算可以省略而不改变任何被请求的预测。证明是图论平凡的:decoder 输出不回 encoder,decoder 在 t 的输出只依赖 decoder KV(j ≤ t)与本位置 decoder 状态。论文没有给“省的 FLOPs 比例”一个单一数字,给的是分项账 [论文 p.32-34]:

| 项 | 固定 2-loop 全开 | decoder omission 后 | 等分 L_E=L_D 时相对非循环 L 层模型 |
|---|---|---|---|
| 全 prompt prefill block 遍历 | N(L_E+L_D) | N·L_E | 2L_E=L,**持平** |
| prefill decoder 注意力 | O(L_D·P²) | O(L_D·P)(只在最后位置跑 query) | 二次项消失 |
| 每步 decode block 遍历 | N(L_E+L_D) | N·L_E+L_D | 1.5L(非循环的 1.5×) |
| 持久 KV | N 份逐 loop | 2T·Hkv·h·(N·L_E+L_D) | 1.5× |
| MoL/MoL-Hybrid 后 decode/KV | — | L 遍历、1 份 KV | **1× 持平** |

即:**prefill 的省法不是“砍掉一半 FLOPs”,而是“2-loop 的 prefill 总 block 深度回到与非循环模型相同”**(2L_E=L),外加 decoder 二次注意力消失。decoder omission 对 fixed-loop 的 decode 也生效:等分时每步从 2L 降到 1.5L。

### 2.3 MoL-Hybrid 的推理账 [论文 §3.5,Table 6/7,p.16-17]

- fixed 2-loop → MoL-Hybrid-1/2:S 模型 128 prompt+895 decode 总时延 MoLT-KV −46.7%/−46.5%,U-MoLT −31.5%/−28.0%,ΔPPL 在 −0.012~+0.039;
- 4,096 prompt + 64 decode:U-MoLT MoL-Hybrid-2 总 0.9966s ≈ 非循环 OLMo3 1.0006s(fixed 2-loop 1.9743s)——**“循环的质量、非循环的速度”这句话的全部证据都在 S-size(~113M)H20 单卡上**,没有大模型推理实测;
- 纯 MoL(空 cache 逐 token)prefill 是顺序的,长 prompt 灾难性(4,096 prompt 47-74s),所以工程上只有 MoL-Hybrid 有意义;
- MoL 的 decode 每步只剩 L 次 block 遍历(MoLT-KV 从 2L 减半,U-MoLT 从 1.5L 降到 L)+ 每步新增 memory KV 投影 2·L_E·D·Hkv·h MAC + 小 depth attention(O(L_E²/T) 比例)[论文 p.33-34]。**持久 KV 从 N 份变 1 份**,这对长上下文服务是真金白银。

---

## 3. 数据效率 1.4×/1.7× 的实验设置与可信度

### 3.1 设置 [论文 §4.1/4.3/4.5;附录 A.1;Table 10/11]

**1.7×(from-scratch 700M)**:OLMo3-38L(700.53M)vs U-MoLT 19+19(711.02M,+1.5% 参数),同 400B token、同 OLMo-mix-0625-official 数据(但 1.7× 的 paired run 用**单独 400B split**,与 Table 4/5 主表不同 split)、同 Dolma2 tokenizer、4,096 ctx、AdamW 3e-4 cosine。U-MoLT 在 232.8B token 达到 baseline 400B 的 11 域 mean CE → 1.7×。分域 1.4×-2.1×(Table 10)。**论文自己承认的口子**:U-MoLT 训练算力是 baseline 的 2.01×(理论 FLOPs)/1.99×(wall-clock)(Table 11),它在 198.9B token 处就已消耗 baseline 全部 400B 的 FLOPs,而 cosine schedule 跑到 400B 才衰减完——**“exact equal-compute comparison requires a dedicated run decayed to completion at that budget”(p.27),这个实验没做。**

**1.4×(Qwen3.5-0.8B-Base 持续预训练)**:同 checkpoint 初始化、同 100B token 流、同 tokenizer、同 AdamW schedule(1.05M token global batch,peak 1e-4,cosine 到 1e-5);Qwen3.5-CT 保持原架构,U-MoLT-CT1/CT2 把 24 层劈 12+12 做 loop 化改造,**+3.15M 参数(+0.42%)**。CT1 在 66.3-78.3B 达到 baseline 100B 终点 → 1.28-1.51×,mean 1.4×。同样:U-MoLT 每 token 训练成本约 2×,所以 **1.4× token 效率折算成 wall-clock/FLOPs 效率约 0.7×——训练反而更贵**[推断,论文未直接算这笔账但 Table 11 的 2× 比例明示]。

### 3.2 可信度评估 [推断]

**公平的部分**:初始化匹配、数据流匹配、tokenizer/上下文/batch/schedule 匹配、baseline 不弱(OLMo3 是当代 recipe)、评估域多(11 域 + 10 downstream)、11 域**全部**同方向改善(不是挑选)、有训练曲线全程领先证据(Fig.6/7,U-MoLT 从 12.6B 起全程领先)。

**不公平/薄弱的部分**:
1. **token 效率 ≠ compute 效率**,而 loop 模型恰恰是用 2× compute 换参数的家族。对“参数受限、算力自由”的场景(端侧部署)token 效率是真收益;对训练预算固定的场景,这个指标系统性偏向 loop。论文没有 equal-compute run,1.7×/1.4× 应理解为**数据效率**而非训练成本效率。
2. **N=1 per cell**:Table 2 的 32 个消融全是 seed 11 单次、3B token;700M/1.5B/3B 主表看不出多 seed。CE 差 0.014-0.045 在单次运行下没有误差棒。消融内部一致性(6 组同序)部分弥补,但不是 controlled noise 估计。
3. **1.7× 的 paired run 用了与主表不同的数据 split**(论文自注,p.25),绝对 CE 不可跨表比;方向一致但严格说两组证据互相独立。
4. **downstream accuracy 提升(1.4-2.6pp)与 CE 提升的关系未做统计检验**;MMLU Var 下单任务噪声就可能 ±1-2pp。方向可信,幅度应打折。
5. Qwen CT 实验是**唯一**的 pretrained-backbone 适配证据,而它恰是我们最关心的场景——只有 0.8B、hybrid GDN backbone、单 seed、100B 单预算点。CT1>CT2 的结论(decoder 保留自己的序列混合器更好)对 Inkling 有参考性(我们也有 shortconv/attn_res 混合器),但证据强度是“单次观察”级。
6. **对我们最有用的两条子结论恰恰是消融矩阵内最稳健的**——re-proj.>shared>self 六组全同序;loop-loss 偏深压深 CE 抬浅 CE 的零和关系(Table 3)。这两条可以低置信成本直接借用。

---

## 4. Inkling-2-Mini 适配分析

### 4.1 结构对照:Inkling 在 MoLT 分类学里的位置 [本地+推断]

| 维度 | MoLT-KV/U-MoLT | Inkling-2-Mini |
|---|---|---|
| loop 输入 | embedding restart(刻意) | **pre-loop hidden restart**(modeling L1397-1402:pass≥1 从 `pre_loop_hidden_states` 重启,不是 loop residual!)——**意外地和 embedding restart 同族** |
| 跨 loop 通道 | 严格前缀 memory KV(j < t) | **同位置 message**(message_input 从上一 pass 的 block_states+final hidden 检索 4 路 message,L1407;门控混入 q/k/v/mlp 输入,L1115-1144) |
| 同位置对角依赖 | **消除**(收益前提) | **存在且是核心机制** |
| KV | 每 loop 重投影 memory KV,推理 1 份 cache | 每 pass 独立投影+独立存储,3 份 cache(44 SWA + 16 global visit) |
| 位置编码 | RoPE | 无 RoPE;relbias+sink+log-scale |
| 序列混合器 | 纯注意力 | SWA-1024(20 层)+ global(4 层)+ shortconv+attn_res 混合 |
| 深度混合 | MoLA depth KV(joint softmax) | attn_res block(6 层 cadence,learned queries,zero-init 可训练表面) |
| pass 数 | 2(全部实验) | **3** |

**两个重要观察 [推断]**:

- Inkling 已经是“restart 家族”而非“residual 家族”——pass 间残差不直通,唯一跨 pass 通道是 message。这比论文的 loop-residual Loop Model 更接近 loop-KV 世界,但 message 是**同位置**的,所以三角化不成立。改造方向因此清晰:**不是从头发明 embedding restart,而是把 message 通道从同位置改成前缀 KV 通道**——这正是 GLM-5.4/LCS 式 last-KV + 跨 pass KV 共享的训练适配方向,MoLT 是它的学术化完整版。
- Inkling 的 message 门控(forget/message gate,rank-64 down proj)本身就是一个**已训练的跨 loop 接口**,ctrlgate 证明调它有效(gsm8k strict +4.0pp)[本地]。MoLA 的 dense KV 直读是它的全带宽版本;但 MoLA 没有 gate,Inkling 有 gate——**不必照抄 MoLA 的无门控设计,Inkling 的门控接口是更适合适配的注入面**。

### 4.2 训练 recipe 草案(最小可行 → 完整)

**MVE-0(零新参数,已就绪,应立即做):loop-forcing 加权扫描**
- 现状:`train_ctrlgate_cloud.py` 已实现 pass-1 CE tap(layer 17 首次 firing hook,经 final_norm+lm_head 的浅层监督,L269-296)与 `--p1-weight` 默认 0.25(即 early:late ≈ 1:4 在两条损失间的插值),代码注释明确引用 MoLT Table 3。
- 实验:在既有 ctrlgate v3 队列上加 `--p1-weight ∈ {0, 0.25, 0.5}` 三点扫描(对应 late-only / 1:4-ish / 1:2-ish),kv-prob 0.5 固定,其余不动。成本:同 ctrlgate 单次训练(Kaggle T4x2 数小时级)。读出:final CE、pass-1 CE、gsm8k canonical A/B。
- 判决标准 [推断]:若 p1-weight>0 显著改善 final CE 或 ctrlgate 效果,则 loop forcing 对 Inkling 的门控适配是净正;若 final CE 恶化而 pass-1 CE 大降,证实论文的零和关系在 3-pass 同样成立,则浅 pass 监督应按“它服务什么推理目标”定价——我们想要的是 pass-skip/prefill 压缩,浅 pass 质量本身就是产品。
- **注意一个语义边界 [本地+推断]**:Inkling 是 3-pass 而 ctrlgate 的 pass-1 tap 只监督第一 pass;论文 2-loop 的 1:4 比例不能机械平移。3-pass 下的自然推广是 w=[1,2,4] 式递增或 late-heavy,但这需要 pass-2 tap(目前只有 pass-1 tap)——MVE-0 不动实现,先用单 tap 三点扫描拿方向。

**MVE-1(架构不变,训练 interface 改造:last-KV discipline + 前缀化 message)**

这是把 MoLT 的灵魂(prefix memory)以最小手术注入 Inkling 的路线,与既有 loopgate/ctrlgate 的 last-KV swap 是同一程序的深化:
- 训练时继续用 KVRouter 模拟“所有 pass 读同一份 final-pass KV”(现有 kv-prob 机制),把 curriculum 比例从 0.5 推向 1.0;
- **MoLT 视角下的语义澄清 [推断]**:MoLT 的 memory 是严格前缀 j<t;在因果 LM 的并行训练前向里,严格前缀就是通过因果 mask 实现的——Inkling 的 SWA 窗口本来就是前缀的。真正差异在 decode 时 cache 的组织(1 份 vs 3 份),这正是 last-KV discipline 的目标。所以 MVE-1 约等于“ctrlgate/loopgate 现行路线的继续”,MoLT 提供的是动机背书与超参先验,不是新机制。
- 冷启动:所有适配参数 zero-init(ctrlgate bias 已如此;若加 memory 投影则从零或从现有 K proj 拷贝初始化——论文无此问题因为是从头训)。Muon 适用矩阵形参数(memory 投影矩阵、attn_res queries);ctrlgate 全向量用 AdamW;若上矩阵形 loop-control,Sparrow(SwiGLU 行纪律)按 wave26d 决策启用 [本地 SKILL]。
- 数据需求 [推断]:论文 Qwen 适配 100B token 是全参数界面替换的量级;我们做的是 gate 级 modulation,ctrlgate 1450 步×batch4×seq512 ≈ **3M token** 已产出 +4pp strict 的正收益。MVE-1 的合理预算:10-50M token(fineweb+OpenR1 混合),A800 单卡 1-2 天级。10B+ 级别的全量界面替换在 Kaggle/托管 LoRA 预算下不可行(既有档案估计 35+ 周),不做。
- 注入层选择 [推断]:12 个核心 loop 层全层注入(message gate 已有),不选稀疏交替——论文 sparse placement 的收益是 MoLT-KV 特有的(省 memory 投影参数),对 Inkling 门控 bias 无参数成本含义。

**与 ctrlgate 的关系:互补,且 MoLT 解释清了为什么互补 [推断]**
- ctrlgate 调的是**门控的偏置**(pass-conditioned 写入门控多少 message);loop forcing 监督的是**每个 pass 的读出质量**。两者作用在不同面:前者塑形跨 pass 信息流,后者定义每个 pass 的职责。论文 Table 3 的零和关系警告:加浅层监督会改变深 pass 质量——所以两者必须**联合调参**,p1-weight 与 kv-prob 是耦合超参,不能各自单独扫。这也是 MVE-0 扫描设计的理由。
- 无冲突证据:ctrlgate v1 训练里 p1 tap 与 last-KV swap 已共存(payload 现行实现),canonical gsm8k +4.0pp strict [本地]。

### 4.3 与 MoE/优化器的配合 [推断]

- MoE 交互:MoLT 全程不碰专家维度(3B-MoE 实验只是载体),无证据也无反证。Inkling 特有:跨 pass 专家重叠 0.53-0.65/8(q33)证明 pass 间确实是重算而非回放;训练 interface 改造不会改变路由本质。**预警**:若 last-KV 训练成功让 pass 间 hidden 趋近,跨 pass expert reuse 的死刑判决(q33)需要重测——这是少见的“训练成功后既有负结果可能翻盘”的点。
- Muon/Sparrow:论文 S-size 消融用 Muon(umolt_s.json),700M+ 用 AdamW——论文自己没有优化器对照。我们沿用既有决策:矩阵用 Muon/Sparrow,向量用 AdamW,不引入新变量。

---

## 5. 推理期收益测算(M1 Max DRAM-bound decode)

### 5.1 先否定叠加方案:cache-transfer prefill 在 Inkling 上不存在 [推断]

“pass2/3 prefill 只算 KV 投影”需要:pass-r 第 ℓ 层的 K/V 可以由**某个已有张量**(pass-1 hidden 或 pass-1 KV)直接投影/复用得到,而不必跑 pass-r 的前 ℓ−1 层。在 Inkling 上这不成立,三层原因:

1. **层内依赖链**:pass-2 第 ℓ 层 attention 的 k/v 输入来自本 pass 第 ℓ 层的 attn_res 混合输出(modeling L1113-1124),而它又依赖本 pass 前 ℓ−1 层的 hidden——这是普通 transformer 的层序依赖,loop 不改变它。跳过 pass-2 的层 6..ℓ−1 就没有 pass-2 第 ℓ 层的 KV 投影源。MoLT-KV 的 memory KV 投影源是**归一化 loop 输出 z^(r−1)**——一个全序列已经算完的张量,所以“投影 memory KV”在 MoLT 里是便宜操作;Inkling 没有这个对象,pass-1 的逐层 KV 投影源分散在 pass-1 的每一层,pass-2 无法白拿。
2. **非线性且带状态**:K 经过 shortconv(3-lag 卷积状态)+ L2-clip,不是纯线性投影;即使愿意近似,还要处理 conv 状态的跨 pass 对齐。
3. **内容不可互换**:wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019,pass-1 的 KV 就算免费拿到也不能当 pass-2 的用——这是训练要解决的问题,而它解决之后,正确的推理形态就不是“pass-2/3 各存一份 KV”,而是 **last-KV discipline:只留一份 KV**——这是既有 loopgate 路线,不是新增的叠加速成。

U-MoLT prefill skip 同样不可叠加:它的无损性来自 decoder 在反馈路径外;Inkling 没有 cross-only decoder,所有 24 层都在 message 反馈路径里。**两者的关系是替代而非叠加**:last-KV discipline 一旦训成,prefill pass-skip(少跑 pass)+ KV 1× 同时解锁,这是 arch-adaptation-design §3 的既定路线;MoLT 没有改变这个结论,只提供了训练侧支撑(loop forcing 加权、shared-readout 对齐)。[推断]

### 5.2 如果训练成功,M1 Max decode 的加速上限估算 [推断,基于本地实测流量模型]

现状锚点 [本地 SKILL]:SQ-10 上 M=1 decode ~31-33 tok/s,~2.1-2.8GB/token,145GB/s DRAM 下已达 bound 的 75-80%;流量大头是 MoE 专家(~1.07GB/token)+ unembed(~358MB)+ attn trunk(~110MB)。

逐条评估 MoLT 系收益对这份账单的作用:

| 收益项 | 对 Inkling per-token DRAM 的作用 | 判定 |
|---|---|---|
| MoL 单遍历 decode(每步 L 而非多遍核心层) | **不改变 per-token 权重流量**——权重本来就只读一遍/步,pass 重复利用的是同一份权重(这是 loop 架构的初衷)。MoL 省的是**计算/延迟**,不是 DRAM。M1 Max 是 DRAM-bound 不是 compute-bound,**decode tok/s 预期收益接近 0**。MoL 在论文 H20 S-size 上收益大,是因为小模型 compute-bound | **不适用:收益域错位** |
| 持久 KV 3 份→1 份 | KV 读流量在 2-3K ctx 占比小(~5% at 8K),内存占用降 3× 有利于 batch slots,但对单流 tok/s 影响小;真正价值在 CB server 并发容量 | 小幅,间接 |
| prefill pass-skip(last-KV 训练后) | TTFT:wave18 实测 INK_PREFILL_PASSES=1 已给 32% TTFT 改善且 gsm8k 不崩(74.7% vs 68.7%,噪声内),但长 prompt 有破坏;训练版的意义是把“不崩”变成“无损”。这是**已验证方向**,MoLT 无增量 | 真实收益,非 MoLT 贡献 |
| depth attention 开销 | 若走 MoLA 式全带宽 depth 直读,增加 attention 计算;Inkling 有 sink+relbias 特殊注意力,融合 kernel 要自写 | 成本项 |

**结论:MoL 单遍历解码即使能训出来,对 M1 Max decode 几乎不加速**——因为 M1 Max 的瓶颈是权重字节不是遍历次数(权重跨 pass 共享本来就摊薄了)。MoLT 推理收益的主场是 compute-bound GPU + 小模型 + 长 prefill 场景。我们的场景里,真实收益全部来自训练质量侧(更好的浅 pass → prefill pass-skip 无损化 + ctrlgate 式质量提升)和 KV 体积侧(1× KV → 并发容量)。期望量化:prefill TTFT 改善 25-35%(wave18 已锚定上界),decode tok/s 持平,质量 +0-4pp(ctrlgate 级别),并发容量 ~2-3×(KV 1× 后内存松绑,CB server 路线)。[推断]

---

## 6. 风险与不适用点

1. **pass 数不匹配:论文全部实验 R=2,Inkling R=3**。三角稳定化命题与 loop forcing 对任意 N 形式成立(附录 B 按一般 N 陈述),但所有经验证据都是 2-loop。3-pass 下 memory 递归链更长,2-loop 训练外推到单遍历的 exposure-bias 问题(B.2 自己承认是最难情形)在 3-pass 只会更严重;而 Inkling 又不可能只训 2-pass(decode passes<3 全崩,wave18)。**适配训练必须以 3-pass 为 native schedule,论文没有答案。**[推断]
2. **GQA 无特殊问题但 MoE 完全是空白**。MoLA 代码原生支持 GQA;论文 3B-MoE 实验把 MoE 当载体,未分析 loop 与 routing 的交互(专家是否跨 loop 漂移、memory KV 与 expert 选择是否耦合)。Inkling 恰恰是 looped-MoE,128 experts top-8——我们是在论文证据空白区里做适配。[推断]
3. **SWA window 交互未被论文覆盖**。MoLT 全部实验是纯 full attention(1024/4096 ctx);memory KV 严格前缀假设无界历史。Inkling 20/24 层是 SWA-1024 ring,超窗 KV 物理销毁——memory 递归的“跨 token 深度传播”(B.1 最长路径 (t−j+1)L)在 SWA 层被窗口截断,多 loop 前缀计算保持力弱于论文设定;4 个 global 层成为唯一的长程 memory 通道。**这既是风险也是设计线索:若做 memory-KV 式适配,memory 投影面应该优先放在 global 层/attn_res block 边界,而不是均匀铺。**[推断]
4. **Inkling 的 relbias 是 hidden-conditioned**:position bias 由 query hidden 逐 token 生成(modeling L261-270)。若浅层 hidden 因 pass-skip/浅监督训练而改变分布,位置几何本身也随之漂移——这不是 bug 但使“冻结 trunk 只训 gate”的适配假设变弱:门控影响 hidden,hidden 影响位置 bias,位置 bias 影响注意力。**适配训练后必须重测长上下文行为,不能只看 gsm8k。**[推断]
5. **attention sink 与 depth attention 的 softmax 交互未知**。MoLA 的 joint softmax 假设普通注意力;Inkling 有 per-token sink(独立于位置源的额外质量)。在 Inkling 上实现 MoLA 式 depth 直读需要把 sink 项纳入联合归一化,工程上是对 ink_relpos_sink_gqa kernel 的改造,不是论文 Triton kernel 的移植。[推断]
6. **论文推理数字的硬件外推风险**:996.6ms vs 1000.6ms 的招牌数字来自 ~113M 模型、H20、batch 1、128/4096 prompt;没有任何 DRAM-bound 端侧证据,也没有大模型证据。按 §5.2 的分析,这个收益形态**几乎确定不能**迁移到 M1 Max decode。[推断]
7. **训练预算风险(重复强调)**:论文自己的 pretrained-backbone 适配用了 100B token × 0.8B 模型。Inkling 激活量同级或更大,等比例界面替换超出我们全部可用预算 1-2 个数量级。唯一可行域是 gate 级 modulation(百万参数),而 gate 级能达到多少 interface 改造深度是未知——**这正是 MVE-0/1 要回答的问题,它们是侦察不是决战。**[推断]

---

## 7. 结论

**MoLT 对 Inkling 值不值得做:架构移植不值得,训练配方值得。** MoLA/U-MoLT 的三个推理招牌(单遍历 decode、prefill decoder omission、KV 1×)前两个在 Inkling 上结构性不适用或收益域错位(DRAM-bound 下省遍历不省钱),第三个与既有 last-KV 路线重合;100B 级界面替换训练不可行。真正值钱的是论文消融矩阵里的两条硬结论——loop-forcing 损失加权的零和杠杆、re-proj.>shared>self 的跨读设计——以及 U 形“记忆/预测职责解耦”的设计哲学,它们直接强化已在进行的 ctrlgate/loopgate 路线。

**最小可行实验(MVE-0,零新参数、零新代码)**:在 ctrlgate v3 队列上扫描 `--p1-weight ∈ {0, 0.25, 0.5}`(kv-prob 0.5 固定,3-pass native,其余不动),读出 final CE / pass-1 CE / canonical gsm8k A/B。它用一次 Kaggle 训练的量级回答:“每 pass 监督在 3-pass looped-MoE 上是净正还是零和”,这个结果直接决定 MVE-1(last-KV 深化 + 前缀 memory 适配)是否立项。

**不做的事**:MoL/MoL-Hybrid 推理移植(结构前提缺失)、U-MoLT decoder split(无 cross-only decoder 且收益域错位)、MoLA Triton kernel 移植(CUDA-only 且 Inkling 注意力是 sink+relbias 异构,需自写 Metal,等 MVE-1 证据再说)。

---

## 附:关键证据速查

**论文**:`molt-2611.34923-pages.txt`(逐页文本,p.N = PDF 页码)。
机制:§3.1-3.2(p.6-8)Eq.1-5;U-MoLT §3.3(p.8-9)Eq.6-7;loop forcing §3.4(p.9-10)Eq.8;decoding §3.5(p.10-11)。
消融:Table 2(p.12)32 配置;Table 3(p.14)loop 损失权重;Table 4/5(p.15)scaling;Table 6/7(p.16-17)decoding 质量/时延;Table 8(p.17)Qwen CT;Table 9(p.20)变体对照;Table 10/11(p.25-26)token 效率与 compute 成本。
证明:附录 B(p.28-34)命题 1/2、Corollary 1/2、KV 存储 Eq.11、投影/注意力成本。

**代码**(MoLT-repo @ 0e84679d):
`language_tasks/BlaGPT/bla_gpt/u_molt.py`:配置 L45-130(detach_loop_memory 默认 true、loop_loss_weights 默认 [1,2]);RoPE L151-160;joint attention L169-196;MoLA 投影 L210-251;encoder restart/depth bank L274-314;decoder cross-only L317-334;loop 训练循环 L371-403;recurrent decode L410-443。
`libs/mola_triton/__init__.py`:FlashAttention+Triton depth 合并,L130-191。
`configs/umolt_s.json`:Table 2(26) 复现配置(Muon lr 1e-3,batch 512,5722 iter = 3B tokens,seed 11)。
README_UMOLT.md:语义对照表与“token-ordered recurrence ≠ fixed-N unroll”警告。
仓库未发布:MoLT-R/MoLT-KV/MoL-Hybrid decoding 实现、大规模预训练配方(README TODO)——大规模实验无法第三方复现,证据强度受限。

**Inkling 本地**:
`hf-orig/config.json`:24 层、core 6-18×3 pass、SWA-1024、GQA 24/8、128 专家 top-8、无 RoPE 字段。
transformers 5.24.1 `modeling_inkling2_loop.py`:relbias L239-270;message gate L79-96/L1085-1119;pass restart L1397-1424;逐 pass cache offset L1354-1357/L1404-1405。
`docs/inkling-optimization/kaggle-train/payload/train_ctrlgate_cloud.py`:KVRouter L103-140;p1 tap L269-296;`--p1-weight` L207-212。
`docs/inkling-optimization/SKILL.md`:wave18 prefill-1pass 实测;wave26d Sparrow/优化器决策;wave27 跨 pass K cosine 0.008-0.019、sv_top1 0.51-0.55;q33 专家重叠死刑。
`docs/inkling-optimization/arch-adaptation-design.md`:five-mods 架构适配总图;48-visit 计数(44 SWA + 16 global)。

---

## 勘误(2026-12-03 18:00,leader 追加)

本报告 §0.2/§1.3 引用的"wave27 实测跨 pass 同位置 K cosine ≈ 0.008-0.019 接近正交"
**已被证伪**:wave27 探针存在配对 bug(拿 L11-pass0 对 L17-pass1 等跨层 pair,
以及把 KV-pool slot 当物理层编号)。2026-12-03 17:50 正确配对复测
(tools/xpass_pair_probe.py,/tmp/kvdump_xpass,stock sq10 ckpt):

- L11 full-attention 跨 pass K cosine = **+0.94..+0.96**(p0→p1: 0.9596, p1→p2: 0.9553),
  最小二乘 alpha≈0.96,残差方差比 0.079(+11dB 预测增益);
- V cosine 0.74-0.90,弱于 K;
- 跨层对照 +0.014 确认探针无伪影。

因此本报告中依赖"语义不兼容"前提的推断(§1.3 末段"跨 pass Key 近零余弦"解释框架、
§0.2 对"内容不可互换"的判断)**作废,方向反转**:stock ckpt 上跨 pass K/V 内容
高度冗余,推理侧 KV delta 压缩(LoopDelta-TQ)免训练可行,且已离线复刻验证
(K 2-bit delta 达到 4-bit 独立量化同等 SNR,见 SKILL.md 同日 LD2 条目)。
"跨 pass KV 训练适配"(MoLA 式)的目标函数也随之改变:不是从零建立相关性,
而是把 0.96 推向更高 + 收敛 alpha 方差,训练收益空间比本报告估计的更小,
推理侧直接压缩的相对优先级**上调**。

本报告其余结构性判断不受影响,仍然成立:
- Inkling 3-pass、无 RoPE、同位置 message 耦合使 MoL 单遍历 decode 结构性不可用;
- cache-transfer prefill 在 Inkling 不可实现(pass-2 第 ℓ 层依赖本 pass 前 ℓ−1 层);
- ctrlgate `--p1-weight` loop-forcing 监督是值得做的最小训练件;
- MoLT 100B token 级训练超预算。
