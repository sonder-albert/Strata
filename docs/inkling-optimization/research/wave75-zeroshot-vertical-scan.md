# wave75 — 推理期零训练(zero-shot / training-free)跨层跨 head 垂直路由文献扫描

日期:2026-12-07。性质:**纯文献研究,未改代码、未跑 GPU、未动 git**。触发问题:loom headattn/headattn-topn 的 head 轴(深度方向)路由能不能 zero-shot 做——不训练任何 router/adapter,直接用预训练模型现成的 QK 结构或激活统计做跨层/跨 head 信息复用。
检索纪律:每篇经 arXiv.org 摘要页 ID-标题一手核验,关键数字摘录自 HTML 全文(本机缓存 `/tmp/wave75-scan/`,paraphrase 到句级,标注节号)。幻觉纪律延续:LoFormer/CARE 引用继续禁用。
去重:本轮与 wave71-74 交叠的条目(SwiftKV/YOCO/CLA 训练期系/2607.14427 背景)只引用不重扫。一手核验总量 13-16 篇,上限内。

---

## 判决摘要(verdict first)

**一句话:zero-shot 垂直复用是真实的文献领域且有正收益先例,但它的成功形态几乎全部经过"校准/SVD/方向插值/阻尼"这类结构变换——裸的 KV/attention 输出跨层直接替换被反复证明失败。对 Inkling loom 的含义是双刃:同 pass 深度轴 zero-shot 探针值得做(一天成本、提供 v7 下界基线);跨 pass 复用维持封案;zero-gated adapter 初始化没有可白拿的免费形态。**

1. **零训练跨层 KV/attention 复用存在且量产级有效,但没有一个成功先例是"裸替换"。** MiniCache(2405.14366)training-free 跨层合并 KV 达 5.02× 压缩、吞吐 5×、内存 -41% 近无损——但靠的是"方向插值+幅度保留+高差异 token 不合并"三重结构;CommonKV(2508.16134)training-free 跨层共享靠 SVD 参数共享让 KV 变得"可合并";BellowsKV(2610.35023)training-free 一 latent 多层用,3.6× 压缩保 ~99% 精度——但 §2.1 实测**相邻层 K/V 余弦≈0,即使 oracle 选择的共享 key 跨仅两层也显著推高 perplexity**,必须加逐层校准投影。Q2 判决:post-hoc 启用成立,但形式是"校准变换+共享",不是"直接复用"。[一手,置信度高]
2. **"后期 attention 输出可被早期输出替换/插值"没有直接证据,且最近的间接证据是否定的。** 检索范围内不存在任何 attention patching 论文报告过"高层 attention 输出换低层的无损/低损"实验——patching 文献做同层 corrupt→clean 恢复(ITI/Patchscopes/RepE 系),不做跨层替换。唯一沾边的直接实验是 BellowsKV §2.1 的 oracle-共享 KV 失败(负面)和 MiniCache 的方向插值+token 保留(不是替换,是加权混合)。ShortGPT(2403.03853)整层删除 25% 层仅 -2.8pp 说明深度冗余存在于**残差流输入**层面,不等于 attention 输出可互换——BellowsKV 的"inputs 冗余 vs caches 不冗余"恰好把这个区分量化钉死了(hidden cos 0.87 vs K/V cos≈0)。**Q3 判决:无免费午餐形态;zero-gated(gate=0 起步、additive)是唯一被独立验证(delta-AttnRes)的无扰初始化,任何"用现成 QK 结构直接当 router 上线"的设想都缺少文献支撑。**[检索阴性+一手负面,置信度高]
3. **深度轴操作本身(跳层/循环/重排)在冻结模型上 zero-shot 能做,甚至能涨点——这是本轮最强正面证据。** CoLa(2507.07996)MCTS 搜出的 per-sample 跳层程序把 LLaMA-3-3B ARC-E 从 27.8 拉到 75.4(注意:MCTS 反馈含 gold answer,是 oracle 上界证据不是可部署收益);Training-Free Looped Transformers(2605.23872)在 7 个模型家族 45 个 (model,benchmark) 格上 damped Euler 半程循环冻结 checkpoint 净涨点(Qwen3-4B +2.64pp MMLU-Pro);PoLar(2606.06574)把"冻结层当可组合模块"的观察升级为学出来的超轻量程序预测器,pass@1 净涨 +5.7~9.3pp。**迁移警示:这三者的 loop 收益都针对"未训过循环的普通模型";Inkling 是 native fixed 3-pass,跨 pass K cosine 0.008-0.019 已实测,wave74 封案不受影响。但 2605.23872 的 G.1 负结果(naive K=4 无阻尼循环 lambada PPL 13→1054)给了一个深具 loom 意义的因果事实:无门控/无阻尼的垂直重用在数学上是发散的,而 Inkling 训练好的 gate/pass 结构恰恰就是那个"阻尼"——zero-shot 垂直路由若要白拿收益,必须复用模型自带的门控语义,不能旁路。**[一手,置信度高]
4. **per-token 深度分配的 training-free 形态在 looped 模型上已被证明可行且优于学习型 router。** 2607.14427:输出稳定即停的 training-free halting rule 在 depth-recurrent 模型上以 4.94 平均 loop 达到 uniform depth-8 质量(深度 -38%),而**同模型上学 convergence label 的线性 router 需要接近全深度、拿不到任何缩减**——这条 wave73 已登记为负面先例,本轮补全了另一半:**正面先例也存在,且赢家是读信号的规则而非学出来的 router**。对 loom 的翻译:如果未来要做 per-token 实体选择预算自适应,先用训练免费的收敛/稳定信号规则做基线,再谈学习路由。[一手,置信度高]
5. **2025-2026 推理期 adapter/post-hoc routing 通用框架存在两个可移植件,但都不在深度轴。** TF-Engram(2607.07388)证明"冻结主干 + train-free 外部记忆 + hidden-state injection"可以打过参数匹配 LoRA(Qwen3-0.6B 57.6→59.4)——形态上与 loom headattn 的 post-hoc adapter 同族,是**最接近的外部参照系**(区别:它注入外部语料记忆,我们路由内部实体);ARIADNE(2606.19079)training-free adapter 路由(97.4% oracle)证明"不动 adapter 权重、纯靠 embedding 近邻路由"在 adapter 库层面可行——可移植思想是路由信号可以来自任务/查询 embedding 统计而非学过的 router。[一手,置信度中高]

---

## Q1:training-free/zero-shot 垂直(深度/跨层)信息复用

**判决:有证据,且是 2025-2026 的真实小领域;正收益全部带结构变换,裸复用全部失败。**

| 工作 | 核验级别 | zero-shot 成分 | 结果 | 结构变换(关键) |
|---|---|---|---|---|
| MiniCache (2405.14366) | 全文 | 完全 training-free,即插即用 | LLaMA-2-7B 4-bit 叠加后 5.02× 压缩、吞吐 ~5×、内存 -41%、"near-lossless"(ShareGPT 等) | 方向插值+长度保留(不解耦直接平均会掉);高差异 token 对不合并;只合并**中深层**(浅层敏感) |
| CommonKV (2508.16134) | 全文 | 完全 training-free | 跨层参数共享压缩,高压缩率下显著优于直接共享;自适应预算按余弦相似度分配 | **SVD 作用于相邻层投影权重**,让两层 KV 在共享 latent 里变得可合并——变换作用在权重不是激活 |
| BellowsKV (2610.35023) | 全文 | training-free(calibration data 拟合投影,非梯度训练) | 3.6× 压缩 ~99% 精度,13-14× 保 97-98%(最强前方法 16× 只保 ≤84%) | 一 latent/块 + **逐层校准上投影**(最小二乘拟合);关键负结果:裸共享 key oracle 选都掉点(§2.1) |
| XQuant (2510.11236) | 摘要+方法节 | 完全 training-free、data-free 校准 | sub-1.4bit 等效位宽,优于 KIVI-2bit | 跨层压缩+无数据校准,量化域 |
| Depth-Attention (2606.05014) | 全文§4.4 | **非 zero-shot**(from-scratch 训练) | 500M looped Transformer 3-loop,val loss 2.208→2.194 | 深度维 value mixing 在 attention 内部完成,FLOPs +<0.01%,**对 looped 架构明确有效**——loom 机制的正统近亲,但它是训练的,不是白拿的 |

**关键机理句(BellowsKV §2.1,本轮最重要的一条原文证据)**:相邻层 hidden cosine 高达 0.87(Llama)/0.82(Qwen)且随深度增加,但**相邻层 K/V cosine≈0**——"redundancy between adjacent layers exists in the **inputs** of the caches, and **not in the caches themselves**"。原因:各层用不同投影矩阵从相似输入产出 KV。

对 Inkling 的翻译:loom 实体是 **attention head 输出(o_proj 前)**,地位介于 hidden(input)与 KV(cache)之间——它经过 per-head 投影(类 cache 侧)但未过 o_proj。BellowsKV 的警告因此**部分适用**:跨层实体的原始余弦可能远低于 hidden 余弦,随机投影键(v6 现状)恰恰是这个问题的随机化掩盖。zero-shot 探针(见行动映射)必须先测同 pass 相邻层/相邻 head 实体输出的原始余弦谱,再决定裸 QK 打分是否有意义。

## Q2:KV 跨层共享的纯推理期 post-hoc 版本

**判决:存在,三家独立(MiniCache/CommonKV/BellowsKV)+ 量化域一家(XQuant);全部在普通层叠模型上,looped 零先例。与训练期系(CLA 2405.12981/YOCO/CLA2——wave74 已覆盖,排除)的分界线清晰:post-hoc 系全部需要某种逐层投影/插值变换,没有一家直接复用原始 cache。**

- 共享粒度证据:BellowsKV 块内 n 层共享一个 latent,层数开大会掉;MiniCache 只合相邻中深层对;CommonKV 相邻参数共享。三家都没有"跨远距离层"的成功先例——**复用是局部性的**。
- 对 Inkling 的翻译:looped 注册表里"同层跨 pass 实体"在文献里没有对应物(三家都是不同物理层);最接近的映射是"同 pass 相邻层实体"。**若 stage-2 要加 zero-shot 下界对照臂,候选集应限同 pass、相邻 ±2 层**——这是文献支持的复用半径。

## Q3:activation patching / repE / steering 文献中的跨层替换插值证据

**判决:无证据(检索阴性),且存在结构性反证。**

- 检索覆盖:activation patching cross-layer / attention output interpolation across layers / residual stream linear interpolation / representation engineering layer replacement / Patchscopes cross-layer。命中全部是:同层 corrupt→clean 恢复(Patchscopes 2401.06102 框架、因果 tracing 系)、沿 probe 方向的**加法** steering(ITI 2306.03341、RepE 2310.01405、V-Steer 2607.26228 的 value cache 乘法编辑)。
- ITI 的相关性边界:它确实在推理期改 head 输出(Alpaca 32.5→65.1 TruthfulQA),但(a)方向来自 probe 训练(不是纯 zero-shot);(b)操作是**沿方向的加法位移**,不是"用别的层的输出替换本层";§5.5 还证明干预**全部** head 反而不如精选少数 head——间接支持"head 粒度选择性干预有价值",这是 loom 的动机性佐证而非形态先例。
- V-Steer(2607.26228)training-free 编辑 cached V(角色冲突 primary constraint accuracy <18%→92%),同样是**原位编辑**不是跨层替换。
- 结构性反证:BellowsKV §2.1(见 Q1)已经把"替换"形态钉死;RepE/ITI 全部用加法/乘法调制而非替换,整个领域没有产出过"替换成功"案例,这个沉默本身在替换论题上是中度强度的阴性证据。

**对 zero-gated adapter 初始化的含义(预注册/stage-2 输入更新)**:不存在"免费午餐形态"可借鉴。维持现设计:gate=0 恒等起步(additive,delta-AttnRes 无扰先例)+ 显式 warmup 排程。**新增一条设计约束**:router 键若要用"现成 QK 结构"做 zero-shot 初始化(例:拿本层 q 对上游 head 输出打分),文献没有任何证据这种键空间对齐天然存在——BellowsKV 证明连相邻层 KV 都要校准投影才对齐。v7 的键 RMSNorm + 随机投影 + warmup 路线不变,zero-shot 初始化最多作为 **probe 基线**而非部署形态。

## Q4:layer skip/early exit 的 training-free 证据在 looped 模型上的迁移性(深度轴)

**判决:深度轴 training-free 操作在普通模型上证据强(ShortGPT/CoLa/TF-looped),向 looped 的迁移性要拆成两半:pass 轴维持封案(wave74),但"深度轴操作的阻尼/门控必要性"有一条可直接内化的因果证据。**

- ShortGPT(2403.03853):BI(块输入输出相似度)指标删层,LLaMA2-13B 删 10/40 层 MMLU 55.0→52.2,**无需任何训练恢复**(post-training 只是锦上添花)。深度冗余在普通模型上真实存在且大。
- TF-looped(2605.23872)失败日志(附录 G,本案最有价值的负面证据集):
  - naive K=4 无阻尼循环:PPL 13→1054,宏观 -10.21pp——"block is not a contraction";
  - 循环区**不写 KV cache** 直接灾难(MBPP -23.4pp、MMLU-Pro -8.9pp)——循环产生的 KV 必须进 cache;
  - 窗口太宽(28 层全网络循环)PPL 爆到 6.3e5;收缩区只在 ~4 层连续中带;
  - 高阶 ODE solver 全部劣于 damped Euler;窗口位置搜索过拟合。
- 迁移分析:Inkling 的 native 3-pass 训练**已经解决了** TF-looped 用阻尼 Euler 在推理期硬凑的问题(收缩性由训练内建)。所以 TF-looped 的正收益(+2.64pp 级)**不可迁移**——它是给"没训过循环的模型"补循环,Inkling 已经有循环。可迁移的是负面知识的逆命题:(a) 任何绕过门控的 zero-shot 垂直注入(无 gate、无 calibration)大概率落在"naive reapplication"发散区;(b) loom adapter 若读跨 pass 实体,等价于在循环区引入额外 KV 依赖——G.2 证据说明 KV 通路不能省,但也说明**读写语义必须一致**,这支持 v6 zero-gated pre-o_proj 注入点选择(在 KV 写路径之后的 read 侧)。
- 2607.14427 halting rule(depth -38% 无损):迁移性中。Inkling 是 fixed 3-pass 无早停语义,但如果未来做 per-token pass 预算或 per-token 实体预算自适应,**先用稳定性规则做基线**是该文献的直接教诲。

## Q5:2025-2026 推理期 adapter / post-hoc routing 通用框架

**判决:两个可移植件,均非深度轴;外加 Depth-Attention 的 looped 训练先例是 loom 写作必须引用的最近训练系邻居。**

- TF-Engram(2607.07388,Qwen 系):train-free Engram,离线语料构建 phrase 记忆 + GPU/DRAM/SSD 分层 + early-exit 引导预取,Qwen3-0.6B 下游均分 57.6→59.4,**打过参数匹配 LoRA**。形态同族性:冻结主干+hidden-state injection+零主干改动。与 loom 的关键差异:注入内容是外部静态记忆,不是内部动态实体——loom 的"内部实体检索"新颖性不受影响,且 TF-Engram 的成功证明 post-hoc injection 形态本身可以赢 LoRA,是规则 A(机制 vs LoRA)判决的外部可行性佐证。
- ARIADNE(2606.19079):adapter 库 training-free 语义路由,23 任务 97.4% oracle、44 adapter 89.7% 选择准确率,**不碰 adapter 权重**。可移植思想:路由信号不必来自学习 router——任务/查询 embedding 的近邻结构即可。loom 对应物:router 打分的 query 侧可以是 hidden 的简单投影(现设计),不必为"router 表达能力"加复杂度。
- Depth-Attention(2606.05014,上海交大 LUMIA):跨层 value mixing 在 attention 内部、from-scratch 训练、FLOPs +<0.01%、无额外持久状态、**500M looped 3-loop val loss 2.208→2.194**。这是 loom headattn 的**最近训练系邻居且明确在 looped 架构上验证**——新颖性划界必须引用:它是训练的、稠密的(无 top-N 选择)、value mixing 在 value 侧而非 entity retrieval;但它占据"looped + depth-wise attention"的部分概念空间,v7 写作定位(三轴同现 exact-entity hard top-N)需要显式对照它。**注意:wave72/73 威胁表未收此条,属本轮新增威胁登记。**

## 行动映射(loom v6/v7 设计输入变更)

| # | 触发 | 动作 | 依据 |
|---|---|---|---|
| 1 | v6 判决前(零成本,本地 1 天) | **新增 zero-shot 探针臂 loom-zeroshot**:冻结模型,不训练任何参数,用现成结构做同 pass 相邻 ±2 层实体检索打分(键=实体 RMSNorm 输出,query=read 端 hidden 投影),additive zero-gated 注入,gate 用一组手工小值 {0.01,0.05,0.1} 扫描。它是 v6 六臂之外的**下界参照**:若 zero-shot 都 parity/win,说明机制收益可能大量来自结构注入而非学习路由,v6 win 的归因要打折;若 zero-shot 明显输,trained router 的价值被反证——两种结果都值钱 | 本轮 Q1-Q3 全部证据:zero-shot 垂直复用有效但需结构变换;BellowsKV 校准投影必要性 |
| 2 | stage-2 立项即生效 | **实体复用半径约束**:zero-shot/probe 实验的候选集限同 pass 相邻 ±2 层;跨 pass 实体只允许 learned router 触碰(且已是 v6 设计),不作为 zero-shot 基线的组成 | MiniCache/CommonKV/BellowsKV 三家局部性证据;wave27 跨 pass cosine 0.008-0.019 |
| 3 | stage-2 设计稿 §3 | **维持** zero-gated 恒等起步 + warmup 排程,无变更;**新增一行设计约束**:禁止任何"绕过 gate 的直接注入"对照臂(等价于 naive reapplication,TF-looped G.1 已证明发散区存在),对照臂必须经 gate | TF-looped 附录 G;delta-AttnRes additive 先例(wave70) |
| 4 | v6 diversity 探针(stage-2 增补,沿用 wave70 清单 5) | 跨 pass 同位实体 mean cosine **之外**,加测**同 pass 相邻层/相邻 head 实体输出余弦谱**——loom 实体介于 hidden 与 KV 之间,BellowsKV 的 input/cache 二分警告需要实测定性:若实体 cos 接近 hidden 侧(高),zero-shot 打分有意义;若接近 KV 侧(≈0),随机投影键的现状其实是必需品而非缺陷,写端可训练化的优先级进一步上调 | BellowsKV §2.1 |
| 5 | 判决解读节(写作纪律) | 新增引用:Depth-Attention(2606.05014)入威胁表——looped 架构上 depth-wise value mixing 的训练系最近邻居,val loss 2.208→2.194;新颖性表述修订为"trained dense depth-mixing(Depth-Attention/Loom 系)之外,exact-entity hard top-N post-hoc retrieval 零命中维持" | 本轮 Q5;wave73 R9 措辞纪律延伸 |
| 6 | per-token 自适应(若未来立项) | 先用 training-free 稳定性规则(halting/熵稳定)做基线,再评学习 router——looped 上学习 router 有失败先例、规则有成功先例,顺序不能反 | 2607.14427 双向证据 |
| 7 | TF-Engram 形态参照 | 规则 A 判决解读时引用:post-hoc injection 形态打败参数匹配 LoRA 有外部先例(TF-Engram 57.6→59.4),loom v6 若赢 LoRA 不是孤例而是形态级可复现——反之若输,不能归咎于"post-hoc 形态本身不行" | 2607.07388 |

## 检索记录与空白声明(备查)

- arXiv 一手核验(摘要页 ID-标题全对):2405.14366 MiniCache、2508.16134 CommonKV、2610.35023 BellowsKV、2510.11236 XQuant、2408.01890 LiSA、2403.03853 ShortGPT、2507.07996 CoLa、2606.06574 PoLar、2605.23872 TF-Looped、2607.14427 fixed-point、2306.03341 ITI、2310.01405 RepE、2607.26228 V-Steer、2606.19079 ARIADNE、2607.07388 TF-Engram、2606.05014 Depth-Attention。HTML 全文精读 10 篇。
- 幻觉防火墙记录:检索过程中命中三个错配 ID 未采信——2312.13290(号称 activation patching 实为散射测量)、2404.19509(号称 LaCo layer-skip 实为中文情景对话论文)、2304.04410(同型错配);正确层跳文献因时间预算未补扫,标记为**已知缺口**(LaCo 2311 系 layer-collapse 论文,不影响任何判决——其结论是训练期方案)。
- Q3 空白声明的检索词:activation patching cross-layer、attention output interpolation across layers、cross-layer activation replacement、residual stream interpolation inference、representation engineering layer swap、steering vector cross-layer transfer。全部阴性或错配。**这是"未找到"而非"不存在"——Semantic Scholar 引用链未扫,投稿前建议补一轮。**
- LiSA(2408.01890)边界记录:训练免费**不成立**(需要 tiny FFN 对齐训练),故只作"attention pattern 跨层相似性"的动机证据,不进 zero-shot 正例表。
- 未扫项声明:MoE 轴的 zero-shot expert 复用(wave71 车道 4 已封,不重开);非英文文献;OpenReview-only 条目(Kojima Vertical Attention 维持 wave70 处置)。

## 附:一手核验清单

| arXiv | 核验内容 | 状态 |
|---|---|---|
| 2405.14366 MiniCache | 摘要+方法节:training-free、方向插值、token retention、5.02×/-41%/5× 数字 | ✅ 一手全文 |
| 2508.16134 CommonKV | 摘要+方法节:SVD 相邻参数共享、training-free、自适应预算 | ✅ 一手全文 |
| 2610.35023 BellowsKV | §2.1 hidden 0.87 vs KV≈0、oracle 共享失败(§B.9)、3.6×@99%/13-14×@97-98%、calibration 最小二乘 | ✅ 一手全文 |
| 2510.11236 XQuant | 摘要:training-free+data-free、sub-1.4bit | ✅ 一手摘要+方法节 |
| 2408.01890 LiSA | 摘要+§5:需 tiny FFN 训练(排除出 zero-shot 表)、53-84% 层冗余注意力的动机数字 | ✅ 一手全文(边界) |
| 2403.03853 ShortGPT | 摘要+§4:BI 指标、删 10/40 层 MMLU -2.8pp、无需恢复训练 | ✅ 一手全文 |
| 2507.07996 CoLa | 摘要+§5:MCTS+gold feedback 协议(oracle 性质)、ARC-E 27.8→75.4(skip)、95.8(joint) | ✅ 一手全文 |
| 2606.06574 PoLar | 摘要+§3-4:training-free PoLar 存在性观察、预测网络、pass@1 +5.7~9.3、OOD MMLU-Pro 表 | ✅ 一手全文 |
| 2605.23872 TF-Looped | 摘要+§3+附录 G/N:damped Euler、45 格、naive K=4 发散、cache=none 灾难、窗口收窄律 | ✅ 一手全文 |
| 2607.14427 | 摘要:halting rule 4.94 均 loop 达 depth-8 质量、线性 router 失败 | ✅ 一手摘要(沿用 wave73 登记) |
| 2306.03341 ITI | 摘要+§3/§5.5:head 选择性干预、加法位移、非替换 | ✅ 一手全文 |
| 2310.01405 RepE | §3 结构核验:reading/control 均为 probe+调制,无跨层替换 | ✅ 一手全文 |
| 2607.26228 V-Steer | 摘要:training-free cached-V 乘法编辑、<18%→92% | ✅ 一手摘要 |
| 2606.19079 ARIADNE | 摘要:training-free adapter 路由 97.4% oracle | ✅ 一手摘要 |
| 2607.07388 TF-Engram | 摘要+§1-2:train-free injection 打过 LoRA、分层存储 | ✅ 一手全文 |
| 2606.05014 Depth-Attention | §4.4 looped 2.208→2.194、+0.01% FLOPs、from-scratch(非 zero-shot) | ✅ 一手全文 |

档案交叉引用:wave74-prefill-arch-scan.md(SwiftKV/YOCO/CLA 训练期系封案)、wave73-dsa-recipe-deepdive.md(2607.14427 登记)、headaxis-wave70-scan.md(delta-AttnRes additive/RMSNorm 先例)、loom-v7-stage2-design.md(行动映射落点)、molt-adaptation-analysis.md(wave27 跨 pass cosine)。
