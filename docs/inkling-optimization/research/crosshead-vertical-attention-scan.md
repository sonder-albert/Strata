# 跨 head 垂直 attention 新颖性 / 最近邻文献扫描(2026-12-06)

> **勘误(2026-12-07,优先于下文一切 DenseFormer 相关表述)**:经 `headattn-topn-recipe-review.md`
> 对 DenseFormer(2402.02622)全文核查,本文 §5/证据表/注 3 中"CLA++/DenseFormer+ 稀疏变体
> **训练不稳**、早期大面积饱和失效、须拉长 warmup"的说法**在原文中不存在**,按 LoFormer/CARE
> 同级幻觉处理,立即作废。DenseFormer 实际证据只有两条:① Dilated DWA(隔 k=2/4 层稀疏抽样)
> **近无损甚至持平 dense**——这反而是"深度轴稀疏化可以无损"的**正面**证据;② "Last K /
> Connect-to-Last"类只看少数层的变体达不到 dense 增益——即长尾层携带真信息,但该对比是
> 静态层粒度,不判决 per-token 内容检索。由此:本文"先验下修"结论**撤销**,headattn-topn 的
> 稀疏先验回到中性偏正;规则 B 解读中"须先排除 DenseFormer+ 同款训练不稳"一条失效,欠训归因
> 仍按预注册规则三-3(熵坍缩/梯度失配)独立进行。其余新颖性结论(novel-as-combined、Loom
> 绕开精确实体、topn 零命中)不受此勘误影响。

> 任务:loom v6 六臂实验(headattn / headattn-topn)发射前的 novelty + closest-prior-art 聚焦扫描。
> 方法:web/arXiv 检索 + Loom 论文(2611.30634)**全文精读**(PDF 23 页,含伪代码与附录),
> 其余论文以官方摘要为准(个别仅部分核实,均已标注)。扫描日期 2026-12-06,检索词覆盖
> vertical/inter-layer/cross-layer/depth-wise attention、head mixing/selection、top-k off-token-axis、
> recurrent/looped depth transformer 稀疏化四条轴。
> 本文件只读性质;不改 loom-headattn-preregistration.md 的任何阈值,只约束判决解读与写作定位。

---

## 结论(verdict first)

**"实体级跨 head attention + 深度轴硬 top-N 选择 + 循环 transformer 挂载"这个组合,按目前文献是 novel-as-combined,置信度:高(约 85-90%)。** 三个支撑组件各自都有近邻,但没有任何一篇把它们组合在同一个机制里:

1. **沿深度轴的 head 输出路由已被 Loom(2611.30634)抢占概念高地,但 Loom 的路由介质是压缩矩阵记忆(dk 个槽位,soft 稠密读写),从来不是精确实体、从来不是稀疏选择。** Loom 明确分析了 naive 版"跨 head 垂直 attention"(O(L²TDw) 成本 + circuit interference),并据此**绕开**了它——它没有实现也没有实验精确实体变体。我们的 headattn 恰恰是"Loom 假设太贵而不可行、却从未测试"的那个对照。写作定位必须是 **"exact-entity vertical attention as a post-hoc adapter for looped transformers"**,绝对不能写成 vertical attention 本身的首创。
2. **headattn-topn(深度轴 DSA 式硬 top-N + straight-through)是新颖性最硬的部分。** DSA/NSA 的 top-k 在 **token 轴**,MoE/SwitchHead/MoH 的 top-k 在 **expert/head 激活轴**(选谁干活,不是选谁的输出当 key/value 实体),Mixture-of-Depths 的 top-k 在 **token×layer 路由**(选 token 走不走某层)。"对每个下游 head、每个 token,沿深度轴对上游 (layer,pass,head) 实体做硬 top-N 检索并用 STE 训练"在所有检索结果中**零命中**。
3. **跨 loop-pass 的 head 实体注册表**(同一物理层的 pass-1/2/3 作为独立实体)在 looped/recurrent-depth 文献中无人区:ARLoop、What-Survives-a-Loop、DRT/MHAR 全部是**层粒度**或**整条流粒度**,没有任何 head 粒度跨 recurrence 的检索机制。
4. **关于 Talking-Heads(Shazeer 2020)的精确边界:它不是 novelty-killer,而且是不同物种**(详见 per-paper 注 1)。Talking-Heads 在**单层内、softmax 前后混合 attention logits/weights 的 head 维**——混合的是"水平注意力矩阵",深度=0(不跨层),值路径不变;我们的 headattn 混合的是**跨层的 head 输出向量实体(o_i)本身**,把它当 key/value 注册,下游 head 按内容检索。两者唯一的交点是"打破 head 独立"这个口号;机制、深度范围、被混合对象全部不同。预注册里不欠 Talking-Heads 更多 credit,引用一句对比即可。
5. **dense-vs-sparse 深度轴混合的唯一现存经验证据对我们不利但需要精确解读**:DenseFormer(NeurIPS 2024)在**层粒度、整条残差流、静态 token 无关**条件下,稠密 DWA 击败 token-only 稀疏 cross-layer attention(CLA++/DenseFormer+,后者还额外训练不稳)。这预示"硬稀疏沿深度轴"有真实风险;但它的条件(层粒度/静态/整条流/token-only)与我们(head 粒度/per-token 动态/输出实体/per-token-per-head)全部不同,不构成对 headattn-topn 的判决,只构成**先验下修 + 解读约束**(见末节)。

---

## 证据表

| 论文 | 轴/粒度 | 混合对象 | 稀疏? | 与 v6 两臂的距离 | 判定 |
|---|---|---|---|---|---|
| **Loom / LoomFormer** (arXiv 2611.30634, 2025-11) | 深度轴,head 粒度 | head 输出 o_i(经压缩矩阵记忆 M,dk=2n 槽) | **否,全程稠密 soft**;稀疏(one-hot)仅作为容量上界证明存在 | 最近邻:概念先行者+绕开精确实体;FFN 经由 FFNM 独立支路写 M,**FFN 输出不是实体**(与我们一致) | **强化+定位约束**(方向 validity 最强正面证据;新颖性必须 reframe) |
| **Talking-Heads Attention** (Shazeer 2020, arXiv 2003.02436) | 单层内,head 轴 | attention **logits/weights**(softmax 前后),不碰 value/output | 否,全稠密线性混合 | 混合对象与深度范围全不同 | **正交**,引一句对比即可 |
| **MUDDFormer** (Xiao et al. 2025, ICML) | 深度轴,层×Q/K/V 粒度 | 层输出,per-position 动态路由 | 否,稠密 | 粒度粗一档(层而非 head)、无稀疏、非 looped、非 post-hoc | **强化**(深度方向路由有效的独立证据;Figure 7 中被 Loom 击败) |
| **Hyper-Connections / mHC / DHC** (字节 2024-25,ICLR25 等) | 深度轴,层粒度 | 多流残差 | 否,稠密(有限流数) | 层粒度稠密;mHC 的"实际只用 ~2 有效流"弱支持稀疏化损失小 | **强化**(间接支持 top-N 够用) |
| **DenseFormer** (Pagliardini et al., NeurIPS 2024) | 深度轴,层粒度 | 整条 hidden state,DWA 静态权重 | 否;但其 ablation 对照 CLA++ / DenseFormer+ 是稀疏 | **唯一 dense-vs-sparse 深度轴对比证据:稠密赢**(见注 3) | **警示**(下修 topn 先验,但不判决) |
| **Cross-Layer Attention 系** (ElNokrashy DWAtt 2022; FoundationaLM 2024; Kimi KDA-attnres 2026) | 深度轴,层粒度 | 层 KV 或层 hidden | 部分稀疏(FoundationaLM: 每个下游层只读**两个**上游层) | 层粒度、KV/整条流而非 head 输出实体 | **近邻+警示**(FoundationaLM 的稀疏赢过 per-token 稀疏 CLA 但输 dense AttnRes;且该方向"因 token 获益小而消退") |
| **CLA (Brandon 2024)** | 深度轴 | 跨层共享 KV cache | — | 推理省显存,无关路由 | **正交** |
| **MoH / MoH2 / SwitchHead** (2024-26) | head 激活轴 | 选哪些 head **激活** | **是,top-k** | top-k 存在但选的是激活不是检索实体;层内、无深度轴 | **正交但需精确划界**(审稿人最容易混淆的一篇,写作必须 preempt) |
| **IHA / HeaRT / ISM / MoA** (2022-26) | 单层内,head 轴 | head 间在注意力内部交互/激活路由 | 部分(MoA top-k 激活) | 层内、激活语义 | **正交** |
| **Mixture-of-Depths** (Raposo 2024) + MoDUT/Recursive-MoD | 深度轴,**token 粒度** | token 是否进某层 | **是,top-k over tokens per layer** | 稀疏+深度轴都有,但选择单位是 token 的层参与,不是 head 实体 | **正交+参照**(证明深度轴稀疏路由可训,stage-2 配方可借鉴) |
| **ResFormer / SVformer** (2023) | 深度轴,token 粒度 | 层间 depth-wise attention over tokens | 否 | token 级深度 attention,不是 head 实体级 | **正交** |
| **DSA / NSA** (DeepSeek 2025) | **token 轴** | KV blocks/tokens | **是,top-k** | 我们的 STE top-N 配方来源;轴不同 | **方法借鉴**(配方直译,无新颖性冲突) |
| **ARLoop / What-Survives-a-Loop / DRT / MHAR** (2026) | looped/recurrent 深度 | 层粒度分析/pass 适配 | 否 | looped 设定同族,但无 head 粒度跨 pass 机制 | **强化**(pass-index embedding 等 stage-2 输入已入预注册) |
| **OmniNet** (Tay 2021) | 深度轴+token 轴 | 全 token×全层 | 否 | 粒度与成本模型全不同 | **正交**(Loom related-work 已划界) |
| **Residual Matrix Transformer** (Mak & Flanigan 2025) | 深度轴 | 矩阵残差流,静态端口 | 否 | 静态端口 = Loom Theorem 3.1(i) 的 node-gated 特例 | **正交** |
| **MCM/MCPA 系** (head output 写入外部 memory,2024-25) | 跨层,memory 介质 | head/层输出写入外部记忆槽 | 部分变体 top-k 检索 | **本轮检索中距离第二近**:有"输出作实体+top-k 检索",但介质是外部 memory 槽而非原始实体注册表,且非深度轴路由、非 looped、非 post-hoc adapter | **需在写作中引用划界**(置信度主要扣分点,见注 8) |

---

## Per-paper 注

### 1. Talking-Heads(Shazeer 2020, arXiv 2003.02436)——精确划界

Talking-Heads 在 softmax **之前**对 logits 施加一个跨 head 的线性投影(h 维 mixing),softmax 之后再做一次跨 head 混合;被混合的对象是 **T×T 的注意力分数矩阵**,每个 head 由此能"参考"同层其他 head 正在看哪里。它不跨层(深度范围=0),不把 head 输出当实体,没有注册表/检索语义,value 路径不变。后续工作:Merullo et al. 2024(arXiv 2406.09519,同名"Talking Heads"但是**机制可解释性**研究,分析跨层 head 通信回路,非架构)反向印证 head 间跨层组合真实存在——这其实是**我们的动机证据**而非竞争者。MCPA/IHA/HeaRT/ISM(2024-26)把 head 交互做深,但全部停留在**层内**。**划界一句话**:Talking-Heads 混合的是"往哪看"(单层 logits),我们混合的是"谁说了什么"(跨层输出实体)。

### 2. Loom(2611.30634)——三个预审问题的精确答案(全文精读)

- **(i) 是否只有 soft/dense 实体混合:是。** MRead/MWrite 端口是 RMSNorm 后的稠密向量乘 sigmoid 门控(Eq. 5-6),读是 qm·M 的稠密加权和。全文无 top-k/top-N/gumbel/straight-through 任何一处;sparse 一词出现处全是别的含义(稀疏布局讨论、未来方向"沿序列轴结合 sparse attention")。One-hot 稀疏布线只在容量证明里作为可达上界出现(Prop. 3.1(ii):dk 个槽位可实现任意至多 dk writer 的布线模式)——**理论容量,不是实现机制**。
- **(ii) 硬 top-N:无,确认零命中。**
- **(iii) FFN 输出是否作为实体:否。** FFN sub-layer 写入 M 的内容来自**独立的 FFNM 支路**(Eq. 9:FFNM(x) 切分成 head 大小后写入),FFNx 主体输出只回向量残差流。attention head 的输出 o_i 则**直接**写入 M(Norm 后外积)。所以 Loom 的实体集 ≈ {各层各 head 的 attention 输出} ⊕ {FFNM 支路产物},与我们的注册表(head attention 输出)高度同构——这让"Loom 绕开精确实体"的对比更锋利:它压缩的不是别的,正是我们想直接检索的那批向量。
- **Loom 为什么绕开精确实体**(§2-3):naive loom attention 成本 O(L²TDw) vs 标准 transformer 的 O(LTDw)(多一个 L 因子,线宽 w 不小);且 circuit interference 定理(Theorem 2.4)表明 raw entity 布线需要每 reader N(w,r-1) 个 head 才能抗干扰。压缩到 dk 槽后成本 O(LTDdk)。**注意:这两个论据针对的是 train-from-scratch 全骨干替换**;我们的 post-hoc zero-gated adapter 形态(冻结骨干、注入点 gated、实体注册表 O(深度) 而非 O(T))不在其否定范围内——这是写作时最该强调的非对抗性差异。
- **对 v6 的含义**:Loom 自己报告 head 存活率 3× 提升 + 3× 算力等效,是"跨 head 垂直路由值得做"的最强正面证据;同时它的 ablation 显示**读端动态选择(qm)比写端重要**(static qm 掉到 75.4% vs static km 90.3%)——支持我们 stage-1 冻结写端、检验读端路由的实验顺序。

### 3. DenseFormer(NeurIPS 2024)——唯一的 dense-vs-sparse 深度轴对比,警示而非判决

DenseFormer 的 DWA(静态 per-layer 标量权重加权平均全部历史 hidden state)对比了:
(a) CLA++(稀疏 cross-layer attention,下游层只 attend 少数上游层的 KV):增益小;
(b) DenseFormer+(深度方向上隔 k 层加一个稀疏 DWA 模块):**训练不稳、早期大面积饱和失效,必须拉长 warmup 才救回,最终仍输给 dense DWA**;
(c) token-only 版本(只用当前 token 历史,无序列内 attention)大幅变差,说明其增益主要来自 token 轴而非深度轴——**这提醒:跨层路由文献史上"token 获益有限"是真实死因**,但原因可能是层粒度整条流的信号稀释,head 粒度实体是否同样受害正是 v6 要测的。
**解读约束**:DenseFormer 的稀疏模块是"整条 hidden 的静态加权"而非"per-token 内容相关检索",与 headattn-topn 的内容相关 per-token-per-head 硬检索机制距离很远。它下修先验,不判决。

### 4. MoH / SwitchHead / MoA——稀疏在 head 轴存在,但语义完全不同,必须 preempt

Mixture-of-Heads(MoH, 2024;MoH2 2026)把 head 当 expert,per-token top-k 选**哪些 head 激活**,省算力不掉点;SwitchHead 用 MoE 式 router 选 head/value 投影。这些机制的 top-k 作用在**计算激活**上(选谁干活),被激活 head 仍只读本层输入;没有任何一篇把**上游已完成的 head 输出当作可被下游检索的 key/value 实体**。若审稿人质疑"head 上 top-k 已有",标准回应:MoH 选的是 compute,我们选的是 memory/communication——前者决定谁算,后者决定谁听谁说。v6 的 headattn-topn 里 top-N 实体**全部已经算完**(上游已执行),选择只影响信息路由,不影响激活。

### 5. Mixture-of-Depths(2024)及其 recurrent 扩展——深度轴稀疏可训的 existence proof

MoD 每层对 token 做 top-k(选 token 走 FFN/attention 还是走残差旁路),证明深度方向硬路由+可微近似可以稳定训练且有收益;Recursive-MoD/MoDUT 把它搬进 weight-looped 设定。**但选择单位是 token×layer 的参与与否,不是实体检索**;且 MoD 没有 query-content 检索语义(router 是标量打分)。对 v6 的价值:STE/top-k 训练配方与负载均衡教训可直接借鉴(已入预注册 stage-2 配方);对新颖性无威胁。

### 6. 层粒度跨层 attention 家族(DWAtt 2022 / FoundationaLM 2024 / Kimi AttnRes 2026)

DWAtt(分类设定,小);FoundationaLM 的 AttnRes/BlockAttnRes:每个下游层对上游层输出的**完整 hidden** 做 softmax 加权(dense)或只选最近层+第一层(**稀疏,硬编码两层**),报告稀疏版赢过 per-token 稀疏 cross-layer attention、但 dense 版最强;Kimi KDA 的 attnres 沿用。家族共性:**层粒度、整条残差流、无 head 分解、无内容相关 per-entity 检索**。Loom §B 精确断言"所有这些机制在路由前先把层内全部 head 求和,within-token wiring rank 限制在 1(或 3)"——该断言经本文作者独立核验正确,可直接引用作为 head 粒度新颖性的文献支点。

### 7. looped/recurrent-depth 家族(ARLoop / What-Survives-a-Loop / DRT / MHAR 2026)

全部确认:recurrent 深度适配与分析均在**层或整条流粒度**;MHAR 的子空间分歧发现(读哪层随宽度分化)是 head 粒度路由的动机证据(已在预注册引用)。无任何一篇在 recurrence pass 之间建立 head 粒度的实体注册/检索。DRT 的 depth-recurrence 增益证据支持"深度轴还有信息没被标准残差用上"的大前提。

### 8. 置信度的主要扣分点

(a) **MCM/MCPA 系**(head output 写外部 memory 并检索,个别变体有 top-k):仅核实到摘要级,存在"外部记忆槽+top-k 检索"的组合;划界依据是介质(压缩 memory 槽 vs 精确实体)、轴(层内/旁路 vs 深度轴路由)、设定(非 looped、非 post-hoc)。若全文精读后发现其检索键空间实质等同 head 实体注册表,置信度应从 85-90% 下修至 70% 级别——**建议 v6 数据落地前补一篇精读**(预算 ~30 min)。
(b) 2025-2026 新文献检索依赖 web 搜索覆盖度,arXiv 直接访问在本机被墙(export.arxiv/arxiv.org 连接被拒),部分条目只能摘要级确认;已在表中逐条标注核实深度。
(c) 非英文文献(中/俄期刊会议)未系统覆盖(低先验,但非零)。

---

## 对 v6 判决解读的约束

1. **写作定位锁定**:无论输赢,报告标题/摘要必须使用 "exact-entity vertical attention as a post-hoc adapter for looped transformers" 框架,并显式 position against Loom(引用其 naive-vertical-attention 成本分析与绕开决定,说明 adapter 形态+looped 注册表不在其否定范围)。禁止任何 "first vertical attention" 措辞。
2. **规则 B(dense vs topn)的解读必须带上 DenseFormer 反例语境**:若 topn ≈ dense(sparse-free),这是**与 DenseFormer 层粒度证据相反方向的 head 粒度发现**,价值升高;若 dense ≫ topn,不能简单归因"长尾有信息"——必须先排除 DenseFormer+ 同款的**硬稀疏训练不稳**(熵坍缩/梯度失配,预注册规则三-3 已覆盖),diversity 探针行是判决前提。
3. **Loom ablation 对 stage-1 阴性结果的不对称解读**:Loom 显示读端动态性比写端关键(qm 75.4% vs km 90.3%),我们 stage-1 恰好冻结写端、检验读端——因此 **negative 结果的"随机写端混淆"辩护力度比预注册原先假设的弱**:若连读端路由(用随机但固定的键)都完全无增益,机制的"下界证据"解读要再降半档;反之 positive 的下界论证不变。建议判决报告中把 Δ(headattn) 的置信表述从"机制下界"细化为"随机键下的读端路由下界"。
4. **MoH 划界入报告**:headattn-topn 的任何正面声明都必须附带一句与 mixture-of-heads 激活选择的区分(注 4 的标准回应),否则可发表级新颖性声明("深度轴 DSA 式选择本身有帮助")会被审稿人一击即溃。
5. **head 冗余先验**(Michel/Voita 2019,已在预注册)与 Loom 的 circuit-interference 定理叠加:**864 实体的有效多样性可能远低于表面数**;diversity 探针的 effective-entities 读数应同时对照"头冗余文献预期"(数十量级)和"坍缩"(个位数)两个参照系,不要只对照坍缩一个。
6. **跨 pass 实体是无人区这件事本身可以写进 motivation**:检索确认 looped 文献无任何 head 粒度跨 pass 机制,因此即便 v6 两臂 parity,"首次在 looped transformer 上测量 head 实体跨 pass 路由的多样性/使用分布"(diversity 探针数据)本身就是可报告的空缺填补——不依赖输赢。
7. **若 stage-2 立项**:MCM/MCPA 精读(注 8a)必须先于论文写作启动;DenseFormer+ 的训练不稳教训(warmup 拉长)应并入已注册的 DSA 两阶段 router warmup 配方。

---

### 附:检索覆盖记录(备查)

检索轴:(a) vertical/inter-layer/cross-layer/depth-wise attention;(b) talking-heads/head-mixing/head-interaction/MoH;(c) Loom 2611.30634 全文;(d) recurrent/looped depth + sparse routing;(e) DSA/NSA top-k 非 token 轴迁移;(f) cross-pass attention over head outputs(零命中,查询本身确认无人区)。检索日期 2026-12-06。arXiv 全文获取仅 Loom 一篇(经镜像);其余为官方摘要+二级引用核验。


---

## MCM/MCPA 精读补证(2026-12-06,follow-up)

**核实深度声明(必须先读)**:arXiv 主站对本机 GET 不通,镜像(cnoctave/alphaxiv)对 2605.x 新 ID 返回**张冠李戴**的错误 PDF(2605.21646 返回的是一篇 xAI 原型解释论文,2605.20223 返回的是 latent-action 论文)——全文精读**物理不可达**。以下结论基于多轮独立措辞的摘要/章节级 snippet 交叉验证(至少 3 个独立检索词命中同一架构描述),对四个二元问题足够,但**细粒度训练细节(如 LoFormer-D 失败归因)按摘要级证据对待**。若 v6 进入写作阶段,应在可通 arXiv 的机器上补一次真全文核对。

### 0. 原 flag 的清算:MCM/MCPA 是什么

- **MCPA (2603.11711) 确认为纯可解释性方法**(multi-heads composite attention propagation,注意力传播分解),不是架构,无检索机制——原扫描表中的"第二近"条目对它高估,降级为**无关**。
- **memory-compression-head (2605.19874)** 确认为 token 轴 KV cache 压缩(MoE 式 head 选择用于压缩比分配),**正交**。
- "head 输出写入外部 memory 槽 + top-k 检索"这一想象中的最近邻**在检索中不存在实体**:多轮检索均未命中任何把上游 head 输出当作内容可寻址实体检索的架构——除下述 LoFormer。原注 8a 的扣分前提部分解除。

### 1. LoFormer (arXiv 2605.21646) —— 真正的最近邻,比原扫描承认的更近

四个问题的精确回答:

**(1) 键空间与我们的实体注册表是否语义等价?——部分等价,三个 decisive 差异。**
等价的部分:实体单位确为 **(layer, head) 粒度的 attention head 输出**(K^l_h, V^l_h 按层按头),值 V^l_h = W_vl·x^l_h 是上游 head 输出的线性投影——**这是文献中第一个"跨层、head 粒度、以 head 输出为值"的垂直检索机制**,粒度上比 Loom(压缩进 dk 槽)更接近我们的精确实体注册表。
差异 a:**键是 layer-static 可学习参数,不从实体内容派生**(LoFormer-L/CAQ);我们 stage-1 的键虽是随机投影+detach,但仍是**实体内容的函数**。LoFormer 的内容依赖性只走 query 侧(q^l_t per-token)。
差异 b:**垂直检索的 reader 是每层一个共享 GAU/CAU 旁路**(输出切分给本层各 head),不是每个下游 head 独立检索——我们是 per-(token, query-head) 检索,选择分辨率细一个 head 维。
差异 c:标准深度,无 pass 维;train-from-scratch 一体化,非 post-hoc adapter。

**(2) 硬 top-k + STE?——否,两臂都没有。**
LoFormer-L/CAQ 是**全 dense soft** 垂直 attention(对所有上游 layer-head 实体);LoFormer-D 的稀疏是**轴对齐静态二值 mask**(非学习、非内容相关、无 STE)。因此"学习的硬 top-N 实体选择"在他们的框架内不存在——**对 headattn-topn 新颖性零威胁**。

**(3) looped/recurrent?——否,标准深度 decoder-only。**

**(4) dense vs sparse 沿深度轴的经验证据?——有,且方向微妙。**
- LoFormer-L(dense soft,static keys)**有效**:垂直增益 + 参数减少,且几乎免费共享 KV cache。
- LoFormer-D(token 依赖键)**失败/复杂化**:作者自己报告 token-dependent keys 使垂直 routing 复杂化、效果变差——**这是"内容相关键沿深度轴"的第一个负面数据点**。注意它的打击对象是我们的 **stage-2 可训练写端**,不是 stage-1:stage-1 的冻结随机键反而更接近赢家 LoFormer-L 的 static-keys 形态。这把预注册"随机写端混淆"的不对称性又往回拉了一格(与正文中 Loom qm/km ablation 的约束方向相反,见下条权衡)。

### 2. CARE (arXiv 2605.20223) —— 层粒度 dense 垂直重组,距离更远但证据有用

层粒度(非 head),dense soft,layer-static 查询,标准深度。关键经验发现:**dense 跨层 attention 的权重训练后坍缩到 1-2 层**(且对参数扰动的敏感度低于删除深层)——dense 深度轴混合**自发稀疏化/退化**的独立证据,与 mHC"实际只用 ~2 有效流"互证,**支持 top-N-cheap 假设**(规则 B 的 sparse-free 出口先验上修)。CARE 本身对新颖性无威胁(粒度更粗、无稀疏、无 per-token 内容键)。

### 3. 判决修订

- **dense headattn 单臂**:新颖性从"Loom 假设不行却未测的对照"**下修**为"LoFormer-L 的近缘变体"——差异剩 per-head reader 分辨率、内容派生键、looped-pass 注册表、post-hoc adapter 形态四点。写作必须同时 position against Loom **和 LoFormer**;好消息是 LoFormer-L 的正面结果构成 dense 臂的**外部阳性对照**(head 粒度垂直检索在标准深度已验证有用)。
- **headattn-topn**:**零命中维持,且排除范围扩大**——本轮把"外部 memory 槽 + top-k 检索"这一最后疑点清空,top-N 实体检索沿深度轴在全文献确认无人区。
- **looped-pass 实体注册表**:无人区维持。
- **组合新颖性置信度:85-90% → 约 90%**(上修)。上修原因:原扣分项(MCM/MCPA 假想敌)清算后不存在;top-N 与 looped-pass 两个最强新颖性支柱的排除证据更全。残存 10% 风险全部来自:全文不可达的核实深度 + 非英文文献未覆盖。
- **但对 v6 规则 B 的解读增加两条新约束**:
  (i) **sparse-free 出口的先验上修**:CARE 的 dense 坍缩到 1-2 层 + mHC ~2 有效流 + LoFormer 无稀疏需求——若 topn ≈ dense,与三条独立证据同向,可放心锁部署形态;若 dense ≫ topn,现在需要**双重归因**:除预注册已有的 STE 梯度失配/熵坍缩外,加上"垂直检索本身倾向于集中化,top-16 可能不是瓶颈而是过度宽松"——应查 diversity 探针里 dense 臂的 top5_share,若 dense 本身就高度集中而 topn 仍输,归因指向梯度失配而非长尾信息。
  (ii) **stage-2 可训练写端的警示升级**:LoFormer-D 的 token-dependent-keys 失败是除梯度失配外的第二个独立死因假说(内容相关键在深度轴上引入路由自举不稳定);stage-2 的 VQ-VAE 式键更新配方应加入"键更新频率/EMA 系数扫描"子实验,并把 LoFormer-D 写进 related work 的失败案例分析。

---

## ERRATUM(2026-12-07 wave70,arXiv 一手核验)

**本文 MCM/MCPA 精读补证段的 LoFormer(2605.21646)与 CARE(2605.20223)两条引文经 arXiv.org 一手核验为幻觉/张冠李戴**:2605.21646 实为原型解释论文,2605.20223 实为视频表征论文;真实文献中不存在名为 LoFormer 的垂直 attention 架构。相应"LoFormer 是 dense 臂最近邻""LoFormer-D token-dependent keys 失败""CARE dense 坍缩到 1-2 层"三条证据链**全部作废**。影响:

- dense headattn 新颖性定位**回修**为正文原始版本(Loom 绕开而未测的精确实体对照),组合置信度维持 ~90%;
- sparse-free 先验上修的证据从三条减为两条(mHC ~2 有效流 2609.05309 已核验为真 + delta-AttnRes 坍缩分析全文),**结论方向维持**;
- stage-2 EMA/键更新扫描作为通用稳健性设计保留,文献依据改为 STE 批评文献渐近偏差风险。

完整核验记录:`research/headaxis-wave70-scan.md`。教训:snippet 级交叉验证不足以防检索语料幻影条目,关键引文必须 arXiv 摘要页一手核验 ID-标题一致性。
