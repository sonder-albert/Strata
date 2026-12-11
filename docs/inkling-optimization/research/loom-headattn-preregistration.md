# loom headattn 臂判决树预注册(2026-12-06,v6 确认轮适用)

> 预注册时间:2026-12-06,Kaggle 配额刷新(12-12)之前、v6 六臂实验点火之前。
> 适用范围:`run_loom_singleproc.py` 六臂(base / lora / headattn / headattn-topn / sidecar / headcar),
> 每臂 250 步,单进程单骨干,SparrowND+AdamW 优化器,样本序与初始化跨臂一致。
> 解析器:`~/dageno-modelbench/kaggle-loomsidecar/tools/parse_loom_verdict.py`(已含本文全部规则,本文是它的语义说明)。
> 本文档在实验数据落地**之前**写成,判决时不得事后修改阈值;如需修改,另开文档并标注为 post-hoc。

---

## 一、实验要回答的问题(用户 2026-12-06 steer 的精确化)

用户假设:attention 既然沿 token 轴做(水平)、FFN 沿特征轴做,那么 **head 轴(垂直/深度方向)也可以做 attention 或类 attention 操作**;Loom 原论文没有 top-N 稀疏概念,应测试:

1. **完全自由的稠密跨 head attention**(`headattn`):每个 head 以 softmax 读取**所有上游 (layer, pass, head) 实体**(键/值为上游 head 的 attention 输出切片),注入点 zero-gated pre-o_proj,实体注册表与上下文长度 T 无关(E ≤ 12×24×3 = 864 上限,~130KB/序列)。
2. **DSA 式稀疏变体**(`headattn-topn`):per-(token, query-head) **硬 top-16 实体选择** + straight-through softmax 梯度——深度轴上的 DeepSeek Sparse Attention 类比。

stage-1 有意限定:write keys/values 为**随机投影 + detach 常量**(不训练)。因此:

- 正面结果是路由机制的**下界证据**(随机特征对照下仍赢 ⇒ 机制本身有效,可训练写端只会更强);
- 负面结果**不构成机制死刑**,只降优先级——判决树如实编码这一不对称性(见四-5)。

对照纪律:`lora` 为参数匹配对照(4.31M,比 headattn 3.24M 多 33%——对 headattn 系是**保守方向**对照,打平时按 1.33× 参数差修正解读,偏向低估 headattn);`base` 为训练信号 sanity anchor;`sidecar`/`headcar` 为矩阵记忆族参照。

## 二、主判决规则(WIN 阈值 0.05 nats,last-10 mean 口径)

记号:`Δ(arm) = last10_mean(arm) − last10_mean(lora)`;负值 = arm 更好。噪声带宽 ±0.02–0.05 nats。

### 规则 A:headattn 系 vs LoRA(机制是否转移)

| 条件 | 判决 |
|---|---|
| Δ(headattn) < −0.05 或 Δ(headattn-topn) < −0.05 | **机制转移成立 → stage-2 立项**:写端可训练化(键训练 + 防坍缩约束)、Metal 推理适配设计、规模放大。 |
| −0.05 ≤ Δ ≤ +0.05(两臂都) | **parity → 按预注册 DROP 主线**,转 MoTA/ctrlgate 优先级。例外:若同时 topn-vs-dense 显示 sparse 无成本(规则 B parity),可把 headattn-topn 降级保留为"零成本免费午餐候选"存入 backlog,不投入 stage-2 训练预算。 |
| Δ > +0.05(两臂都) | **比纯参数增益更差 → 机制有害于该规模**,DROP;写报告说明随机写端混淆不豁免此判决(有害信号强于下界论证)。 |

### 规则 B:topn vs dense(稀疏化是否免费)

| 条件 | 判决 |
|---|---|
| \|last10(topn) − last10(dense)\| ≤ 0.05 | **稀疏免费 → 部署形态锁定 top-N**(推理 scan 成本从 O(E≈864) 降到 O(16),~2% FLOPs 税基本归零;Metal kernel 只需 16 实体 gather)。 |
| topn 显著优于 dense(< −0.05) | **DSA 式选择在深度轴上本身有帮助**(去噪/路由锐化效应)——这是可发表级别的独立发现,写进实验报告并优先社区 PR。 |
| dense 显著优于 topn(> +0.05) | **长尾实体携带真信息**:若规则 A 同时判定机制转移,stage-2 必须含 scan 优化设计(或增大 N 扫描 N∈{16,32,64} 曲线);推理成本重估。 |

### 规则 C:sanity 与截尾

- `lora − base` 应 < 0;若 ≥ 0,整轮训练信号存疑,所有机制判决降级为 INSUFFICIENT,先查训练管线再解读。
- 任一臂 TRUNCATED(steps < max(30, 60%×250=150)或 kernel 未完成):该臂判决为 **INSUFFICIENT DATA,不构成机制 kill**;12-12 后 500 步确认轮补判。v5(无 checkpoint 修复,headattn 必 OOM 截尾)的数据一律只作参考,不进判决。
- selftest 任一 FAIL:该臂数据作废,integration defect,先修再训。

### 规则 D:部署税修正(推理成本进入"显著赢"门槛)

LoRA 折叠后推理零成本;headattn-topn 有非零但很小的成本(16 实体 gather + 零增益时 fold 掉);稠密 headattn 的 O(E) scan 在 batch-1 decode 是显式税。因此规则 A 的"赢"在语义上是"赢到值得付部署税":

- stage-1 的 0.05 nats 门槛作为**初审**;进入 stage-2 前必须完成 Metal 侧成本实测(scan/gather 实测 μs/token),若训练增益换算的 tokens/s 收益 < 部署税,降级为 backlog。
- 反过来,**headattn 系的实体注册表 O(深度) 而非 O(T)** 是它相对 sidecar/headcar 矩阵记忆(M ∝ T,生产长上下文下每 token 150KB 级字节税)的结构性优势:sidecar/headcar 即使训练赢了,判决时必须先扣除长上下文字节税再与 headattn 系比较。

## 三、失败模式清单(判读时对照,防止把缺陷当结论)

1. **零初始化逃逸失败**:gate_inject 梯度在 step-0 已验证 > 0(smoke max ~150–210),但若 250 步后 gates 仍 ≈ 0(gate norm 已由 v6 loss 行的 `|g|max` 字段覆盖,解析器直接从日志读取),则"parity"应解读为"adapter 未激活"而非机制无效。
2. **随机写端坍缩混淆**:write_k 不受训,实体键的分布质量依赖随机投影质量;negative 结果不排除"可训练写端救活"——已在 stage-2 立项条件中编码。
3. **top-N 梯度偏差**:straight-through 的 dense-softmax 梯度与硬稀疏前向不匹配,top-N 臂欠训是已知噪声源;若 topn ≪ dense,先检查是否梯度失配(熵坍缩),再下"长尾有信息"结论。
4. **跨 pass 实体污染**:注册表跨 loop pass 共享是设计意图(pass-3 读 pass-1/2),但也意味着 pass 间分布漂移会进 logits;若所有臂(含 lora)在后 1/3 步数发散,先怀疑 shared-registry 稳定性而非机制。
5. **T4 bf16 编译禁用**(Tesla T4 cc7.5 不支持 bf16 inductor 编译)使 v6 eager 路径步时不可控;步时只影响配额效率,不影响判决数学,但若因此截尾按规则 C 处理。

## 四、判决后的行动映射

| 判决组合 | 行动 |
|---|---|
| A-win + B-sparse-free | stage-2:可训练写端(VQ-VAE 式 stop-grad / EMA 键更新,防坍缩;文献调研结论到时并入),N 扫描,Metal gather kernel 原型;同步写 HF/上游 PR 草稿(用户要求社区贡献)。 |
| A-win + dense-wins | stage-2 同上但加 scan 优化子课题;Metal 成本重估后再定部署形态。 |
| A-parity + B-sparse-free | DROP 主线;headattn-topn 作为零成本候选入 backlog,不投训练预算。 |
| A-loss | DROP,报告归档;写端随机混淆如实记录为限定条件。 |
| 全体 INSUFFICIENT | 确认轮(500 步,修 gate-norm 日志)再判,不立新方向。 |

## 五、与既有 settle 的接口

- Loom 原论文矩阵记忆路线**推理侧已关闭**(SKILL.md 12-05/12-06 条目:decode 84.6–92.3% of baseline,M∝T 字节税);本实验是 head 级路由机制的独立检验,**不是给矩阵记忆翻案**。sidecar/headcar 两臂仅为参照系,其"赢"不自动翻案——需先过长上下文字节税核算。
- 优化器 muon 系(SparrowND)为全臂统一,符合用户 standing order。
- 本线优先级:架构魔改(本线在内) > infra 重构 > draft;与 MoTA/ctrlgate 的竞争关系按规则 A-parity 出口裁决。

---

## 六、文献定位补编(2026-12-06 深夜,数据落地前;不改任何阈值,只规定写作定位与 stage-2 设计输入)

平行文献核查(subagent,8-12 检索预算,一手来源)结论:

**新颖性精确边界**:
- 稠密 per-token per-head 垂直路由的**概念**已被 Loom(2611.30634)抢先发表——它甚至明说"naive vertical attention over raw head entities is expensive"然后绕开它。**但 Loom 从未测试精确实体版**:我们的 headattn 恰恰是它假设不行却不曾实验的对照。写作定位必须改为:**"exact-entity vertical attention as a post-hoc adapter for looped transformers"**,而非 vertical attention 本身。
- **headattn-topn(深度轴 DSA 式硬 top-N + STE)是最强新颖性核心**:DSA/NSA 在 token 轴、MoE 在 expert 轴、Loom 稠密在深度轴——top-N 跨层跨 head 实体选择在文献中零命中。
- **跨 loop-pass 的 head 实体注册表**(同物理层不同 pass 作为独立实体)是无人区:ARLoop/What-Survives-a-Loop 全部是层粒度,无 head 粒度跨 recurrence 机制。
- 动机性佐证:MHAR(2607.27230)发现子空间对"读哪层"存在分歧且随宽度增长——head 粒度路由有第一性原理依据;mHC stream 分析(2609.05309)发现实际仅用 ~2 条有效流,弱支持稀疏化损失小。

**stage-2 设计输入(仅当规则 A 触发时启用,按价值排序)**:
1. **DSA 两阶段 router warmup**:先冻结骨干、用 KL 对齐 topn router 的选择分布到稠密 headattn 的 softmax 分布,再联合训练——避免冷启动随机硬选择污染 zero-gated adapter 的早期信号(DeepSeek-V3.2/NSA 配方直译)。
2. **MoE STE 全套**:当前 v6 实现 `w = sparse.detach() − dense.detach() + dense` 已匹配文献标准;**缺 load-balancing aux loss** `L_aux = N·Σf_i·P_i`(Fedus 2022)与 Gumbel 探索噪声(训练时加、eval 确定性)——stage-2 必补。
3. **熵坍缩防护**:实体选择计数监控 + 死实体(从不进任何 head top-N)抖动重置 + 注册表键 mean pairwise cosine/effective rank 作为坍缩指标;keys 单位范数化。
4. **可训练写端**:VQ-VAE 式反向承诺损失 `β·||k − sg(q̄)||²` 限于被选 (q,k) 对,让键向真实选择它的 query 漂移而非坍缩。
5. **delta 形实体注册**(delta-AttnRes 2605.18855 证据:对比度从 flat 提到 max≈0.6):注册 `head_output − per-layer-mean` 而非原始值。
6. **pass-index embedding 加进实体键**(ARLoop 证据):同层跨 pass 实体训练初期近乎重复,pass 嵌入让 router 先学 pass 级偏好再学 head 级——成本极小,stage-2 默认包含。
7. **N 扫描 {4,8,16,32}**(mHC 证据:N=16 可能已超过模型实际利用量)。
8. zero-gated 注入有验证先例:delta-AttnRes/MHAR 8B 转换(+3.2 GSM8K/+3.1 GPQA),引用之;文献建议**显式排程 gate 开放**而非依赖梯度自发——stage-2 考虑 gate-opening schedule。

**红旗备案**:
- head 冗余文献(Michel 2019/Voita 2019):大量 head 可剪——注册表有效多样性可能远小于 864;判决时若机制阴性,先测实体多样性再归因(已并入规则三-2 的混淆清单语义)。反向解读:Voita 显示少数专门 head 承担重活且最后被剪——恰是 top-N 选择要利用的结构。
- Loom 的存在对新颖性是威胁、对方向 validity 是最强正面证据(3× 算力等效 + 深层 head 保活 3×)——写作时必须 explicitly position against Loom。

---

## 七、发射前仪表增补(2026-12-06 23:05,数据落地前;不改判决数学)

为让规则三-2 的"实体多样性"归因在**第一轮**就有证据(而不是等确认轮),v6 payload 点火前增补:

1. **post-training diversity probe**(run_loom_singleproc.py):每臂训练结束后、teardown 前,
   用固定 probe batch(确定性,前 3 个样本,torch.no_grad)测**训练后 router** 的实体使用分布,
   输出 `[diversity]` 行:entities_touched / effective(香农熵指数) / top1_share / top5_share /
   mean_router_entropy。探针计数在读块 checkpoint 之外激活、仅 no_grad 下开启,
   训练数学零接触(smoke 全量复跑 PASS 验证不变性)。topn 臂计硬选择频次,dense 臂计质量加权频次。
2. 判读规则(本节是预注册一部分):**negative/parity 判决必须附 diversity 行解读**——
   effective < ~4 且 top1_share > 0.3 视为坍缩/冗余证据(归因降级为"路由未激活/实体冗余",
   按规则三-2 处理,stage-2 加防坍缩配方重试一次再判死);effective 大且分布均匀下的
   negative 才是干净的机制负面。dense 臂若熵饱和(全实体均匀)则"稠密路由无选择性"
   本身构成 topn 优先的证据。
3. 成本:每 headattn 臂 +3 次 forward(~1-2 min T4),v6 预算内。

kernel.py 已从 payload 重建(62KB);watchdog 点火时还会再重建一次(快照漂移纪律双保险)。

---

## 八、wave68 扫描结论并入(2026-12-07,数据落地前;不改判决数学,更新 stage-2 输入与解读约束)

来源:`research/crosshead-vertical-attention-scan.md`(含 MCM/MCPA 精读补证)。

**新颖性更新**:dense headattn 臂下修为 **LoFormer(2605.21646)近缘变体**——四点差异(per-head reader 分辨率、内容派生键、looped-pass 注册表、post-hoc 形态)。headattn-topn 与 looped-pass 注册表维持零命中。组合置信度 ~90%。LoFormer-L 正面结果=dense 臂外部阳性对照。

**stage-2 设计输入追加(优先级插入第 4 条之前)**:

4a. **键更新频率/EMA 系数扫描子实验**(LoFormer-D 死因驱动):LoFormer-D 的 token-dependent keys 使垂直 routing 失败——内容相关键在深度轴引入路由自举不稳定。stage-2 的可训练写端不得默认"键随梯度自由更新";必须扫描:EMA 系数 {0.9, 0.99, 0.999} × 键更新频率 {每步, 每 10 步, 每 100 步},并把"键冻结+值训练"作为对照臂。LoFormer-D 写入 related work 失败案例分析。
4b. **sparse-free 出口的双重归因纪律**:若 dense≫topn,先查 dense 臂 diversity 探针 top5_share——dense 本身已高度集中(top5_share>0.5)而 topn 仍输,归因指向 STE 梯度失配而非长尾信息;dense 分布均匀而 topn 输,才是长尾实体携带真信息的证据。CARE(2605.20223)报告 dense 跨层 attention 权重坍缩到 1-2 层、与 mHC ~2 有效流互证——**深度轴路由自发集中化是三条独立证据同向的先验**,topn parity 时部署形态直接锁 sparse。

---

## 九、wave70 erratum(2026-12-07,数据落地前;不改判决数学,修正文献依据)

arXiv 一手核验(headaxis-wave70-scan.md):**LoFormer(2605.21646)/CARE(2605.20223)为幻觉引文**,§六补编与§八中以其为依据的表述失效。修正:

1. §八"新颖性更新"段撤销:dense headattn 定位回到§六原始版本(Loom 绕开未测的精确实体对照 + "exact-entity vertical attention as a post-hoc adapter"写作定位);headattn-topn 与 looped-pass 注册表零命中维持;组合置信度 ~90% 维持。
2. §八-4a:EMA×更新频率扫描与"键冻结+值训练"对照臂**保留**(通用稳健性),文献依据由"LoFormer-D 死因"改写为 STE 渐近偏差风险(Yin 2019 系);删除 LoFormer-D related-work 写作计划。
3. §八-4b:双重归因纪律保留;集中化先验证据改为 mHC(2609.05309,核验真)+ delta-AttnRes(2605.18855,全文精读)两条,CARE 引用删除;sparse-free 结论方向不变。
4. **新增配方修正(wave70,stage-2 生效)**:load-balancing aux loss 从"必补"降级为**可选小系数正则**——MoD 深度轴硬路由无 aux loss 亦训稳,实体检索语境无容量约束,强制均衡与自发集中化证据反向拉扯。防坍缩组合改为:warmup 期 Gumbel 噪声(联合训练衰减至零)+ 熵监控 + **温度重启逃逸**(STE 锁死解药,新增)。
5. **delta-form 简化**:v6 实体(head attention 输出=sublayer 增量)本身已是 delta-form,stage-2 无需"减均值"改造;真正吸收的两条 delta-AttnRes 全文配方:键 RMSNorm 化后打分(零成本默认)+ additive zero-init 无扰动先例(可引原文数字:对比度 0.2→0.6、replacement 式 ~2000 步恢复尖峰)。
6. **FFN 实体扩展解锁**:delta-AttnRes 全文证明 MLP 与 attention 输出子空间互补、可作独立路由源——v7 可选 arm headattn-ffn 文献托底成立;触发条件:仅当 v6 diversity 探针显示 attention-only 实体多样性不足(effective < Michel/Voita 冗余先验数十量级)时启用,不默认扩展(省推理税)。
7. diversity 探针增补(stage-2 生效,不改 v6):跨 pass 同位实体对 mean cosine——looped 注册表特有的键对比度稀释风险(delta-AttnRes §4.1 因果链转译)。
8. **写作纪律**:v6/v7 报告禁止引用 LoFormer/CARE;关键引文必须 arXiv 摘要页 ID-标题一手核验(本轮 Loom/mHC/MHAR/delta-AttnRes 四篇已核验为真)。

---

## 十、wave72 文献复核补编(2026-12-07,数据落地前;不改判决数学,收紧写作定位)

来源:`research/wave72-headaxis-inference-upstream-scan.md` 轨道 A。与§六/§九一致,进一步收紧:

1. **dense/free headattn 不主打首创**:层内 cross-head mixing(Talking-Heads/KHA/IHA/MEA/DAMCHA)与跨层 dense routing(MUDD/DCA/AttnRes/MHAR)都已拥挤;Loom 还明确写出 naive exact vertical attention。我们正确定位只是:**post-hoc zero-gated adapter 设置下的 exact-entity vertical attention for looped transformers**。
3. **cross-token latent feedback 家族划界**(wave80 写作义务):ALF(2611.31154v2)/The Temporal Residual(2611.29843)/Feedback Shortcut 是"深度差 × 跨位置(读前一 token 深层输出)"的稠密反馈路由,与我们"同 token 跨层实体级稀疏检索"轴正交但易被混淆——related work 一句话划界:它们加深的是时间方向的上下文,我们复用的是深度方向的计算。The Temporal Residual 另为零初始化 post-hoc retrofit 提供独立形态先例(2.7K 参数即起步于预训练网络)。
2. **top-N 是主新颖点**:`headattn-topn` 必须把“DSA 式 top-k 从 token 轴转置到 depth/head-entity 轴”写成核心命题;与 MoA/MoH/SwitchHead 的划界固定为:它们选 activation/compute,我们选已完成 memory/communication entities。
3. **Loom 表述纪律**:不得写“Loom 完全没有 vertical exact attention 概念”;正确说法是“Loom 提出 naive exact 形式但判断 expensive,转向 compressed matrix memory,未训练 exact-entity dense 对照,也无 top-N/hard selection/STE”。
4. **STE/Gumbel 不是创新点**:只作为训练配方/ablation;报告与 PR 中不得把 straight-through 本身写成贡献。
5. **规则 B 判读补充**:若 topn parity 或胜出,写作上这是“depth/head entity 轴稀疏化可行”的新证据;若 dense 赢,不得直接解读为“top-k 思想失败”,必须区分 STE 欠训、实体冗余、长尾真信息三种归因(沿用§七 diversity 纪律)。
