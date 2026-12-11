# wave80 增量扫描:head 轴/垂直 attention 文献增量与既有判决复核(2026-12-06/07)

日期:2026-12-07 · 侦察员:wave80 · 只读扫描,未改代码、未动 git
一手来源:arxiv.org abs 页逐篇一手核验(ID/标题/版本史/日期一致)、export.arxiv.org API(受 rate-limit 控制)、Semantic Scholar citations API。检索词轴:vertical/inter-layer/cross-layer/depth-wise attention、cross-head/head mixing/head output/attention over heads、loom attention、mixture of heads、hyper-connections/attnres 家族、recurrent depth/looped transformer、layer routing/layer selection、latent feedback/cross-position attention、sparse routing depth。
**窗口事实(与 wave79 独立复核一致):arXiv 最新公告批次止于 Fri 2026-12-04(cs.CL 115 条/cs.LG 226 条逐条标题级扫过),周末零新增;12-04 批次内无本任务五轴新论文。本报告的实质覆盖 = wave75/77 之后(2611.30 段后)至 12-04 的增量 + 存量判决复核。**
幻觉防火墙执行:LoFormer/CARE 未引用、未出现;全文检索未发现任何以这两个名字存在的垂直 attention 实体(与 wave70 一手核验一致)。MiniMesh 与本次检索零交集,无需动用。

---

## 判决(verdict first)

**(a) "head 输出实体级跨层 attention + 深度轴硬 top-N(DSA 式)+ looped post-hoc 适配"组合:novel-as-combined 维持,置信度 ~90% 不变。**
窗口内及存量补扫均未出现新的先例威胁。novelty-killer 三近邻(MoA 2210.05144 层内 head 选择、Loom 2611.30634 稠密跨层、Depth-Attention 2606.05014 层粒度稠密跨层 value 混合)无跟进、无合并趋势。唯一的新结构性输入是 **cross-token latent feedback 家族的崛起**(ALF/Temporal Residual/Feedback Shortcut,均 11 月下旬):它们做"跨层深度差 x 跨 token 前一位置"的稠密反馈路由,与我们"同 token 跨层实体检索"轴正交,但**审稿人和读者可能把两者混为一谈**——写作定位需要新增一句划界(见约束 2)。

**(b) naive exact-entity vertical attention:无人实现、无人否定,维持"Loom 绕开而未测"定位。**
自 Loom(11-23/24 v2)以来:Semantic Scholar citations = 0;GitHub/HF 无复现;"loom attention" arXiv 全文检索仍仅原文。新增的最接近条目 ALF v2(2611.31154v2,12-02 修订)按 abs 页一手核验为**层粒度(每 sublayer 读前一 token 深层输出)、稠密、跨位置**——三处关键属性(head 实体粒度、同 token、稀疏)全不占,不构成实现或否定。X-MoD(2609.34212,补扫存量)只处理 token x layer 路由,不涉及实体检索。**headattn 臂仍是文献中未测的对照。**

**(c) dense-vs-sparse 深度轴证据:窗口内无反转性新证据;两条间接输入小幅影响解读。**
- 正面支撑稀疏化:X-MoD(2609.34212,9-28,一手核验)证明稀疏深度路由(token x layer)在 scaling law 下优于稠密、可训练性已解决——但选择单位仍是 token 参与,不是实体。
- 反向/中性:hyper-connections 分叉分析(2612.04435,12-02)是纯理论动力学分析(稠密混合的表示坍缩/逃逸临界点),说明稠密深度耦合的动力学敏感性,**间接支持"稠密混合会自发退化"的先验**,但非经验对比。
- **没有任何新证据改变 wave68/70/77 的判读约束**:DenseFormer 层粒度稠密赢稀疏仍是唯一直接对比,mHC/delta-AttnRes 集中化证据维持。headattn-topn 臂先验**不变**——风险仍在 STE 训练端,不在新颖性端。

---

## 证据表(窗口内增量 + 本轮新核验的存量,全部 abs 页一手核验)

| arXiv ID | 标题 | 日期/版本 | 与五轴关系 | 评级 |
|---|---|---|---|---|
| **2611.31154** | Attention Latent Feedback (ALF) | v1 11-23,**v2 12-02** | 跨位置深度差稠密反馈:每 sublayer 读**前一 token** 深层输出;MoE-4.0B 上 +1.9pp 平均、1.1% 解码 FLOP 开销。层粒度、稠密、跨 token——三属性全不占 | **最近邻家族新秀,非威胁**;未被 wave 系列 ledger 收录,本轮新收录 |
| 2611.29843 | The Temporal Residual | 11-23 | latent feedback 的 **post-hoc retrofit**(4.2B 模型仅 +2,752 参数,5B tokens 训练后 AIME 增益)——**retrofit 形态与我们 post-hoc adapter 同族**,但介质是第二残差流不是实体注册表 | **形态先例,值得预注册引用**(post-hoc 可行性独立证据) |
| 2612.04435 | Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis | **12-02** | 稠密深度耦合的连续深度 ODE + 分叉理论:1-stream 有闭式临界阈值,跨阈值后表示坍缩/逃逸 | 纯理论,**稠密混合动力学脆弱性的形式化支撑**,非经验对比 |
| 2611.31094 | Unlocking the Power of Loops (LoopRes) | v3 12-03 | 已深读(wave60);窗口内无新版本,Shapley 分解(loop-aware key 87-90%)维持原判 | 存量确认 |
| 2611.38680 | Your Query Is My Key (cross-head cyclic rings) | v2 12-01 | 已收录(wave65,shelved:scratch-only,无法 retrofit);窗口内无新内容 | 存量确认 |
| 2612.03907 | Recurloop Transformer | 12-02 | 已收录(survey-wave8:横向 cross-token loop x 纵向 loop 统一,需预训练) | 存量确认 |
| 2612.01233 | AttnEx | 12-01 | 已收录(wave77):"per-layer head allocation" = indexer 自身 head 数配额,top-k 仍 token 轴 | 存量确认,零威胁 |
| 2612.00550 | Native Compressed Attention (NCA) | 11-30 | token 轴非均匀 KV 压缩 + head 重要性分配,训练式——稀疏/压缩全在 token 轴 | 不同轴,无关 |
| 2612.05672 | Bi-SSD bi-grained self-speculative | 12-03 | 已收录(wave61/64 ledger);draft 线,与 head 轴无关 | 存量确认 |
| 2612.00989 | Speculative Loop | 12-01 | 已收录(wave65/78);Huginn draft-depth 实证 | 存量确认 |
| 2609.34212 | X-MoD: Practical Scaling Laws for Sparse-Depth Routing | 9-28(补扫) | 稀疏深度路由 scaling law:dense anchors + variance-scaled gating + depth-wise balancing,可训练性已解决;**但选择单位是 token x layer 参与** | 深度轴稀疏可训性的间接强化;非实体检索先例 |
| 2611.40948 | What Survives a Loop? | 11-30 | 已收录(wave65:Looped Attention Residuals 层粒度 per-pass 汇总,decoder +0.96pp) | 存量确认 |
| 2611.22426 | InfuseLoop | 11-17(边界) | cross-trajectory latent injection,轻量 attention residuals——层粒度稠密 | 边界存量,零威胁 |
| 2611.11875 | Beyond Head Importance (video transformers) | 11-09 | 集体计算分析,视觉域 | 无关 |
| 2611.21917 | Lost in a Few Heads (sparse attention 修复) | 11-16, v2 11-28 | **token 轴** block selection 诊断修复 | 不同轴,无关 |
| 2611.21839 | VisHead-Spec | 11-16 | 视觉投机解码的 head 路由,多模态域 | 无关 |

**未命中清单(本轮主动检索,均为零命中)**:cross-layer head routing / inter-layer head selection / mixture of heads across layers / attention over heads 检索式(跨层 head 级 input-dependent 稀疏选择);head output entity retrieval;vertical attention sparse top-k;looped transformer head registry。"depth axis + attention" 检索最新命中为 Multi-Stream Attention Residuals(2610.13630,10 月存量)。"loom attention" 除原文外零命中。

**存量复核(全部 abs 页一手核验,零变化)**:Loom 2611.30634 仍 v2(11-24),无 v3、无 citing(Semantic Scholar citations 列表为空)、无社区复现;TALA 2611.39694 v1(11-29);MoLT 2611.34923 v1;Floodgates 2611.33896 v1;DLA 2612.02990 **最新 v2 = 12-03**(wave60/64 已按 v2 深读,无 v3);FLM 2612.04683 v1;LOON 2612.05572 v1;Shallow-RL 2612.03067 v1;ARLoop 2611.05234 v1。**已知文献无一需要重读。**

**12-04(周五)批次独立核验**(wave79 声称"零新增"的交叉验证):cs.CL 当日 115 条 + cs.LG 当日 226 条标题级全扫——命中条目全部为已收录(HeadStart 2612.06227、Bi-SSD、CurveK 2612.05252、SparseCheck、MORS、Unwrite 等)或域外(语音/医疗/图网络);**与五轴相关的新条目零个**。wave79 的"窗口内零新增"判决成立,且本报告把验证粒度下沉到标题级逐条。

---

## Per-paper 注(只写对判决有信息量的)

### 1. ALF v2(2611.31154)——本轮唯一需要新增划界的近邻

一手核验摘要:v1 11-23、v2 12-02。机制:每个 sublayer 可以 attend **前一 token 位置**的更深 sublayer 输出(标准 self-attention 只在同深度连接位置);训练时展开为两个并行 pass,解码时单 pass + 缓存前 token 状态;MoE 至 4.0B 验证,held-out loss -0.022~0.024 nats,1.1% 解码 FLOP 开销,优于 final-state feedback 与 attention residual 骨干。
**与 headattn 的精确差异**:轴是"深度差 x **跨位置**"(token t 读 token t-1 的深层),我们是"同 token 内 x 跨层实体";粒度是层/sublayer 输出而非 (layer,pass,head) 实体;稠密 softmax,无稀疏;train-from-scratch 一体化而非 post-hoc。**它不是 novelty-killer,但它是"深度方向信息流动值得做"的第 N 条独立正面证据,且与 Loom/LoopRes/InfuseLoop 构成同一周的密集信号簇**——写作时把 ALF/Temporal Residual/Feedback Shortcut 作为 "cross-token latent feedback" 家族一次性引用划界,防止审稿人误判覆盖。

### 2. The Temporal Residual(2611.29843)——post-hoc 形态先例

一手核验:第二残差流逐 sublayer 读写、跨 token 传递;retrofit 到 Qwen3.5-4B-Base 仅需 2,752 参数(注意:是流本身的参数,router/投影未计)且"starts exactly at the pretrained network"——**零初始化扰动的 post-hoc 形态在 latent-feedback 家族已被独立验证**(5B tokens 训练后 AIME 2024 +7)。其价值在于形态同构性:zero-init adapter + 冻结骨干 + 小参数可训练支路。若 headattn stage-1 阴性,这是"retrofit 可行性"论证链上可引的一环;若阳性,它是"我们的实体注册表比单流反馈信息容量更大"的对比锚点。**建议进预注册 related-work 一句话引用,不改任何阈值。**

### 3. X-MoD(2609.34212)——深度轴稀疏可训性的 scaling-law 级强化(间接)

一手核验:解耦 token 稀疏率与 anchor stride,dense anchors + variance-scaled layer-wise gating + depth-wise token balancing 使深稀疏路由可训;给出 conditional 架构设计的 scaling law 框架。**对 headattn-topn 的意义**:深度轴硬路由的训练稳定性证据从 MoD 单点升级为 scaling-law 级别;但选择单位仍是 token 参与与否,与实体检索语义不同——**只进先验论证,不进先例排除**。同时注意其解法三件套(dense anchors/variance-scaled gating/balancing)与 DSA 两阶段 warmup 是平行配方,stage-2 设计时可作为第二参照系。

### 4. Hyper-connections 分叉分析(2612.04435)——纯理论,解读约束小修

一手核验:hyper-connections 的可学习跨层耦合使表示坍缩稳定性可解析;1-stream 闭式临界阈值,pitchfork 分叉分离坍缩/逃逸/非平凡收敛。**方向**:稠密深度混合存在内在动力学脆弱区——与 delta-AttnRes 坍缩分析(键低对比→softmax 均匀)机制不同但结论同向:稠密混合不是免费午餐。**间接、轻微地支撑"硬 top-N 不只省钱还可能是正则"的解读**,但这不是经验对比证据,不得在判决中当作 dense-vs-sparse 数据点引用,只能在 motivation/discussion 级使用。

### 5. 幻影防火墙复核

本轮检索全程未再出现 LoFormer/CARE 幻影片段;2605.21646/2605.20223/2606.26601/2610.10068 四个错配 ID 在 wave70 已一手核验,本轮不重复核验。横轴确认:所有引用条目均经 abs 页标题-ID-日期三元核验,无 snippet 级引用进表。

---

## 对 v6/v7 判决解读与写作的约束(增量部分)

1. **novelty 措辞维持 wave77 的四属性交集表述**(input-dependent x head 实体粒度 x 跨层 x hard top-N),不撤回不上调;置信度 ~90% 不变——本轮无新增扣分项也无新增排他证据。
2. **新增写作义务:cross-token latent feedback 家族划界**。ALF + Temporal Residual + Feedback Shortcut(2611.28227,11-20 边界存量)在 11 月最后一周密集出现,审稿前大概率还会增长。划界一句话:"Latent-feedback architectures route information across depth *offsets between consecutive tokens* densely at sublayer granularity; our registry instead retrieves exact (layer,pass,head) output entities *within the same token* with hard top-N sparsity."
3. **Temporal Residual 进 post-hoc 论证链**:retrofit 形态(冻结骨干 + zero-init 支路 + 极少参数)在 latent-feedback 家族的正面证据,与 delta-AttnRes additive zero-init 先例并列。
4. **dense-vs-sparse 判读不变**:DenseFormer 仍是唯一直接对比;X-MoD/分叉分析只进 motivation 级先验。规则 B 的归因纪律(先排除 STE 训练不稳,再看长尾信息)无修订。
5. **v6 发射不阻塞**:窗口内零威胁,loom v6 按原计划;headattn-topn 的新颖性窗口仍开着,但 latent-feedback 家族的密集出现提示**该方向社区热度正在上升,窗口不会永远开着**——若 stage-2 立项犹豫,这是加快的论据。

---

### 附:检索/核验覆盖记录(备查)

- arXiv API 查询 15 组(vertical/inter-layer/cross-layer/cross-head/head mixing/head output/depth axis/depth-wise/loom attention/recurrent depth/mixture of heads/attention residual/attnres/layer routing/layer selection/head routing/hyper-connections/cross-position/latent feedback/adaptive depth/sparse routing depth),submittedDate 降序逐组核对最新条目日期。
- cs.CL 12 月全 corpus(336 条,id 2612.00013-06321)+ cs.LG 12-04 批次(226 条)标题级全扫,32+15 条关键词命中逐一甄别。
- abs 页一手核验 16 个 ID:2611.31154/2611.29843/2612.04435/2612.03907/2612.00550/2612.05672/2612.01233/2612.00989/2611.31094/2611.38680/2609.34212/2611.40948/2611.22426/2606.05014/2612.06227/2612.05890,另存量复核 7 个(2612.02990/04683/05572/2611.39694/34923/33896/2611.30634)。
- Semantic Scholar citations API:arXiv:2611.30634 citing 列表为空(2026-12-07 查询,返回 `{"offset":0,"data":[]}`)。
- 检索阴性声明的限制:非英文文献未覆盖;12-04 之后的 arXiv 公告尚未发布(周末),周一(12-07 晚,UTC)新批次不在本轮窗口内。
