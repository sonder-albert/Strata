# head 轴 attention 补漏扫描 wave70(2026-12-07)

> 任务:wave68(crosshead-vertical-attention-scan.md)+ 预注册 §八 之后的 follow-up 空缺扫描。
> 问题清单:FFN 实体检索先例 / 2026Q4 抢发再扫 / STE top-N 训练配方证据 / delta-form 注册先例 / LoFormer 全文核实。
> 检索预算实际消耗:web 检索 8 次 + arXiv/OpenReview API 直查 6 次。**本轮 arXiv 主站恢复可达**,
> 全部关键 ID 均经 arXiv.org 摘要页一手核验,delta-AttnRes 拿到 HTML 全文精读。
> 核实级别标注:[全文] [摘要] [snippet] [一手核验];置信度分 高/中/低。

---

## 结论(verdict first)

1. **重大核实事件:wave68 扫描的 LoFormer(2605.21646)与 CARE(2605.20223)两条引文经 arXiv.org 一手核验为张冠李戴/疑似幻觉,必须从判决解读与预注册依赖中降级。** 2605.21646 实际是《Alike Parts: A Feature-Informed Approach to Local and Global Prototype Explanations》(原型解释论文),2605.20223 实际是《Why Latent Actions Fail, and How to Prevent It》(视频表征论文)——与 transformer 架构完全无关。[一手核验,置信度:高] 对照之下,Loom(2611.30634)、mHC 分析(2609.05309)、MHAR(2607.27230)、delta-AttnRes(2605.18855)四个 ID 全部核验为真,说明污染集中在 wave68 follow-up 增补段(LoFormer/CARE 两条),不波及主扫描。深度检索确认真实文献中不存在名为 "LoFormer" 的垂直 attention 架构(该名字属于 2023 图像去模糊模型);多轮检索中反复出现的 "Vertical Attention retrieval over earlier layer outputs" 片段其引用 ID(2606.26601=网络科学论文、2610.10068=隐私分类论文)同样全部错配——**这些是检索语料中的幻影条目,不是真实抢发**。[一手核验,置信度:高]
2. **FFN/MLP 输出作为跨层可路由实体存在正面先例,但全部是稠密静态混合,无一例是内容可寻址检索。** 最有力证据是 delta-AttnRes 全文(2605.18855):"each attention output and each MLP output is a separate source"(每注意力输出与每 MLP 输出作为独立路由源,2L 个源)且明确论证两类输出"occupy different subspaces"(占据不同子空间、结构性互补)——**这是 v7 扩展注册表到 FFN 实体的直接文献支点**。Memory Layers(Meta 2601.07362)与 PEER 的记忆槽是静态可学习参数实体而非激活值实体;cross-layer expert reuse(2605.26402)是 expert 路由层粒度。没有任何工作对 FFN 激活输出做 per-token 内容检索——novelty 不被威胁,方向有先例托底。[全文/摘要,置信度:高]
3. **2026 年 10-12 月 head 轴检索式通信:零新威胁确认。** 全部"cross-head retrieval / vertical attention sparse / inter-layer head routing"检索命中的新论文均为 token 轴稀疏(AttnEx/VSA/DSA 变体)或 KV cache 压缩;唯一疑似者即幻影条目(结论 1)。Kojima et al.《Vertical Attention》(ICLR 2026,OpenReview)经片段级核实为**层粒度静态权重混合**(DenseFormer 同族),无检索语义。[snippet,置信度:中——OpenReview 全文未读]
4. **delta-form 注册先例:有,且比 wave68 引用的摘要级证据更强。** delta-AttnRes 全文给出三个可直接引用的配方级事实:(a) 注册 delta 而非累积状态使路由对比度从 max≈0.2(坍缩)恢复到 max≈0.6,1.8×;(b) 键一律先过 RMSNorm 再打分(layer normalization of entity keys 的直接先例);(c) additive 加法路由 + zero-init query 使 pretrained 转换**零初始化扰动**(h = h̃ + Σαᵢvᵢ 恒等回退)——与我们 zero-gated post-hoc adapter 形态同构,是它的独立验证先例。[全文,置信度:高]
5. **STE top-N 配方证据(选择对象已冻结场景):文献给出明确警告与三味解药。** Yin 2019/STE 批评文献证明硬选择+STE 在非平凡情形下**不是**渐近成功配方("only trivial selection tasks succeed");我们场景的结构性缓解是实体**已计算完/已冻结**,dense-softmax 梯度不依赖被选择对象的反向流,梯度失配只影响 router 自身——因此解药集中在 router 侧:DSA/NSA 两阶段 warmup(KL 对齐稠密分布,已入预注册)、Gumbel/噪声探索、以及负载均衡 aux loss 的**取舍需重新定性**(见 Q3 详述)。[摘要+snippet,置信度:中]

---

## Q1:FFN/MLP 输出作为可检索实体

**判定:v7 注册表扩展到 FFN 实体有文献托底,且无新颖性威胁——因为先例全部是稠密、静态(token-independent)路由。**

| 工作 | 核实级别 | 与 FFN 实体的关系 | 距离 |
|---|---|---|---|
| **delta-AttnRes** (2605.18855, Luo/Cai/Hu) | **[全文]** | attention 输出与 MLP 输出各自作为独立 delta 路由源,逐 sublayer 粒度;RMSNorm 键 + 学习型静态 query | **最近先例**:证明 FFN 输出与 attention 输出占据不同子空间、联合路由可训且优于只用累积 hidden |
| Memory Layers (Meta, 2601.07362) | [摘要] | 用可训练 product-key 记忆**替换** FFN;记忆槽是参数,不是上游激活 | 介质不同(静态参数 vs 激活实体) |
| PEER / PKM | [摘要] | 同上,百万级静态记忆槽 | 同上 |
| kNN-LM / Memorizing Transformer 内部状态变体 | [摘要] | 检索对象是 (key, value) 缓存或外部语料,token 轴 | 轴不同 |
| cross-layer expert reuse (2605.26402) | [摘要] | MoE expert 跨层复用——expert 本身是"实体",但选择发生在 expert 路由层,不是下游 attention 检索 | 机制是路由复用,非内容检索 |

**关键推论**:delta-AttnRes 证明"FFN 输出与 attention 输出子空间不同"恰好意味着**把它们混入同一注册表会天然提供键多样性**(对照 head 冗余文献的警示);但代价是实体数近乎翻倍。推理税按比例上升——扩展决定应以 stage-1 多样性探针读数为触发(见末尾清单),而非默认执行。

## Q2:抢发再扫(2026-10 至 12)

- 检索词覆盖:cross-head retrieval / vertical attention sparse / inter-layer head routing top-k / depth-axis sparse attention / head output retrieval transformer / attention over earlier layer outputs / routing between transformer layers MLP attention entity。
- **零命中维持**。所有 2026Q4 新论文均为:token 轴稀疏注意力(AttnEx 2603.13327、VSA、DSA 后续)、KV cache 压缩(memory-compression 系)、层粒度静态混合(DenseFormer/mHC 后续分析)。[snippet+摘要,置信度:中高——受检索覆盖度限制,非英文文献未覆盖]
- 幻影条目清算见结论 1。需要强调:wave68 表格中 LoFormer 占据的"最近邻"位置**现在重新空出**——head 粒度、跨层、以 head 输出为值的垂直检索机制在文献中**除 Loom(压缩介质)外再次确认无人区**。dense headattn 臂的新颖性从"LoFormer 近缘变体"**回修**为"Loom 绕开而未测的精确实体对照"(wave68 正文原始定位)。

## Q3:STE top-N 训练配方证据(实体已冻结场景)

**场景特殊性先明确**:我们的 top-N 选择对象是上游已算完的实体,选择不反向影响实体本身(detach/冻结),STE 梯度只服务 router。这比标准离散化场景温和——梯度失配集中在"router 学到的选择分布 vs 实际硬选择"的不一致。

| 证据 | 核实级别 | 内容 | 对 stage-2 的含义 |
|---|---|---|---|
| Yin et al. 2019 (Gumbel-softmax 风险) + "against STE" 系 | [摘要] | 硬选择+STE 仅在平凡选择任务上收敛;非平凡场景估计器偏差发散 | 不能把 STE 当默认安全配方;warmup 不是可选项 |
| DSA/NSA 两阶段(DeepSeek-V3.2) | [snippet] | 先用 KL 把稀疏选择分布对齐 dense softmax,再联合训 | 已入预注册,本轮确认无更新替代方案 |
| Mixture-of-Depths (Raposo 2024) | [摘要] | 深度轴硬路由+可微近似稳定可训,**且未使用 load-balancing aux loss**(router 为标量打分+容量约束) | **负载均衡 aux loss 必要性需要重新定性**:MoE 里它服务专家算力均衡;我们是 per-query 检索,实体没有容量约束——aux loss 的职能只剩**防坍缩正则**,与预注册熵监控职能重叠。建议 stage-2 把 aux loss 降级为可选正则项(小系数)而非 MoE 式强制项,避免把 router 推向均匀化(与"自发集中化"的证据反向拉扯) |
| Fedus 2022 Switch aux loss | [摘要] | `L_aux = N·Σf_i·P_i` 为算力均衡设计 | 直译到实体检索语境语义改变,见上行 |
| Gumbel 噪声 | [摘要] | 训练期注入、eval 确定性是标准做法;但在实体已冻结场景,探索噪声的收益主要在前几百步防早坍缩 | 建议:仅 warmup 阶段使用,联合训练期衰减到零 |

**新增配方级输入**:STE 批评文献的"渐近偏差"风险在我们场景主要体现为**router 过自信后的选择锁死**(选择分布熵坍缩后,STE 梯度对未选实体永远为零,无法逃逸)。预注册熵监控已覆盖检测,但缺逃逸机制——stage-2 应加入**周期性温度退火或选择噪声重启**方案。[snippet,置信度:中]

## Q4:delta-form 注册与 pass-index embedding 先例

**delta-form:先例确认,且全文细节比 wave68 摘要级认知更丰富**[全文,置信度:高]:

1. delta-AttnRes 的 delta 定义是 **per-sublayer 输出本身**(vᵢ = h_{i+1} − hᵢ,因残差结构恰好等于 sublayer 输出),比我们设想的 "head_output − per-layer-mean" 更细:它不减均值,而是利用残差结构天然得到 delta。对我们的转译:**注册 head attention 输出本身就是 delta-式实体**(因为 o_i 是 sublayer 增量,不含累积流)——v6 的实体定义已经是 delta-form,无需改成减均值形式。真正需要决策的只是**键的归一化**:delta-AttnRes 全文确认所有键先过 RMSNorm 再打分,这是 layer-normalization-of-entity-keys 的直接先例。
2. **路由坍缩机制的精确因果链**(全文 §4.1):累积 hidden 态相邻冗余 → 键低对比 → softmax 近均匀(max≈0.2)→ 路由失去选择性。我们的实体是 head 输出增量,冗余度远低于累积态,但**同层跨 pass 实体**(looped 注册表特有)存在类似风险:pass-1 与 pass-2 同层同 head 的输出若高度相似,同样稀释对比度。diversity 探针应加一项**跨 pass 同位实体对的 mean cosine**。
3. additive vs replacement 路由:delta-AttnRes 证明 replacement 式(AttnRes 原版)在 pretrained 转换时产生约 2000 步恢复期的 loss 尖峰,additive+zero-init 则无扰动——独立验证我们 zero-gated 形态的正确性。

**pass-index embedding:零先例**[检索阴性,置信度:中]。delta-AttnRes/MHAR/ARLoop 均无"同类实体按序次加可区分嵌入"的机制;最接近的只是位置嵌入的类比她物。**这仍是我们的微小新颖点,但也意味着无外部安全证据**——保留预注册"成本极小、stage-2 默认包含"的决定,但应在消融中单独开关。

## Q5:LoFormer 全文核实——否定性结论

wave68 补证段声称 "arXiv 对 2605.x 新 ID 返回张冠李戴的错误 PDF"——本轮在 arXiv 主站恢复可达后核验:**不是镜像张冠李戴,是引用本身就不存在对应论文**。arXiv.org 摘要页(一手)显示:

- 2605.21646 =《Alike Parts: A Feature-Informed Approach to Local and Global Prototype Explanations》
- 2605.20223 =《Why Latent Actions Fail, and How to Prevent It》
- 检索中伴随 "LoFormer/Vertical Attention" 片段出现的其余 ID(2606.26601、2610.10068)同样错配。

深度检索三轮(不同措辞)均未命中任何真实存在的 head 粒度垂直检索架构论文。**判决**:"LoFormer-D token-dependent keys 失败归因"全文引句不可得且其来源论文存在性未证实——该证据链整体降级为**幻觉污染**,预注册 §八 的 4a/4b 两条输入的文献依据部分失效(设计输入本身仍有独立价值,见下节触发条件重述)。[一手核验,置信度:高]

**对既有判决文件的连锁影响**(不在本文件修改范围内,仅记录):

- 预注册 §八 "新颖性更新" 段(dense 臂下修为 LoFormer 近缘变体)应撤销,dense 臂定位回到 wave68 正文版本;
- 4a 的"LoFormer-D 死因驱动"表述失效,但 EMA/键更新频率扫描作为独立稳健性设计仍值得保留;
- 4b 的双重归因纪律中 CARE 证据失效,但 mHC ~2 有效流(2609.05309,已核验为真)与 delta-AttnRes 坍缩分析(全文)两条独立证据仍在,sparse-free 先验上修的结论**维持**,只是证据从三条变两条。

---

## v7 设计输入清单(每条注明触发条件)

1. **[触发:规则 A-win 后决定是否扩展注册表] FFN/MLP 输出入注册表**:先例=delta-AttnRes(全文,子空间互补证据)。**仅当** stage-1 diversity 探针显示 attention-only 实体多样性不足(effective 低于 Michel/Voita 冗余先验的数十量级)时启用;若 attention 实体多样性已足够,不扩展(省推理税)。扩展时 MLP 实体以 sublayer 输出整块注册(无 head 分解),键 RMSNorm 化。
2. **[触发:stage-2 立项即生效] 键一律 RMSNorm 化后再打分**:delta-AttnRes 全文配方,成本零,无触发条件争议。
3. **[触发:stage-2 立项即生效] load-balancing aux loss 降级为可选小系数正则**:依据 MoD 无 aux loss 的深度轴硬路由成功先例;避免与自发集中化证据(mHC/delta-AttnRes)反向拉扯。替换为:熵监控报警 + warmup 期 Gumbel 噪声(联合训练期衰减至零)+ 坍缩后温度重启。
4. **[触发:stage-2 可训练写端] 键更新频率/EMA 扫描保留,但去除 LoFormer 归因表述**:作为通用稳健性子实验(EMA ∈ {0.9, 0.99, 0.999} × 更新频率 {1, 10, 100 步}),对照臂"键冻结+值训练"。文献依据改写为 STE 批评文献的渐近偏差风险,而非 LoFormer-D 案例。
5. **[触发:v6 判决前 diversity 探针落地] 探针增补跨 pass 同位实体对 mean cosine**:looped 注册表特有的冗余风险(pass 间同层同 head 输出相似稀释键对比度),delta-AttnRes §4.1 因果链的转译。
6. **[触发:规则 B sparse-free 出口] 集中化先验维持但证据链修正**:引用 mHC(2609.05309)+ delta-AttnRes 坍缩分析两条,删除 CARE 引用。
7. **[触发:stage-2] pass-index embedding 保持默认包含但单独消融**:无外部先例,举证责任在我们自己。
8. **[触发:v6 写作] 新颖性表述回修**:dense headattn = "Loom 绕开而未测的精确实体垂直 attention 的 post-hoc adapter 检验";删除全部 LoFormer/CARE 引文与对比定位。headattn-topn 与 looped-pass 注册表零命中维持;组合置信度因幻影敌手清算可上修,但建议保守维持约 90%(残余风险=检索覆盖度与非英文文献)。
9. **[触发:任何引用 delta-AttnRes 的写作] 可直接引用的原文事实**:路由对比度 max 0.2→0.6(1.8×);additive zero-init 无扰动 vs replacement 约 2000 步恢复尖峰;FFN 与 attention 输出占据不同子空间、各自作为独立路由源。全文已经本机核验,引用可靠。

---

### 附:本轮检索/核验记录(备查)

- web 检索 8 次:vertical attention retrieval / head output retrieval transformer / attention over earlier layer outputs / MLP keys entities routing / memory layer keys / STE top-k training evidence / dynamic cross-layer routing MLP。
- arXiv.org 一手核验 8 个 ID:2605.21646 ✗(错配)、2605.20223 ✗(错配)、2606.26601 ✗(错配)、2610.10068 ✗(错配)、2605.18855 ✓(delta-AttnRes,另取 HTML 全文精读)、2609.05309 ✓(mHC 分析)、2607.27230 ✓(MHAR)、2611.30634 ✓(Loom)。
- OpenReview API 2 次(Vertical Attention / Kojima ICLR 2026):存在性片段级确认,全文未读。
- delta-AttnRes 全文(arxiv.org/html/2605.18855v1)精读:路由公式、depth_route 伪代码、坍缩分析、related work 四部分。
