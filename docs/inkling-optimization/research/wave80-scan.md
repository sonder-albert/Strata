# wave80 侦察+精读:LoopSeer 首发日收割(2026-12-09,12-07→12-09 窗口)

日期:2026-12-09 · 一手来源:arXiv API + abs/html 全文页逐篇核验 + 本地 checkpoint/engine 直读
触发:heartbeat 例行补扫(wave79 止于 12-07);12-07 批 arXiv(台北 12-08 09:00 后可见)首次入库。

---

## 一、arXiv 窗口增量(looped transformer 轴,12-07→12-09)

| ID | 标题 | 一手核验 | 处置 |
|---|---|---|---|
| 2612.10513 | **LoopSeer: Budgeted Forest Verification for Looped MoE** | abs+html 全文 | **精读,ADOPT**(见§二) |
| 2612.11533 | LoopMax | 已读(v16) | 维持 SPLIT |
| 2612.11715 | LoopViM(视觉) | abs | 无关,跳过 |
| 2612.09152 | LoopHR(图像生成) | abs | 无关,跳过 |
| 2612.08874 | LoopTransX(移动 NPU 无损加速) | abs | **登记**:检索+中间 loop 预测混合起草 + confident token 延迟剩余 loop;机制面与 LoopMax/selfspec 家族重叠,移动 NPU 语境,优先级低于 LoopSeer;defer 至 draft 阶段参照 |
| 2612.08211 | SPIRIT(速度驱动在线自适应 layer-skip) | abs | skip-ratio 一阶控制变量思想登记;自投机通用件,非 looped 专属,MONITOR |
| 2612.05672 | Bi-SSD(verifier-aligned draft subnets,training-free) | abs | MLP channel 级 draft 瘦身思路登记,MONITOR |
| 2612.06227 | **HeadStart**(verifier-guided parallel drafting) | abs | **draft 期吸收**:解决 DFlash/DSpark 系"起草-验证串行化"——轻量 probe 用 verifier 中间表征预测首个拒绝位置+修正 token,frozen drafter 单 pass 打包产出条件化续写;H200 实测对 DFlash 再 +54pp、DSpark +44pp AR-normalized speedup。进 draft 矩阵设计参照表 |
| 2612.10981 | Constant-Memory Hybrid Reasoning audit | abs | 非 looped 直接相关,跳过 |
| 2612.11575 | SamePath(跨 GPU 代际确定性推理) | abs | 工程参考,无关主线 |

**loom v6 新颖性窗口核查:零威胁**——无任何 head 粒度跨层实体检索/深度轴 top-N 新提交。

## 二、LoopSeer(2612.10513)精读——判决 ADOPT(verify 框架层),三项已内部化/两项新增

### 论文事实(全文一手核验)

- 对象就是 **Inkling 2 Mini 家族(两个 checkpoint)**:6 prelude + 12 core(top-8/128 experts)×R passes + 6 coda,attention 与 width-4 ShortConv 交错。
- **训练免费**;单请求 H200:外部 DFlash-2 起草最高 **2.37×**;**内置 MTP head(零外部权重)>2×**;batched 1.47–2.22×,峰值 1837 tok/s。
- 三个机制:
  1. **stage-aligned feature extraction**:drafter 特征层按 prelude/core/coda 分段映射,core 内位置按 pass 保偏移映射(公式 1),换 loop 数 R 不失效——参数无关;
  2. **lazy global best-first forest**:硬件匹配预算 T 锁定专家带宽上限,槽位按 survival score(路径累计 draft 概率)**跨请求全局分配**;前缀闭包性质 ⇒ 全局 top-(T−B) 排序即最优(Prop.1);**固定预算下验证延迟对 draft 拓扑近似不变**(routing 波动按 O(1/√(L·R)) 自平均)——专家流量吞吐在 width 8 见顶;
  3. **pass-synchronized path verification**:每个节点沿 root-to-node 链 gather width-4 ShortConv 窗口,**跳过 sibling**;同步逐 pass 验证,Thm.1 因果等价(贪心/目标采样下与 AR 逐位一致)。

### 与 strata 现状对照(直读 engine 源码实测)

1. **ShortConv sibling 污染:我们已经是对的**。`ink_sconv4_tree`(ink_metal_ops.metal:2113)沿 parent_buf 链 p1/p2/p3 回溯 gather,兄弟节点不进入窗口——与 LoopSeer path-only 语义**独立收敛**。此项不构成差距,但 LoopSeer 的 Thm.1 首次给出该设计的形式化正确性背书(此前我们只有 byte-identical 实测)。
2. **Inkling 的 MTP head 是训练好的官方组件**——build-model/config.json `mtp_config` 直读实证:3 hidden layers、block_size 8、markov_rank 256、target_layer_ids [5,23,41,48]。engine 早已集成(batched MTP #6547/#6578/#6582 等上游提交)。LoopSeer 的 ">2× 零外部权重"数字证明:**该路径的成熟 verify 框架价值高于此前 draft 矩阵的内部评估**——draft 阶段预算分配时 MTP-first 的优先级上调,LoopMax arm A/B/C 预注册需加一条对照:MTP+LoopSeer-式 verify 是 training-free 基线,训练型 drafter 必须显著赢过它才立项。
3. **新增吸收项 A(stage-aligned 提取公式)**:若未来 R 可变或 drafter 特征层跨配置迁移,按公式 1 分段映射。当前 R=3 固定,登记为设计约束即可。
4. **新增吸收项 B(全局 survival-score 槽位分配)**:这是 CB server 多槽直接可用的调度升级——预算 T 固定时把 verify 槽从"每请求均分"改为"按路径存活概率全局分配",论文报告 batched 1.47–2.22×。**这是我们的 infra 重构(CB server)阶段应吸收的排名第一的调度思想**。
5. **新增吸收项 C(宽度-专家流量标定)**:H200 bf16 下 width 8 见顶;**M1 Max + sq10 的专家字节成本结构不同,width-scan 必须本地实测重标定**——登记为 draft/verify 阶段 A/B 实验( harness 已具备 tree M≤32 能力)。

### 判决边界(防止范围蔓延)

- LoopSeer 是 **verify 框架+drafter 无关调度**,不改变"draft 对齐最后"的优先级排序;其调度思想(B)属 infra/CB 范畴可提前吸收,但 MTP/tree-verify 全链实测仍排在架构魔改(loom v6 等)之后。
- 论文代码未随 v1 发布(html 未见仓库链接);数字为 H200 bf16 口径,**不可外推到 M1 Max sq10**——所有本地结论以实测为准。
- 与 LoopMax SPLIT 判决不冲突:LoopMax 机制 1(并行块起草)是 drafter 侧,LoopSeer 是 verify/调度侧,两者可组合。

## 三、其余维持

- TALA/MoLT/Floodgates/LoopD 等既有判决无一被本轮新文献推翻。
- 社区面(HF/GitHub)本轮未扫——上一扫 wave79 止于 12-07,nanoattention/InkSplash 等参照口径不变。


## 三-b、社区面补扫(2026-12-09 08:30,HF API 按 lastModified)

- **sliderforthewin/inkling-2-mini-metal-loop-r6**(12-08 发布,已有一手 README 核验):**首个社区可变深度 LoRA 适配器**——36.8M 参数单 adapter 跨 {3,6,9,12} passes 课程训练,serve 时可按 t=3/6/9/12 导出;val NLL t=3 0.3043 / t=12 0.2919。任务面是 Metal kernel 合成(392 条硬件验证语料),报告 t=3 达其 Metal-4 纪录 80% final-fast、~103 tok/s aggregate(mlx-serve x4 并发口径,非 strata)。
  **登记**:pass 数可变(τ 变)是社区已走通的服务形态——draft 矩阵中"τ≥4 翻正 spec/τ≤2 关闭"的判据不能假设固定 τ;可变深度训练配方(recurrent-controller + 多深度课程 + 深 loop LoopCD 回蒸浅 loop)进架构车道参照表。注意其训练目标是 kernel 合成窄域,通用域质量未测。
- Atlas3D exl3/fp8 系(12-08 多个)与 mradermacher abliterated GGUF 系:量化/abliteration 生态持续,无新机制;EXL3 路线已在册。
- Inferact/reload-ci-Inkling-NVFP4-L6E16(12-09):nvfp4 CI 工件——**社区 nvfp4 兴趣旁证**,支持我们 nvfp4 Metal PR 的上游价值。
- 零命中维持:无第二个 head 级垂直路由/深度轴稀疏工作。


## 四、12-08 批次补扫(2026-12-09 12:00 台北,arXiv API 一手核验)

### 1. Frozen-KV 表达力理论(2612.12433)——depthkv v7 的理论托底,预发射判决升级

**论文事实**:looped transformer 每 loop 刷新全部 KV 的成本是 O(Tn²) attention + KV 内存 ×T;
冻结 KV(FLT)线性化但常掉精度。本文给出表达力边界的精确刻画:
- LT(不冻结)通过并行跨 loop 上下文更新,匹配同深度非共享 transformer,两 loop 解 parity;
- **冻结未上下文化的输入 KV** ⇒ T-loop FLT 归约为 T 轮两方通信协议:多层指针追踪至少需要 k 个 loop
  (LT 只要 ⌈log₂(k+1)⌉),集合不交集需要线性多 loop(LT 只要 2)——**原始 KV 冻结在多跳推理上是可证有害的**;
- **关键正面结果:先用初始 LT loop 上下文化 cache 再冻结,每多一个初始 loop,剩余 FLT 串行 loop 需求减半**——
  contextualize-then-freeze 是理论上有保证的形态。

**对管线的意义**:
1. depthkv v7 的设计形态(前段 loop 全量建 KV,后段冻结复用)正是该论文证明**唯一可行**的冻结形态——
   预发射判决从"工程试探"升级为"理论托底方向",GO 维持且信心增强;
2. 反面对照同样明确:**任何"从 token embedding 直接冻结"(零上下文化)变体在多跳任务上理论必死**——
   v7 臂设计中若存在 raw-freeze 对照臂,其预期失败已被理论预言,失败不构成新信息,成功才是异常;
3. RULER-NIAH 本质是 k 跳指针追踪家族——这解释了跨-pass KV 共享系死刑(settle 清单)的理论根因,
   该 settle 获独立理论支撑,勿重开。

### 2. 组合泛化失败归因(2612.12889)——loom/headattn 方向的间接佐证

任务阶梯(prefix scan → 序列化算术树)实验证明:looped 模型训练范围内全部拟合,
但仅当操作数与操作符距离固定时才能外推;**失败主因是 syntax inference(定位操作数)而非执行**——
把冻结模型的 attention 强制限制到真实操作数位置即可修复外推(scan 全修复,树在训练深度+1 大部分修复)。
**对 v6 的解读价值**:内容寻址检索是 looped 模型的能力瓶颈所在——若 headattn 臂 win,
"跨层实体检索"提供的是模型自身缺失的操作数定位能力,机制叙事获独立任务族支撑。
本文也含反面事实:更大模型/其他位置编码/CoT/3.5B 预训练 looped 模型**均不能**弥合该差距——
规模不是解,路由机制才有可能是。

### 3. 零命中维持

12-08 批次无 head 级垂直路由/深度轴稀疏/跨 pass 实体注册表新提交——loom v6 新颖性窗口继续零威胁。
