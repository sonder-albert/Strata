# wave72 三路 deep-research 综合扫描(2026-12-07)

> 轨道 A:跨-head/Loom/top-N head routing 一手文献核验(Popper)
> 轨道 B:loop 模型推理系统优化 12 月增量核验(Fermat)
> 轨道 C:上游贡献与主流 benchmark 证据链(Boyle)
> 纪律:关键论文均以 arXiv 摘要页/官方 repo 一手核验;LoFormer/CARE 继续禁用。

## 0. 对用户 steer 的直接回答

用户问:token 有 attention、FFN 有 expert routing,head 之间为什么不能做 attention 或类似操作?Loom 现在还没有 top-N,能否做完全自由 loom attention + DSA 式 top-N head?

**答案:可以做,而且值得做;head 间通信本身不新,但“跨层/跨 pass 的 exact head-entity 检索 + top-N hard routing + looped-pass registry”的组合仍未被文献占领。**

- “head 间能交互”已有成熟层内证据:Talking-Heads、Knocking-Heads、IHA、MEA、DAMCHA。但它们混的是同层 logits/weights/QKV,不是跨层已完成实体。
- Loom(2611.30634)明确提出 vertical attention over earlier heads,并写出 naive exact 形式;但它判断昂贵后转向 compressed matrix memory,**未训练 exact-entity dense vertical attention 对照**,也**没有 top-N/hard selection/Gumbel/STE** 机制。
- DSA/NSA 的 top-k 是 token 轴,不是 depth/head entity 轴;MoA/MoH/SwitchHead 的 top-k 是 head activation routing(选谁干活),不是 memory/communication routing(选谁听谁说)。
- 因此:dense/free headattn 是必要对照与机制下界;**真正应保护的主打新颖点是 top-N exact-entity depth/head routing + looped-pass registry + post-hoc zero-gated adapter**。

## 1. 轨道 A:headaxis 文献判决

### 已证实

1. Loom arXiv 2611.30634 存在且主题匹配,官方 repo 可访问。
2. Loom 摘要与全文明确:vertical attention over outputs of earlier heads;naive exact vertical attention 被写出但称 expensive;实现采用 normalized/gated linear attention over compressed per-token matrix memory。
3. Loom v2 全文检索 `top-k/top-n/gumbel/straight-through/hard selection` 0 命中;ablation 无 exact dense naive arm。
4. DeepSeek-V3.2/DSA 是 fine-grained token sparse attention;NSA(2502.11089)也是 token 轴稀疏。
5. MHA2MLA(2502.14837)是 MHA→MLA KV 压缩迁移,不是 head routing。
6. MoA(2210.05144)/MoH(2410.11842)/SwitchHead(2312.07987)/NAMOH(2609.38832)是 per-token head activation routing,选择对象不是已完成上游实体。
7. MUDDFormer/DCA/AttnRes/MHAR/delta-AttnRes 说明 dense/soft cross-layer routing 已拥挤;写作不得声称“first vertical/cross-layer attention”。

### 新颖性矩阵

| 实现 | 最近邻 | 新颖性风险 | 定位 |
|---|---|---|---|
| dense/free exact headattn | Loom naive vertical attention;DCA/MUDD/AttnRes/MHAR | 中 | “exact-entity vertical attention as post-hoc adapter for looped transformers”,不是首创 vertical attention |
| top-N hard routing over upstream head entities | MoA/MoH/SwitchHead;NSA/DSA;MoD | 低-中 | 最强主张:DSA 式 top-k 从 token 轴转置到 depth/head-entity 轴 |
| STE/Gumbel | 离散路由训练工具 | 零架构新颖性 | 训练配方,不作为创新点 |

### 预注册写作建议(采用)

> 本工作不声称首创 head 间交互或垂直/跨层 attention。层内 cross-head mixing 已有 Talking-Heads、KHA、IHA、MEA、DAMCHA;跨层 dense routing 已有 MUDDFormer、DCA、Attention Residuals/MHAR;Loom 明确提出 vertical attention over earlier heads,但出于成本将其实现为 compressed matrix memory,未训练 exact-entity dense vertical attention 对照,也未采用 top-N hard entity selection。我们检验的是另一组合:在 frozen/post-hoc adapter 设置下,将上游已计算的 `(layer, pass, head)` outputs 作为 exact memory entities,由下游每个 token/query-head 内容检索;稀疏变体将 DSA 式 top-k 从 token 轴转置到 depth/head-entity 轴。该机制与 MoA/MoH/SwitchHead 不同,因为被选择对象均已计算完成,选择只改变通信/记忆读取,不改变计算激活。

## 2. 轨道 B:loop 推理系统增量判决

**总判决:2026-12-05 至 12-07 没有足以推翻当前路线的论文或实现增量。** 非贪心 spec 继续“完整 Leviathan + q 通道先行”;loom v6/v7 排队不变。

### 新增 actionable

1. **TVP(2611.00588) ADAPT,未来 draft 训练目标候选**:CE/KL 不直接优化 expected acceptance length;TVP 摘要声称 fine-tune acceptance length 比 CE +9.8%、比公开 DFlash2 recipes +6.2-12.9%。当前不插队;dspark/DFlash2 distill v3+ 或 floodgates/loopdraft 训练重启时进入 loss 对照。
2. **TableTune(2610.38968) ADAPT,serving 侧方法论立刻吸收**:实测 batch size × draft length 的 decode step time 生成硬件表,再用 live acceptance 在线校正。对 M1 Max 单平台比通用搜索框架更合适。GPU 空档后应测 `slot/depth/row cost` 表,作为 CurveK/D-cut 硬件先验。
3. **Pando(2611.32269) MONITOR→未来 ADAPT**:noise-coupled pruning 的 lossless 非贪心 dynamic tree;当前链式 Leviathan 先做对,树化以后再说。

### 维持原判

- Floodgates DEFER;TALA/MoLT 维持架构路线 REJECT、机理/超参 ADOPT;LoopCD 低优先级/事实性负面;LoomKV 不做 decode 提速主线;LoopKV/LoopVQ MONITOR;CurveK/CE-rate 维持 wave71 优先级;LOON/LoopSkim 维持 ADAPT/ADOPT-candidate。

### 对当前非贪心 spec 的影响

- 无一手证据支持“sampled draft 但不传 q 的近似 verify”。
- 第一实验不是跑分,而是接受率×成本网格:`T∈{0.6,0.75,0.9} × {off,greedy-draft,sampled-draft}`,指标 per-depth acceptance、tok/s、draft/verify cost;然后 β sharpness 校准。
- D-cut 交互仍是最大未解风险:sampled chain 不写 margins,不得直接组合。

### 引用勘误

用户提供的“terminal KV cache sharing”三联中:
- `2502.05171` = recurrent-depth latent reasoning,不是 KV sharing 直接证据。
- `2610.06833` = fixed-point looped models part II,不是 KV sharing 直接证据。
- `2610.31633` 才是 BeNice KV-sharing。

## 3. 轨道 C:上游贡献与 benchmark 证据链

上游 Strata 真实门槛来自 `.github/CONTRIBUTING.md`(注意:不是 `docs/CONTRIBUTING.md`,轨道 C 路径写错,内容经 leader 对照原文核验成立):

1. 重大功能/架构/默认值变更必须先 issue 获 scope agreement;focused fixes 和 benchmark reports 可直接 PR。
2. 标题必须 `[Engine]/[GUI]/[TUI]/[Benchmark]/[Docs]/[Other]` 前缀;缺失会触发标题检查失败——这很可能解释邮箱中反复出现的 `PR run failed` 一类通知,但每封仍需逐项核对失败 job。
3. AI 辅助欢迎,但 contributor 必须能解释每行改动;validation 必须区分 Passed/Failed/Not run。
4. 新功能 opt-in,默认路径不变;性能声明必须同机 baseline before/after。
5. 失败 research PR 也是受欢迎贡献,前提是诚实写明 invariant 未过。

### 贡献排序(采用)

1. **M1 Max `[Benchmark]` 实测报告**:零风险、可随时发,建立 upstream 信誉。
2. **nvfp4 Metal PR**:GPU 空闲且真机 A/B 后提交;证据链镜像 NVFP4.md CUDA 先例。
3. **非贪心 spec**:先短 issue 锚定“对齐 vLLM/SGLang probabilistic draft 模式,opt-in,默认不变”,附 Monte Carlo 摘要;真机 acceptance-length invariant 达标后 PR。
4. **loom/headattn**:先 HF 权重+技术报告;上游推理引擎 PR 等 v6/v7 verdict 与主流 bench 后再谈。

### benchmark 增补(采用)

在现有 MMLU/HumanEval/AIME/GSM8K/IFEval/loopstress 上补:
- RULER 4K/16K/64K(长上下文优先级最高)
- LiveCodeBench v6
- GPQA Diamond
- BFCL v3/v4(工具调用)
- MT-Bench 或 Arena-hard 子集(非贪心采样质量,非贪心 spec 必配)

长上下文专项:strata 式 needle 4K/32K/128K、decode-at-depth tok/s 阶梯、≥32K KL invariant。每个 verdict/PR 必须写 Limits:未测什么。

## 4. 立即可执行队列(不改变 loom v6 判决纪律)

1. 已提交:非贪心 sampled-spec 完整 Leviathan 实现(commit `b1f2a86e5`)。
2. 等待:run15 math500/verdict;不得中途替换运行中 serve。
3. GPU 空档后:sampled-spec A/B 网格 + β sharpness 校准 + TableTune 式 cost table。
4. Kaggle 配额刷新后:watchdog 自动 loom v6/depthkv;v6 verdict 前不得点火 v7。
5. 上游动作:先准备 M1 Max benchmark 报告骨架;nvfp4/非贪心 spec 等真机证据。
