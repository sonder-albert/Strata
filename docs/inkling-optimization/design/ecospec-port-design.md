# EcoSpec 移植设计:cost-aware draft selection for Inkling-2-Mini(2026-12-07,wave90 Final Verdict #2 立项)

## 来源与判决前提(已定,不再重开)

- 论文:Xie/Liu et al., "Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for MoE"(EcoSpec),arXiv:2607.12696,全文已核验(wave90 §2)。DeepSeek-V3.1/Qwen3-235B/GPT-OSS-120B,batch-1 γ=4,端到端最高 1.62×,接受率基本持平。
- wave90 判决:**"无论如何值得建"**——training-free at inference,与 DSpark/DFlash2 正交,唯一有 1.62× 端到端实测的 training-free 正证据。
- 收益衰减项(wave90 §2):Apple 统一内存上若 re-read-free 效应成立,marginal cost 曲线更平,收益缩水但**不为负**(减少 distinct experts 永远减少最坏情况字节)。
- 与 86a/93/94 诊断链**正交**:本文档不依赖 ubar 判决做可行性,只用它做 sizing。ū/r 测量(wave91,dropfile 93)决定的是 dedup kernel 押注方向;EcoSpec 减少的是 distinct-expert 字节本身,两条路不冲突。

## 核心思想(一句话)

draft-tree/chain 的选择不再只看接受概率,而是 **score = 接受概率质量 − λ·新增 distinct experts 数**;verify window 里每个 distinct expert 都是真实字节(Inkling 每 row ~48MB DRAM,与论文 DeepSeek FP8 单 expert 44MB 同量级),偏好复用已在窗口内的 experts 的 draft 路径直接减少 DRAM 流量。

## Inkling looped 结构的独特适配问题(与论文的关键差异)

1. **预测目标是 3-pass expert union,不是单层。** Inkling fixed-3-pass:一个 verify row 的 expert 足迹 = 48 visits(16 core layers × 3 passes)× top-8 = 384 expert-slots。q33 已实测 cross-pass overlap ≈ random,即三个 pass 的 union 不能假设有免费重用——这正是成本所在,也正是 predictor 要学的对象。
2. **predictor 的训练目标因此比论文更丰富**:不是"下一个 token 用哪些 experts",而是"这个 draft token 被 verify 时,48 个 visits 的 expert union 是什么"。一个 token 如果 pass-1/2/3 路由高度一致,它的真实成本远低于 union 大小——predictor 学的是 **union 压缩率本身**。
3. **chain 与 tree 双形态**:生产路径是 fused tree(dspark_spec_step_greedy,budget 12-24)+ chain-draft verify fallback(dcut 插入点)。EcoSpec 在两个形态里的落点不同(见下),chain fallback 的落点**已被 D-cut 占据**,必须设计为共存而非替换。

## 现状基础设施盘点(2026-12-07 核实,全部已存在)

| 设施 | 位置 | EcoSpec 用途 |
|---|---|---|
| `INK_TRACE_EXPERTS` + `b_topk_trace` | ink_metal_runner.h:1047 | per-visit topk 路由捕获(buffer 已按 n_visits×MB×top_k 分配) |
| `INK_TOPK_DUMP` → TKD1 格式(32B header + per-visit rows + .meta.json) | ink_metal_runner.h:2448-4746 | predictor 训练数据采集,**零新引擎工作** |
| `tools/ubar_probe_driver.py` / `ubar_analysis.py` | strata-fork/tools/ | 扫描驱动可直接改造为 predictor 数据采集器 |
| `dspark_draft_tree` GPU 融合建树(probability-optimal,≤32 nodes) | ink_metal_runner.h:5389 | tree 形态的选择点在内核内 |
| D-cut 插入点(chain fallback 深度选择) | ink_serve.h:2532 区 | chain 形态的插入点,已有 margins→confidence 机制可复用 |
| `DraftFeedback`(margins[8] + gpu_ms) | ink_backend.h:259 | chain 选择所需的反馈通道已存在 |

## 分阶段设计

### Phase 0:收益上限测量(前置,sizing 不是可行性 gate)

复用 dropfile 93(ubar-capture,已在队列)的 TKD1 捕获,加一个统计 pass:

- **U(n) 曲线**:n ∈ {1,2,4,7} rows 的 verify window,跨真实 decode 轨迹,量 distinct experts / (n×384 slots) 的占比,分 pass-1/pass-2/pass-3 分解。
- **oracle 上界**:假设 predictor 完美,用 cost-aware selection 重放历史轨迹(candidates 用 INK_DSPARK top-8 dump),对比 actual window 的 distinct-expert 字节节省比例。这就是 EcoSpec 在 Inkling 上的**收益上界**,决定 Phase 1-3 的投入规模。
- 判决门槛:oracle 字节节省 < 10% → 整个项目降级为文档记录(统一内存吸收效应太强,没有字节可省);≥ 20% → 全速推进。

### Phase 1:predictor 训练管线(offline,无引擎改动)

- 数据:INK_TOPK_DUMP 在主流 bench 代表性 prompts(math500/bfcl/lcb 各 20 条,cov 已在 eval-results 里)上跑 capture,输出 (token_id, hidden 廉价特征, per-visit top-8) 三元组流。
- **特征-标签对齐规格(2026-12-07 补,设计阶段发现的结构性问题)**:predictor 在决策时刻只能看到 **drafter 侧信息**,而标签(per-visit routing)产生于 target verify 前向。训练数据因此必须是两条流的 join:
  - 特征流(新采集,Phase-0 判决后才动工):`INK_DRAFT_TOP8_DUMP` 的 feature 变体——chain 每步增写 drafter M_eff rank-256 投影(256 floats/行,join key 复用现有 slot/pos/i/plen)。这是引擎改动(~50 行,top8scan 已有 side-write 先例,逐位不影响:纯 sidecar),**Phase 0 FULL-SPEED/MODERATE 判决后再写**。
  - 标签流(已存在):INK_TOPK_DUMP TKD1,按 (slot, pos) join 到 verify 步。注意 chain step i 的特征对应 anchor_pos+i 位置的 verify 行——与 D-cut 的 margin→row 映射同一套键。
  - 分布偏移警示:draft-time 特征 ≠ verify-time hidden(后者能看到未来)。训练必须用 draft-time 特征,否则部署即崩;M_eff 投影正是为了这个对齐而存在(它是 drafter chain head 的输入投影,天然 draft-time)。
- 模型:小 MLP(2×1024 hidden,~5M 参数),输入 = drafter 已有的 M_eff rank-256 投影(**复用 loopcd-adaptive-design 里 L1 的同一个 cheap probe 论证**——dspark 设施已有,rank-256 GEMV ~2% 成本),输出 = 48 visits × 128 experts 的多标签二值预测(或更省:按 visit 分组预测 top-8 的 128-way 分类,共享 trunk)。
- 训练:普通交叉熵,offline,可以在 M1 Max CPU/GPU 空闲缝隙或魔搭免费实例跑;**不进 eval GPU 队列**。
- 验收:held-out 轨迹上 per-visit expert recall@8 ≥ 0.7(论文 Appendix B 的量级);union 预测的 Jaccard ≥ 0.6。不达标 → 降级为 chain-only heuristic(用 pass-1 路由近似全部,放弃跨 pass 预测)。

### Phase 2:chain 形态——cost-aware 深度/候选选择(与 D-cut 共存)

chain fallback 没有选择分支的自由(chain 是线性的),EcoSpec 在 chain 里能做两件事:

1. **re-rank 每步候选**:drafter 每步暴露 top-8 candidates(INK_DSPARK dump 已证明通道存在);把 step-i 的 token 从 argmax 换成"接受概率足够高且 predicted marginal experts 最少"的候选。这改变 chain 内容本身——**这是最难的部分,放最后**。
2. **cost-aware 深度**:D-cut 已经按 margin confidence 选 verify 深度;EcoSpec 加一个并联信号——若前 k 步的 predicted union 已饱和(后续步骤 marginal experts ≈ 0),即使 confidence 下降也值得验证更多行;反之若每步都引入大量新 experts,提前截断。实现上是把 dcut 的 depth 决策函数从 f(margins) 扩展为 f(margins, predicted_marginal_cost),**逐位一致性天然保持**(只改 verify 多少行,不改任何一行的数值)。

### Phase 3:tree 形态——cost-aware 节点选择(主战场)

fused tree 是生产路径,收益主要在这里。节点选择在 `dspark_draft_tree` 内核内是 probability-optimal 的;cost-aware 化有两条实现路线,按成本排序:

- **路线 A(便宜,先行)**:树照常在 GPU 建,serve 侧拿到 InkDraftTree 后**重打分剪枝**——用 predictor 给每个节点算 marginal cost,按 score = 累计接受概率 − λ·marginal_experts 剪掉低分节点,把剪后的子树送进 verify。零内核改动,verify 行数只减不增,**greedy 逐位不变性严格保持**(被剪的行根本不存在于 verify window,留下的行数值不变)。
- **路线 B(贵,后行)**:把 cost 信号塞进内核建树循环,在 expansion 时就偏向低成本分支。需要把 predictor 的 MLP 搬进 Metal kernel(rank-256 投影 + 2 层 MLP,~5M 参数 bf16 = 10MB,可行但工程量大)。只在路线 A 实测收益 ≥ 15% 且证明瓶颈在"建树时就没展开好分支"时立项。

### λ 的标定

λ 把"接受概率"和"expert 个数"放到同一量纲:一个 marginal distinct expert 的 DRAM 成本 ≈ 单 expert 字节数 × 48 visits,换算成毫秒后对照 verify row ~15ms 的总成本。初值 λ 使"引入 8 个新 experts(一个全新 visit 集合)≈ 抵消 0.1 接受概率"。**λ 必须用 Phase 0 的实测字节/ms 换算标定,禁止拍脑袋**;标定文档进 experiment registry。

## 正确性约束(不可违反)

1. **greedy 逐位一致**:EcoSpec 只影响 verify 哪些行/多深,任何被 verify 的行的数值与现状完全一致。accept/reject 规则一字不动。
2. sampled chain(INK_SPEC_SAMPLED)与 D-cut 的既有互斥纪律(nongreedy-spec-decoding-spec.md §8)同样适用于 EcoSpec:sampled 链没有 margins,cost-aware 深度信号在 sampled 链上默认关闭,直到 q(d)-confidence 校准落地。
3. predictor 推理成本必须 < verify row 成本的 2%(rank-256 GEMV + 5M MLP ≈ 满足),否则收益被自身吃掉——每次部署前在 bench 里量 overhead 并记录。
4. predictor 只读 drafter-side 特征,**绝不引入 target model 的额外前向**——这是 EcoSpec training-free-at-inference 的根基。

## 依赖与排序

| 依赖 | 状态 | 阻塞什么 |
|---|---|---|
| dropfile 93 ubar-capture 落地 + ubar_analysis | 在 GPU 队列(math500 之后) | Phase 0 的 U(n) 实测 |
| INK_DSPARK top-8 candidate dump 通道 | 已存在(runner.h:266 注释/5233) | Phase 0 oracle 重放 |
| dspark M_eff rank-256 投影复用论证 | loopcd-adaptive-design L1 已论证 | Phase 1 predictor 输入特征 |
| 魔搭免费实例(token 待用户重生成) | 用户待办 | Phase 1 训练加速(非阻塞,M1 缝隙也能跑) |

排序:Phase 0(等 93 落地,纯分析)→ Phase 1(offline 管线)→ Phase 3 路线 A(tree 重打分,主收益)→ Phase 2(chain 共存改造)→ Phase 3 路线 B(条件触发)。

## 一句话

EcoSpec 是"对因治疗":Inkling verify 的真实成本是 distinct-expert DRAM 字节,而 draft 选择目前对这些字节完全盲。先把 oracle 上界量出来,再用 5M 参数的小 predictor 把 draft 选择变成 cost-aware——引擎数值一行不动,逐位一致性免费保持。
