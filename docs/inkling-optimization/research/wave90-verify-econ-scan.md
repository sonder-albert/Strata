# Wave-90 Research Scan: Verify-Window Cost Economics & Expert-Traffic Reduction

**Track E — infra/inference reconstruction lane. Date: 2026-12-07. Scanner: research agent (no GPU jobs, no engine edits).**

本项目既有测量前提 (project priors, restated so findings can be checked against them):

- Inkling-2-Mini: fixed-3-pass looped MoE, 128 experts, top-8, experts ≈71% of weight bytes.
- M1 Max (400 GB/s 档), batch-1 decode ~31 tok/s 无 spec, ~42 tok/s with DSpark.
- Marginal verify row ≈ 15ms, MoE expert scatter 主导, ~48MB DRAM per extra row at verify window.
- Merged-verify 方向: copy proposals + draft rows sharing ONE weight read.
- Training-free cross-pass expert reuse 实测 DEAD (overlap ≈ random, q33).

**⚠️ 证据可靠性警示**: 本轮检索的搜索引擎结果被严重 SEO 污染 — 多条 snippet 给出的 arXiv ID 与实际论文不符 (抽查 3 个 ID 全是错误论文)。以下所有数字仅采信于**直接抓取并通读全文的 arXiv 原文**; 无法直接验证的条目明确标注 UNVERIFIED。

---

## 1. Expert dedup in verify — 关键反直觉发现 (Lan 2610.34440)

**Source: "Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length", Yuzheng Lan, arXiv:2610.34440 (Oct 2026).** https://arxiv.org/abs/2610.34440 — **full text verified, 这是本轮最重要的单篇论文, Lean 形式化 + 三引擎实测。**

Mechanism: 把 step time 写成 bytes/effective-bandwidth + fixed, 推导 dedup 划算的精确条件: dedup 的 union-bytes 占比 ū(n) 必须低于两内核的带宽比 r(n) = β_dedup/β_slot。在 llama.cpp Metal, MLX-LM, llama.cpp CUDA 三个引擎上实测:

- **per-slot 内核的有效带宽一律更高 (r = 0.32–0.75)。** dedup 只在 **5–8 tokens/pass 以上才更快, 有些配置永远不快。**
- **llama.cpp Metal 上 re-read cost 仅 0.88–1.04 (≈1.0)** — 同一 expert 被第 2、3…行重复读取几乎免费, 且**不能用 cache 解释** (作者明确排除了 caching), 瓶颈在 dedup kernel 自身: n=2 时 dedup kernel 只有 65–147 GB/s, per-slot kernel 有 131–250 GB/s。
- CUDA 上 per-slot kernel 有效带宽从 n=4 起超过卡的名义 DRAM 带宽 672 GB/s (L2 48MiB 缓存服务重复 slots — 属于 per-slot 的有效带宽)。
- 连续 token expert reuse ρ(n) layer-mean 0.363–0.48 (n=2), 即窗口内天然有约一半重复 — 但这部分重复在 per-slot kernel 里**已经被硬件/memory 层级免费吸收**。
- 用真实 draft model 在 llama.cpp Metal 上, **plain decoding 在 33/37 个 held-out MT-Bench prompts 上反而最快** — 因为每个 draft 都加整份 expert bytes。
- 带宽拟合方法便宜: 单层 expert op 单独跑, <1 小时/模型, 预测 crossover 在 10/12 配置内误差 ≤1 个 pass size。

**Portability verdict for M1 Max batch-1-4 Metal**: ⚠️ **本项目 "expert dedup is the real lever" 假设被这篇直接冲击, 但不能直接照搬结论**。原因与行动:

1. Inkling 实测 marginal row ~15ms / ~48MB DRAM per extra row — 说明我们现在的 merged-verify kernel 是**真为重复行付了 DRAM 字节**的, 即我们更像论文里 naive per-slot 且 re-read cost 高的情形, 而不是 llama.cpp Metal 那种 re-read ≈ 免费的内核。**这意味着两件事之一**: (a) 我们的内核没吃到重复读的吸收效应 — 那最便宜的优化不是 dedup 而是**把 per-slot kernel 调到 re-read 免费** (苹果统一内存上 L2/SLC + DRAM row-buffer 局部性可以做到, llama.cpp Metal 已证明); (b) 若调到极限仍付费, 则 dedup 在窗口 ≥5 rows 时才是正解 — 论文给出精确判据 ū(n) < r(n)。
2. **必须实测我们自己的 ū/r**: 论文方法论 (<1h 拟合单层 expert op, Metal 上跑 48 点) 可原样照搬到 strata engine。这是 wave-91 最高优先级的 bench, 因为它决定 dedup 到底建不建。
3. 对 batch-1 spec window 4–8 rows 的场景, crossover 恰好落在 5–8 区间 — **窗口长度选择本身变成了一个可推导的量** (staircase in acceptance rate), 不再需要拍脑袋。

---

## 2. EcoSpec — cost-aware draft selection, training-free 的最强正证据

**Source: "Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for MoE" (EcoSpec), Xie/Liu et al., arXiv:2607.12696 (Jul 2026).** https://arxiv.org/abs/2607.12696 — full text verified.

Mechanism: 不改 target 验证规则, 只在 **draft-tree selection** 阶段把 "marginal expert activation cost" 加进打分: (1) 轻量 expert predictor Π_θ 预测每个候选 token 的 top-K experts; (2) 全局 expert buffer ℬ 记录当前验证集已覆盖的 experts; (3) 打分 = 累计接受概率 − 新增 experts 数 cost, 偏好复用已在 ℬ 里的 experts 的 draft path。

Measured: DeepSeek-V3.1 (671B), Qwen3-235B-A22B, GPT-OSS-120B; reasoning/coding/QA/dialogue; batch-1, γ=4; **end-to-end up to 1.62× speedup**, active expert footprint 持续下降, 接受率基本持平。单 expert 成本量级: DeepSeek-V3.1 FP8 一个 expert = 44.04MB HBM — 与 Inkling 每 row ~48MB 的量级惊人地一致, 说明"每多一个 distinct expert 多一份字节"在 GPU-offload/大模型世界是主导成本。

**Portability verdict**: ✅ **training-free, 与 DSpark/DFlash2 正交, 是我们 lane 里性价比最高的可移植思想**。但注意两个 attenuation:

- EcoSpec 的收益模型假设 distinct-expert 边际成本高 (HBM 世界)。在 Apple unified memory 上, 如果 §1 的 re-read-free 效应成立, marginal cost 曲线更平, 收益会缩水 — 但**不会变负**, 因为减少 distinct experts 永远减少最坏情况字节。
- predictor 本身需要训练 (在 draft model 的路由轨迹上训练, 论文 Appendix B 有细节) — 但推理时 zero-cost, 且不需要动 target model。**对 Inkling 的 3-pass looped 结构还有个独特适配问题**: predictor 需要预测 pass-2/pass-3 的 experts, 这是一个比我们原以为的更丰富的预测目标 (跨 pass 重用是 loop 模型特有的机会, q33 已证 cross-pass overlap ≈ random, 所以 predictor 学的是"哪些 draft tokens 会让三个 pass 的 expert union 最小")。

---

## 3. DuoMI — 训练期正则, 直接对标 q33 死路

**Source: "DuoMI: Dual Mutual Information Regularization for Expert Reuse in Looped Transformers", Kang et al., Huawei, arXiv:2611.33952 (Nov 2026).** https://arxiv.org/abs/2611.33952 — full text verified. **这是目前唯一一篇直接针对 looped MoE 跨轮 expert reuse 的论文。**

Exact recipe:

- 两级惩罚, 都是软路由分布上的可微惩罚, 推理时 Top-k 稀疏路由不变、零额外参数:
  - **round-level marginal MI** (G̃): 限制聚合 expert usage 对 round 的依赖 (防止两个 pass 瓜分 expert pool)。squared hinge: λ_G·[G̃ − g̃_max]₊², 默认 g̃_max = 0.02。
  - **token-level conditional MI** (D̃): 同一 token 跨 round 的 expert 替换率, **双边约束**在区间 [d̃_min, d̃_max] = [0.05, 0.30] — 注意是双边: 既不允许完全换光也不强迫完全保留 (全部保留会丧失路由表达能力)。
- λ_G = λ_L = λ_U = 0.1, τ = 1; MI 估计以 8 条训练序列为一个 statistical group, group 内对齐两个 round 的有效 token 位置。
- Cost: 在 looped OLMoE backbone (相邻层对共享 experts) 上 **pretraining 级别训练**, batch 512 序列, **~104B token positions** — 全量预训练量级, 不是 cheap finetune。
- Evidence: 15 downstream tasks 平均 50.08% → 51.82% (+1.74pp vs looped baseline)。论文同时引用 Foil (Wang et al. 2026, expert pool width/loop depth 配置) 与 MoUE (Chen et al. 2026b, cross-layer expert pools) — looped-MoE 路由文献生态在 2026 快速成型。

**Portability verdict**: 🟡 **机制上正是 q33 死路的复活钥匙 — cross-pass reuse 必须训出来, 而 DuoMI 是第一个发表的训练方法**。但成本结构要诚实: 104B tokens 是预训练量级。对 Inkling-2-Mini 的现实路径是 **continued-pretraining / 退火阶段注入** (几百 M–几 B tokens 的高质量 mix), 赌的是 regularizer 在短训练里也能把 overlap 从 random 抬上去。风险: DuoMI 论文没有 short-horizon 证据, 且它的收益是质量分 (+1.74pp) 而非直接的 expert-overlap-→-speedup 链路 — overlap 数字本身要我们自己测。**建议先在 bench 上量 "DuoMI-style penalty 在 1B-token anneal 里能把 cross-pass overlap 抬到多少", 这是训练 lane 的事, 本 lane 只需知道: 如果 overlap 能从 random 抬到 ρ(2)≈0.5, §1 的 dedup 经济学会被重新洗牌。**

替代方法: 2026 年内未见其他直接替代 (MoUE/Foil 是架构改动不是正则)。DuoMI 目前就是 SOTA-唯一。

---

## 4. Apple Silicon unified-memory expert prediction/prefetch — 基本无货

**Sources**: SP-MoE (arXiv:2510.10302, full text verified) 是 SD-aware expert offloading 的代表作: speculative expert prefetching (利用 draft/target 结构对应提前取 expert) + cutoff-layer 策略 + async prefetch pipelining, 1.07–3.5× TPOT speedup。**但它的整个问题是 CPU-GPU PCIe bandwidth contention — 统一内存上这个问题不存在。** BigMoMo (arXiv:2609.14643, verified) 同理: 手机 flash-offload 场景, 4.83× vs on-demand autoregressive offloading, 核心 trick 是用 verify window 把 expert 移动与单 token 执行解耦、按 co-loading pattern 重排 flash 上的 expert 布局 — 布局重排思想有趣, 但 Inkling 全模型在 DRAM 里, 没有 flash 层。DuoInfer (2602.12730) UNVERIFIED (未能取全文), 摘要级: 高通量 serving 用 draft 的 layer-by-layer routing logits 预测 target expert 需求, 与 EcoSpec predictor 思想同源。

**Verdict**: ❌ 对 M1 Max batch-1-4, **offloading/prefetch 整条文献线是别的星球的问题**。统一内存 + 全模型驻留 DRAM 意味着 expert "prediction/prefetch" 没有对象可预取。唯一可借鉴: BigMoMo 的 "verify window 作为 expert-reuse 机会窗" 概念框架 — 但那正是我们 merged-verify 已经在做的。LRU-beating expert prediction 在 unified memory 上是个伪命题; **真正的问题仍然是 §1 的 kernel-level re-read absorption**。

---

## 5. Batched MoE GEMV kernel design — 自己的实现就是最好的参照系, 外加一个可证的判据

nanoattention / megakernel-zoo: 本轮检索到的 nanoattention arXiv ID (2608.22882) 经核实**指向错误论文** (SEO 污染), 其最近版本的具体改进无法从一手来源确认 — UNVERIFIED。已知事实: 我们 megakernel-zoo 的 slots-of-4-pairs 设计 (4 rows 配对共享 slot 读取) 已经在做社区里没人发表过的事 — **CUDA/Metal 社区 2025-2026 没有发表过比 "dedup vs per-slot" 二分法更细的 batched-MoE-verify 内核研究**, Lan 论文 (§1) 实际上就是这个领域目前唯一的硬测量文献, 而它只测了 llama.cpp/MLX 两种 naive 内核。

**Verdict**: 🟢 没有现成答案可抄, 但 §1 给了我们**内核设计的可证伪判据**: 对任何 merged-verify kernel 变体, 量两个数 — re-read cost (同一 expert 被第 2+ 行读的边际字节/时间) 和 achieved GB/s at n∈{2,4,8}。slots-of-4-pairs 应该直接与两个 baseline 对比: naive per-slot 和 full-dedup union-read。**预测: 4-pair 是 dedup 的带宽损失与 per-slot 的字节浪费之间的 sweet spot, 但这必须实测, 论文的 ū<r 判据可以事先算出来再决定押哪边。**

---

## 6. Continuous batching weight-amortization for MoE — 正面证据稀缺, 且有一个重要的负面校正

**Source: MoE-CAP, arXiv:2505.14431 (May 2025, arXiv API verified 存在).** CAP framework 对 MoE serving 系统的结论 (sparse MoE vs dense, batch scaling): 只有当带宽饱和、系统转入 compute-bound 时 sparsity 才兑现价值; **batch 增大时 expert weights 的跨请求重用比坊间假设低得多** — 高 sparsity 模型在大 batch 下 expert working set 几乎覆盖整个 pool, "amortize weight read across batch" 对 MoE 的 dense 部分 (attention/shared) 成立, 对 expert 部分**随 batch 增大迅速饱和**。

检索中出现的 "The Batch Wall" (Katti et al., "expert weights reused by avg 2 tokens at batch 32") 说法**未能在一手来源验证** (arXiv 标题搜索零结果, 所有引用它的页面都是 SEO 聚合站) — **标记 UNVERIFIED, 不要引用**, 但其方向与 MoE-CAP 一致。

**Verdict for CB server v2**: 🟡 **对 batch-1-4 的 M1 Max, continuous batching 的 expert 权重摊销收益上限本来就低**: batch-4 时 top-8×4=32 slots 打在 128 experts 上, 即使随机路由 union 也只有 ~28 distinct/层 — 重用系数 ~1.14, 不是 dense 模型的 4×。**CB v2 的真正收益不在 expert 字节摊销, 而在 dense/attention 权重 (29% 的非 expert 字节) 摊销 + kernel launch/dispatch 开销摊销 + verify windows 的流水线重叠。** 这直接影响 v2 的设计目标排序。

---

## Final Verdict — CB server v2 值得建什么 (ranked)

| # | 建什么 | 依据 | Effort | Payoff | 风险 |
|---|--------|------|--------|--------|------|
| 1 | **移植 Lan 的 ū/r 测量 bench 到 strata** (单层 expert op, n∈{1..8}, 量 re-read cost + achieved GB/s, <1 天) | §1 — 这是 fork 在岔路口的测量, 决定后面所有 kernel 工作押 dedup 还是押 re-read-free per-slot | **S** (1d) | **决定性** — 可能省掉几周的错误方向 | 无, 纯测量 |
| 2 | **EcoSpec-style cost-aware draft selection** 嫁接到 DSpark draft: expert predictor (小 MLP, 在路由轨迹上训练, offline) + expert buffer + acceptance−cost 打分; 对 looped 模型扩展为预测 3 个 pass 的 expert union | §2 — training-free at inference, 唯一有 1.62× 端到端实测的正证据 | **M** (1-2wk: predictor 训练管线 + tree scoring 改造) | 高 — 直接减少 verify window 的 distinct experts, 这是 48MB/row 的对因治疗 | predictor 精度 → 收益衰减; Apple 上 marginal-cost 曲线更平会缩水部分收益 |
| 3 | **merged-verify kernel 变体的三向 A/B** (naive per-slot / slots-of-4-pairs / full dedup union-read), 用 #1 的判据预先计算押注, bench 验证 | §1+§5 — 论文证明 dedup 只在 5-8 rows+ 划算, 我们的窗口 4-8 恰在 crossover, 必须实测定夺 | **M** (dedup 变体是新内核) | 高, 若 re-read-free per-slot 成立甚至可能**不需要** dedup — 那就是删除工作量而不是增加 | 无 (有 #1 先行) |
| 4 | **CB v2 目标重排**: dense/attention 摊销 + 流水线重叠为主, expert 摊销不作主要卖点写进设计文档 | §6 — MoE-CAP; batch-4 的 expert union 已近饱和 | **XS** (文档决策) | 中 — 防止 v2 过度设计 | 无 |
| 5 | (训练 lane 联动, 非本 lane 执行) **DuoMI-style anneal 实验**: 1B-token continued pretrain 注入双边 hinge penalty, 测 cross-pass overlap 能否从 random 抬到 ≥0.4 | §3 — q33 死路的唯一发表解法; overlap 抬上去后 #1-#3 的全部经济学重估 | **L** (训练 lane) | 潜在最高但最远 | 无 short-horizon 证据, 纯赌 |

**不值得建**: expert prefetch/prediction-for-offload (§4, 统一内存无此问题); 任何基于 "batch 摊销 expert 字节" 的 CB v2 核心卖点 (§6); 对 UNVERIFIED 条目 (Batch Wall, nanoattention 新版, DuoInfer) 的任何依赖 — 引用前必须重新核实。

**一句话**: verify-window 经济学在 2026 下半年已经有了精确的测量框架 (Lan) 和 training-free 的对因治疗 (EcoSpec); 我们先花 1 天把 ū/r 量出来, 再决定 dedup 是建还是删 — 而 EcoSpec 的 cost-aware draft selection 无论如何都值得建。
