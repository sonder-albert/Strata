# Wave86 · Head-Axis Top-N Attention 调研报告 (Research Track B)

**Date**: 2026-12-07 · **Scope**: sparse/top-N cross-head attention 的 prior art、Loom Attention 的 topN 相关性、looped-model 特有机会点
**Verdict**: **ADAPT** (改动前提下的采纳) — 详见 §7。核心提醒:**dense 24-head mixing 本身已经很便宜,纯 FLOPs 节约型 sparsity 在此规模没有意义;topN 的正当理由是 quality(noise suppression)+ cross-pass 变体的可负担性**。

---

## 1. 任务问题速答 (TL;DR)

1. **Loom 有没有 topN 概念?没有。** Loom 的 vertical attention 是用 *normalized gated linear attention* 在 per-token matrix memory 上 **dense** 地读取压缩后的早期 head 输出,明确选择 linear attention 是因为 "naive vertical attention over the outputs of all earlier heads is expensive"。原文中 "keeping over three quarters of its attention heads on" 指的是训练后分析发现 head 不落入 attention sink(保持激活),**不是 per-token head 选择**。→ topN-over-heads 对 Loom 是 novel delta,没有被覆盖。
2. **Prior art 有,而且分两类**:MoA (2210.05144) / MoH (2410.11842) / NAMOH (2609.38832) / SwitchHead (2312.07987) 都做 **per-token dynamic head routing(router/gating based)**,但它们选的是 head 的**计算/参与**,不是"head 输出之间的 content-based attention"。静态 head pruning(Michel 2019 / Voita 2019)是 background,非 dynamic。
3. **Cross-pass/looped 方向的 head reuse**:唯一近邻是 KV Replay for depth-recurrent LMs (2611.19446) — 但那是 KV cache 共享降内存,**不是 head-output mixing**。Cross-pass head-axis attention(mixing pass k 的 head 输出)在公开文献中是空白(截至本扫描)。
4. 由此推断 Inkling 的独特机会:**前一遍(loop pass)各层 head 输出已经全部算完,attend over them 不破坏并行性** — 这正好规避了"同层 head 互相 attend"的 serialization 问题(Loom 用 linear attention + matrix memory 解决的正是这个)。Looped model 天然自带"head memory",不需要 Loom 的压缩机制。

---

## 2. 逐篇 primary-source 证据

所有 abstract 均于 2026-12-07 从 arXiv 官方 abstract/API 页面直接读取,未依赖搜索摘要。

### 2.1 MoA — Mixture of Attention Heads (Zhang et al., EMNLP 2022)
- URL: https://arxiv.org/abs/2210.05144 · Code: https://github.com/thunlp/MoA
- **机制**: head-as-expert。Router per-token 从 H 个 head 动态选 **k** 个子集(sparsely gated)。head 有自己的完整 QKVO 参数。
- **方向**: tokens → heads(token 决定看哪些 head 的计算)。
- **实测**: MT 与 masked LM 上优于 parameter-matched baselines;声称可 scale head 数而保持 compute efficiency。验证规模较小(EMNLP 2022 时代,非现代 LLM 规模)。
- **topN?** ✅ 是,router top-k。是本文献族里"per-token dynamic head selection"最直白的先例。

### 2.2 MoH — Multi-Head Attention as Mixture-of-Head Attention (Jin et al., NeurIPS 2024)
- URL: https://arxiv.org/abs/2410.11842 · Code: https://github.com/SkyworkAI/MoH
- **机制**: 把 MHA 写成 head 输出加权和,heads-as-experts,weighted summation;每 token 只激活一部分 head。
- **实测(关键数字, abstract 原文)**: ViT/DiT/LLM 上只用 **50%–90% 的 heads** 即可匹配或超过原 MHA;**MoH-LLaMA3-8B 在 14 benchmarks 平均 64.0%,比 LLaMA3-8B 高 2.4 个点,只用 75% heads**。LLaMA3-8B continue-tuning 验证 → 与 Inkling 的 LoRA continue-train 场景直接可比。
- **topN?** ✅ 是。最强证据:**head 稀疏选择不损 quality,甚至因 weighted sum 增加表达力而微涨**。

### 2.3 NAMOH — Native Sparse Attention from Mixture-of-Head (2026)
- URL: https://arxiv.org/abs/2609.38832
- **机制**: 方向相反 — **heads → tokens**。K of H heads per token 激活;每个 head 只保留自己被分配的 token 并在该子序列内做 causal attention。head selection 同时决定 active parameters 和 available context,支持 head-relative RoPE。
- **实测**: 在相同总参数下可超过 fully-activated 模型;fixed K 增大 H 会缩短 per-head history,降低 per-token KV access(总 KV storage 不变)。兼容 GQA 与已有 sparse attention。
- **topN?** ✅ 是(K of H),但稀疏的是 token-axis 而非"head mixing"。
- **对 Inkling 的边际相关性**: 8 KV heads 下的 KV 成本论点诱人,但 Inkling 序列短/中端,不是当前瓶颈;记录为 MONITOR 级参考。

### 2.4 SwitchHead (Csordás et al., 2023/2024)
- URL: https://arxiv.org/abs/2312.07987
- **机制**: MoE-style attention,expert 是 attention matrix 计算(主要为省 compute+memory);可与 MoE FFN 组成 SwitchAll。
- **实测**: 262M 参数 C4 模型,**只用 44% compute、27% memory 即 match baseline perplexity**;最多算 8× 更少的 attention matrices;同 compute 下 BliMP 高 3.5+ 个点。
- **topN?** ✅ routing-based。规模偏小但 wall-clock 收益实测,证明 head-expert 稀疏化在 LM 上不只是理论。
- **注意**: 其动机是**省算力**,在 24-head/短序列场景收益会大幅缩水(见 §5 成本分析)。

### 2.5 静态 head pruning(background,非 dynamic)
- Michel et al. 2019 "Are Sixteen Heads Really Better than One?" https://arxiv.org/abs/1905.10650 — 大量 head 可静态剪掉而 quality 基本不降(尤其 test-time)。
- Voita et al. 2019 "Analyzing Multi-Head Attention" https://arxiv.org/abs/1905.09418 — 大部分 head 冗余,可 prune 到很小子集。
- 与本扫描的关系:证明 head 冗余这一前提成立;但都是 static/offline,不构成 per-token dynamic selection 的先例。(注:这两篇为经典文献凭题录引用,本轮预算内未重新逐字核验 abstract。)

### 2.6 检索中出现的弱相关项(排除记录)
- "Attention is Not What You Need"(2609.02393) 主张用 head mixing **替换** attention — 方向不同(去掉 horizontal attention),与 Inkling 的前提冲突,排除。
- MIT "sub-millisecond head-tracked TTE"(MRTraffic)为非 ML 的 wireless imaging,无关联。

---

## 3. Loom Attention (2611.30634v2) 精读 — topN 问题的决定性证据

- URL: https://arxiv.org/abs/2611.30634 · Code(官方, 已验证存在): https://github.com/Caiyun-AI/LoomFormer
- **机制**: 每个 token 上,head 的 vertical attention(对**更早 head 的输出**做 attention 以得到自己的 Q/K/V)与 horizontal attention(对 tokens)交织。**关键**: "Naive vertical attention over the outputs of all earlier heads is, however, expensive. We therefore instantiate it with **normalized and gated linear attention over a per-token matrix memory**, which stores the compressed head outputs and serves as a second residual stream."
- **即**: Loom 作者面对"dense all-head vertical attention 太贵"的问题时,选择的解法是 **linear attention + 压缩记忆**,而**不是** top-k/稀疏选择。全文检索 "top-k" 无此类机制;出现的 "sparse" 仅指 appendix 里 virtual-weight 的静态分组布局(group testing / superposition 讨论),非 dynamic routing。
- **"three quarters of heads on"** 的真实含义(原文核对):训练后分析 — "by rewiring head outputs to inputs per token, it keeps over three times as many deep-layer heads **off attention sinks** as Pythia and mHC"。这是 sink-avoidance 统计,**不是 head selection 机制**。⚠️ 单看 abstract 极易误读,必须以正文为准。
- **成本数字**: vertical attention 引入的额外 forward FLOPs 仅 **2.0%–3.7%**;300B tokens 训练的 LoomPythia-2.8B 以仅 2% extra FLOPs 达到 mHC-Pythia-2.8B 对 Pythia-2.8B 平均下游增益的 **~1.6×**,并 match(0-shot)或超过(5-shot)**Pythia-12B**;声称 match 用 3×+ compute 训练的 Transformer 与 1.7–2.8× compute 的 residual-stream baselines(HC/mHC、MUDDFormer、**AttnRes** — 注意 Inkling 已有 Block-AttnRes,这直接相关)。
- **结论1(novelty)**: per-token top-N over heads 在 Loom 中不存在 → **novel delta 成立**,但相邻 dense 机制已被证明 quality 收益很大。
- **结论2(成本锚点)**: Loom 用 dense(且压缩) 方案只花 2–3.7% FLOPs 就拿到大 quality 收益。这直接削弱"为了省 FLOPs 而 topN"的动机 — 详见 §5。

---

## 4. Looped/cross-pass head reuse 扫描

- **KV Replay for Depth-Recurrent LMs**(https://arxiv.org/abs/2611.19446, 2026-11):"only selected recurrence iterations write KV states that later iterations reuse",训练与推理用同一 shared KV topology;multiple iterations 复用同一 KV 且 performance 接近 full looped Transformer。→ 这是 **KV-axis** 的跨 iteration 复用,动机是 memory,**不是 head-output mixing**。
- **Causal Pathways in Looped Transformers**(https://arxiv.org/abs/2605.30287): interpretability 视角,提出 "Attention Sinks as Active Filters" 与 vector-stream 风格记忆;不提出 head selection 机制。
- **Attend(and) Iterate**(2605.03102)、**Depth-Recurrent Memory Residuals**(2604.26745)、**Stacked Mixture-of-Experts as Fixed-Point Computation**(2604.25182): depth-recurrence 家族,均无 head-axis topN。
- **结论**: cross-pass **head-level** 选择/mixing 在公开文献中未见 — 是 looped-model 特有空白,也是最强的差异化机会点。注意 Inkling 的 **Block-AttnRes 已在做 block 级 cross-depth content mixing** — head-axis mixer 必须证明相对它的增量,否则 redundant。

---

## 5. 成本核算 — "dense 是否已经够便宜?"(诚实评估)

以 Inkling 事实:24 heads、head_dim 128、3-pass fixed、core 12 layers。

**Dense intra-layer head mixing**(每层内、本 pass):候选集合 ≤ 24×128 = 3072 dims/层。即使做完整 softmax attention over 24 个 head-token,每 token 成本 ~24²×128 ≈ 74k MACs,对比同层 horizontal attention(seq 2048: ~2048×24×128×2 ≈ 12.6M MACs)约 **0.6%**。Loom 实测其 dense vertical attention 总开销仅 2.0–3.7% forward FLOPs,与此吻合。
→ **结论:intra-pass dense mixing 便宜到 sparsity 没有 FLOPs 意义。** 若有人主张 topN 是为了省算力,在此规模下该主张不成立 — 这是本报告最重要的诚实标注。

**Cross-pass dense mixing**(36 passes×layers × 24 heads = 864 candidates):成本 ~864×24×128 ≈ 2.65M MACs/token/层级查询,已不可忽略(约为 horizontal attention 的 20%)。**这里 topN(N∈{4,8,16,32})才真正把成本压回可忽略区间**。→ topN 的正当角色:**使 cross-pass 变体可负担**,以及 MoH 证据支持的 **noise suppression / quality 增益**(head 冗余前提下,稀疏加权和不输甚至略胜 dense)。

**Serialization 约束(决定性设计因素)**: 同层 head 互相 attend 必须串行(head i 的输出依赖 head j 的输出)→ 不可行。可行设计只有两类:
1. **Cross-depth/cross-pass**: attend **之前层/之前 pass** 已算完的 head 输出 — looped model 天然满足(pass k 的全部 head 输出在 pass k+1 开始前就绪,等价于 Loom 的 matrix memory 但免压缩、免近似)。这是 looped 架构的独特结构性优势。
2. **Router-style 选择**(MoA/MoH 式):不 attend content,只用小 router 按 token state 选 head — 并行安全,但表达力弱于 content-based。

---

## 6. 设计空间映射到 Inkling

| 设计臂 | 机制 | 并行性 | 成本 | 新颖性 | 主要风险 |
|---|---|---|---|---|---|
| A. Router topN(MoH-style, intra-pass) | per-token router 从 24 heads 选 N,weighted sum | ✅ 安全 | ~0(router 极小) | 低(MoH 已做,LLaMA3-8B 验证) | 增量创新小;但做 looped-model 首次落地仍有价值 |
| B. **Cross-pass head-axis attention + topN** | 每层 query 对前序 passes/层的 head 输出做 content attention,topN of 864(或分层窗口 36×24) | ✅ 安全(只用已算完输出) | topN 后 ~N×128×小常数,可忽略 | **高 — 文献空白** | 与 Block-AttnRes 功能重叠;需证明增量 |
| C. Loom-style dense linear attention over compressed head memory | 复刻 Loom vertical attention | ✅ | 2–3.7% FLOPs | 低(直接移植) | 压缩损失;且与 AttnRes 重叠度高 |
| D. NAMOH-style head→token routing | heads 分片持有 tokens | ✅ | 省 KV | 中 | 短序列下 KV 非瓶颈,动机弱 |

**与现有机制的相互作用**:Inkling 已有 Block-AttnRes(depth mixing)+ controller gates。臂 B 与 AttnRes 的差别是 **granularity**(head-level vs block-level)与 **selection**(sparse topN vs dense residual)。实验必须以 "AttnRes-only" 为 baseline,否则无法归因。

---

## 7. Verdict: **ADAPT**

- **不 ADOPT 原样**:原假设"topN 保 quality 同时大幅降 cost"在 intra-pass 24-head 规模下不成立 — dense 已经太便宜,sparsity 省不出有意义的 FLOPs。纯 cost 动机的 topN → REJECT。
- **ADAPT 后的假设(quality + cross-pass 双动机)**:(1) MoH 证据(75% heads + 2.4pt gain @ LLaMA3-8B scale)支持稀疏加权 head mixing 有独立 quality 收益;(2) cross-pass head-axis attention 是 looped 模型独有、文献空白的能力,topN 是让它可负担的必要条件。Loom 的 1.6×/12B-match 证据说明 head-output 之间的信息流通本身价值很大,而 looped 架构可以用比 Loom 更简单的方式获得(无需压缩 memory)。
- 训练沿用 LoRA precedent(~45M tokens),先小后大。

## 8. Pre-registered experiment spec(Wave86-B)

**Hypothesis**: 在 fixed 3-pass Inkling-2-Mini 上,cross-pass head-axis topN attention(臂B)在 iso-param/iso-FLOPs(<2% 增量)下改善 HumanEval/IFEval canonical v3 指标;若臂B不显著优于 AttnRes-only baseline,则 head-axis mixing 被现有 depth-mixing 吸收 → kill。

**参数预算**: 每 core layer:mixer query proj(128×128)+ candidate 复用现有 head output(零额外投影,或至多一个共享 128×128 down-proj)+ topN gate → 每层 ≈ 16k–33k params,12 layers ≈ **0.2M–0.4M params**(对比 45M token LoRA 预算完全可承受)。Router 臂(臂A)更小,<0.1M。

**Arms**(全部同一 checkpoint、同一 LoRA 配方、~45M tokens):
1. `B-N4` / `B-N8` / `B-N16` / `B-N32`:cross-pass mixer,topN ∈ {4,8,16,32} over 864 candidates(36 层-visits × 24 heads);N=8 为主臂。
2. `B-dense`:cross-pass dense(成本上界对照,若 dense 也赢不了 baseline 则机制本身无效)。
3. `A-N8`:intra-pass router-style MoH top8(平行性安全对照,隔离 "content-based cross-pass" 的增量)。
4. `baseline`:AttnRes-only LoRA,同 token 预算(必须复用已有 baseline 数字若同配方已存在,避免重复训练)。

**质量门**:primary = humaneval_canonical_v3 pass@1 + IFEval strict(沿用 repo 已有 harness);secondary = loss curve @10M/30M/45M tokens、downstream 小套。Gate: 主臂 N=8 需 ≥ baseline +1.5pt HumanEval 或 +1pt IFEval,且 decode tok/s 下降 <3%。

**测量附带**:topN 分布熵(pass 间 vs pass 内选择的占比 — 直接回答"cross-pass 信息是否真被使用")、head 使用率直方图(检验是否坍缩到少数 heads,即 load-balancing 是否需要 aux loss)。

**Kill criteria**:
- 所有 arms(含 dense)相对 baseline 增益 <0.5pt → 机制被 AttnRes/controllers 吸收,kill 整条线。
- topN 分布显示 >95% 选择落在**同 pass** candidates → cross-pass 无真实使用,退化为臂A,按臂A 结果裁决。
- N=32 显著优于 N=4/8 且接近 dense → sparsity 无 quality 贡献,若 dense 成本不可接受则整体 kill。

**时间表**:单 arm ~45M tokens 与既有 LoRA 实验同量级;建议先跑 baseline(若无可复用)+ B-N8 + B-dense 三臂做 go/no-go,再补 N sweep 与臂A。

---

## 9. 诚实边界

- MoA/MoH/SwitchHead/NAMOH 的数字均引自 abstract 原文;MoH 的 50–90% heads、64.0%/+2.4pt、SwitchHead 的 44%/27%/3.5pt 未在正文表格级复核(预算内),但与 abstract 逐字一致。
- Michel/Voita 静态剪枝两篇凭经典题录引用,本轮未重读 abstract。
- "cross-pass head mixing 无先例"是基于 2026-12 前 depth-recurrence 文献族的扫描结论;2611.19446(KV replay)是最接近的反例候选,但其 reuse 的是 KV 而非 head output mixing,判断为不同机制。
- Loom 的 3×/1.7–2.8× compute-match 为作者声称,尚无第三方复现;但其 2.0–3.7% FLOPs 成本数字与本文独立估算一致,成本结论不依赖其 quality 声称。
