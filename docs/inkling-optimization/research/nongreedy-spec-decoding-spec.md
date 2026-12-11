# 非贪心投机解码：精确数学、生产惯例与 strata 实现路线

日期：2026-12-07。范围：temp>0 请求下 strata(ink_serve.h) 开 drafting 的数学规格、生产引擎惯例对照、偏差量化证据、验收协议、实现判决树。
一手证据：ink_serve.h 现状、vLLM v0.11.0 `rejection_sampler.py`+`test_rejection_sampler.py`、SGLang main `spec_utils.py`、llama.cpp master `examples/speculative/speculative.cpp`、oMLX main `omlx/speculative/processing_sampler.py`、exllamav3 main `generator/generator.py`、nanoattention main `docs/SPECULATIVE.md`、mlxcel `docs/speculative-acceptance.md`（生产级验收文档范本）、CE-rate 论文 arXiv 2612.04869 全文。

---

## 一、Verdict

1. **现有 `verify_draft_logits` 在 greedy draft 下不是有偏，而是精确**——"只有 p(draft) 没有 q(draft)"在 draft 为 one-hot（greedy argmax 链）时恰是精确特例：min(1,p(d)/q(d))=min(1,p(d))=p(d)，残余 (p−q)+ 恰为"p 删除 d 后归一"。**真正的数学问题只有一个：该实现对"非 one-hot 的采样 draft"才有偏**。而真正的工程问题是另一个：**greedy draft 在高温下接受率崩掉**——CE-rate 实测 T=1.5 时 greedy draft 比自回归还慢，采样 draft 反而 1.94x。我们 bench/生产跑在 T 0.6–0.9，介于两者之间，必须实测定位。
2. **生产引擎在非贪心请求上的主流答案不是"近似接受"，而是两条精确路径**：(a) vLLM/SGLang/llama.cpp 的完整 Leviathan 链式 rejection sampling——需要 accept 测试的标量 q(xi) 和 rejection 修正的 q 行，且在 GPU 上免费得到；(b) oMLX/exllamav3/mlxcel 的 sampler-match——完全不需要 q，逐位置从 target 新鲜采样、draft 与新鲜样本相等才接受。两者的选择是工程带宽问题，不是数学问题。
3. **对我们的决定性推导：当 drafter 足够好时 sampler-match 比 greedy draft 还差**。draft q=p 时 sampler-match 接受率 = Σp²（纯度），而 greedy draft 接受率 = p(d) = max p；T 0.6–0.9 下 p 是尖的，max p ≫ Σp²。DSpark 本来就是按 greedy target 训练、接受率 0.5-0.86 量级的强 drafter——sampler-match 会浪费它。**结论：首选完整 Leviathan（精确且接受率最优 1−TV），sampler-match 只作零带宽 fallback。**
4. **完整 Leviathan 的 q 行成本几乎为零**：accept 测试只需每位置一个标量 q(xi)（draft 采样时顺带记下）；唯一需要行级 q 的是首拒位置的残余采样 (p−q)+。UMA 上 readback 一整行 128k×fp32≈512KB，微秒级，而一次 target verify 是 GB 级字节流——带宽可忽略。真正的成本在 draft 侧要输出 dense logits 而不是 top-8 dump。**top-8 近似残余有界但有偏（见 §5），判决树里排第三。**
5. **penalties 是独立的精确性杀手，与 sampling 无关**：exllamav3 的教训——有 repetition penalty 或 stateful filter 的请求，位置不再独立，必须逐位置串行 walk（先采位置 i 才能构位置 i+1 的 mask）。ink_serve 现有 greedy 门控恰好排除了 penalties 请求，非贪心扩展应保留这一排除（T 0.6–0.9 生产请求不带 rep penalty 的话影响为零）。

---

## 二、精确数学规格（可直接当实现 contract）

记 target 在 verify 位置 i 的**有效采样分布**为 p_i（先加 penalties→top_k/min_p/top_p 过滤→温度缩放→归一，与 baseline `sample_logits` 完全一致的操作序），draft 链 d = (d₁,…,d_nd)，q_i(·) 是 drafter 在**已接受前缀**条件 next-token 分布。注意 q_i 的条件性是数学要求：q_{i+1} 必须以 d₁..d_i 已入上下文为条件，对 DSpark/MTP 类 sequential-Markov drafter 天然成立，对并行 block-diffusion draft（DFlash 系）是其条件独立近似自带的既有近似、与本 verify 无关。

**Leviathan/Chen 2023 链式 verify，逐位置语义：**

```
for i = 1..nd:
    读 verify row i 的 target logits，算出 p_i（前缀 = 已提交token + d₁..d_{i-1}，全部已被接受）
    取 accept 测试需要的两个标量：p_i(d_i) 和 q_i(d_i)
    抽 u ~ U(0,1)：
      若 u·q_i(d_i) < p_i(d_i)  —— 即 u < min(1, p_i(d_i)/q_i(d_i))：
          接受 d_i，commit，进入 i+1
      否则：
          拒绝。d_i..d_nd 全部丢弃（它们都以被否定的前缀为条件）。
          从残余分布 r_i(x) ∝ max(0, p_i(x) − q_i(x)) 采 correction token z，commit z。
          本轮结束。
若 nd 个全接受：
    row nd+1（bonus row）上从 p_{nd+1} 直接采样 bonus token，commit。本轮结束。
```

输出 token 流与 baseline 逐 token 从 p 采样**分布完全相等**（不只是边际——逆-CDF 耦合下 joint 也一致）。单位置接受概率 1−TV(p_i,q_i)，这是任何保分布规则的**上界**（maximal coupling，mlxcel 文档有干净证明叙述）。全链期望接受长度 = 1+Σ_k Π_{i≤k}(1−TV_i)。

**几个容易写错的点（全部是一手源码注释里的踩坑记录）：**

- accept 测试的 q(xi) 必须是**draft 实际采样所用分布**在同一步的值，不能事后重算——SGLang 注释明确：hand the returned q, not a recomputed one。draft 侧有 top-k/penalty/temperature 变换时尤其。
- 残余采样用的 q 是**未截断的完整 q**；p 则必须是**有效分布**（过滤+温度之后）。两者不对称是因为数学角色不对称：残余 = 有效 target 中 draft 没覆盖的部分。
- greedy 行是退化特例而非独立规则：q one-hot 时 p(d)≥1·u ⟺ u<p(d)，残余 = p 删 d 归一。SGLang 把 temperature=0 rewrite 成 top_k=1 后走同一条路径，靠 verify 侧同样的 renorm 保持成立。
- vSL/裁剪词表下：off-list draft token 的 q 在 cropped target 眼里恒为 0/不可达，接受率 0，必拒——ink_serve 现有注释已正确处理，非贪心扩展要保持。
- penalties 使 p_{i+1} 依赖位置 i 实际发出的 token，verify 行不可独立批处理：要么排除（推荐），要么 exllamav3 式串行 walk + processor 快照回滚（成本高、只在必须支持时做）。

---

## 三、生产引擎对照表（全部一手源码/文档）

| 引擎 | 非贪心是否开投机 | 非贪心 verify 规则 | 精确性 | draft 温度/determinism |
|---|---|---|---|---|
| **vLLM** (v1, v0.11.0 `rejection_sampler.py`) | 开 | 完整 Leviathan：u<p(d)/q(d) 逐位置 + 残余 exponential-race (Gumbel 技巧) 采样 + bonus row。greedy 行走独立 argmax kernel | 精确（注意：draft_probs=None 即 `NO_DRAFT_PROBS` 时 q(d)=1，仅当 draft 真为 one-hot 才精确） | drafter 由实现决定；EAGLE 头采样。CE-rate 实测其默认 greedy draft 在 T1.5 负收益 |
| **SGLang** (`spec_utils.py`) | 开 | 完整 Leviathan：`coin*q(X) < p(X)`；残余 (p−q)+ | 精确 | **q = softmax(draft_logits / T_request)**——draft 温度显式跟随请求温度，注释原话"higher acceptance; correctness holds for any q"。greedy(top_k=1)行改写为 argmax 提案 |
| **llama.cpp** (`examples/speculative`) | 开 | 完整 Leviathan：r ≤ p_tgt/p_dft；拒绝时**显式构造 (p_tgt − p_dft)+ 归一化**再采样 | 精确（n_seq_dft=1 时；多序列树退化走匹配逻辑） | draft 用请求同一套 sampling params 采样 |
| **oMLX** (mlx-vlm 系 MTP) | 开 | **sampler-match**：每 verify 位置在重建的 history 下 process-then-sample，draft==fresh sample 才接受；`MTPProcessingSampler` 为 penalties/stateful filter 做逐位置快照回滚 | 精确（边际分布=target 采样），但接受率次优 | drafter 侧 argmax（eligible drafter 切 greedy argmax proposals） |
| **exllamav3** (`generator.py`) | 开 | **sampler-match**："consume additional logits only while the sampled target token matches the draft token"。无 penalties/过滤器时可 batched 预采样+host walk；有则串行 loop | 精确 | **draft 恒 greedy argmax**（confidence head 在线校准截断链长） |
| **mlxcel**（验收文档最完整的范本） | 开 | 分路径显式立法：prompt-lookup 与 full-model drafter 走 sampler-match（且证明对 one-hot/deterministic 提案 sampler-match 已达接受率上界=p(d)）；**MTP/DFlash round loop 走 argmax-against-argmax，文档明确标注 temp>0 下有偏（serve 的是 target greedy 流）**；DSpark 类 drafter 遇到 temp>0 请求**直接拒绝服务、退回 classic decode** | 逐路径声明，biased 路径不打 lossless 旗号 | 按 drafter 契约：训练目标 greedy 的 drafter 就拒绝非贪心请求 |
| **nanoattention** | **不开** | greedy-only：proposal 必须等于 target exact greedy token，mismatch 即弃 | greedy 下精确到 bit（有 Lean 证明骨架） | 不提供非贪心投机——保守立法 |

**对照结论**：生产世界分两派——"上完整 rejection sampling"（GPU 系，q 行在 device 上免费）和"sampler-match/拒绝服务"（Apple/CPU 系，不想付 q 的代价或不想碰近似）。**没有一家主流引擎在生产默认路径上用"accept=p(draft) 无 q 修正"或 typical acceptance 这类有偏近似跑非贪心**；Medusa 式 typical acceptance 只存在于论文/研究代码，Cactus 论文明确指出 TAS 扭曲 verifier 输出分布（定性结论，无语义级量化——这正是文献空白，见 §5）。

---

## 四、sharpness/温度联合校准（CE-rate 一手数值）

- **决定性证据**：T=1.5，Llama-3.2-1B drafter，vLLM：greedy draft 比自回归**慢**，sampled draft **1.94x**。同 drafter 同 3-token 预算，唯一变量是 draft 怎么选 token。T 0.6–0.9 没有直接数字，但机制单调：温度越高，p 越平，one-hot 提案的接受率 p(d) 越低——**先在 0.6/0.75/0.9 三点实测我们的 per-depth 接受率再决定投入**。
- **sharpness 不是"draft 温度=target 温度"**：CE-rate 证明 sampled chain 的最优 sharpness 是让 q 匹配 target next-token 概率的**中位数**（tree 是均值），最优 β（q^β 幂 sharpening）在 8-token chain 上比 256-node tree 更尖。SGLang 的 T_draft=T_request 是简单缺省，不是最优。
- **锐化是免训练推理时旋钮**：q^β 幂变换+归一。13 个 drafter 三家族实测，10 条校准响应即可定 β，held-out 上砍 tree target calls 10–14%；按大预算校好的 β 用到小预算只多花 <1–7%——**校准一次即可，不用逐请求**。
- **top-8 dump 估计 sharpness 的误差**：per-token q 行若只用 top-8 归一化近似，误差被 tail mass ε = 1−Σ_top8 q 界定（对接受率标量 q(xi)：xi 在 top-8 内时误差 ≤ ε/(1−ε) 相对量级；xi 掉出 top-8 时 q̂=0 完全失真）。sharp drafter（DSpark greedy-ish）top-8 覆盖率高、ε 小，在线估计可用；**但这只影响校准/自适应逻辑，不影响正确性**——正确性只要求 accept 测试的标量 q(xi) 和残余用的行级 q 是真实值。两者都来自 draft 侧采样那一步的 dense softmax，不是事后从 top-8 dump 重建的。

---

## 五、偏差量化证据（精确 vs 近似）

| 方案 | 输出分布 | 偏差量级 |
|---|---|---|
| 完整 Leviathan（真 q 标量+真 q 行残余） | 精确=target 采样分布（joint 级） | 0（数学恒等） |
| sampler-match（draft==fresh sample 才接受，拒绝即 emit 该 fresh sample） | 精确（每位置边际=p） | 0；代价是接受率 Σp·q ≤ 1−TV，q=p 时退化为 Σp² 纯度 |
| greedy draft + 现 verify（accept=p(d)，残余=p 删 d） | 精确（q one-hot 的 Leviathan 特例） | 0；代价是高温接受率低至负收益 |
| **采样 draft + 现 verify（accept=p(d)，无 q）** | **有偏**：draft 能覆盖的 token 被系统性超采 | 逐位置 TV 偏差上界 ≈ TV(p,q) 量级——正是 rejection sampling 消掉的那一项。温度越低 q 越尖偏差越大（q 把质量集中在少数 token，这些 token 接受率 p(d) 远高于"公平"值 1−TV 分配）。**无文献给出语义 benchmark 级量化——这是真实空白，我们的验收协议要自己量** |
| 采样 draft + top-8 近似残余（q 在行内精确、行外=0） | 有界偏差：残余分布逐点误差 ≤ draft tail mass ε | ε 小（尖 draft）时实践接近精确，但 draft/p 错位大时 ε 可达 10%+，不可控 |
| argmax-against-argmax（Medusa/exllamav3-MTP/mlxcel-DFlash 式，temp>0 也用 argmax 接受） | serve 的是 **target greedy 流**，根本不是一个采样分布 | 偏差=温度本身：输出多样性归零、重复率上升。mlxcel 明确标注"not lossless"；temp>0 下这不是近似而是另一个解码算法 |
| typical acceptance（Medusa TAS：entropy/概率阈值接受） | 有偏：按 target 置信度不对称接受 | Cactus 论文(ICLR 2025)明确指出 TAS 扭曲 verifier 输出分布；无公认量化数字 |

---

## 六、质量验收协议建议（可直接进 run 系）

目标定义：**"非贪心下质量不降"= 在固定采样参数下，spec-on 输出分布与 spec-off 逐 token baseline 分布一致**。可操作化为三层：

1. **分布保真测试（决定性，便宜，先做）**——照抄 vLLM `test_rejection_sampler` 的方法论：
   固定 seed、固定若干代表性 prompt 的 verify logits 场景，用 Monte Carlo（10k–100k 样本）估计 spec verify 的输出 token 直方图，断言它到 p 的 L1/L2 距离随样本量收敛、且显著小于到任意参照分布（uniform/异温度分布）的距离。vLLM 的断言形式：样本量 10→100k 时，对 target 距离改善倍数 ≥20x 且远超对参照的改善。我们能做得更强：host 侧 verify 是纯 CPU double 运算，可以**枚举**小词表情形的精确输出分布做零统计噪声比对。
2. **端到端种子复现/等价测试**：greedy 请求 byte-identical（现有 probe 文化延续）；非贪心请求不做逐 token 等价（RNG 消耗路径不同是合法差异），改做**配对统计测试**——同 seed 池跑 spec-on/off 各 N 条，逐位置 token-agreement、bigram 分布卡方、repetition-loop 触发率无显著差异。
3. **benchmark delta（防"分布对但实现错"的集成回归）**：固定温度 0.6/0.9 跑现有 bench 套（HumanEval 系 + 内部质量集），spec-on vs spec-off pass 率差在噪声带内。注意这是弱证据（benchmark 对温度本来就鲁棒），只作 integration canary，不作精确性证据。

另有义务性测量（与正确性无关但与"值不值得开"直接相关）：per-depth 接受率直方图、E2E tok/s，T ∈ {0.6, 0.75, 0.9} × {greedy draft, sampled β 扫描} 网格——30 分钟级实验，决定整个方向的天花板。

---

## 七、实现路线判决树

```
Q0  temp>0 请求带 rep/freq/pres penalties？
      是 → 本 round 不开投机（维持现状的排除规则；未来若要支持，
           走 exllamav3 串行 walk + processor 快照，单独立项）
      否 → 继续

Q1  drafter 能输出 dense logits（或至少 accept 标量 q(xi) + 行级 q）吗？
    DSpark 系：采样步本来就有 dense logits/Gumbel，加 readback 即可
      能 → 【首选】完整 Leviathan：
           accept 测试 u·q_i(d_i) < p_i(d_i)（标量，顺手 readback）；
           残余 (p_eff − q)+ 采样（q 行 UMA readback ~512KB/微秒级，
           相对 verify 的 GB 级字节流可忽略）；
           精确 + 接受率上界。SDK 注释里"有偏"的 verify 替换掉。
           draft 采样温度/power-β 用 10-20 条校准响应扫出来（CE-rate 协议）
      不能（q 行 readback 成本实证不可接受，或 drafter 只有 top-k dump）→ Q2

Q2  top-8 覆盖率高吗（ε tail < ~1%）？
      高 → 【可接受折中】近似残余：行内用真 q，行外 q=0，残余在 p_eff
           support 内归一。逐位置偏差 ≤ ε。必须在验收协议第 1 层
           用 Monte Carlo 实测偏差并写入 run 报告——这是有条件采用，
           不是 lossless
      低/未知 → Q3

Q3  【零数学风险 fallback】sampler-match：
    verify 每位置从 p_eff 新鲜采样 x（复用 sample_logits 全部逻辑），
    x == d_i 接受、否则 commit x 结束。
    精确、不需要任何 q。但注意：对强 drafter 接受率显著低于
    Leviathan（q≈p 时 Σp² vs 1−TV），T 0.6-0.9 尖分布下可能
    连 greedy draft 都不如——只作为 q 通道打通前的过渡

任何情况下都不要把 greedy draft 的 accept=p(d) 用在采样 draft 上
（现有 verify 直接拿来配采样 draft = 有偏，超采 draft 覆盖的 token）
```

**推荐落地顺序**：
1. 先跑接受率测量（greedy draft × T∈{0.6,0.75,0.9}），若 greedy 接受率已塌（CE-rate 预言的方向），"开非贪心"的唯一价值路径就是采样 draft——直接决定 Q1 必须做。
2. DSpark draft 采样 + q 标量/q 行 readback（draft 侧改动，host verify 换精确 Leviathan）。
3. 验收三层协议进 run 系；β-sharpness 校准作为独立后续旋钮（CE-rate：10 条响应定 β）。
4. penalties 请求保持排除；copy-proposal（one-hot q）天然兼容完整 Leviathan——accept=p(d)，残余=p 删 d，即现有代码路径，零改动保留。

---

## 附：对 ink_serve.h 现状的精确勘误

`verify_draft_logits`（286-340 行）注释自称"accepts with probability p(draft_tok)…marginal 100% mathematically identical"——**该声明仅当 draft 为 one-hot（greedy 链/copy-proposal）时成立**。当前所有调用方确实只喂 one-hot 提案（greedy 门控 2269/2816 行），所以**线上现状是精确的，注释的数学断言放错了条件**。一旦门控打开、采样 draft 进来而 verify 不改，偏差立刻产生。修正顺序：先在 verify 里加 q 通道，再开门控，两步不可颠倒。

---

## 八、增补（2026-12-07 实现后）:D-cut 与 sampled 链的交互设计决策

**问题**:D-cut 的 per-step 置信度来自 argmax 链的 top1−top2 margin（`dcut_c_from_margin` 拟合在 greedy 链分布上）。sampled 链当前不写 margins，全零 margin 会被 `sigmoid((0−13)/8.5)≈0.18` 系统性误读为低置信，D-cut 会把深度压到 1——不是崩溃，但会静默吞掉 sampled-spec 的全部收益。在解决前，两者生产组合禁止。

**候选方案评估**:

1. **沿用 margin 语义（在 sampled 扫描里同时算 top1−top2）**——成本低（qsum 已算 softmax 统计，top2 扫描部分可复用 argmax2 内核），但 margin 拟合的 sigmoid 是在 greedy 链上校准的;采样链的实际草稿是 q 的样本而非 argmax,margin 与真实接受率的映射漂移，必须重新校准，不能沿用 μ=13/S=8.5。
2. **用 q(d_i)（草稿 token 自身的草稿概率）作置信输入**——数学上更贴合采样链：E[accept]=Σ_d min(q(d),p(d))=1−TV(p,q)，链级生存率由分布匹配度决定;在 p≈q 的常态下，q(d) 低的位置正是"样本落进长尾、目标多半不买账"的位置。q(d) 在 verify 前已从 readback 行免费可得,零额外 GPU 成本。但 q(d)→P(accept) 的映射需要实测校准（A/B 网格的 verrow/qrow 联合采集）,不能凭空假设线性或 sigmoid 形状。
3. **互斥 guard（短期默认）**——sampled 开启时 D-cut 强制关闭并 stderr 声明;反过来 D-cut 开启时 sampled 链回退 argmax。这是当前已实现行为（sampled 链不写 margins + memset 零）的更诚实版本，防止"静默压深度"伪组合。

**决策**:采用 3 作为当前边界，采用 2 作为研究方向。校准路径：`tools/sampled_spec_ab.py` 网格跑完后，用采集的 per-position 接受率按 q(d) 分桶拟合，若单调可判别再实现 q(d)-conf 的 D-cut 变体并进预注册。禁止在未校准前把 q(d) 直接插进现有 sigmoid。
