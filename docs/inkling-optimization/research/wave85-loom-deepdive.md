# Wave85 深挖：Loom Attention（arXiv 2611.30634）与 Inkling 嫁接可行性

调研日期：2026-12-07。调研范围：arXiv 一手页面 + 官方仓库 README + 社区扫描。**未跑任何 GPU 任务，未改 engine 代码。**

## 0. 一手核验（反幻觉防火墙）

论文**真实存在**，与任务描述完全吻合：

- 标题：*Rewirable Circuits in Transformers with Loom Attention*
- 作者：Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan（北京邮电大学 + ColorfulClouds/彩云科技）
- arXiv: https://arxiv.org/abs/2611.30634 ，v1 提交 2026-11-23，v2 修订 2026-11-24，科目 cs.LG
- HTML 全文: https://arxiv.org/html/2611.30634
- HF 论文页: https://huggingface.co/papers/2611.30634

**重要更正**：用户 brief 里说"paper says 暂未公开（代码）"——这条**已过时/不成立**。摘要末尾明确写 "Code is available at this https URL"，官方仓库真实存在且内容完整：

- GitHub: https://github.com/Caiyun-AI/LoomFormer —— 含 **JAX/TPU Pallas 训练栈 + PyTorch/HF + Triton 推理核**（README 一手读取确认，main 分支 README 约 8k 字符，含 quickstart）
- 官方开源权重（300B Pile tokens 从头训练）：https://huggingface.co/Caiyun-AI/LoomPythia-2.8B 与对照 https://huggingface.co/Caiyun-AI/mHC-Pythia-2.8B
- HF Radar 显示 LoomPythia-2.8B 上架后下载量约百级/周期、个位数 like——**有关注度但尚无第三方复现/移植**

## 1. 机制精确拆解（全部摘自论文 HTML）

### 1.1 核心主张：control/content 双流拆分

LoomFormer 是**双流架构**：

- **vector stream**（x ∈ R^D，即普通 residual stream）只承担 **control**：决定每个 head 读写矩阵记忆 M 的哪些 slot（wiring）、以及水平注意力 attend 哪些 token；
- **matrix stream**（M ∈ R^{d_k × d}，每 token 一份的矩阵记忆）承担 **content**：所有被注意力实际搬运的内容都从 M 读出（原文："The value is read from M alone"）。

两者通过 attention output 和 FFN write 耦合。原话："the vector stream carries control, i.e., where to attend and how to wire, and the matrix stream carries the content that is moved."

### 1.2 垂直注意力的廉价化路径（§3.1）

朴素版：每个 head 对所有更早 head 的输出做注意力来获得自己的 Q/K/V——代价随深度增长，不可行。

Loom 的解法：仿照 linear attention 把增长的 KV cache 压成定长 state 的思路，**把每 token 沿深度方向的所有 head 输出压缩进定槽矩阵记忆 M ∈ R^{d_k × d}**：

- 写：writer head i 用 key k_i^m ∈ R^{d_k} 把输出 o_i 以外积写入：ΔM = k_i^m ⊗ o_i
- 读：reader head j 用 query q_j^m ∈ R^{d_k} 读 u_j = q_j^m M = Σ_i ⟨q_j^m, k_i^m⟩ o_i —— **读出的是各 writer head 输出的加权混合，权重按 token 动态生成**
- 成本**与深度无关**（只与 d_k 有关）。代价：活跃 writer 数超过 d_k 时 slot 共享、writer 互相干扰（与 linear attention 压缩噪声同理）。默认 d_k = 2n（n = head 数），2.8B 规模 d_k = 64。
- wiring matrix C = KQ^T，秩 ≤ d_k；对比 DenseFormer/HC/mHC/AttnRes/MUDDFormer 的 wiring rank 只有 1（MUDDFormer 为 3）。论文 Table 1 的核心论点：**所有层级的残差流机制的 port 是全层 head 共享的，无法区分单个 head**（原文："the ports are shared by all heads of a layer … a head can neither single out a particular earlier head nor be singled out by a later one"）。

### 1.3 完整 per-block 数据流（§3.2 + Eq.5-7）

- **MRead/MWrite port**：动态部分 = RMSNorm(x^r W_2)（方向）⊙ sigmoid 标量门（幅度），再与被门控的 static query/key 求和。**方向选 slot、门控定幅度**——这个设计对嫁接极其重要（见 §3）。
- **MShift**：z[t] = σ(x W_g^S)，M~ = MNorm(z⊙M[t-1] + (1-z)⊙M[t])——不经水平注意力即可访问上一 token 的记忆（相邻 token 路由）。
- **LoomMHA**：每 head 用 4 个独立 MRead 读出 q̃,k̃,v,o^m（output bypass）；q,k = RoPE(xW^{Q,K}) ∥ (q̃,k̃)——Q/K 是 vector-stream 部分（d/4 维、带 RoPE 管 token 路由）与 memory-read 部分的**拼接**；v 完全来自 M；水平注意力用**排除当前 token 的严格因果掩码**，当前 token 内容经 bypass o^m 进入输出。
- **MNorm** 是对 vec(M) 的 RMSNorm。

### 1.4 关键数字（一手摘录）

| 主张 | 数字 | 出处 |
|---|---|---|
| 额外前向 FLOPs | **2.0–3.7%**（Medium 3.70 / Large 3.13 / XL 2.77；2.8B 规模 +1.95%） | Table 3 / README |
| compute parity | scaling law 插值：相当 Transformer++ **3.19–3.25× compute**（Large 净 3.10×）；对 HC/mHC/AttnRes/MUDDFormer 为 **1.73–2.76×** | §5.1 |
| 300B 训练 | LoomPythia-2.8B 0-shot 59.9 = Pythia-12B 59.9；5-shot 61.6 > 12B 的 60.8；Pile ppl 6.02 ≈ 12B 6.01；FLAN ppl 6.94 < 12B 7.26 | §5.2 / README 表 |
| vs mHC 增益 | +3.6/+4.3（0/5-shot），是 mHC（+2.5/+2.6）的 **1.6×** | §5.2 |
| 实测吞吐 | 训练 89–92%、prefill/decode 84–92%（TPU v5p Pallas / A800 Triton+CUDA graph）；超出 FLOPs 的损耗来自 M 的 HBM I/O 与低算强 | §5.4 / Table 3 |
| attention sink 缓解 | 17–32 层 non-sink head 占比：Pythia 22.9%、mHC 17.7%、**Loom 74.4%**（3.3×/4.2×）；论文归因于 per-token rewiring 解放深部 head，解释 5-shot/FLAN 增益 | §5.3 Fig.6(c) |
| 动态 wiring 秩 | Loom 动态有效秩深层升至 41.0（均值 26.4），71.0% 动态 wiring 能量在 rank-1 之外；Transformer/mHC ≤ 1，MUDDFormer ≤ 3 | §5.3 Fig.6(a) |

FLOPs 与吞吐的正确解读：2–3.7% 是**解析 FLOPs**；实际墙钟损耗 8–16%（decode 最低 84.6%）。在内存带宽瓶颈的 decode 场景（正是 Inkling 的主战场），M 的读写 I/O 是主要成本——论文自己承认，也直接预示了在 Apple Silicon unified memory 上的开销形态。

### 1.5 top-k / sparse：论文没有做过

全文检索 "top-k/topk" **零命中**；"sparse" 仅出现于（a）wiring 理论中 dense/sparse virtual-weight 布局讨论，（b）结论中一句 "combining loom attention with linear or sparse attention **along the sequence** is a natural direction"——指序列维稀疏注意力，**不是 head 选择维的 topN**。即：用户关心的 "topN sparse head selection（DSA-style）" 在原文**不存在**，属于必须自证的改造点。Loom 原版的稀疏性是隐式的：d_k 个 slot 的线性注意力压缩 + RMSNorm 方向竞争 + 门控幅度，而非显式 topN。

## 2. 社区与复现状态（2026-12-07 扫描）

- 无任何第三方复现、无 looped-model 移植、无 LoRA 嫁接尝试；无 "DeepSeek-V4.1-Flash loop 适配"——该说法检索零命中，疑为幻觉/传闻，**按不存在处理**。
- 出现处均为论文聚合页（opentrain、mlsanity、scirate、HF daily papers），引用数 0。
- LoopTitan 文档（datamllab.github.io/LoopTitan）提到 "LOOM×attention paths passed 512 updates of two-GPU FSDP"——**唯一一个 looped-transformer 语境下的 Loom 工程痕迹**，值得 follow-up；但它是 recipe 集合站、证据等级弱，不足以作为可行性依据。
- HF Radar 旁证：同期已出现 `Qwen3-1.7B-Looped-K4L2` 这类社区 looped 改造权重——looped 改造生态活跃，但尚未与 Loom 交汇。
- 结论：**嫁接 = 无人走过、也无人证伪的路**。先走的风险与收益并存。

## 3. 映射到 Inkling：与 Block-AttnRes 正交，不冗余

### 3.1 机制的精确差异（整个判断的核心）

Inkling 已有的两套垂直机制（已在 strata-fork 源码核实：`ink_manifest.h`/`ink_gguf_loader.h` 的 `n_layers_per_attn_res_block`（默认 6）、`attn_res.attn_queries.{ip}`/`mlp_queries`，以及 core 层 `controllers.{attn,k,v,mlp}.{down,forget,gain}` 低秩 tanh 门，见 `inkling2_loop.cpp` / `ink_kernels.cuh` / `ink_metal_mpp.metal`）：

| 维度 | Inkling Block-AttnRes + controllers | Loom attention |
|---|---|---|
| 混合对象 | **整层 hidden 向量**（block 粒度；head 已求和混合后的 x） | **单个 head 输出**（head 粒度，未混合） |
| 读取权重 | 学到的 **static query**（训练后固定，推理不随 token 变） | **per-token 动态生成** port（RMSNorm 方向 + sigmoid 门） |
| 影响内容 | attn/mlp 的**输入侧残差混合**；controllers 只对 msg 做 forget/gain 幅度门控 | 直接构造 reader head 的 **Q/K/V 内容本身**——v 完全来自 M |
| wiring 秩 | 层级 port → rank 1（论文 Table 1 分类） | rank ≤ d_k = 2n（默认 64） |

一句话：**Block-AttnRes 回答"这一层从哪些深度层向量取多少"，Loom 回答"这个 head 的 Q/K/V 由之前哪些具体 head 的输出构成"**。Inkling 的 controllers.{gain,forget} 属于 node gating——正是论文 §2 证明表达受限的那一类（需要 N(w,r−1) 个 head per reader 才能避免电路干扰，所以 Transformer 用 attention sink 把不用的 head 整体关掉）。Loom 的增益恰恰来自打破 node gating。因此**不是冗余，是正交补集**：深度轴粗粒度静态混合 + 幅度门 vs. head 轴细粒度动态内容路由。Inkling 已有前者，恰好旁证基座"渴"垂直路由；但也意味着增量收益可能小于从纯 Transformer 出发的论文基线。

### 3.2 loop 特有的事实（论文完全没覆盖）

Inkling core 6–18 层 ×3 pass 权重共享，但 Loom 的 M 是 **activation 不是 weight**——每 pass 的 head 输出天然不同（hidden state 在演化），跨 pass 垂直路由**不需任何额外机制就成立**，反而与 loop 结构相得益彰：pass2/3 的 head 可读 pass1 同层或更深位置的 head 输出，形成跨迭代信息捷径——直觉上这正是 looped model 最缺的（pass 间目前只靠 hidden state 与 controllers 门沟通）。风险：训练好的 base 从未见过这种 wiring，**学习它与利用它必须在同一训练内完成**。

### 3.3 工程现实（决定实验形态）

LoomFormer 完整形态（value 完全移入 M、双流解耦、MShift、严格因果+bypass）是从头预训练架构，**无法嫁接**——改动 base 的内容通路后，45M tokens 远不够重建质量（论文最小证据也是 Chinchilla 规模从头训练）。可嫁接的是**增量形式**：

- 保留 Inkling 现有 attn 计算完全不动；给每个 core 层每个 head 增加一路**垂直混合增量** Δv_i = Σ_{j∈TopN(i)} α_ij · h_j（h_j = 更早 head 的 pre-WO 输出，可压缩到 rank 64），经 zero-init 门加到 head output。zero-init 保证 t=0 与 base 逐位一致——训练从无损起点爬坡，是 LoRA 系嫁接的标准保险。
- M 按 pass×layer×head 索引。12 层 × 24 head = 288 writer/pass；关键简化：**Inkling 水平注意力照原样走 K/V cache，垂直 M 只在层内/跨 pass 瞬时存活、无需跨 token 持久化**（裁掉 MShift）——decode 时 M 不进 cache，工程量大减。
- FLOPs 粗估（topN=8，rank 64，D=2304）：port 生成 ~12×24×2304×64×2 ≈ 85 MFLOP/token/pass（若全层共享 scorer 可降 24×）；打分+混合 ~1 MFLOP；总量与 Inkling dense 通路 ~数 GFLOP/token 相比 **≈ 1–2%**——与论文同量级。
- Metal 侧：垂直混合是纯 GEMV+gather，无新算子类型；难点在调度（head 输出要在 WO 之前截获、跨 pass 驻留）与 verify window 重放一致性——speculative verify 里 M 必须可重算/快照，与 LoopCD/DFlash2 的 verify 路径存在真实冲突面，移植前要过 `ink_prefix_mock` 式语义审查。

### 3.4 topN 稀疏化预判

把 d_k slot 归一化线性注意力换成显式 topN（head 级 gather）的双重动机：与 DSA 稀疏方向同构；decode 时 gather 4–8 个 head 比全 slot 收缩更省带宽。风险同样直接：论文机制依赖 soft mixture 的可微 dense 路径，topN hard selection 需要 straight-through/温度软化，论文零证据。**这正是实验要回答的问题本身。**

## 4. 判定：**ADAPT**（小规模预注册实验，带明确 kill criteria）

不是 ADOPT：论文证据全部来自从头预训练，对"已训练 looped MoE + 45M tokens LoRA 预算"零证据；完整架构不可嫁接。不是 MONITOR：社区两周无动静，等别人不如自己花小钱证伪；Inkling 已有 Block-AttnRes/controllers 说明基座对垂直路由有需求，战略匹配。不是 REJECT：机制与现有结构正交、成本可估、zero-init 使下行风险可控。

### 预注册实验：InkLoom-TopN（45M token 预算，CED-LoRA 成本锚点）

**改动**（训练框架内，不动 engine）：
1. 冻结全部 base 权重（含 attn_res queries 与 controllers）——现有垂直机制同时充当对照。
2. 新增（仅 12 个 core 层；pass 共享权重、activation 各自独立）：
   - per-head write key + read scorer：x 经低秩投影（2304→64）+RMSNorm+sigmoid 门，对当前 pass 内更早 writer 及之前所有 pass 的 writer keys 打分；
   - topN ∈ {4, 8} hard selection，训练用 soft-topk 温度近似、推理 hard gather；
   - 混合增量 Δv_i 经 **zero-init 标量门**加到 head output（WO 之前）。
3. 参数规模：per-head scorer ~155k ×24 head×12 层 ≈ **45M 参数**——超预算；改**全层共享 scorer + per-head bias** 可压到 ~4M，优先采用后者。

**训练**：next-token loss，45M tokens（CED-LoRA 同配方数据分布），lr 1e-4 cosine。

**对照与消融**（预注册，缺一不可）：
- A: frozen base + zero-init 0 步 sanity（必须与 base 逐位一致）
- B: dense-soft（d_k slot 原版风格）vs C: topN-4 vs D: topN-8 —— 直接回答用户的 DSA 问题
- E: 无 static-query 偏置消融（检验动态 port 是否真在学习）

**验收门**（GSM8K 主指标；已知参照：base 79.3%、leg1 unbound-experts 90.7%）：
- 通过：GSM8K ≥ base+1.0pt 且 MATH500 降幅 ≤0.5pt，且训练框架内 decode 墙钟开销 ≤+15%
- **Kill criteria**（任一命中即停）：
  1. 20M tokens 检查点零增益（<+0.3pt）→ 机制在此预算不可学，停；
  2. zero-init 门在 5M tokens 内无显著开放（mean|g|<0.01）→ base 无垂直路由需求信号，停；
  3. topN-8 比 dense-soft 差 >1.0pt → DSA 化路径证伪；若 dense 版达标则降级 MONITOR（dense 版 decode 成本不可接受）；
  4. verify-window 重放一致性无法保证（移植审查失败）→ 停留研究结论，不进 engine。

**后续路径**：过验收门才考虑 Metal 移植（增量小、算子简单，但 verify 快照语义是主要工程风险，独立于训练收益另行评估）。

## 5. 引用汇总

- arXiv abstract: https://arxiv.org/abs/2611.30634
- arXiv HTML 全文: https://arxiv.org/html/2611.30634
- 官方代码: https://github.com/Caiyun-AI/LoomFormer
- 官方权重: https://huggingface.co/Caiyun-AI/LoomPythia-2.8B , https://huggingface.co/Caiyun-AI/mHC-Pythia-2.8B
- HF 论文页: https://huggingface.co/papers/2611.30634
- LoopTitan recipes（loop 语境唯一工程痕迹，证据弱）: https://datamllab.github.io/LoopTitan/docs/recipes/
- 本仓库机制核实: `engine/src/inkling2/inkling2_loop.cpp`（tanh gain/forget 门）、`ink_gguf_loader.h`（attn_res queries / block_size=6）、`ink_kernels.cuh`、`ink_metal_mpp.metal`、`docs/inkling-optimization/research/wave73-dsa-recipe-deepdive.md`（DSA 参照）
