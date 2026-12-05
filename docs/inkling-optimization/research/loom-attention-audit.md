# Loom Attention 审计报告 —— arXiv 2611.30634

> 审计日期:2026-12-05。审计对象:《Rewirable Circuits in Transformers with Loom Attention》(Da Xiao 等,北京邮电大学 + 彩云科技)。审计方式:arXiv HTML 全文逐节阅读 + LoomFormer 公开代码选择性检查(jax/pytorch 两套实现 + fast_inference fused kernel)。未运行任何权重进程,未改动生产代码。
>
> **重要情报更正**:用户侧情报称"代码未公开"不成立。论文代码已开源:`https://github.com/Caiyun-AI/LoomFormer`,并且 HuggingFace 上有训练好的 `Caiyun-AI/LoomPythia-2.8B` 权重。这对可行性判断是实质性利好——但对"后训练嫁接"判决没有改变。

---

## 一、判决摘要(先看这个)

**用户假设"小规模训练就能提升性能":有条件成立,但条件苛刻,且与用户预期的方向相反。**

- 论文证明的全部增益(训练算力效率 ~3×,推理侧等效 Pythia-12B)都来自**从零预训练**。全文 + 代码审计中**不存在任何 finetune / adapter / retrofit / 继续训练实验**——这是零命中,不是漏读。
- Loom 的重布线能力**无法作为模块嫁接到已有 checkpoint 的 attention 上**。忠实的 LoomMHA 需要端口投影、矩阵记忆 M 状态、FFN_M 写通道、"V 完全来自 M"、bypass 语义这五件事,Inkling-2-Mini 的 attention 里一个都没有对应物。
- 唯一现实的"小规模适配训练"路径是**保留原 attention 不动,在旁路挂一个 zero-init 的矩阵记忆/端口 sidecar**,让原模型行为在初始化时保持(近似不变),再小规模继续训练。论文没有验证过这种用法——零初始化门是**预训练平滑启动**手段,不是 retrofit 证据。这个用法是我们自己的外推,风险自负。
- 对 looped transformer(我们 fixed-3-pass 架构)论文**完全没有覆盖**。矩阵记忆 M 是跨深度累积的第二残差流,在层共享权重被跑 3 遍的架构里,M 的语义(共享?每 pass 重置?按 pass 条件化?)是论文没有回答的新问题,是这条路线最大的未验证风险。
- 推理成本:论文自承 fused kernel 下 decode 吞吐仍只有 baseline 的 84.6–92.3%,瓶颈是 M 的 HBM I/O + 低算术强度 + Q/K 头宽 ≠ V 头宽导致 cuDNN SDPA 失效。对我们 Metal batch-1 DRAM-bound decode,**M 是额外显存流量**,方向上是减速而非加速——除非 sidecar 设计得极小。

---

## 二、判决问题逐条

### a. 重布线机制的数学形式

LoomFormer 是**双流架构**:向量流 `x`(控制流,每 token 一个向量)+ 矩阵记忆流 `M ∈ R^{d_k × d}`(内容流,每 token 一个矩阵,跨深度累积,充当第二残差流)。默认 `d_k = 2n`(n = hidden dim),即每 token 的 M 状态约为 2×D 的矩阵,论文报告 memory capacity 在 d_k=16 时已胜过 DHC(4D state)和 MUDDFormer(~9D state),d_k=2n 处收益到拐点。

**端口生成(控制流→路由)**:每个 token、每个"端口"独立生成路由向量。Eq.4 给出两类端口——向量流端口 `u_j = x W^s_j`、残差写回 `Δx = o_i W^O_i`(纯向量运算);矩阵流端口 `u_j = q^m_j M`(读)、`ΔM = k^m_i ⊗ o_i`(写,外积形式)。即"布线"由每个 token 动态生成的端口向量决定,而不是固定的连接模式。

**MRead/MWrite(Eq.5–7)**:M 的读写是每 token 动态的。读路径:`x^r = GELU(x W_1^R)`(低秩,D_r = n² 量级压缩)→ `W_2^R` → RMSNorm → sigmoid 动态门,与一条静态门控分支 `q̄` 求和后做**单次**矩阵读取。MShift 按 slot 生成门 `z_[t] = σ(x W_g^S)`,把前一 token 的 M 按比例混入当前 token 的 M(注意:不是全量复制,是门控混合),MNorm 做 RMS 归一化。

**LoomMHA(Eq.8,核心)**:每个 head 从 M 读出 **4 个向量** `{q̃, k̃, v, o^m}`(分属 read/write 端口);Q/K 拼接为 `RoPE(x W^{Q,K}) ‖ (q̃, k̃)`——即注意力的 QK 一半来自向量流、一半来自矩阵记忆读出;**V 完全来自 M,不来自 x**;注意力 mask 严格因果且**排除当前 token 自身**(自身内容经 bypass 向量 `o^m_i` 直通,不经过注意力);所有 head 的输出经 Norm 后 **MWrite 回 M**。

**写通道唯一性(Eq.9)**:向量流内容进入 M 只有一条路——FFN_M(一个专用 FFN)。Eq.10 规定 embedding 处做一次初始 write。这意味着 M 的内容完全由"哪些 token 的 FFN_M 写了什么、被哪些 head 读走"决定。

**关键理论结果(Proposition 3.1)**:固定端口时模型退化为带 node-gating 的标准 Transformer `Tfm_(K,Q)`;端口按 token 生成时才出现可重布线,且重布线的 wiring rank ≤ min(d_k, 3n)(论文实测 effective rank 均值 26.4,深层升至 41.0)。**重布线性来自 per-token 端口生成,不是矩阵记忆本身**——这是理解整个机制的钥匙。

**推理时粒度:每 token 动态**。端口、门、MShift 全部是 per-token、per-head 计算,没有序列级静态布线。

**初始化**(代码 `modeling_loomformer.py::_init_weights` 复核):所有门控投影 `W_sg`、`W_rg_*`、`W_rg_bar_*` **零初始化**,bias 设为对应初始门值(dynamic read 0.05 / static read 0.9 / write 0.1 / MShift 0.5);`q̃,k̃,o^m` 端口从 `q̄=0` 起步。注释明示这是预训练平滑启动设计。

### b. "3× 计算量性能"的口径

公平性需要拆开看,论文的 claim 是**训练算力效率**,不是推理速度:

- 主实验(scaling law):Medium 432M / Large 778M / XL 1.4B,LoomFormer vs Transformer++(RoPE+SwiGLU+RMSNorm 强骨架)及 mHC/AttnRes/DHC/MUDDFormer,seq 4096,Pile 数据,Chinchilla token 预算。结论:LoomFormer 用 **3.19–3.25× 训练算力**追平 Transformer++(Large 扣除自身 +3.1% FLOP 开销后净 3.10×);对其他 looped/hyper-connection 基线优势为 1.73–2.76×。XL 规模 loss 从 2.101 降到 1.979(ΔL=0.122,是 MUDDFormer ΔL=0.068 的 1.8 倍),代价仅 +2.8% FLOPs。
- 300B token 验证:LoomPythia-2.8B vs Pythia 2.8B/6.9B/12B。0-shot 平均 59.9 = Pythia-12B 水平;5-shot 61.6 **超过** Pythia-12B 的 60.8;Pile ppl 6.02 ≈ 12B 的 6.01。即 2.8B Loom ≈ 12B Pythia 的下游表现,但相对 mHC 的增益是其 1.6 倍。
- **口径判定**:iso-parameter、iso-token、比的是**达到同等 loss 所需训练算力**。同 token 同参数下 Loom 每步 FLOPs 高 2–4%(Table 3:+3.70/3.13/2.77/1.95% @ Medium/Large/XL/2.8B)。**这是训练效率 claim,不是"同算力下推理更快"**。用户情报里"2–3.7% 额外 FLOPs 达到 3× 计算量传统 Transformer 性能"的表述方向正确,但容易被误读为推理加速——不是。

### c. 能否后训练适配到已有 checkpoint —— 判决:**不成立**

证据是干净的负面结果:

1. **全文 + 代码零 finetune/adapter/retrofit 实验**。grep `finetun|adapter|retrofit|continued train|post-train` 对全文零命中(仅 grad checkpoint、save/load)。所有数字来自从零预训练。
2. 零初始化门不是 retrofit 证据。它的作用是让**预训练初期** M 读写近乎关闭、模型先学会标准 attention,再逐步打开重布线——这是课程式启动,依赖后续大量训练 token 去长出端口(`q̄=0` 的 port 从零长出,cross-token cosine 0.33–0.46)。拿一个训好的 checkpoint 硬接,等于跳过这个生长过程直接进入"端口已存在"的状态,但端口值从哪来?没有训练就没有端口。
3. **忠实 LoomMHA 无法嫁接**。它要求:每 head 4 个端口投影、M 状态(每 token d_k×d 矩阵,跨层累积)、FFN_M 写通道、V 完全来自 M 的注意力语义、bypass `o^m` 直通、严格排除当前 token 的因果 mask。Inkling-2-Mini 的 attention(V 来自 x 投影、标准 SDPA 语义、无 M 状态、无 FFN_M)没有任何可复用的对应物。"把 Loom attention 换进来"实际等于重写每一层并重训。
4. 消融还显示增益结构不支持"轻量外挂"想象:Medium 规模下 static q^m+k^m 双流骨架已拿 56.0% 的增益,−dynamic port gates 剩 93.7%,−FFN_M 掉到 80.7%,−o^m bypass 81.8%——**动态端口门和 FFN_M 写通道是承重墙**,不是可以后补的小模块。

### d. 与 looped transformer 的关系

论文模型**不是 looped**——它是 24 层(2.8B 配置)的标准深度堆叠,每层独立权重,M 沿深度方向累积,层与层之间没有权重共享。

对我们 fixed-3-pass looped MoE 的含义是**开放问题,论文零覆盖**:

- M 的设计语义是"跨深度累积的第二残差流"。在 core 层 6–17 跑 3 遍的架构里,M 在 pass 之间怎么处理?共享一份 M(三遍 attention 读写同一矩阵记忆)、每 pass 重置、还是按 pass 条件化?三种选择语义完全不同,论文没有任何一条给出指引。
- 有意思的是消融里 "static k^m + 动态 gate" 保留 95.6–100% 增益(loom.txt L851 附近),即**写端静态化损失很小,读端动态化才是关键**。这对 looped 场景是个潜在好消息:如果写端可以共享/静态化,M 在 pass 间的冲突可能主要来自读端,而读端本来就是 per-token 动态的。
- 反向风险:同一组 attention 权重被 3 个 pass 复用时,Loom 的 per-token 端口生成依赖 x 的当前状态——x 在不同 pass 分布不同,端口自然会不同,理论上 loop 反而给"重布线"提供了更多条件化维度。但这纯属推断,无任何实验支撑。

### e. 推理成本对 Metal batch-1 decode 的影响

- 论文 Table 3 的硬数字(A800 BF16 + Triton fused kernel + torch.compile):训练吞吐 89.2–92.4% of vanilla;推理 prefill 83.8–90.5%、**decode 84.6–92.3% of baseline**。即即使 GPU 上有专门 fused kernel,decode 仍慢 8–15%。
- 论文自承差距来源:M 的 HBM I/O(每 token 每层读写 d_k×d 矩阵)、低算术强度 kernel、Q/K 头宽 ≠ V 头宽导致无法用 cuDNN SDPA。
- 对我们的映射:**batch-1 decode 本来就是 DRAM-bound,每 token 要把全部权重流一遍。M 为每个 token、每层引入额外的矩阵状态读写——在 DRAM-bound 区间,这几乎是纯增加的字节流量**。除非 sidecar 极小(d_k 远小于 2n)且 fused 进现有 Metal kernel,方向上是减速。论文的 fast_inference/(decode_attention.py, kernels_pythia.py)和 training/(triton_ops.py)全部是 CUDA/JAX 路径,**无 Metal 实现**,移植成本未知。
- 一个可能的缓冲:论文显示写端静态化损失小,如果 sidecar 只保留读端动态路由 + 极小 M,流量可控。但这又回到"没有先例"的问题。

---

## 三、对 Inkling-2-Mini 的含义

1. **不要期待"加个小模块微调就白捡 3×"**。论文的 3× 是从零训练的算力效率,不可迁移到已训好的 checkpoint。
2. **唯一可辩护的小规模适配路线**:core 层(6–17)挂 zero-init 矩阵记忆 sidecar,原 attention 作为 residual 保留,继续训练让 sidecar 生长。设计上必须接受:这是论文未验证的新用法;looped pass 的 M 语义要自己定义和实验;Metal decode 延迟要实测。
3. **先做廉价判决实验再谈训练**:用现有 checkpoint 做一次 forward-only 的"注入测试"——sidecar 零初始化时模型输出应与 baseline 逐位/近似一致(验证集成正确性),再用小 token 量(百万级)继续训练看 loss 是否动。这一步不需要论文背书,是纯工程验证。
4. **若实验显示 sidecar 增益 ≈ LoRA 对照**,说明机制增益没有迁移,应放弃此路线;论文消融暗示动态读端是关键,所以对照实验应包含"静态端口 sidecar"臂来分离变量。

---

## 四、最小验证实验设计(仅设计,不实施)

**前提**:成品 checkpoint 不重训;只做 core 层 6–17 的适配;训练 token 量控制在 LoRA 可比区间。

**Arms**(同一份继续训练数据、同一 token 预算):

| Arm | 内容 | 目的 |
|---|---|---|
| A | Baseline checkpoint,不训练 | loss/延迟锚点 |
| B | LoRA on attention+MoE,参数量匹配 sidecar | **关键对照**:如果 C 不显著优于 B,机制无增量 |
| C | Zero-init Loom-style sidecar on layers 6–17,原 attention 保留为 residual | 测试机制增益 |
| C-static | C 的变体:端口门冻结/静态化(借鉴消融:写端静态化损失小) | 分离"动态路由"vs"双流骨架"贡献 |
| D | C 的 loop 变体:M 在 3 个 pass 间共享 vs 每 pass 重置 vs pass 条件化 | 论文未覆盖,必须自测 |

**指标**:held-out loss(主)、per-pass loss 曲线(看 loop 下 M 是否干扰前后 pass)、可训练参数量、额外 FLOPs/token、Metal batch-1 decode tok/s 与 DRAM 流量估算。

**判读**:
- C 显著优于 B(同参数同 token)→ 机制增益迁移成立,值得扩大;
- C ≈ B → 增益来自参数量/训练本身,放弃;
- C init 时输出漂移 ≠ 0 → 集成缺陷,先修 zero-init 保证;
- D 中 shared-M 显著差于 reset → loop 需要 pass 条件化,增加设计复杂度;
- decode 延迟回退 >15% → 在 Metal batch-1 场景拒绝,除非 sidecar 极小化后仍成立。

**成本控制**:sidecar 只挂 12 层中的 core 段;M 的 d_k 先取 n/4 或更小做容量-成本扫描(论文说 d_k=16 已有效,我们的 n 远大于 16,需重新找拐点);训练 token 先 10M 级看趋势再决定是否加量。

---

## 五、未覆盖与风险声明

- **代码审计是选择性的**:读了 `modeling_loomformer.py` 的初始化与结构、确认了 fast_inference/training 的 kernel 文件存在,但没有逐行审计 jax 与 pytorch 两套实现的一致性,也没有跑任何数值验证。
- **Metal 成本是推断不是实测**:论文数字全是 A800 CUDA;Metal 上 M 的读写能否 fuse 进现有 kernel、DRAM 流量增加多少,没有数据。
- **300B 结论外推风险**:LoomPythia-2.8B 的下游结果在 Pile/FLAN 系评测上,与 Inkling 的数据分布、MoE 稀疏性、looped 结构组合后行为未知。
- **sidecar 设计无论文先例**:"保留原 attention + zero-init 矩阵记忆旁路 + 小规模继续训练"是我们基于消融结果的外推,论文没有做过任何形式的 retrofit 或 partial adoption。
- **论文自身局限**:增益数字集中在 ≤1.4B scaling law 和单一 2.8B 验证;长上下文、指令微调后、RLHF 后的行为未覆盖;代码开源但训练细节(recipe、数据配比)披露有限。

---

## 附:来源清单

- 论文全文:arXiv 2611.30634 HTML 版(已存 /tmp/loom.html,提取文本 /tmp/loom.txt)
- 代码:`github.com/Caiyun-AI/LoomFormer`(clone 于 /tmp/loomrepo/),HF `Caiyun-AI/LoomPythia-2.8B`
- 关键代码位置:`pytorch/loomformer/modeling_loomformer.py::_init_weights`(~L349-390)
- 关键论文位置:Eq.4–10(L211-288)、Prop 3.1(L296-298)、scaling law 结果(L334 附近)、Table 3 墙钟(L377-383)、消融(L407-425)、初始化细节(L670)、写端静态化消融(L851)、分析数字(L372-374, L867)
