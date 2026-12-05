# Latent MoE 文献精读与 Inkling-2-Mini 适配判决（2026-12-03）

问题：用户魔改清单列了"做 latentmoe 的适配"。此前 per-expert 低秩 SVD 转换已被判死
（频谱 r90≈195-210/256，flat；量化已到 2-3bit）。本报告弄清 latent MoE 到底是什么、
省的是容量还是带宽、三条路线各自的生死，并给出判决。

标注惯例：〔论文〕=文献原文证据；〔实测〕=本仓库/本机已测数据（SKILL.md）；
〔推断〕=我的推理，误差风险自负。

## 1. 核心判决（TL;DR）

| 路线 | 判决 | 一句话理由 |
|---|---|---|
| (i) 训练侧 latent expert graft | **NO-GO（超预算）** | Inkling expert 参数量 ~20.3B、占全模型 ~77%〔推断，见§3〕，latent 化即换掉全模型 3/4 的权重——这是 pretrain 规模，不是 adapt。 |
| (ii) 免训练转换 | **原判死成立，但有一个可翻案的分支** | 单一共享 base 分解（MoLE/D²-MoE）随专家数扩展性差、且撞 flat 频谱，死。但 **LorExperts 式社区聚类+delta 修正** 在 Qwen3-30B(128E)/Gemma-4 上有正证据，是转换路线唯一还活着的分支——需要一个新的 delta 频谱探针裁决。 |
| (iii) expert 加载/调度优化 | **GO，最高 ROI** | verify 窗口内 distinct expert 仅 33-36%（已测）说明窗口内 dedup 已拿满；**跨 pass（3次循环）expert 复用是未测量的 3x 杠杆**，只需一个 INK_ROUTEDUMP 插桩，是纯引擎侧、零训练成本。 |

最小可行实验（按优先级）：
1. **INK_ROUTEDUMP**：48 次 layer-visit × top-8 ids × 每 token，成本 = 半次引擎会话，离线统计跨 pass 路由相关性。若为真，loop MoE 流量最高砍 3x（每层同 token 三次循环复用同一批 expert 读取）。这是本方向唯一"便宜且可能很大"的实验。
2. **LorExperts 可行性探针**（离线 numpy，~2-4h CPU）：对 6 层 × 128 experts 做功能聚类 → 量 cluster 内 delta（成员 − dominant）的频谱。delta 若在 r≤64/1152 可压，route (ii) 翻案为 GO-lite；flat 则 route (ii) 彻底封死。

## 2. Latent MoE 的精确定义——三个完全不同的东西

"latent MoE"在文献里至少有三个互不相同的机制，混用会直接导致错误判决：

### 2.1 NVIDIA LatentMoE（arXiv 2601.18089，2026-01；Nemotron-3 Super/Ultra 采用）

机制〔论文，原文核实〕：
- 共享下投影 W↓ ∈ R^{ℓ×d} 把 token 从 hidden d 投到 latent ℓ；路由决策仍在原空间 x 上做。
- **每个 expert 是完整的小型 MLP，全部在 ℓ 维空间内**：W_FC1, W_gate ∈ R^{m×ℓ}，W_FC2 ∈ R^{ℓ×m}。中间维 m 不变。
- 聚合后经共享上投影 W↑ ∈ R^{d×ℓ} 回到原空间。
- 两个配置：ℓ-MoE_eff（K 不变，省 α=d/ℓ 倍成本）和 ℓ-MoE_acc（N、K 同乘 α，成本不变换精度）。Nemotron 用的是 acc 配置，d/ℓ 典型约 4x〔论文〕。
- **权重加载（memory bandwidth）成本降 α 倍**——原文明确把 weight loading 列为 memory-cost 收益项。

关键事实：**这是纯 pretraining 架构。原文没有任何 MoE→LatentMoE 转换路径**。latent 空间的 expert MLP 与原空间的 full-dim expert 之间不存在数学映射（原 expert 的输入根本不在 ℓ 维）。Nemotron 论文（arXiv 2512.20856）也只报 accuracy 对比，同样是 pretrain 对比〔论文〕。

### 2.2 华为诺亚 MoLE / MoLAE（arXiv 2503.23100，2025-03）

机制〔论文，原文核实〕：
- 每个 expert 权重 W^i ∈ R^{m×n} 分解为 **W^i ≈ A^i B**：B ∈ R^{m×n} 是**全 expert 共享**的投影，A^i ∈ R^{m×m} 是 expert 特有变换。
- 注意与 NVIDIA 的本质差别：latent 维 = m（中间维本身），不是任意小的 ℓ；压缩靠的是"共享 B 只存一份"+"A^i 可以再低秩"，而不是把 expert 做小。
- **提供了唯一的文献级 MoE→MoLE 转换框架**：两步算法——(1) 先对每 expert 做 rank reduction 增大零空间交集；(2) 对堆叠矩阵 W=[W^1;…;W^N] 做 SVD，Eckart-Young 最优分解出共享 B。
- 定理 1（原文）：精确分解存在 ⟺ 所有 expert 的零空间交集维数 ≥ n−m。原文自己承认"实际 LLM 中很少满足"，靠步骤 1 的 rank reduction 逼近。
- 他们的实证基础是 **Qwen1.5-MoE-A2.7B 的 FFN 有低秩结构**（Appendix A）——这恰是 Inkling 没有的（见 §3.2）。

对 Inkling 的致命点〔推断〕：Inkling m/n = 1152/2304 = 0.5，共享 B 截断到 rank m=n/2 意味着把 n 维输入砍掉一半方向；而 Inkling expert 堆叠矩阵的频谱没有理由比 per-expert 频谱更集中（128 个近正交 expert 堆起来更接近满秩）。且 LorExperts 论文（arXiv 2608.07814）明确指出：**单共享分量分解随 expert 数 N 急剧退化，因为 expert 权重近乎正交**——Inkling 128 experts 正是最坏情形〔论文〕。

### 2.3 专家 delta 分解 / 社区压缩家族（D²-MoE、MoBE、LorExperts、RFID-MoE）

- **D²-MoE**：expert = 共享 base + 低秩 delta。LorExperts 论文证明其随 N 退化（同上）〔论文〕。
- **LorExperts**（arXiv 2608.07814）：按**功能共激活社区**（而非权重相似度）聚类 expert；每 cluster 保留一个全精度 dominant，其余成员表示为对该 dominant 的**低秩修正**；router 不动、全部 expert 保留。Qwen3-30B-A3B（128 experts——与 Inkling 同规模！）与 Gemma-4-26B 上 ~50% 压缩保住下游精度〔论文〕。
- **RFID-MoE**（arXiv 2602.09316）：按路由频率+有效秩分配 rank 预算 + 稀疏投影补偿残差，60% 压缩比下优于 MoBE/D²-MoE〔论文〕。但它本质仍是 per-expert 低秩——与 Inkling flat 频谱直接冲突。

**结论：文献里"latent MoE"没有一种能既免训练又把现成 expert 压缩到 latent 小空间。转换类方法全部依赖 expert 权重（或其 delta）存在可利用的低秩/共享结构——这正是需要用 Inkling 实权重检验、而不是从文献假设的问题。**

## 3. 收益机制：省的是容量还是带宽？省多少？

### 3.1 Inkling 的 expert 字节账（现状）

〔实测，SKILL.md manifest 解析〕sq10.strata：experts section4 = 8.60GB，per-expert body ≈ 3.0MB
（S2/S3 混合量化，2-3 bit/weight）。每个 MoE 层 128 experts × 3.0MB ≈ 384MB。
dn 维度核对：dn 是 [2304, 1152]，gu 是 [1152, 4608]（interleaved gate/up），
即每个 expert 是标准 SwiGLU，hidden 2304 → intermediate 1152〔实测〕。

反推 bf16 参数量：每 expert 3×1152×2304 ≈ 7.96M params × 128 × ~20 MoE 层
≈ 20.3B params——占全模型（~26B）**约 77%**〔推断〕。
这个数字决定了路线 (i) 的死刑：latent 化的收益来自重写这 20.3B 参数。

### 3.2 DRAM-bound decode 下，容量和带宽是同一枚硬币的两面

Inkling 在 M1 Max 32GB UMA 上：9.75GB 权重**全量驻留** DRAM，没有 swap、没有
host→device staging。因此：

- **容量收益**（总权重大小）：对 decode tok/s **零直接收益**。32GB 装得下，
  再小也不会变快。容量只在 batch/parallel 多 slot 或 KV 预算竞争时间接有用。
- **带宽收益**（每 token 读多少字节）：这是唯一杠杆。decode 是 DRAM-bound
  （~2.1-2.8GB/token @ ~145GB/s → 物理上限 52-69 tok/s）〔实测〕。
  expert 流量/token ≈ 8.6GB × (16/128 unique) ≈ **1.07GB，是单 token 最大单项流**〔实测〕。

所以正确的问题不是"latent 化能把 8.6GB 压到多小"，而是
"**latent 化能把每 token 实际读的 expert 字节压到多小**"。两者在 uniform 访问下成正比，
但量化位宽必须对比对齐：sq10 expert 已是 2-3bit，任何"压缩"必须压到**比 2-3bit 还低的
等效字节**才算数。这正是 2026-11-27 算术判死的原文逻辑〔实测，SKILL.md〕：
S2/S3 expert ~3.0MB 已经比 rank-256 fp16 分解（5.3MB）更小——
**量化已经把信息压到了低秩分解以下**。

修正后的精确认知：per-expert SVD 判死有两个**独立**原因，
(1) flat 频谱（r90≈195-210/256，相对 1152 维 ≈ 需要 r>700）——真因；
(2) 量化地板——即使频谱允许，低位宽已吃掉大部分空间。
(1) 对 LorExperts 式 **delta 分解不自动适用**——因为 delta 的频谱是独立问题，没测过。

### 3.3 如果 latent 化真做成了，省多少？（带宽视角，per-visit）

基线：每层每 visit expert 流 ≈ 8 unique experts × 3.0MB ≈ 24MB（单 token）〔推断，由实测数组装〕。

| 方案 | expert bytes/expert | per-visit 流 | 相对基线 |
|---|---|---|---|
| LatentMoE 式 ℓ=288（d/8）训练版 | 3.0MB × (288/2304) ≈ 0.38MB | ~3MB + W↓/W↑ 共享投影（每层一份，~1.3MB fp16，摊销后可忽略） | **~8x 减流** |
| LorExperts 50% | 1.5MB 等效 | ~12MB | 2x |
| 跨 pass 复用（若路由高相关） | 3.0MB 不变 | 3 次循环只读 1 次 → 等效 per-visit ~8MB | **~3x，零质量风险** |

〔推断〕训练版 latent 化的带宽收益最大，但对照 §3.1 的成本（20.3B 参数重训），
收益/成本比被跨 pass 复用碾压：后者引擎侧改动、对输出零影响（相同的权重、相同的路由，
只是省掉重复读取）。

## 4. 三条路线详评

### 路线 (i)：训练侧 latent expert graft —— NO-GO

- 成本本质：latent expert（R^{m×ℓ}）与原 expert（R^{1152×2304}）**无数学映射**，
  无法从现权重初始化〔论文+推断〕。即使按 NVIDIA 的 acc 配置 iso-cost 重训，
  那是在改一个占全模型 77% 参数的子系统——Kaggle 级别 adapt（数小时-数天、
  Muon、小数据）不可能收敛出 20B 参数的替代专家群。〔推断〕
- 旁证：NVIDIA 自己的 LatentMoE 全部收益声明都建立在"from scratch pretraining，
  95B×1T token 设计空间探索"上〔论文〕。没有任何文献做过对现成 checkpoint 的
  latent-expert 嫁接——因为这等价于重训。
- 判决：**NO-GO，超预算**。除非未来决定做 Inkling 量级的 full retrain（那时它确实
  是精度/字节最优架构之一，值得进候选名单）。

### 路线 (ii)：免训练转换 —— 主分支死，delta-社区分支待探针裁决

已死部分（不再复查）：
- per-expert SVD：flat 频谱 r90≈195-210/256〔实测〕。
- 共享 B 单基分解（MoLE/D²-MoE）：128 个近正交 expert 是最坏情形〔论文，LorExperts 对 D²-MoE 的分析〕；且定理 1 的零空间交集条件对 flat-spectrum expert 不成立〔推断〕。
- RFID-MoE 式 per-expert 变秩分配：同样撞 flat 频谱〔推断〕。

活着的分支：**LorExperts 式社区聚类**。逻辑链：
1. 它不依赖单 expert 低秩，而依赖"**专家间功能冗余**"——cluster 内成员 ≈ dominant + 低秩修正。
   flat 频谱不否定这一点：成员之间可以互为高秩但彼此接近。〔推断〕
2. 它在 128-expert 的 Qwen3-30B 上有正证据，~50% 压缩保精度〔论文〕。
3. 注意基线错位：他们的 expert 是 fp16，我们是 2-3bit——50% of 3.0MB = 1.5MB/expert
   意味着等效 1-1.5bit，**质量能否保住完全是开放问题**〔推断〕。
4. 裁决实验便宜：聚类（用 router 共激活统计或权重相似度）→ 量 delta 频谱。
   delta 若在 r≤64 可重构则 GO-lite；flat 则彻底封死。全部离线 numpy，2-4h CPU。

判决：**CONDITIONAL NO-GO**——默认按死处理，探针是唯一翻案途径，优先级低于路线 (iii)。

### 路线 (iii)：expert 加载调度优化 —— GO

先回答用户的具体问题：**verify 窗口内 expert 命中率有多高？**
- 已实测：verify batch distinct expert ratio ≈ **0.333-0.36**（TRACE-B，M=8 窗口）〔实测〕。
  即 8 行 × top-8 = 64 个 (token,expert) 槽位，实际只触碰 ~21-23 个 distinct expert/层。
  随机均匀路由的理论期望是 ~41-43%，实测 33-36% 说明路由有真实的 batch 内集中，
  dedup planner（ink_moe_plan counting-sort）已经把这块吃到手了〔实测〕。
- 独立流并发（多 slot）则退化到 ~64/128，dedup 收益消失——这是 cb-server
  多 slot 经济性差的根源之一〔实测〕。
- **窗口内没有更多可榨的了**：33% 已是下限附近，优化空间在别处。

真正的杠杆：**跨 pass 复用，未测量**。
- Inkling 核心 6-17 层每 token 循环 3 pass。若同 token 三次 pass 路由到相同/相近
  expert 集合，expert 读取可缓存复用，loop MoE 流量最高砍 **3x**〔实测，SKILL.md 列为
  "unverified hypothesis worth testing"〕。
- 现状：**从来没人测过**。tap 数据只覆盖 48 次 visit 中的 4 次，无法离线回答；
  需要引擎插桩 INK_ROUTEDUMP（48×8 ints/token，成本可忽略）〔实测，实现草案已在 SKILL.md〕。
- 若相关性为真：这是本报告所有方向中**唯一零质量风险、零训练成本、收益上限最大的**项。
  若相关性为假：一次性排除，成本半天。

次优项：expert prefetch 对 Inkling **无效**——UMA 全驻留、没有 host-device 边界，
kTransformers/Pre-gated MoE 那类 prefetch 文献全部是 offload 场景的，不适用〔推断〕。
DeepSeek-V3 系的 redundant-experts/负载均衡/node-limited routing 全部是**多机分布式**
推理技术，单设备 DRAM-bound 场景无关〔推断，DeepSeek-V3 技术报告〕。

判决：**GO**。行动 = INK_ROUTEDUMP 插桩 → 跨 pass 相关性统计 → 若为真，
expert 缓存复用进 megakernel/引擎排期。

## 5. 最小可行实验卡

**实验 A（先做）：跨 pass 路由相关性**
- 改动：ink_serve/引擎加 INK_ROUTEDUMP env，每 decode step 写 (visit_layer, pass, top8_ids)。
- 运行：SQ-10 服务跑 ~50 token 混合内容（json/code/散文），无并行负载。
- 分析：对每层计算 pass0/1/2 的 top-8 Jaccard 重合度；同时算 distinct-expert-per-token-across-passes。
- 判读：Jaccard ≥ 0.5 → 缓存复用设计 GO，预期 loop MoE 流量 -40~66%；< 0.2 → 关闭此方向。
- 成本：引擎改动 ~1h + 统计脚本 ~1h，零训练。

**实验 B（后备）：LorExperts delta 探针**
- 数据：hf-orig/hf-bf16 实权重，6 层 × 全 128 experts。
- 步骤：router 共激活聚类（需要实验 A 的 routedump 或合成校准数据）→ cluster 内 delta 谱 → 重构误差 vs rank 曲线。
- 判读：delta r90 ≤ 64/1152 → 转换路线翻案，约 2x expert 减流可争取；否则路线 (ii) 永久关闭。
- 成本：2-4h CPU，纯离线。

**不做清单**：
- 不再做任何 per-expert SVD 变体（含 RFID-MoE 式变秩）。
- 不做共享-B 单基 MoLE 转换。
- 不把训练侧 latent graft 排进 Kaggle 队列（engram/loopgate 之后也不排——成本量级不对）。

## 6. 参考来源

- NVIDIA LatentMoE：arXiv 2601.18089v1（2026-01-26），架构公式与成本表原文核实。
- Nemotron-3：arXiv 2512.20856，LatentMoE 采用确认 + downstream 对比表。
- 华为 MoLE/MoLAE：arXiv 2503.23100v1（2025-03-29），转换框架/定理 1/两步算法原文核实。
- LorExperts：arXiv 2608.07814，社区聚类 + delta 修正 + D²-MoE 随 N 退化的论证。
- RFID-MoE：arXiv 2602.09316，变秩分配 + 残差补偿（作为已排除分支存档）。
- Spec-MoE dedup 微积分：arXiv 2610.34440（SKILL.md 已引用，窗口 dedup 经济学）。
- EcoSpec：arXiv 2607.12696（SKILL.md 已引用，expert 散射税）。
- 实测数据：本仓库 docs/inkling-optimization/SKILL.md（manifest 字节账、0.333 distinct ratio、
  skip-moe 消融、flat 频谱探针、跨 pass 复用假设）。
