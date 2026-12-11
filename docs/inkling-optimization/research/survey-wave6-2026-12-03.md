# 文献扫荡 Wave 6 — 2026-11 下旬 ~ 12-03
目标问题:**24层×2pass(48次循环)looped MoE 在 32GB unified memory Apple Silicon 上单流 decode 提速且质量不降**。
截止检索日期:2026-12-03。数据源:arXiv API、GitHub API。已入库条目(LoopCD/Floodgates/MoLT/ARLoop/Sparrow/LoomKV/RIPE/LoopCache/LoopBridge/DFlash2/DSpark/nanoattention/TensorFold/linger/unbound/noloop/Verre-26B)不重复。

---

## 方向一:looped/recurrent-depth 推理加速(pass 缩减、KV 复用、early exit)

### 1. LoopAhead — Meet the Future Halfway (training-free, 3.75–7.97×) ★★★
- 链接: https://arxiv.org/abs/2611.40037 (2026-11-29) 代码 https://github.com/whucs21Mzy/loopahead
- 要点:training-free 自投机框架。利用浅层 loop 的 bonus logits 维持长草稿,在线 draft automaton 在最终验证完成前吸收第一阶段 top-k 预测,构建紧凑 draft tree;浅层验证让 token 序列以 block wavefront 流水线推进剩余 loop,drafting 与 verification 重叠。6 模型 5 benchmark,相对 SGLang 自回归 greedy 平均 **3.75–7.97×** 加速。
- 判决:**ADOPT/TEST**。与 Inkling-2-Mini 的 48 次循环结构天然匹配——每次循环的浅层 logit 本来就是免费副产品,training-free 意味着直接可在现有权重上验证。是所有论文方向里最直接可执行的。

### 2. LoopFill — 流水线多 token 投机,5.85× on Ouro-2.6B ★★★
- 链接: https://arxiv.org/abs/2611.19649 (2026-11-14)
- 要点:training-free,把多 token suffix 草稿(n-gram 类查找)与浅层 loop 预测组合进**同一棵 draft tree**;suffix lookup 可以立即延伸浅层预测,多个未来 token 一起进入流水线。Ouro-2.6B 平均 **5.85×**,Huginn-3.5B **5.13×**;比 LoopAhead 强基线分别高 40%/25%。
- 判决:**ADOPT**。suffix-draft(n-gram)+ shallow-loop 组合,恰好是 llama.cpp-inkling2 fork 已在做的事(n-gram + k3)的流水线化升级版;两者证据互相印证,组合方案应直接测试。

### 3. LoopD — 浅层 loop 即扩散 drafter,5.76× bitwise-identical ★★★
- 链接: https://arxiv.org/abs/2612.03418 (2026-12-02,最新)
- 要点:单层浅层 loop 加**轻量 LoRA 参数**改造为 diffusion drafter,并行提出整块未来 token;嵌入 token-tree 调度器,草稿与深 loop 推进在同一 forward step 完成,early-exit 预测留作 fallback 分支,拒绝草稿不停流水线。Ouro-1.4B 五个推理/代码 benchmark **最高 5.76×**,greedy 下 **bitwise-identical**。
- 判决:**TEST**。LoRA-only 训练成本极低,bitwise 无损;对我们有 Muon/LoRA 训练设施的项目,这是质量最高的一档加速路线。注意它针对的是 diffusion 式并行草稿,与 DFlash2 的 Markov head 路线不同,值得做对照实验。

### 4. Speculative Loop — draft depth 的实证分析(含 EAGLE 对照)
- 链接: https://arxiv.org/abs/2612.00989 (2026-12-01)
- 要点:原生自投机(少跑几轮 loop 当草稿,全深度验证)在 Huginn/Parcae/Ouro 上 vLLM 平均 1.85×/1.93×/1.83×(全重算验证,目标深度 4–32)。关键负结论:**在 Huginn HumanEval/MT-Bench 上,训练过的 EAGLE-1 drafter 在 depth 8 时比原生 drafting 更快**,尽管原生草稿前缀保留更长且零训练成本。
- 判决:**TEST(作为对照)**。价值在定量结论:原生 shallow-loop drafting 不是免费午餐,EAGLE 式训练草稿在部分 workload 上反超——这直接支持我们继续投入 DFlash2/DSpark 训练路线,同时保留 native drafting 做 baseline。

### 5. FlyingStart — 跨 token 线性 warm start,省 14–19% loop ★★
- 链接: https://arxiv.org/abs/2611.34492 (2026-11-25)
- 要点:fixed-point 类 recurrent-depth 模型(Huginn 系)每个 token 从随机噪声起步付全款收敛;本文证明 token 的不动点可由上一个 token 的停止状态经**闭式拟合的线性变换**预测(成本 <5% 一个 loop)。退出判据不变,所以精度无损认证。Huginn-0125 上省 14–19% decode 层数,batched 吞吐 +16–18%,**叠加在自投机上再 +10–14%**。收缩分析可逐 token 预测节省量。
- 判决:**TEST**。前提是你的 looped 模型是 fixed-point 收敛型(Inkling 类 48 次固定循环的适用性需验证——固定 2-pass 结构没有收敛判据,warm start 的收益机制可能不同)。低成本闭式拟合,值得半天实验。

### 6. SwiftLoop — 位置级冻结的选择性精炼 ★★
- 链接: https://arxiv.org/abs/2611.31481 (2026-11-23);HuggingFace daily paper(注意:某博客引用的 arXiv 号 2611.39588 是错的,实为 OCR 论文)
- 要点:固定深度循环对所有 latent 位置均匀更新是浪费;SwiftLoop 学习**逐位置冻结策略**(hindsight 监督,两个判据:K/V 可复用性 + 输出端功能影响),推理时按 hidden state 自适应冻结,实现深度×宽度二维自适应。对 recurrent prompt prefilling 同样适用。
- 判决:**TEST**。position-wise freezing 与 pass-reduction 正交,可与投机解码叠加;但需要训练 freezing policy(非 training-free),且论文数字需细读原文确认实测加速比。

### 7. Towards One-Loop Inference — 首 loop 预测末 loop ★
- 链接: https://arxiv.org/abs/2611.37142 (2026-11-27)
- 要点:轻量 predictor 用第一个原生 loop 的输出预测最终 hidden state(或倒数第二态+最后一次原生 loop)。Looped GPT-BERT 只保留首末两 loop,12→2 loop 约 5× 加速且 loss 反降;四种架构上最多 2 loop 与 3-loop baseline 差 3 个百分点内,1.34–1.50×。合成任务上用 Inkling 式最终 loop 作用于预测态,128 题正确数 77→115。
- 判决:**TEST(高优先级低成本)**。明确提到 Inkling 式用法;predictor 是外挂小模块,不改权重。风险:2-pass 结构的"首 loop"已经是半程,预测空间可能太小——但对理解 pass 间冗余有直接诊断价值。

### 8. Loop-Count Schedules — 训练期循环次数调度的实证 ★
- 链接: https://arxiv.org/abs/2611.29704 (2026-11-22)
- 要点:46–110M 模型、2B token 对照实验:采样范围含 R=1 是关键设计变量(每个 pass 是完整层还是小修正)。
- 判决:**REJECT(对当前推理优化目标)**。训练期结论,不影响已训练权重的 decode 加速;但若未来自训 looped 模型可参考。

---

## 方向二:speculative decoding / 多 token 草稿新方法

### 9. RIVET — MoE 自投机:router 指导的专家裁剪,training-free ★★★
- 链接: https://arxiv.org/abs/2612.01990 (2026-12-01)
- 要点:**training-free、无损的 MoE 自投机**。三级决策:历史 verifier 反馈识别低影响 FFN 层(后续轮跳过)→ router 统计分配每层 expert 预算 → router 分数选活跃 expert。全模型按标准投机验收规则验证,保持输出分布。**最高 1.55×**,且随 batch 增大保持率更好。
- 判决:**ADOPT**。这是唯一直接命中"looped **MoE**"特殊结构的投机方法:我们的瓶颈是每次 pass 重读全部 expert 权重,而草稿路径只激活高价值 expert 子集,恰好削减权重读取——对内存带宽受限的 Apple Silicon 单流 decode 是对症的。与 LoopAhead/LoopFill 正交可叠加。

### 10. AsymSpec — 非对称 prompt 投机,解锁 draft 的 ICL ★★
- 链接: https://arxiv.org/abs/2611.34010 (2026-11-25 v2)
- 要点:发现 acceptance rate 随生成单调上升——draft 模型通过已验证 token 做 in-context learning 逐渐对齐 target。根源问题是 task isomorphism:给 draft 和 target 相同 prompt 迫使草稿解决超出能力的问题。AsymSpec 给 draft 喂任务相关的示例解,把目标从"推理"改为"模拟";可证明精确采样、指数收敛到目标分布。training-free。
- 判决:**TEST**。training-free 纯 prompt 工程,零风险;但收益集中在 reasoning 任务(草稿弱于目标的场景)。对 Inkling 这种 draft/target 共享权重的自投机,task isomorphism 的适用性不同——ICL 对齐效应的解释仍值得借鉴。

### 11. ChainFlow — flow-matching drafter,超 EAGLE-3 39% ★
- 链接: https://arxiv.org/abs/2611.08669 (2026-11-05)
- 要点:首个以 target hidden states 为条件的 flow-matching drafter;把草稿视为 hidden state 上的短传输(1–2 步 flow 而非多步去噪);VAE 压缩状态使草稿成本几乎不随 target 规模增长;feedback head 恢复 token 间依赖,tree drafting 提升接受率。Qwen3.5 上同等草稿规模/训练数据,**比 EAGLE-3 快 39%、比 DFlash 快 11%**(vLLM 内)。
- 判决:**TEST(观察级)**。对比基线里有 DFlash——直接挑战我们已入库的 DFlash2 路线。但它是独立训练的 drafter,未针对 looped 模型;与 LoopD 的"浅层 loop 即 drafter"相比,参数效率和权重共享优势弱。先精读消融再决定。

### 12. Raptor / DForkTree / Far-Not-Just-Long — 其他 spec decoding
- Raptor (2611.25436):rejection-aware 自适应树。判决:REJECT——树构建策略改良,对单流小 batch 收益边际。
- DForkTree (2611.12356):block diffusion draft tree。判决:REJECT——多模态/扩散方向,不针对 looped。
- Far, Not Just Long (2612.03576):长上下文 spec decoding 的极限分析。判决:REJECT——诊断性论文,我们的瓶颈不在长上下文 spec。

---

## 方向三:Apple Silicon Metal 推理内核

### 13. TrevorS/llama.cpp-inkling2 — 直接命中目标的 Metal fork ★★★(本轮最重要的工程发现)
- 链接: https://github.com/TrevorS/llama.cpp-inkling2 (2026-11-26 更新)
- 要点:上游 llama.cpp + 17 个 commit,专为 Inkling 2 Mini 在 Apple Metal 提速。**实测 M4 Max**:
  - decode tg128:37.0→**47.6 tok/s**(depth 0),32k 上下文 31.9→42.2;pp512 593→900 tok/s
  - **MXFP8(E4M3+E8M0/32)专家权重**:layers 20–23 的 BF16 expert 7.6GiB→3.9GiB,RSS 26.4→22.75GiB,且 MXFP8 与 BF16 **bitwise 一致**的 mat-vec/mat-mul(权重精确可表示时);tg128 48.0/pp4 124.6 tok/s
  - Metal 融合:depth mix、short conv、loop controller、concat+norm 链融合,每步 **3541→2105 次 dispatch**
  - NVFP4 mat-vec 整字读取;MoE mat-mul 保持 half 操作数(上游 bfloat,mean KLD 0.0016)
  - flash attention ≤8 query 用 dense mask,批行与 batch-of-1 等价——保证投机验证的精确性
  - 服务端默认 n-gram+k3 DSpark 投机:short prompts 47.7→**65.0 tok/s**,edit prompts →**113.3 tok/s**;decode logits 与无投机 bitwise 相同,27/27 exact-matrix、20663/20663 test-backend-ops 全过
  - 路线图已指明下一瓶颈:每步 1701 个 barrier × ~2µs;DFlash2 drafter(upstream #33049)待移植
- 判决:**ADOPT(立即)**。这就是同一个问题(甚至比 24×2pass 更具体的 Inkling 2 Mini 实例)的当前最佳开源实现,数字、消融、"测过并放弃"清单(专家单次过缓存、多 token NVFP4 mat-vec 慢 17–25% 因寄存器压力等)全部公开,可直接免走弯路。32GB 机器上 MXFP8 专家省 3.7GB 直接缓解内存压力。

### 14. lithos-metal — Metal megakernel 生成引擎(MPK 路线)★★
- 链接: https://github.com/lithos-ai/lithos-metal (Apache-2.0,360★,前身为 mpk-apple)
- 要点:编译器把算子分解为矩阵 tile/attention 分区/循环状态切片,生成 **layer-wise mixer megakernel**(GDN 或全注意力单 megakernel,MLP 独立);GPU-resident 生成控制(indirect command buffer,GPU 上跟踪位置/接受 token/循环状态 commit-rollback);M5 Max 40 核 48GB 上 Qwen 级模型目标计算投影 ~168 tok/s @128 ctx、127 tok/s @32K(6/8 接受假设,非端到端);**NVFP4 + DSpark head 官方配对分发**(HF 上有 LithosAI NVFP4 DSpark checkpoint);macOS 26+;M5 上用 Metal Performance Primitives 的 GPU 神经加速器 inline tensor 指令。
- 判决:**TEST(选择性移植)**。不支持 looped 模型,直接采用无门;但三样可移植:(1)mixer megakernel 的融合粒度决策方法(完整区域延迟模型:数据搬运节省必须超过调度/同步成本)——正好回答 llama.cpp-inkling2 路线图的 barrier 问题;(2)GPU-resident commit/rollback 状态机对投机验证的回滚路径有直接参考价值;(3)MPP 神经加速器 inline tensor 是 M5 代特有红利,我们若在 M5 上值得评估。

### 15. kjaanson/inkling-server + erisinky — Rust+Metal Inkling 引擎 ★
- 链接: https://github.com/kjaanson/inkling-server(2026-12-02 活跃)
- 要点:Thinking Machines Inkling 2 Mini 在 M1 Pro 32GB 上运行:Rust+Metal 手写引擎,NVFP4 hybrid 构建工具,OpenAI 兼容 server,LoRA/vision/状态保存恢复。M1 Pro 实测 generation 25–27 tok/s(vs llama.cpp 15–16),2.4K prompt 处理 270 vs 88 tok/s,NVFP4 下 ~245K 上下文可装载。
- 判决:**TEST(对照参考)**。32GB 统一内存机器正是目标硬件档位,且证明 NVFP4 hybrid 可行。但 decode 25–27 tok/s 远低于 llama.cpp-inkling2 fork 的 47.6(M4 Max 数据,芯片不同不可直接比);价值在 erisinky 引擎的独立实现可作交叉验证,以及 245K 超长上下文场景。

### 16. Double KV Cache Optimization on Apple Silicon(旁证)
- 链接: https://arxiv.org/abs/2610.33076(2026-10-21,时间窗略早但此前未入库)
- 判决:**REJECT(暂缓)**:Block-FP4/radial 量化 KV 面向长上下文吞吐,对单流 decode 延迟收益小;loop 结构下 KV 复用才是主矛盾(TALA/DLA 方向更对症)。

---

## 方向四:KV cache 压缩 / unified-memory / SSD 分层

### 17. TALA — Token-Anchored Latent Attention,12× KV 压缩 ★★★
- 链接: https://arxiv.org/abs/2611.39694 (2026-11-29)
- 要点:核心观察:循环处理同一序列,各 recursion 的 KV 含共享+特有成分;预训练实验显示早期 KV 被广泛复用。TALA 从 token 初始表示导出**单一 base latent 跨所有层和循环共享**,另加紧凑 stage latent;每层 decode base+stage 得 K/V。等 token 预训练下:**~12× KV 压缩、训练 FLOPs 省 28.4%、validation NLL 更低**、commonsense+RULER-NIAH 更高;IsoFLOPs 全面领先三条 baseline 且无交叉。
- 判决:**TEST**。这是 looped 特有的 KV 压缩结构,方向完全对症(48 次循环的 KV 是 24 层模型的 2×)。但注意:**需要预训练期学习共享策略**,不是即插即用的推理优化——对已训练权重的直接加速无效。适用场景:若我们自训/续训 Inkling 类模型,这是架构级必选项。

### 18. DLA — Decomposed Latent Attention,训练只需 task loss ★★
- 链接: https://arxiv.org/abs/2612.02990 (2026-12-01)
- 要点:跨 loop 存全维 mean + 低维 contrast code,每 loop 按需重构历史 KV;DLA-SW 滑窗变体(近处精确 KV、远处压缩码)保持 block 并行训练与 token 顺序解码的缓存依赖一致;**只用 task loss 训练,无额外重构监督**。Ouro-1.4B/Huginn-3.5B 上常驻内存比 LLA 省 23.5%/比 HLA 省 15.2%。
- 判决:**TEST**。同样需训练,但"task loss only"降低了采用门槛;23.5% 的常驻内存缩减对 32GB 机器有意义。与 TALA 对比着评估(TALA 压缩率更高但改架构更深)。

### 19. FlashOffloading / L2C2 / 稀疏注意力集群 — 负结果说明
- FlashOffloading (2611.07542):GPU/SSD KV 分层,面向**并发 serving** 的长上下文。判决:REJECT——单流 decode 不是它的目标场景,且结论本身偏向"并发才有收益"。
- 稀疏注意力新论文群(Dual-Band 2612.01823、AttnEx 2612.01233、QASparse 2611.29280、DTS 2611.25938、Near-Far 2611.30554、LongCat Recall 2611.27233、Coverage-Verified 2611.10634、Native Compressed Attention 2612.00550):判决:REJECT(对当前目标)——全部面向长上下文 prefill/serving 吞吐,无一带 looped/recurrent 结构意识;在 2-pass looped 上,KV 跨 loop 共享才是正解。DSA/YoCo 类 prefill 结构本时间窗**无新一手材料命中 looped 场景**(负结果确认)。
- MemOnce (2611.27973):encoder-decoder 内存架构。REJECT——非 looped,非 decode 加速。

---

## 方向五:looped 模型训练/后训练

### 20. ELGO — Beyond the Last Loop:自外推 teacher 的 RL ★★★
- 链接: https://arxiv.org/abs/2611.31939 (2026-11-24)
- 要点:looped 模型每个 loop 都能经共享 LM head 读出;可验证奖励的 outcome reward 每响应只有 1 bit,摊到 loop 上会让中间 loop 在末 loop 采样 token 上训练(错位)。关键观察:**looped 模型自身就含有比最后一 loop 更强的 teacher——从首 loop 到末 loop 外推的 next-token 分布**。ELGO 在 GRPO 上加逐 token 蒸馏项(朝向该外推分布);teacher 用冻结 anchor 副本计算,student 对 teacher 的 KL 低于阈值即换 anchor,teacher 随 student 进步。奖励决定对错响应间概率分配,teacher 决定响应内 token 偏好。
- 判决:**ADOPT(训练侧)**。与已入库的"NeMo RL GRPO on looped MoE"直接互补——那篇解决工程管线,这篇解决 looped RL 的核心方法论缺陷(1-bit 奖励稀释)。若项目继续 RL 后训练路线,ELGO 是当前最有原理依据的方案。

### 21. Shallow Training, Deep Gains — 浅层奖励微调泛化到深 loop ★★
- 链接: https://arxiv.org/abs/2612.03067 (2026-12-02)
- 要点:评测 Looped-DiT/Ouro/Dory/Huginn/SenseNova-Loop/LoopVL 全系开放 looped 模型:**等训练预算下,浅层训练几乎在全部图像和语言主对比中优于全深度训练**;浅层训练通过共享权重解锁深 loop 改进;有效训练深度取决于浅层输出是否提供有信息量的奖励;部署时全 pass 复用训练 core 优于任何单位置替换。
- 判决:**ADOPT(训练侧)**。直接砍 RL 后训练成本——在 24 层 2-pass 上意味着可以在 1-pass 深度训练、全深度受益。与 ELGO 组合使用。

### 22. RLD — Rectifying Latent Dynamics,修 overthinking ★
- 链接: https://arxiv.org/abs/2611.37814 (2026-11-27)
- 要点:looped transformer 的 test-time scaling 受 overthinking 限制(性能随 loop 先升后降);诊断两个成因:(1)首 loop 更新过猛直接把 token 带进错误空间;(2)晚期持续随机漂移把对的推错。RLD 三件套:Recurrent Depth Modulator(按难度×轮次控制更新幅度)、Latent Residual Rectifier(平滑轨迹)、Update Clipping。**<5M 参数**即可部署。
- 判决:**TEST**。对固定 2-pass 结构 overthinking 空间小,但若诊断发现第二 pass 反而降质(可用 LoopCD 的对照框架检验),RLD 的 clipping/modulator 是最便宜的药。

### 23. LoopRes — 预训练 LLM 转 loop 的正确姿势(旁证)
- 链接: https://arxiv.org/abs/2611.31094 (2026-11-23 v2)
- 判决:REJECT(对当前推理目标)——它解决的是"把已有 LLM 微调成 looped",与加速已训练好的 looped 模型无关;但若未来想造更强 looped 基座,29.1% 提升(Qwen3-1.7B、2× compute)值得回读。

### 24. MoTA / Altum / Loo-P / Mixture-of-Looped-Modalities — 训练架构类,REJECT 从略
- MoTA (2611.39477):attention 写入下一 loop 的检索目标,预训练改进。REJECT——重训架构,不助推理加速。
- Altum (2611.38273):LLM-as-agent 重写权重修 hesitation,可扩展深度。有趣但 REJECT——方法论演示性质,hesitation 修正在 decode 加速主线上无直接杠杆。
- Scaling Looped MoE (2611.34276):**部分例外**:Core 深度占总展开深度 25–35% + 参数转投 routed expert 的配置结论,与我们 24 层×2pass 的结构设计直接相关——若重新设计模型,该配比是先验;对推理加速本身 REJECT。
- DRAM (2611.28595):内存高效 Muon(主-随机子空间秩重分配,前期主方向后期随机覆盖)。判决:**TEST(训练侧)**——项目已有 Muon 训练管线,DRAM 直接降优化器内存,收敛保证完整。

---

## 方向六:engram / 记忆增强 / latent MoE / DSA / YoCo / 其他

### 25. GhostLoop — 训练期 tail-loop 脚手架,推理零开销 ★
- 链接: https://github.com/Cyrene-philia093-496/GhostLoop (2026-12-02,1★)
- 要点:SFT 期间让高熵 token 在最后 K 层循环最多 R 次,导出时**完全丢弃脚手架**——100% 标准 HF 模型,零推理开销。手术式 SFT(K=1,R=1)92.8% 防 spillover(对比 LoRA 的灾难性遗忘 57.5%→24.0%)。
- 判决:**REJECT(对推理加速),记录在案(对训练)**。它恰好是反方向:训练用 loop、推理不用。对 engram SFT 管线有潜在价值(防遗忘),但与 decode 提速无关。单星新仓库,证据为自述,需独立验证。

### 26. vllm-rlt / RollInfer / FerrisRes — looped 推理引擎生态 ★
- vllm-rlt (InferMatrixLab,242★):loop 级 continuous batching,不同深度请求共享 batch;wavefront chunked prefill。判决:**REJECT(单流场景)**——continuous batching 价值在并发 serving;但 wavefront 调度思想与 LoopAhead/LoopFill 同源,若未来做服务端可参考。2026/11 v0.2.0。
- RollInfer:RL 后训练原生推理引擎。README 不可得(404),判决:REJECT——无证据。
- FerrisRes (shift/):110.7M 三元 looped MoE,Rust 从零实现。判决:REJECT——玩具规模,无 kernel 级可移植物。

### 方向整体负结果
- **engram/记忆增强**:时间窗内 arXiv/GitHub 无与 looped 推理加速交叉的新一手材料;GitHub 上的 "engram" 仓库全部是 agent 记忆外挂(LTU 记忆服务类),与模型架构无关。确认负结果。
- **DSA/YoCo 类 prefill**:稀疏注意力论文多但无一针对 looped/统一内存 decode(见方向四)。确认负结果。
- **MXFP8/NVFP4 Metal kernel**:无新独立论文,但全部实质进展都在两个工程仓库(llama.cpp-inkling2、lithos-metal),已收录。
- **continuous batching on unified memory**:仅 vllm-rlt 一家面向 looped,单流不适用。确认基本负结果。

---

## 汇总判决表

| # | 条目 | 判决 | 一句话理由 |
|---|------|------|-----------|
| 1 | LoopAhead | ADOPT | training-free 3.75–7.97×,浅层 logit 免费副产品直接可用 |
| 2 | LoopFill | ADOPT | n-gram+浅层 loop 同树,5.85×,与现有 fork 路线互证 |
| 3 | LoopD | TEST | LoRA-only 扩散草稿 5.76× bitwise 无损,需训练对照 |
| 4 | Speculative Loop | TEST(对照) | 证明 EAGLE 式训练草稿部分场景反超原生,校准预期 |
| 5 | FlyingStart | TEST | fixed-point 型才适用,闭式线性半天可验 |
| 6 | SwiftLoop | TEST | 位置级冻结,与 spec 正交但需训练 policy |
| 7 | One-Loop Inference | TEST | 明确引 Inkling,首末 loop 预测诊断价值高 |
| 9 | RIVET | ADOPT | 唯一 MoE 专家级 training-free 自投机,正对症权重带宽瓶颈 |
| 10 | AsymSpec | TEST | training-free prompt 技巧,零风险低优先 |
| 11 | ChainFlow | TEST(观察) | 超 DFlash 11%,挑战现有路线的对照证据 |
| 13 | llama.cpp-inkling2 | ADOPT 立即 | 同模型同硬件的当前最佳实现,47.6→113 tok/s 实测+精确性证明 |
| 14 | lithos-metal | TEST(移植) | megakernel 融合决策模型+MPP 神经加速器可移植 |
| 15 | erisinky/inkling-server | TEST(对照) | 32GB 目标档位实证,交叉验证用 |
| 17 | TALA | TEST(需训练) | 12× loop-KV 压缩,自训时必选架构 |
| 18 | DLA | TEST(需训练) | task-loss-only 的 loop KV 压缩,23.5% 内存缩减 |
| 20 | ELGO | ADOPT(训练) | 解决 looped RL 的 1-bit 奖励稀释,原理最扎实 |
| 21 | Shallow-Train-Deep-Gains | ADOPT(训练) | 浅层 RL 训练成本直接砍半 |
| 22 | RLD | TEST | <5M 参数的 overthinking 药,视诊断结果 |
| 24 | DRAM | TEST(训练) | Muon 内存高效变体,现有管线可插 |
| 其余 | (见各节) | REJECT | 理由各附一句话 |

## 执行优先级建议(按投入产出比)
1. **直接整合/对照 TrevorS/llama.cpp-inkling2**:同模型、同硬件、数字齐全、精确性已证;其路线图(barrier 削减、DFlash2 drafter 移植)就是我们的路线图。
2. **LoopFill/LoopAhead 的 pipeline 思想 + RIVET 的 expert 裁剪叠加在现有 n-gram+k3 框架上**:三个 training-free 组件正交,组合空间即 5×+ 区间。
3. **训练侧 ELGO+Shallow-Training 组合**:若继续 RL 后训练,这是当前方法论最优对。
