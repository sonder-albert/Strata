# wave87 鲜扫(2026-12-07 晚,research track C)

> 窗口:2026-11-30 → 12-07。车道:arXiv cs.CL/cs.LG 新提交 + HF/GitHub 社区增量 + Muon 系/LoRA 手术/pass-conditioned 适配。
> 方法:arXiv API(submittedDate 降序,4 组检索)+ 逐篇 abstract 一手核验 + HF API + GitHub raw README;全部候选先对 `docs/inkling-optimization/` 全目录 dedup grep。
> Dedup 结论:LoopCD/DFlash2/DLoop/Floodgates/MoLT/TALA/LoomKV/Loom/nanoattention-152toks/megakernel-zoo/LoopFill 家族/RLAT/ShallowRL/CED-LoRA 均不重报;wave69/71/79/83/84 已覆盖的 ReFit/CE-rate/CurveK/Bi-SSD 等 spec 条目亦不重复。下文只列**台账中不存在的增量**。

---

## 一、决策级(新条目,全部一手核验)

### 1. SpecZip(2611.35534,11-26)—— ADAPT,draft 对齐训练管线的直接降本件 ⭐ top-1

- 一手摘要:https://arxiv.org/abs/2611.35534
- **什么**:EAGLE-3/DFlash 类 drafter 离线训练需缓存 target hidden states,标准语料 BF16 cache **34-55 TB** 放不进 8 卡节点。均匀量化显著缩短 acceptance length,根因两条:(a) hidden 99% 方差集中在 32% 主成分,bit 必须按方差分配;(b) cache 是训练数据——drafter 在低维成分被去掉的数据上训练、serving 时吃全量 hidden,造成 train-serve mismatch。SpecZip 用 **PCA + reverse water-filling**(无 per-token scale,同体积保更多成分)+ **把被删成分从 drafter 第一层投影消去**(消除 mismatch),GPU 端解码与训练 overlap。
- **对本项目的直接命中**:我们的 draft-alignment 阶段(dspark 蒸馏/tarat122 式 1-pass 自蒸馏/algr 长窗口微调,wave79 已上调优先级)全部需要在 Inkling hidden states 上训练。Inkling 12 层 ×3 pass 的 hidden cache 体积比普通模型**多一个 pass 维**——离线蒸馏的成本瓶颈正是这个 cache。PCA-RWF + 第一层投影消去是**纯训练侧技巧,零推理风险**,移植面就是 PyTorch 训练脚本。
- **measured evidence**:论文级声明(均匀分配 bit 显著掉 acceptance length;PCA-RWF 同体积保更多成分)。作者数字,未复核。
- **port cost**:低-中。需要 (1) 对 Inkling 的 3-pass hidden 做主成分分析(一次性);(2) 蒸馏 pipeline 加 bit 分配 + 第一层 projection。无 Metal/engine 改动。**触发条件:draft-alignment 训练实验立项时第一批就做**。
- 风险:pass 维的 PCA 结构未知(跨 pass hidden 近正交,persistence 0.055 已实测——每 pass 可能要独立 PCA 基,反而扩大 cache;先用一层 3 pass 的样本量测方差谱再定方案)。

### 2. AIMuon(2611.27077,11-20)—— ADOPT-testable,Muon 训练侧白捡 6.5-10% step 数 ⭐ top-2

- 一手摘要:https://arxiv.org/abs/2611.27077
- **什么**:Muon 的 momentum recursion 不动,只在参数步上加 gradient-momentum residual 的二次 matrix-sign 修正(双 Newton-Schulz,spectral-nuclear 对偶定权重)。GPT-2-small/medium/Qwen3-0.6B:达到 Muon 最终 validation loss 所需 step 数 **-8.98%/-10.05%/-6.49%**,且最终 loss 低于 Muon/Muon-Nesterov/MONA。
- **对本项目的直接命中**:用户已标准化 Muon/SparrowND 做小规模适配训练(EngramAdapter、CED 式架构手术、未来 draft 蒸馏)。45M token 级 LoRA 手术的**每一 step 都是钱/排队时间**;6.5-10% step 削减是零风险(算法改动只在 optimizer 内部,不改 loss/数据/模型)的白捡。
- **measured evidence**:3 个 scale 上 step-count 数字(论文声明);有随机平稳性理论界。
- **port cost**:低。Muon 实现上加一个 residual matrix-sign 分支,约 50 行;先在 `tools/test_muon_engram_unit.py` 的 CPU 单元套件上验证不回归,再上真训练。**建议先做一个 2-3M token 的小 arm 对照再进主配方**——6.5-10% 是 dense 小模型数字,LoRA 适配(低秩子空间)上收益可能缩水,这正是需要本地测量的点。
- 登记:训练台账,近端。与 LoopTitan 的教训一致:Muon 改善 layer-wise step size 均匀性,residual 修正方向正确。

### 3. CED-Loop(2612.07005,12-04)—— MONITOR,"looped decoder + 单一全局 KV"架构组合的学界正式化

- 一手摘要:https://arxiv.org/abs/2612.07005
- **什么**:CED(encoder-decoder 拆分)+ Looped 的组合架构:decoder 层合并为少数物理 block 原地执行 r 次(参数 ÷r,逻辑深度/FLOPs 不变),**单一全局 KV projection 在 encoder-decoder 边界算一次、跨所有 block 与 iteration 复用**——dense KV cache 塌缩成单份全局 cache + bounded local windows。
- **判决理由(为什么只是 MONITOR)**:train-from-scratch / 深度架构手术,对 fixed-3-pass checkpoint **不可移植**;但其核心命题——"looped 架构 + 单份跨 iteration 共享 KV 可训练且 serving 有效"——与 Inkling 自身架构(全局 KV 共享 pass)和 TALA/CED-LoRA 谱系**互为印证**,是 CED-LoRA(wave84)之后第二份同向证据。若其训练配方公开(normalizations/residual scalers/loop embedding 三件套防 iterative collapse),是未来任何 loop-pass 手术配方的参照。
- **measured evidence**:摘要未给端到端数字(PD-disaggregation serving 吞吐主张,无数字)。
- **port cost**:不适用(架构级)。**trigger:若 v2/代码释出且给出防 collapse 三件套细节,精读进训练手术参照表**。

### 4. DStreamer(2612.04814,12-03)—— MONITOR(batch-1 不适用),但 RLVR-draft 防漂移思想值得登记

- 一手摘要:https://arxiv.org/abs/2612.04814
- **什么**:单 pass diffusion in-model adapter,**复用 target 的 KV cache、无独立 draft KV**;consistency distillation 热启动 + **acceptance-aligned RL 在线续训**(直接优化 prefix-sensitive acceptance),解决 online RLVR 中 target policy 变化导致 drafter 过期。continuous-batched serving 并发 64-1024 全域优于 DFlash 和 EAGLE-3,最高 3.8× aggregate throughput。
- **判决理由**:收益区间是**吞吐导向大 batch**,与我们 batch-1 DRAM-bound 正交(Apple Silicon spec eval guardrail,batch-1 约 1.09×);但两点登记:(a) "drafter 会随 target 变化过期"是我们未来 RL 微调 Inkling 后(参照 jackzampolin Gents-v3 保留 draft head 先例)必然遇到的问题,acceptance-aligned 在线续训是唯一已见解法;(b) "无独立 draft KV"对统一内存有真实价值。
- **port cost**:高(adapter 训练 + RL 设施)。**trigger:项目进入 RL 微调阶段时重读**。

### 5. seppia(sfumato-ai,GitHub,新发现)—— TRACK,社区 CUDA 端 Inkling 性能天花板参照 + SealKV 零违例实测

- 一手来源:https://github.com/sfumato-ai/seppia (README + docs/sealkv.md)
- **新证据**:C++20/CUDA 单二进制。Inkling-2-Mini RTX 4090 实测:DFlash2 drafter math_reasoning **430.5 tok/s(5.37 accepted/verify)**、translation 361.8(4.69);plain 210-211 tok/s。`kv=seal2`(SealKV trellis)1M tokens 全量 attention KV 压进 **4.82 GiB,零 speculative verification violation**(对照 BF16 exact)。启动 4.5-6.3s。
- **判决理由**:CUDA-only,无 Metal 移植面;两个用途:(a) 5.37 accept-length 是 DFlash2 在数学任务上的**当前最高公开实测**,给 draft 对齐的 acceptance 上限标定;(b) SealKV 零违例 + 4.82 GiB/1M 是 trellis 路线(vs SRFT/NVFP4)的质量-体积对照点——台账已有 SealKV(2612.02036)登记,seppia 是其首个第三方独立实测背书。
- **port cost**:不可直移;若 strata 未来做 trellis 量化,参考其 docs/sealkv.md 的 kernel 分解。
- **勘误(重要)**:wave69 把 SealKV 记为 2612.02990 —— **错**。2612.02990 经 abs 页一手核验是 **DLA: Decomposed Latent Attention for Looped Language Models**(台账另有登记);SealKV 正确 ID 是 **2612.02036**(12-01,SKILL.md 中已有正确登记)。建议更正 wave69 文档,勿让错误 ID 传播。

### 6. MTPLX(youssofal,GitHub 12-06,约 2.9k stars)+ tqllm 2.x —— TRACK,Metal 引擎线两则增量

- 一手来源:https://github.com/youssofal/MTPLX ; https://github.com/turbo-tan/tqllm
- **MTPLX**:12-06 新冒出的高星 Metal 引擎("fastest way to run Inkling 2 Mini on a Mac",含 Qwen 3.8/Ternary Bonsai),README 无公开 tok/s 明细——star 数与实测证据不匹配,**UNVERIFIED,监测**。若其 Metal kernel 真快过 oMLX/strata,值得逆向其 matmul 组织方式。
- **tqllm 2.1.0**:Inkling-2-Mini on M5 Pro **109.1 tok/s(quality-gated)/119.8 tok/s**,DFlash2 draft 83.5→90.3(**仅 +8%**);32 并发 RTX 3090 aggregate 461 tok/s。**意义**:Metal 端 DFlash2 只有 +8% 是重要 reality check(对比 nanoattention v0.3.4 的 2.59×/147.79 tok/s 与 seppia CUDA 的约 2×)——**同 drafter 在不同引擎的收益差近一个数量级,说明瓶颈在 engine 的 verify 路径效率而非 draft 质量**,印证 LOON/TileCheck 的系统侧论点。其 quality-gate 工程(drafted output 逐题校验等于 plain output)值得抄进我们 bench 纪律。
- **nanoattention 更新**:v0.3.4 eval 报告(11-30)细节——3p_off 147.79 tok/s coherent decode、parity 6/6、mean_step 4.64、speedup 2.59×;**3p_hidden 134.74 tok/s(-8.8%)**——hidden-state draft 变体稳定慢于 off 变体,是 LoopCD-Hidden(我们 INK_LCD_W 未实测)的外部负面先验。原 152 tok/s 数字是其短上下文峰值(155.66),全域均值口径 147.79。

### 7. paddock(truespar,GitHub 12-05,174 stars)—— TRACK,nvfp4-Metal 实现工作的第二个独立存在证明

- 一手来源:https://github.com/truespar/paddock
- **什么**:Rust + 手写 Metal kernel pack(`packs/metal`,无独立 build step,启动时系统编译),**native FP8 + NVFP4 + MXFP4 per-tensor dispatch**,Inkling-2-Mini 在支持列表(自带 draft),macOS 签名 + notarized DMG。
- **判决理由**:llama.cpp NVFP4 down-proj(wave82)之外**第二个 nvfp4-on-Metal 活代码库**,且是 per-tensor dispatch 架构(比 llama.cpp 的全局路径更接近 strata 的格式哲学)。无 Inkling Metal tok/s 公开数字(UNVERIFIED)。**trigger:nvfp4 trunk 动工时读 `packs/metal` 的 shader 组织,特别是 FP4 block-scale dequant 与 matmul 融合方式**。
- Wa1k3r NVFP4exp-Q8(HF,5150 下载,12-06):AMD RDNA 向 GGUF 打包,**非 Metal**,仅作 NVFP4 社区需求信号登记,不展开。

## 二、判定级小条目(各一行)

- **Spectron-for-LatentMoE(2612.01316,12-01)—— MONITOR**:LatentMoE 分解专家路径的 spectral-norm 稳定器,val ppl 比 Muon 好 1.3-1.5%,高 LR stress 下无 spike。LoRA/adapter 也是低秩乘积,spectral 控制思想同族;但证据全在 pretraining scale,我们 45M token LoRA 规模未见 instability,**无实际问题不引入**。https://arxiv.org/abs/2612.01316
- **Muon-LoGo(2611.39929,11-29)—— REJECT**:分布式 Muon 通信优化(65% 通信削减),单机单卡训练无关。https://arxiv.org/abs/2611.39929
- **BReD(2611.33951,11-25)—— REJECT(暂)**:4bit optimizer-state 量化(Muon 在 7B SFT 验证,PPL 漂移 ≤0.2)。我们 LoRA 规模 optimizer state 非瓶颈;若未来全参微调上云再启用。https://arxiv.org/abs/2611.33951
- **StateTier(2612.07603,12-04)—— REJECT**:hybrid linear-attention 模型的 recurrent-state 分层(fp32 running + int8 resting,2.2× throughput)。Inkling 是 full-attention looped MoE,无 recurrent state 概念。https://arxiv.org/abs/2612.07603
- **NCA(2612.00550,11-30)—— MONITOR(无窗口内新版)**:chunkwise 非均匀 KV 压缩 + 短微调适配;台账已有(survey-wave6/wave80),仅确认无更新。https://arxiv.org/abs/2612.00550
- **Shorter-Sequences(2612.02368,12-01)—— REJECT(对本项目)**:训练原生压缩序列(X 倍,prefill 加速近 X²@1M)。纯 pretrain 配方,fixed checkpoint 不可移植。https://arxiv.org/abs/2612.02368
- **MSA2/MiniMax(2612.07395,12-04)—— MONITOR**:工业级 sparse attention;唯一可借思想是 **2-layer lookahead indexer**(用更早 hidden 提前算 index,把索引计算与 KV 加载移出 decode 关键路径)。需训练 indexer,fixed checkpoint 不可移植;若走 CED 式 serving 侧 token 稀疏(NoPE Quest/c_mean 路线,wave84),其 lookahead 时序安排值得抄。https://arxiv.org/abs/2612.07395
- **flintglass/PrismVerify(HF,12-07)—— 登记**:GRPO/RLVR hallucination-detection 微调,RLVR-on-Inkling 社区第三例(Gents-v3、harness-hub 之后),配方若公开进训练数据参照。零行动。
- **pass-conditioned 适配车道—— 诚实空窗**:12 月无任何针对 fixed-pass looped checkpoint 的 pass-conditioned 适配新工作;最近相关仍是 FlyingStart(2611.34492)与 Learning-from-Recurrence(2611.33468),**均已在台账**。LoopTitan(2611.34821)本波重读确认:**revisit 本身在 Muon 下买不到的论点强化了"不要为 revisit 花训练预算,把钱花在形状/数据/acceptance 上"的既有纪律**。
- **TorchTangents(2612.03000)、Contradictions-in-Cohomology(2612.07574)、LoopDrive(2612.06316)—— REJECT**:框架工具/出域/自动驾驶。

## 三、车道汇总与行动序

| 车道 | 本波结论 |
|---|---|
| arXiv looped/recurrent | 窗口内无新的 looped 推理机制;增量在训练理论(LoopTitan 重确认)与架构组合(CED-Loop 登记) |
| spec decoding | cost-aware 三件套已被 wave71 扫尽;本波增量是训练侧(SpecZip 降本、DStreamer 防漂移) |
| KV 压缩 | 零新机制;seppia 给 SealKV 首个第三方实测背书;wave69 的 SealKV ID 勘误 |
| Muon/训练 | **本波最富**:AIMuon 6.5-10% step 削减可直接入库;Spectron 登记备用 |
| pass-conditioned 适配 | 空窗,诚实记录 |
| Metal 社区 | tqllm 的 +8% DFlash2 是 engine-verify 瓶颈的关键证据;paddock 是 nvfp4-Metal 第二个活代码库;MTPLX 高星无数据,监测 |

**行动序(不动 GPU、不动 engine,纯文档/决策)**:
1. draft-alignment 训练立项时,把 SpecZip 的 PCA-RWF + 第一层投影消去写进 drafter 蒸馏 pipeline 设计(先测 Inkling 跨 pass hidden 方差谱);
2. 下一次 Muon 训练实验前,花约 50 行实现 AIMuon residual 修正并跑 2-3M token 对照 arm;
3. 更正 wave69 的 SealKV ID(2612.02990→2612.02036);
4. LoopCD-Hidden(INK_LCD_W)实验前把 nanoattention 的 3p_hidden -8.8% 作为负面先验写进预注册。

---
扫描记录:arXiv API 4+3 组检索、15 篇 abstract 一手核验、HF API 2 批、GitHub raw README 5 份;全部候选 dedup grep 过 `docs/inkling-optimization/`。未跑 GPU、未改 engine、未动其他文件。
