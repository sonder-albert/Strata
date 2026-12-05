# 文献扫荡 Wave 7 — 2026-12-01 ~ 12-03 增量
目标问题:**24层 looped MoE(Inkling-2-Mini 系)在 32GB unified memory Apple Silicon 上单流 decode 提速且质量不降**。
检索日期:2026-12-03。数据源:arXiv API、GitHub API/源码、vLLM 官方博客、Miles/tinker 文档。
与 wave6(survey-wave6-2026-12-03.md)关系:wave6 覆盖面更宽但同日完成,本轮为增量补缺——重点在 (1) wave6 未收录的 looped KV/推理结构论文,(2) GitHub 社区工程爆发(本轮最大增量),(3) NVFP4 框架支持现状,(4) 训练配方。已入库条目不重复。

---

## 方向一:looped KV 压缩与推理结构(wave6 漏收 + 新增)

### 1. Squidling LoopDelta-TQ — 跨 pass KV 高度相似的实证 + 3-bit 增量编码 ★★★(本轮最重要)
- 链接: https://github.com/MLTQ/Squidling (2026-11-29 起活跃,fork 自 satellitedown/ingine 的 sm_89 移植)
- 核心发现:**探测 2100 token 真实激活后,Inkling-2-Mini 跨 pass 的 Key cosine 相似度达 +0.86~+0.94(+6.0~+9.2dB 预测增益)**——full-attention 层(L11/L17 各循环三次)的 KV 在各 pass 间高度冗余。这不是论文猜想,是真实模型上的测量。
- 实现:anchor visit(pass-0)存 4-bit TQ4,delta visit(pass-1/2)直接以**已量化 anchor 为预测器**在 FWHT 旋转空间存 3-bit 增量。**KV footprint 6.375 KiB/token(5.02× vs BF16),96.2% top-1、KL 6.7e-3 通过 BF16 golden 校验**;decode 273.7 tok/s(chat)/310.4(code)on RTX 4090。
- 同仓 TurboQuant-4(--kv-tq4):FWHT 旋转空间 Lloyd-Max 4-bit,Q/O 各只旋转一次、内层零变换,**M=1 长上下文注意力比 FP8 快 1.57–1.75×**。
- 判决:**ADOPT(核心机制)+ TEST(数值需我们复测)**。TALA/DLA(wave6)都要训练才能拿到跨 loop KV 共享,LoopDelta-TQ 证明了**推理期直接 delta 编码已训练权重就可行**——2-pass 结构下 pass-1 的 KV 直接用 pass-0 预测,对 32GB 带宽瓶颈双重对症(省内存+省带宽)。cosine 0.86-0.94 这个数字如果在我们 24×2 配置上复现,就是 RIVET 之后第二个免费午餐级发现。**行动:写 probe 脚本测我们权重上的跨 pass K/V cosine,半天工作量,决定后续整个 KV 方向。**

### 2. Cache-transfer prefill — prefill 只做一遍 full pass,pass 2-3 只跑 K/V 投影 ★★★
- 链接: https://advprop.ai/notes/cache-transfer/ (社区技术分析,awesome-inkling 收录)
- 要点:实验性 prefill-only 变体:第一遍完整前向,后续 pass **只算 K/V 投影**(不重跑 attention/FFN),TTFT 降 **1.9–2.4×**,benchmark 掉 4–9 分。
- 判决:**TEST**。我们 prefill(pp512/pp1024)压力同样巨大;llama.cpp-inkling2 的 pp 593→900 还没走到这条线。掉分换 TTFT 的交易在交互场景经常值得,且可以做成 runtime 开关零成本回退。注意它是 pass-2/3(3-pass 原结构),我们 2-pass 只有 pass-1 可省,预期收益打折——需要实测。

### 3. vLLM day-0 细节与 TML-d24-varloop-research 的 loop_share_cache ★★
- 链接: https://vllm.ai/blog/2026-11-20-inkling2-mini ;研究 checkpoint https://huggingface.co/thinkingmachines/TML-d24-varloop-research
- 要点:官方口径确认架构:NVFP4 experts(**最后 4 层 MXFP8**)、每 pass 独立 KV、pass 间 gated messages。vLLM 把每个 pass 的 cache 当普通 cache layer 管理,融合 message reads 与 controllers。关键新信息:**varloop checkpoint 支持 `loop_num_passes` 与 `loop_share_cache=true` 启动配置——官方自己就实验"所有 pass 共享一份 KV"**,并支持 1M 上下文 + 原生 DSpark。
- 判决:**互证 + TEST**。loop_share_cache 是官方版"跨 pass KV 冗余"假设——与 LoopDelta-TQ 的测量互相印证,方向坐实。行动:下载 varloop checkpoint 或直接在我们引擎上试 share-cache 模式,对比 perplexity 掉多少;这决定 LoopDelta-TQ 值不值得做到位。

### 4. KV Replay / Encoder-Decoder loop / Fold-the-Loop — 三篇结构性 wave6 漏收 ★
- KV Replay(2611.19446,11-14):looped hybrid——用 recurrent mLSTM/Gated DeltaNet 替换大部分 attention 层+周期性 attention,直接绕过"attention 参数共享但 KV 不共享"的问题。**需重训**,判决:REJECT(推理期无法移植),但 hybrid 思路与 Inkling 本身的 hybrid attention 结构呼应,自训时参考。
- Looping Deeper Without Growing KV(2611.13378,11-09):looped causal encoder-decoder,只在稀疏 encoder 层产生全局 KV,**zero round-wise KV growth**——结论"循环必须放 encoder 迭代精炼全局 KV 而非重读静态 decoder 投影"。REJECT(重训架构),自训参考。
- Fold the Loop(2611.25369,11-19 v2):looped VLM 解码内存随深度增长;发现 exact prefill 后早期 step 可**复用 final step 的 visual KV**。TEST(记录)——视觉专用,但"早期 pass 复用晚期 KV"的方向与 LoopDelta-TQ 互补(它反向:晚期复用早期)。

### 5. Looped Attention Residuals(What Survives a Loop, 2611.40948)★
- 11-30 新出。每个 sublayer 单独加权当前 pass 的早期输出、并按 pass 分别读取 tokenwise sum——即我们 skill 里 "loop-aware attention residuals" 方向的实证。结论:encoder/decoder 收益不均,3B FineWeb 上 8 个变体预训练对照。
- 判决:**互证/REJECT(推理)**。训练侧结论;对推理加速无直接杠杆,但对理解"pass 间信息到底怎么流动"有诊断价值,读结论章即可。

---

## 方向二:speculative decoding 增量

### 6. SpecRouter/ReFit — 0.58M 参数预测器按 cost/committed-token 路由多个 drafter ★★
- 链接: https://arxiv.org/abs/2612.00644 (12-01)
- 要点:drafter 多样(n-gram 查找/拷贝/小模型/树 drafter),最优选择随文本内容+硬件+batch 变化。ReFit 用 0.58M 预测器读 target hidden state 估计每个 drafter 的 committed tokens,配合硬件成本模型,只跑 cost-per-committed-token 最低的 drafter;训练无需探索。
- 判决:**TEST**。我们已有 n-gram+k3/DSpark/DFlash2 多条草稿路径并存,现在靠静态规则切换;ReFit 的"按 hidden state 预测各草稿收益再路由"正是 PassComposer 缺的那块调度智能。0.58M 参数的训练成本可忽略。

### 7. Cadence — 投机外部性:serving 场景一个请求的草稿拖慢整个 batch ★
- 链接: https://arxiv.org/abs/2612.04294 (12-02)
- 要点:batch 内所有请求等同一个 decode step,低接受率请求的草稿是纯成本。Cadence 按请求动态调节投机深度。
- 判决:**REJECT(单流)**——单流 decode 没有 batch 外部性问题;但若未来上 server 多 slot(nib/vllm 方向),这是必读的调度依据。

### 8. inkling2-lilicorr-coding — 编码专用 DFlash+LiLiCorr 草稿头的完整训练编排 ★★
- 链接: https://github.com/shaunparimoo/inkling2-lilicorr-coding (11-27)
- 要点:vLLM V1 原生 DFlashSpeculator + LiLiCorr correlator(dflash_block_size=8,k=7),6 notebook Colab Pro+ 编排,对照 Run A(AR)/Run B(官方 DSpark)/Run C(自训 LiLiCorr),带 Go/No-Go 闸门和统计协议。
- 判决:**互证 + 零件**。证明社区已在 vLLM 里把 DFlash 系草稿头训练管线工程化;其 Go/No-Go gate 设计和统计协议(tau 定义、闸门编号)可直接借用做我们 DFlash2 对齐实验的验收框架。

---

## 方向三:社区工程爆发(本轮最大增量,GitHub 生态)

### 9. inkling-loopcd-hillclimb — frozen-expert + sidecar 训练范式,654.6 tok/s on RTX PRO 6000 ★★★
- 链接: https://github.com/lmvdz/inkling-loopcd-hillclimb (12-01~03 每日多次迭代,iter-000→052)
- 要点:**NVFP4/MXFP8 backbone 全程冻结、一个 expert 都不动**;所有增益来自自定义 kernel、解码策略、和一个 **BF16 "sidecar"(loop-control 权重,~1.32GB,GPU 内热替换 <1ms/110ms)**。654.6 tok/s live E2E(540.9 单流 kernel,+20.9% vs stock)、DeepScaleR blind 59.4%(2× base)、RSIL-v4 只训 sidecar。iter-045 起转向 GH200 vLLM + DSpark v3 Dual 的领域专家(DeFi audit 66.7%→91.7%)。
- 判决:**ADOPT(方法论)+ 互证**。这正是我们"不动量化 backbone、小预算训控制面"路线的独立实现且已经跑通 52 轮迭代——sidecar 热替换+冻结 expert 的范式直接被验证。其 iter 日志(experiments/history.json)是现成的"什么有效什么无效"实验记录,比论文更有操作性。行动:精读其 sidecar 训练循环(RSIL-v4)与 loop-control 权重结构,对照我们 ctrlgate/Muon 设计。

### 10. nib — AMD RDNA3/4 原生 NVFP4 引擎,v0.5.1 统一多 slot DFlash2+DSpark ★
- 链接: https://github.com/Chromadera/nib (12-03 v0.5.1,64★)
- 要点:C++17/HIP,三档 NVFP4 GGUF(NVFP4-Mixed/-23/-All,KLD 0.0048-0.0053)+ PRISM v3(VQ4+LDLQ 3-bit 覆盖)+ ISTA-DASLab GSQ-RCO GGUF。RX 7900 XTX 单流 186.8 tok/s(静态 HIP Graph+DSpark MTP)、262K 上下文 prefill 3,389 tok/s、centroid-damped Quest 稀疏注意力。**12-02/03 新增统一多 slot speculative decoding(DFlash2+DSpark)**。
- 判决:**零件/互证**。AMD 不是目标硬件,但三点可借鉴:(1) 静态 HIP Graph 消除 dispatch 开销的思路与 llama.cpp-inkling2 的 barrier 问题同源——他们测出来单流收益巨大;(2) Quest 稀疏注意力 centroid damping 在长上下文 prefill 的实测;(3) NVFP4-All KLD 仅 0.00529,说明全 NVFP4 化的质量代价有公开参照。

### 11. strata8gb — 第三方把 SQ/strata 谱系移植到 RTX 3070 Ti 8GB ★(记录)
- 链接: https://github.com/itzrnvr/strata8gb (12-02)
- 要点:单文件 Rust+CUDA(NVRTC),用 `Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` + `inkling-dflash2-q4.pack`(注意:**DFlash2 Q4 pack 已在社区流通**),禁 CUDA Graph 的 WDDM 环境。
- 判决:**互证(生态信号)**。说明我们的量化/pack 格式已有外部消费者;无 kernel 可移植价值。

### 12. awesome-inkling — 生态全景目录(情报枢纽)★★
- 链接: https://github.com/deeflect/awesome-inkling
- 新情报摘要(各条独立核实价值):
  - **llama.cpp mainline PR #32694(Mini 集成)/#32695(open looped-arch)**——open looped 架构进上游,意味着上游很快会有通用 looped 支持,fork 的护城河窗口在收窄;PR 定位必须抢在上游固化接口之前。
  - **MLX-Serve v26.11.4**(Zig+24 个 Metal kernel):M5 Ultra 200 tok/s 单流/343 tok/s 16 用户,M4 Max 116 tok/s,M1 Pro 28 tok/s——M 系速度标杆再次上移,且 M1 Pro 28 与我们目标硬件同档可对比。
  - **DankAttn**(Metal 4 Obj-C++/MSL,原生 NVFP4/MXFP8 MoE+W8 attn):M5 Ultra 90.6 plain/212.3 spec tok/s,base M5 32GB 25.8/43.6-46.3 tok/s(128K 装进 32GB)——**又一个 Metal 原生 NVFP4 实现,且数字带 exact-match 校验(256/256)**。
  - **Lanilen/Inkling-2-Mini-Expert-Predictor**(HF):llama.cpp offload 用的 expert 预测器公开 checkpoint——expert 预取/预测方向已有公开 artifact。
  - TML 官方:Inkling-Verify 评测 harness;Miles/SkyRL/tinker-cookbook 三家 RL 后训练管线全公开。
- 判决:**情报源入册**。该目录维护质量高(标注硬件/上下文/测法),应作为后续 wave 的固定扫描入口,而不是每次重新撒网。

### 13. nanoattention v0.3.5/v0.3.6/v0.3.6.1 — 语言引擎无新加速 ★(关闭项)
- 链接: https://github.com/justrach/nanoattention/releases
- v0.3.5(12-01):新增 Parakeet 语音引擎;v0.3.6(12-02):Parakeet 提速 1.45×(36ms/11s 音频);v0.3.6.1:引擎导出为 Zig module + 修 d2_gate logits 竞态(gated forward 的 logits 在 gate 等待期间被覆盖的 bug)。**语言 decode 侧自 v0.3.4 后无新加速声明**;v0.3.3 的 Wave 4-6 M3 Ultra kernel(Q8 DFlash2 preset、unified MMA、pair-tile MoE、T<=8 concurrency)在 wave6 之前未入库,但实际都在 M3 Ultra 带宽前提内。
- 判决:**关闭(本轮)**。语言侧对标结论不变(152 tok/s 不可跨硬件比,mean_step 4.64 才是真标杆)。注意 d2_gate logits race 这个 bug 类型:gate 等待期间 logits 被后续 forward 覆盖——**我们 cb-server-v2/PassComposer 若做异步 gated forward 必须检查同一 hazard**,这是免费的反面教材。

---

## 方向四:NVFP4/FP4 推理生态(PR 定位直接相关)

### 14. vLLM/TRT-LLM 侧 NVFP4 现状汇总 ★★
- vLLM:Inkling-2-Mini day-0 支持 NVFP4 experts(Blackwell/Hopper/DGX Spark),复用 Inkling 2 Small fused kernel;**"open looped arch" 通用化进行中**。社区侧:Intel XPU 插件有 Triton NVFP4/MXFP8 kernel(mgaruccio/vllm-inkling2-xpu)、Ampere 补丁、Spark INT8 draft kernel(sxuff)——即 **NVFP4 dense kernel 在 CUDA 系已多点开花但都是各写各的,无统一上游实现**。
- Metal 侧:NVFP4 原生 kernel 目前公开实现至少四家(TrevorS/llama.cpp-inkling2 的 NVFP4 mat-vec 整字读取、DankAttn、MLX-Serve、Koosh0610/llama.cpp-inkling)——**Metal NVFP4 已不稀缺,差异化必须靠 loop 结构特异性(fusion/pipeline/spec),而不是 NVFP4 kernel 本身**。
- 判决:**互证(定位调整)**。对我们 PR 的含义:卖点排序应是 ①loop-aware 融合与投机流水线 ②spec 精确性证明 ③NVFP4 kernel 只是入场券。

### 15. Fast 4-bit KV-Cache Decoding on Hopper Without FP4 Hardware(2611.30027)★
- 链接: https://arxiv.org/abs/2611.30027 (11-23)
- 要点:无 FP4 硬件的 Hopper 上用软件方案跑 4-bit KV decode——**正是 Apple Silicon 的处境**(无 FP4 tensor core)。
- 判决:**TEST(精读)**。其解量化与计算重叠的调度技巧可能直接回答"Metal 上 4-bit KV 值不值得"的问题;读 kernel 设计章节。

### 16. MXFP4 PTQ 技术交互(2611.32873)/ ZenMargin FP4 attention(2611.39144)— 记录
- MXFP4 for LLM Inference:多种 PTQ 技术(rotation/scaling/gating)交互的系统对照,判决:TEST(量化方法学参考,校准我们 MXFP8 转换的品质边界)。
- ZenMargin:margin-refined two-limb FP4 attention 长上下文。REJECT(长上下文 serving 向,单流 decode 边际)。

---

## 方向五:训练配方(方向5 任务)

### 17. Miles 全参数 RL 配方 — torchtitan+FSDP2+EP,colocated SGLang ★★
- 链接: https://miles.radixark.com/docs/models/thinkingmachines/inkling-2-mini
- 要点:Inkling-2-Mini **全参数 RL**(非 LoRA):torchtitan 后端、FSDP2+expert parallelism、colocated SGLang rollout;**trainer 展开全部 3 个 pass 并端到端反向传播**;Block Attention Residuals 与 loop 是普通 PyTorch module 无需 pipeline 切分。含"healthy run 长什么样"和 quirks 节。
- 判决:**ADOPT(训练侧参考)**。这是公开资料里对 looped MoE 训练工程最完整的一手配方,比我们现有的 Tinker/NeMo 路线更贴工程细节(EP 切分、pass 展开的显存账本)。行动:精读 parallelism/optimizer/checkpoint 三节,对照我们 Muon 管线的内存预算。

### 18. SkyRL / tinker-cookbook Inkling 支持 — 记录在案
- vLLM 官方确认 SkyRL 可做 Inkling RL serving;tinker-cookbook 已支持所有 Inkling 模型的渲染/采样/后训练(含 reasoning-effort 接口)。判决:互证——三家 RL 管线并存说明 looped 模型的 RL 后训练已是常态工作负载,Shallow-Training(wave6 #21)的降本价值进一步放大。
- 社区训练活动:mcxraider/inkling-2-mini-post-training(Singlish SFT+DPO 脚手架,配方未产出)、Franzferdinan51/finetune-inkling-2-mini(Tinker 微调教程)。均无实质新配方,判决:无关/记录。ModelScope/百度魔搭上**未发现** Inkling 训练 kernel(负结果确认);Kaggle 未检出公共 notebook(负结果)。

---

## 汇总判决表(仅本轮新条目)

| # | 条目 | 判决 | 一句话理由 |
|---|------|------|-----------|
| 1 | LoopDelta-TQ 跨 pass KV delta | **ADOPT(先 probe)** | cosine 0.86-0.94 实测坐实跨 pass KV 冗余,推理期直接可用,半天 probe 定方向 |
| 2 | Cache-transfer prefill | TEST | pass 2-3 只算 K/V 投影,TTFT -2×,2-pass 收益打折需实测 |
| 3 | varloop loop_share_cache | 互证+TEST | 官方自证跨 pass KV 可共享,与 #1 互证 |
| 6 | SpecRouter/ReFit | TEST | 多 drafter 按成本路由,正是 PassComposer 缺的调度智能 |
| 9 | hillclimb frozen+sidecar | **ADOPT(方法论)** | 冻结 backbone+小 sidecar 训练范式被独立验证,52 轮迭代日志是现成经验库 |
| 10 | nib(AMD) | 零件/互证 | 静态图消 dispatch、Quest damping、NVFP4-All KLD 参照 |
| 12 | awesome-inkling | 情报源入册 | llama.cpp mainline 正在集成,时间窗口信号 |
| 13 | nanoattention v0.3.5+ | 关闭 | 语言侧无新加速;d2_gate logits race 是反面教材 |
| 14 | NVFP4 生态 | 互证(定位) | NVFP4 kernel 已是入场券,差异化在 loop 结构与精确性 |
| 15 | Hopper 无 FP4 硬件 4-bit KV | TEST(精读) | 与 Apple 无 FP4 tensor core 处境相同 |
| 17 | Miles 全参数 RL 配方 | ADOPT(训练参考) | looped MoE 训练最完整公开工程配方 |

## 执行优先级建议
1. **本周必做:跨 pass K/V cosine probe**(LoopDelta-TQ 复测)。若 cosine>0.8 复现,KV 方向从"TALA/DLA 需训练"翻转为"推理期 delta 编码",对 32GB 带宽瓶颈是本轮最大杠杆。
2. **精读 hillclimb 仓的 iter-000→052 history.json 与 sidecar 训练循环**——52 轮真实迭代记录等于替我们做了两个月消融;frozen+sidecar 与我们 ctrlgate/Muon 路线同源,直接对照。
3. **llama.cpp mainline #32694/#32695 跟踪**——上游接口固化前决定我们 PR 的切入点;TrevorS fork 已 11-26 后静默一周,主线活跃迹象需持续监视。
4. d2_gate logits race 写入 cb-server-v2 设计 checklist(异步 gated forward 的 logits 快照)。
5. 训练侧:Miles 配方精读 + 与 ELGO/Shallow-Training(wave6)组合评估。

## 负结果确认
- 12-01~03 arXiv 无新的 looped+inference 论文超出 wave6 收录(LoopD/Speculative Loop/RIVET 均已在库)。新出 BiLoopFormer(2612.03102)/Looped-WAM(2611.36219)/StepJEPA(2611.40377)均为 vision/机器人/训练范式,REJECT 从略。
- ModelScope/百度魔搭/Kaggle:无 Inkling 训练 kernel/notebook(确认负结果)。
- nanoattention:语言 decode 无 v0.3.4 后新加速;152 tok/s 记录无人复现也无人超越(社区焦点在 CUDA 侧的 4090/Blackwell 数字,不可直接比)。
