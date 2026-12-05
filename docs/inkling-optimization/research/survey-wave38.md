# Survey Wave 38 (2026-12-01) — 非 arXiv 生态专项扫荡

Coverage: Splash / oMLX / mlx-lm / llama.cpp changelog (2026-11 起) / nanoattention v0.3.4 之后增量 /
linger / TensorFold EXL3 / HF Inkling-2-Mini 新发布 / vLLM·SGLang KV+spec 工程动态。
快照在 wave38-sources/(源码文件、release notes、commit log、HF README、vLLM PR JSON)。
判决类别:ADOPT / ADOPT-candidate(带测量门)/ WATCH / REFERENCE / DEAD。

## 头条:三家生产引擎在同一周收敛到同一个架构

megakernel-zoo 的 merged-verify(copy/n-gram proposals 与 draft rows 共用一次权重读取的
verify pass)在 wave37 还是"一个 repo 的测量证据"。wave38 扫荡发现 **Splash 1.7.0、
oMLX、MTPLX 三个独立生产引擎都在 11 月中下旬上线了这个架构**,且各自给出了互不相同、
可交叉验证的调参数字。这把它从"candidate"升级为事实标准,我们的 CB server merged-verify
路径不再是选择题。

| 引擎 | copy proposal 规则(实测调参) | verify 宽度 |
|---|---|---|
| Splash 1.7.0 (incoai, C++/Metal) | prompt 内最长重复出现作为 chain,与 draft tree 并排;每 cycle 的行数由启动时实测的 step cost 决定 | tree 每 lane ≤16 rows,单次 decode forward |
| oMLX (jundot, Python/MLX) | 3-gram 索引,最长 ≤64 token 回溯匹配,进入门槛 12 token(TensorFold 用 8,实测 8-11 接受率不如 MTP chain);候选上限 32 次出现;连续 4 次 miss 静默 8 cycle;verbatim 整段重复时放宽到 15 token | Qwen4-Exp/Inkling 16 rows,GLM-5.3 8 rows(sparse cache 无法回滚更长) |
| MTPLX 2.13.3 (youssofal, MLX) | copy_draft.py:probation 前缀宽度平滑步进 8-row tiles,不锁死 partial-copy 编辑边界;实测 rewrite_copy +43.9% (87.2→125.5 tok/s, M5 Max),coding_repeat +16.8% | fast step ≤32 rows,每行 bit-exact 等于单行 |

关键交叉验证点:三个引擎都独立发现 **8-12 token 匹配门槛** 比 megakernel-zoo 的 ≥5 更稳
(oMLX 注释明说 "8-11 token matches accepted fewer tokens than the MTP chain they replace")。
megakernel-zoo 的 ≥5 结论是在 B200/M5 Max 自然文本上测的;oMLX 的 12 门槛是在 agentic
长上下文流量上测的。**我们的流量(bigram 重复率 41.8%)更接近后者,初值取 10-12,
用 tap 数据扫一遍门槛再定。**

## 判决表

| 条目 | 判决 | 行动 |
|---|---|---|
| **oMLX `m1_verify_qmv.py` — applegpu_g13 (M1/Pro/Max/Ultra) 专用多行 verify qmv** | **ADOPT,本波最高优先级** | 直接回答我们 verify 边际 ~5.7ms/row 物理下限之外的 5-9ms 利用率空洞:stock MLX 对 M=2..4 逐行重跑 qmv(线性增长),oMLX 的做法是 lane 把权重解包一次、M 行在寄存器里流过同一 unpack tile——权重读一次服务所有行。实测 M1 Max 4-bit rows 2-4 +9/+16/+13%,5-bit rows 2-3 +17/+26%。编译期移位生成 5/6/8-bit unpack,fp32 累加,gating applegpu_g13 only。**这正是我们 is_apple10=False 的 M1 Max (Apple7/g13) 的目标 shape**。port 到 strata Metal:`ink_moe_plan` 已按 expert dedup,counting-sort 后的 verify rows 共享权重流;此 kernel 思路用于 dense attn trunk + unembed verify rows。行数门:M=2..4 有效,M≥5 回 sg8 类 kernel——与 D-cut 深度截断天然互补(浅 verify 正是 M1 的最佳区间) |
| **oMLX/MTPLX/Splash context-copy merged-verify(见头条)** | **ADOPT(架构既定),实现取 oMLX 参数初值** | CB server 的 merged-verify 设计参照 oMLX `context_copy.py`(3-gram 索引、20-bit 打包 key、numpy stable-sort 离线索引 + dict 增量、rebuild 3ms/44K token、quiet 规则)。注意 oMLX 的 wide-window 条件:"copy proposes 15 when the tail repeats the source verbatim for the whole 64-token match AND the previous copy was accepted whole"——宽窗口只给 verbatim 运行,普通重复保持 7。这与我们 copy-proposal 命中集中(顶序列 44% steps、proposal 几乎总是满长)的实测分布吻合 |
| **oMLX batched Lightning MTP + ragged KV rollback (#5680, 2026-11-28)** | **ADOPT-candidate(门:我们 CB server 多 slot 场景 verify 占比)** | 批量 spec decode 的核心工程问题:各行接受不同数量 draft 时,不移位短行 KV 让全行对齐,而是让每行保留原位、按 per-row tail 提前结束;flash decode kernel 按行读取 end(RAGGED),tail 过 8 / 行加入离开 / kernel 不支持时才重对齐。这是我们 multi-slot CB server 的直接参照——我们的 M>1 batched-decode 数值偏差问题(wave 既有记录)与此正交,但调度层的 ragged 处理可直接借用 |
| **Splash 1.7.0 每-cycle 行数由启动实测 step cost 决定 + draft 与 host 编码 overlap** | **ADOPT-candidate(门:TPROF 成本模型拟合)** | "A cycle's rows follow the step costs the start measures for its model and Mac" + "draft runs while the host builds the target's command: 0.3-0.5ms less a cycle"。我们的 TPROF 已证明 host encode ~0.3ms 不是瓶颈,但 **逐行成本曲线拟合**(cost per row × rows vs acceptance probability)正是 D-cut 在线深度控制的引擎侧版本——vLLM #70303(下)在 scorer 侧做同一件事。三方收敛:深度/行数应该是测量驱动的在线量,不是固定常数。诚实记录反例:Splash 1.7.0 在三个 cell 更慢(0.973-0.988×),全是 cycle 行数超出实际收益——cost model 必须有保守回退 |
| **vLLM #70303: D-Cut predecessor surprise 并入在线 acceptance estimator(AngelSpec D-cut 正式进入 vLLM)** | **REFERENCE(我们是 D-cut 的源头生态位)/ WATCH 落地数字** | D-Cut 核心思想(前驱 surprise 加权)以 strict-lossless、scorer-only 形式进 MRV2 在线估计器,2×2 Schur Newton 联合拟合,零用户参数。验证我们 D-cut confidence truncation(training-free)的方向已被主流 serving 栈接受。行动:我们 SQ-10 tap 重训完成后,D-cut 门槛直接参照 vLLM 的 online-fitted γ 而不是手调常数 |
| **nanoattention f90a5e8 (v0.3.4 之后唯一增量):d2_gate arena hazard + auto-disable** | **ADOPT(协议修正,非性能)** | 他们的 single-sync DFlash2 pipelining 遇到与我们 dn-spin wedge 同族的问题:gate kernel spin 等待 + Metal hazard 追踪。修复两方面:(a) mk_d2_gate_packed 保持 arena 顺序(不用 d2_concurrent),让 Metal 能追踪 RAW hazard——gate buffer 与 arena 都作为 dispatch 参数传入;(b) 运行时自动降级:redo≥2 或 slow streak≥3(高 spin 计数或 wall-time 超 ungated 1.45×)则永久关闭 gate 回退非 gated decode。**这验证了我们的 park/handoff 判断,并补充一个我们没做的工程件:自适应熔断**。行动:strata 侧若重做 fused/single-sync 调度,照抄 isSlowGatedToken/shouldDisableD2Gate 的阈值逻辑作为初值 |
| **MTPLX draft-only quantized vocabulary head (96ddca7)** | **ADOPT-candidate(门:draft 头量化后 acceptance 不降)** | MTPLX_INKLING_DRAFT_HEAD_BITS=4/6/8:给 dense BF16/FP16 unembed 单独建一个 affine 量化副本,只用于 draft proposal scoring,target unembed 完全不动。与我们 s5k draft copies 同思路但他们做到 unembed 级别——我们 SQ-10 unembed 是 358MB/token 第二大字节流,draft 侧若只用 4-bit 副本,draft 成本大降而 verify 精度不受影响(verify 用真 unembed)。注意他们与 megakernel-zoo 一致的结论:target never sees draft-only copies |
| **MTPLX expert_fusion.py — fused native routed-expert block,bit-exact 证明框架** | **REFERENCE(方法论)/ 部分 ADOPT(panel product)** | 41 个 graph primitive/visit 压到 4 kernels/8 primitives,同时保持 class-A bit-exact(每值在 model.Experts 舍入处同样舍入、同序)。两个可移植点:(a) **ProofCache 按 (format,dtype,route,width,geometry) 特化逐一举证——stock body 与 fused path 在真实调用行上跑、bit 对比,mismatch 则该特化永久回退 stock**。这正是我们 iron rule(byte-identical)的工程化模板,比全量回归测试便宜得多;(b) MXFP8 专家的 panel product:每个 expert 对其所有 pair 读一次而不是每 pair 读一次(prompt 段)。注意他们 preserve MLX sigmoid/fast-math 差异的做法说明 bit-exact 是可以工程达成的,不是放弃性能的理由 |
| **Splash 1.7.4: SWA windowed K/V 只在被读时存活 + SSD cache 分级** | **WATCH(我们 4K ctx 不 binding)/ REFERENCE 长上下文路线图** | Inkling SWA-1024 层的 K/V 只保留窗口内、无人读即释放:24GB M6 上下文容量 160K→168K tokens,双会话 93K/79K→164K/156K。SSD 写入降 2.3-4.7×。对我们:KV=1184-1264MiB/64slots 的容量问题在 slots 数而非 ctx 长,但 SWA ring 本身是 1024 深——Splash 证明窗口外 K/V 可以立即释放且无重算(teacher-forced logits 相等)。若未来 CB server 上长 ctx,这是确定语义(等价性已由他们验证)下的纯容量优化 |
| **Splash 1.7.x: cached GDN/recurrent states int8 编码 (block-32 + bf16 scales)** | **WATCH** | 46.9MiB vs 152.6MiB per state(3×),恢复后输出可在 near-tie 处分叉。我们有 shortconv states;int8 cached states 只在持久化/多会话场景有意义,优先级低 |
| **llama.cpp Metal (2026-11): #33189 短行 softmax/sum_rows 每线程一行** | **ADOPT-candidate(门:我们 attn kernel 行宽分布)** | softmax 对 ≤8 列的行用整 threadgroup 是浪费;改为每线程一整行:M5 Max 上 3.4M×4 行 softmax 2725→198μs(14×),Hy4-flash Q2_K_XL decode 25.4→31.7 tok/s @4K。**这个 kernel 形状(行数多、行长短)正是 attention sink/relbias/低维 reduction 的形状**;检查我们 strata metal 里 softmax/partials 类 kernel 是否同样按 threadgroup-per-row 浪费 |
| **llama.cpp #33175: fused 节点并发检查只看最后一个节点导致 topk-MoE 竞态** | **REFERENCE(协议教训)** | TOPK_MOE 同时写 argsort ids 和 routing weights,中间输出对内存范围分析不可见,fused topk 与写其输入的 router MUL_MAT 并发,首个 token 路由非确定。与 nanoattention f90a5e8 的 arena hazard 同族:**fused/MoE 调度的 hazard 必须声明全量中间 buffer**。我们 ink_moe_fused_sk23 审计已覆盖 done[]/park slots,但此例提示复核 router→topk 边界 |
| **llama.cpp moe-cache 跨后端 expert 选择 (#33133) 提到 inkling_loop** | **WATCH** | llama.cpp 已支持 inkling_loop + MoE cache,但 expert 跨后端选择时 copy 崩溃修复中。说明 llama.cpp 的 Inkling 支持在多卡/层切分路径仍不完整;单机 Metal 用户不受影响。跟踪即可 |
| **TensorFold EXL3 Inkling 2 (06e3c7f5 等, 2026-11-21/24)** | **WATCH(CUDA-only,无 Metal 件)** | exl3 CUDA grouped expert kernel 加了 Inkling softcapped SwiGLU 作为 gate/up epilogue,32-member tiles,按宽度分 launch。全是 CUDA;`zig/kernels/metal` 下无 exl3 文件。EXL3 对我们的意义是 NVIDIA 侧格式竞争,grant-ai/Inkling-2-Mini-EXL3 (HF, 1150 downloads) 生态存在但 strata Apple Silicon 路线无关。另有共享 DSpark lane host / kept-state walk 重构(11-23/28),偏内部 |
| **HF: fritskarl Unbound-v3-Fast-pi-Strata-SQ20** | **REFERENCE(验证 SQ 格式生态位 + DFlash2 端到端数字)** | 直接证据:Strata SQ-20(byte-exact repack) 在 RTX 5060Ti 16GB COMPACT+DFlash2 = 116-117.7 tok/s vs llama.cpp IQ3_M 61 tok/s;`--kv k8v4` 118.5。同时证明 SQ 高比特(NVFP4/MXFP8 native)在 byte-exact 前提下比 IQ3_M 更快——支持我们 SQ-10 native-format 读取 PR 方向。该 repo 还组合了 Unbound v3 + Lucebox Fast(half thinking)+ pi LoRA 三件套 |
| **HF: harness-hub/Inkling-2-Mini-pi-adapted (GRPO LoRA)** | **REFERENCE(RL 配方证据)** | TRL async-GRPO LoRA:Terminal-Bench 2.1 @1h 44.2%→56.9% (+12.7),工具调用 -22/-33%,输出 token -38/-40%,@4h 不显著(+3.0±4.7)。与 Unbound v3 "reward done-ness" 同族证据:**效率型 RL(少 tool call、少 token)在固定时间预算下转化为 bench 分数**,且不需要智能训练。对我们 tinker/GRPO 远景线的配方输入 |
| **HF: Honkware MATE 8.3GB/13GB (cptc-tqir mixed-bit + r4kv)** | **WATCH** | 2.50bpw 混合位 + 4-bit K/2-bit V KV:WT-2 PPL 5.813 (+0.382)、KLD 0.1201、Top-1 86.78%。MATE 引擎是新生态位;KV2B(2-bit V)在此落地但带 PPL 代价(+0.382 不算小)。对我们 iron rule(greedy byte-exact)而言 lossy KV 不可用于默认路径——保持 wave 既有 KV2B 判决:不进默认,但 LoomKV 式 lossless 才是正解 |
| **vLLM KV compression RFC #69439 / PR #69441+69528 (Mooncake P/D)** | **WATCH(LoomKV 落地前奏)** | opt-in KV 压缩进 Mooncake P/D transfer + storage tier,Phase I API contract RFC 阶段。LoomKV 本体(2611.32954)在 vLLM/LMCache 均无落地 PR——wave37 判断维持:lossless KV 压缩方向正确但尚无生产件可抄,继续 watch。对我们 4K ctx SWA-bounded KV,优先级仍低 |
| **mlx-lm releases** | **DEAD(无增量)** | v0.32.x 系列 2026-10 后无新 release;MLX 生态的 verify/spec 创新已全部转移到 oMLX/Splash/MTPLX 三家下游引擎。mlx-lm 本身只是 base runtime |
| **linger (simplexai-labs) 11 月增量** | **DEAD for kernels / REFERENCE for 生态** | 确认 linger 本体是桌面 agent 产品,LoopCD 数字确为谣言(wave37 已判)。11 月真实增量:PolyStrata(simplexai-labs 的 MoE 引擎) v0.2.20-poly.6 支持 Inkling 2 Mini,专家 GPU/RAM/SSD 三级 tiering(125B on 12GB 卡,45.5 tok/s RTX 3060);Model Autopilot 推荐表把 Inkling 2 Mini UD-IQ3_XXS/Q4_K_M 列为 24/32GB Mac 首选。无 Metal kernel 可取,但 expert tiering 的 hot-experts-on-GPU 策略与我们 expert offload 讨论相关——oMLX #5634/5671 同方向(stream oQh routed experts, Ling checkpoint expert offload) |
| **AMD Loom (ROCm hrx-system) Inkling 支持** | **DEAD(平台无关)** | Strix Halo 专用 .loom 包,ROCm-only |

## 交叉主题:本波改变了什么

1. **merged-verify(copy+tree+draft 一次权重读取)从 candidate 变事实标准**:三家独立生产引擎
   收敛,参数互相印证。我们的 CB server 设计应直接以 oMLX context_copy + Splash tree-cost
   模型为参照,megakernel-zoo 的 ≥5 门槛被 oMLX 实测修正为 12(agentic 流量)。
2. **M1 Max (applegpu_g13) 有专用的 verify kernel 形态**:oMLX 实测 M=2..4 unpack-once
   multi-row qmv 正收益,M≥5 反而负——**浅 verify(M2-4)+ D-cut 深度控制是 M1 的甜点区**,
   不是 M3 Ultra 那样的深 verify。这直接修正我们对"verify 行数越多越好"的潜在假设。
3. **bit-exact 与性能不冲突,但需要证明框架**:MTPLX ProofCache 的 per-specialisation 举证
   模式(真实调用行上 stock-vs-fused bit 对比,失败特化永久回退)是我们 iron rule 的正确
   工程化,值得照抄到 strata selfcheck 体系。
4. **Hazard 类 bug 是 fused 调度的共同敌人**:llama.cpp #33175(中间输出不可见)、
   nanoattention f90a5e8(arena RAW + spin 熔断)、我们 dn-spin wedge——三个独立案例同族。
   任何新 fused kernel 的验收必须含:全量中间 buffer 声明 + spin 上限 + 自动熔断回退。
5. **D-cut 已被 vLLM 主流化(#70303)**:我们不再需要自己证明这个方向的合法性,
   参数直接参照 vLLM online-fitted γ。
6. **SQ 格式(byte-exact native repack)生态验证**:fritskarl SQ-20 端到端 116 tok/s
   (RTX 5060Ti)证明 native-format 路径又快又无损,支持 nvfp4 PR 读 native 而非 transcode。

## canonical bench 协议覆盖检查

对照 community-bench-protocols.md(2026-11-30 版),本波新出现的协议件:
- **Splash 的 cost-model 校准协议**:首次启动测量 step cost、重复测量偏差 >20% 则丢弃重测——
  我们 canonical bench 目前没有"校准测量本身的有效性门",值得加(wave34 swap noise ±40%
  教训的同族)。
- **oMLX/MTPLX 的 copy-heavy 流量专门 bench**(rewrite_copy_t1、coding_repeat_t2):
  我们的 canonical 是 uniform agentic 流量,copy 命中率 0.9% steps——若 merged-verify 上线,
  需要加一个 file-edit/rewrite 场景的 canonical cell,否则 copy 通路的收益在 canonical
  里隐形(这正是 megakernel-zoo 与 nanoattention ngram 结论冲突的根源:流量构成不同)。
- MTPLX 的温度分层验收(原生温度 exact rejection sampling vs greedy-only)提醒我们
  canonical 目前是 greedy-only;社区已在 temp 1.0 上验收 spec decode,差距值得记录但不必追。
