# Survey Wave 40 (2026-12-01) — 非 arXiv 生态专项:社区实现与训练配方

Coverage: nanoattention v0.3.4 前后一周 commits、TensorFold EXL3 PR 5610 + grantoverton
量化管线、Splash 1.7.4 / oMLX 0.8.5.dev1 / MTPLX、NeMo RL Inkling-2-Mini GRPO 配方、
nokeepai Unbound v3.1 / raspy135 noloop v2 / moeru Verre 三个 post-train、
eelbaz Recursive-Self-Improving-Loopers、llama.cpp / mlx-lm 近两周 Inkling commits。
证据性质逐条标注:[官方证据]=作者 README/release/PR 原文 [实现推断]=读代码所得
[未验证行为]=仅有声称、无第三方复现。快照:~/dageno-modelbench/research/wave40-sources/。
判决类别:ADOPT / ADOPT-candidate(带门)/ PROBE / REFERENCE / WATCH / REJECT。

## 头条一:nanoattention 的 152 tok/s 不是 kernel 魔法,是"每 cycle 零 host 往返"

[官方证据+实现推断] v0.3.4 eval(benchmarks/inkling-eval-v034.md):M3 Ultra 上
DFlash2 draft 后 **127-197 tok/s**(任务依赖),base 只有 ~57 tok/s,mean_step
3.5-6.9(token/cycle),speedup 2.2-3.4x,6/6 任务质量 PASS 且 base==draft greedy parity。
我们 strata M1 Max no-spec ~31 tok/s,折算带宽(M3U 819GB/s vs M1Max 400GB/s)后,
**nanoattention 的 no-spec base 与我们基本同档——全部差距在 spec 管线的工程形态**。
拆开看 v0.3.3/v0.3.4 两周内落地的机制:

| 机制 | commit/文件 | 内容 [实现推断] | 可移植性判决 |
|---|---|---|---|
| **single-sync spec pipeline** | a450dcc1 (v0.3.4) | target verify forwardAsync + GPU 单线程 `df_accept_and_prepare`(accept+pipe_state staging)用 `d2_concurrent` flag 编码进**同一 command buffer**,draft KV commit 与下一 block propose 紧随,**每 cycle host 只 wait 一次**;`pipe_state` 让 draft 的 rope/attention/selection kernel 在 GPU 侧直接读 accept 结果。host 事后重算 acceptance 并**交叉校验**(`PipelineStateMismatch` 即报错)——正确性不依赖 GPU 逻辑 | **ADOPT(架构方向)**:这就是 wave34 记录的"decode cycle 作为单个提交单元"的最完整实现。我们的 verify/accept/propose 是多次 host-GPU 往返,改造门:按 pipeline 重排后 tok/s 增益 ≥1.3x。注意 tap 打开时自动降级为非 pipeline 路径(do_pipe 检查 `target.tap == null`),调试/生产分离干净 |
| **ring_cap = window + block_size 的正式正确性论证** | proofs/Speculative.lean | Lean 4 证明 draft KV ring 与 live sliding-window attention 读永不碰撞,18 个 theorem | REFERENCE:我们自己的 ring 设计可以照抄这个容量等式,不需要 Lean,但这个等式本身是免费的安全边界 |
| **D-cut 在线 verify 长度控制** | dflash2.zig DCutState | utility = Σ c^γ(置信度幂次 survival),cost = draft_ms + verify_ms[r](行数相关,EMA α=0.25 在线拟合),argmax util/cost 选 r;γ 按 (pred_acc - actual_acc) 每 cycle 指数校准 clamp [0.25,4];默认 verify 行成本曲线 ratio {0.598...1.000} 是 M3 Ultra 实测起点 | **ADOPT-candidate**:与 wave38 Splash step-cost、vLLM scorer 三方收敛的同一思想,但这是**唯一开源的完整在线实现**(校准公式、置信度→survival 映射、单调性约束全在)。门:在我们 DFlash2 verify 里复现后 acceptance-length/成本提升 ≥10% |
| **早 async flush(dispatch 100/600 阈值)** | 97066bc5 (v0.3.3 Wave 6) | 编码到 ~100 个 dispatch 就把已编码的 command buffer 提交下去,继续编码下一个——**GPU 执行与 CPU 编码 overlap**,这不是减 kernel 而是藏编码延迟 | **ADOPT-candidate**:我们 host encode 在 TPROF 里 ~0.3ms 不是首要瓶颈,但这个机制零成本可借:关键是它解释了为什么他们不需要 megakernel——小 kernel 的 dispatch 成本被 pipeline 化而非消除。与 ExactLoop 结论(batch-1 融合 1.1-1.6x)互补不矛盾 |
| **Metal pipeline/buffer 绑定去重** | 97066bc5,src/metal.m | 连续 dispatch 复用同一 pipeline/buffer 时跳过重复绑定 | **PROBE**:实现细节未知是否已在我们 fork;检查 strata Metal 后端有没有相同去重,没有则照抄(纯胜利,无风险) |
| **LoopCD 双累加器 MMA kernel** | v0.3.1,inkling_fast.metal `mk_bf16_mma_loopcd_direct_impl` | strong/weak 两个 hidden 共享**同一份权重读**、同一 threadgroup tile,两个 simdgroup accumulator 并行,kernel 内直接算 ss 和 ss+ω(ss−sw)(softcap 后)——**权重只读一遍,LoopCD 的额外成本只剩 activation 加载和一半 FMA** | REFERENCE(机制已理解)/ 不行动:LoopCD serving-time 已死的判决不动。但如果哪天 LoopCD 以任何形式复活(训练后对比),这是正确 kernel 形态 |
| **controller_merge_mma:ctrl 门投影融合** | inkling_fast.metal | forget/gain 两个 ctrl 投影一次 dispatch、共享 activation tile 双累加器——ctrl 矩阵 64 宽小 GEMM 的 dispatch overhead 直接减半 | **PROBE**:检查我们 ctrl_* 小矩阵是不是独立 dispatch;是则可借(估算每 token 省 ~50-100 次小 dispatch 的一半) |
| **hybrid dual-table bm=4 grouped MoE** | 97066bc5 | 一次 dispatch 同时发射 quad(1-4 行)和 pair(1-2 行)tile 表,不同量化格式(nv8/mx)消费不同表——零额外 dispatch 覆盖多格式 | REFERENCE:与我们 SQ-10 单格式路径关系不大;EXL3 多 bit 混合时才有意义 |
| **draft 默认 Q8 量化** | a6722f46 (v0.3.3) | `"dflash_quant": 1` 默认开,q8 MMA kernel,6/6 greedy parity 保持 | **ADOPT-candidate**:与 MTPLX draft-only 量化头同族共识:draft 是 verify 的输入、错了只是少接受,draft 侧量化是纯利润。门:draft Q8 后 acceptance 不降(他们实测 parity 6/6) |
| **eval harness 本身** | d8f6542e (v0.3.2) | `tools/nano_eval.py` 零依赖 eval:可执行 verifier 的 coding 题、parity 门(base==draft)、coherence(repetition/tail-diversity)门、CI regression gating | **ADOPT-candidate(方法论)**:比我们 ad-hoc canonical 更完整的"质量+parity+速度"三合一 harness 形态;CI 门 --max-perf-drop-pct 值得抄 |

**nanoattention 总体判决:ADOPT(single-sync pipeline + D-cut + 早 flush 三件套)**。
注意它依然是 batch-1 单序列引擎(README 明说 "focused, single-sequence inference
engine"),并发 serving 不是它的战场——merged-verify/PackLoop 方向的对手仍是
Splash/oMLX。152 tok/s 是 M3 Ultra 数字,不要在内部沟通里直接引用为可复现目标。

## 头条二:TensorFold EXL3 PR 5610 是 SQ-10 的第一个严肃挑战者,但全部证据是自证的

[官方证据,未验证行为] PR 仍 **open、零 merged、作者 grantoverton 自报收据**。
核心声称(同机 M5 Ultra 对比官方 checkpoint):
- **2.58-2.86x decode 加速、prefill 5.78x、内存占用减半**(19.4→9.6 GiB)、加载 1.84x;
- 质量:float64 teacher-forced KLD 0.0591(标准 6 域,top-1 92.58%),但 **agentic long
  32K KLD 恶化到 0.1877**——长上下文质量代价真实存在;
- 0-ULP exactness 叙事需要小心:exactness 是**相对它自己量化 checkpoint 的 bit-exact
  执行**(default-vs-bare、跨 chip、resumed-vs-fresh),**不是与原 BF16 模型等价**——
  EXL3 trellis 2.49bpw + Block-FP8 dense 本身当然是 lossy 的。他们对此诚实(KL 表摆
  在 model card),但"0-ULP"措辞在传播中容易被误读;
- 值得注意的低信号:EXL3 DSpark acceptance 只有 **acc=34/119、28/108**(约 25-29%),
  比我们 SQ-10+DFlash2 的接受率低得多——**激进量化 target 与 draft 的对齐成本在
  acceptance 上显形**,这正是 wave35 "量化错位贡献量"待测问题的又一证据。

[官方证据] grantoverton/Inkling-2-Mini-EXL3 量化管线本身完全开源可复现:
**loop-visit-aware Hessian**(6-17 层三次 visit 的 Hessian 求和后做 per-projection
bit 分配,mcg 单 codebook 2.4931 bpw)+ 两阶段 KL healing(QAT + EXL3 scale 蒸馏,
BF16 teacher 3.27M token,KLD 0.0698→0.0591)+ bundled NVFP4 DFlash2 r3(在量化后
trunk 的 hidden tap 上重训,+ L_cal 置信度校准 + 32K shortlist 99.31% 覆盖)。

判决:**REFERENCE(管线)/ WATCH(PR 状态)/ 不改变 SQ-10 当前路线**。理由:
(a) 质量代价(32K KLD 0.19)对长链推理不可接受,而那是 loop 模型的主场;
(b) acceptance 崩溃信号说明"量化 target + 现成 drafter"组合有系统性对齐成本;
(c) 但两个独立组件值得立即吸收:**loop-visit-aware Hessian 加权**是所有未来 Inkling
PTQ 的正确方法论(与 wave39 LoopQuant/Loopy 学术结论互证),**drafter 在量化后 trunk
tap 上重训**是我们复训线已采纳的同一原则的外部验证。若 PR merge 且第三方复现
2.5x,届时重开评估。

## Splash 1.7.4 / oMLX 0.8.5.dev1 / MTPLX 增量

| 条目 | 判决 | 内容 [官方证据] |
|---|---|---|
| **Splash 1.7.4 SWA KV 即时释放** | **ADOPT-candidate** | Inkling/Flint sliding-window KV 在无请求/检查点引用时立即释放:24GB M6 两并发会话上下文 93K/79K→164K/156K,SSD 写入 -57% 且命中率 93.3%→**99.1%**。我们 CB server 的 KV 生命周期管理直接参照——SWA 层 KV 有界,死掉的 slot 不还内存就是纯浪费 |
| Splash BF16 activations 默认 + `--activations auto` decode 行成本优化 | PROBE | Inkling-2 默认 BF16 activations;12-16 行 decode step GPU 时间 -15%(M5 Pro)。验证我们 activation dtype 路径是否同档 |
| **oMLX #5680 per-request KV lane(0.8.5.dev1)** | **ADOPT(并发 CB 设计既定)** | 并发 decode 时每请求保持自己 KV 位置、不再每次 draft check 后对齐回移:两个 98K 请求并发总吞吐 +30-31%(M3U,greedy/sampling 同幅)。这是 wave34 "batch 内 per-request draft state 推进"的落地证据,我们 CB server 设计的直接输入 |
| oMLX #5304 M1 verify qmv 6/8-bit | PROBE | M1 上 3-4 行 verify qmv 扩展到 6/8-bit 权重——与 SQ-10 dense 部分直接相关,核对 kernel 选择逻辑 |
| oMLX 8-bit affine KV(PR #5755,**未 merge**) | WATCH | rotated-space attention 直接在 int8 codes 上 decode/verify(query 带 key rotation、output 带 value rotation 回),dequant 零拷贝;16 codes/16-byte load;滑动层保持有界窗口。**未 merge、未验证**;且 lossy KV 违反我们 byte-exact 纪律,wave32 flip 3.36% 的教训在先——但"旋转空间内直接算"的零拷贝机制值得记录,若未来 FP8 KV(与 noloop FP8-KV-aware 训练呼应)成标配,这是参考实现 |
| MTPLX | 无增量 | v2.13.3(11-24)后无新 release;wave38 已录 draft-only 量化头与 copy probation,判决不变 |

## NeMo RL Inkling-2-Mini GRPO 配方 —— 训练线直接可借 [官方证据]

(inkling2-small 分支 docs/guides/models/inkling/inkling2-mini.md,快照已存)
**这是目前唯一公开的 Inkling GRPO 生产配方**,29%→65% AIME 的完整记录:

| 配方要素 | 内容 | 对我们 Kaggle/Tinker GRPO 线的可借性 |
|---|---|---|
| 结果 | AIME 25.78%(step0)→64.84%(step100),106 steps;奖励 0.732;**仍有 21.6% truncation**(3,072 响应上限) | 基线锚点:我们的 GRPO 线若达不到 60%+ AIME 就是配方问题不是模型问题 |
| 关键超参 | AdamW lr 1e-6、wd 0.1、betas (0.9,0.95)、5 步 warmup 后 constant;**reference KL = 0**;clip 0.2/0.28 不对称;截断 IS ratio 2;sequence-level loss;rollout 32 prompts×8 responses;T=1.0 top-p=1 | 直接照抄为初始配置。**ref KL=0 + 截断 IS ratio** 是他们为 loop 模型选的稳定器组合 |
| **policy KL 尖峰** | steps 5/6/9 出现 10³-10⁴ 量级尖峰,原因未隔离,但训练 reward 与 AIME 穿过尖峰继续涨 | 预警:我们跑 GRPO 时见到尖峰不必 panic-stop,但要记录;NeMo 自己也没解释 |
| **FP32 敏感张量 refit 纪律** | attention-residual queries、cross-pass queries、router bias 必须 FP32 过 refit,BF16 直接挂;Mini 新增 `middle_cycle_cross_pass_queries`/`_kv_queries` | **直接印证我们 SQ-10/transcode 对 ctrl/router 张量的 FP32 保护决策**——NVIDIA 在训练侧独立踩了同一个坑 |
| EP 并行 | EP8 torch dispatcher 跨 2 节点可用;EP4+activation checkpointing 有 backward recompute mismatch 未修 | 对我们无关(Kaggle 规模),但记录 |
| 长度课程 | Mini 响应比 Small 长(2,234 vs 1,664 tok @step70),早期 61% 撞 3,072 上限丢奖励 | **truncation 是 Mini GRPO 的第一噪声源**:我们的 reward 设计要么放宽上限要么罚长度,否则 1/5 信号白费 |

判决:**ADOPT(配方初值 + FP32 refit 纪律)**,无保留。

## Post-train 三家:noloop v2 的 0.5% 编辑方法是真东西,Verre 无关,Unbound 是 RL 对照组

| 条目 | 判决 | 内容 [官方证据,均未第三方复现] |
|---|---|---|
| **raspy135 noloop v2** | **ADOPT-candidate(方法论,等 q44 canonical)** | rank-8 LoRA(α=16,4.00M 参数)merge 进 **126 个 BF16 attention/位置矩阵**(wq_du/wk_dv/wv_dv/wo_ud/gate_attn/wr_du/attn_sink,L6-L23),Prelude 与全部 ctrl_* 冻结,|ΔW|/|W|=0.0039-0.0052。训练数据 308 条真实多类轨迹(零合成 paste-loop):verbatim loop、早期 spiral、跨轮 tool-call loop、健康对照;关键机制:**最早期 onset 检测(Cycle 2-3)+ 句末标点处 <|end_message\|> 概率地板 target=0.08 + turn-decision masked CE + 合法 AGENT 轨迹的反向 KL anchor(β=18)+ FP8-KV STE fake-quant 训练时注入**。结果:GPQA 78.3→83.8%、HARD answered 14→19/24、thinking 长度 -55%、LEGIT 有意重复 8/8 保留。**方法学核心启示:反 loop 不需要碰 expert/ctrl,attention 矩阵 0.5% 足够——与 eelbaz FP-Solve 的"控制面编辑"互补(一个治 pass-count 崩溃,一个治重复崩溃)。q44 正在判 canonical 表现,本波不改判决,等数据** |
| nokeepai Unbound v3.1 | REFERENCE | Prime LoRA 加训 20 步、奖励闭嘴(罚 thinking 重复+runaway):loop-prone held-out 44.3%→13.6%,但**明确承认不消除 loop**(1.7% 残留)。与 noloop 是同一问题的 RL vs 权重编辑两条路线——noloop 数据更强但两者训练成本差百倍。统计纪律值得抄:paired difference + 95% CI + 明确拒绝无法交叉验证的结果 |
| moeru Verre-26B-Preview-1129 | REJECT(与本项目无关) | 人格/roleplay 后训练 LoRA,无推理优化或 loop 行为内容 |

## eelbaz Recursive-Self-Improving-Loopers —— 真东西,且就是我们的 FP-Solve 外部实现

[官方证据,未第三方复现,但 artifacts 全公开可本地复现] 这个 repo 是把我们项目内
FP-Solve 思路独立做出来并公开的作品(11-26 发布,630 stars):
- **4-pass 崩溃机制的定量解剖**:Layer 17 pass-3 单一方向符号翻转占 pass-shift energy
  75.5%,反馈进 48 个 cross-pass memory gate 后平均 MLP memory gate +0.638→+0.067
  ——**"collapse 是控制面失稳"的第一个 mechanistic 证据**,直接支撑 FP-Solve 修
  control plane 而非全模型的设计;
- **FP-Solve 本体**:168 个 BF16/FP32 张量(48 memory-gate 投影 + attn out + MoE
  router,L6-L17),48 条无标注 prompt,**闭式 null-space Cholesky 求解,353 秒单卡,
  零 backprop 零标签**,pass 间 cosine 0.949→0.972→0.989 稳定到 pass 6,4-pass loop
  率 95.3%→0%;GSM8K 3-pass 93.8→96.9%(是的,**修 4-pass 稳定性还提升了 3-pass**);
- Step 2 自验证 GSPO 四代:+0.35 深度 bonus、每代 192 隐藏题门控、只保留严格增益,
  Inkblot-2-mini DeepScaleR 50→68.8%(3-pass)/70.3%(4-pass,0% rep)。

判决:**ADOPT-candidate(FP-Solve 方法论已被外部独立验证可行,门不变)——但要批判性吸收**:
(a) 其 blind 评测 n=32-300 偏小,DeepScaleR +18.8pp 在 n=64 上 CI 宽;
(b) 5.8 分钟闭式求解 vs 我们路线没有本质冲突——他们做的是**单方向修复一个 pass 数**,
我们的门 B 仍是 Inkling 实测;
(c) **最值得立刻偷的是崩溃解剖方法**:Layer 17 符号翻转定位法(逐方向分解 pass-shift
energy)可以直接在我们的 forced-4-pass collapse 轨迹上复用,半天工作量;
(d) 训练线注意:他们 freeze 全部 24.4B 量化 expert 只动 control/routing——与
wave39 Adaptive-Depth finishing-stage 结论共同把"变 pass 能力"的成本下限拉到了
单卡小时级,**FP-Solve 路线优先级因此进一步上升**。

## llama.cpp / mlx-lm 两周增量

| commit/PR | 判决 | 内容 |
|---|---|---|
| llama.cpp #33062 nvfp4 pass-through(merged 11-27) | REFERENCE | GGUF 内 nvfp4 原生透传工作流(convert --fp8-as-q8 + llama-quantize 按 tensor-type 指定 nvfp4)——**nvfp4 原生读取已成跨引擎共识**(llama.cpp/TensorFold/Splash/我们 nvfp4 PR 四方同向) |
| llama.cpp #33073 Inkling DFlash2(merged 11-26) | REFERENCE | DFlash2 schema 支持进 llama.cpp 主线——wave35 "schema 是事实标准"再添一证据 |
| llama.cpp #33060 CUDA fused conv/depth-mix/loop-controller/L2-clip/situ chains(merged 11-26) | PROBE | CUDA 侧把 shortconv+depthmix+ctrl+L2clip+situ 融合成链——**Metal 侧尚无等价物**,这正是我们 fused intra-layer kernel 的直接参照清单:他们选择融合的五个 op 与我们 ctrl/conv 链重合 |
| llama.cpp #33034 metal: spread short mat-vec lanes over src1 rows(11-25) | PROBE | Metal 短 mat-vec 的 lane 分配优化,通用 decode kernel 改进,核对是否适用于我们 qmv |
| mlx-lm | 无增量 | 近两周无 Inkling/spec 相关 commit——Inkling 生态重心已完全转向专用引擎(Splash/oMLX/TensorFold/nanoattention),mlx-lm 只剩 baseline 地位 |

## 汇总判决表

| 条目 | 判决 | 行动 |
|---|---|---|
| nanoattention single-sync pipeline | ADOPT(架构方向) | strata spec 循环重排为单 wait/cycle,门 ≥1.3x |
| nanoattention D-cut 在线实现 | ADOPT-candidate | 移植 DCutState 校准公式,门 acceptance-加权成本 -10% |
| nanoattention 早 flush + 绑定去重 | PROBE/ADOPT-candidate | 检查 strata 现有绑定去重;早 flush 零风险可上 |
| nanoattention ctrl_merge/q8 draft | PROBE | ctrl 小矩阵 dispatch 计数;draft Q8 门 acceptance 不降 |
| TensorFold EXL3 PR 5610 | WATCH/REFERENCE | loop-aware Hessian 方法论吸收;PR merge+第三方复现前不动 SQ-10 |
| grantoverton 量化管线 | REFERENCE | loop-visit-aware Hessian + 量化 trunk 上重训 drafter 两原则确认 |
| Splash 1.7.4 SWA KV 释放 | ADOPT-candidate | CB server KV 生命周期设计参照 |
| oMLX #5680 per-request KV lane | ADOPT(并发既定) | CB server batch 内 per-request draft state 设计既定输入 |
| oMLX affine8 KV #5755 | WATCH | 未 merge;lossy 纪律不变,机制记录 |
| NeMo GRPO 配方 | ADOPT | lr1e-6/refKL0/clip0.2-0.28/TIS2 初值;FP32 refit 纪律印证;truncation 预警 |
| noloop v2 方法 | ADOPT-candidate | 等 q44 canonical;方法论(126 attn 矩阵 0.5%、句末地板、反向 KL anchor)记录 |
| Unbound v3.1 | REFERENCE | RL 路线对照;统计纪律(paired CI)可抄 |
| Verre | REJECT | 无关 |
| RSI-Loopers/FP-Solve | ADOPT-candidate | Layer17 符号翻转解剖法立即复用;FP-Solve 外部验证,优先级升 |
| llama.cpp nvfp4/DFlash2 | REFERENCE | 生态共识确认 |
| llama.cpp CUDA 五op融合链 | PROBE | 我们 fused kernel 的 op 选择参照 |

## Top-3 行动项(按 收益×成本倒数×耦合度)

1. **single-sync spec pipeline 重排(nanoattention 架构移植)——本周**。
   把 verify/accept/commit/propose 编码进单 command buffer、每 cycle 一次 host wait。
   这是 nanoattention 从 ~57 base 到 ~150 tok/s 的全部秘密(2.2-3.4x 里 spec 本身只
   提供 mean_step 4-6 的理论上限,host 往返消除决定能达到上限的几成)。我们当前
   架构的 host 往返次数直接决定了能不能吃到 DFlash2 的 acceptance。先做的是
   instrumentation:数一遍我们现在每 cycle 几次 host-GPU round-trip。
2. **D-cut 在线 verify 深度移植——2-3 天**。
   DCutState 是唯一直接可读的完整实现(survival 幂次曲线、成本 EMA、γ 在线校准),
   与 Splash 启动实测 step-cost、PackLoop EOQ 三方收敛。固定 block-size 已被三方
   证据判死,晚做不如早做。门:acceptance-length 加权成本改善 ≥10%。
3. **FP-Solve 崩溃解剖复用(RSI-Loopers 方法)——半天**。
   在已有 forced-4-pass collapse 轨迹上做 Layer-17 逐方向 pass-shift energy 分解,
   验证 Inkling 的 collapse 是否同样是单方向符号翻转主导。是,则 FP-Solve 闭式修复
   的目标函数有了 mechanistic 依据(修 flip 方向而非全矩阵);不是,则 collapse
   机制分层,需要重新想。无论哪个结果都值钱,且零训练零风险。

## 覆盖范围与未决 gap

覆盖:nanoattention commits 至 f90a5e83(11-30)、TensorFold PR 5610 全文、
grantoverton 管线 README、Splash 1.7.4、oMLX 0.8.5.dev1 + 11-24 后 commits、
MTPLX release 页、NeMo RL inkling2-small 分支 mini 指南全文、Unbound v3.1/
noloop v2/Verre 模型卡、RSI-Loopers README、llama.cpp/mlx-lm commit search。
未覆盖/未决:(a) nanoattention 未见对 48 次 visit 全 schedule 的 fused 实现细节
——decode 时 pass 间 kernel 复用程度未读透(inkling_fast.metal 318KB 未全读);
(b) TensorFold PR 5610 无 maintainer review 记录可查(PR 评论区未扫);
(c) alesha-pro/maya-inkling-mini(RT3090 131-231 tok/s)、synchopate/llama-modchip
(CPU 推理)、MiaAI-Lab DGX-Spark 三个 CUDA/CPU 侧生态未扫——与 Apple Silicon 线
无关但可能影响量化共识;(d) moeru Verre 训练配方博客(blog.moeru.ai)未读;
(e) HF API 直连不稳,本次全程走系统代理(7897),lastModified 字段部分缺失。
