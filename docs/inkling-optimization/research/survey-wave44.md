# Wave 44 调研报告（2026-12-01 晚）

调研员：wave 44（deep-research 框架）。范围：LoopCD 开源实现解剖（nanoattention 全文级）+ apple-loopcd-off-the-shelf 负证据细读 + llm.asm baremetal 参考 + 两篇 wave43 未覆盖论文。对照 wave36-43 去重。

---

## 一、nanoattention LoopCD 实现解剖 —— 融合 kernel 设计全文级（★★★ 立即可抄）

来源：`refs/nanoattention/src/mega/inkling2_loop.zig`（ lowering ）、`inkling_ops.metal`（kernel）、`docs/MEGAKERNEL.md`（官方说明）。Apache-2.0 兼容（MIT 实质）。这是目前**唯一在 Apple Silicon 上把 LoopCD 做到近零开销的开源实现**（107.9→152.2 tok/s v0.3.2→v0.3.4 的优化序列中包含此项，6/6 prompt greedy 逐 token 一致）。

### 1. 四种模式与语义精确化
- `--loopcd off|hidden|logits|logits-adaptive`，`--loopcd-omega W`（默认 1.0，**omega==0 与 off 逐 bit 相同**——内置 vacuity gate 先例），`--loopcd-weak-pass N`（1-based，必须 < loop-passes）。
- **weak 捕获点**：pass N 结束时的 hidden +（logits 模式）全部 loop blocks 状态快照。注意 logits 模式的 weak 缓存成本 = count×h 的 blocks 快照 + 一次额外 weak lm_head；hidden 模式零额外 vocab 开销。
- **hidden 模式对比点在 post-core residual stream，进入 coda layer 18 之前**，round=bf16。这是"隐藏态外推"路线：h' = h_R + ω(h_R − h_weak)。非线性尾部（coda+norm+unembed）之后不等价于 logits 对比，但省掉整个 weak lm_head + 大 blocks 快照。
- **logits 模式对比点在 softcap 之后的 vocab logits**——关键正确性细节：**两边都先过 final softcap 再做对比**，不是先对比再 softcap。z' = softcap(z_R) + ω(softcap(z_R) − softcap(z_weak))。我们自己实现时必须照此，否则数值语义漂移。

### 2. 核心工程：unembed 双投影融合（最值得抄的一件）
- `logits` 模式**不重读 unembed 权重**：`mk_bf16_linear_4x2_softcap_loopcd[_vec8]` kernel 一次读入 unembed weight tile，同时算 strong 和 weak 两个投影（`head_softcap_loopcd`）。
- 收益结构：unembed 是 vocab(200k)×h(2304) 的大矩阵，decode 时是内存带宽大头之一。朴素实现两次 lm_head = 2× 权重流量；融合后 **1× 权重流量 + 2× FLOPs**——在 DRAM-bound decode 下近乎免费。
- **对我们 strata Metal 引擎的直接映射**：我们的 lm_head dense kernel 是 nvfp4/int8 量化路径，融合双投影需要量化版 x2 kernel——这是我们 nvfp4 PR 的 `ink_linear_sf4_mv` 的自然扩展（mv1 已存在，双输入变体即可）。LoopCD 的开销论证可以原样借用：**在 weight-read-bound 的 decode 中，双投影融合的额外成本只有 FLOPs，而 M1 Max 的 FLOPs 余量在 decode M=1 时极大**。

### 3. adaptive gating 的精确语义（论文没有的工程细节）
- `logits-adaptive`：w = ω × (1 − (p1 − p2))，p1/p2 是 **strong logits top-2 softmax 概率**。**置信度越高（gap 越大），对比强度越低**——"已经确信就别推"。
- 实现是 64-TG 两阶段 reduction（`mk_loopcd_adaptive_part` + `mk_loopcd_adaptive_apply`）：第一阶段分段并行归约 (m1, m2, z) 三元组（在线 softmax 归并 `mk_loopcd_merge`，numerically stable 的 log-sum-exp 合并），第二阶段合并分段 partials 算 w 再 apply。vocab=200k 单行 softmax 如果串行做会成为一个 decode step 的显著开销——**两阶段树形归约是让 adaptive 模式近零成本的关键**。
- 注意 z 的语义：他们的 z 是 **unnormalized 指数和**（相对 m1 缩放），p1 = 1/z，p2 = exp(m2−m1)/z——不需要先 materialize 完整 softmax。

### 4. 与 spec decode 的交互（警告）
- LoopCD 改变 logits → **draft-verify 的接受判据必须在对比后的 logits 上评估**，否则 acceptance 语义漂移。nanoattention 的实现里 argmax 直接在对比后的 logits 上做（`argmax` op 消费 `logits` 即对比输出），天然正确。我们引擎如果加 LoopCD，verify 路径的 greedy 比较也要用对比后分布——这是集成时的第一个正确性陷阱。
- LoopCD 使 weak pass 状态必须保留 → 与 pass-skip/ctrlgate 的 KV 削减**存在内存账冲突**：logits 模式的 weak blocks 快照恰好是 pass-skip 想削掉的东西。组合路线需要 hidden 模式或者 weak-pass-1-only 快照（pass 1 的 blocks 本来就是第一层产物，pass-skip 削的是 pass 2+）。

---

## 二、apple-loopcd-off-the-shelf —— 负证据边界精确化（★★）

来源：`refs/apple-loopcd-off-the-shelf/`（tchayintr，复现仓库，373 题 Thai O-NET）。

- **未训循环的模型上 LoopCD 救不回循环本身**：Qwen3.5-0.8B/2B base 无循环 35.9/43.2 > 8 loops+LoopCD 34.0/40.5；dense Qwen3-4B-Base 三者持平（57.9/58.2/58.4，McNemar p=0.89）。结论：LoopCD 放大的是**循环方向**，循环本身没收益时它无能为力。不意外，但量化排除了"LoopCD 可以作为非循环模型的免费午餐"。
- **训过循环的 base 模型上多项选择题收益微弱**：Ouro-1.4B/2.6B 上 loop4+LoopCD −0.3/+0.5 点（p=1.00/0.85，噪声内）。论文自己的大数字（AIME 61.9→73.3）**只在 Thinking（推理链）设置**——选择题/短答案场景 LoopCD 收益预期应该压低。
- **对 Inkling 的含义重新校准**：我们关心的场景恰好是（a）长推理链生成（unbound/noloop 主战场），（b）低 bit 量化质量恢复（linger 报告的 Q2/Q3 场景）。apple-loopcd 的负证据**不影响**这两个场景的预期，但提醒我们：MMLU 式选择题 canonical bench 上 LoopCD 提升可能不可测——**canonical 对比 LoopCD on/off 时应该用 GSM8K/math500 推理链任务而非 MMLU**。这是一个 bench 选择的设计输入，写进 canonical-evidence 协议。
- 附带事实：LoopCD 在 8-loop 设置成本 2.6× compute——"half the loops + LoopCD ≈ all loops" 的省算力主张在他们测试的多选题场景**不成立**（half+CD 远低于 full）。再次确认 LoopCD 对我们的价值定位是**质量恢复/提升**而非算力节省——与 wave43 varloop 结论合流：要省算力需要 varloop 基座 + pass 削减，LoopCD 不替代这条路。

---

## 三、KV Replay（arXiv 2611.19446）—— 跨 pass KV 共享的训练时对齐（★★★ 架构级）

来源：Architectures and KV Replay for Depth-Recurrent Language Models（2026-11 末，wave43 未覆盖）。

- 问题陈述与我们完全同构：**深度循环里共享 attention 参数 ≠ 共享 KV**——每个 recurrence iteration 产生自己的 KV states，decode 内存随循环深度线性增长。这正是 Inkling 3-pass 的 KV 账（也是我们 spec-pipeline KV 压力和 pass-skip 主张的根源）。
- 核心方法：**recurrent KV replay**——只有选定的 iteration 写 KV，后续 iteration 复用这些 KV，并且**训练时就用这个拓扑**，让模型学会在共享 KV 下工作。训练-推理拓扑一致，避免 wave39 我们担心的"推理时改 KV 拓扑导致分布外"。
- 次要发现：looped hybrid（recurrent mixer 替代大部分 attention + 周期性 attention anchor）**需要足够频繁的 attention anchors**，性能强依赖 recurrent mixer 选择——对我们 SWA→DSA 改造的设计约束：不能全局替换，要保留 anchor 层。
- 可迁移性：**★★★ 但是训练路线**（远期规划象限）。它是 ctrlgate/pass-skip 的"正统"版本：我们的 pass-skip 是推理时强改拓扑（有质量风险），KV replay 是训练时学会这个拓扑（无风险但要训练）。**组合策略：ctrlgate/pass-skip 做免训练验证，若 margin 数据（q53/q63）显示有收益但有质量损失，KV replay 式微调就是修复手段——这给了训练管线一个明确的高价值目标**。
- 与 Floodgates Appendix B.8 合流：cross-loop KV sharing（verify loops 共享 final-loop cache）精度损失 ≤2 分——**免训练 KV 共享的精度税已有量化锚点**，KV replay 是把这 2 分赚回来的训练方法。

---

## 四、FLT（arXiv 2605.18797）—— 稳定深循环的零参数架构（★★ 远期）

来源：Simply Stabilizing the Loop via Fully Looped Transformer（2026-05，wave36-43 均未覆盖）。

- 问题：loop iteration 增多 → 梯度震荡、residual 爆炸、训练崩溃。baseline looped transformer 深循环训不稳。
- 方法：**Fully Looped Architecture**（recurrent state 暴露给每一层，而非只在 block 边界）+ **Attention Injection**（复用现有 attention 模块控制循环信息流）——零新增可学习参数，12 loops 稳定训练。
- 可迁移性：**★★ 仅远期训练**。Inkling 已经训好（3-pass），FLT 的价值在于：(a) 若未来做 varloop/更深 pass 的自训练（TML-d24-varloop 血统延续），FLT 的 stabilize 机制是训练崩溃的保险；(b) Attention Injection 的思想与 engram/ctrlgate 的注入点设计同族——都是通过现有 attention/gate 结构控制循环信息流而非新造模块，设计上互相印证。
- 对当前路线无直接行动项，归档为训练期参考。

---

## 五、llm.asm baremetal —— 用户点名的 infra 参考，诚实评估（★）

来源：https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os（x86-64 纯汇编 bootable OS 跑 Qwen3-0.6B，27KB kernel，134.9 tok/s @ 16 vCPU EPYC）。

用户要求"参考里面的思路"。诚实评估后的可迁移项有限但真实：
1. **fp16-scale Q8 权重的 dequant 零拷贝绑定**：v2 `.asmbin` 格式用 fp16 scales（v1 fp32 scales 649MB → v2 614MB，省 5.4% 权重流量），权重 zero-copy 映射在 2MiB huge pages 上。对应我们的世界：**量化 scale 的精度选择直接影响 DRAM 流量**——nvfp4 的 microscaling（fp8 scale per-16）已经是这个思想的前沿形式，无需借鉴 asm 版。但教训泛化成立：**权重格式的 byte 数就是 decode 速度**，每一 byte 都算账。
2. **SMP 近线性扩展（1 vCPU 23.7 → 8 vCPU 118.1 tok/s）**：decode 是纯内存带宽+ embarrassingly parallel 的实证。对 Apple Silicon 的映射：M1 Max 的 8 performance cores 在 NEON/AME 路径上同理——但我们走 Metal GPU 路径，此项不适用。对云端 CPU fallback lane（Kaggle CPU 预处理等）有参考。
3. **其余（bootloader、VGA console、SMP 调度器、zero-OS）与 LLM 推理优化无关**，属于系统工程展示。不作为继续投入的方向。
- 结论：**一档（★）。已提取可迁移思想，不值得更深投入。**用户点名要求的调研义务已履行，记录在此防止重复调研。

---

## 六、行动项汇总（按优先级）

1. **LoopCD Metal 集成设计输入**（infra/inference 象限，q-chain 之后）：抄 nanoattention 三件——(a) 双投影融合 unembed kernel（nvfp4 mv 双输入变体）、(b) softcap-then-contrast 顺序、(c) adaptive 两阶段归约。先做 logits-fixed，A/B hidden 模式。canonical bench 用 GSM8K/math500 而非 MMLU。
2. **KV replay 归档为训练象限目标**：q53/q63 margin 数据若证实 pass-skip 有收益有税，KV-replay 式微调进训练规划（与 ctrlgate 数据管线共用）。
3. **llm.asm 封闭**：不再投入。
4. **FLT 归档**：varloop 自训练时的稳定性参考。

## 关键数字速查
- nanoattention：152.2 tok/s Inkling 2 Mini（M3 Ultra 60 核/256GB），LoopCD 模式 off/hidden/logits/logits-adaptive，omega==0 ≡ off（bit-exact vacuity gate）。
- apple-loopcd：Ouro loop4+CD ±0.5 点噪声内（选择题）；未训循环模型 LoopCD 救不回；成本 2.6×。
- KV replay：verify-loop KV 共享精度税 ≤2 分（Floodgates B.8 锚点）。
- llm.asm：fp16 scales 省 5.4% 权重流量；SMP 1→8 vCPU 近线性（23.7→118.1 tok/s）。
