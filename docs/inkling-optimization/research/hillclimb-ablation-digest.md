# inkling-loopcd-hillclimb 52 轮迭代消融精读报告

- 侦察日期:2026-12-03 · 侦察员:deep-research 子代理
- 仓库:`lmvdz/inkling-loopcd-hillclimb`(GitHub,2026-11-27 起,iter-000→iter-053 共 54 条记录)
- 分析对象:`experiments/history.json`(505 KB 完整迭代日志)、`PLAN.md`(interleaved A/B 实验账本)、`THEORY.md`(实测硬件天花板)、`RESEARCH_COMPENDIUM.md`、`README.md`、`docs/VRAM_AND_KERNELS.md`
- 分析方式:纯静态精读,未跑任何 GPU;全部数字均为其日志自述值,未经我方复测
- 一句话定位:这是社区在 RTX PRO 6000 Blackwell 上对同一模型家族做的 **6 天 54 轮全记录爬山**,等于一份公开的"什么有效/什么无效"消融数据库

---

## a. 速度/质量收益排名与 Pareto 前沿

### 速度侧,按单步贡献排序(全部实测于 RTX PRO 6000,96 GB GDDR7,实测带宽 1,460 GB/s)

| 排名 | 改动 | 收益 | 证据(iter) |
|---|---|---|---|
| 1 | **换模型权重**(stock → Derisked/Inkblot) | 447.5 → 524.8 tok/s(+17%),纯权重差异:Derisked 去掉 runtime ablation dot-product、code 接受率 2.58→3.79 tok/verify | iter-009 |
| 2 | **v12 MoE kernel 对**(Late-PDL TPB=4 moe_up + BF16-ybuf barrier-halved moe_down) | unguided 535.9 → 540.9(+4.94),LoopCD 508.7 → 514.1(+5.41);moe_down 延迟 -11%~-14.2%,**100% bit-exact** | iter-019, THEORY.md |
| 3 | **draft-shortlist 24576**(draft LM head 字节 -25%,32K→24K) | 502.7 → 508.8(+6.1),且接受率不降反升 | iter-013, PLAN.md #4 |
| 4 | **DFlash2 外部 drafter**(0.99 GB,tau 4.97) | 673.5 tok/s @R3 c=1(+50.5% vs v12),867.9 @R2——**单轮最大速度杠杆,但属于 drafter 替换**(配对推算值) | iter-025 |
| 5 | **DSpark v2/v3 drafter 对齐训练**(HSM+HSGD,54 个 BF16 tensor,0 backbone 改动) | tau 2.57→6.26(+144%),实测 decode +25.2% @R3 | iter-037/038 |
| 6 | spec threshold 调优(0.70→0.86/0.90) | 小幅正收益,需按模型重扫 | iter-004/012 |

**关键结论:单流 decode 的 Pareto 前沿 = 模型权重选择 > drafter 质量(tau)> kernel 微优化。** kernel 一路从 v1 爬到 v12,unguided 仅从 535.9 到 540.9(+0.9%),而 drafter 替换一次性 +25~50%。作者在 PLAN.md 里明确宣布 kernel 爬山在 61% 带宽利用率处 plateau:"further gains >2% would require architectural changes outside single-GPU inference tuning"。

### 质量侧(Blind DeepScaleR n=64,base=29.69%)

| 排名 | 改动 | 收益 | 证据 |
|---|---|---|---|
| 1 | **换 Inkblot-2-mini 权重**(rse_looper FP-Solve+GSPO 训好的 loop-control) | +18.75pp(29.69→48.44) | iter-014 |
| 2 | **8K Long-CoT 原生 R4(4-pass)** | 再 +7.8pp → 56.25(1.89× base) | iter-022 |
| 3 | **RSIL-v4 全 8K chunked-logprob KL-GSPO**(只训 sidecar) | → 59.38%(2.00× base),GPQA +6.25pp,Logic 100% | iter-027 |
| 4 | 多 pass 投票 vote_R3_R4_R5 | 51.56%(独立 +21.87pp) | iter-020 |
| 5 | LoopCD 本身 | 深度审计任务 +12.4pp,但**短任务负收益**(见 c 节) | compendium §7A |

**Pareto 要点:质量收益几乎全部来自"loop-control 子空间训练 + 更深 pass + 更长 CoT",速度收益几乎全部来自"drafter + kernel"——两个杠杆正交,可同时拿。** 54 轮里没有任何一轮需要动 NVFP4 expert。

---

## b. 被回滚/失败的尝试(负结果,每条都值钱)

| 失败 | 现象 | 根因/教训 | iter |
|---|---|---|---|
| **2-pass + LoopCD-Logits** | 514.7 tok/s(+15%!)但 capability 44/44 → **7/44** | Inkling-2-Mini 是**固定 3-pass 训练**的(与可变深度 Ouro/Huginn 不同),砍 pass 产生 reasoning loop。速度的免费午餐是幻觉 | iter-008 |
| **verify width {2,3,4,8}** | 485.7(-5.1 vs v8) | {2,4,8} 更优——宽度 3 不匹配 tile 对齐,launch 几何开销增加 | iter-011 |
| **draft-shortlist ≤20480** | -2.7 ~ -38.9 tok/s | shortlist 砍太小直接掉接受率,24576 是甜点(字节 -25% 且接受率更好) | PLAN.md #1-3,8-10 |
| **DOWN_PAR=3 / HEAD_SPLITK=4,12** | -3.8 / 噪声内 | 864 threads/block 寄存器+SMEM 压力掉 occupancy;splitk 已最优 | PLAN.md #5-7 |
| **RSIL-v3(2048-token 截断 backward)** | gate +2.08pp 但 blind 8K **-3.13pp**,冠军未易主 | backward 截断剪掉了 4K-8K CoT 的推理尾巴;教训:**训长 CoT 必须全序列 backward**(v4 用 512-chunk checkpointed lm_head 解决,19.8 GB→0.4 GB logits) | iter-024→027 |
| **180-scalar LoopRes+CMM-Sink SFT** | R3/4/5 全面退化(65.0%→53.0% @R5),FPR 飙到 100% | **微小标量 SFT 在高 pass 深度会灾难性漂移**——零训练 damping+LoopCD(+15.5pp)严格优于它 | iter-039 |
| **HiP-SSA 零训练稀疏注意力(center-radius tree)** | 32K 省 1.6 GB 但 needle 1/6 vs dense 6/6,还更慢 0.77× | 无训练的稀疏注意力在长文检索上不可行,必须训 block indexer(后来的 KL-Lightning 1.584MB 训练版才 100% 通过) | iter-050/053 |
| **Layer-5 通用压缩总线**(源码压成 K 个向量喂 layer-5) | 8/8 臂全部 50.0%=无上下文 | attention residual 直接把 L0-4 送进 looped core,layer-5 覆写根本到不了循环核——**架构决定的死路** | iter-048 |
| **QLoRA 编辑量化 expert** | 严格劣于 BF16 子空间(破坏 NVFP4 grouped-MM,merge 重量化损伤,严重减速) | 对 NVFP4 MoE:**永远不碰量化 expert** | compendium §6 |

---

## c. LoopCD 在他们栈里的真实作用 —— 与我们 GSM8K 掉分实测的交叉验证

**机制确认**:LoopCD = 跨 pass 对比解码,用 final-pass logits 减 pass-1 logits(arXiv:2610.02185),alpha/strength 0.35-0.5。他们的 kernel 化做到 14.1 µs,开销从 v4 的 -10.9% 一路压到 v12 的约 -5%(514.1 vs 540.9 unguided)。

**质量作用的完整证据链**:

1. **深度/审计任务正收益大**:深度 API 审计 +12.4pp(compendium §7A);agentic bench +0.13 净增,**核心机制是消除"无限重读 32K 瘫痪循环"**(no-patch 12/27→3/27);R4+LoopCD +4.69pp(iter-021);LoopCD-Logits 0.50 在 severity triage 80.0%(iter-037)。
2. **短/直接任务负收益,作者明确披露**:"hurting short direct triage"(compendium §7A 原文);收益是 modality-selective 的。
3. **工程结论:per-request 可开关,不是全局默认**。他们专门推动 Hyperflare PR #505 request_scalars 让 LoopCD alpha 变成逐请求参数,配 task-adaptive reasoning effort(0.0/0.2/0.7,**绝不默认 0.9/max**——max 会 collapse 到 0.31,31% no-patch)。

**与我们"机制对但 GSM8K 掉 3.4pp"的交叉验证结论:完全一致,且他们是主动设计而非缺陷**。LoopCD 是深度推理放大器:长链任务抑制循环复读(+12pp 级),短平快任务引入对比噪声(-3~-5pp 级)。判决:**LoopCD 必须做 per-request/per-task 开关,默认关或仅深度任务开;我们的 GSM8K 掉分不是实现 bug,是机制本身的任务选择性**。他们在 iter-008 还证明了一件事:LoopCD 救不了砍掉 pass 的模型(7/44)——pass 数是训练契约,LoopCD 只是 pass 间的调味料。

---

## d. Sidecar(BF16)训练范式细节 —— 与我们 ctrlgate 的对照

### 结构与规模

- **384 个 BF16/FP32 tensor,1.32 GB**,涵盖:loop-control(controller 类 144 个 tensor)、attention(含 `wo_ud` 融合投影)、router(`mlp.gate`)、AttnRes/message-gate 相关。**0 个 NVFP4/MXFP8 expert 被动过**(iter-052 用 SHA-256 对全部 3,072 个 expert 逐位验证 0 mutation)。
- 子集变体:DUO-Core 216/384 tensor(396.9 MB);Compact-WY Householder 压缩到 **20.8 MB**(19.75× 压缩,orth err 2.7e-14)。
- 关键架构事实(VRAM_AND_KERNELS.md):**passes r≥2 时 Layer-6 hidden 从 pre-loop Layer-5 输出重启,跨 pass 信息只经 `message_input` 和 4 个 rank-64 message gate(q/k/v/mlp_message_gate)流动**——即 loop-control 张量虽小,却是跨 pass 信息流的**唯一咽喉**,这解释了为什么只训它能撬动 +30pp。

### 热替换机制

- `POST /v1/sidecar/swap`:384 个 BF16 slot **原地覆盖写**,GPU 地址不变 → **0 CUDA graph 重建、0 重启、100% bit-exact**。
- 速度:VRAM 内 D2D **2.834 ms**(495 GB/s,352 swaps/s);PCIe Gen5 pinned RAM H2D 25.2 ms;Gen4 L4 110.4 ms(99% 线速);dirty-slot 稀疏替换(controller-only 144 tensor)**0.553 ms**。
- 验证纪律:每次 swap 后跑 bit-exact parity + Gate-2 通用能力保持测试(anti-lobotomy 4-gate battery:扰动不变性、通用 retention n=60、密封 vault、权重证书)。
- 多专家共存:MultiSidecarBMMEngine,K 个 sidecar 共享一次 MoE 前向(torch.bmm),K=8 比串行快 7.15×;正交几何(|cos|≤0.0091)保证域间不互相覆盖。

### 与我们 ctrlgate(message-gate 偏置适配)的异同

| 维度 | hillclimb sidecar | 我们 ctrlgate |
|---|---|---|
| 训练目标 | 384 个 loop-control/attn/router tensor(全表达力) | message-gate 偏置(更小子集) |
| 关键教训 1 | **router 漂移是融合退化主因**:router ×0.5 学习率、mlp.gate/wo_ud 漂移比监控(1.8× 漂移与 IFEval/StateInvar 退化相关) | 我们的 router 不动,天然规避;若扩到 router 子空间必须单独降 LR |
| 关键教训 2 | **WD=0 于一切 1D 向量/norm/AttnRes query**(anti-overfit 配方:lr 1.5e-5,max_rel 0.03)——eval_v2 12.5%→43.75% | 直接抄进 Muon/ctrlgate 训练配方 |
| 关键教训 3 | 微小标量子集(180 scalars)SFT 高 pass 漂移崩溃 → **要么全 384 子空间要么零训练** | ctrlgate 偏置属于"微小标量"级别,这是一个**真实风险警告**:必须测 R4/R5 深度退化 |
| 零训练替代 | Ortho-WO(双边正交 Procrustes 纯旋转)可达训练相当的效果,IntelEval 83.3% | 值得作为 ctrlgate 训练的 baseline 对照 |

---

## e. 654.6 tok/s 的构成分解

**这个数字是"纯 BF16 参考路径上、C++20 ASan 高接受率工作负载、配 DSpark v3 对齐 drafter 的 E2E 纪录"(iter-042),不是 NVFP4 kernel 单流数字。** 分解:

| 成分 | 贡献 | 说明 |
|---|---|---|
| NVFP4/MXFP8 kernel 基座(v12) | 540.9 tok/s unguided(生产路径) | vs stock 447.5 = **+20.9%**,其中:权重选择 +17%(iter-009),kernel 迭代 +0.9~5%(v6-v12),shortlist +1.2%(iter-013) |
| pass 数/早退 | **0(此路封死)** | 固定 3-pass 是训练契约,2-pass +15% 速度但质量崩到 7/44 |
| drafter(DSpark v3 对齐 / DFlash2) | **+25.2%(v2 实测 R3)到 +50.5%(DFlash2 R3 673.5)** | 654.6 相对 kernel 基座的 +21% 这一段全部来自 drafter tau 提升与高接受率工作负载 |
| LoopCD | **负 5% 速度**(514.1 vs 540.9) | 它是质量工具不是速度工具 |

**换算成我们的语言:他们的 stack 里 decode 速度 = NVFP4 kernel 基座 × drafter 接受率放大,pass 数不可动,LoopCD 是花钱(pass 间多读一次 ref coda)买质量的独立开关。** 对 32GB M1 Max 的含义:drafter 对齐(tau)是带宽瓶颈下最大杠杆,kernel 到 60% 带宽利用率后收益递减。

---

## Top-5 值得抄的实验判决

1. **Pass 数是训练契约,不可动**——2-pass +15% 速度换 44/44→7/44(iter-008)。对我们的直接行动:PassComposer 的任何 pass 裁剪/早退方向**降级为研究项而非产品项**,先在官方 varloop checkpoint(为变深度训练)上验证再谈。
2. **Drafter tau 是第一杠杆,不是 kernel**——DSpark v2 对齐(HSM+HSGD,54 个 BF16 tensor,138s 训练)+25.2%,DFlash2 +50.5%;kernel 到 61% 带宽后 plateau。行动:我们 DFlash2/DSpark 对齐实验优先级提至最高,复用 iter-037 的 HSM+HSGD 配方(held-out tau 2.57→6.26)。
3. **LoopCD 是 per-request 深度任务开关,全局开必伤短任务**——与我们 GSM8K -3.4pp 互证。行动:PassComposer 按任务类型路由 LoopCD alpha(0/0.35/0.5),默认关;GSM8K 类短链评测下的掉分是机制本性,不作修复目标。
4. **训练子空间纪律:0 expert、WD=0@1D、router 半速 LR、full-sequence backward**——四条各占一次血泪失败(iter-024/032/039/052)。行动:ctrlgate/Muon 配方直接照搬 anti-overfit 三件套(lr 1.5e-5、max_rel 0.03、WD=0@1D/norm/AttnRes),并且**必须测高 pass 深度退化(R4/R5)才算验收**——180-scalar 崩溃案例说明小子集适配在深 pass 会放大漂移。
5. **重量化 merge 有害论 + 零训练旋转替代**:QLoRA 碰 NVFP4 expert 严格被支配;sidecar 间几何近正交(|cos|≤0.0091),融合用正交 Procrustes/Orth4C 而非加权平均;router 漂移比(mlp.gate/wo_ud)是退化先行指标。行动:我们若做多域 ctrlgate 融合,先测 weight-space Gram 体积再上线;把 mlp.gate/wo_ud 漂移比写进验收 checklist。

---

## 证据出处索引

- 迭代日志:上游 `experiments/history.json`(iter-000~053),本地快照 /tmp/hillclimb-ref/(2026-12-03 tarball)
- A/B 账本:`PLAN.md`(11 组严格 interleaved control→candidate→control)
- 硬件天花板与 v12 kernel 分析:`THEORY.md`
- LoopCD agentic 验证与 modality-selective 结论:`RESEARCH_COMPENDIUM.md` §7A
- 子空间决策表(QLoRA vs BF16 LoRA vs loop-control):`RESEARCH_COMPENDIUM.md` §6
- sidecar 架构/hot-swap/VRAM:`docs/VRAM_AND_KERNELS.md`
- 654.6 与各速度纪录表:`README.md` Highlights + `docs/BENCHMARKS.md`

## 诚实边界

- 全部数字为作者自述,未经第三方复测;作者自己区分了 "projected" 与 "measured"(本报告只引用 measured/live 条目;DFlash2 673.5 为组件级实测 + 配对推算,已标注)。
- iter-030 之后的 cyber 侧数据集与权重闭源,无法独立验证;但**工程类判决(kernel、hot-swap、训练配方、负结果)不依赖闭源数据,可直接移植**。
- 其硬件为 GDDR7 1,460 GB/s,我们 M1 Max 约 400 GB/s、带宽瓶颈更严重——方向性结论(kernel plateau、drafter 优先)只会更强不会更弱,但绝对数字不可比。
