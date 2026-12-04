# Wave 11 — 调研扫描(CPU-only,纯文献)

扫描日期: 2026-12-04。范围: arXiv 12-01~12-04 增量 + wave10 用户投喂条目复查 + DeepSeek/GLM-5.4 跟踪。无 GPU 依赖,未改任何推理代码。arXiv 条目均核对 abstract 原文(curl arxiv.org/abs 直取)。

## A. arXiv 新批判决(12-01 ~ 12-04)

| 条目 | verdict | 理由与行动 |
|---|---|---|
| **LoopD: Diffusion Drafting for Looped Language Models** (2612.03418, 12-02) | **WATCH(门控)** | 浅 loop + lightweight low-rank 适配作 diffusion drafter 并行草拟整块 token,嵌入 token-tree scheduler 使 drafting 不占序列步;Ouro-1.4B 上 5.76×、bitwise-identical、宣称超 LoopSpec 与 LoopAhead 全部 benchmark。**与 Floodgates 同族但更激进(并行块草拟 vs 顺序)**;其"early-exit fallback branches + 草拟不占关键路径"的调度器设计与 merged-verify 同哲学。行动: 无——若 Floodgates mask-row 免训练实验过死刑线,LoopD 的 LoRA 训练成本同样劝退;若活下来,LoopD 调度器是第一个参照系。需训练,不抢 run11/engram 资源。 |
| **RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Spec** (2612.01990, 12-01) | **DEFER(弱)** | training-free MoE 自投机: router 统计分配 per-layer expert budget + verifier 反馈跳过低影响 FFN 层,1.55× 上限。与 Inkling 唯一 MoE 直接相关的新件,但收益量级小、且 expert 跳读本质是 quality-for-speed 的隐式交易(靠 verify 兜底),我们 verify 边际成本 ~8-10ms/row 的结构下 draft 越便宜总账未必为正。行动: 无;若未来 verify 成本被 grouped-tile MoE 打下来,重评估。 |
| **Far, Not Just Long: What Limits Long-Context Speculative Decoding** (2612.03576, 12-02) | **ADOPT(机理证据,零成本)** | 首次分离变量证明: **接受率崩塌主要由"距离"(所需文本超出 drafter effective range)而非"长度"驱动**;明确在 EAGLE-3、**DFlash、DSpark** drafter 上观察到 proximity law。这直接解释并预测我们 SWA-1024 滑窗 drafter 的长上下文行为,且给出可操作推论: drafter 接受率审计应按"引用距离"分桶而非上下文总长。行动: dspark/DFlash2 接受率日志未来分析时采用距离分桶(纯分析姿势变更,零成本)。 |
| **SpecRouter / ReFit: Reusable Payoff Prediction for Cost-Aware Spec Decoding** (2612.00644, 12-01) | **CLOSED(同族已有)** | 0.58M 小 predictor 读 target hidden state 预测各 drafter committed tokens + cost model 选最便宜者——与我们 EMAK→D-cut 路线同族且互证方向正确,无超出 D-cut 的机制增量(它是 drafter 间选择,我们单 drafter 深度调制)。引用入库即可。 |
| Cadence: Regulating the Speculation Externality in LLM Serving (2612.04294) | REJECT | 多租户 serving 公平性/外部性调度,数据中心场景,与我们单设备无关。 |
| SealKV (2612.02036) / AlignKV (2612.01782) / AutoCache (2612.03651) / RAVEL-KV / HeadMem | REJECT | KV 压缩增量批次: LoomKV 判决的全部前提不变(KV 非我们带宽瓶颈、统一内存无 tier、fp8 已 2×)。无一件针对 looped 模型的跨 pass KV,不重开此线。 |
| LoopAhead / TALA / RLD / FlyingStart 等 wave46 批次 | (无新证据) | 维持原判,未复发。 |

**扫描覆盖率说明**: "speculative decoding" 与 "KV cache compression" 两词全量扫完(各 10 条封顶内 12-01 后条目如上);"recurrent depth"/"looped transformer" 因 arXiv API 429 限流只完成部分,但 LoopD 已命中该族最重要的本批新件;漏网风险评估为低(TALA/MoLT/LoopD 级别的 looped-transformer 论文标题必然命中已扫词)。

## B. 用户投喂条目复查(wave10 裁决框架复核)

| 条目 | verdict | 复核结论 |
|---|---|---|
| MoLT (2611.34923) | **CLOSED(确认不反转)** | 12-04 wave7 合并判决已进一步强化: 单遍历解码在 Inkling 同位置反馈结构上**数学不成立**(非工程问题);100B-token 适配差 1-2 个数量级。残余入库件仅 loop forcing 损失加权 1:2/1:4 偏置末 pass(待 ctrlgate-v2/loopgate 重启用)。无需任何行动。 |
| TALA (2611.39694) | **CLOSED(确认不反转)** | reject(路线)/adopt(机理) 已细化: memory-bank 实验(bank 3.412→2.512 质量不降、中间 recursion 不可删)入库为 ctrlgate/kv-remap 方向证据。无行动。 |
| **Floodgates (2611.33896)** | **DEFER(形态已变,关键更新)** | **不再是"A800 独立训练任务"的判决问题**。SKILL 2026-12-04 记录: 门 B 已出且 **positive**——deep(final-loop)cache 免训练 pos1 一致率 **0.9537**;但顺序执行时单 loop=50%/step,break-even 需 1.5 tok/step,输给 DFlash2。正确归宿已定为: **mask 行并入 CB server merged-verify forward**(借 D-cut 行宽校准),不是独立训练。**最小实验是免训练的**: merged-verify 挂未训练 mask 行测 pos1/pos2 命中,死刑线 = 免训练命中 < DFlash2 训后 60% → 路线关闭。**结论: 不应排进百度 A800 队列**——要么免训练实验活(近零成本),要么死;15-30h A800 训练在任何分支都不该发生。merged-verify 基础设施现状: copy merged-verify 已落地并获独立消融确认(synthetic 8-12%/natural 25%),mask 行挂载点是现成架构。 |
| Verre-26B-A3B (blog.moeru.ai) | **DEFER(确认),无 reward 可移植** | 逐读模型卡+此前 adapter_config 核实: Verre 是 **SFT 人格塑形**(清晰/温暖/不说教),无 RL、无 reward 设计——对 run10/run11(数学/约束 GRPO 线)**零可移植 reward**。其唯一已入库可移植件仍是 QLoRA-on-4bit attention-only 训练姿势(降本备选)。post-train 配方已入库(wave46),无遗漏行动。 |
| Inkling-EXL3 / TensorFold | **TEST(队列中,不重复立项)** | SKILL 12-04 记录: TensorFold 上游已合入 Inkling2 Mini **EXL3 Metal trellis engine**(PR #5610, merge `a7c58712d5dc`),trellis tile 映射窗口解码 + 固定序 Hadamard rotate-in + TwoSum compensated dot,kernel 开源可读(zig/kernels/metal/core/exl3_*.metal),**但没有 M1 Max 实测数字**——GPU 空后小面积验证,已在队列。对 SQ10 路线的信息量: EXL3 trellis 是 per-tensor 码本量化,与 SQ10 的 per-expert 混合位宽分配哲学不同;若 Metal trellis kernel 实测高效,收益点是 kernel 级(compensated dot / rotate-in 的数值技巧)而非量化格式本身。无新行动。 |
| nanoattention v0.3.4 | **CLOSED(确认无更新)** | wave10 port 表仍是最新状态;补充 SKILL 12-04 交叉证据: megakernel-zoo 同口径对比显示 M5 Max vs M1 Max 非投机 2.3×/投机 3.0× 差距**几乎全部来自硬件带宽**——nano 的 kernel 魔法叙事进一步祛魅,port 表按字节/调度件排序的判断不变。 |
| vLLM loop_share_cache PR 69028 | **CLOSED(确认)** | 终端 KV 共享为已知技巧且 vLLM 栈与我们无关,不重开。 |

## C. DeepSeek / GLM-5.4 跟踪(长期指令)

| 条目 | verdict | 内容 |
|---|---|---|
| **GLM-5.4 架构披露** | **ADOPT(方向证据,头条)** | 12-02 公开 API 文档(无开放权重、无技术报告全文,状态=API-only): **架构确认为 Loop Transformer——28 层 GLM-5 base(~750B MoE)跑 2 次迭代,per-token gates,hybrid KV cache(全局共享 + 第二 pass 滑窗),且第二 pass 复用第一 pass 的 sparse-attention indices**。这是 R=2 looped-MoE + per-token gate + 跨 pass KV/索引复用路线**第二次被前沿生产模型验证**(第一次是 Inkling 本身)——直接外部佐证我们 ctrlgate kv-remap、crosspass 索引/状态复用、pf1/pf2 prefill-skip 的架构前提。行动: 无工程动作;若 GLM-5.4 技术报告全文放出(目前无),其中 hybrid KV + 索引复用的细节是 ctrlgate-v2 的第一参照。 |
| DeepSeek 系 | WATCH(无更新) | 12-04 时点: V4.1-Flash-1017 为最新 minor update(技术报告页面无 looped-architecture 相关内容新增);V4 主报告无新版本。无行动。 |

## D. 行动建议(只列能改变当前队列/训练线决策的)

1. **Floodgates 不进 A800 队列,改排 merged-verify 免训练 mask-row 实验**(GPU 空档,小时级): 死刑线明确(免训练命中 < DFlash2 训后 60% 即关闭),这是当前所有 spec-decode 线索中成本最低、信息价值最高的一步——它同时关闭或激活 LoopD 整个同族方向。
2. **接受率审计改用"引用距离"分桶**(零成本,下次 dspark/DFlash2 分析即执行): 2612.03576 的 proximity law 是首个在我们同款 drafter(DFlash/DSpark)上验证的机理,直接改变长上下文接受率数据的读法和 SWA-1024 配置的评估方式。

其余条目均为 CLOSED/DEFER/REJECT,不给已关闭方向续命。
