# Wave 56 Survey — looped/recurrent-depth 推理优化新增（2026-12-02 → 2026-12-04）

调研窗口：2026-12-02 之后。所有 arXiv ID 均已实际打开 abs 页面验证标题与摘要；GitHub 条目均经 API 验证 commit/PR 存在。已结案条目（Floodgates / TALA / MoLT / LoopCD / ExactLoop / Bergach / MacPaw / LoomKV / ARLoop / fixed-point 2611.31513 / Wake 2611.24576 / LoopCache / LoopSkim / LoopFill / PackLoop / FlyingStart 等 11 月批次）不再覆盖。

---

## A. arXiv 新增（12 月窗口内仅 3 篇语言模型相关，全部已验证）

### A1. LoopD: Diffusion Drafting for Looped Language Models — 2612.03418 ✅ verified
- 来源: https://arxiv.org/abs/2612.03418 (2026-12-02, v1)
- 核心机制: self-speculative 框架——target model 的**单个 shallow loop + 轻量 low-rank 适配**作为 **diffusion drafter**，一次前向**并行提出一整个 block 的未来 token**；嵌入 token-tree scheduler：draft 与"更早 token 在更深 recurrent depth 前进"在同一 forward step 内完成（drafting 不占 sequential step）；shallow loop 的 early-exit 预测保留为 fallback branch，draft 被拒不 stall pipeline。
- 关键数字: Ouro-1.4B，greedy，5 个 reasoning/coding bench，**最高 5.76× speedup vs AR decoding，bitwise-identical 输出**；超过 LoopSpec/LoopAhead（每个 bench）；per-token sequential recurrence steps 最多降 8.7×。
- 对 Inkling 判决: **需要训练适配，但机制上可移植——是本轮最有价值的论文**。
  - shallow-pass logits 未训练的问题被正视：LoopD 不裸读 shallow logits，而是给 shallow loop 加 low-rank 适配再训练——这正是 Inkling 免训练浅读出死刑（p2 一致率 ~2%）的"复活版"，与我们 ctrlgate/LoopBridge 适配路线同族。
  - "draft 不占 critical path，与 verify 同 forward"正是 megakernel-zoo 已实测成立的 merged-verify 架构（copy-prop + DSpark rows 共享一次权重读），说明两条独立工作在同一结构收敛——merged-verify 不是偶然设计。
  - 差异点：Ouro 是 varloop 系 dense 模型，无 MoE；Inkling 是 fixed-3-pass MoE。diffusion block drafting 对 Inkling 的价值在于比 DFlash2 的 AR drafting 更宽（一次 block vs 逐 token），但 27B trunk 的 shallow loop 本身 pass 粒度粗（固定 3 pass，不是 32-depth Huginn），"single shallow loop"在 Inkling 里对应的是 pass-1/pass-2 出口，适配训练成本比 low-rank-on-varloop 高。方向：把 LoopD 的 tree scheduler + fallback branch 设计移植到 DSpark/DFlash2 现有 verify 管线上，draft 适配挂 controllers/attn_res 现有 surface。

### A2. Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models — 2612.03067 ✅ verified
- 来源: https://arxiv.org/abs/2612.03067 (2026-12-02, v1)
- 核心机制: reward fine-tuning 不需要在部署深度上做 rollout。**浅深度训练（shallow rollouts）在匹配训练预算下几乎在所有主对比上超过全深度训练**——改善通过共享权重传播到更深 pass。有效训练深度取决于 shallow output 是否携带 informative reward signal。覆盖 Looped-DiT / Ouro / Dory / Huginn / SenseNova-Loop / LoopVL。
- 关键数字: 定性结论为主；"shallow training outperforms full-depth training in almost all primary image and language comparisons"；"reusing the trained core across all passes outperforms every single-position substitution"。
- 对 Inkling 判决: **直通可用（作为训练方法论），无需架构改动**。
  - 直接降低 ctrlgate / LoopBridge / 未来 pass-reduction adapter 的 rollout 成本：可以在 pass-1/pass-2 出口采样训练，收益自动传播到 pass-3。这对我们 kaggle/cloud 训练 lane 是实打实的成本杠杆（rollout 深度是适配训练的主要算力项）。
  - 注意边界：结论前提是"shallow outputs provide informative reward signals"。Inkling pass-2 logits 一致率 ~2% 说明**未经适配的** shallow 出口信号可能非 informative——先训 adapter 让 shallow 出口可用，再用 shallow rollout 放大，顺序不能反。

### A3. BiLoopFormer (vision) — 2612.03102 ✅ verified — 不相关
- 来源: https://arxiv.org/abs/2612.03102 (2026-12-02)。vision encoder 双向 loop（prefix/suffix mask 打破 permutation equivariance）。对 Inkling 解码无机制输入，记录备查，不展开。

### A4. [边界条目] Speculative Loop: An Empirical Analysis of Draft Depth — 2612.00989 ✅ verified
- 来源: https://arxiv.org/abs/2612.00989 — 投稿时间 **2026-12-01**（窗口外 1 天，但不在任何已结案清单中，作为边界福利纳入）。
- 核心机制: native self-speculation 中 draft depth（fewer loop iterations）+ draft window 的联合实证。vLLM full-recomputation verification。
- 关键数字: 3 checkpoint × 4 bench：Huginn 1.85×、Parcae 1.93×、Ouro 1.83× mean speedup（target depth 4→32）；**trained EAGLE-1 drafter 在 depth-8 上快于 native drafting**（尽管 native 保留更长 prefix、零额外参数）；给出 draft-state reuse 的充分条件。
- 对 Inkling 判决: **需要训练适配；更重要的它是负面风向标**。
  - 又一次独立确认：trained external drafter（EAGLE/DFlash2 类）> native shallow drafting——与 Inkling 的 DFlash2/DSpark 路线选择一致，反向加固"免训练浅读出死刑"。
  - "additional draft iterations retain longer prefixes while reducing throughput" 与 D-cut 置信度截断的 cost-table 敏感性互为印证：draft 深度/窗口没有免费甜点，必须按 per-position acceptance × row cost 校准（D-cut 结论的外部复现）。
  - 1.83–1.93× 的 vLLM 数字提醒我们：Inkling 现有 tree+spec 端到端加速（31→42 tok/s ≈1.35×）相对学术 baseline 并不落后，瓶颈在 DRAM floor 不在 spec 效率。

---

## B. 社区动态（12-01 之后，全部经 GitHub API 验证）

### B1. oMLX #5802 — Inkling 2 Small decode/MTP/prefill 提速（merged 2026-12-01）
- 来源: https://github.com/jundot/omlx/pull/5802 ✅
- 核心机制: Inkling-2-Small 的 shapes（K=4608、MXFP8 layers、attn_res hidden 4608、GQA group 6）此前 fall back 到 stock paths；PR 覆盖四处：`verify_experts` 单行算术+MXFP8、`attn_res_fused`（>4096 的 looped rms_norm）、`long_decode_attention`（拆分 GQA group 使 simdgroup ≤12 rows）、`nvfp4_gather_qmm_rhs`（sorted expert gather + MLX fp4-to-half loader，无 NAX GPU 的 bf16 prefill）。
- 关键数字（M3 Ultra, Inkling-2-Small, MTP on, 512 tok, 3-run mean，每路径 bit-exact）: 16K prefill 484.8→517.5 tok/s（+6.7%）；**decode after 16K 28.9→33.3 tok/s（+15%）**；4-request 并发 66.1→72.6（+10%）。
- 对 Inkling 判决: **直通可用（kernel 层借鉴）**。
  - GQA group 拆分（simdgroup ≤12 rows）和 verify_experts 单行算术是 shape-general 的 Metal 技巧，可直接对照 strata 的 long_decode/verify kernel。
  - `nvfp4_gather_qmm_rhs` 借 MLX `fp_gather_qmm_rhs`——与我们 nvfp4 PR 的"native format reading + LUT dequant"方向同一路线，互为佐证；oMLX 已实现 bf16-prefill 无 NAX 路径，可作为 M1 Max（Apple7，无 NAX）兼容性的参考实现。
  - 15% decode 增益发生在 Inkling-2-**Small**；Mini 的 shape 此前已覆盖，说明 oMLX 侧 Mini 的 kernel 覆盖度本来就更高——社区对比数字时应区分 Small/Mini。

### B2. oMLX #5804 — PEFT LoRA adapters 支持 Inkling 2（merged 2026-12-02）
- 来源: https://github.com/jundot/omlx/pull/5804 ✅
- 核心机制: HF 布局的 LoRA（`self_attn.{q,k,v,o}_proj.linear`）此前被 oMLX 拒绝，因为 Inkling 2 patch 把 q/k/v + relbias/gate/sink 融进 `in_proj`、o_proj 在 `attn.o_proj`。现在支持加载，首个用例是 TRL RL 训的 Inkling-2-Mini LoRA（harness-hub/Inkling-2-Mini-pi-adapted）。
- 对 Inkling 判决: **直通可用（生态意义）**。Inkling-2-Mini 的 RL 适配 checkpoint 已开始在社区流通，oMLX 成为跨引擎验证 LoRA 质量的第二平台（对照我们 strata 侧 ctrlgate A/B 方法论）。未来我们的 adapter 若能导出 HF-PEFT 格式，可白嫖 oMLX 的加载路径做交叉验证。

### B3. oMLX MoE/verify 低比特化推进（12-02→12-03 连续提交）
- 来源: commits in https://github.com/jundot/omlx (verified via API)：`perf(moe): run the expert verify gather on 2-bit weights (#5838)`、`perf(moe): run the one-token routed decode on 3-bit weights (#5837)`、`perf(sampling): select sorted top-k log-probs in Metal to shorten MTP cycles (#5883)`、`fix(speculative): store the kept 4-bit drafter context as a tuple`、`fix(speculative): keep DFlash2 drafters whose config omits num_target_layers (#5874)`。
- 对 Inkling 判决: **直通可用（方向确认）**。社区头部引擎已把 **verify-gather 跑到 2-bit、decode 跑到 3-bit** 当生产路径，说明超低比特 expert 流的正确性闸门（bit-exact 对照）已是成熟做法而非前沿风险。比我们 SQ-10 的 KV2B/低比特探索更激进；可考虑直接对照其 2-bit gather kernel 看 M1 Max 上是否复现收益。`sorted top-k in Metal` 与我们的 fused unembed+topk 方向同族。

### B4. TensorFold 生态：Inkling-2-Mini FITQ + DFlash2 多硬件 recipe（12-02/12-03 新增）
- 来源: https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold ✅（pushed 2026-12-03，README 已读）；姊妹仓 RTX-3090（2.89bpw/10.1GB）与 MiaAI-Lab/Inkling-2-Small-DGX-Sparks（12-03 release v1.2）✅
- 关键数字（CMP 170HX 64GB 250W, FITQ 4.70bpw=15.9GB, kv-cache int8, DFlash2 6.00bpw drafter 500MB）:
  - DecodeBench 128K context：C1 **211.3 tok/s** → C16 697.9 tok/s（per-user 47）；
  - 180W power-capped：DFlash2 decode 1u/4u/8u/16u = **274.1 / 519.3 / 738.8 / 837.0 tok/s**；
  - prefill 4K 8,226 tok/s → 256K 3,315 tok/s；
  - 同引擎无 draft FITQ vs TFQ3 = 530–562 vs 58–135 tok/s（**4.0–9.2×**，纯量化格式收益）；
  - NIAH 8/8 pass @64K/200K；204K context DFlash2 多轮 1,320/1,320 token bit-identical（draft off vs on）。
- 对 Inkling 判决: **部分可移植——FITQ 量化格式值得正面评估；吞吐数字不可横向照搬**。
  - CMP 170HX 是 NVIDIA sm_80 高带宽卡，211 tok/s 单用户 vs 我们 M1 Max 31-42 tok/s 主要反映 DRAM 带宽差，不构成对 strata 引擎效率的否定证据。
  - FITQ 4.70bpw vs TFQ3 同引擎 4-9× 的差距说明 FITQ 的 kernel 设计是真材实料；SQ-10 之后如果做下一代 transcode，FITQ spec（Morrowmake/fitq 开源）应进入候选对比。
  - DFlash2 drafter 独立成 500MB 6bpw checkpoint 流通——验证了"standalone drafter artifact"分发模式，我们 retrain DFlash 后可以同格式发布。

### B5. nanoattention d2-gate logits race fix（2026-12-02，commit 305cb375）
- 来源: https://github.com/justrach/nanoattention/commit/305cb375 ✅
- 核心机制: pipelined gated forward 下，`logits()` 返回 arena 的 view，而下一个 position 的 forward 已在 gate 后排队、**覆写同一块 arena**——host 慢于 gate patience 或先 settle gate 的调用方会读到错误 logits（NaN 或别的 token 的）。修复：首次请求时做 host copy（d2Keep），按 gate[1] 校验；若 gate 已 give up 则以"无排队 forward"方式重算；d2Settle 在 release 前保留 logits。
- 对 Inkling 判决: **直通可用（正确性模式，不是性能）**。这是 pipelined speculation 的通用陷阱类：**arena 复用 + device-side gate = logits 生命周期必须显式 copy/pin**。我们 INK_SPEC_DEFER_REPAIR（correction feed 并入下一 cycle row0，幂等覆写）与其共享同一前提——recurrent state 必须是 committed prefix 的纯函数。nanoattention 的修复路径（copy-on-first-request + gate 校验 + give-up 重算）可直接对照 defer-repair 实现做一次生命周期审计。另注意 nanoattention 主线 12-01/12-02 重心在 Parakeet 语音引擎和 zig module 导出，Inkling 语言侧无新 tok/s 纪录。

### B6. megakernel-zoo / mlx-lm 12 月动向（负结果记录）
- megakernel-zoo（dangxingyu/megakernel-zoo）12-01 之后**无新 commit**（API 验证）——M5 Max 8ms/token 与 copy-prop merged-verify 结论仍是 11-29 版本的最新态，无更新。
- mlx-lm 12-01 仅 3 个相关 commit：`qwen4_exp: sparse QSA attention + GQA support (#2112)`（Qwen 系 QSA，非 Inkling）、logprob 非阻塞读（#1950）。对 Inkling 无直接输入；`skip blocking logprob reads` 的思路（非请求时不同步）与我们 early-flush/减少 host sync 方向一致但属常识级。

---

## C. GLM-5.4 专项（判决：12 月窗口内无新增优化论文）

- arXiv API 检索 `GLM-5.4`（2026-12 月）：**零新投稿**；11 月批次中的 GLM-5.4 相关条目已在早前 wave 覆盖。
- 技术报告级公开资料（[GLM-5.4: Technical Report 解读](https://www.nowucca.com/2026/03/glm5-4-technical-report-deep-dive.html)、[GLM-5.4 API 文档](https://docs.z.ai/guides/llm/glm-5.4)）：KV cache 由 FP16 迁移到 FP8 降 ~50% 显存；cache 上限缩到 8,192 token（优先保 recent context）——与 Inkling SWA-1024 ring + global layers 的结构约束同族（都是以 cache 有界换长上下文工程稳定），但对固定-3-pass 的 strata 引擎**无新机制输入**。
- 判决：GLM-5.4 的 attention-residual 层结构（每 4 层 initial value + damp gate）仍是适配模板价值，12 月无新增。

---

## D. 综合判决排序（对 Inkling fixed-3-pass 的弹药价值）

| 优先级 | 条目 | 判决 | 一句话理由 |
|---|---|---|---|
| 1 | LoopD 2612.03418 | 需要训练适配，最值得移植 | diffusion block drafting + tree scheduler + fallback branch 与 merged-verify 架构收敛；正视 shallow 出口需适配 |
| 2 | Shallow Training 2612.03067 | 直通可用（训练方法论） | shallow rollout 训练成本杠杆，直接降低 ctrlgate/LoopBridge 后续适配成本；注意 informative-signal 前提顺序 |
| 3 | TensorFold FITQ + DFlash2 (B4) | 部分可移植 | FITQ 格式进 SQ-10 后继对比；standalone drafter 分发模式可直接借用 |
| 4 | oMLX #5802/#5837/#5838 (B1/B3) | 直通可用（kernel 借鉴） | GQA simdgroup 拆分、2/3-bit expert gather、nvfp4 bf16-prefill 无 NAX 路径均可对照 |
| 5 | nanoattention logits race (B5) | 直通可用（正确性审计模式） | defer-repair 生命周期审计的现成对照 |
| 6 | Speculative Loop 2612.00989 (边界) | 需要训练适配/负面风向 | EAGLE>native 再次加固死刑结论；D-cut cost-sensitive 获外部复现 |
| — | BiLoopFormer / GLM-5.4 / megakernel-zoo / mlx-lm | 无新输入 | 记录备查 |

调研执行记录：arXiv API 检索 4 组查询（recurrent-depth/looped transformer、speculative+looped、GLM-5.4），abs 页面实开验证 4 篇（2612.03418/2612.03067/2612.03102/2612.00989）；GitHub API 验证 omlx/nanoattention/megakernel-zoo/mlx-lm/TensorFold 三仓 commit 与 PR 原文。无 hallucinated ID；全部条目可点链复核。
