# Wave 64 综述 — Looped/Recurrent-Depth Transformer 增量扫描（2026-12-05）

前置：wave59（vllm loop_share_cache + 12-04 新文献）、wave60（TALA/MoLT 架构线 + 社区 post-train 核查）、wave61（LoomKV/HeadStart/LoopD/LOON 等 12-03 新文献，截止 02:30）、wave63（Mixing Looped Draft Depth/KV Replay/LoopSpec/RKV/UniSpec/CLLA/ICL）。本波只做增量：wave61/63 之后未覆盖的新增论文、三个社区源更新（nanoattention/linger/HF incoai+thinkymachines）、GLM-5.4 状态复核。所有数字来自 arXiv API/abs/全文或 HF/GitHub API 返回；未独立复现。扫描方法：arXiv API 按提交日期查询，关键词交叉组合与 wave61 相同，逐条与 dedup ledger 去重。

## Dedup 基线声明

本波已覆盖的全部 arXiv ID（去重后不再展开）：

- wave61（截止 2026-12-05 02:30）：2612.06227 HeadStart、2612.05572 LOON、2611.32954 LoomKV、2612.03418 LoopD、2611.28285 Markovian LLM、2611.32175 LoopFit、2612.05048 Spancast、2612.02036 SealKV、2612.01782 AlignKV、2611.39925 RAVEL-KV、2610.31633 BeNice、2611.31513 Halpern-Sparrow、2611.29704 LCS、2611.33896 Floodgates。
- wave63（11-20~12-05）：2611.46065 Mixing Looped Draft Depth、2611.44305 KV Replay、2607.15966 LoopSpec、2612.01287 RKV、2612.03516 UniSpec、2611.25679 CLLA、2611.45990 ICL。
- wave58/59/60 ledger：2612.00644/00989/01990/02983/02990/03006/03067/03091/03576/03651/03907/04294/04321/04683/04814/04818/04869/05252/05288/05672 及 2611.31094/33468/39694(TALA)/34923(MoLT)/33896(Floodgates)/39713(LCS)/29704/31513/31633。
- 更早 survey-wave 系列（wave30~58）：2603.x~2611.x 约 60 个 ID，含已深读的 TALA(2611.39694)、MoLT(2611.34923)、HeadStart/Loon、FlashLoop/LoopKV/LoopVQ、LCS(2611.29704)、LLA(2607.15456)、ARLoop(2611.05234)、Halpern/Sparrow(2611.31513)、LoopCD(2610.02185)。

已覆盖（一句话，不再展开）：上述所有 ID。wave61 §6 HF 社区已核项：harness-hub pi-adapted、fritskarl Fast-pi+PolyStrata、TokenAI-zer oQ4/oQ6/oQ8-mtp、jayyun98 Uncensored-DFlash2+Draftfit、olnnn EMEANS、lorn666 GRPO search_r1、hstolte HTR-SO4；wave60 已审 nanoattention v0.3.4、EXL3/TensorFold、unbound/noloop/verre checkpoint。

---

## 1. 增量 arXiv 扫描结果

### 1.0 扫描方法与时间窗

arXiv API 按 submittedDate 降序查询（关键词沿用 wave61 五组 + 本波新增 `loop-aware`/`recurrentdepth`/`KV sharing recurrent`/`depth-wise KV`/`early exit looped`/`relay attention`/`universal transformer`/`looped language model`/`speculative looped`/`recurrent-depth`）。wave61 截止 2026-12-05 02:30，本波增量窗口主要为 12-03 之后提交、以及 wave61 五组关键词之外漏掉的条目。

`all:"looped transformer"` 按提交日期降序最新 5 条（2026-12-05 查询）：

| arXiv | 日期 | 标题 | 覆盖状态 |
|---|---|---|---|
| 2612.06316 | 12-03 | LoopDrive | **新增**（§1.1） |
| 2612.03418 | 12-02 | LoopD | 已覆盖（wave61） |
| 2612.03102 | 12-02 | BiLoopFormer | **新增**（§1.2） |
| 2612.00989 | 12-01 | Speculative Loop | 已覆盖（wave63） |
| 2611.41582 | 11-30 | Mixture of Looped Modalities | **新增**（§1.3） |

`all:"loop-aware"`（15 条）与 `all:"recurrentdepth"`（20 条）两组查询的全部条目经逐 ID 与 research/ 全目录 grep 去重：除下述新增外均已被 wave33~63 任一 ledger 覆盖（含 FlyingStart 2611.34492、SwiftLoop 2611.31481、Fold the Loop 2611.25369、Late Entry 2611.24576、KV Replay 2611.19446、LoopQuant 2610.16368、DLoop 2610.07659、LoopQ 2605.16343 等）。`depth-wise KV`、`early exit looped`、`KV sharing recurrent` 三组查询分别返回 0/0/1 条，无新增。

本波共执行 19 组 arXiv API 查询（`recurrent-depth`、`recurrent depth`、`looped transformer`、`looped language model`、`loop transformer`、`speculative looped`、`loop-aware`、`recurrentdepth`、`depth-wise KV`、`early exit looped`、`KV sharing recurrent`、`relay attention`、`universal transformer`、`KV cache compression AND looped`、`speculative decoding AND looped`、`speculative decoding AND recurrent`、`recurrent depth AND KV cache`、`looped AND KV cache`、`early exit AND recurrent depth`），去重后返回 115 个唯一条目。除 §1.1~§1.3 与 §1.4 的新增/复核项外，其余均命中 wave33~63 已覆盖 ID；`2611.40264` PrefixChain 已由 wave48-survey.md 覆盖；`2611.36219`/`2611.39287` 等为机器人/视频 loop 论文，与 LLM 推理无关，归入排除组。

### 1.1 新增：LoopDrive（2612.06316，2026-12-03）

自动驾驶端到端架构，把 looped transformer 引入感知/轨迹生成/轨迹打分三个模块做消融。核心发现：**looping 对"迭代式 refinement"模块（感知、轨迹生成）有效，但对"多种异质判断混合"的打分器反而掉点**；直接把预训练 DINOv2 适配成 looped encoder 效果差于先蒸馏再 LoRA。

- **与 Inkling 相关性**：需训练。Inkling fixed-3-pass 对所有 loop 层统一加 pass，不存在模块级选择；但其经验法则——"loop 收益取决于该计算是否为同一函数的迭代细化"——可作为 layer/pass 重要性分析的先验。打分器反例提示：若 Inkling 某些层承担的是"多判断路由"而非"同一表示细化"，加 pass 可能收益递减。
- **预期收益量级**：间接。若未来做 varloop/选择性 pass，可能省 1 个 pass 的 decode 时间（~5-15% decode 延迟），但需重训。
- **最小验证实验**：用现有 INK_KV_DUMP / hidden-state probe，按层统计相邻 pass 的 hidden cosine 与 per-layer task probe 精度增益，找出"pass3 增益 ≈ 0"的层；若存在成片此类层，即 LoopDrive 现象在 Inkling 复现，可作为 varloop 训练的动机证据。

### 1.2 新增：BiLoopFormer（2612.03102，2026-12-02）

视觉 looped transformer 双向化：共享 stack 前向跑 prefix mask、反向（block 逆序）跑 suffix mask，bi-LSTM read-out。消融显示 masked 第二 sweep 比单向 loop 高 \ablUniGap 点；transposed weights / swapped QV 均不如 plain weight tying。

- **与 Inkling 相关性**：**不适用**。decoder-only LM 自回归解码没有 suffix 语义，prefix/suffix 双向 sweep 无对应物；其"attention 置换等变 ⇒ 反向 pass 不破坏对称，必须靠 mask 区分"的分析反而印证了 Inkling pass 间差异必须来自 KV/position/loop-index 嵌入——现状已满足。
- **预期收益量级**：无。
- **最小验证实验**：无需。

### 1.3 新增：Mixture of Looped Modalities / MoLo（2611.41582，2026-11-30）

多模态 looped transformer：每模态独立 depth grid 复用各自 core 权重，joint attention 让推进中的模态读取其他模态最新状态；单 checkpoint 任意 loop 数。188M 参数在 5 个 prompt-following benchmark 平均超过 13/15 个对比生成器。

- **与 Inkling 相关性**：**不适用**（当前）。Inkling 是纯文本单模态 fixed-3-pass；per-modality depth grid 无映射对象。其"joint attention 读他模态最新状态"对未来 Inkling 多模态化有参考价值，但属远期架构问题。
- **预期收益量级**：无（当前形态）。
- **最小验证实验**：无需。

### 1.4 增量命中与排除项（19 组查询 / 115 unique）

本节只列 wave61/63 ledger 之外的实质新增；除注明外均为摘要/元数据级判断，未做全文复现。

#### 新增候选

1. **MoTA: Moment-Tilted Attention for Looped Transformers** — [arXiv:2611.39477](https://arxiv.org/abs/2611.39477)
   - 内容：让同一组 attention 权重在 loop 中既检索内容、又为下一次 loop 写入紧凑目标；用 soft moment matching、source covariance 决定 correction 方向，并给出 closed-form step size 与 descent guarantee。作者在四个模型规模上报告超过标准 looped transformer，并称轻量适配后在 math/scientific reasoning 上有增益。
   - 判决：**需训练**。这是训练期 attention 机制改造，不是 Inkling fixed-3-pass 的推理期 retrofit。
   - 预期收益量级：间接。若未来重训/适配 looped 变体，可能改善每 pass 的信息写入质量；对当前推理无直接收益。
   - 最小验证实验：当前形态无需实验。若未来有 looped 训练预算，可在小模型上复现 moment-tilted attention 与 fixed-3-pass baseline 的对照。

2. **StepJEPA** — [arXiv:2611.40377](https://arxiv.org/abs/2611.40377)
   - 内容：step-level JEPA latent reasoning：shared AR transformer + latent blocks + adaptive halting；19M–164M 模型从随机初始化解决 ProntoQA，并能外推到训练深度之外。
   - 判决：**需训练 / 当前不适用**。Inkling fixed-3-pass 没有 latent block 与 adaptive halting 对应物。
   - 预期收益量级：无直接推理收益；对“自适应深度/早停”是远期参考。
   - 最小验证实验：无需。

3. **Routing and Cache Retention for Multi-Turn LLM Inference** — [arXiv:2611.34584](https://arxiv.org/abs/2611.34584)
   - 内容：面向多轮 agent serving 的 cache retention：fluid approximation、shadow prices、PARK controller、按 reuse value per byte-epoch 排序 KV retention；在 197B MoE 集群上评估 SWE/Terminal-Bench 类负载。
   - 判决：**不适用**于当前单模型 Apple Silicon Metal 推理优化；只在 Inkling 被放进大规模多轮 serving 调度时才有间接参考价值。
   - 预期收益量级：无（当前 decode/loop 质量与速度）。
   - 最小验证实验：无需。

4. **Characterizing Latent Reasoning Dynamics in LLMs** — [arXiv:2612.02425](https://arxiv.org/abs/2612.02425)
   - 内容：把 token reasoning 建模为 KV-cache prefix 上的状态转移；使用 KV-VAE 压缩、error-basin descent trajectories、token roles，并讨论 inference-time token-budget optimization。
   - 判决：**分析参考 / 当前不适用**。它研究的是 token 级 latent reasoning 与 KV prefix 状态，不等同于 looped model 的 fixed-3-pass；除非全文出现可直接作用于 pass/KV 的干预，否则不构成 retrofit。
   - 预期收益量级：不明确；可能为 token budget 或 KV 压缩提供分析工具，但本波未确认直接收益。
   - 最小验证实验：暂不做；如后续深读全文发现明确 KV-prefix intervention，再设计 probe。

#### 已覆盖 / 排除

- **PrefixChain** — [arXiv:2611.40264](https://arxiv.org/abs/2611.40264)：**已覆盖**（wave48-survey.md:159）。
- 排除组（非 LLM-loop 推理方向）：`2611.34241`、`2611.36219`、`2611.39287`、`2612.04169`、`2611.41276`、`2612.02447`、`2611.40472`、`2611.41178`、`2612.04759`、`2611.36099`、`2611.36361`、`2611.37166`，主要为机器人/视频/3D/语音/TTS 等 loop 或 iterative 方法。

## 2. 必查项：nanoattention / linger / HF incoai+thinkymachines

### 2.1 nanoattention

核查路径：GitHub API 当时返回 403 rate limit，改用 `releases.atom` 读取 release 列表与 notes；只读 release notes，未运行代码或权重。wave60 已审计 v0.3.4，本波只看其后增量。

- **v0.3.7（2026-12-05）**：Qwen4-35B-A3B + DFlash2 Pure Zig + Metal on M3 Ultra；release notes 自报 peak decode 362.2 tok/s（6.27× MLX）、32K decode 210.5 tok/s（4.07×），并称 draft token match 100% bit-identical；Codegraff KV/GDN prefix reuse 示例为 0→2,890→3,164 tokens、71 spec batches、0 failures；Flint 1.1 `group_size=32` INT4 Metal kernels 自报 median 153.68 tok/s（1.69× stock MLX）、16/16 greedy parity；另有 Zig `nano` language engine 与 voice（CAM++）。测试口径：zig build test 174/174、Python tests 43/43。
  - 判决：**参考 / 条件适用**。这是 engine/kernel/spec-decode 基础设施更新，不是 loop-model 研究；只有当 Inkling 能走兼容模型路径或需要移植 Metal/Zig kernel 时才值得验证。
  - 预期收益量级：若兼容，可能带来明显 decode speedup；对 fixed-3-pass loop 质量无直接证据。
  - 最小验证实验：先确认 nanoattention 是否支持 Inkling checkpoint/architecture；若支持，跑 greedy parity + prefix-cache smoke，不训练不改权重。
- **v0.3.6.1（2026-12-02）**：统一 `nano` CLI（language/vision/Flint/Parakeet），macOS 15+/iOS 18+；偏打包与入口统一。
- **v0.3.6（2026-12-02）**：Parakeet transcription 自报 36.17ms vs MLX 81.49ms（2.25×）；ASR 方向，与 Inkling LM decode 相关性低。
- **v0.3.5**：release 条目存在，但本波未完整取得/核读 notes，记为覆盖边界。

### 2.2 linger（simplexai-labs/linger）

同样受 GitHub API 限流影响，经 release atom/页面信息核查：

- **desktop-v0.2.1（2026-12-04）**：PolyStrata recipes → v0.2.20-poly.10；Qwen4-35B-A3B BasinKV 128K ctx on 8–12GB / 256K on 16GB+；release notes 点名 “Inkling IQ3_S candidate presented first on 8–16GB GPUs while recommended build keeps badge”；另有 Kokoro INT8 voices、reasoning-effort clamp fixes、region cache fixes。
- **desktop-v0.2.0（2026-12-04）**：macOS arm64 / Win / Linux x64；localmodels dev71→dev108。

判决：**参考 / 不适用**。linger 是本地模型部署/agent harness 更新，不是 looped transformer 推理研究；“Inkling IQ3_S”只说明量化/低内存部署信号，不能当作 loop 或 KV-cache 优化证据。
预期收益量级：无直接 loop 收益；若做 Inkling 低内存部署，可作为 quant recipe 旁证。
最小验证实验：无需；如后续评估 IQ3_S，另开 quant parity 测试。

### 2.3 HuggingFace：incoai / thinkymachines / thinkingmachines

- `thinkingmachines/TML-d24-varloop-research`：lastModified 2026-11-30，约 10.5k downloads；含 `inkling2_loop` tag、`mtp.safetensors`、`hf_quant_config.json`。**已覆盖**（gate0-sglang-sm80-audit.md:41-42、wave59-loopshare）。本波未见 11-30 后更新。
- `incoai/Inkling-2-Mini-DFlash2`：lastModified 2026-11-24，约 20k downloads；tags 含 `dflash2`/`speculative-decoding`/`sglang`，文件含 `sglang_inkling_dflash2.py`。**已覆盖**（community-bench-protocols §2、wave53-draftalign、wave9-hf-artifacts、canonical-evidence）。本波未见更新。
- `thinkingmachines/Inkling-2-Mini`：lastModified 2026-11-30，约 326k downloads，无变化；`thinkymachines` org 未见模型。incoai/thinkymachines 入口本波未发现新增可执行 loop checkpoint。

## 3. GLM-5.4 状态复核

结论：截至本波，仍未找到可引用的 **GLM-5.4 正式 arXiv 技术报告**；arXiv 侧只有 GLM-5 foundation 相关条目（如 2602.15763），不能当作 GLM-5.4 loop 报告。现有细节来自官方 blog/docs/架构图与二手资料，且权重未开源；本地已有 `glm54-deepdive.md` 与 `glm54-techreport-audit.md` 两份 audit，本波不重复全文转储。

可用于 Inkling 类比的机制要点（均标注为公开资料口径，未经权重验证）：

- **架构口径**：公开架构图/二手资料称约 26 prelude + 28 loop layers ×2 + 24 coda = 106 layer applications；部分细节仍属推断/未完全证实。
- **训练路线**：GLM-5 base 经 continued training 转为 loop 模型，而非从零以 loop 形态训练；scaling 线为 1B→4B→30B→750B；30B iso-param 口径约 +10% compute。
- **Gated Progressive Updates**：`x1 = x0 + β1(h1−x0)`，`x2 = x1 + β2(h2−x1)`，其中 `β = σ(Linear(RMSNorm(x)))`，逐 token、逐 pass；公开解读为 pass-1 conservative、pass-2 aggressive。
- **Hybrid KV**：cross-loop global KV sharing + 每个新 pass 的 fresh sliding-window KV；多 loop 增量主要是 SW-sized KV。二手资料还提到 sparse top-k 2048 与第二 pass fresh SW 128 tokens，但正式披露有限，需谨慎引用。
- **Loop-2 attention index reuse**：loop-2 复用 loop-1 的 sparse attention indexer top-k，属于 attention-index reuse，不是 expert-routing reuse；DSA index 跨 pass 复用，未见 attention-residual 机制。
- **易混淆项**：`PreTrainBench glm-5.4-seed` 是从零训练的 1.85B bench agents，不是 GLM-5.4 本体。

判决：**间接参考**。最值得吸收的是 pass-to-pass 信息通道（gated progressive updates）与 KV 纪律（hybrid KV / sparse index reuse），但这些是架构/训练先验，不是当前 fixed-3-pass 的直接推理 retrofit。
预期收益量级：当前零；未来若做 looped 训练或 KV redesign，可能有中等架构价值。
最小验证实验：不训练；用现有 hidden-state/KV dump 检查 Inkling pass 间信息通道与 KV 复用边界，判断 gated update/hybrid KV 是否值得进入下一轮训练设计。

## 4. Top 排序与行动建议

1. **nanoattention v0.3.7（条件适用）**：唯一带具体 Metal/Zig decode 数字的社区更新；但只在 Inkling 能走兼容路径时才值得验证。
2. **GLM-5.4 gated progressive updates + hybrid KV（间接）**：最值得吸收为未来 looped 训练/KV 设计先验；当前不改推理。
3. **MoTA（训练文献）**：looped transformer attention 改进方向明确，但需训练；若官方/社区开源实现或模型，再评估复现。
4. **StepJEPA / latent dynamics / multi-turn cache retention（暂不行动）**：分别需要训练、全文深读或大规模 serving 场景，不改变当前 fixed-3-pass 推理结论。

行动建议：本波不建议改生产代码。若继续推进，优先做两件低成本事：确认 nanoattention 是否覆盖 Inkling 推理路径；把 GLM-5.4 的 gated update/hybrid KV 记入下一轮 loop 训练设计清单。其余新增论文维持文献观察。

## 5. 扫描覆盖声明

- **arXiv**：本波执行 19 组 API 查询，去重后 115 个唯一条目；窗口为 wave61/63 之后的 12-03+ 提交及 wave61 五组关键词漏项。除 §1.1~§1.4 外均命中 wave33~63 已覆盖 ledger；相关性判决为摘要/元数据级判断，未独立复现。
- **GitHub**：nanoattention 与 linger 的 GitHub API 当时 403 rate limit，改用 release atom/页面信息；只核 release notes，未运行代码。nanoattention v0.3.5 notes 未完整核读，记为边界。
- **HuggingFace**：核查 `thinkingmachines/TML-d24-varloop-research`、`incoai/Inkling-2-Mini-DFlash2`、`thinkingmachines/Inkling-2-Mini` 与 `thinkymachines` org；两项 Inkling 相关模型 lastModified 不晚于已覆盖窗口，未发现新增可执行 loop checkpoint。
- **GLM-5.4**：未发现新正式技术报告；本节基于本地 `glm54-deepdive.md` / `glm54-techreport-audit.md` 与公开资料口径，权重未开源，部分架构细节仍属二手推断。
- **排除边界**：机器人/视频/3D/语音/TTS 等非 LLM-loop 推理论文不展开；所有“已覆盖”ID 以 wave33~63 ledger 为准。
