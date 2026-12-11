# Unbound 基座 SQ-10 量化：现状核查与两条路线成本核算

日期：2026-12-04 · 调研性质：HF API 实证 + 本地管线记录复核
问题：「基座用 q10 量化版本，如果他们没发布 unbound q10 量化那我们就自己做一个类似的东西」「自行量化和基于现有量化的版本做微调的成本哪个更高？」

## TL;DR

**没有人发布过 raspy135 noloop 的任何量化版；但"自行量化"这条路我们本地已经走完并被 canonical 验收采用（noloop-sq10，MMLU 79.0% / GSM8K strict 86.7%，q44 verdict ADOPT）。成本：纯 CPU、约 1.5–2.5 小时（含 19.5GB 下载），零训练。"在量化版上微调"路线成本高一整个数量级（GPU 训练 + merge 有损），且对当前目标逻辑上是死路——因为不存在带 noloop 编辑的现成量化基座，走这条路必须先自行量化，等于成本叠加而非替代。推荐：自行 transcode（路线 a），且结论已被实测背书。**

## 1. 已存在的量化版盘点（HF API 实证，2026-12-04）

### 1.1 raspy135/Inkling-2-Mini-Unbound-noloop 本身

- API `?blobs=true` 实证：单文件 `model-00001-of-00001.safetensors`，`model.safetensors.index.json` total_size = **19,525,870,752 B（19.53GB）**——与原始 ckpt `thinkingmachines/Inkling-2-Mini` 的 total_size **完全相同**。
- config.json 为混合量化 ckpt（`quant_method: modelopt, NVFP4`）；`hf_quant_config.json` 分组：
  - attention 矩阵（wq_du/wk_dv/wv_dv/wo_ud/gate_attn/wr_du/attn_sink_proj 等 993 个张量）+ embed：**BF16**（`weight_transform: cast`）
  - routed experts：L0–19 为 **NVFP4**（E2M1, block 1×16，40 张量），L20–23 为 **MXFP8**（E4M3, block 32×32，8 张量）
  - attn_res queries / gate bias：FP32
- **关键纠偏：原始 Inkling 的 attention 本来就是 BF16，不是 NVFP4。**"noloop 把 NVFP4 attention 改成 BF16 所以是升精度发布"这个前提不成立——noloop 与原始 ckpt 格式完全同构，120/126 个被编辑的 attention 矩阵以 BF16 落盘是**无损**的（编辑在 bf16 域计算、bf16 域保存）。README 声称 experts/vision/MTP 与 Unbound v3 byte-identical（注：本地 diff-extract 复核发现 v2 有 7 层 w13 expert 的隐藏编辑，见 §4）。
- **noloop 没有任何量化镜像**：HF 全站搜索 `noloop` 命中 16 个 repo，其中 Inkling 相关只有 raspy135 本体；搜索 `Inkling-2-Mini-Unbound` 命中 63 个 repo，全部是 unbound v1/v2/v3/v3.1 或其衍生微调（Fast-pi、AntiOverthink、Maya 等），**无一基于 noloop**。

### 1.2 Unbound 官方 GGUF（nokeepai/Inkling-2-Mini-Unbound-GGUF，实证文件表）

每版本同构五档 + BF16：

| 文件 | 大小 | 等级 |
|---|---|---|
| v3.1-IQ2_M / IQ3_M | 11.2 / 13.3 GB | ~2–3 bit 混合 |
| v3.1-Q4_K_M | 17.8 GB | 4.8bit 级（用户记忆中的"18GB GGUF"即此） |
| v3.1-Q5_K_M | 20.1 GB | 5.7bit 级 |
| v3.1-Q6_K | 23.6 GB | 6.6bit 级 |
| v3.1-Q8_0 | 27.8 GB | 8bit 级 |
| v3.1-BF16 | 52.2 GB | 全量 dequant 版 |

**没有"Q10"档**——GGUF 体系根本没有 10bit 类型，最高就是 Q8_0。而且 GGUF 路线的结构缺陷：experts 必须先 dequant 成 bf16 再重量化（Q4_K_M 对 expert 实际是二次有损压缩），体积还比我们 SQ-10 大 80%。第三方已存在的相关量化：

- `Abiray/...-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF`：只有 IQ2_S/IQ3_S/IQ3_XXS/Q2_K_XL（全是 2–3bit 低位宽），不适用。
- `fritskarl/Inkling-2-Mini-Unbound-v3-Fast-pi-Strata-SQ20`：**有第三方 Strata 格式量化但是 SQ-20 档且基于 v3-Fast-pi 而非 noloop**，且 downloads=0 无人验证。
- `vanch007/Inkling-2-Mini-Unbound-v3-oQ8e-mtp`、`Aule14/...-oQ4e-mtp`：MLX/oMLX 混合精度路线，expert 4–8bit，非 noloop。

### 1.3 结论

不存在可下载的 unbound-**noloop** Q10/SQ-10/任何量化版本。用户"如果他们没发布我们就自己做"的前提成立——**而且我们已经做了**。

## 2. "二次量化"担心不成立——格式分析

担心点："noloop 发布的是高精度编辑版，压回低位宽是二次量化"。逐 tensor 族核查后：

| tensor 族 | noloop ckpt 格式 | SQ-10 处理 | 损失性质 |
|---|---|---|---|
| attention 矩阵（被编辑的 120/126 个 + 未编辑的） | BF16 | → Q8_ROW（每行 int8+f32 scale，44dB SNR） | **单次量化**。与 stock 原始 ckpt 走的路径完全相同（stock attention 也是 BF16）。noloop 编辑以 BF16 无损承载，Q8_ROW 是第一次也是唯一一次有损步骤。 |
| routed experts L0–19 | NVFP4 原生 | **verbatim byte copy** 进 section 4，zero requant | **零损失**。NVFP4 的量化是官方训练时做的（QAD），不是"二次"。 |
| routed experts L20–23 | MXFP8 原生 | **verbatim byte copy**，MX8 codec | **零损失**。 |
| unembed | BF16 | → S6_K | 单次量化，与 stock 相同。 |
| embed / 小投影 | BF16/F32 | Q8_ROW 或 F32 widen | 单次量化或无损。 |

（以上逐行核实自 `tools/pack_unbound_strata.py` 头部注释与编码实现，该布局对照 sq10.strata + 引擎源码经验证。）

**所以 SQ-10 的精度语义不是"比 NVFP4 高/低的单一位宽"，而是混合方案**：experts 保留原生 4-bit/8-bit 格式（无损），attention trunk 用 Q8_ROW（int8，远好于 4bit），unembed S6_K。对 noloop 而言，**从它的 ckpt 转 SQ-10 与从 stock 转 SQ-10 的保真度逐项相同**——edits 落在 BF16 attention 上，而 BF16→Q8_ROW 的 SNR 高达 44dB，0.4–0.5% 的 LoRA 编辑量远在量化噪声之上被完整保留。q44 实测（MMLU 79.0%、noparse 11.0%、GSM8K 86.7%，比 unbound-v3-sq10 全面更好）是该推理的端到端实证。

反过来，**GGUF 路线才是真正的二次量化**：experts 必须 dequant 到 bf16 再压成 Q4_K_M/Q8_0，这也是为什么 17.8GB 的 Q4_K_M 质量体积比被我们 9.75GB 的 SQ-10 碾压。

## 3. 两条路线的成本核算

### 路线 a：自行量化（bf16/mixed ckpt → SQ-10 transcode）——已实测

管线：`tools/pack_unbound_strata.py`（numpy CPU，内存可控，无需 GPU）。本地实测成本构成：

| 步骤 | 实测成本 |
|---|---|
| 下载 noloop ckpt（19.5GB） | hf-mirror ~40 分钟（12-02 记录；走代理更慢，aria2 分块 + 零洞修补管线已存在） |
| merge/pack CPU 重活 | merge 1487s（~25min，run5 记录）；pack 为同量级二十分钟级 CPU 任务 |
| canonical 验收（MMLU n500 + GSM8K n150，GPU） | 与 pack 解耦；q44 两条腿约数小时 GPU 机时，但这是一次性验收，重复 pack 不必重跑全套 |
| **合计（增量复做一个变体）** | **~1.5–2.5 小时无人值守 CPU + 磁盘 ~40GB 峰值** |
| 训练成本 | **0** |

质量证据：noloop-sq10（v1 编辑集）MMLU 79.0%/noparse 11.0%，GSM8K strict 86.7%，q44 verdict **ADOPT**，已成为 production candidate；v2 版 `run5-noloopv2-sq10-sq10repack.strata`（10.4GB，12-03 落盘）也存在。

### 路线 b：在量化版上微调（QA-LoRA / QAT 类）——成本结构

1. **前置死结**：不存在带 noloop 编辑的现成量化基座。要用这条路，得先自己产出一个量化 noloop——即先付路线 a 的全部成本，再叠加训练成本。它不是替代方案，是严格超集。
2. 若退而求其次"在 stock/unbound 的量化版上重做 noloop 式微调"：
   - 需要 GPU 训练设施。本地参照：run5 Tinker GRPO 65 步 × 数十小时 wall-clock（免费层排队+中断+resume），合并时 stochastic rounding 进 NVFP4 已是研究级手工活（merge_adapter nibble-exact 修复、zero-scale 死区 dont-care 位——都是真实踩过的坑）。
   - 文献成本结构（QLoRA 4bit NF4 单卡 24–48h/7B 级；QA-LoRA 需要把 LoRA merge 回量化域，merge 损失是方法核心痛点；4bit 以下 QAT 通常需要全参或大规模数据）。Inkling 30B MoE + loop 结构在任何标准框架（HF PEFT/axolotl）里都没有现成的量化训练支持——`inkling2_loop` 架构连 transformers 5.24 的 AutoModelForCausalLM 都不直接认，QA-LoRA 工具链为零。
   - merge 回量化域时，noloop 的 |ΔW|/|W|≈0.5% 微编辑会被 4-bit/8-bit 量化网格部分吞掉（编辑幅度与量化步长同量级），抗 loop 效果是否幸存需要重新做全套行为验收（loop stress suite、GPQA、跨语言）——这是 noloop 作者自己做过的那种验收，不是跑个 MMLU 能替代的。
3. **成本估算**：云端 GPU 训练数小时至数天 + 工程适配（无现成工具链，预估人日级）+ 行为验收重跑。**比路线 a 高 1–2 个数量级，且终点质量更差**（编辑被量化网格衰减）。

### 对比表

| | 路线 a：直接 transcode | 路线 b：量化版上微调 |
|---|---|---|
| 前提可得性 | noloop ckpt 直接可下载 | 无量化 noloop 基座，需先走 a |
| 计算 | CPU ~25min×2 + 下载 40min | GPU 训练数小时–数天 + 人工适配 |
| 编辑保真 | BF16→Q8_ROW 44dB SNR，0.5% 编辑完整保留（q44 实证） | merge 回量化网格，编辑幅度≈量化步长，部分被吞 |
| experts | verbatim，零损失 | 重量化或冻结矛盾（frozen expert 上 LoRA 无法注入） |
| 验收 | q44 已通过（MMLU 79.0/GSM8K 86.7） | 需重做全套行为验收 |
| 工具链 | 现成、已实战 | 不存在，需自建 |

## 4. 社区先例与坑位（实证）

1. **GGUF 全民二次量化**：所有 unbound GGUF（官方 + bartowski/mradermacher/electroglyph 等镜像）都走 bf16-dequant→requant 路线。官方 repo 连 BF16.gguf（52.2GB）都发布了——说明上游做 GGUF 的第一步就是把整个 ckpt 解量化，再让 llama.cpp 重压。这正是我们 SQ-10 verbatim-expert 路线要避免的。
2. **fritskarl 的 Strata-SQ20**：社区已有人做 unbound v3 的 Strata 量化（SQ-20 档），证明 Strata 格式外溢；但其基于 v3-Fast-pi 而非 noloop，downloads=0 说明未经传播验证。我们的 noloop-sq10 发布后可以填这个生态位。
3. **v2 隐藏编辑的坑（本地 diff-extract 发现）**：raspy135 公开声称"experts byte-identical"**不属实**——v2 在 7 层（4/9/13/18/20/21/22）的 w13 expert 上有真实数值编辑（zero-scale 死区占比 0.000 证实是活性改动），还有层 3 gate_attn 单点 rel=0.24 的重编辑（模型卡声称 126 矩阵，实测 127 张量）。含义：**正确路线是直接消费官方 hf-noloop-v2 ckpt 整体转码，而不是"stock + 手工 patch attention delta"**——extract-apply 路线已因此废弃。这同时强化了路线 a：因为 SQ-10 的 experts 是 verbatim copy，v2 的隐藏 expert 编辑会被自动无损继承，不需要任何特殊处理。
4. **NVFP4 merge 的字节坑**：零 scale 死区 dont-care 位 + −0 编码会让 byte-diff 误报；任何 nvfp4 域编辑/比较必须先扣零-scale 区。这些坑已在 merge_adapter 修复中沉淀，不影响 transcode 路线（不编辑 expert 字节）。

## 5. 推荐与行动方案

**推荐路线 a：hf-noloop-v2 ckpt → pack_unbound_strata.py 直接转 SQ-10。**

理由：成本是路线 b 的百分之一以下；experts verbatim 使 v2 隐藏编辑无损继承；attention 编辑经 BF16→Q8_ROW 单次量化保真度有 q44 端到端实证；管线现成且已产出过 production 验收通过的 artifact。

执行清单（全部有现成资产）：

1. 消费 `~/dageno-modelbench/hf-noloop-v2/`（已下载完成，19.5GB ckpt + mtp.safetensors 字节验证过）。
2. `python tools/pack_unbound_strata.py` 打包 → 9.75GB 级 .strata（v2 版本地已有 `run5-noloopv2-sq10-sq10repack.strata` / `run5-noloopv2-sq10.strata`，若要无 run5 叠加编辑的纯 noloop-v2 版本，按同法重打一次即可）。
3. 验收：复用 canonical harness（mc_eval n500 + gsm8k_eval n150 + loop stress），对照 q44 门禁（MMLU noparse ≤15%、GSM8K strict ≥80%）。注意 GPU 纪律：gpurun.py 唯一入口，单权重加载进程。
4. 不做：不要从 GGUF 反推、不要 extract-apply 手工 patch attention delta（会丢 v2 expert 编辑）、不要在量化域重做 noloop 微调。

风险残余：v2 相对 v1 的质量增量（GPQA +5.6%、跨轮工具循环抑制）是作者自报数字，我们本地的 v2 canonical 验收编号在 q75 链上——落地前确认该链结论，或以同门禁重跑。
