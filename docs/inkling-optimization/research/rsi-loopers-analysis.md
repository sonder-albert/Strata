# Recursive-Self-Improving-Loopers 深度拆解与 Tinker GRPO 管线适配评估

- 调研日期：2026-12-04
- 目标仓库：github.com/eelbaz/Recursive-Self-Improving-Loopers
- 审阅 commit：`765453d13878804c49876a656f39b57a4384dca4`（main 唯一提交，2026-11-26，全仓库仅 1 个 commit）
- 本地审阅副本：`/tmp/rsi-loopers`
- 结论可信度标注：`[代码]`=审阅的源文件确实如此；`[声称]`=README/paper/JSON 声称但仓库无法独立验证；`[推断]`=基于代码的推理。

---

## 1. 一句话结论

**这不是一个通用的"无标注自改进 RL"方法，而是一个针对 Inkling-2-Mini 循环结构特有故障（强制第 4 pass 失稳）的修复 + 用带金标准答案的数学题做的常规 verifier-based RL（他们叫 Loop-Advantage GSPO）。** "无外部 teacher 无标注数据"的说法夸大：reward 用的是训练题自带的金标准答案做字符串/数值匹配，与我们的 Tinker GRPO 完全同构。可搬运的部件有 4 个（见 §5），但其中最重要的 FP-Solve 环节对 unbound-noloop 基座**不适用**，剩余部件增量价值有限。

## 2. 确切机制（代码实证）

### 2.1 两步流水线 `[代码]`

`rse_looper/pipeline.py`：Stage 1 = `fpsolve`，Stage 2 = `gspo`，CLI `rse-looper --stage both`。

**Step 1 FP-Solve（占收益主体）** `[代码: rse_looper/fpsolve.py]`

- 背景：原版 Inkling-2-Mini 的 L6–17 默认循环 3 pass。用自定义 `install_midstack_loop_forward`（`rse_looper/looping.py`，monkey-patch transformers 的 `Inkling2LoopForCausalLM` forward）强制 4 pass 后模型崩溃：DeepScaleR 50.0%→3.1%，repeat loop 95.3% `[声称: general_skills.json, 但现象有 l17_fault.json 的激活记录佐证]`。根因：Layer 17 在 pass 2→3 间单一方向符号翻转（占 pass-shift 能量 75.5%），pass 4 输入超出记忆门训练分布 `[l17_fault.json]`。
- 做法：对 L6–17 的 168 个 BF16/FP32 控制矩阵（q/k/v/mlp message gate 的 down/forget/message 投影、attn o_proj、MoE router `mlp.gate`——见 `DEFAULT_FPSOLVE_SUBMODULES`），逐层解闭式 null-space ridge 方程 `dWᵀ = (G_edit + λ_keep·G_keep + λ₂I)⁻¹ X_editᵀdY/N`（`solve_nullspace_ridge`），把 pass 4 的输出**收缩到 pass 3 的输出流形**，同时用 pass 1–3 激活做 null-space 保护防漂移。48 条无标注合成 prompt（`f"Explain step by step how to solve equation {k}x + {k+3}..."`——注意**默认 prompt 就是数学风格的线性方程**，存在隐性任务偏向）。全程 `torch.no_grad`，353 秒 1 GPU `[fpsolve_results.json]`。
- 关键数字：FP-Solve 编辑 168 个矩阵，**mean rel change 0.246**——这不是小改，是 25% 范数量级的重写 `[integrity_audit.json]`。

**Step 2 Loop-Advantage GSPO（增量小）** `[代码: rse_looper/gspo.py]`

1. **采样**：每代 96 道数学题，3 种推理模式各采 2 条（R3=3-pass、R4=4-pass、RK2=3-pass+层 10–13 的 damped RK 2 步子步进，`rk_beta=0.3`），共 6 条/题，temperature 0.72、top_p 0.95。
2. **打分**：`grade_math_output`（`grader.py`）= 解析 `<|content_text|>` 后的 `\boxed{}` → 字符串规范化 + 分数/浮点等价匹配**训练题自带的金标准答案**。**这就是带标签 verifier，不是"self-verified"**。所谓 self-verified 仅指"没有外部 teacher 模型"，答案标签是现成的。
3. **奖励构造**（`compute_loop_advantage_gspo_groups`）：
   - correct∧completed∧¬repetition → +1
   - repetition → −0.5；截断未完成 → −0.25
   - **deep-rescue bonus +0.35**：R4/RK2 模式解出 R3 模式全军覆没的题（奖励"更深推理带来增量"）
   - Dr.GRPO 无偏组内优势 `A_i = r_i − mean(r_G)`
   - **动态前沿过滤**：全对或全错的题组整组丢弃（= DAPO dynamic sampling）
4. **更新**：GSPO 序列级几何均值重要性比率 + DAPO 非对称 clip（eps_low=0.20, eps_high=0.28），AdamW lr=2e-5（每代 ×0.9^accepted 衰减），24 步/代，~140 秒/代。只训练 `is_editable_param` 白名单内的 326 个 BF16/FP32 控制/路由/attention/短卷积张量（`checkpoint.py`——**不是 LoRA，是对少量张量的全量微调**；24.4B 量化 expert 被 `FORBIDDEN_SUBSTRINGS` 禁改），每代 Frobenius 范数变化硬上限 max_rel=0.05，实测 mean_rel 仅 0.0009–0.0016 `[gspo_results.json]`。
5. **接受门**：64 道 hidden 数学题 × 3 模式 = 192 次 greedy 评测，规则（`accept_3regime_rsi_step`）：任一模式 correct 数下降 >2 拒绝；repeat 率恶化拒绝；total_correct 更高 或 持平且 completed 多 ≥4 才接受。试 scale 1.0/0.6 两档，实际 4 代全部选了 0.6 的半量更新 `[gspo_results.json]`。patience=3 早停，实际跑了 4 代。

### 2.2 训练环境 `[代码]`

纯 CUDA + NCCL DDP（`torch.distributed`，`experts_implementation="grouped_mm"`），默认 `--gpus 0,1,2,3,4,5` 即 6 卡。`preflight_gpu_check` 无 CUDA 直接报错。**Apple M1 Max / MPS 完全无法运行**；其"local"营销词指"本地 GPU 集群"而非笔记本。模型架构依赖 transformers 主仓的 `Inkling2LoopForCausalLM`（`src/transformers/models/inkling2_loop` 存在于 transformers 主仓，已核实 GitHub API）。

## 3. Benchmark 数字可信度评估

### 3.1 怎么测的 `[JSON + README]`

- DeepScaleR-Test n=64、GSM8K test n=128、LCB v6 n=32、Olympiad n=64、MMLU n=285、ARC/HS/WG n=300，greedy 解码，`grade_math_output` 判分。所有数字只有 `results/*.json` 汇总文件，**仓库没有 benchmark harness 代码**——没有评测脚本、没有数据准备脚本、没有 prompt 模板文件、没有逐题输出。`grader.py` 里写了配对 bootstrap CI 和 permutation test 工具函数，但**任何 results JSON 里都没有使用它们**，全部只报点估计。
- "blind"的含义：作者声称测试集不参与训练/门控。无法验证——train/gate JSONL 均未发布。

### 3.2 统计显著性 `[推断]`

n=64 时 ±12pp 的 95% 二项置信区间半宽。DeepScaleR 3-pass 50.0%→68.8%（+18.8pp）勉强显著；LCB n=32 的 +6.2pp（11/32→13/32，只多对 2 题）**完全不显著**；GSM8K +2.3pp（多对 3/128）不显著；MMLU +1.0pp 不显著。真正能站住的只有："4-pass 从崩溃恢复到可用"和"DeepScaleR/Olympiad 数学提升"。

### 3.3 营销性夸大 `[README 原文对照]`

- "+20.3pp blind math"：是 4-pass 70.3% 对比 **3-pass** base 50.0%——跨计算量对比（多付 33% 推理计算）。同计算量对比（3-pass vs 3-pass）是 +18.8pp。而相对"自然基线"4-pass 3.1% 的 +67pp 提升则主要是 FP-Solve 修复了人工制造的失稳，属于恢复而非增益。
- "无标注数据"：训练 reward 需要金标准答案（`grade_math_output(raw, r["answer"])`），只有 FP-Solve 阶段真的无标注。
- GSPO 对总收益的贡献：hidden gate 57.8%→62.5%（+4.7pp，n=192，仍然只是 gate 集而非 blind 集）；DeepScaleR 4-pass 42.2%→70.3% 这段没有逐代分解，无法归因 FP-Solve 与 GSPO 各占多少。
- 单 commit、零 issue/PR 互动、无独立复现。HuggingFace `Ex0bit/Inkblot-2-mini` 页面在调研时无法访问确认（网络受限），权重是否真实可下载未验证。

### 3.4 社区评价

X/Twitter 搜索（2026-11-27 前后）仅有零星转发 README 内容（"10 分钟自改进"式复述），无独立复现帖、无技术质疑帖。Reddit/HF 未见讨论串。**该工作目前处于"无任何第三方背书"状态**，所有数字按"作者自报"处理。

## 4. base 是原版还是 unbound？

**原版 `thinkingmachines/Inkling-2-Mini`** `[integrity_audit.json: "model_architecture": "thinkingmachines/Inkling-2-Mini"]`。整个方法的**前提**就是原版模型的"pass 3 是训好的不动点、pass 4 失稳"这一特有结构。raspy135 的 noloop 权重编辑版是**去掉循环**的路线，与"稳定并利用更多 pass"的路线**方向相反、互斥**。对 unbound-noloop 基座：

- FP-Solve 无意义：没有 pass 3 不动点可作对齐目标，"收缩 pass 4 到 pass 3"没有对象。
- R3/R4/RK2 多模式采样无从谈起（noloop 已经只有 1 pass）。
- 唯一可迁移的是 Step 2 的 RL 骨架（奖励设计、接受门、GSPO 比率），但这些与具体循环结构无关。

## 5. 与我们 Tinker GRPO（run8/run9/run10）的对应关系与可搬运部件

本质确认：**他们的 Step 2 就是一种 RL with verifier-generated reward**，与我们 gsm8k strict_quality + boxed_format_penalty 同族。逐项对应：

| 部件 | 他们 | 我们 run10 | 搬运价值 |
|---|---|---|---|
| verifier | boxed 提取+数值等价匹配+格式完成度三因子 | strict_quality + boxed 罚项 | 已等价，无需搬 |
| 重复惩罚 | 8-gram 出现 ≥5 次 → −0.5（`detect_repetition`） | boxed 污染罚 | **值得搬**：n-gram 重复检测比 boxed 污染更通用，可直接加到 reward，防止 RL 把模型推向退化复读 |
| 截断惩罚 | 未完成 −0.25 | 无 | **值得搬**：区分"答错"与"没写完"，避免长 CoT 被隐式惩罚 |
| 动态前沿过滤 | 全对/全错题组丢弃（Dr.GRPO+DAPO） | 未确认 | **值得搬**：GRPO 里全对/全错组的优势恒为 0，白算 forward；过滤可省算力并防梯度噪声 |
| 非对称 clip | 0.20/0.28（Clip-Higher） | Tinker 默认 GRPO | 低优先：Tinker importance sampling loss 封装了比率，非对称 clip 支持情况需查 Tinker 文档，且收益未经 ablation 证明 |
| GSPO 序列级比率 | 几何均值序列比率替代 token 级，消除 MoE 路由方差 | Tinker token 级 | **理论上有价值**（MoE 模型 token 级比率噪声大是 GSPO 论文动机），但 Tinker 是否暴露序列级 loss 组合自由度需验证；且他们无 ablation |
| 接受门 | 64 hidden 题 ×3 模式 greedy，严格不降才合并 | 无（每步直接提交） | **最值得搬**：这是防 reward hacking/防过拟合训练集的核心机制。我们目前没有"验证集门控才保留 checkpoint"的环节 |
| FP-Solve | 闭式权重编辑 | 不可行 | Tinker 不暴露原始权重；noloop 基座上无意义。**不搬** |
| deep-rescue bonus | +0.35 给深模式独有解 | 无对应模式 | noloop 基座无多模式，**不搬** |

## 6. 建议行动（优先级排序）

1. **零成本高价值**：在 run11 的 reward 里加 8-gram 重复惩罚（仿 `detect_repetition`：ngram=8, min_repeats=5）和截断罚（无 `<|content_text|>` 闭合/无 boxed → −0.25）。这两个直接针对我们 boxed 污染罚之外的退化模式。
2. **低成本高价值**：把训练题组过滤逻辑前置——全对/全错的 prompt 组不进 loss（Tinker 端组内优势为 0 时跳过 forward_backward，省 30–50% 算力，他们实测 active frontier 仅 ~31/96 组）。
3. **中成本高价值**：建立 hidden-gate checkpoint 选择协议——每 N 步在留出 gsm8k 子集（n≥128，greedy）评测，严格不降才继续/才作为最终发布 checkpoint。这是对他们方法中唯一真正"防自欺"的环节，也是我们目前最缺的。
4. **不做**：FP-Solve/多 pass 模式/RK2 damped 子步进——与 unbound-noloop 路线互斥；不要把 Inkblot-2-mini 当作可直接对比的基线（其 base 不同、计算量不同、数字未独立复现）。
5. **若想要 loop 方向收益**：正确路线不是这个 repo，而是我们自己的 DFlash2/LoopCD 草稿-验证方向（推理侧收益，不改权重）。

## 7. 引用速查

- FP-Solve 闭式解与编辑目标：`rse_looper/fpsolve.py` `solve_nullspace_ridge` / `run_fpsolve_on_model` / `DEFAULT_FPSOLVE_SUBMODULES`
- 默认 48 条数学风格校准 prompt：`fpsolve.py` `main()`（`f"Explain step by step how to solve equation {k}x..."`）
- 循环 monkey-patch 与 RK2：`rse_looper/looping.py` `install_midstack_loop_forward` / `run_damped_rk_layer`
- 奖励/bonus/过滤：`rse_looper/gspo.py` `compute_loop_advantage_gspo_groups`（+0.35 / −0.5 / −0.25 / 全对全错丢弃）
- GSPO+Clip-Higher loss：`gspo.py` `gspo_dapo_sequence_loss`（eps 0.20/0.28，log-ratio clamp ±4）
- 接受门：`gspo.py` `accept_3regime_rsi_step`（任一模式 correct 降 >2 拒绝）
- 编辑白名单/专家禁改：`rse_looper/checkpoint.py` `is_editable_param` / `FORBIDDEN_SUBSTRINGS`
- 判分器：`rse_looper/grader.py` `grade_math_output` / `detect_repetition`（8-gram×5）
- 数字原始出处：`results/fpsolve_results.json`、`results/gspo_results.json`、`results/general_skills.json`、`results/integrity_audit.json`
- base 模型身份：`results/integrity_audit.json` `model_architecture` 字段
- transformers 确有 `inkling2_loop` 架构：GitHub API `huggingface/transformers` 仓 `src/transformers/models/` 目录列表（2026-12-04 核实）
- 无独立复现的 self-disclosure：README §3 "Scope, Sample Sizes & Reproducibility"
