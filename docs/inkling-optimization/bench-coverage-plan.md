# 主流 bench 覆盖计划（上游 PR 前置）

用户要求：提交上游 PR 前"测主流的 bench 测一轮之后看看有没有什么问题再提交"。
当前已测：HumanEval 57.3%（gen 短文，pass@1）；GSM8K 68.7%（gen320）/85.7%（自然结束子集）；MATH-500 排队中（queue9）。
对于 NVFP4 kernel PR（#7458）和后续 SF4/循环投机 PR，建议的最小 bench 矩阵：

## Tier 1（必须，PR 前置）
| bench | 测什么 | 状态 | 预计成本 |
|---|---|---|---|
| HumanEval pass@1 | 代码生成 | ✅ 57.3% | 已测 |
| GSM8K (gen768 口径) | 数学推理 | ✅ 68.7% 基线 / 修复后确认 | 已测 |
| MATH-500 | 竞赛数学 | ⏳ queue9 | ~2h GPU |
| 长上下文 retrieval (NIAH 类) | KV 路径正确性 | ⏳ queue15 已武装（fp16 vs fp8 双腿） | harness 已交付 |

## Tier 2（应该，发布级）
| bench | 测什么 | 状态 |
|---|---|---|
| MMLU (zero-shot 生成式) | 知识广度 | ⏳ queue16 已武装（mc_eval.py, n=1500 采样, letter-parse） |
| IFEval (strict) | 指令遵循+长输出病理 | ⏳ queue18 已武装（ifeval_eval.py, 541 全量, google 官方 checker vendored） |
| ARC-C (zero-shot 生成式) | 常识推理 | ⏳ queue16 已武装（全量 1172） |
| throughput 矩阵 (parallel 1/4/8/16 × context 1k/4k/8k) | serving 扩展性 | 部分（parallel8 59.5tok/s） |

## Tier 3（nice-to-have）
LiveCodeBench、GPQA（需要 judge）、长文本 MT-bench。

## 执行注意
- lm-eval-harness 接入：strata serve 不是 OpenAI 兼容协议——要么写本地 harness adapter（GEN 协议包装成 OpenAI-ish API，~150 LOC），要么用 lm-eval 的 local-completions 接口。**这是排队队列之外的工作，适合 CPU 时间写**。
- NIAH 可以用现有 GEN 协议自写（~80 LOC），不需要 lm-eval。
- 所有 bench 必须在同一二进制+同一 pack 上跑，结果进 SKILL.md 一张总表，PR body 引用。
