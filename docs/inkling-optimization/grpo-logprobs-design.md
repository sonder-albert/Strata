# GRPO rollout logprobs 设计（v0 草案）

Wave 14 · 2026-11-29 · 作者：leader（待实现）

## 目标

GRPO 在线训练需要每条 rollout 的**逐 token logprob**（行为策略 π_rollout 下的），用于重要性采样比 π_ref/π_rollout（或 PPO clip）。
当前 GEN 协议只回 token id（`T rid tok`），没有 logprob——run2 数据集不能直接用，只能做 SFT/蒸馏。
本设计让 logprobs 成为协议一等公民，使 run3+ 的轨迹直接是 GRPO 可用资产。

## 协议扩展

```
GENERATE rid maxgen temperature=T seed=S logprobs=1 tok,tok,...
  → T rid token lp          (lp = 采样分布下的 logprob，float，6位小数)
  → DONE rid generated prompt_len prompt_ms dec_ms reason ...
```

- `logprobs` 默认 0（生产 serving 零开销）；collector 显式开。
- 后向兼容：`T` 行字段数从 3 → 4，消费端按字段数解析。

## 语义与实现要点

### 1. logprob 的分布口径 = 采样分布（temperature 缩放后、截断前）

GRPO rollout 的"行为策略"就是采样时的分布：p(x) ∝ exp(logit(x)/T) 在 top_k/top_p/min_p 约束内。
实现上必须注意 `ink_sample_top` 只在 **K≤128 个候选内**归一化：
- p(x) 的分子 = exp((lg[x]-mx)/T)；
- 分母 Z = Σ_{i<keep} exp((tv[i]-mx)/T)，keep 是 top-p/min-p 截断后的保留数；
- **超出 K 的尾部概率被采样器视为零**，所以 logprob 必须用同一口径：
  `lp(x) = (lg[x]-mx)/T - log(Σ_{i<keep} exp((tv[i]-mx)/T))`
- 恰好 `ink_sample_top` 内部已经算出这个分布，把它暴露出来即可（返回值或 out 参数），**不需要全词表 logsumexp**——零额外扫描开销。

### 2. repetition penalty 的一致性

`sample_logits` 先就地改 lg（penalty），再采样。logprob 必须用 penalty 之后的 logit——
这是行为策略的真实分布，与训练时重放的口径一致（训练时 evaluator 不设 penalty，
IS ratio 会吸收这个差异，这是标准做法，vLLM/SGLang 同款）。**必须在数据格式里记录
采样参数**（temp/penalty/top_k/top_p），训练端可自由选择是否修正。

### 3. 贪心路径

greedy 时 lp = 归一化后 top1 的 logprob（同口径，T 视为 1 或按请求值——记录实际值即可）。
对 GRPO 无用（贪心没有探索），但 t06 质检/回放一致性检查有用。

### 4. 投机解码（draft-on）的适用性

Leviathan 拒绝采样保证 emitted 分布与目标逐位一致，因此 draft-on 下的 lp **理论上等于目标
模型在该位置的 logprob**。但实现复杂度高一档（要知道每个 accepted token 对应哪一行 verify
row 的目标 logits）。**v0 决策：logprobs=1 与 draft 互斥**——collector 已经 `--draft off`，
不冲突。draft-on 采集留作 v1，届时在 spec 验收采样器内记录。

### 5. 开销

非贪心路径复用已有候选数组，额外成本 ≈ 0（几次 exp/log）。
全词表扫描被明确拒绝（V=155k ×4B ×每token ≈ 1ms+/tok，15% 级减速，不可接受）。

### 6. 数据格式（collector 侧）

```json
{"rid": "r12", "problem": "...", "answer": "...",
 "temp": 0.6, "top_k": 64, "top_p": 1.0, "rep": 1.0,
 "token_ids": [...], "logprobs": [...],   // 等长
 "ntok": N, "finish": "eos", "completion": "..."}
```

### 7. mock 覆盖

ink_prefix_mock 的 MockBackend logits 是确定性的——在 mock 回归里加一个场景：
logprobs=1 请求，验证 T 行第 4 字段存在、值与手工重算的 softmax 一致（±1e-5）、
greedy/采样两路径都覆盖。不能失败的 gate 不是 gate：必须断言字段**存在**而非仅不崩。

## 与 PassComposer cut3 的写集冲突说明

本设计的触碰点在采样器函数（ink_sample_top/sample_logits/sample_candidates 签名 +
spec 验收采样器）和 GEN 协议输出处，与 cut3 的行预算调度逻辑**不共享函数体**，
但同在 ink_serve.h。实现时 rebase 到 cut3 之后（或并行时按函数粒度合并）。

## 排期

run2（进行中）是最后一个无 logprobs 数据集，仍可用于 SFT/质量分析。
run3 之前实现本设计 → GRPO v1（numeric reward 子集 3367 题，reward_judge 已交付）解除阻塞。
