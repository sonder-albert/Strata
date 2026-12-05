# P1-prefillkv 判决树(pre-registered, 2026-12-05, leader)

四腿:p1-gsm8k-{kvzero,kvmemcpy} + p1-niah-{kvzero,kvmemcpy},均 INK_PREFILL_PASSES=1,SQ-10,seed42 n150。
参照锚:wave20 zero-KV gsm8k 74.7%(n150);full-prefill 基线 gsm8k 68.7%;memcpy arm = commit cd6086242。
注意:gsm8k 是短 prompt——只在 zero-vs-memcpy 上可分;长上下文敏感性唯一证据源是 NIAH 两腿。

## 判决矩阵

| 情形 | gsm8k memcpy vs zero | NIAH memcpy vs zero | 裁决 | 下一步 |
|---|---|---|---|---|
| A | memcpy ≥ zero +1pp | memcpy ≥ zero | **GLM 式免训练 KV 复用成立** | memcpy 翻默认,P2 passskip 训练改 memcpy 语义(<50 行),引擎别名化拿 KV 内存减半 |
| B | memcpy ≈ zero(±1pp) | memcpy ≈ zero | prompt-KV 内容对注意力不敏感,zero 已够 | 维持 zero 默认,**跳过适配训练 entirely**(自杀条款触发);内存收益走 zero 别名化 |
| C | memcpy > zero +3pp | memcpy 明显优 | 训练可进一步提升(迁移差距真实存在) | passskip bias 训练排期提前,`--init-bias-from` ctrlgate 兼容路径 |
| D | zero ≈ full 基线 68.7% 且 memcpy 不差 | 任意 | pass-2/3 prompt KV 本身近似无用 | 重新评估 INK_PREFILL_PASSES=1 作为生产默认(收益 1.47× TTFT 免费) |
| E | NIAH 双臂都崩 vs full | — | pass-1-only prefill 长上下文不可行 | 回退;P1 整条线关闭,转 P3(c 拓扑)评估或放弃 yoco |

## 判读纪律

1. gsm8k ±1pp 为噪声带(n150, seed 固定但 temp 0.6);NIAH 看逐深度桶不看均值。
2. memcpy 腿若 TTFT 与 zero 腿差异 >5%,说明 copy 开销吃掉部分收益——TTFT 数字必须并列报告,不能只看质量。
3. 情形 B 与 D 可同时成立:若 zero≈memcpy≈full,则整条 prefill-passes 线 zero 默认 + 免训练收官,passskip 训练资源全部转给 depthkv/ctrlgate 胜出线。
4. fp8 KV 数值面未在真机验证(Peirce 遗留风险 4):若 memcpy 腿出现离群差,先查 dtype 再下质量结论。

## 与 ctrlgate/depthkv 的接口

- memcpy 不破坏 ctrlgate 门控对象(消息通道 position-local,decode 前向内完整重算)——两臂兼容。
- 若情形 A 成立且 depthkv 也赢,两者叠加顺序:先 memcpy(零训练),depthKV 训练在其上叠加;组合收益是否可乘需单独 A/B,不可外推。
