# run11 vs run12 step16 发布裁决(预注册框架,数据截至 2026-12-05 10:30)

两 run 均为 constraints 配方 step16,同一 repack 管线。裁决问题:哪个进 community 发布/上游 PR 对照组。

## 已落地证据(同协议 seed42, coverage 全 1.0)

| bench | base | run11-step16 | run12-step16 | 判读 |
|---|---|---|---|---|
| gsm8k strict (n150) | 94.0% | **96.0%** | 95.3% | run11 略优,但 0.7pp 在 n150 噪声带内(±1pp) |
| gsm8k tok/s | — | 31.9 | **36.8** | run12 解码快 15%(思考更长的反直觉——注意 wall time run12 更长因为 gen4096 cap 更多命中) |
| ifeval strict (n541) | 26.2% | 32.3% | **32.7%** | 无差异(±1pp 噪声) |
| loopstress loop_rate | 8.3% | **0** | **0** | 打平,两者都消除复读 |
| 思考 tok 中位 | 941 | **256** | 368 | run11 思考显著更短——tokens-per-task 效率 run11 优 |

## 已知的坑

- **MMLU +24pp 不可引用**(iso-termination 口径失真,run11-chain-review.md 已记;需 iso-termination 重测才能用)
- gsm8k 思考长度差异的来源:run11 的 cap-hit 训练信号更强(shorter thinking bias)——对用户体验是优点(回答更快),对难数学是潜在风险(math500 是检验场)

## 待决证据(队列中)

1. mainstream run10-format-step16 三腿(math500/mmlu/humaneval)——**先作为协议参照系落地**,然后同协议跑 run11/run12 的 math500(关键分叉点:run11 短思考是否在难数学掉质量)
2. math500 run11 已有(run11-constraints 目录?核对)vs run12 待排

## 判决树(预注册)

- 若 math500 run11 ≥ run12 -1pp:**run11 胜**(思考短 30% 是真实用户价值,质量不差)
- 若 math500 run11 < run12 -2pp:**run12 胜**(短思考牺牲了难数学,run12 是更平衡的发布)
- 差距在 ±1-2pp 间:发布 run12(保守),run11 作为 "fast-thinking" 变体并列发布

## 禁止事项(预注册)

- 禁止在任一社区渠道引用 MMLU +24pp 数字
- 禁止在 math500 对照落地前发布任何 "run1x 更优" 的总判
