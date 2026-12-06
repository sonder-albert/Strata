# ctrlgate × RL-termination 组合实验终审(2026-12-07)

预注册契约:`ctrlgate-x-termination-combo.md`(2026-12-05)。三腿 12-06 凌晨全部落地,本终审在 12-07 补齐分析欠账。
数据:`/tmp/mmlu_combo-run10step16-ctrlgate_n500.json`、`/tmp/math500_combo-run10step16-ctrlgate.json`、`/tmp/loopstress_combo-run10step16-ctrlgate.json`,全部 cov 1.0。

## 实测数字

| bench | combo(run10-step16 + ctrlgate bias) | 对照(run10-step16 mainstream) | 预注册门 | 判定 |
|---|---|---|---|---|
| math500 | **93.4%** (n=500, cov 1.0) | 94.4% | 不回归(≥ -0pp 理想,>2pp 回退触发联合训练) | **通过**(-1.0pp,未触发联合训练门) |
| MMLU overall | **85.2%** (n=500, noparse=0, cap_hit=0) | 86.8% | — | -1.6pp |
| MMLU iso-acc | **81.5%** (detail-200 样本) | 84.0%(同样本口径) | ≥86% | **FAIL**(-2.5pp,且比对照还低) |
| termination rate | 100%(cap_hit 0/500) | 100% | ~100% | **PASS** |
| loopstress | **0/24 loops**(think_tok median 475) | run10 家族 0-1/24 噪声带 | 无回归 | **PASS**(略优于基线) |

## 判决:**bias 不可移植(第三分支),叠加增益为负——禁止发布 stacked 配置**

预注册判决树三个出口逐一对照:

1. **组合释放候选 FAIL**:iso-acc 81.5% < 86% 门,且——这是比门本身更强的证据——**ctrlgate bias 在 RL 后模型上把 iso-acc 从 84.0% 反向压到 81.5%**。base 上的 +5.2pp 增益(82.0→88.7 的参照系)不仅没迁移,方向都反了。
2. **联合训练必要 FAIL 不触发**:math500 只回归 1.0pp(<2pp 触发线)、termination 满格、loopstress 无回归——负交互不够强到需要联合训练来救。
3. **bias 不可移植确认**:iso-acc 反向迁移是"88.7% 依赖 base 模型的行为分布"的直接证据。机制解读:ctrlgate bias 在 base 上增益的对象是"答对但话多"的行为模式;run10 的 RL 把这个模式训掉之后,bias 作用的行为基底已不存在,残余效果是在已经 shaping 过的终止分布上二次扰动,净负。

**行动映射(按预注册):ctrlgate-retune 立项**——ctrlgate 方向的正确用法是"在 RL 后的模型上重新训 bias"。这与 Kaggle ctrlgate-v3 配方同路,但训练目标底座从 base 换成 run10-format-step16。优先级:低于 loom v6/v7 与 engram(算力倾斜纪律),排队在 ctrlgate 队列(loopgate→ctrlgate 顺序)中按 watchdog 自动推进,不额外插队。

## 对发布裁决的影响

- run10-format-step16 发布位**维持裸模型**,不叠 ctrlgate bias。
- iso-acc 修正表更新:run10-step16 的 iso-acc 参照值修订为 84.0%(n500 detail 样本口径,此前 83.5% 是 step12 的)。combo 行 81.5% 记录为"负迁移证据",不进发布材料。
- math500 上 bias 近乎中性(-1.0pp)是次发现:难度驱动多步推理上 ctrlgate 的质量增益机制(深 pass 加权)可能仍部分存活——ctrlgate-v3 retune 时值得把 math500 作为主验收而非 MMLU。

## 欠账结案声明

至此 eval-orchestrator 遗留 verdict artifacts 全部结案(前期:dcut/packed-repair/CurveK/near-tie/gaprof;本期:combo)。53/54 组队列产物无未分析数据。
