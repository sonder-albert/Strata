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

## 10:40 更新——math500 红旗升级为发布级警报

全指标重排(全部 n 满、coverage 1.0、同协议):

| bench | base | run10-step12 | run11-step16 |
|---|---|---|---|
| math500 | 78.0% | **92.8%** | 79.6% ⚠️ |
| MMLU n500 | 57.6%(noparse 160) | 86.6%(noparse 0) | 81.8%(noparse 1) |
| humaneval | 84.15% | 84.76% | 84.15% |

**constraints 配方在 math500 回归 13.2pp、MMLU 回归 4.8pp**,humaneval 打平——这不是噪声。但同时它换来 ifeval +6pp、gsm8k +2pp、loopstress 清零、思考长度 -73%。

**关键判别**(run12 math500 腿已入队 55-math500-run12):
- 若 run12 math500 ≈ run11(~79-80%):constraints 第一轮就是回归源;run12 第二轮(termination 修复目标)无罪但也没能救回
- 若 run12 math500 明显低于 run11:第二轮恶化,run12 不应发布
- 若 run12 math500 显著高于 run11:第二轮部分修复,发布天平倒向 run12

**新第三选项浮出水面**:run10-step12 本身是质量野兽(math500 +14.8pp、MMLU +29pp 即便扣 noparse 口径也有真实增量),缺的是 ifeval/termination。**发布裁决可能不是 run11 vs run12 而是 "run10-step12 + 修复 termination 的最小 run"**——即 run12 设计目标的正确基座也许从来是 run10 而不是 run11。等 run12 math500 落地 + run10-step16 mainstream 三腿(queue 82)一起裁决。

## 10:50 逐题配对分析——机制定位清晰(n=500 全配对)

**配对计数**:both-correct 392 | run10-only **72** | run11-only 6 | neither 30。回归是单向的,不是随机噪声重排。

**难度分布**:L5 难题 run10-only 47 vs run11-only 2(23.5:1);L2 只有 6:0。Intermediate Algebra(27:0)和 Precalculus(15:1)是重灾区——多步符号推理题。

**机制假说[强证据支持]**:run11 completion ntok 中位 **97** vs run10 **200**(-51%)。constraints/cap-hit 训练把"停止思考"的信号学得太强:简单题受益(快且对),L5 多步推理题需要长链,被提前终止导致做错。这与 loopstress 观测一致(think median 256 vs base 941)。

**对发布裁决的含义**:
1. run11/run12 家族**不能作为唯一发布**——math500 L5 回归 47 题是实质质量损失,社区 bench 会立刻打回来
2. "run10-step12 + termination 最小修复"路线权重上升:run10 保住了难题能力(math500 92.8%),缺的是 ifeval/termination/loopstress
3. 理想的下一代训练配方:cap-hit 惩罚应该**按问题难度/推理链长度调制**,或者对 L4-L5 类多步推理题豁免——一刀切的长度惩罚被证明牺牲难题质量
4. 待 run12 math500 落地后验证:run12(第二轮、目标是修 termination)是否比 run11 在 L5 上有所恢复——若恢复,第二轮配方方向正确但不足;若更差,第二轮是进一步恶化

## 11:00 iso-termination 重估——MMLU 口径失真定量化(裁决级)

细节行重析(per-subject 200 行样本层):

| arm | overall acc | noparse | termination_rate | **iso-termination acc**(只算终止的题) |
|---|---|---|---|---|
| base | 57.6% | 160 | 53.6% | **82.0%** |
| run10-step12 | 86.6% | 0 | 100% | **83.5%** |
| run11-step16 | 81.8% | 1 | 100% | 80.0% |
| ctrlgate | 55.8% | 189 | 49.8% | **88.7%** |

**三个判决级事实**:
1. **MMLU 增益几乎全是终止行为修复,不是知识增长**——base 在能终止的题上已 82%,run10 的知识增量只有 +1.5pp。之前警告的口径失真现在定量:27.5pp 里约 26pp 是 completion effect
2. **run11 的 iso-acc(80.0%)低于 base(82.0%)和 run10(83.5%)**——constraints 配方在 MMLU 上也是轻微质量净负,与 math500 回归同向(同一机制:思考截断)
3. **ctrlgate 是本表最有意思的行**:终止时正确率 88.7% 全场最高——门控适配确实在改善推理质量;但它把 termination 从 53.6% 恶化到 49.8%,净效果是整体更差。**ctrlgate × termination 修复的组合理论上限 = 88.7% 正确率 + 100% 终止**——这是训练侧最值得追求的组合,超过所有现有候选

**对发布裁决的修正**:run10-step12 的"质量野兽"形象需要打折——iso-acc 83.5% vs base 82.0%,知识增量只有 +1.5pp,它的强项仍主要是行为修复(termination)+ math500 的真实增益(math500 无 noparse 口径问题,92.8% 是硬数字)。发布故事必须分开讲:math 是真增益,MMLU 是行为修复,ifeval/loopstress 是行为修复——这其实是个连贯且诚实的好故事。

## 12-05 13:10 mainstream 参照系第一批落地:run10-step16 math500 = 94.4%

| bench | base | run10-step12 | run10-step16 | run11-step16 |
|---|---|---|---|---|
| math500 | 78.0% | 92.8% | **94.4%**(n500 cov1.0, 38.5 tok/s, 72min) | 79.6% |
| humaneval | 84.15% | 84.76% | **86.59%** | 84.15% |
| gsm8k strict | — | 93.3% | 93.3% | 94.7% |

- **step16 在 math500/humaneval 上全面 ≥ step12**:step12 本地 ckpt 已不在,无需惋惜——step16 是严格更好的发布基座。
- mmlu-step16 参照腿在跑(12:56 起跑),之后队列手术位 3 的 math500-run12-step16 直接落判决钥匙。
- 裁决矩阵(预注册不变):若 run12-math500 ≈ run11(79-80) → constraints 第一轮是回归源,run12 无罪;若显著高 → 天平倒 run12;**新第三选项权重持续上升:run10-step16(+termination 最小修复)作为发布主线**——它现在 math500/humaneval 双高、termination≈100%(RL 行为),缺的只是 ifeval 与 run12 的第二轮对照。

## 12-05 15:45 iso-termination 表补 run10-step16 行

termination_rate=1.0、cap_hit=0、noparse=0 → iso-termination acc = overall acc = **86.8%**。
对照表(11:00 节)更新后全貌:base 82.0 / run10-step12 83.5 / run11 80.0 / ctrlgate 88.7 / **run10-step16 86.8**。
含义:step16 比 step12 的 iso-acc 再高 +3.3pp——format 配方后段训练仍在改善真实推理质量(不只是行为)。ctrlgate 的 88.7% 仍是唯一更高的行,组合实验(在队)的理论收益空间保持。

## 12-05 15:10 ★ 发布裁决落地:run12-math500 = 86.6%,run10-step16 确立为发布主线

**判决钥匙数字**(全部 n500 cov1.0 同协议):

| arm | math500 | 配对 vs run10-step16 | ntok 中位 |
|---|---|---|---|
| run10-step16 | **94.4%** | — | 217 |
| run12-step16 | 86.6% | only10=**44** / only12=5(8.8:1 单向) | 190 |
| run11-step16 | 79.6% | vs run12: only12=47 / only11=12 | 97 |

**按预注册判决树的裁决**:
1. run12(86.6%)显著高于 run11(79.6%):**第二轮部分修复确认**——termination 修复训练确实挽回了一部分难数学,L4/L5 受损被缓解但未消失。
2. run12 距 run10-step16 仍差 **7.8pp**,配对单向比 44:5,重灾区仍是 L4(14:0)/L5(24:3)——**截断长链推理的根本机制未被 run12 修复**,因为 run12 的 termination 目标本身与"保留长链"存在张力。
3. **裁决:run10-step16 为发布主线**。理由链:math500/humaneval/mmlu(86.8%,termination 100%,cap_hit 0,noparse 0)全维度最高或并列;run11/run12 家族在 math500 上的思考压缩代价是真实且单向的;run12 的 ifeval 优势(32.7 vs 31.8)只有 0.9pp 在噪声带内,不构成翻盘。
4. **残余决策(不阻塞发布)**:run12 作为 "fast-thinking" 变体并列发布的选项保留(ntok 190 vs 217,差距不大,价值存疑);run11(97)思考最短但质量代价太大,不建议发布。
5. **后续训练方向裁决**:termination 修复的正确基座确认为 run10 而非 run11/run12 系——即"run10 + termination 最小修复"路线正式转正。run13 配方设计应以 run10 权重为基座,termination/format 目标用最小干预(难度调制长度惩罚,防止 math500 式截断回归复发)。

**对 ctrlgate×termination 组合实验的影响**:三腿仍在队(math500/mmlu/loopstress @ run10step16+bias)——裁决不变其价值:若组合成立,88.7%-iso-acc 的质量增益可叠在发布主线上,是 post-release 升级路径。
