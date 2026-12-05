# ctrlgate × RL-termination 组合实验(预注册,2026-12-05 11:25)

状态:三腿已入队(group `54-combo-ctrlgate-run10step16`,prio 54)。
零训练成本:ctrlgate bias 是推理期 `--ctrlgate-bias` 开关,可直接叠加到任何 .strata checkpoint。

## 动机(11:00 iso-termination 重估的直接推论)

run11-vs-run12-verdict.md 11:00 节确立了三个事实:
1. ctrlgate 的 iso-termination MMLU 正确率 **88.7% 全场最高**(base 82.0 / run10 83.5 / run11 80.0)——
   门控适配真实改善推理质量,不是终止行为伪影
2. ctrlgate 把 termination 从 53.6% 恶化到 49.8%,整体净负——quality 收益被行为缺陷吞掉
3. run10 家族 termination ≈100% 但 iso-acc 只有 83.5%

理论组合上限 = 88.7% 正确率 × 100% 终止率,超过所有现有候选。
**未验证的假设:两种机制正交可组合**——bias 是推理期加性干预,RL 行为烙在权重里;
若正交成立,组合应该接近理论上限;若 ctrlgate 的质量增益依赖 base 模型的特定行为分布
(比如"答对但话多"的模式),它叠加到 termination-fixed 模型上可能增益缩水甚至反向。

## 实验设计

intervention:run10-format-step16-sq10repack.strata + INK_CTRLGATE_BIAS(ctrlgate-v1 发布版 bias)
对照系(同协议):
- mainstream run10-step16 三腿(queue 82,在飞)——本组合的 same-checkpoint 无 bias 对照
- math500_run10-format-step12(92.8%)——发布线参照
- mmlu_ctrlgate_n500(sq10+ctrlgate)——bias 在原模型上的对照
- iso-termination 表(verdict 文档 11:00 节)

三腿:mmlu n500 / math500 n500 / loopstress n24,协议与 mainstream 腿逐字一致。

## 预注册判决树

**组合释放候选**(joint-training 可以跳过,直接发布 stacked 配置):
- math500 combo ≥ run10-step16 mainstream + 0pp(不回归)且
- MMLU termination_rate 保持 ~100% 且 iso-acc ≥ 86%(88.7 的部分迁移)且
- loopstress 无回归

**联合训练必要**(bias 与 RL 行为负交互):
- math500 回归 > 2pp,或 termination 跌破 90%,或 iso-acc 反而低于 83.5%
- → ctrlgate × termination 联合训练(Kaggle ctrlgate-v3 配方)立项

**bias 不可移植**(中性结果):
- iso-acc 停在 ~83-84%(叠加后增益消失):说明 88.7% 依赖 base 行为分布
- → ctrlgate 方向的正确用法是"在 RL 后的模型上重新训 bias",ctrlgate-v2-retune 立项

## 禁止事项

- 三腿未全落地前,禁止在任何文档/发布材料引用组合数字
- 单腿结果不做判决(mmlu 先行不代表 math500)
- 与 run12-math500 裁决独立:组合实验回答"能不能叠",run12 裁决回答"发哪个",两者都落地后发布裁决文档统一更新

## 已知风险

1. bias 是在 base sq10 分布上训的;run10 LoRA 合并后 gate 输入分布(gh 统计)已偏移——
   零初始化起点训练出的 bias 对分布偏移的鲁棒性无先验证据。这正是实验要测的。
2. run10-step16 ≠ run10-step12:step12 的 92.8% 是历史最佳但 checkpoint 已不在本地;
   组合若验证为正,后续发布裁决需在 step16 mainstream 数字上做,不跨 checkpoint 比较。
