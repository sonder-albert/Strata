# BFCL gen-budget 探针判决:undecodable 是行为病不是预算伪影(2026-12-07 19:00)

> 触发:83 腿 bfcl mainstream(gen512)15.5% undecodable 行的归因——是 meta-narration 被截断的预算伪影,
> 还是行为本身?85 腿以 gen1024(2× 预算)探针回答。产物:eval-results/bfcl_gen1024_run10-step16.json(39.3min,cov1.0)。

## 判决:行为病。预算翻倍只救回 1/35 行,undecodable 集合 97% 重合

| 口径 | gen512(mainstream) | gen1024(探针) |
|---|---|---|
| acc | 0.7917 | 0.7933(+0.17pp,噪声内) |
| undecodable(200 行子集) | 35 | 34 |
| 集合重合 | — | **34/35(97%)** |
| cap-hit(undecodable 中 ntok≥cap) | — | **0/34** |
| undecodable ntok 中位 | — | 77.5(远低于任何 cap) |
| correct ntok 中位 | — | 68 |

## 机制证据:思考段叙述化,从未 emit function call

全部 34 行 gen1024 undecodable 样本的形态一致(抽查 5/5 + json marker 扫描 0/34):
输出是**第三人称思考叙述**("The user wants prime factors of 450. Need use function. Need determine
formatted param..."),在 63-143 token 处自然终结——**不是被 cap 截断,是思考收尾后没有产出任何
function-call JSON**。ntok 中位 77.5 与 correct 行(68)几乎相同:模型在这些行上不是话太多,
而是把"描述要调用什么"当成了回答本身。

## 推论(进训练/发布决策链)

1. **预算侧无解**:gen4096 也不会改变这一批——undecodable 与预算正交。
2. **病根与 math500 的 termination 病同源同向但不同形**:math500 是"不收尾"(研磨),
   bfcl 是"不动作"(叙述代替调用)——两者都是 RL 后行为塑形缺陷,且 run13/14/15 已终审
   "训练侧 termination 方向关闭"覆盖不到这个,因为 stall 惩罚针对的是重复不是无动作。
3. **修复路径只剩两条**:(a) tool-call 格式的 SFT/RLVR 专项(行为塑形,Tinker 通道**可以做**——
   纯 LoRA 标准 API,无架构件需求;这是 termination 线关闭后 Tinker 余额的第一个合格用途候选);
   (b) inference 侧 emit 强制(格式约束解码),ctrlgate 负迁移判例在前,谨慎。
4. acc 0.79 的水分拆解:若 34 行 undecodable 全部转成 correct,bfcl 上限 ~0.96;
   这是发布质量叙述里最大的单口径可解释缺口,值得在 MODEL-CARD 中如实拆解。

## 状态

85 腿落地(cov1.0 verdict ok),探针问题关闭。copyprop-ab 已在跑(18:56 自动接力)。
