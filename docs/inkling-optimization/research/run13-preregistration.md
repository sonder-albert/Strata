# RUN13 预注册 —— 停滞触发的空转惩罚(非长度惩罚)

日期:2026-12-06。状态:**已预注册,未点火**(Tinker 免费通道,run10-step16 state 可用性验证在前)。
决策链:math500 失败解剖(12-05 20:05)→ combo 三腿否决 ctrlgate 叠加(12-06 01:30)→ run12 死亡解剖 → 本文档。

## 0. 为什么是现在、为什么是这个变量

三个独立证据在本轮收敛:
1. **math500 解剖**:失败轨迹 ntok 中位是同难度正确轨迹的 2.0-3.3 倍(L4 272→762,L5 395→908);
   正确轨迹长度随难度自然增长(L1 101→L5 395)——**长度本身不是病,无进展空转才是**。
2. **run12 死亡方式**:平坦长度惩罚削掉的是 L4/L5 的正确思考(L4 崩塌 14:0 配对证据),
   prime 变体削掉 boxed 格式——同一错误轴的两个牺牲者。
3. **combo 否决**:ctrlgate bias 负迁移说明"推理期修补"路线在 RL 后模型上不通,
   行为塑形必须回到训练侧——run13 是训练侧仅剩的 termination 改进通道。

## 1. 单变量声明

本轮唯一变量 = **奖励函数中的空转惩罚项**:
```
r = r_base - λ_stall · stall_ratio
stall_ratio = (思考段中无进展 token 数) / (思考段总 token 数)
```
"无进展"的可机器判定代理(按优先级,全部免标注):
- **primary: 8-gram 重复率**——思考段内任何 8-gram 出现 ≥3 次的 token 计为空转
  (run11 已有 ngram-rep 项,但作用于整段且平坦 −0.5;run13 改为比例制+仅思考段)
- **secondary: 停滞窗口**——连续 200 token 内(滑动)无任何以下信号即计停滞:
  数字/等式、新实体首次出现、段落边界;停滞窗口内 token 计入空转
冻结项与 run12 逐位一致(optimizer/lr/steps/rank/group/池/门协议)。base = run11-step16
(run12 已死,与 run12-preregistration 同 base 保析因链连续)。

**禁止同轮叠加**:ctrlgate bias 任何形式的叠加(已证负迁移)、任务模板扩充、
difficulty-conditioned budget(需难度标注,留给 run14 若 stall 版不足)。

## 2. 预注册验收门(canonical protocol)

| # | 指标 | 门槛 | 判读 |
|---|---|---|---|
| H1 | math500 ntok 中位 | ≤ 190(vs run10-step16 的 217,run11 的 97 是下界参照) | 空转被削但正确思考保留 |
| H2 | math500 acc | ≥ 92.0%(vs run10-step16 94.4,容忍 2.4pp) | H2 不过=run12 式误杀,H1 再好也判死 |
| H3 | ifeval strict | ≥ run11-step16 水平 −2pp | 保护线,非目标 |
| H4 | loopstress | 0/24 死锁,think_tok 中位 ≤ 350 | 空转惩罚的自证场 |
| H5 | gsm8k strict | 跌幅 ≤1.5pp | 数学保护线 |

**预注册判读树**:
- H1+H2 双过 → termination-shaping 正确路径确认,run14 候选:difficulty-conditioned budget 或 stall-aware ctrlgate 重训
- H1 过 H2 不过 → 空转定义误杀正确思考(因果方向警告应验):收紧到仅 8-gram 重复(去停滞窗口)再来一轮
- H1 不过 → 8-gram/停滞代理与"真无进展"不对应,需要 token 级信息增量度量——转机制研究不直接再训

## 3. 已知风险(预注册诚实条款)

1. reward hacking:模型可能学会"换着花样重复"(paraphrase-loop)绕过 8-gram——
   验收时人工抽查 20 条 H1 改善最大的轨迹确认是真空转减少而非重述循环。
2. stall_ratio 比例制在长思考上天然更高分母——H2 保护线就是为此。
3. Tinker 免费层 step 预算:16 steps × 32 prompts × 8 group 的 run11/12 同款配置,
   若 free quota 不足则砍 steps 到 12 并标注。

## λ_stall = 0.5 的决定补记(2026-12-06,实现负责人裁决)

预注册文档原未定 λ_stall。定为 **0.5**,理由:对照既有训练项的量级——ngram-rep 是
8-gram×5 命中即 **−0.5 flat**、completion(cap-hit)是 **−0.25 flat**;stall_ratio 是
[0,1] 比例制,峰值 −0.5 与之相当,但它**只随空转覆盖率缩放,不因长度本身惩罚**——
这正是本轮相对 run12 平坦长度惩罚的设计意图。错误答案不吃(correct-only 门),
cap-hit 行照吃(空转到 cap 正是目标病理),answer 通道永不算 stall。token 近似用
word≈token:密集 CJK/LaTeX 思考每词对应更多 token,比例被**低估**——偏保守方向,
不会把罚项放大到真实 token 比例之上。

