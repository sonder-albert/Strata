# run7 设计草案（2026-12-02，待候选选择结果后启动）

## 一句话

run7 = run5 配方的**早停修复版** + **Dimuon vs Adam 优化器 A/B**，目标锁定
run5 崩溃轨迹暴露的两个问题：过压缩塌缩 + 优化器侧稳定性未知。用户新约束：
Tinker 已充值 $10（Adam 免费层之上仍有采样成本预算），优化器统一 muon 偏好
在 Tinker 上由 DimuonOptimizerConfig 首次可表达。

## 从 run5 学到的三条硬约束（每条对应证据）

1. **黄金区在 step 12-21**（reward 0.50-0.70，think_tok 700-1221）；
   step24-30 塌缩到 0.11-0.38（过压缩）；step36+ 恢复但 anchor_loss 0.7→1.6 漂移。
   => run7 步数改为 **28 步封顶，每 4 步一个 checkpoint**（step 8/12/16/20/24/28），
   候选评估只从 step12-24 里选。run5 的 60 步设计在这个 reward 结构下必然过冲。
2. **塌缩的三个候选机理无法在事后区分**（reward 结构过强 / anchor 权重不足 /
   优化器噪声放大）。run7 用 A/B 隔离其中可隔离的一条：优化器。
   reward 配方本身不动（保持与 run5 可比，否则归因混乱）。
3. **anchor_loss 漂移是不可逆信号**：step36+ 的恢复区 checkpoint 大概率已不可信
   （hf-noloop-v2 行为基底漂移）。run7 增加 anchor_loss 的早停哨兵：
   若 anchor_loss 连续 3 步上升且突破 1.2，run 立即停，已存 checkpoint 全部保留。

## A/B 设计（唯一实验变量）

| arm | optimizer | 其余 |
|---|---|---|
| A（对照，复制 run5 核心） | Tinker 托管 Adam b1 0.9/b2 0.95 lr 1e-4（w31 默认） | 完全相同 |
| B（实验） | DimuonOptimizerConfig(type='dimuon', version=1) + DimuonParams(learning_rate=1e-4, grad_clip_norm=1.0, beta1=0.9)（字段名已对 SDK v0.40.1 源码核实：是 `learning_rate` 不是 `lr`；config 只有 type+version 两个字段） | 完全相同 |

判决点（不改 reward 也能读出）：
- arm B 的 step12-24 reward 轨迹是否仍塌缩（塌缩时点 + 深度对比）
- anchor_loss 轨迹斜率
- 两 arm 各自最佳 checkpoint 的 canonical gsm8k + loopstress 对比
若 Dimuon 塌缩显著更浅/更晚 => muon 家族成为默认；若一样塌 => 塌缩归因收敛到
reward 结构，run8 改 reward（length penalty 软带加宽 / brevity 结构调整）。

成本估算：每 arm 28 步 × 32 题 × 8 rollouts ≈ run5 的 47%，两臂合计 ≈ run5 一个 run。
用户已批 $10 充值，run5 实耗待查（Tinker 控制台）——启动前核实余额。

## 不变项（与 run5 逐字一致）

基座 stock、LoRA rank32 attn+mlp、math-only 池、loop share 0.40、caps 4096/8192、
anchor-part answer 196 条、concurrency 24、mining 步骤、eval 协议（EVAL-PROTOCOL.md 沿用）。
merge 目标仍是 hf-noloop-v2 谱系（unbound 系），除非候选选择结果推翻。

## 新增：轨迹数据采集（用户 priority-1 要求）

run7 的采样 rollouts 本身就是轨迹数据——在训练 harness 里增加**全量 rollout 落盘**
（prompt + 完整 thinking + answer + reward 分量 + 步号），输出 jsonl 到
`tinker-run7/trajectories/`。这批数据是 arch-adaptation（latentmoe/engram/dsa）
的分布内训练材料起点，也服务 dflash2 重训线的真实分布对齐。成本为零（顺手落盘）。

## 启动前置条件（全部满足才按按钮）

1. run5 候选选择完成（5 候选 gsm8k+loopstress 网格，GPU 链排队中）——若某候选已达标，
   run7 的目标函数可能要改（达标线附近微调 vs 继续压 loop）
2. Tinker 余额核实（$10 充值到账）
3. ~~Dimuon API 形参复核~~ ✅ 已核（2026-12-02，tinker v0.40.1 optimizer.py：
   DimuonParams 必填 learning_rate，可选 grad_clip_norm/beta1；DimuonOptimizerConfig
   无额外超参。Adam 对照沿用 AdamParams/AdamOptimizerConfig，注意 Adam 的 config type
   字面量是 'adamw'）
