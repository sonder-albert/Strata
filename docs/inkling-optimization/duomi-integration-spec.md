# DuoMI 跨 pass 路由正则 — latentmoe/ctrlgate 训练集成规格（2026-12-01）

触发证据：q33 实测跨 pass 专家重合 ≈ 随机（training-free dedup 死证）；
DuoMI (arXiv 2611.33952) 是零推理成本的训练侧解法（looped OLMoE +1.74pp）；
GLM-5.4 跨 pass 复用的旗舰先例。canonical-evidence.md 已判"训练线确认拨款"。

## 机制调查结论（transformers 4.x Inkling loop 实现，modeling_inkling2_loop.py:1380-1440）

- pass 结构是**顺序循环**：pass0 先行，`for loop_idx in range(1, num_passes)` 逐 pass 重放
  core 层（core_start=6, core_end=18, 12 层 × 3 pass = 36 次 MoE 前向/token）。
- **decoder_layer 模块实例跨 pass 共享**——同一个 nn.Module 被调用 3 次。forward hook
  无法从模块自身区分当前是哪个 pass。
- **实现方案**：hook 计数器。训练循环里每个 optimizer step 开始时归零 per-layer 计数；
  MoE 路由 hook 第 k 次触发即第 (k % num_passes) 个 pass（pass 内层序固定，token 维度
  在 batch 内同步——所有 token 同 pass 同层一起算，hook 触发次数精确等于 pass 数）。
  这比改 modeling 文件侵入小，且在 ctrlgate/latentmoe/engram 三个 payload 里可复用。
- 路由决策捕获点：Inkling MoE 的 router 在 mlp 块内（route_scale=8.0, sigmoid+bias）。
  hook `mlp` 输出不够——需要 hook router logits 或重算（latentmoe payload 已经在
  hook 位置重算 original mlp，同点加路由捕获成本近零）。

## DuoMI 损失（按论文摘要还原，细节待 Kaggle 通道恢复后对照原文校准）

- round-level marginal MI：鼓励**同一层跨 pass 路由分布**有结构（不是均匀）——
  边缘熵正则；
- token-level conditional MI：给定 token，跨 pass 的专家选择应**相关**（复用）——
  条件熵正则；
- 两个系数是超参（论文用搜索；我们的起点：总正则权重使梯度量级 ~5-10% 主损失）。
- **与 latentmoe 的交互未决**：DuoMI 正则作用于 router  logits/选择；latentmoe 把
  router 移进 latent 空间。正则应该作用在 latent router 上还是原 router 的蒸馏目标上？
  假设：作用在**实际生效的** latent router（训练后部署的就是它）。风险：latent 维度
  压缩本身可能改变路由相关性结构——这是一个需要在训练中观测的未知（记录跨 pass
  重合率曲线作为训练指标，不只盯 loss）。
- **与 ctrlgate 正交互不冲突**：ctrlgate 调 gate logits，DuoMI 调 router 分布，表面独立。

## 集成点

1. `train_latentmoe_cloud.py`：hook 内增加 per-(layer,pass) 路由 top-8 索引捕获
   （已有 mlp 捕获的同一 hook 点）；step 末计算 DuoMI 正则项加入 loss（env 或 arg
   开关，默认关——A/B 对照是硬要求，无对照的正则效果不可归因）。
2. `train_ctrlgate_cloud.py`：ctrlgate 冻结 backbone 但 router 分布仍被输入分布
   影响——DuoMI 在 ctrlgate 训练中**不适用**（router 不可训）。不加。
3. 训练指标增加：跨 pass 重合率（q33 同口径）每 eval_every 步打印——判决 DuoMI
   是否真在改变路由结构，而不只是 loss 下降。

## 预注册判决门（进训练前冻结）

- 对照腿：同数据同步数 ±DuoMI，唯一差异正则项开关。
- 成功标准：(a) 跨 pass 重合率从 ~0.55/8 升到 ≥2.0/8（训练后推理时可测量）；
  (b) canonical 质量不回退（GSM8K strict 变化在 ±3pp 噪声带内）；
  (c) 引擎侧收益验证：重合率提升后 wave28 expert merging 模型的理论字节节省
  ≥30%（从 ~10% 提升）才值得后续引擎工程。
- 失败处理：若正则把重合率推高但质量回退超带 → 降权重重试一次；再败则 DuoMI
  在 Inkling fixed-backbone distillation 框架内不适用（论文是从头训练），记录并关闭。
