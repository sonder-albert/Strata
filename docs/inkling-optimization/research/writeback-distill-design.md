# write-back 少 pass 蒸馏管线设计（2026-12-04）

性质：设计 + 零 GPU 实现（MVE 草案在 `../kaggle-train/payload/train_writeback_cloud.py`，
合成数据自测通过）。未启动任何云上训练。输入：LoopMLM 一手原文（arXiv 2611.33468
HTML/PDF 已抓取核验，非 hallucinated ID——v1 [cs.CL] 24 Nov 2026，
"Learning from Recurrence: Internalizing Depth-Induced Preferences in Looped Language
Models"，Chen/Elsdon/Goksen）、本机 transformers 官方
`modeling_inkling2_loop.py`（inkling2_loop）、run9/run10 trajectory
全量存档、wave55/negative-results/canonical-evidence 已锁事实。
证据分级：**[原文]**=论文一手、**[repo]**=官方建模代码、**[实测]**=本项目记录、**[推断]**=分析外推。

---

## 1. 机制拆解：LoopMLM vs Inkling 拓扑

### 1.1 LoopMLM 的实际配方（一手核验，纠正二手转述的精度）

[原文，arXiv 2611.33468 §2.2-2.3/C.3]
- teacher：冻结的 pre-update checkpoint，以 teacher depth r_T **贪心**解码每个 prompt
  一条 continuation（≤512 token，含 stop token），**不用参考答案、不做正确性过滤**，
  截断样本也保留；
- student：同一模型，**只有共享循环块 F_θ 可训**（OLMo-2 1B 上 32 个 tensor、
  268M/1.49B=18% 参数），embedding/input stack/injection projection/output stack/head 全冻；
- 损失：**completion-only next-token CE**，归一化到 batch 内 target token 总数；
  **显式不加 teacher 概率上的蒸馏项**（"no distillation term on the teacher
  probabilities is added"）；
- 训练深度 r_L=1：前向单 pass，loss 读在该 pass 之后，反传只经单 pass；
- 优化：AdamW β=(0.9,0.95) 无 weight decay，lr 3e-6，10 步线性 warmup 后 cosine，
  batch 16 序列，grad clip 1.0，3 epoch（GSM8K 池 6 epoch），BF16 compute + FP32 params；
- 关键结果：r_L=1 训练在 r_E=4 推理上**优于** r_L=4 训练（GSM8K 62.70 vs 56.86）；
  更新后的块只用在 pass 2-4 即可恢复 6.29/6.52 的全量增益（56.18→62.47 vs 62.70）；
  **该优势在无 input injection 的匹配模型上消失**（无 injection 时 r_L=4 ≥ r_L=1）。

### 1.2 Inkling 的 recurrence 到底是哪一族——restart + message passing 的逐点对照

[repo，modeling_inkling2_loop.py `Inkling2LoopTextModel.forward`]

Inkling 每个 pass 的实际计算：

```
pass 0:   h = pre_loop_h                      # loop core 第一遍,无 messages
pass p≥1: h = pre_loop_h                      # ← RESTART:每个 pass 从 pre-loop 状态重新开始
          for layer in core[6:18]:
              msg = message_input(prev_block_states, prev_final_hidden, layer)
              h   = layer(h, block_states, messages=msg, ...)
coda:     h = final_input(block_states, h)[0] # attention-res 混合后过 norm+head
```

对照 LoopMLM 的三族拓扑：

| 机制 | LoopMLM injection 型 | LoopMLM 无 injection 型 | Inkling 实际 |
|---|---|---|---|
| 循环状态初始化 | 随机 s0 + 每 pass concat 输入栈输出 e | s0=e，纯状态迭代 s_i=F(s_{i-1}) | **每 pass 重启到 pre-loop 状态**（比 injection 更强的输入重注入：不是 concat 而是一次性覆盖） |
| 跨 pass 信息载体 | 循环状态本身持续存在 | 循环状态本身 | **状态不延续**；唯一通道是 message passing：`message_input` 用学习 query 对上一 pass 的 block boundary states + 上一 pass 最终 hidden 做 attention 检索，每层取 4 条 message（q/k/v/mlp） |
| 信息进入方式 | concat[e, s] 进投影 A_ψ | 无（就是状态本身） | `Inkling2LoopMessageGate`：`(1-forget)⊙h + msg_gate⊙m`，forget/message 均为逐通道 tanh 门，作用于 q/k/v/mlp 四个输入点 |

**判定：Inkling 不属于论文的任一对比臂，但机制上更接近 injection 型而非无 injection 型** [推断]：

1. 无 injection 型的定义特征是"状态持续迭代、无输入重注入"——Inkling 恰恰相反，
   每个 pass 完全重启到 pre-loop 状态，原始输入信息零衰减地重新进入循环。
   这满足了 input injection 的**功能核心**（每 pass 都能直接看到输入栈输出），
   差别只是注入方式是 restart 而非 concat。
2. 但 Inkling 的跨 pass 通道比论文窄得多：论文里循环状态全量持续，
   Inkling 只剩 attention 检索出来的 4 条 message/层。write-back 的迁移依赖
   "单 pass 学来的更新在深 pass 的状态分布上仍然有用"——若 message bottleneck
   使深 pass 状态分布与单 pass 差异过大，迁移会弱。**这就是 probe 要裁决的事。**

### 1.3 合法 student 形态

[repo+推断]

- **r_L=1（主）**：`loop_num_passes=1` 时 forward 退化为 prelude(6) + core(12) +
  coda(6) = 24 visits 的单次扫过。这是架构内生的合法形态——`loop_num_passes` 是
  config 值，forward 循环按它动态执行，passes∈[1,3) 的循环体直接为空。
  cache 追加逻辑同样按 `loop_num_passes` 分支，无需任何 monkeypatch。
  因为共享权重，r_L=1 训练出的更新天然写回同一个 core，r_E=3 推理时三个 pass
  全部使用更新后的权重——这正是 write-back 的"reuse"语义，也是论文最强结果
  （r_L=1 > r_L=4）的直接对应。
- r_L=2/3（对照臂）：passes≥2 时 message gate 才被激活。注意 **r_L=1 训练
  根本不经过 message gate**——它是 injection 依赖性的天然探针：若 r_L=1 的成功
  依赖 injection 型拓扑而非跨 pass 通道，Inkling 上应当复现；若复现失败而
  r_L=2/3 成功，说明跨 pass 通道（message passing）必须进入梯度路径，
  配方需要改造为 r_L=2。
- **student 与部署形态解耦**：训练得到的是共享 core 上的 LoRA 增量，合并后
  同一个 checkpoint 可以以任意 pass 数 serving。验收同时测 r_E=1/2/3。

### 1.4 可训权重面

**主臂：attention-only LoRA rank 32，只加在 loop core（物理层 6-17）** [实测+repo]：

- 目标模块（每层 5 个）：`self_attn.{q_proj,k_proj,v_proj}.linear` +
  `self_attn.o_proj.{gate_proj,linear}`——即社区共识的 q/k/v/o/gate 面
  （wave55 §3.1：rank32 attention-only 与全部四家社区 post-train 编辑面一致；
  expert 不动有 router 编辑失败记录背书）。
- 只加 core 的理由：write-back 的因果声明是"更新共享循环算子"；prelude/coda
  不在循环内，加宽只会稀释因果。这也与论文"只更新 F_θ，其余全冻"同构。
- **与论文的偏差（必须登记）**：论文更新共享块全部参数（18%）；我们只训
  attention 投影的 LoRA 增量（core 12 层 × 5 模块，约 17M LoRA 参数，
  且表达限秩 32）。容量风险是真实存在的，见 §5 R3。
- 备用面（仅在主臂显示"方向正确但幅度不足"时启用，属独立预注册臂）：
  core 的 message-gate 三矩阵（down/forget/message proj）加入 LoRA——
  但这些模块只在 r_L≥2 才有梯度，与 r_L=1 主臂不兼容，因此它属于 r_L=2 对照臂
  的扩展，不是主臂的补丁。
- 优化器：**AdamW**（run8 已锁，dimuon 未达 margin）。lr 1e-4（LoRA 惯例，
  与 run9 一致）——注意论文的 3e-6 是全量 core 参数尺度，不可直接搬到 LoRA；
  此偏差登记在案，pilot 前 50 步的 loss 曲线作为 sanity gate。

---

## 2. 管线设计

### 2.0 总览

```
run9 trajectories (28 steps × 256 rows, TMLv0 通道格式 rollout 存档)
   │  build_writeback_pool: 结构卫生过滤 + (id,group_idx) 去重保最新
   ▼
蒸馏池 ~4.0M completion tokens（4,259 样本，见 §2.2）
   │  tokenize: prompt 用 TMLv0 渲染(effort 0.9), completion 重建成
   │  通道序列(think 通道 → text 通道 → end_sampling), prompt 段 mask
   ▼
r_L=1 前向（loop_num_passes 覆盖为 1）+ completion-only CE
   │  core attention LoRA r32, AdamW lr 1e-4, batch 16, cosine
   ▼
合并 LoRA → canonical 评测 r_E∈{1,2,3}: gsm8k strict/lenient + loopstress + ifeval
   │  对照臂 r_L=3 同数据同配置（机制 probe,见 §2.5）
   ▼
预注册验收门（§2.4）判决
```

### 2.1 损失形态：completion-only CE，不用 KL，不用 hidden 回归

选择 **completion-only next-token CE**，理由：

1. **与论文配方逐字一致** [原文]：LoopMLM 显式不用 teacher 概率蒸馏项，
   CE 路径在三个模型深度、六个基准、多数据池上全部验证过。我们要移植的是
   一个已验证配方，不是发明新配方——第一臂零偏差是单变量纪律的要求。
2. **run9 存档没有 teacher logits** [实测]：KL 需要 teacher 概率分布，
   trajectories 只存了文本（think_ids 填充失败，见 §2.2 数据契约）。
   要 KL 就得在训练时跑一遍 teacher 前向——算力翻倍且引入第二个实现变量。
3. hidden 回归是错误工具：论文的核心发现是"recurrence 主要重排 top 候选的
   概率"（top-1 在 95.6% 位置不变），行为监督的载体是 continuation 本身；
   hidden 回归既没有论文证据，也把"行为"错换成"表征" [推断]。
4. CE on continuation 的一个已知代价：run9 数据是**采样**（temperature）而非
   论文的贪心 continuation。Table 6 显示 sampled(T=0.7,k=10) target 比 greedy
   弱（avg +2.0% vs +4.6%）——这是已登记的保真度损失，pilot 可接受，
   正式臂升级为贪心再生成（§2.2 数据增强）。

### 2.2 数据：run9 存档够用，格式精确重建，phase-B 再升级

**存量盘点（实测，2026-12-04 统计）**：

| 口径 | 行数 | completion tokens（think+answer） |
|---|---|---|
| run9 全部 28 文件 | 7,168 | 8.49M（think 5.69M + answer 2.80M） |
| 结构卫生过滤 + (id,group_idx) 去重保最新 step | **4,259** | **≈4.05M** |
| 同上但只用 step≥20（格式更干净段） | 1,801 | ≈1.30M |
| run10-format 11 文件（strict 奖励修复后，滚动中） | 2,816 | 2.25M |

去重顺序契约：**先按 (id,group_idx) 取最新 step，再做卫生过滤**——若最新行是
截断残骸则整个 key 丢弃，不回退到旧 step（同一 prompt 混入两个行为分布会污染
单变量归因）。pilot 池（min_step=20）内 quality>0 占比 1124/1804 ≈ 62%，
全量池 2800/4259 ≈ 66%——"无正确性过滤"意味着约 1/3 训练信号来自错误答案，
这是配方语义的一部分，不是数据质量问题 [实测+原文]。

论文的量级参照：10K 题 ≈ 1M target tokens/epoch × 3 epoch 已达全效；
30K 题 ≈3M tokens/epoch 增益最大（avg +5.9%）[原文 Table 6]。
**结论：run9 去重后 ≈4.0M tokens 与论文最优量级同档，零额外生成成本，
pilot 不需要补充 self-generated** [推断]。

**卫生过滤是结构性的，不是正确性过滤**（论文精神保留）：
- 丢弃：empty answer 且 cap_hit 的截断垃圾、runaway=True、两者皆空的退化行。
  理由：这些不是"深度执行的行为实现"，而是 RL 采样事故的残骸；论文保留的是
  贪心 ≤512 token 的截断（仍是连贯贪心前缀），性质不同。
- **不按 quality/reward/正确性过滤**——主臂严格遵守论文的 unfiltered 原则；
  正确性过滤（STaR 式）只许作为独立对照臂，因为它正是论文所不做的。
- quality 分布留作事后分析：池内 qpos（quality>0）占比按 step 记录进 manifest。

**格式重建（TMLv0 通道契约，数据契约级细节）** [repo，vendor/rollout.py]：
- Inkling 生产格式是双消息通道：`<|message_model|><|content_thinking|>...<|end_message|>
  <|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`，
  控制 token id：MESSAGE_MODEL=200001, CONTENT_TEXT=200004, CONTENT_THINKING=200008,
  END_MESSAGE=200010, END_SAMPLING=200006。
- run9 存档把 thinking/answer **分通道存为文本**，原始 completion ids 未保留
  （train_run9.py 的 think_ids 补丁填充失败，key 存在但全为 None）[实测]。
- 因此蒸馏样本重建为：prompt 用 TMLv0 renderer（effort=0.9，与 rollout 一致）
  渲染 token 序列；completion = tokenize(thinking) 包进 thinking 通道 +
  tokenize(answer) 包进 text 通道 + END_SAMPLING。逐 token 重 tokenize 与原始
  rollout ids 不保证一致（BPE 边界效应）——**已登记的近似**，影响面是 token
  边界的少量偏移，不改变语义内容；phase-B 贪心再生成时此问题自然消失。
  训练 loss mask 掉全部 prompt token 与通道控制 token，只计内容 token。
- GSM8K test 污染筛查：按论文纪律做 word-5-gram Jaccard≥0.8 对 canonical n150
  题面的筛查，命中剔除并计数（论文对 4,214 题做过同款审计，我们照做）[原文+推断]。

**phase-B 升级（预注册的第二阶段，不进 pilot）**：用冻结的最强 ckpt 以
canonical 评测模板**贪心**重生成 target，消除"采样 vs 贪心"和"重 tokenize"
两个近似。若 pilot 过门，这是正式臂的数据动作。

### 2.3 算力估算与平台

每步成本对比既有 ctrlgate/loopgate 训练（它们每步跑两次完整 3-pass 前向，
已实证 Kaggle T4x2/L4x4 与 A800 均可承载）[实测]：

| 项 | ctrlgate/loopgate（已验证可行） | writeback r_L=1（本设计） |
|---|---|---|
| 前向 visits | 2 × 48 = 96 | 24 |
| 反传深度 | 48 visits | 24 visits |
| 相对成本/步 | 1.0× | **≈0.3×** |
| 序列长度 | 512 | ≤1536（completion 均值 ~950 tok） |

量级估算 [推断，粗算]：bs16 × seq≈1024 一步在 L4x4 上估 8-15s
（NF4 backbone + LoRA，1-pass 24 visits）；4.0M tokens ≈ 4,000 samples/epoch
≈ 250 steps/epoch，3 epoch ≈ 750 steps ≈ **数小时级，单臂总量个位数小时**。
- **平台首选：Kaggle L4x4**（quota 12-05 reset，weekly 30h 足够主臂 + 对照臂）。
- 备选：百度 A800 80GB（ctrlgate 已在该链路完成过训练，路径成熟）[实测]。
- Tinker 不用于此：本管线是自管 HF 训练循环，不是 GRPO；余额留给 run10。

### 2.4 预注册验收门（canonical n150，同 binary A/B）

参照系 [实测]：teacher（run9-step28，3-pass）strict 90.7 / lenient 97.3；
裸 2-pass 6.7%；训练 fold 800+tok 16%；跨 ckpt fold 14%；noloop-sq10（1-pass 谱系，
非本管线产物）strict 86.7。**门必须显著强于全部已死基线。**

| # | 指标 | 门槛 | 失败处置 |
|---|---|---|---|
| G1 | r_E=1 gsm8k strict | **≥60%** 且 **≥ 未训练 1-pass 对照 +8pp**（对照先行测量，见注） | 未达 → 查 r_L=3 对照臂：若对照臂过门则判"跨 pass 通道必须入梯度"，配方改造 r_L=2；两臂均败 → 路线证伪（§5 R1） |
| G2 | r_E=2 gsm8k strict | **≥75%**（teacher 的 ~83%，且数倍于裸 2-pass/fold 已死基线） | 未达但 G1 过 → 判 2-pass 是病态中间态，不阻塞 1-pass 结论但记入报告 |
| G3 | r_E=3 gsm8k strict | 不低于 teacher 90.7 − 2pp（**复用增益门**：write-back 不许伤害原深度） | 跌超 → 判 LoRA 过拟合采样噪声，降 epoch/lr 一次；再犯则证伪容量面 |
| G4 | lenient number | 任一 r_E 不低于 teacher −1.5pp | 数学能力硬门，同 wave55 format 轮纪律 |
| G5 | loopstress | 0/24 不变，mean ntok ±15% | 超 → 判长度/终止行为漂移，查 cap_hit 样本入池比例 |
| G6 | ifeval strict | 不差于 teacher −2pp | 格式外溢检查 |

注：未训练 1-pass 对照（原 ckpt loop_num_passes=1 的裸 strict）尚无 canonical
数字——已知的 1.25% 是 LoopSkim 浅 readout 探针，不是完整 1-pass 前向 [实测，
canonical-evidence q27]。**对照测量是验收的一部分，与蒸馏训练并行排队，
成本只是一次 n150 eval。** 若裸 1-pass 意外已 ≥55%，G1 的 +8pp 相对门成为主判据。

**vacuous 防线**：训练前 10 步必须打印 LoRA 参数 grad witness（非零范数）+
loss 下降曲线；r_L=1 forward 的 visit 计数 witness（应为 24 次 core/prelude/coda
层触发）打印一次。无 witness 的训练结果不算证据。

### 2.5 机制 probe 设计（回答"message passing 是否等价于 injection"）

probe 不是附加实验，它就是主线实验的对照结构：

- **臂 A（主）**：r_L=1，core attention LoRA。对应论文最强配置。
- **臂 B（对照）**：r_L=3，同数据同 LoRA 面同 epoch。对应论文的 full-depth 臂。
- 判决矩阵（数据驱动，非二元）：
  - A ≥ B（r_E=3 strict）：与论文 injection 型一致 → restart+message passing
    功能等价于 injection，write-back 原样可移植。**这是期望结果。**
  - B > A 且 A 仍显著超对照：跨 pass 通道必须入梯度 → Inkling 的 message
    bottleneck 使单 pass 状态分布不足，配方改造为 r_L=2（成本/收益折中）+
    message-gate 入 LoRA 面。
  - 两臂都无效：write-back 在 Inkling 拓扑上不可移植 → 路线证伪，回退到
    §5 R1 的替代方案。

---

## 3. MVE 实现状态

`docs/inkling-optimization/kaggle-train/payload/train_writeback_cloud.py` 已实现：

- `iter_trajectory_rows` / `build_writeback_pool`：jsonl 读取、先按 key 去重取
  最新 step、再做卫生过滤（顺序即语义，见 §2.2）；
- `build_channel_completion`：TMLv0 通道重建（thinking→thinking 通道、
  answer→text 通道、END_SAMPLING 收尾，控制 token 不训）；
- 样本组装：prompt 段 + 控制 token 全 mask，只训内容 token；
- `LoRALinear` 手工 LoRA 注入（不依赖 peft 的 target_modules 字符串匹配——
  Inkling 的 q/k/v 投影内层全叫 `linear`，suffix 匹配会误伤），只挂 core
  层 6-17 的 5 个 attention 投影；
- `force_train_passes`：loop_num_passes 覆盖 + 断言；
- 训练循环：AdamW、cosine、grad clip、grad-witness、completion-masked CE 全链路；
- `--selftest`：合成数据单测（池构造/过滤/去重、通道重建 token 序列精确性、
  mask 正确性、LoRA 零初始化恒等性 + 梯度可达性、pass 覆盖断言），
  **不加载真模型，CPU 秒级**。

## 4. 执行计划（leader 审查后）

1. pilot：臂 A + 裸 1-pass 对照测量并行，Kaggle L4x4，~3-4h 训练 + ~2h eval；
2. pilot 过 G1 才烧臂 B（对照机制 probe）；
3. 两臂落地后决定配方终态 → phase-B 贪心数据重生成 → 正式臂 → canonical 全门验收。

## 5. 风险清单与证伪条件

| # | 风险 | 证伪/确认证据 | 应对 |
|---|---|---|---|
| R1 | **write-back 在 restart+message-passing 拓扑上不可移植**（论文警告的 injection 依赖性在 Inkling 上以坏消息形式兑现） | 两臂 r_E=3 strict 相对对照均无 ≥+3pp 增益，且 r_E=1 不达 G1 | 路线证伪。回退方案：(a) 接受 pass-count RL（run9 在训的 w1=0.2 通道）为唯一减 pass 路径；(b) write-back 改造为 r_L=2+gate 面再试一次——仅此一次，避免不死不活 |
| R2 | **message bottleneck 使 r_L=1 状态分布不覆盖深 pass** | 臂 B 显著优于臂 A | 配方改造为 r_L=2 + message-gate LoRA；不是路线死刑，是"训练深度必须 ≥2"的拓扑事实 |
| R3 | attention-only LoRA r32 容量不足（论文更新全 core 18% 参数） | 臂 A 方向为正但幅度小（+2-4pp 级），且 loss 早已平台 | 不自动扩面——扩到 core 全量或非 expert 矩阵需独立预注册（expert 不动的纪律仍硬约束） |
| R4 | 采样 target 的噪声上限（论文：sampled 比 greedy 平均增益减半） | pilot 增益为正但小于论文预期量级 | phase-B 贪心重生成，这是已计划动作不是失败 |
| R5 | 重 tokenize 的 BPE 边界漂移改变样本分布 | selftest 只能验证逻辑，无法验证与原始 rollout ids 的一致率 | 训练前用 100 个样本做 tokenizer round-trip 报告（think_tokens 数 vs 重 tokenize 长度的偏差分布）；偏差 >5% 的样本剔除 |
| R6 | boxed 格式污染随蒸馏固化进 LoRA（run9 step<20 样本含 `\boxed{160\text{ minutes}}` 式污染） | 验收时 boxed 污染率分解（沿用 wave55 strict-miss 分解脚本） | 数据侧优先用 step≥20 子池（1.3M tokens 仍够 pilot 量级），或等 run10-format 池成熟；**推荐 pilot 即用 step≥20 子池**，成本是覆盖减半 |
| R7 | 蒸馏把 RL 的 length/loop shaping 行为冲掉（CE 不知道哪些行为是奖励塑形出来的） | loopstress mean ntok 漂移超 ±15%（G5 触发） | G5 已覆盖；触发后试混合 10% 自然文本的抗漂移臂 |
| R8 | prompt 渲染与 rollout 时实际 renderer 不完全一致（tinker renderer 版本漂移） | round-trip witness：用 renderer 渲染已知 prompt，与 vendor/rollout.py 的 TMLv0 结构对照 | 训练前一次性 witness，不一致则以 vendor 手工拼接为准（控制 token id 已硬编码可复现） |

## 6. 引用（全部一手核验）

- https://arxiv.org/abs/2611.33468 — LoopMLM/preference write-back（HTML+PDF 已抓取，
  关键数字引自 §2.2-2.3/3.1-3.5/C.1-C.3 原文）
- 本机 `/opt/anaconda3/envs/pytorch_venv/lib/python3.13/site-packages/transformers/models/inkling2_loop/modeling_inkling2_loop.py`（forward/message gate/final_input/attn-res）
- `/Users/sonder/dageno-modelbench/tinker-run8/vendor/rollout.py`（TMLv0 通道格式）
- `/Users/sonder/dageno-modelbench/tinker-run8/train_run9.py`（trajectory dump 契约）
- 项目内：wave55-posttrain-format.md §2.2、negative-results-loop-inference.md、
  canonical-evidence.md（q27/q44/裸 2-pass/fold 基线）
