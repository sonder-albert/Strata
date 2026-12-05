# MoLT × Inkling-2-Mini：本地差分校准（ctrlgate/p1-tap/Kaggle 执行链）

日期：2026-12-03。性质：只读静态核查；未改代码、未跑 GPU、未动队列、未提交 git。
本文**不重复**两篇一手精读（`molt-analysis-2026-12-03.md`、`molt-adaptation-analysis.md`）的论文综述与架构判决，只回答四件本地差分问题：

1. ctrlgate payload 的 `--p1-weight` 是否真的实现了 MoLT loop forcing；
2. 3-pass 下现有 pass-1 tap 的语义边界；
3. Kaggle kernel 以最低成本执行 `p1-weight ∈ {0, 0.25, 0.5}` 扫描的可行路径；
4. 本地事实与两篇分析是否有冲突。

结论先行：**`--p1-weight` 现在是“账本上有、训练上无”的死监督**——它会把 loss 数字改掉，但对 ctrlgate 唯一可训练对象（pass-conditioned message-gate bias bank）**没有 autograd 路径**。在它修好之前，`{0,0.25,0.5}` 扫描在数学上等价于同一训练跑三遍。两篇精读对这条实现的背书需要按此校准。

---

## 1. 核查对象与证据点

本地证据全部来自当前 checkout 与同机文件，不回溯二手转述：

- 训练 payload：`docs/inkling-optimization/kaggle-train/payload/train_ctrlgate_cloud.py`
- Kaggle 打包：`/Users/sonder/dageno-modelbench/kaggle-ctrlgate/{run.py,kernel.py,build_ctrlgate_kernel.py,kernel-metadata.json,push.log}`
- HF 语义：`transformers 5.24.1` 的 `models/inkling2_loop/modeling_inkling2_loop.py`（本机 `/opt/anaconda3/envs/pytorch_venv/...`）
- 推理侧对照：`engine/src/inkling2/metal/ink_metal_runner.h`、`ink_metal_ops.metal`、`ink_metal_mpp.metal`
- 既有判决档案：`docs/inkling-optimization/research/{molt-analysis-2026-12-03.md,molt-adaptation-analysis.md,ctrlgate-division-probe.md,canonical-evidence.md}`

---

## 2. `--p1-weight` 不等于 loop forcing：梯度路径核查

### 2.1 MoLT loop forcing 的必要条件

论文意义上的 loop forcing 不是“给某个浅 pass 也记一项 CE”这么简单；它要成立，浅 pass 的监督必须能训练到**会影响该浅 pass 自身或后续反馈接口**的参数。MoLT 里这天然成立：loop 参数跨 pass 共享，且反馈接口（memory KV / decoder 投影）本身在训练图里。

ctrlgate 不是这个形态。它冻结整个 backbone，只训练 `PassBiasBank`：

- `train_ctrlgate_cloud.py` 中 backbone 全部 `requires_grad_(False)`；
- 可训练参数只有 `bank.bias[4][12][2][2][2304]`；
- `GateBiasPatch` 只包装四层 message gate，且 gate 只在 `messages is not None` 的 pass ≥1 触发；
- 第一 pass（pass-1）**没有 messages**，因此 pass-1 的计算根本不经过 bank。

### 2.2 pass-1 tap 在计算图中的位置

payload 在物理层 17（`LOOP_END - 1`）注册 forward hook，抓“每步第一次 firing”的输出：

- `layers[LOOP_END - 1].register_forward_hook(_p1_hook)`；
- hook 内若 `'hidden' in p1_capture` 就直接返回，保证只抓第一次；
- 训练循环在每步 rollout-A capture 后 `p1_capture.clear()`，再进入 grad forward；
- 命中后用 `final_norm` + `lm_head` 算 `ce1`，再按 `loss = (1-w)*loss + w*ce1` 合并。

这段实现本身和注释一致；问题不在 hook 抓错了层，而在**抓到的这个张量与可训练参数之间没有因果边**。

### 2.3 因果顺序决定梯度为零

HF 语义里，loop 的因果方向是单向向后的：

- 第一 pass 先跑 `layers[loop_start:loop_end]`，**无 messages**（`modeling_inkling2_loop.py` first-pass loop）；
- 后续 pass 从 `pre_loop_hidden_states` 重启，并用 `message_input(previous_block_states, previous_hidden_states, ...)` 读取前一 pass（同文件 remaining-pass loop）；
- 所以依赖方向是：`pass-1 输出 → pass-2 messages/gates → 最终 loss`。

反向依赖不存在：`pass-2 的 gate`不可能影响`pass-1 的输出`。autograd 只能沿计算图反向传播，不能逆着时间让“后来的门”去训练“先前的结果”。因此：

- `ce1` 的计算图只包含冻结的 backbone 权重、输入 embedding、pass-0/pass-1 的 cache/conv 计算；
- `bank.bias` 的第一次影响发生在 pass-2 的消息门，位于 `ce1` 的**下游**，不在其上游；
- 对 `loss = (1-w)*final_ce + w*ce1` 做 `backward()` 时，`w*ce1` 项贡献到 `bank.bias.grad` 的梯度恒为 0（更准确地说，bank 对 `ce1` 不可达，该项对可训练参数无效应）。

**校准结论**：

- 注释里“Gradients reach the bank only through the gate outputs, which is exactly the lever we are adapting”在**最终 CE**上成立，在**pass-1 CE**上不成立；pass-1 CE 的“gate outputs”发生在它之后。
- 这和 `--kv-prob` 是否开启无关。kv-remap 只决定 K/V 门是否还有梯度（`ctrlgate-division-probe.md` 已证明 kv 步里 k/v bias 梯度死），不改变 pass-1 tap 的时间方向死刑。
- 所以 `--p1-weight` 当前不是 MoLT Table 3 的 Inkling 移植；它只是一个会污染训练 loss 报告的 readout 项。把扫描结果解释为 loop-forcing 证据会是** vacuous experiment**。

---

## 3. 3-pass 下 pass-1 tap 的语义边界

即便未来把它接到一个可训练表面上，这个 tap 也只能代表一个受限语义，不能自动外推成“每 pass 监督”。

1. **它只覆盖 pass-1，不覆盖 pass-2。** 3-pass 模型有两个 messaged pass；hook 只抓第一个 firing，后续 revisit 被主动忽略。它能回答“浅 pass 可否读出”，不能回答“中间 pass 与末 pass 的监督零和如何分配”。
2. **它是 pre-coda 读出。** tap 抓的是 loop core 末端 hidden，然后直接过 `final_norm + lm_head`；真实推理的读出还要经过 coda（物理层 18–23）。这与引擎里的 LoopSkim/early-exit probe 是同一近似族（runner 注释明说用 pre-coda hidden 做 probe），可用于方向判断，但不是严格部署读出路径。
3. **它不是严格 shared-readout。** MoLT 的 shared-readout 是各 loop 共享同一个预测接口以对齐表示；这里复用了最终 `norm+lm_head`，但绕过了 coda，所以只满足“同一 head”的一半语义，未满足“同一完整读出栈”。
4. **序列对齐是逐位置 next-token CE，带 padding 忽略。** 训练里 `gold = ids[:,1:]`，padding 用 eos 填充并在 CE 里 `ignore_index=eos`，这没错；但它意味着 tap 评估的是普通 LM 目标，不是任何 reasoning-aware 目标。
5. **与 kv-remap 世界耦合。** 在 `--kv-prob` 步里，pass-1/2 的 cache 读被 remap 到 rollout-A 的 detached last-pass KV；这训练的是“KV 共享世界”的补偿，不是 fresh-KV 正常推理世界。`ctrlgate-division-probe.md` 已经指出这导致 k/v 门梯度死亡；对 pass-1 tap 的解释也必须分 kv-world / fresh-world，不可混读。

---

## 4. Kaggle 最低成本执行路径：先修语义，再谈扫描

### 4.1 现状资产

`/Users/sonder/dageno-modelbench/kaggle-ctrlgate` 已经是正确方向的最小骨架：

- `build_ctrlgate_kernel.py` 把 `payload/*.py` 嵌进单文件 `kernel.py`；
- `run.py` 已支持 env 注入：`STEPS/SEQ_LEN/BATCH/GATE_ONLY/P1_WEIGHT`；`P1_WEIGHT` 存在时会追加 `--p1-weight`；
- `kernel-metadata.json` 指向 `canhun2026/inkling-ctrlgate-adapt`，private、GPU、internet 打开；
- 但 **`KV_PROB` 没有注入通道**（`run.py` 只处理 `GATE_ONLY` 与 `P1_WEIGHT`）；
- 输出固定为 `/kaggle/working/ctrlgate_adapter.pt`，同 kernel 内连跑会互相覆盖；
- `push.log` 记录到 2026-12-03：Kaggle 周 GPU quota 30h 已满，watcher 已在等 12-05 左右 quota reset。

### 4.2 最关键修正：扫描前必须先证伪/证实“梯度死”

最低成本不是立刻扫三臂，而是先加一个**10 步内可完成的梯度见证**：

- 在第 0 步 `loss.backward()` 后打印 `bank.bias.grad.abs().max()`；
- 同一 step 再单独对 `ce1.backward(retain_graph=True)` 打印一次；
- 若二者相同路径都为 0/None，就证实 `p1` 项对 bank 无训练效应；若运行环境未来改了结构，则可立即可见。

这一步不改变训练配方，却是扫描能否成立的 P0 验收门。按当前代码静态推断，结果会是 0。

### 4.3 如果目标是“现在就能得到有用信息”，有两条低成本路

**路线 A（推荐，保持纯侦察）：把 p1 tap 降级为诊断，不把它当训练驱动。**

- 维持 `--p1-weight` 现状，但报告里只把 `ce1` 当 readout，不宣称 loop forcing。
- 扫描意义改为：在 kv-prob/world 组合下观察 shallow readout 与 final CE 的相关性。
- 这不需要新架构，但也**不能**回答 MoLT loop forcing 是否有效；它回答的是“浅 pass 读出是否随 gate 适配改善”。

**路线 B（若真要测 loop forcing）：让 pass-1 监督作用到一个真实的上游可训练面。**

可选最小改造（按侵入性升序）：
1. 给 pass-0/pass-1 的控制面新增一个 zero-init 可训练偏置（例如 loop-core 入口或 pre-coda 读出口的 per-pass bias），让 `ce1` 至少能影响它；
2. 解冻一小段共享 trunk 子空间（高风险，违背 frozen-backbone 纪律，不推荐首选）；
3. 将目标从 ctrlgate 换成真正跨 pass 共享参数的接口适配（memory/loop-control 矩阵面），那才是 MoLT loop forcing 的同构对象。

在没有完成路线 B 之前，`{0,0.25,0.5}` 扫描不应占用 GPU quota。

### 4.4 若仍执行扫描，最低成本打包方式

如果上级仍决定先跑经验扫描，最低成本不是三个独立 kernel 重复下载/转换，而是**单 kernel 内顺序多臂**，但需要两处小改（本任务未实施，仅记录）：

- `run.py` 增加 `P1_WEIGHTS` 逗号列表循环与 `KV_PROB` 注入；
- 每臂输出改名 `ctrlgate_adapter_p1{tag}.pt`，避免覆盖；
- 复用同一 `/tmp/ckpt-bf16` 与 `train_texts.jsonl`，只在同一 session 内顺序 train 三次；
- `kernel-metadata.json` 另存一份 sweep kernel id，避免覆盖现有单臂 kernel。

成本量级：checkpoint 下载+转换只在首次发生；1500 steps 单臂是小时级，不是分钟级。三臂连跑会吃接近一整个 Kaggle session 的 GPU 时间；在周 quota 已见顶的现实下，这个扫描只有在“梯度死”修复后才有理由排队。

---

## 5. 与两篇精读的冲突/校准点

### 5.1 直接冲突：`p1-weight` 的可训练性背书不成立

- `molt-adaptation-analysis.md` §4.2 称 MVE-0 是“零新参数、零新代码、应立即做”的三点扫描，并说读出 final CE/pass-1 CE/canonical A/B；
- `molt-analysis-2026-12-03.md` §4 也把 loop forcing 加权视为零成本立即可借的训练超参；
- **本地核查修正**：在 ctrlgate 这个冻结 backbone、只训 pass-conditioned message-gate bias 的表面上，`p1-weight` 对可训练参数无梯度，三点扫描不可判别。两篇的“值得做”方向可以保留，但**不应指向当前 payload 的 `--p1-weight` 扫描**。

### 5.2 轻微冲突：`kernel.py` 归属表述

- `molt-adaptation-analysis.md` 证据速查把 `docs/inkling-optimization/kaggle-train/kernel.py` 与 ctrlgate payload 放在同一执行链语境；
- 实际上该 monolithic `kernel.py` 是 **engram graft** kernel；ctrlgate 的执行链在仓库外 `/Users/sonder/dageno-modelbench/kaggle-ctrlgate/`。这不影响论文判断，但会影响“如何最低成本执行”的操作结论。

### 5.3 已被本地新证据修正、但方向不变的点

- 旧“跨 pass K/V 语义不兼容”前提已被 2026-12-03 errata 推翻：正确配对复测显示跨 pass K cosine ≈0.94–0.96，V 0.74–0.90。两篇精读的主文档若没有吸收这条 errata，涉及“语义不兼容”的段落都应视为过时。
- 这条修正**不**改变本文对 `--p1-weight` 的判断：跨 pass KV 是否冗余，与 pass-1 CE 是否能训练 ctrlgate bank，是两个独立问题。

### 5.4 无冲突但需要防误读的点

- `molt-analysis-2026-12-03.md` 标题句写 Inkling 是“24 层×2pass”；后文与 `arch-adaptation-design.md` 均已校准为固定 **3-pass**。本文所有 pass/tap 讨论按 3-pass 语义执行。
- ctrlgate canonical 正向结果（q54：GSM8K strict +4.0pp）依然成立；本文挑战的是“p1 tap 是 loop forcing 移植”这一训练语义，不是 ctrlgate 既有部署效果。

---

## 6. 分阶段验收矩阵（修正版）

### P0：静态/形状验证（纯本地，禁止 GPU）

目标：证明扫描是否有资格存在。

- 必做：
  1. 对照 `train_ctrlgate_cloud.py` 与 `modeling_inkling2_loop.py`，确认 pass-1 无 messages、bank 首次作用于 pass-2；
  2. 检查 `run.py`/`kernel.py` 的 env 注入面，确认 `P1_WEIGHT` 有、`KV_PROB` 无；
  3. 记录输出命名冲突（固定 `ctrlgate_adapter.pt`）。
- 验收：能逐行指出 `ce1 -> bank` 不连通的因果链。
- 回退点：若 HF 建模未来改成双向反馈或 pass-0 也有可训练消息注入，本判断需重审。

### P1：小训练/适配（云端，先修语义再训练）

目标：把“浅 pass 监督”接到一个真实可训练面，或明确降级为诊断读出。

- 最小通过条件：
  1. 10-step smoke 打印 `final-ce`/`p1-ce`/`bank.grad.absmax`，确认非零路径存在于目标参数；
  2. 训练日志分开记录 `final_ce` 与 `p1_ce`，不再把合并 loss 当唯一读出；
  3. kv-world 与 fresh-world 分臂记录，不混报。
- 回退点：若实现者不愿改可训练面，则显式把本实验改名为“shallow-readout diagnostic”，停止宣称 MoLT loop forcing。

### P2：bench 验收（GPU 队列拥有者执行，不在本任务）

目标：只有在 P1 语义修复后，才评价扫描价值。

- 质量门：canonical GSM8K 至少 quality-neutral；若目标是浅 pass 可用性，还需报告 pass-1 readout 的独立指标，但最终部署仍以 full-depth 质量为准。
- 性能门：ctrlgate 类 bias 本身推理开销近零；真正要测的是与 LoopBridge/last-KV/prefill-pass-skip 的相互作用。
- 回退点：若 `p1>0` 只在训练 loss 上动、在部署指标上不动，而梯度见证仍为 0，则整组结果归档为 vacuous，不进入路线决策。

---

## 7. 建议的第一步

**先加梯度见证，再决定是否扫描。** 具体说：在 ctrlgate payload 的第 0 step 增加两行日志（`loss.backward()` 后与单独 `ce1.backward()` 后的 `bank.bias.grad.abs().max()`），用 10-step smoke 在云端验证“p1 对 bank 是否可达”。按当前静态推断，它会是 0；如果是 0，立刻停止把 `--p1-weight` 当作 loop forcing 证据，转而选择 §4.3 的路线 A 或路线 B。这个动作成本极低，却能避免把宝贵 Kaggle quota 烧在三份不可区分的训练上。

---

## 8. 最可能杀死这个方向的两个技术风险

1. **可训练表面错位风险**：loop forcing 的真正对象应是跨 pass 共享或影响浅 pass 的接口参数；ctrlgate 只控制后续 pass 的消息注入。若项目继续把“浅 pass 监督”绑在这个下游 bias bank 上，所有相关实验都会在数学上失去判别力——不是效果差，而是根本没有实验。
2. **世界错位风险**：kv-remap 训的是“共享/陈旧 KV 世界”，正常推理是“fresh per-pass KV 世界”。已有本地证据显示这种错位会让 k/v 门梯度死亡；若再把 shallow-readout、last-KV、prefill pass-skip 混在一起评估，轻则误读增益来源，重则把只在 KV 共享世界成立的适配部署到正常推理世界。

---

## 附：关键本地锚点

- `train_ctrlgate_cloud.py`：`PassBiasBank`；`GateBiasPatch`；`KVRouter`；`--p1-weight`；pass-1 hook；loss 合并与保存格式。
- `modeling_inkling2_loop.py`：first-pass loop 无 messages；remaining passes 从 `pre_loop_hidden_states` 重启并经 `message_input` 读取前一 pass；layer forward 返回单个 tensor。
- `/Users/sonder/dageno-modelbench/kaggle-ctrlgate/run.py`：`P1_WEIGHT` 已注入、`KV_PROB` 未注入、输出名固定。
- `/Users/sonder/dageno-modelbench/kaggle-ctrlgate/push.log`：截至 2026-12-03，Kaggle GPU quota 已满，watcher 等待 12-05 reset。
