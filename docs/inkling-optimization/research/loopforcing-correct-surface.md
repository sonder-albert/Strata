# Loop forcing 的正确可训练面设计(替换已废止的 ctrlgate p1 扫描)

日期:2026-12-03。性质:设计文档,未跑 GPU、未排队训练。输入是 Darwin/Socrates 对 MoLT 的交叉校准。

## 0. 问题陈述

MoLT 的 loop forcing 值得借鉴,但 ctrlgate 的 `--p1-weight` 不是有效移植:
pass-1 无 messages,ctrlgate bank 第一次作用于 pass-2,因此 pass-1 CE 对 bank 无 autograd 路径。
任何后续实验必须先满足两个条件:

1. **可训练面位于 pass-1 CE 的上游**,即它必须影响 pass-1 hidden/logits;
2. **推理 fold 成本可接受**,最好像 ctrlgate 一样折叠成一次 broadcast add。

## 1. 候选面排序

### S1:loop-core entry pass-conditioned bias(推荐 MVE)
结构:在 12 个 loop-core 层入口注入 zero-init 偏置 `entry_bias[layer][pass][2304]`。
只对 pass-1(无 message 的第一遍核心层)先启用;pass-2/3 可后续扩。
- autograd:pass-1 CE -> entry_bias pass-1:存在;final CE -> entry_bias pass-1:也存在。
- inference:可折叠为每层一次 broadcast add;若不 fold,也是极小 overhead。
- 假设:浅 pass 可以被推向“更可读的 next-token 表征”,同时不直接改 message gate。
- 风险:这是 repurpose loop trunk,可能与最终 pass 质量零和;必须测 strict/lenient/loopstress。

### S2:attn_res / message-input 查询矩阵解冻(语义最接近 MoLA,但高风险)
结构:解冻 zero-init attention-residual queries 或 message-input retrieval 矩阵。
- autograd:存在且语义最强,因为它们本来就跨深度/跨 pass 检索。
- inference:零新增 ops(参数已在模型中)。
- 风险:违背 frozen-backbone 纪律;矩阵参数需要 Muon/Sparrow;训练不稳定风险高。
- 结论:不作为第一实验,只作为 S1 失败后的第二阶段。

### S3:coda/readout bias(最便宜但最弱)
结构:只训练 final_norm 前或 coda 入口浅读校准。
- autograd:对 pass-1 CE 无意义,除非浅 tap 也走同一 readout;不能塑形 trunk。
- 结论:不是 loop forcing,只是 readout calibration。

## 2. MVE 设计

名称:`loop-entry-bias-p1`。
训练面:S1 pass-1 entry bias,参数约 `12 * 1 * 2304 = 27,648`,全向量 AdamW,WD=0。
监督:
- final CE 保持主损失;
- shallow CE 用 pass-1 core-end hidden 经 final_norm+lm_head;
- loss = 0.75 final + 0.25 shallow(第一臂),另设 shallow=0 对照。
评估:
1. GRADWITNESS:`bank/entry.grad.p1only` 必须非零;若仍为零,实现错误,停止。
2. 训练曲线:final CE 与 shallow CE 是否零和。
3. canonical bench:GSM8K n=150 lenient+strict、loopstress、ifeval 子集。
4. speed/infra:确认 fold 后 tok/s 不掉,greedy byte-identity 只在无适配推理路径下比较。

## 3. 先跑的 10-step grad witness

在执行任何 1500-step 训练之前,先跑 10-step 小 probe:
- witness A:现有 ctrlgate bank + p1 CE,验证 `bank.grad.p1only == 0/None`;
- witness B:新增 entry bias + p1 CE,验证 `entry.grad.p1only > 0`;
- witness C:entry bias + final CE,验证 `entry.grad.total > 0`。

只有 B/C 同时非零,loop forcing 才进入训练队列。

## 4. 与既有路线的边界

- 这不是 ctrlgate 替代品。ctrlgate 的既有收益来自 message-gate final-CE 适配;
  loop-entry-bias-p1 回答的是“浅 pass 读出能否被训出来”。
- 这也不是 MoL 单遍历移植。固定 ckpt 不能单遍历;即便浅 pass 可读,
  pass-skip 仍需另过 canonical bench 与长上下文 gate。
- MoLT 给的是监督配方和 hybrid 先例,不是直接可搬的架构。
