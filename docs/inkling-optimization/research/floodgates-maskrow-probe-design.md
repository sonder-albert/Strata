# Floodgates 免训练 mask-行探针 — 工程设计(GPU 空档执行,本文档不动 engine 代码)

日期: 2026-12-04。前置: 门 B positive(deep final-loop cache 免训练 pos1 一致率 0.9537);归宿已定为 merged-verify 内挂未训练 mask 行(非独立训练任务,不进 A800 队列)。参照: `research/floodgates-analysis.md`(论文+repo 核实)、`strata-fork/engine/src/inkling2/ink_serve.h` merged-verify 实现(L2544-2970 区间)。

## 探针要回答的问题

**未训练的 mask token 行,在 merged-verify 的真实 forward 里读 deep-KV,其 argmax 对未来位置的命中率是多少?** 死刑线: 免训练命中 < DFlash2 训后的 60% → Floodgates 路线关闭,LoopD 同族一并关闭。过线 → 进入 LoRA 训练评估(成本重算,仍不一定进 A800)。

注意命中率定义必须是**对未来的位置外推**(mask 行在 pos+1/pos+2 的 argmax vs 实际 token),不是对当前位的复述——门 B 的 0.9537 测的是"deep cache 对当前位的高一致",mask 行测的是"mask 槽位能否提取这个信息并向未来跨一步"。两者的差距就是 LoRA 要买的东西,探针测的是免费部分有多少。

## 1. 最小改动设计(StepBatch per-row 结构)

merged-verify 现状(`compose_verify_rows` L2544+): 每个 spec slot 推 `1+nd` 行(anchor + draft 链)进同一个 `batch`(StepBatch),`batch.push(s, pos, tok, true)`;forward 一次,逐 slot 链式验收,`rollback_slot(rq.slot, rq.cur_pos + accepted)` 丢弃被拒尾部。verrow dump 已有 per-row 输出管线。

**探针行挂法**(全部在 serve 层,backend 零改动):

1. **位置**: 每 slot 的链尾部追加 2 行: `batch.push(s, chain_end_pos + 1, MASK_TOK, true)` 和 `chain_end_pos + 2`。`chain_end_pos` = cur_pos + nd(该 slot 链最后一个 draft 位置)。探针行随同一 forward 执行,读取的是同一 pass 产生的 deep-KV——这正是 Floodgates "draft 与 verify 共享权重流"的架构红利,零额外 forward。
2. **MASK_TOK 取值**: 无训练向量可用(那是 checkpoint 里的可学习参数),代理 = **零嵌入了了近不了,直接用 newline token(`13`)或专用特殊 token**。判据是"一个与上下文无关的固定 token"。建议在两种上各测一半流量(newline 与 `200000` 系 special),报告敏感性的同时也给出 mask-identity 鲁棒性。
3. **命中测量**: 探针行的 argmax 已在 verrow dump 管线内(top1 字段)。在 consume 阶段对探针行单独输出 `{"probe":1,"slot":s,"i_probe":1|2,"pos":...,"argmax":...}` 行到 verrow log;与实际后续 token(链验收后 emission 流里有)离线比对。**不需要在线判决** —— 离线 join by (req,session,pos) 即可。
4. **状态污染控制(关键正确性)**: 探针行与 verify 行一样会被 rollback——`rollback_slot(cur_pos+accepted)` 回滚到验收点,探针行位置 ≥ chain_end_pos+1 > 任何 accepted 位,**天然被覆盖或丢弃,不需要新机制**。唯一边界 case: 全链接受(accepted == nd+1)时,下一 cycle 的 cur_pos 仍 < 探针行位置,探针行写入的 ring 位置会被后续正常 decode 覆写(SWA ring 语义本来就允许)。需要确认的一点(实现时静态检查): `batch.push` 行是否全部写 KV ring —— 若是,全链接受+探针行恰好占据未来真实 token 的位置时,覆写语义必须与普通 rollback 一致;这属于现有 verify 行同款行为(verify 链行也无 rollback 时同样占位),**无新增风险类别**。
5. **开关**: `INK_FG_PROBE=1` env gate,默认关。行数开销: 每 slot 每 cycle +2 行。

改动量估计: compose 侧 ~15 行(链尾追加),consume 侧 ~20 行(probe 行 dump),离线分析脚本 ~80 行 Python。**无 backend/kernel 改动,无状态机新分支**。

## 2. 测量协议

- **指标**: pos+1 命中率 h1 = P(argmax(probe1) == 实际下一 token);pos+2 命中率 h2。分桶: 文本类型(数学/代码/散文)、链深度 nd、pos。
- **对照**: 同 cycle 的 dspark draft pos1 命中率(verrow 已有,i=1 offered 行)——探针 h1 必须和它在同一批流量上比,不能用历史数字。
- **死刑线判读**: DFlash2 训后接受率按公开/实测取 ~60%(pos1 口径)。**h1 < 0.6×0.6 = 0.36 即关闭**(保守: 即使 LoRA 能翻倍命中率也追不上训后 drafter,训练成本不成立);0.36 ≤ h1 < 0.6 为灰色区,需估 LoRA 提升倍率再判;h1 ≥ 0.6 直接激活训练评估。门 B 的 0.9537 说明信息在 cache 里,Ouro 论文未训练 deep-cache agreement 反降(88%→33%)说明提取不简单——**诚实先验是 h1 落在 0.2-0.5 灰色区**,所以判读规则必须在跑之前冻结,如上。
- **流量**: canonical gsm8k 风格 50 请求(greedy, temp 0, max_new 256)+ 代码/散文混合 50 请求。每请求 ~50-80 verify cycles → 约 6-8K probe 对,灰色区 ±2pp 分辨力足够。

## 3. GPU 成本

- 每 cycle 增量: +2 行/slot。verify 行边际成本实测 ~15ms/row(SKILL verify 分解)是 verify 专用 expert 路径;probe 行不额外触发 draft。粗估每 cycle +20-30ms。50+50 请求、平均 ~60 cycles/请求 ≈ 6000 cycles → **GPU 占用约 2-3 小时**(单 slots=4 配置),一夜空档绰绰有余。若嫌贵,先把 nd 固定为 1(链最短化),砍到 ~1.5h。
- 不需要专用引擎实例: 直接复用 dcut harness 的 strata-inkling + INK_VERROW_DUMP 管线。

## 4. 分支

- **h1 ≥ 0.6(激活)**: 撰写训练评估——LoRA rank-32 子集、数据 ~22K on-policy 序列(Floodgates 配方)、成本 8-15h A800(比全 rank-64 减半);即使如此也排在 engram 重启之后,除非 probe 显示 h1 显著超 0.6。
- **0.36-0.6(灰色)**: 加测一个零成本变体——probe 行 attend 权重是否随层深单调(tap 数据),若信息存在但提取失败集中在上层,LoRA 上限较高,可排训练评估队尾;若全程均匀失败,关闭。
- **h1 < 0.36(关闭)**: Floodgates/LoopD 同族关闭,写进 SKILL 死刑记录;deep-KV 高一致率(门 B)的归宿重新解释为"跨 pass 状态复用的训练方向证据"(ctrlgate kv-remap 线),不再作为投机解码资产。

## 5. 风险与纪律

- 探针是纯观测: env gate 默认关,不改验收逻辑,不产生任何输出 token——满足 bitwise 铁律。
- 不要在 probe 跑期间用裸 socket 探 serve_pool(EOF-dirty-detach 教训)。
- 判读规则已在上文冻结,跑后不得移动死刑线。
