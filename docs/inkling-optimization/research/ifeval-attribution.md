# IFEval 低分归因 — 不是指令遵循能力,是思考终止病理

日期:2026-12-04。证据:/tmp/ifeval_base_decomposition.json(从 ifeval_recovered_base.progress.jsonl
前 79 条 recovered 生成重打分,google 官方 checker vendored,逐 instruction 分解)。

## 核心发现(三行版)

1. **34%(27/79)的生成从未到达 answer channel**——1280 gen cap 内 thinking 没有闭合,
   这些 case 在所有 instruction 上自动零分。
2. **到达 answer 的 52 条里,逐 instruction 通过率 67-100%**——no_comma 5/5、json_format 5/5、
   lowercase 5/5、title 4/4、two_responses 4/4。**指令遵循能力本身不差**。
3. cap-out 的 failure signature 是两种退化循环:(a) **约束反刍**——"Need no commas in X etc.
   Need no commas in..."(10-gram ×19);(b) **知识反刍**——"Baldwin IV? no. Then: Baldwin IV?
   Actually after..."(×9)。都在 meta-planning 层,从没开始写内容。

## 数据对照

| 模型 | ifeval strict | inst(指令级 loose) | 来源 |
|---|---|---|---|
| sq10 base | 跑挂中(541 全量) | — | ifeval_recovered 分解见上 |
| unbound-v3-sq10 | 0.18 | 0.378 | eval-results/ifeval_unbound.json (n150) |
| hybrid | 0.22 | 0.399 | eval-results/ifeval_hybrid.json (n150) |

unbound 的"做完就闭嘴"RL 在 ifeval 约束型 prompt 上同样失败—— strict 0.18 vs base 谱系
估计同档。**"奖励简洁"治不好约束反刍,因为病灶不是啰嗦而是 plan-execute 转换失败**:
模型在思考里反复检查约束可行性,永远不做"开始写"的决定。

## 机制解读(推断,证据强度标注)

- 约束型 prompt(no comma / 字母频率 / 大小写)触发**验证前置**循环:模型试图在动笔前
  心算验证约束可满足性,每次检查产生新的疑问,思考长度爆炸。[推断,from 循环文本形态]
- ifeval 的思考深度需求远低于 gsm8k(不需要多步算术),但 base33/unbound 都被训练成
  "凡事先想"——思考预算是统一分配的,没有按任务类型的退出机制。[推断]
- 34% cap-out + answered 高通过率 ⇒ **修复杠杆在终止行为,不在指令数据**。
  灌 ifeval 风格指令遵循数据可能有用但不对主因。[推断]

## 对现有路线的冲击(重要)

1. **write-back r_L=1 蒸馏不直接治这个病**(它治 pass 经济学),但如果 r_L=1 的浅计算
   天然缩短思考链(少 2/3 计算深度 ⇒ 反刍循环每圈的成本不变但循环本身的强化深度变浅),
   可能有间接收益——不可测先验,pilot 结果里顺带看 ifeval 腿(G6 门本来就有)。
2. **run11 的 completion_penalty(−0.25 flat)是方向正确的第一件事**,但训练时 think_cap=1600
   的 hit 率必须非零才有梯度——需要在 run11 预注册里检查 run9/run10 轨迹的 cap_hit 比例,
   若 <5% 则该罚项无暴露,要考虑收紧训练 think_cap 或加 curriculum。[行动项]
3. **eval-time 杠杆(免训练,立即可测)**:思考预算与任务类型解耦——ifeval 类任务的
   最优 effort 可能远低于 0.9。effort sweep(0.3/0.5/0.7/0.9 × ifeval n100)是一次 eval 队列
   实验,直接测"少想"对约束反刍的解救率。**这是 GPU 队列里优先级最高的新腿**,
   因为它同时给 write-back 的 r_E=1 上限一个参照系。[行动项]
4. unbound 系 strict 0.18 说明 raspy135/nokeepai 的 RL 都没碰这个病理——**如果我们治好,
   是相对社区全部公开 ckpt 的差异化能力**,值得作为 post-train 的头号目标重新排序。

## 行动序列

1. [eval 队列] effort sweep on ifeval(见上 #3)——等 ifeval-base 541 跑完后投。
2. [run11 预注册] 检查 run9/run10 轨迹 cap_hit 暴露率;写进 RUN11 设计文档。
3. [数据管线] 约束反刍样本可以从 ifeval-style prompt 自动合成(规则可编程),
   作为 run11+ 的惩罚性训练数据候选——不需要人工标注。
