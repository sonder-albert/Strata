# RULER qa_1/qa_2 低分解剖:与 bfcl 同源的 meta-narration 病(2026-12-07 21:45)

## 数据事实(ruler4k_run10-step16.json, n=1300, cov 1.0, score 87.39)

检索族全部近满分:niah single/multikey 6×100,vt 100,cwe 99.7,multivalue 98.25,multiquery 99.75,fwe 97.33。
**qa_1=27.0,qa_2=14.0** —— 总分被 QA 两项单独拖垮。

## 错误形态(86 行 qa_2 错误抽样 4/4 同形态)

- pred 全部以重复问题开头或"The user wants/asks ..."第三人称叙述开头;
- **ntok 全部=32(恰好生成上限)却 status=finished** —— 模型把思考叙述写满 budget,
  从未产出答案本体;gold 是短语('yes'/'Animorphs'/'Chief of Protocol'),正确回答只需几个 token。
- 这不是检索失败:上下文里有答案(multiquery 99.75 证明检索通路健康),
  是"叙述问题与文档内容"代替了"输出答案"。

## 判决:与 bfcl undecodable 同源同形的行为病

bfcl-gencap-verdict 的机制("思考叙述代替 emit")在 RULER qa 上原样复现——
**这不是 tool-call 特有,是 run10 lineage 的系统性 answer-emission 缺陷**:
在需要短答/结构化输出的任务上,模型把 thinking 风格的元叙述当作回答本身,
且常常自然终结(finished)而非截断。影响面更新:bfcl 0.79 上限 ~0.96 + ruler qa 两项合计潜在 +12pp 总分。

## 推论进训练链

1. run16 bfcl-toolcall-SFT 预注册的病灶描述扩展:数据混入应包含**短答 QA 格式样本**
   (如 squad/nq 风格 "answer with the exact span"),不只 function-call JSON——
   同一病灶的两个表现面,单治 tool-call 可能只修一半。
2. 验收门追加:ruler qa_1/qa_2 各自 ≥ +20pp(机制命中口径),niah 族不得回退 >1pp(检索能力保护)。
3. termination 线结论不变:这不是"不收尾"(研磨),是"不动作"——stall 惩罚依旧不对症。

## 定量补证(159/200 错误行扫描)

- qa 两项合计 159/200 行错误,其中 **150/159 命中元叙述标记**(The user/question..., Need identify/use...);
- wrong 行 ntok 中位 32(恰为生成上限);correct 行中位同为 32——正确行是"答案碰巧出现在前段",
  错误行是"整段没有答案"。gen32 预算两侧都吃满,佐证这不是预算不足而是输出形态病。
