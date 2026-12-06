# 推理期 termination 工程设计(2026-12-07,run15 移交任务落地)

来源:run15-verdict "termination 移交推理期工程(cap/early-exit/draft 策略)"。
输入证据:bfcl mainstream 腿失败解剖(15.5% undecodable 全是 meta-narration 预算截断)、
unbound cap_hit 108/500 对照、run10-step16 MMLU/math500 满格 termination。
本文是 pre-registered 设计;每条给出判决规则,85 号探针腿是第一个数据点。

## 问题分解(bfcl 解剖教我们的)

bfcl undecodable 行的生成轨迹 = 完整分析段(进行中) + 预算耗尽。
correct 行的完整形态 = 分析段 + `<|end_message|><|message_model|>` 切换 + 调用。
**行为本身正确,失败在"分析段长度 × 生成预算"的联合分布上**:
- 截断行 ntok 中位 75(预算 512 内仍在分析段,头部 75 token 全是分析)——注意这是 head 截断样本,
  真实截断点在更后;correct 行完整输出 ntok 中位 68,说明**多数题不需要长分析**,长分析是少数题的行为漂移。
- 这不是 termination 失败(模型没有停不下来,是话说到一半被砍),是**输出结构在预算内未完成**。

## 三条工程臂(按依赖性排序)

### T1:gen-cap 校准(85 探针,已上链,零实现成本)

gen1024 同协议重测 bfcl。**判决规则(预注册)**:
- undecodable 获救率 = (512 und - 1024 und) / 512 und
- 若获救率 ≥ 60% 且 acc 净增 ≥ 5pp:失败主因是预算,serving 侧 function-calling 流量 gen 默认翻倍——这是配置不是研究,直接写进 serving 建议与 benchmark 报告 footnote。
- 若获救率 < 30%:失败主因是行为(分析段无限延展),T2/T3 立项权重上调。
- 中间档:报告两端数字,不做单点判决。

### T2:结构化输出约束(格式侧零训练)

BFCL 类流量的正确输出形态是已知的(分析 + 调用,或纯调用)。推理期可干预面:
- **max-analysis-tokens 软提示**:system prompt 注入预算提示("analysis ≤ 200 tokens then emit calls")——零引擎改动,85 数据落地后即可 A/B;
- 结构化输出约束(grammar/JSON-schema constrained decoding):引擎不支持,上游亦无——**不立项**,写进"上游缺口"清单。
判决:获救率的增量部分超过 T1 的解释量才算格式干预有效(用 85 的对照数字做基线)。

### T3:early-exit / 自适应思考预算(行为侧,需要引擎面)

给 serving 加 effort-aware 生成预算:`--think-budget` 已有雏形(chat effort 0.9 已影响思考长度)。
真正的 early-exit(检测"答案已形成,后续是废话"并截断)需要 verifier 或启发式——
**轻量版预注册**:重复检测即截断(loopstress 已有 span32x3/gram30x20 检测器,只用作 eval 指标从未用作截断信号)。
若 engine 把"检测到 n-gram 循环"作为 stop 条件:loopstress 1/24 循环行可省 ~3000 token,
正确行零影响(检测器在正确行零触发是 loopstress 判决的副产品证据)。
判决规则:在 loopstress + gsm8k n100 上,cap-hit 率下降且 acc 不降 → serving 默认开启。
**不追求**训练式 early-exit(与 run15 关闭判决一致)。

## 禁止事项

- 不把 85 探针的单点数字解读为行为结论(必须对照 512 基线)。
- 不在 termination 主题上重启任何训练(run15 关闭判决不可逆,除非新机制证据)。
- gen-cap 改动不进 canonical 协议(canonical 一致性 > serving 便利性;报告里分开引用)。

## 数据依赖

85 探针腿(gen1024 bfcl,cbchain 自动点火)是唯一阻塞项;T2/T3 在 85 落地前不实现。

## 后续修正案(2026-12-07 06:20):T3 的 ifeval 风险约束

主流 bench 的协议失败解剖未定前,T3(循环检测截断)的判决规则增补一条:
- bfcl undecodable 全部是预算截断而非死循环——循环检测器在 bfcl 失败行上**零触发**,
  这意味着 T3 对该类失败零收益。T3 的合法收益面只剩 loopstress 型真死循环。
- **判决规则修订**:T3 上线前必须在 ifeval 与 bfcl 上对照——若截断逻辑把"长但合法"的
  结构化输出误判为循环(format-heavy 输出的重复片段,如 JSON 键名重复),ifeval/bfcl 回归
  即一票否决。预注册补记:T3 的收益上限(loopstress 1/24 × ~3000tok)很小,
  实现优先级下调至 T1/T2 之后;若 T1 证明预算加宽可解 bfcl,T3 可能整体不值得做。
