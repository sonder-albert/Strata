# run12 约束 spec 扩充 —— H1 证伪树第二轮动作交付

日期：2026-12-04(Cicero,CPU-only,无 GPU 依赖)。触发:run11-step16 验收——
gsm8k strict 94.7% 过硬门 ✅,ifeval strict 32.35% vs run10-step12 32.0% 基本没动。
按 RUN11-PREP-DRAFT §4 预注册证伪树:**H4 过而 H1 不过 = 分布内学会但泛化失败,
合成约束多样性不足(17 种 vs ifeval 25 种),第二轮扩充 spec 覆盖**。

## 1. Gap 清单(ifeval 官方 registry 25 种 vs run11 合成 17 种)

run11 未合成的 8 种,全部为机器可验证(judge 型在 registry 中本就不存在,
official 25 种全部 machine-checkable):

| 类型 | 机器可验证 | run12 处置 |
|---|---|---|
| keywords:letter_frequency | ✅ LetterFrequencyChecker | **已合成**(letter a-w 高频集,2-4 次,at least) |
| language:response_language | ✅ langdetect | **已合成,但 zh 不可能**(见 §3 发现 3)——用 ja/ko/fr/de/es/ru/it/pt/vi |
| change_case:capital_word_frequency | ✅ | **已合成**(2-3 词,at least/less than——注意不是 at most,见 §3 发现 2) |
| length_constraints:number_sentences | ✅ | **已合成**(4-10 句,at least/less than) |
| length_constraints:nth_paragraph_first_word | ✅ | **已合成**(\n\n 分段——不是 *** 分隔,见 §3 发现 4) |
| detectable_format:multiple_sections | ✅ | **已合成**("Section N",2-3 节) |
| combination:repeat_prompt | ✅ | **已合成**(prompt_to_repeat 后注入——kwargs 依赖最终 prompt 的特殊类型) |
| detectable_format:constrained_response | ✅ | **已合成但仅单指令行**(与一切冲突,见 §2) |

覆盖结果:**registry 25 种全部可合成**,无剩余 gap。selftest 覆盖率断言
(`set(INSTRUCTION_DICT) - set(_specs())` 为空)会把未来 registry 变更变成显式失败。

## 2. 冲突语义升级(比新类型更重要的修复)

run11 的 group 启发式(case/se/len/comb 每组限 1)**双向错误**:

- **过宽**:json_format 官方与除 forbidden_words/existence 外的一切冲突,
  two_responses 与除 forbidden_words/existence/response_language/title/no_comma
  外的一切冲突——run11 池子里存在官方语义下不可能共现的组合行,
  即**系统性不可满足样本混入训练**(模型怎么答都拿不到满分,奖励噪声)。
- **过窄**:kw/fmt/content 组无限制堆叠是对的,但 len 组限 1 排除了
  官方允许的 number_words+number_sentences 组合等。

run12 用官方 `conflict_make(INSTRUCTION_CONFLICTS)` 对称化后的完整冲突图
(硬编码拷贝 + selftest 逐对保真断言,drift 会显式炸)。关键语义点:

- constrained_response 与**一切**冲突 → 含它的行必然只有 1 条指令。
  保留在池中(单指令行占 30%),因为它恰是 ifeval 真实分布的一员。
- repeat_prompt 只与 existence/title/no_comma 兼容。
- nth_paragraph_first_word 与 number_sentences 官方**允许**共现
  (不是传递闭包——selftest 保真断言最初抓到我把这条边误加进去了,
  见 §3 发现 1)。

## 3. selftest 抓出的四个真实坑(不看 checker 源码就会错)

1. **冲突图非传递**:NPFW 与 number_sentences 无官方冲突边(二者联合可满足:
   段落多但句子总数仍可控)。我对称化时误加,保真断言抓到。
2. **relation 词表是 ("less than","at least")**,不存在 "at most"——
   capital_word_frequency 官方文档注释里写 at least/at most 是骗人的,
   build_description 遇到 at most 直接 ValueError。
3. **langdetect 语言表没有任何中文代码**(zh/cmn 都不在 `_LANGUAGES`):
   response_language 若合成中文行则**永不可满足**——模型写满分中文也拿 0 分。
   语言池改用 ja/ko(模型会写的 CJK 语言,且训练有双语基础)+ 欧洲语言,
   ja 加权最高。
4. **nth_paragraph_first_word 用 `\n\n` 分段而非 `***`**(与 number_paragraphs
   不同!),且要求**精确**段数 + 首词小写化比较。run11 若当时合成此类型
   按 *** 模板写就是全不可满足行。模板已按 checker 实际行为修正。

## 4. 产物与验证证据

改动文件(均在 tinker-run8/tools/,未 commit 未 push):

- `synth_constraints.py` 重写(run11 原版备份为 synth_constraints.py.bak-run11):
  25 类型合成、官方冲突图、repeat_prompt 后注入、`--n/--seed/--out` 可配置。
- `gen_run12_pools.py` 新增:训练池 seed 44 + holdout seed 45 生成与互斥验证。
- `gen_run11_holdout.py` 备份为 .bak-run11(未改动本体——run11 证据链不动)。
- **reward 侧零改动**:vendor/rewards.py 的 constraints_quality 是 registry 泛型
  dispatch,新类型 spec 落进 gold 即自动可打分。已通过 vendor 路径实测验证。

selftest 证据(`python3 synth_constraints.py --selftest`,pytorch_venv):

```
synth_constraints selftest PASS (conflict fidelity + coverage + 8 new-type
bidirectional checks + regression)
```

包含:① 冲突图与官方 registry 逐对保真(25×25 全对);② 覆盖率无缺失;
③ 2000 行合成零冲突对、零重复 id、kwargs 全部被官方 checker build 接受;
④ 8 个新类型正例通过/负例检出双向;⑤ 原类型回归;⑥ 分布直方图每类型出现。

池产物(`gen_run12_pools.py` sanity PASS):

| 项 | 训练池 v2 | holdout v2 |
|---|---|---|
| 文件 | prompts_constraints_v2.jsonl | prompts_constraints_holdout_v2.jsonl |
| 行数 | 600(seed 44) | 60(seed 45) |
| 类型覆盖 | **25/25** | 24/25 |
| 指令数分布(1/2/3) | 30/45/25 权重 | 同 |
| 与 v1 训练池重叠 | **0** | **0** |
| 两池互相重叠 | — | **0** |
| spec 问题 | 0 | 0 |

类型直方图均匀(训练池每类型 24-66 次;独占性强的 json_format/
constrained_response/two_responses 自然偏少——这是冲突约束的必然结果不是偏斜)。
600 行(vs run11 的 400)是多样性轮的有意选择:类型数 × 模板组合爆炸,
400 行会导致每类型有效曝光过低。

vendor reward 端到端抽查:8 个新类型各取合成行,空答案经
`vendor/rewards.constraints_quality` 全部得 0.0(反刍罚则通路完好),
capital_word_frequency 正例得 1.25(满分+全对 bonus)、负例 0.0。

## 5. run12 启动建议(leader 定夺项已标注)

### 5.1 base checkpoint——建议 run11-step16,但标 leader 定夺

**建议:run11-step16**。理由:
- gsm8k strict 94.7% 已过硬门,数学能力保护线内,没有比它更强的已验收 ckpt;
- 它已含 run11 的约束训练信号(17 类型),在其上续训 25 类型是分布扩展而非
  从零学约束——样本效率更高,且 H1 证伪树的语义就是"同一训练线上补多样性";
- 若重开新链(run9/run10 base),run11 的约束收益与 run12 的多样性收益混杂,
  单变量声明被破坏,两轮证据无法析因。

**反对意见(诚实列出)**:run11-step16 的 ifeval 没动说明它的约束表征可能
已定型在 17 类型的浅层模式上,续训可能只是在更大集合上重复同样的浅层学习。
这一风险无法先验排除——但它正是本轮要测的假设,不是换 base 的理由。
**若第二轮 H1 仍不过而 H4 过,证伪树下一分支应转向"浅层模式/架构级"解释
(§4 原树的第二分支),不要再加第三轮数据扩充。**

### 5.2 必须同步的 harness 改动(train_run11.py 复制为 train_run12.py 时)

- `args.constraints_prompts` 指向 prompts_constraints_v2.jsonl;
- holdout 路径指向 prompts_constraints_holdout_v2.jsonl(60 行,gate 成本略升);
- 其余(cat_frac 0.20、ngram_rep/completion_penalty、hidden-gate 协议)原样继承。

### 5.3 风险与观察项

- **response_language 可被 hack**:langdetect 对短文本/混杂文本不稳,
  模型可能学到"写一段日语腔废话"骗分。hidden-gate 的约束满足率若在此类型上
  异常高而其他类型不动,应怀疑此路径。缓解已做:ja/ko 是模型本来就会的语言,
  "真会写"和"骗检测"的梯度方向一致,hack 空间小但不能排除。
- **repeat_prompt 的 reward 结构**:verbatim 复述前缀本身正确但答案为空时,
  fraction 计算下该行单指令即满分——repeat_prompt 行可能教出"复述完就停"的
  反刍变体。观察项:holdout 分解时单列此类型的 cap-out 率。
- **ifeval 真实分布差距不会因类型覆盖归零**:ifeval 541 题是真实用户任务
  (简历、邮件、代码),合成池仍是"写短文/信件/博客"6 模板 × 30 主题。
  类型覆盖消除的是**约束类型**维度的泛化缺口,**任务类型**维度的缺口仍在。
  预期管理:本轮 H1 若到 +4~6pp 而未达 +8pp,考虑任务模板扩充为第三轮候选
  (而非直接判死)。

## 6. 判决摘要

- 交付物齐备:25/25 类型覆盖、官方冲突语义、零重叠池、泛型 reward 零改动验证。
- selftest/池 sanity/vendor 端到端三层证据全 PASS。
- 无 GPU 消耗、无 commit、无 push;run11 v1 池与 holdout 原样保留为证据。
