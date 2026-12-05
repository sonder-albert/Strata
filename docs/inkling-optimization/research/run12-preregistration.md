# RUN12 预注册 —— 约束 spec 多样性第二轮

日期:2026-12-04。状态:**已预注册,未点火**(launch 由 leader 裁决,取决于 Tinker 余额与队列窗口)。
决策链:RUN11-PREP-DRAFT §4 证伪树 → run12-constraints-expansion.md(扩充交付)→ 本文档。

## 0. 触发与决策依据

run11-step16 验收:gsm8k strict 94.7% 过硬门 ✅,ifeval strict 32.35% vs
run10-step12 的 32.0% 基本不动。H4(约束池满足率)过而 H1(ifeval 泛化)不过。
按 RUN11-PREP-DRAFT §4 预注册证伪树,此分支判决为:**分布内学会但泛化失败,
合成约束多样性不足(17 种 vs ifeval 25 种),第二轮扩充 spec 覆盖**。

leader 裁决(2026-12-04):**base = run11-step16**。理由:同一训练链补多样性,
单变量析因完整;run11 的约束收益与 run12 的多样性收益不混杂。

## 1. 单变量声明

本轮唯一变量 = **约束类型的 spec 覆盖与冲突语义**:
- 类型:17/25 → **25/25**(全部 machine-checkable registry 类型可合成);
- 冲突:group 启发式 → **官方 conflict_make 对称化冲突图**(消除 run11 池中的
  系统性不可满足行——json_format/two_responses 在官方语义下几乎与一切冲突,
  run11 池中此类组合行是奖励噪声);
- 训练池:400 行(seed 42)→ **600 行(seed 44)**,类型均匀分布;
- holdout:40 行(seed 43)→ **60 行(seed 45)**,与 v1/v2 训练池均零重叠。

冻结项(与 run11 逐位一致):optimizer adam / lr 1e-4 / steps 16 / save_every 4 /
cat_frac constraints 0.20 loop 0.40 / strict_math_quality / format_penalty /
ngram-rep(−0.5)/ completion-penalty(−0.25)/ strict_quality 约束路由补丁 /
hidden-gate 协议(门参数 strict_drop 1 题、csat_drop 2pp)/ think_cap 1600 /
answer_cap 8192 / effort 0.9 / seed 31 / rank 32 / group 8 / prompts-per-step 32。

**禁止同轮叠加**:GSPO loss 切换、任务模板扩充、思考长度干预——均为后续轮候选。

## 2. 数据配方

- `prompts_constraints_v2.jsonl` 600 行(gen_run12_pools.py,seed 44):
  25/25 类型,直方图每类型 24-66 次;指令数分布 30% 1 条 / 45% 2 条 / 25% 3 条。
  与 v1 训练池精确 prompt 零重叠(保 v1 证据链语义)。
- `prompts_constraints_holdout_v2.jsonl` 60 行(seed 45):
  与 v1 训练池 **和** v2 训练池均零重叠——v1 行已过训练,撞车会虚增 H4 读数。
- response_language 语言池无 zh(langdetect `_LANGUAGES` 无任何中文代码,
  zh 行永不可满足);ja/ko 加权,欧洲语言 fr/de/es/ru/it/pt/vi 辅助。
- gsm8k 侧不变:训练池 openr1,holdout 64 题 canonical 头部,零重叠已由 run11 验证。

## 3. 预注册验收门(canonical n150,同 binary A/B)

| # | 指标 | 门槛 | 失败处置 |
|---|---|---|---|
| H1 | ifeval strict | ≥ 32.35% + 8pp(= 40.35%)vs run11-step16 | 主目标。**预期管理条款**:+4~6pp 未达 +8pp → 第三轮是**任务模板扩充**(ifeval 真实分布是简历/邮件/代码,合成池是 6 种写作模板——任务维度是剩余缺口轴),**不是判死** |
| H2 | gsm8k strict | 跌幅 ≤1.5pp(硬门) | 数学保护线,同 run10/run11 纪律 |
| H3 | loopstress | 0/24,mean ntok ±15% | 行为漂移检查 |
| H4 | 约束池 v2 holdout 满足率 | ≥ base +10pp | 分布内 sanity gate(注意 base 在 25 类型上起点远低于 v1 的 0.9292——v1 类型只占 v2 池一部分,**门槛从 +15pp 下调到 +10pp**,因为分母变难) |
| H5 | think_tok mean(gsm8k) | 下降 ≥10% 正面;上升 >10% 报警 | 沿用 run11 |

## 4. 自杀条款(证伪条件,本轮终局性)

- **H4 过而 H1 完全不动(<+2pp)→ post-train 约束数据路线关闭**:
  转向架构级分支(loop 模型 plan-execute 转换的固有缺陷线,write-back/Late-Entry)。
  **不加第四轮数据扩充**——类型维度已铺满 25/25,再无维度可扩,
  再投入就是给死方向续命。
- H1 在 +2pp~+8pp 区间(含 +4~6pp 预期窗口)→ 第三轮任务模板扩充,单轮验证。
- H2 破 → 降 constraints share 到 0.1 重试一次;再破则分阶段训练(先数学后约束)。
- 任何 checkpoint 不得默认发布训练终点:发布 = hidden-gate 最后一个过门 checkpoint。

## 5. 观察项(不进门,但必须在验收报告分解)

1. **response_language hack 面**:langdetect 对短/混杂文本不稳;若该类型满足率
   异常高于其他类型,怀疑"日语腔废话"骗分路径。ja/ko 是模型本来就会的语言,
   方向一致但需分解确认。
2. **repeat_prompt 反刍变体**:verbatim 复述正确但答案为空仍可拿该行满分
   (单指令行)。验收报告必须单列 repeat_prompt 行的 cap-out 率。
3. **constrained_response 单指令行**:与一切冲突故只出现在 1-inst 行,
   类型直方图天然偏少——这是冲突约束的必然,不是分布偏斜。

## 6. 就绪清单

- [x] prompts_constraints_v2.jsonl 600 行 + 零重叠 + 类型覆盖验证(gen_run12_pools sanity PASS)
- [x] prompts_constraints_holdout_v2.jsonl 60 行 + 双向零重叠验证
- [x] reward 侧零改动确认(vendor constraints_quality 泛型 registry dispatch,端到端实测)
- [x] train_run12.py dry-run 全绿(offline config+pool+holdout+batch 组成+strict patch smoke)
- [x] base checkpoint 决议:run11-step16,trainer state
      `tinker://959f71c2-31a9-551a-882e-3b1f17829604:train:0/weights/run11-constraints-step16`
      (hidden_gate final release candidate = step16,4/4 candidates passed)
- [ ] launch 裁决(leader:Tinker 余额 + 队列窗口)——**唯一剩余阻塞**
