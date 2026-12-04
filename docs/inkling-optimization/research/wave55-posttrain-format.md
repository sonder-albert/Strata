# Wave55 — boxed 格式污染修复、变量 pass 可达性、下一轮云端最小配方(2026-12-04)

性质:只读调研 + 配方设计,未跑 GPU、未排队训练。输入:posttrain-recipes-wave41.md、
noloop-surgery-analysis.md、loopforcing-correct-surface.md、survey-wave43.md + 12 次内
一手检索(HF/GitHub/arXiv API,全部记录于文末)。证据分级:**[repo]**=开源仓库/模型卡
原文、**[原文]**=论文一手文本、**[实测]**=本项目 bench/训练记录、**[推断]**=分析外推。

## 0. 问题重述与检索快照(2026-12-04)

本地事实 [实测]:run9-adam-step28 GSM8K canonical n150 lenient 97.3%(系列最强)但
strict 90.7%,落后 noloopv2 的 95.3%;失败分解显示 10/150 是 number-correct 但
strict-miss,其中 8+ 行为 `\boxed{160\text{ minutes}}`、`\boxed{60\%}` 这类
**单位/百分号写进 boxed**;noloopv2 同类污染仅 2/150。即:**知识层无差距,
差距是格式纪律**。

检索窗口 2026-12-01→12-04 增量(相对 wave41-53 的去重结论):

- nokeepai 全系(unbound/Prime/Basalt)最后更新 2026-11-29/30,**无新版** [repo];
- raspy135 noloop 仍是 v2(2026-11-30 sha ba67af6b),**无 v3** [repo];
- eelbaz/Recursive-Self-Improving-Loopers 自 11-27 initial release 后**零新 commit** [repo];
- 新增实质证据只有两条:**2DSD 官方 varloop drafter 发布**(11-29)与对
  LoopMLM/write-back、format-RL 文献的一手核验(详见 §2/§3);
- HF Inkling 生态 12-03 新条目全部是量化/人格 LoRA 重打包(oQ4e、Cyber-Coder、
  Mimic-Human-LoRA、loom/MLX/GGUF 转码),**无新 post-train 方法** [repo]。

## 1. 如何修 boxed 格式污染且不损失数学能力

### 1.1 根因:奖励提取器 ≠ 评测提取器(奖励规格 bug,不是能力缺陷)

run9 的 quality 项沿用 vendor/rewards.py 的 lenient 语义:`last \boxed{...}` 否则
last number,对 `\boxed{160\text{ minutes}}` **照给满分** [实测,vendor/rewards.py:210-213]。
模型从未收到"boxed 里不许有单位"的负梯度——污染不是涌现的坏习惯,是奖励从没禁止过它。
canonical 评测则用 vendored mathcheck **strict** 口径(boxed 内容须为裸数值)。
**训练/评测提取器不一致是全部 11/150 缺口的直接成因** [实测,SKILL.md 2026-12-03 23:35/23:45]。

### 1.2 "修格式不伤数学"的证据链

| 证据 | 内容 | 级别 |
|---|---|---|
| noloopv2 strict 95.3 / lenient 96.7 同存 | 同族 checkpoint 上高格式纪律与满格数学能力可共存,格式不是零和的 | [实测] |
| run8-dimuon-lo-step28 strict +17pp(82.7 vs base33 65.3)且 acc 96.7 高于 base 94 | GRPO 的格式对齐收益可以不花数学成本,且幅度足以覆盖 run9 的 4.6pp 缺口 | [实测] |
| Same Answer, New Box (arXiv 2610.20639) | RL 把已存在于文本的答案"搬进 box"——格式是可廉价训练的表层行为;82% 的跨域"增益"其实是格式移动,反过来说格式行为对 RL 高度敏感、小步即可塑形 | [原文] |
| RL format-only reward 文献教训 | 纯格式奖励替代正确性时会 hacking;缓解 = 格式项**门控在正确性之后**(correct-only floor,run9 已继承) | [原文]+[推断] |
| nokeep strict 口径即 canonical | 我们的 canonical harness 已 vendor mathcheck strict/number 双评分——**奖励直接复用同一个 strict 评分函数即可消除 train/eval 口径差**,无需新写 | [repo]+[实测] |

### 1.3 推荐修法(按优先级)

**首选:奖励侧修,续训 run9-step28,不新开训练框架。**

1. quality 项的 extraction 换成与评测完全相同的 strict 规则(boxed 内容剥离后必须是
   裸数值;含 `\text`/单位/百分号 → strict-miss);
2. 加小的显性格式项:correct 但 boxed 污染 → −0.2~−0.3,**仅在 number-correct 时生效**
   (防止干净但答错的黑客路径;幅度参照 nokeep 各 shaping 项 0.1-0.5 量级 [repo]);
3. lenient number 作为不变量指标继续记录——验收时它不许掉。

**次选(首选失败时的退路):DPO 对挖掘。** 用 run9-step28 自己的 rollout:
chosen = 同一答案改写为 `\boxed{160}` 的干净尾段,rejected = 原始污染输出;
nokeep 的 DPO 预算参照是 409 pairs / lr 3e-5(5e-6 学不动的教训 [repo])。
成本低于 GRPO 但要新建 pair 管线,且修的是点而不是分布——仅当 RL 续训出现
lenient 回退时启用 [推断]。

**不做:prompt/模板侧补丁。** nokeep 证据表明格式行为在权重里 [repo];
canonical 评测模板固定,工程侧改 prompt 治标不治本,且会污染与社区口径的可比性。

## 2. 变量 pass / 少 pass 训练是否有可达路径

### 2.1 固定 ckpt(Inkling-2-Mini 本体):推理侧路径全灭,训练侧只剩两条窄路

- **免训练/adapter fold 全部判死** [实测]:裸 2-pass 6.7%、训练 fold 短中链 91% 但
  800+tok 崩到 16%、跨 ckpt 移植 14%(比裸跳还差)。fold 是"prefill 边界的单程票",
  SWA ring 逐出后无承载面。
- **RL pass-count reward(run9 已在训,w1=0.2)是固定 ckpt 上唯一活着的减 pass 通道**
  (实测, RUN9-DESIGN-DRAFT addendum): 它是效率-质量权衡而非免费午餐,长链天花板由
  fold 证据预示。
- **loop forcing 的正确可训练面已定位但尚未 witness** [实测,loopforcing-correct-surface.md]:
  ctrlgate bank 在 pass-1 CE 无 autograd 路径(vacuous);MVE = loop-core entry bias
  (27,648 参数),须先跑 10-step grad witness。这是"浅 pass 可读化"训练的合法入口,
  但它服务的是 shallow-readout/pass-skip 的远期可能,不是当下收益。

### 2.2 write-back:少 pass 训练的第一条实证配方(本轮调研最重要增量)

**LoopMLM / preference write-back(arXiv 2611.33468)** [原文]:

- 深 pass 的生成回训共享块**只经单 pass**,无参考答案、无正确性过滤;
- 单 pass 与多 pass 精度双双提升;数学六基准对 iso-token 非循环对照相对增益最高 46.2%;
- **GSM8K 关键数字:只在 pass 2-4 上应用更新后的块即可恢复几乎全部 4-pass 增益**——
  单 pass 学来的更新能惠及同一块的后续 pass,机制上与 Inkling 共享权重拓扑同构;
- **警示**:该优势依赖 input injection;无 injection 的匹配模型上消失。Inkling 是
  restart 家族但有 message passing(功能上近似 injection)——可移植性**不确定,
  需要本地 probe** [推断];
- 内部交叉验证已有:SKILL.md wave47 条目"write-back 是训练时内化深度,
  死亡判决不适用;单调性活 → write-back 内化优于 LoopCD 外推" [实测]。
- **可达性判决**:write-back 是离线蒸馏协议,不需要 RL 基础设施、不需要变 pass
  serving——用 unbound 系 ckpt 自己的 3-pass 生成当 teacher、单 pass 前向当 student,
  数据可从 run9 rollout 直接复用。**这是 free-tier 算力量级内唯一可达的"少 pass 内化"
  实验** [推断]。

### 2.3 真·变量 pass:midtraining 级门槛,但 varloop donor 生态已可白嫖

- TML-d24-varloop-research [repo]:midtraining 按 1:2:6:2:1 采样 pass 数——这个配比
  是 pretraining 级投入,free tier 不可达;且官方自己 post-train/RL 也固定 3 pass,
  **说明即便对 TML,RL 阶段的变 pass 也不是既成配方** [repo]。
- **2DSD(SqueezeAILab)官方 drafter 已发布**(11-29,Apache-2.0)[repo]:
  depth-conditioned DFlash-2(5 层、hidden 2304、k=8),训练深度 r∈{1,2,3} 按
  (0.5,0.25,0.25) 采样,13K prompts × 20 epochs;H100 上 R=3 平均 3.71×、
  GSM8K 3.42×,且**零重训迁移 R=4(4.38×)/R=5(4.20×)**,精度持平(78.2-80.1 vs
  AR 79.0-79.9)。这是"深度条件化训练可行且跨深度泛化"的第一个开源工程证据 [repo]。
  意义:若未来走 varloop donor 路线,drafter/spec 不需要自己造——但注意它是
  donor 专属,与 fixed-3-pass Inkling 无关。
- **结论**:全量 varloop 训练(1:2:6:2:1 采样)对我们不可达;可达的是
  (a) pass-count RL(在训)、(b) write-back 离线蒸馏(新,低成本)、
  (c) 远期 last-KV/pass-decoupling 训练(loop forcing 面 witness 之后)。
  若战略目标转向"直接拥有变量 pass 能力",正确动作是**把 varloop donor 当独立
  引擎目标适配**,而不是在 fixed ckpt 上复刻 midtraining [推断]。

## 3. 下一轮云端训练最小配方(format-fix round,预注册)

目标单一变量:**修 boxed 格式纪律,lenient 数学能力不许掉。** 其余全部冻结。
一个变量原则继承 run9-launch-prep 纪律:本轮不开优化器变量、不开数据池变量。

### 3.1 配置表

| 项 | 取值 | 依据 |
|---|---|---|
| 基座 | **run9-adam-step28 续训**(非 fresh LoRA) | lenient 97.3 系列最强;格式是小距离移动,续训 8-16 步够 [实测]+[推断] |
| 框架 | Tinker GRPO,train_run9.py 原脚手架 | 已验证链路,零新工程 [实测] |
| 数据 | run9 原 pool 不变(gsm8k+loop mix,on-policy rollout 即数据);anchors 不变 | 单变量纪律;format 在 math 行上就有足够暴露(11/150) [实测] |
| 奖励(唯一改动) | ① quality extraction 换 strict(复用 vendored mathcheck 同一函数);② 格式项 −0.2~−0.3,correct-only 门控;③ loop reward / pass-count w1=0.2 / think_cap 1600 / underthink [400,1500] 全部不变 | §1.3;correct-only floor 防黑客 [实测]+[repo] |
| 优化器 | **AdamW lr 1e-4**(即 run9 原配置) | run8 预注册判决:dimuon 未达 margin(acc 97.3/96.7 vs adam 98,margin rule = +2pp),优化器已锁定 adam [实测,RUN9-DECISION.json]。**Muon/Sparrow(矩阵)+AdamW(向量)的双优化器本轮不验**——它是 run8 已判负方向的变体,格式修正是小步塑形,优化器方差是混杂;若要重开,等格式轮落地后用 dimuon-mid lr 1e-3 单臂 sidecar(free tier 允许 2 并发)独立验证 [推断] |
| LoRA | rank 32,attention only(q/k/v/o/gate) | run9 原配置;与全部四家社区 post-train 的编辑面一致(expert 不动) [实测]+[repo] |
| 步数 | 计划 16 步,save_every 4(4/8/12/16 四个 checkpoint);strict 若 step8 已平台可提前收 | 格式是小距离:参照 dimuon-lo 格式对齐 +17pp 在 28 步内完成、Prime 60+20 步见效 [实测]+[repo];quota 纪律:单臂单 client,checkpoint 生成速率远低于 run8 三臂事故线 |
| 成本估算 | 16 × prompts/step × 8 × 约1400 tok,单 client 免费额度内 | run9 同口径 [实测] |

### 3.2 预注册验收门(canonical n150,same-binary A/B vs run9-step28)

| 指标 | 门槛 | 失败处置 |
|---|---|---|
| gsm8k strict | ≥ +3pp(目标追平 noloopv2 95.3 的 ±2pp 噪声带) | 未达 → 检查格式项幅度,+0.3→+0.5 再走 8 步,仅一次 |
| gsm8k lenient number | 不低于 97.3 − 1.5pp(**数学能力不许掉,硬门**) | 任一 checkpoint 跌超 2pp → 全臂 reject,退 DPO 对挖掘路线 |
| loopstress | 0/24 不变,mean ntok ±15% 内 | 超 → 疑 length-collapse hacking,查 correct-only floor 是否生效 |
| ifeval strict | 不差于 run9-step28 超过 2pp | 超 → 判格式训练外溢,降格式项重训 |
| boxed 污染率 | number-correct-strict-miss ≤ 3/150(对齐 noloopv2 的 2/150) | 直接读 strict-miss 分解,与 canonical 同一脚本 |

### 3.3 不做清单

- 不重开 dimuon/Sparrow/Scion(run8 已判,重开需独立 sidecar 协议);
- 不改 think_cap/数据池/anchor(单变量);
- 不在本轮混入 write-back/pass-count 新实验(write-back 是独立离线蒸馏管线,
  建议作为 run10 候选另行设计,复用本轮 rollout 数据零成本);
- 不动 expert 字节(四家共识 + router 编辑失败记录 [repo])。

## 4. 检索记录(12 次内,全部一手)

1. HF API:raspy135/noloop(lastModified 2026-11-30,无 v3)、nokeepai 列表(无新 repo)
2. GitHub API:eelbaz/RSI-Loopers commits(止于 11-27)、nokeepai/unbound commits(止于 11-29)
3. HF nokeepai Basalt 模型卡全文(v3.1 loop RL 20 步细节)
4. arXiv 2611.33468 摘要核验(LoopMLM write-back)
5. arXiv 2610.20639 摘要核验(Same Answer New Box)
6. arXiv 2611.31950/2612.02029/2612.01360 核验(搜索引擎命中为假阳性,排除)
7. arXiv 2612.00452 核验(假阳性,排除)+ arXiv API "T-LoopFormer" 检索(零结果,证伪)
8. arXiv API "dynamic early exit looped" 检索(无新增)
9. HF API:thinkingmachines 全系 + TML-d24-varloop(lastModified 11-30,mtp.safetensors 在列)
10. HF API:varloop 生态搜索(2DSD drafter×3、loom/GGUF/MLX 转码)
11. HF API:Inkling 生态按时间排序(12-03 新条目全为量化/人格重打包)
12. HF minseo25/2dsd-dflash2-drafter 模型卡全文(训练配方+跨 R 迁移数字)

## 5. 引用

- https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop
- https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-Basalt(v3.1 loop 表)
- https://github.com/nokeepai/inkling-2-mini-unbound
- https://github.com/eelbaz/Recursive-Self-Improving-Loopers
- https://huggingface.co/thinkingmachines/TML-d24-varloop-research
- https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter
- https://github.com/SqueezeAILab/2DSD
- https://arxiv.org/abs/2611.33468(LoopMLM preference write-back)
- https://arxiv.org/abs/2610.20639(Same Answer, New Box)
- https://arxiv.org/abs/2611.37814(RLD,超深度稳定,备查)
