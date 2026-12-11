# run10→run11 自动点火链独立审查（只读，不改代码）

- 日期：2026-12-04。审查人:Planck。方法:纯静态源码阅读 + argparse/续训语义对账 + 现网状态核实(screen run11watch/run11pipe 已武装,step16 三门 eval 尚未落地)。
- 范围:`tinker-run8/tools/verdict_run10_base.py`(comparator)、`tinker-run8/verdict_watcher.py`(watcher)、`tinker-run8/run11_pipeline.py`(pipeline)及其直接依赖(vendor/train_rl.py、launch_run11.sh、eval harness env 契约)。
- **总判决:无 P0(不会点错 checkpoint、不会静默烧错预算——唯一自动点火分支 step16-passes 的参数链全部核实正确)**,但有 **4 个 P1**:判决树缺一条分支、watcher 败局死等、pipeline 未实现两条 leader 已下决策。step16-ifeval 落地前,P1-1 和 P1-3/4 值得 leader 决定是否热修。

---

## P1-1 判决树缺"step12 过门 / step16 失败"分支,预注册意图落空

**证据**:`verdict_run10_base.py:155-163` `passes(p16)` 是唯一 ignite 分支;`:171` improving、`:181` flat、`:192` regression 全部不点火。`launch_run11.sh` 注释(:17-18)写明的决策规则是"pick the run10 ckpt that **passes canonical acceptance**;step16 preferred if tied"——即**任何一个 ckpt 过门都应被采用**。

**缺陷真值表**(p12/p16 各自过/败):

| p12 \ p16 | pass | fail |
|---|---|---|
| **pass** | 走 step16-passes ✓(tie 优选 16,符合规则) | **无分支**:trend 路要么 improving(浪费 extension)、要么 flat/regression(留给 leader)——**明明 step12 已过硬门却无人点火** |
| **fail** | 走 step16-passes ✓ | trend 三分支 ✓(设计意图) |

**现实触发概率不低**:step12 实测 strict 0.9333(差 1 题,门 0.9367)、污染 7(门 ≤3)。n=150 下 strict 的 1 题 = 0.67pp,步进噪声可能把 step12 推过线而 step16 不过;或反向。**注意 `:155` passes() 不看 ifeval、不看 loopstress 硬条件**(loop_rate 只在 `:147-149` 产 WARN 文本)——"过门"定义实际是 gsm8k 三件,与 `score()` 里(:95-102)的另一套 hard-gate(从未被 decide 使用)不一致,两个 mismatched 门并存,score() 实质 dead code。

**次要**:`:142-143` lenient 边界恰好 0.9583 计为通过(`<` 严格小于),与 `:126` 注释"0.9733 - 1.5pp"一致,方向正确;n=150 下 lenient 粒度 0.67pp,0.9583 这个非对齐阈值意味着 143/150(0.9533)失败、144/150(0.96)通过,无边界模糊。strict=0.9367 在 n=150 粒度上不可达(140.5/150),无歧义。污染恰好 3 计为通过(<=)。**边界语义本身正确,无重叠、无不可达分支**(improving 的 `strict_diff>0.005` 对 n=150 实质是"至少多对 1 题",因为 0.005 < 0.0067——量化合理)。

**建议**:补分支 `passes(p12) and not passes(p16) -> ignite step12`(或显式并入 winner 逻辑),由 leader 定夺;不修则接受"该情形下链路静默停火等 leader"——这其实是安全退化,不是错火,故定 P1 而非 P0。

## P1-2 watcher 在 eval 失败/低覆盖时无限死等,无超时无报警

**证据**:`verdict_watcher.py:21-34` have_all() 只看三件事:文件存在、>200B、`partial` key 非真。**不看 coverage**——step12-ifeval 的历史教训(低覆盖无限重试,SKILL 08:35 记录)在这里重演:低覆盖输出一旦落地,watcher 视为齐全,comparator 用残缺数据判决。反向失败:某门 eval 彻底失败不落盘(orchestrator 重试耗尽放弃),`while True`(:37)+`sleep(120)` **永不退出、永不报警**——今晚无人值守场景下这就是"链路静默死亡"。`partial` 检查只认 harness 自写 partial=True 的格式,gsm8k/loopstress 输出无此 key(无效检查)。

**停旗**:`:38` stop flag 只在轮询循环内检查,睡眠粒度 120s,可靠但最多延迟 2 分钟;点火动作(:64/78)是原子 subprocess 调用,无所谓中断。停止机制本身合格。

**建议**:加 6-8h 死等上限写 `/tmp/run11_needs_human`;have_all 加 coverage>=0.5 门(ifeval 已写 coverage key,SKILL 08:35 修复)。

## P1-3 pipeline 未实现"多 ckpt 过门只验收最后过门者"(GPU 浪费,非错火)

**证据**:`run11_pipeline.py:290` `for step in sorted(ckpts)` 升序,`:302` 每个 paired 且 passes 的 ckpt 独立走 `process_step`——**每个过门 ckpt 都 merge+pack+repack+dropfile 三 leg 入队**。leader 决策(2026-12-04 10:00 记录):"多 checkpoint 过门 → 只验收最后一个过门者(GPU 纪律)"。代码里没有任何"最后过门者"选择逻辑。后果:若 step12/16 双过门,验收 GPU 小时翻倍(每 ckpt gsm8k n150+ifeval n541 约 2-3h),且两组 dropfile 让编排器串行烧两遍。

**缓冲事实**:checkpoints 在 4 步间隔产生(4/8/12/16),非同时落地——pipeline 会在 step12 过门时立即开工,等 step16 过门时已烧掉 step12 的 merge+eval。真正的修复需要"训练 done 后统一选最后过门者再开工"或"新过门者出现时撤销前者 dropfile"(后者复杂)。**最低成本修补:把 process 推迟到 `training_done()` 后一次性 `max(passing_steps)`**。

## P1-4 pipeline 未实现"hidden-gate 全灭写 /tmp/run11_needs_human"

**证据**:leader 决策同款记录:"hidden-gate 全灭 → 写 `/tmp/run11_needs_human` 报警"。`run11_pipeline.py` 全文无 `needs_human`;全灭路径走到 `:310-312`"training done, all checkpoints resolved — pipeline exit"**静默退出**(每个 ckpt archived-only 也算 resolved)。无人值守下,训练质量全灭与训练成功在本链路上**外部不可区分**——必须有人读 pipeline log 才能分辨。

## P2 健壮性项(不阻塞今晚,但应记录)

1. **P2-1 配对发现机制脆弱**:`run11_pipeline.py:63/73` 用子串 `'"event": "checkpoint"'` / `'"event": "hidden_gate"'` 行内 grep 后再 json.loads。HiddenGate 记录格式若改 pretty-print 或键序变化,配对静默失效且 `pending_pair` 永远 True——死等,与 P1-2 同型。当前 train_run11.py:258-277 的单行 jsonl 格式与此假设一致,现状安全,selftest(:315-352)算半个契约保护。
2. **P2-2 download/merge/pack/repack-failed 永久放弃无报警**:`:291-293` 终态集合含全部 failed 状态,永不重试;done 后 `unresolved` 不含终态(:309)→ pipeline 正常退出。Tinker 下载偶发失败属常态,4 次重试后整链对该 ckpt 静默放弃。
3. **P2-3 comparator 与 watcher 步数表述不一致**:`verdict_run10_base.py:175` 行动文本写 `--steps 8`,watcher 实际发射 `:74` `--steps 24 --start-step 16`。**经核实 watcher 是对的**:vendor/train_rl.py:679 `for step in range(args.start_step, args.steps)` 绝对计数,24-16=8 续训步(:77 注释正确)。comparator 文本若被人工复制执行会跑 0 步(range(16,8) 为空)。低风险,建议统一。
4. **P2-4 watcher 非幂等点火**:step16-passes 下 launcher patch 用 sentinel replace(`verdict_watcher.py:61-62`)。若 watcher 意外重启,第二轮 replace 找不到 sentinel(launcher 已被第一轮改写)→ 不 patch 但照样 screen 点火 run11 第二次。Tinker 按用量计费,双 run 是真金白银。`launch_run11.sh:22-25` 的 sentinel 自检只在原样时拦截,已填状态放行。**最低成本修复:点火前检查 `screen -ls` 或写 done-flag**。
5. **P2-5 边界时间窗竞态(良性)**:orchestrator 可能因 retry 重写输出文件;watcher 120s 轮询读到半写 JSON 时 `json.load` 异常被 `:31-32` 吞掉返回 False,下轮重试——良性。comparator 输出非原子写(`:114-116`),但单写者单读者,风险可忽略。
6. **P2-6 improving 分支续训链断裂点已声明但无人接手**:watcher `:80` 自承"run11 base pending its acceptance — manual or watcher-v2 decision point"。extension 训完(约 15-25min)后其验收 eval 不会自动发生,run11 不会自动点火——**这条分支的自动化在 extension 发射处戛然而止**,与今晚无人值守前提矛盾。这是设计声明过的边界,但 leader 应知道:improving 分支 = 烧一次 extension 预算后链路仍需人工。
7. **P2-7 env/并发面核实无缺陷**:dropfile 的 GSM8K_MODEL/LOOPSTRESS_MODEL/IFEVAL_MODEL 均被对应 harness 在模块导入时读取(gsm8k_eval.py:16、ifeval_eval.py:15、loopstress_eval.py:72),orchestrator 每腿独立进程,生效无误。pipeline 与 watcher 无共享可写文件;orchfix 杀编排器不影响两 screen(进程组独立)。mem-gate 在重活前多次检查;`vm_stat` 16384 页大小在 M1 Max 正确。

## 核实为正确的关键路径(给 leader 的定心证据)

1. **点火参数链全部真实匹配**:train_run10.py argparse 确有 `--steps/--start-step/--format-penalty/--resume-state/--tag/--optimizer/--lr/--arm`(:298-391);续训语义正确——`range(start_step, steps)` 绝对计数(vendor/train_rl.py:679)、batch RNG 逐步 fast-forward 复现原种子调度(:624-641,含 cat_frac 镜像逻辑)、`load_state` 恢复 trainer state 含优化器(:656-657)。format-penalty 0.25→0.5 变更是预期内实验变量;optimizer adam 与原 run 一致(launch_run10.sh:9)。
2. **step16-passes 点火链**:comparator TRAINER 路径(:24-27)与 launch_run11.sh 注释里 harvest 实证路径逐字符一致;`--state-from` 默认 12(train_run11 继承 run10 默认)与 leader"不改"决策一致,step8 天然不进候选(read_checkpoints 只收非 null path,run11_pipeline.py:63-69 + train_rl.py:735 的 keep_state 逻辑)。
3. **eval_error fail-closed**:read_gate 的 hidden_gate_eval_error → passes=False(run11_pipeline.py:78-79);未配对 ckpt 等待而非猜测(:296-299),方向正确(代价是 P1-2 同型死等)。
4. **orchestrator 边界**:pipeline 只用 dropfile 原子写(os.replace,:205-208)+ 从不碰 queue 快照,与 orchfix 的杀-改-重启协议无冲突。

## 修复优先级建议(给 leader,按今晚时间价值排序)

1. **P1-2 死等报警**(最低成本最高价值:加超时写 needs_human)——防止今晚链路无声死亡。
2. **P1-3 最后过门者**——在第一个 hidden-gate 过门事件落地前修都来得及;不修的直接成本是可能 2-3h GPU 重复验收。
3. **P1-4 全灭报警**——与 1 同一个 needs_human 机制,顺带做。
4. **P1-1 step12-pass/step16-fail 分支**——不修的安全退化是"停火等人",可接受但要知道;修则同时澄清 passes() 是否应含 ifeval/loopstress。
5. P2-4 幂等点火一行检查,顺手做。

---

## 附:MMLU base vs run11 +24pp 的口径核查(2026-12-05 leader)

**表面数字**:base 57.6%(288/500)→ run11 81.8%(409/500),+24.2pp。
**口径陷阱**:`noparse` base=160/500 vs run11=1/500;`termination_rate` base=53.6% vs run11=100%;`cap_hit` base=232 vs run11=0。
**判读**:这不是同口径对比——base 有 46% 的样本被 token cap 截断(thinking 冗长),截断的生成几乎全部 noparse,noparse 按错计。run11 的"思考废话腰斩"特性让 100% 生成完整终止,所以 MMLU 增量里**混合了两个真实但不同的效应**:(a) 完成率效应(termination 53.6→100,机械性提升解析率);(b) 真实知识/推理增量(未知)。
**strict 口径重估**:如果硬算"双方都终止的样本上的准确率"才有可比性,但 base 的 53.6% 终止子集不是随机抽样(长题/难题更倾向截断),纠偏不可直接做。
**结论**:**MMLU +24pp 不能作为能力增量引用**,社区报告里必须写口径。可引用说法:"MMLU 完成率校正前的表观增益 +24pp,主要由思考长度压缩带来的生成完整率提升驱动(53.6%→100% termination),真实知识增量需要 iso-termination 重测"。若需要干净的 MMLU 数字,base 需要更长 gen cap 重跑一轮(noparse 应趋近 run11 水平)。
**与其它 bench 的一致性**:gsm8k strict(+2pp 小)、ifeval strict(+6pp 中)、math500(+1.6pp 小)、loopstress(8.3%→0 大但机制直接)、think tokens(941→256 中位,-73%)——这些口径都干净。MMLU 是唯一失真的。
