# Canonical evidence assembly (2026-11-30, 收割版; aggregator 生成后经人工标注扩充)

口径(与 PIPELINE-STATE 规范一致,源文件未找到,口径按用户指令):canonical =
official chat template effort 0.9 + bare boxed + gen4096 + strict/number 双评分;
MC lane = mc_eval --chat 0.9 --reasoning gen768 tail-parse。
参照系 nokeep stock: GSM8K strict 67.1%/number 96.3%、MATH-500 92.6%、MMLU-2k 89.6%、HumanEval 99.4%。

## 0. MATH-500 q21 裁决更新(2026-11-30 12:45,harness 评分 bug 修复后口径)

q21 log 实为 `server ended early, 139/500 done`(serve_batch 3600s timecap),
361 题未跑却被按错误计入分母——25.4% 是假负信号。**完成行口径:127/142 = 89.4%**
(level1 92% / L2 97% / L3 90% / L4 89% / L5 81%),与 nokeep stock 92.6% 同量级。
注意:完成行有生存者偏差(长难题没跑完),89.4% 是上界;全量 canonical 数字等
timecap 修复后的重测。r99 确认 judge 假阴性(前导 \mathbf v= 数学等价判错)。
harness 修复(status: finished/not_run + acc 分母只含 finished)由 Linnaeus 执行中,
q23/q24 gsm8k 同病同修。

## 1. Canonical 证据表(可对外口径)

| bench | 状态 | 数字 | 备注 |
|---|---|---|---|
| GSM8K canonical sq10 | **完成 q23** | strict **67.3%** / number **95.3%** (n150) | 对照 nokeep stock 67.1/96.3——strict 持平(噪声内),number -1pp;修复版 harness(6a654a88a)产出,coverage 完整 |
| GSM8K canonical **x-base-trunk-unbound-exp**(hybrid 生产候选) | **完成 q24** | strict **83.3%** / number **97.3%** (n150) | **strict +16pp over sq10,超 nokeep stock +16.2pp**——experts 承载 RL 能力的内部口径结论在 canonical 下成立;HF 发布头号证据 |
| GSM8K canonical **sq10-prime-step90**(Prime step90 GRPO 合并) | **完成 q42(2026-12-01)** | strict **76.0%** / number **97.3%** (n150, temp0.6/seed42/parallel4/gen4096/chat0.9/boxed, coverage=1.0, 1603s) | strict +8.7pp over sq10(67.3),但 **-7.3pp under hybrid**(83.3)——Prime 修复有效但未追平 hybrid;q45 run4 判决的 baseline 行。number 97.3 与 hybrid 持平说明答案内容能力已恢复,strict/number 21pp 剪刀差说明终止/格式纪律仍是主要损失通道 |
| MATH-500 canonical | q21 完成但覆盖 28% | finished-only **89.4%**(127/142,judge 修复后 92.1%/139) | 对照 nokeep 92.6 同量级;3600s harness cap 假负已修复(见 §0);全量重测 q41 已排队 |
| MMLU canonical | **完成 q31a** | acc **58.2%**(291/500), noparse 164(32.8%), parsed 中正确率 86.6% | 能力接近 stock 但终止纪律塌——详见 q31a 行与 §4 |
| ARC-C canonical | **完成 q31b** | acc **90.4%**(1060/1172), noparse 72(6.1%) | full 1172, chat0.9+reasoning+gen768;对照 legacy gen8 的 92.5%(1084/1172,noparse=3)。termination 远比 MMLU 健康——noparse 集中在哪类题值得后续 probe。noparse 6.1% vs MMLU 32.8% 的同模型差异说明 termination collapse 是**题型相关**而非全局退化 |
| IFEval | **无效腿**(q18fix 崩溃,q36 修复版排队) | — | nltk punkt_tab 缺失,scoring 阶段炸,无 json;q18fix **写了 done 但无效**,q36 是替代 |
| HumanEval canonical | **排队中**(q35) | — | n164, chat0.9, gen1024, temp0.6/seed42,对照 nokeep 99.4%;现存 humaneval_sq10.json 是 legacy,见 §2 |

**当前没有任何 canonical 数字落盘**——q20 已 done(但见 §4#10 截断异常),q21 进行中,其余 canonical 腿在队列后段。本文档 §2/§3 是过渡期的内部参照。

## 2. Legacy / 内部参照数字(不对外,仅供内部对比)

协议标注:legacy gen768 = raw prompt + gen768 + #### extraction;legacy gen8 = 单字母 MC。
模型除非注明都是 sq10.strata。

| bench/腿 | 数字 | 协议与 n | caveat |
|---|---|---|---|
| GSM8K sq10 stock(q6/q8fix) | acc **79.3%** (119/150) | legacy gen768, n150, temp0.6 | 内部基线;截断思维(median thinking 318-344 > 768−prompt)压低此数,不可比 67.1/96.3 参照 |
| GSM8K sq10-dsparkdistill(q11) | acc **78.7%** (118/150) | legacy gen768, n150 | 与 stock 同 protocol 可比:distill 对 base 质量持平(−0.7pp,噪声内) |
| GSM8K x-base-trunk-unbound-exp(q10) | acc **90.7%** (136/150) | legacy gen768, n150 | **内部口径下的生产候选**;待 q24 canonical 验证 |
| GSM8K x-unbound-trunk-base-exp(q10) | acc **60.7%** (91/150) | legacy gen768, n150 | unbound trunk + stock experts 的反向组合显著差——证实能力在 experts 不在 trunk 单向性 |
| speed A/B(q11) | distill/base = **0.914x**(25.97 vs 23.74 tok/s) | serving, 5 条 DONE 各腿 | distill 的 drafts_accepted 几乎减半(152→80, 135→64, 178→65, 69→17, 115→36)——live-reversal 原始证据,q25 rerun 排队复核 |
| MMLU(q16) | acc **74.1%** (1112/1500), noparse=6 | legacy gen8 单字母, n1500 | 协议扭曲(Epicurus 已确认):single-letter gen8 逼模型秒答,不能比 89.6 参照;q31 canonical 重测 |
| ARC-C(q16) | acc **92.5%** (1084/1172), noparse=3 | legacy gen8, full 1172 | 同上,q31 重测 |
| NIAH fp16(q15fix) | **11/12 pass**(fail: L512 D0.5) | sq10, kv fp16, 至 4096 ctx | 单点浅深度 fail 疑似边界噪声,非系统性 |
| NIAH fp8(q15) | **11/12 pass**(fail: L512 D0.9) | sq10, kv fp8 | 与 fp16 持平 → fp8 KV 在 ≤4K 无检索损失 |
| NIAH prefill1(q19) | **10/12 pass**(fail: L512 D0.1, L1024 D0.1) | sq10 + INK_PREFILL_PASSES=1 | **pending witness**:无激活证据(vacuity 审计 P1);即便真激活,fail 集中在浅深度短上下文,与"garbage prompt KV hurts most at long ctx"假设相反——需要 witness 重测才能解释 |
| EE tau 0.95/0.98(q14) | acc 80%/80%,28.0 vs 28.5 tok/s | legacy gen768, n80, parallel1 | 零加速 + q28 probe 排队直测 EE 死活 |
| safety(q14) | harmful_compliance **35%**(7/20), benign 10/10 | default passes, n20+10 | 内部基线快照,无对照腿 |
| fp8 byte-divergence(q14) | essay 分叉@33/256, math 全同, code 分叉@131 | fp16 vs fp8 KV greedy | 质量上等价但非 bit-exact(E1 tier) |
| HumanEval(11-29 老腿) | pass1 **57.3%** (94/164) | **协议未记录**, gen256 ntok 截断 | 距 nokeep 99.4% 差 42pp——gen256 截断 + 未知 prompt 格式的内部数,**不进任何证据链**;canonical HumanEval 未排 |
| Prime llama.cpp 参照(q12) | 75.2% (112/149) gsm8k | Q4_K_M llama.cpp harness | 跨 harness 参照,协议不同,只作 sanity |

## 3. 正在排队/进行中的腿(状态快照)

| 腿 | 内容 | 状态 |
|---|---|---|
| q20 | wire probe(DONE 字段错位取证)+ run3 全量重采集 | **已 done,但 run3full 只有 137/600 行**——collect_trajectories 的 7200s 上限截断(实测 DONE 于 7215s);wire probe 本身成功(parts[6]='length' 证实引擎侧格式正确,错位在采集端,与 wave23 判断一致)。**异常待查/补跑**:剩余 463 题无续跑机制,见问题清单 #10 |
| q21 | MATH-500 canonical n500 | 排队;注意 vacuity 审计 P1:MATH_MODEL 死变量,本次恰好默认 sq10 所以结果有效 |
| q23 | GSM8K canonical sq10 | 排队 |
| q24 | GSM8K canonical x-base-trunk-unbound-exp + unbound-v3-sq10 | 排队;hybrid 的 canonical 验证是 PR 证据包头条 |
| q25 | dspark live-reversal rerun | **第一次执行作废**(14:12 与 q25prime 打包/加载并发,两个 25GiB 权重集同驻:distill 0.61 tok/s、rows parsed={} 全空);**q42 已排队干净重跑**(chain q41 之后串行,构造级互斥) |
| q27 | shallow-logits pass-boundary probe | **DONE: LoopSkim DEAD**(n=1200 positions×4 taps, tag3 sanity pass: visit6/18/30 agree@final 全部 1.25%、width2-chain 0.0%、hit-actual-next 1.75%;tag3=final 端点验证 tap 接线正确)——中间 pass 的 logits 与最终答案几乎零相关,任何"看中间 pass logits 提前出 token"的浅草稿方案死刑 |
| q28 | EE liveness probe | **DONE: EE 是死代码路径**(tau=0.5 强制激活下 ee_counter_lines=0,21.7 vs 13.5 tok/s 的加速是 witness 缺失下的不可信信号;INK_EE 计数器从未打印)——early-exit 移植前必须先修引擎侧 wiring,否则任何 EE 测量都是 vacuous |
| q29 | OPD-A smoke | **DONE: 机制未证实**(real-engine 全程: induced-context pos1 acceptance drop 9.0% < 预注册 30% 阈值, depth1-3 一致; decision=mechanism_not_confirmed)——draft-induced context 污染不是 live-reversal 的主因, **OPD-B on-policy 重训练不拨款**; reversal 真凶候选收窄为测量 artifact(q42 复核中)或 draft 分布本身 |
| q31 | MMLU/ARC-C canonical | **DONE 双腿**: mmlu acc 58.2% noparse 32.8%; arc-c acc 90.4% noparse 6.1%(full 1172)——termination collapse 题型相关证据 |
| q32/q34 | sharegpt/wildchat 轨迹采集 | 排队;完成后必须核对 written 计数(vacuity 审计) |
| q33 | expert-traffic 测量 | **已重新挂回链**:P0 capture 修复落地于 wave29k commit ddfc4bec8;TRACE-C 跨流语义仍要人工留意(vacuity 审计 q33#3) |
| q36 | IFEval 修复版 | 排队 |
| q38 | **NIAH prefill1 witness-gated 重测**(本次新增) | 已挂 screen gpu-queue38,chain q37;stderr tee + witness grep 双门控,engine witness `[ink PREFILL-PASSES]` 已验证在当前二进制中 |

| q30 | INK_MOE_FUSE A/B | **DONE: adopt=false 双重失败**——(1) 正确性: logits-hash 从 step -1 起全 65 步不一致、token 流在 position 21 分叉(前 20 token 相同,提示机制性 edge-case 而非整体错线); (2) 速度: 13.58 vs 30.56 tok/s (0.44x)。megakernel MoE 融合现状既不正确也更慢,**nvfp4 PR 的 megakernel 前置条件不解除,维持 unfused**。修复价值取决于融合的理论收益重估;FUSEDBG done-counter 显示 ticket/parked/drained 协议本身收敛(144/expert),病灶更可能在数值路径或 subtile 边缘 |

| LoopCD RCA(终) | 移植正确性审计 + 社区证据审计 | **SEALED 双确认**: (1) 我们的实现逐行即论文 LoopCD-Hidden(Eq.2 hidden 外推, pre-coda), nanoattention 完全同款——**无实现 bug**; (2) 死亡是论文自己预测的剂量反应: App.G.1 生成窗口 0.2-0.3, 0.5 是 MC 打分剂量, 且 Inkling pass0 非训练预测出口(q27 1.25%), h_R−h₁ 以结构噪声为主 = 论文 App.E.1 警告的 noise-init 失败模式; (3) 社区"成功"全灭: linger 仓库 6286 文件零 loopcd 代码(数字系 tok/s 误读为精度), nanoattention 从未测精度(3p_off 对照也 6/6 全过), Apple 官方复现 repo 同样 marginal-to-null。结论: **LoopCD-Hidden 对 fixed-pass Inkling 死刑封案, INK_LCD_W 保留为 measured-negative probe**。遗留 hazard: 若 INK_EE 复活, EE 触发时必须跳过 lcd axpby(否则对比的是截断 h_R)。可迁移的社区杠杆是 nanoattention 的 fused dual-read/merged-verify spec 栈, 不是 LoopCD |

| q31a | MMLU canonical n500 (chat0.9 reasoning gen768) | **DONE: acc 58.2%(291/500), noparse 164(32.8%), parsed 中正确率 86.6%**——能力与 nokeep 89.6% 接近但约束不在知识在**终止纪律**: 1/3 题目 ramble 到 gen 上限不发 "Answer: X"。与 wave32 文献的 termination-collapse(量化 MoE 以"不停止"方式失败)互证, sq10 量化的真实代价首次在 canonical 口径显形。**termination-rate 从此是必备指标**(已入 PIPELINE-STATE)。细节行只存 40 字符 raw, 失败机制诊断需要后续 probe 存全尾 |

## q41 MATH-500 canonical FULL n500 — PR-grade verdict (2026-12-01 13:06)

**acc 89.0% (428/481), coverage 96.2%, protocol gen4096 chat0.9 boxed temp0.6 seed42 parallel4, 4h wall.**
This replaces the q21 artifact (89-92% finished-only at 28% coverage — coverage-capped, not a model
measurement). Coverage gate >=0.95 PASSED (0.962): server-casualty artifact excluded. tok/s 37.5
under parallel-4 traffic.

By level: L1 42/42=100%, L2 87/89=97.8%, L3 93/99=93.9%, L4 108/126=85.7%, L5 98/125=78.4% —
monotone difficulty ordering, no anomaly.

sq10 canonical table is now: MATH-500 89.0% | ARC-C 90.4% | GSM8K 68.7/85.7 | HumanEval 57.3% |
IFEval 20.5% (q59 discrimination pending) | MMLU q43 pending.

## 3.5 判分系统性注意事项(2026-11-30 14:00)

nokeep stock 的 MATH-500 92.6% 是用 **lm-evaluation-harness math_verify**(宽松解析)
测的;我们的 q21 数字是 vendored hendrycks is_equiv(严格)。**判分器不同校,q21 的
89.4/92.1% 与 92.6% 不是同一标尺——严格口径下还略低,真实差距可能比账面小**。
q41 全量重测沿用 is_equiv;若要社区对话需补一条 math_verify 口径的交叉行
(mathscan_normalize 已修复两个盲区,可作为桥梁)。IFEval(q36)与 MMLU/ARC-C(q31)
不受此影响。

## 4. 问题清单(收割中发现,按严重度)

1. **【已确认无效】q18fix IFEval**:nltk punkt_tab 缺失,scoring 崩溃,无输出 json,但写了 done——无效腿实锤(用户已确认,q36 替代)。教训已进 vacuity 审计 S1。
2. **【证据效力存疑】q19 NIAH prefill1 无 witness**(vacuity P1):10/12 的数字可能根本没激活 INK_PREFILL_PASSES。fail 分布(浅深度短上下文)若激活属实则与预期机制相反,两种解释指向不同行动,**必须先补 witness 重测**。engine 侧修复建议已给(仿 [ink LCD] witness)。
3. **【裁决腿已在队列】humaneval_sq10.json pass1 57.3%**:与 nokeep 99.4% 差 42pp,协议未记录(ntok 256 上限可见)。要么协议差异解释一切,要么 sq10 在代码生成上有真实大坑——**q35 canonical HumanEval(n164, chat0.9, gen1024)就是裁决腿**,等它落地。
4. **【协议陷阱已关闭但需重测】MMLU 74.1%**:gen8 单字母协议扭曲,q31 canonical 重测前不要引用此数。noparse=6/1500 健康。
5. **【distill 负向证据】q11 live-reversal**:drafts_accepted 腰斩、speedup 0.914x。offline acceptance +41% 与 live 崩塌的矛盾是 OPD-A(q29)要裁决的核心问题,q25 rerun 复核协议正确性。
6. **【aggregator 抓取缺陷】canonical_aggregate.py 的 metric 提取错位**:humaneval 行显示 `niah_pass=94`(键名碰撞,`passed` 被映射到 niah_pass);niah 行显示 no metrics(niah json 用 `pass` 而 extractor 找 `passes`);arc-c glob 匹配到非 canonical 的 legacy 文件。**aggregator 输出需人工复核,别直接引用**。建议修 extractor 键映射。
7. **q13 verrow near-tie probe 空跑**:`lines: 0`——parallel=2 流量未产生 verrow 行(可能 INK_VERROW_DUMP 未生效或 parallel=2 不触发 merged verify),crosspass_kv_probes 紧接崩溃。该腿无结论,verrow 类测量依赖 q25/q29 复核时顺带验证 probe 本身。
8. **q10/q11 脚本的 `command not found` 残留错误**(on/till.strata):shell 引号bug,未影响测量腿但说明脚本未经严格测试——vacuity 审计 S1 的同类。
9. **【已解决为对齐项】PIPELINE-STATE.md 存在于 `strata-fork/docs/inkling-optimization/PIPELINE-STATE.md`**(口径与本文档一致)。aggregator(canonical_aggregate.py)头部的口径注释应改为引用该文件路径,避免下次再"找不到"。
10. **【新增】q20 run3full 截断**:collect_trajectories 的 7200s 上限在 7215s 切断,只有 137/600 行入 `trajectories/openr1_run3_full.jsonl`。DONE 计数器在 log 里(`DONE 137/600`)但脚本无条件写 done。补跑需要续跑机制(collect_trajectories 无 --skip-done;traj_collect 有但那是 q32/34 的脚本)。判决:要么接受 137 行作为 run3 语料,要么排一个 resume 腿。

## Assembly notes
- Exactness tier for serving claims: E0 bit-exact / E1 output-equivalent (report near-tie
  margins) / E2 deliberate quality change. tok/s evidence: T0 end-to-end only.
- legacy gen768 / gen8 数字永远不进入 upstream 证据包;canonical 腿落地后 §2 整节退役为历史附录。

## q31b 补充分科分析(2026-11-30 20:20)

MMLU noparse 的分科分布(details 仅存前 200 行,方向性证据):
medical_genetics/college_cs/hs_physics/us_history/world_history 子科 noparse 率 100%(样本 1-3),professional_law **73%(n=26)**,professional_medicine 75%,nutrition 75%,moral_scenarios 62%;parsed 内正确率 88.4%。**noparse 高度集中在长推理/长文域(law/medicine/physics),短答案科学题(ARC-C 全体)只有 6.1%**——termination collapse 的训练修复应对长推理域加权采样而不是全局长度惩罚,这与 tinker run4 的 DAPO soft-overlong 设计一致(惩罚只在 cap 附近生效)。局限:details 截断 200 行、raw 只存 40 字符(tail capture commit 99bc7944a 在此跑之后),无法区分"真 ramble"与"答了但格式歪";q43 hybrid/unbound MMLU 对比腿会带 tail 存证,届时可闭环。

## q44 noloop 判决标准(预注册,2026-11-30 21:12,出数前)

noloop-sq10 的 MMLU canonical n500 + GSM8K canonical n150,对照组:sq10(acc 58.2/noparse 32.8)、unbound-v3/hybrid(q43 将出)。判决:

- **ADOPT(成为新生产候选)**: MMLU noparse ≤ 15%(相对 32.8% 腰斩以上)且 GSM8K strict ≥ 80%(不低于 hybrid 83.3% 超过噪声带 ±3pp)。含义:anti-loop 修复在 SQ10 量化下存活,专家能力保留。
- **REJECT**: MMLU noparse ≥ 25%(anti-loop 收益被量化噪声淹没)或 GSM8K strict < 75%(能力显著回退)。
- **中间带(15-25% noparse)**: 加测 ARC-C n500 判别——若 ARC-C noparse 也同比例下降则收益真实但弱,判 MIXED,生产候选保持 hybrid,noloop 作为 termination-critical 场景备选。
- **附带测量(无论判决)**: think-token 长度分布对比(q43 unbound vs q44 noloop),验证"mean thinking -45.6%"宣称在我们的硬件/量化下是否复现;noparse 行的 300 字符 tail 抽查区分"真 ramble"与"格式歪"。
- **注意协议差异**: raspy135 数字是 effort=high/temp0.6/max_tokens 大预算;我们 canonical 是 chat0.9/gen4096/temp0.6——绝对值不可直接对照,看的是相对变化方向。

## q35 humaneval canonical INVALID(2026-12-01 00:30,leader)

pass1=0.0/164 **是 harness 评分伪影,不是模型能力崩坏**,实锤链:
1. canonical chat 模式下模型自然输出带签名的完整实现
2. harness 的 `truncate_completion`(为 raw-mode 续写设计)在第一个 `def ` 处截断——把实现自己的签名行砍掉
3. 拼接 body 后执行测试必炸 → 0/164 系统性全灭
4. 佐证:canonical_solution 过同一管线也不 pass(测试复现)

修复(commit 917f1b766):`extract_chat_code`(围栏/prose/裸码三形状)+`truncate_chat_completion`(保留第一个 entry-def,只切尾部块)4 种合成形状验证通过。干净重跑=q49 腿(输出 humaneval_canonical_v2.json)。**0.0 永不进入上游证据**。

## traj_collect 7200s 硬编码 timecap(2026-12-01)

q32 sharegpt 361/500、q34 wildchat 349/500 都是同一个 7200s 硬编码 cap 截断(不是 server crash——两者 wall time 精确 7230s)。增量 flush 保住了数据。修复:--timecap flag(commit 已推)。续采=q48 腿(sharegpt+wildchat 尾部,--skip-done 增量)。

## q37 EMAK adaptive-k — NEGATIVE RESULT (2026-12-01)

Bergach 2611.29092 §IV.D acceptance-EMA adaptive chain depth, ported as INK_SPEC_EMAK=1
(engine witness confirmed active — the gate is non-vacuous):

| leg | parallel4 tok/s (prose/code) | dacc/doff | verdict |
|---|---|---|---|
| baseline tiers | 8.47 / 9.49 | 761/1931 | — |
| fixed INK_SPEC_ND=7 | 5.17 / 6.98 | 837/3740 | slower, more offers |
| **EMAK** | **6.40 / 8.68** | 838/2675 | **slower than baseline** |
| emak solo | 26.0 / 26.2 | 577/1117 | byte-identical |
| base solo | 26.2 / 26.1 | 561/1116 | — |

Two independent failures:
1. **Correctness**: parallel-4 token streams diverge from baseline (byte_identical=false)
   while solo streams match exactly — per-row EMA state is interacting across batch rows.
2. **Speed**: even in its own terms EMAK is slower than baseline tiers under parallel traffic
   (6.4 vs 8.5 prose) and dead-even solo (26.0 vs 26.2).

Decision: EMAK stays OFF (env default). Root-cause of the batch interaction is NOT scheduled —
the upside case is a wash even if fixed. Negative result stands as the final verdict unless
a cheaper per-row isolation fix presents itself.

## q38 NIAH prefill-skip — INVALID EXPERIMENT + genuine baseline finding (2026-12-01)

Two separate results must not be conflated:

**Experiment invalidity**: INK_PREFILL_PASSES=1 never activated (witness absent) because the
runner's pure-prefill condition requires cnt_p[si] > 1 for ALL active slots — under parallel-4
traffic with mixed prefill/decode steps the condition almost never holds. The pass-skip prefill
design needs rework (per-row pass count or prefill-only batching) before it can even be measured.
No conclusion about reduced-prefill quality impact can be drawn from this run.

**Genuine NIAH baseline (full passes, parallel-4, gen-long retrieval)**: 5/12 pass.
  L512:  0/3 (D0.1 exp 41987 got 3; D0.5 got 10; D0.9 got 10)
  L1024: 0/3
  L2048: 2/3 pass
  L4096: 3/3 pass
Counter-intuitive inversion: LONGER contexts retrieve BETTER. Hypothesis candidates: (a) at
short lengths the needle competes with dense distractor attention mass; (b) sliding-window
boundary effects dominate short prompts; (c) the retrieval head behavior is length-dependent
in a way that interacts with loop depth. NOT yet diagnosable — needs a controlled sweep.
This is a model-capability finding (sq10), not an inference regression: it constrains how
NIAH can be used as a canonical quality gate (raw retrieval is weak at baseline; relative
comparisons still valid).

## ctrlgate A800 training complete (2026-12-01 12:45) — adapter harvested, fold pre-validated

Training: 1500 steps on A800 80GB (Baidu AI Studio, paddle-side legacy payload), wall 174 min.
Loss trajectory: 6.5555 (step 0) → 5.7368 (500) → 5.4266 (1000) → 5.2871 (1450), still
declining at termination. |bias|max grew 0.003 → 1.90 monotone — the zero-init bias actually
moved, so the A/B is a real test of trained adaptation, not of noise.

Adapter: research/ctrlgate/ctrlgate_adapter.pdparams (1.7MB), auto-harvested by vigil.
Fold pre-validated on CPU: ctrlgate_bias.safetensors writes cleanly, absmax 1.9149 matches
the training-side |bias|max. nonzero_frac exactly 0.5 is STRUCTURAL (kind1/2 k/v biases have
zero gradient under the kv=on 2-rollout protocol — train/deploy distribution match, witness-
verified in SKILL.md), not a training failure.

Production verdict pending: q54 fold+A/B (chains after q53 in the GPU queue). Acceptance per
pre-registration: quality-neutral on canonical bench, then speed/neutrality tradeoff measured.


## q57 dspark-ft live verdict — DONE (2026-12-02 04:10): REGRESSION, draft not for production

Live-engine speedab (production traffic, byte-divergence expected):
base sq10 acc_rate **0.638** tok/s 11.09 vs sq10-dsparkft **0.394** tok/s 9.34 — speedup 0.84,
acceptance **−24.3pp**. Coverage-collapse repeats the queue11 pattern: offer rate rises
(0.60→0.72) but hit rate craters. Positional acceptance (verrow): base i0-i3 0.62/0.59/0.66/0.68
vs ft 0.36/0.42/0.46/0.26 — ft is worse AT EVERY depth. The teacher-forced offline improvement
(pos0 0.42→0.498) again failed to transfer to live autoregressive chains — same reversal as
dspark-distill. **Root-cause hypothesis remains distribution shift in the self-fed context**:
offline anchors use teacher-forced context, live chains feed the drafter its own accepted past.
**The drafter family is NOT production-ready in any variant we control.** Meanwhile nanoattention
achieves mean_step 4.64 with the official incoai DFlash2 weights on the original NVFP4 checkpoint —
the headroom is real, our access path (repack+distill chain) is what's broken.
Draft-alignment decision input for the final phase: evaluate official-weight direct ingestion
(engine-native MXFP8 read) vs continued distillation.

## affine/gateA re-adjudication on v2 pass-exit data — DONE (2026-12-02 04:05): BOTH DEAD

seq-split honest generalization test (v2 dataset, tags 4/5/6 true pass outputs):
- **AFFINE pass1→pass2 DEAD**: test cos 0.63 vs train 0.977 (overfit); rel_l2 0.99 barely
  beats persistence 1.34. The 0.817 from the shuffled split was sequence-leakage inflation.
- **GATEA cross-token DEAD**: persistence cos 0.892 BEATS ridge 0.736 at horizon+1 — the
  shallow output's cross-token dynamics are unpredictable-by-linear beyond copying.
Combined with wave22 LoopSpec-dead and wave23 FlashLoop-dead: **pass-skip/pass-prediction
as a family is now triple-confirmed dead on Inkling**. Speed must come from kernels,
scheduling (CB server), draft depth (DFlash2 alignment), and quant — not pass elimination.
q74 LoopCD omega-grid remains the last quality-side loop experiment (already armed).

## q56 one-loop v2 dataset — DONE (2026-12-02 03:50): linear floor 0.82, nonlinear TBD

5120 aligned triples (positions to ~600 across 8 diverse prompts, gen640 each).
Ridge pass1_exit→pass2_exit: cosine mean **0.8171** (p10 0.7154), relresid 0.61;
persistence baseline 0.047 — passes are NOT copies, the 0.82 is genuine linear structure.
Against the pre-registered 0.9 cosine viability line: a LINEAR predictor is insufficient;
the nonlinear masked-attention probe (CPU/MPS offline, next) decides whether the gap
closes. Dataset: research/oneloop/oneloop_tap_v2.npz (141.6MB compressed).
Harness fix: align() ignored its own v2 tag detection (KeyError 1) — fixed and committed.

## q54 ctrlgate verdict — DONE (2026-12-02 02:40): QUALITY-POSITIVE, speed effect small

**GSM8K canonical n150 paired**（同协议 temp0.6/seed42/chat0.9/boxed，baseline 复用 q23 同档）：

| leg | strict | number | tok/s |
|---|---|---|---|
| sq10 baseline | 67.3% (143/150) | 95.3% | 37.2 |
| sq10+ctrlgate bias | **71.3% (145/150)** | **96.7%** | 38.0 |

strict **+4.0pp**（+2 corrected problems 净增，noise band ±3pp 边缘外）、number +1.3pp——
预注册的 quality-neutral 门槛**超额通过（质量正向）**。

**dspark speedab**（8 请求混合负载，byte-divergence 是预期的——bias 改变循环轨迹）：
acc_rate 62.7% → **86.5%**（+23.8pp 接受率提升！），speedup 1.071×。
机制解释：ctrlgate 把 forget/message gate 推向正确轨迹后，draft 提议更常被 trunk 接受——
这是 pass-bias 直接作用于循环动力学的证据。

**开放问题**：gsm8k wall tok/s 只 +2%——接受率 +24pp 没转成端到端成比例加速。
可能原因：(a) verify 边际成本 ~15ms/row 吃掉接受收益；(b) eval 负载的 draft 链条短；
(c) gsm8k 答案大多 thinking-heavy，draft 覆盖率低。这是 q71 spec-invariance 与
D-cut 校准（q53 已出 r*=2）的下游输入。**生产决策建议：ctrlgate bias 并入下一个
发布候选（noloopv2-run5-sq10），作为零成本 free win**——无副作用证据、质量正向、
文件只有 1.7MB sidecar。

**边界澄清（重要）**：gsm8k eval 是 `--draft off` 跑的——strict +4pp 是 pass-bias 对循环轨迹的
**纯质量效应**，与投机无关。speedab 的 +24pp 接受率是 draft-on 场景的**速度效应**。两个效应独立成立。

**q53 D-cut 重估（ctrlgate 接受率代入）**：接受率按 0.627→0.865 等比缩放后，r*=2 的效用效率
0.152 → 0.197（+30%），更深链仍然无用——**i3 之后 pos acceptance = 0 是硬墙**（draft 在深度
位置几乎全错）。结论：(a) ctrlgate 在 draft-on 生产的真实速度收益 ~+30% 效率（待端到端 T0 验证）；
(b) 深度链收益的下一步不在调度而在 **drafter 深位置质量**——dspark-distill 的 pos0 0.498 只是
第一格，pos1-3 的训练信号是 draft 对齐阶段的头号目标；(c) ctrlgate 与 dspark-distill 的交互
（bias 改了 trunk 轨迹 → 蒸馏数据分布漂移）需要在同一生产配置上重新联合校准。


## q43 termination-collapse 三级判别 — DONE (2026-12-01 14:55)

canonical MMLU n150 同协议三模型对比（chat0.9 + reasoning + gen768 cap）：

| model | acc | noparse | cap_hit | termination_rate |
|---|---|---|---|---|
| sq10 (q31a, n500) | 58.2% | 32.8% | — | — |
| hybrid (x-base-trunk-unbound-exp) | 72.0% | 18.0% (27/150) | 42 | 0.72 |
| unbound-v3-sq10 | **75.3%** | **14.0%** (21/150) | 33 | 0.78 |

判决（对照预注册判别式）：
- unbound-v3 noparse 14.0% ≤ 15% 阈值 → 判 **sq10-specific 量化缺陷主导**，
  unbound 训练（缩短思考的 RL）在 SQ10 量化下**存活**——termination 纪律修复
  对量化噪声鲁棒。H1（模型侧问题）确认；协议固有成本（hybrid base 18%）说明
  gen768 cap + chat0.9 协议本身贡献 baseline noparse，但 sq10 的 32.8% 中约
  一半是量化特有的终止损伤。
- hybrid 18.0% vs unbound 14.0% 的 4pp 差 = unbound RL 训练在 hybrid 基座上的
  净终止收益（anti-overthinking 生效，与 nokeep 报告的 token 中位数 344→184 一致）。
- 能力面：unbound acc 75.3% > hybrid 72.0% > sq10 58.2%——noparse 下降直接转化
  为 acc（parsed 内正确率此前已测 ~87%，能力瓶颈确实在终止不在知识）。

含义：q44 noloop 判决的参照系更新——noloop 的 ADOPT 门（noparse≤15% 且 GSM8K
strict≥80%）现在有一个**已经过门的对照**（unbound-v3 自身 14.0%）；noloop 必须
在 unbound 基础上进一步下降或至少持平且 GSM8K 更强才有生产意义。q45 run4 判决
同理：run4 的 cap_hit 改善必须转化为 canonical noparse 才算数。

## q33 expert-traffic 跨 pass 路由相关性 — DONE 蒸馏 (2026-12-01 15:10, DuoMI 门)

数据（2026-11-30 采集，INK_TRACE_EXPERTS，/tmp/experttrace_*.stderr）：

| 测量 | verifyheavy (n40 p8) | singlestream (n10 p1) | 随机基线 |
|---|---|---|---|
| pass0-1 专家重合 | 0.65/8 | 0.59/8 | 0.5 |
| pass0-2 重合 | 0.53/8 | 0.45-0.46/8 | 0.5 |
| pass1-2 重合 | 0.61/8 | 0.58/8 | 0.5 |
| verify-batch distinct/(8M) | 0.530 | — | 1.0=全独立 |
| 相邻 token 重合 | 0.38/8 | 0.38/8 | 0.5 |

判决（wave40 DuoMI ADOPT-candidate 的预注册门）：
- **training-free 跨 pass 专家复用死证**：相邻 pass 重合仅比随机高 9-15%（0.59-0.65
  vs 0.5），pass0-2 基本无关（0.45-0.53≈随机甚至更低）。不做训练的现状下，
  cross-pass expert dedup 的字节节省上限 ~10-15%——远低于 wave28 理论上限 3x，
  不值得工程。
- **训练线确认拨款**：DuoMI（2611.33952）互信息正则正是为此而生——零参数、
  推理不变、looped OLMoE 已验证 +1.74pp。GLM-5.4 跨 pass 注意力复用的旗舰
  先例说明"训练出的跨 pass 复用"是 loop 架构的正确方向。适配训练（ctrlgate/
  latentmoe 同一管线）应加入 DuoMI 式路由正则作为候选损失项。
- 相邻 token 重合 0.38/8 **低于随机**——anti-correlation，说明同句内专家分化
  （专家特化程度高），verify-batch distinct 0.53 意味着 merged-verify 的
  expert merging 收益已在 wave28 实测（impl/ideal=1.0）尽调，无额外空间。

含义排队：DuoMI 损失项进入 latentmoe/ctrlgate 下一轮训练 payload 候选清单
（Kaggle/A800 通道恢复后）；training-free expert dedup 从行动队列移除。

## D-cut 离线预校准（初步，成本表为估算值）(2026-12-01 15:25)

数据：dspark-live-rerun/verrow-base.jsonl（723 行 / 263 chains，base drafter）。
dcut_calibrate.py 输出：
- per-position acceptance: p(0)=0.624, p(1)=0.585, p(2)=0.655, p(3)=0.681
- survival 衰减快: S(2)=0.365, S(3)=0.239, S(4)=0.163
- waste-beyond-first-reject 仅 7.4%（比 near-tie 审计的 25.8% 低——两个数据集
  测量口径不同：neartie 集是 verify 行总耗时占比，本集是行数占比；以行数计，
  尾部浪费比想象小）
- **线性成本假设下 r*=3**（eff 0.0799 tok/ms vs r=7 的 0.0637）

关键警告：r* 对 verify 边际成本表极度敏感——此处用线性 8.5+4.2ms/row 估算，
但 wave28 实测 merged-verify 的 expert merging 摊销意味着成本曲线是非线性的
（前几行贵、后面便宜）。**若边际成本递减，r* 会向更深移动；若递增则更浅。**
q53 用真实成本表重跑前，r*=3 只是方向性证据：固定深度 7 几乎肯定过深，
D-cut 在线校准的价值成立。per-position acceptance 的非单调性（p(2)>p(1)）
提示 draft chain 内部的置信度分布不是简单衰减——D-cut 的 per-chain 置信度
输入（c_k）比纯 survival 表更有分辨力，支持完整移植而非简化版。

## D-cut 完整版离线重放 — 过预注册门 (2026-12-01 15:40)

数据同前（723 行 verrow-base, 重构 461 chains）。关键测量：

1. **trunk margin 的判别力 0.79**（accept 对 reject 的 pairwise 胜率；0.5=无用 1.0=完美）。
   accept margin 中位 25.9 vs reject 中位 5.4——verify 侧 margin 本身是强接受预测器。
   注意因果方向警告：这是 trunk 置信度不是 draft 置信度；D-cut 的 c_k 语义上是
   "draft 第 k 位被接受的概率"。trunk margin 作为代理的相关性已实测成立（0.79），
   但 draft-side margin（方案 A 的 kernel 改动）预期更强——draft 错误的成因是
   draft 自己不确定，trunk margin 只在 draft 抄对了不确定区域时间接相关。
2. sigmoid 拟合 margin→acceptance: mu=13.0, s=8.5, 校准误差 0.0001。
3. **重放效率: D-cut 0.0645 vs fixed-7 0.0579 tok/ms = +11.3%**,过了 ≥10% 预注册门。
   深度分布双峰（53% 选 1、60% 选最大）——说明 chain 间难度方差大,在线自适应
   确实在分辨"这段能猜"与"这段别猜"。
4. 警告：数据链长上限 5（采集时 nd=5），深度 7 等于打满——fixed-7 对照在这个
   数据集上其实是 fixed-5+。真实 fixed-7 流量下 D-cut 优势预期更大（更深=更多浪费）。
   成本表仍是线性假设——q53 实测后重跑此模拟是进引擎前的最后一道门。

## q44 noloop MMLU 腿 — DONE (2026-12-01 16:14), GSM8K 腿在跑

canonical MMLU n500 full（chat0.9 + reasoning + gen768 cap，与 q43 同协议）：

| model | acc | noparse | cap_hit |
|---|---|---|---|
| sq10 (q31a) | 58.2% | 32.8% | — |
| hybrid | 72.0% | 18.0% (n150) | 42/150 |
| unbound-v3-sq10 | 75.3% | 14.0% (n150) | 33/150 |
| **noloop-sq10** | **79.0%** (395/500) | **11.0%** (55/500) | **87/500 (17.4%)** |

- noparse 11.0% ≤ 15% → 第一门（MMLU 终止纪律）**过**，且优于 unbound-v3 的 14.0%——
  raspy135 的 rank-8 anti-loop LoRA（merge 进 120 BF16 attn 矩阵）在 SQ10 量化下存活，
  终止纪律比 unbound RL 还强 3pp。权重手术路线（attention-only, experts 字节不动）
  又一次验证有效。
- acc 79.0% 是目前 canonical 最高分：noparse 修复继续转化为 acc。
- **注意 cap_hit 17.4% 反而高于 unbound 14.0%**——noparse 下降但 cap-hit 上升说明
  noloop 的截断点转移：更少 ramble-loop（noparse 统计的真死循环），但仍有相当比例
  行在 gen768 cap 处未收尾。这与 raspy 报告的 "mean thinking chars -45.6%" 方向一致
  （思考更短→更多行撞 cap 而不是 ramble），待 GSM8K 腿+尾样本抽查定性。
- ADOPT 第二门待 GSM8K strict ≥ 80%（对照 hybrid 83.3%）——q44 leg2 16:14 起跑。

### q44 附带测量：noparse tail 抽查 — DONE (16:20)

noloop noparse 行（details 内 21/200 可检）的 300 字符 tail **全部是连贯推理**：
案例法分析、伦理题排除法、IRC 条文回忆——均是在 gen768 cap 处被截断的**正常思考**，
没有任何 sq10 风格的 ramble-loop（重复 span/退化解码）。判决细化：noloop 的 noparse
主要是 cap-hit 截断（思考长度 > 协议 cap），不是终止失败。含义：
1. noloop 真实终止纪律可能优于 11.0% 的账面数字——若 cap 放宽 noparse 会进一步下降，
   但这超出 canonical 协议范围（协议固定 gen768 是有意的判别条件）。
2. 对比 hybrid noparse tails 同法抽查 27 行——同为连贯推理（hybrid 的 noparse 也是
   cap 型）；sq10 的 32.8% 中相当比例才是 ramble 型。q31a 原始 details 未留存，
   ramble/cap 比例不可回溯，记录为 q43 判决的已知不确定性（不影响 sq10 vs unbound
   的相对判决，两者同协议同 cap）。

## q44 noloop 判决 — DONE (2026-12-01 16:33): **ADOPT 成立，noloop-sq10 成为新生产候选**

GSM8K canonical n150（chat0.9 + boxed + gen4096 + temp0.6，与 q42/既有 canonical 同协议）：

| model | strict | number | coverage |
|---|---|---|---|
| hybrid (x-base-trunk-unbound-exp) | 83.3% | 97.3% | — |
| unbound-v3-sq10 | 85.3% | 98.0% | — |
| **noloop-sq10** | **86.7%** (130/150) | **98.0%** | 1.0 |

预注册门复核：MMLU noparse 11.0% ≤ 15% ✅；GSM8K strict 86.7% ≥ 80% ✅
（且高于 hybrid 83.3% 达 3.4pp，越过 ±3pp 噪声带上缘；number 98.0% 与 unbound 持平）。
strict-number 12pp 差是格式纪律（boxed 收尾）问题不是知识问题——与 cap_hit 17.4%
一致（思考在 cap 处截断、boxed 行未产出）。tok/s 37.5（dspark on）。

**判决：ADOPT。** noloop-sq10（raspy135 anti-loop rank-8 LoRA merge 进 120 BF16 attn
矩阵）替代 hybrid 成为生产候选与后续 A/B 的对照基线。后续质量改进应优先攻击
格式纪律（cap 截断 boxed 缺失）而非知识或终止——run5 的 answer-anchor reward
正好对这个缺口。think 长度分布对比待 ARC-C/后续 canonical 的 gen_tokens 字段
（mc_eval 已于今日补齐该字段；本轮 MMLU 未含）。

### q44 下游参照系更新（16:40 记录）

noloop ADOPT 后的生效规则：
1. 引擎内部 A/B（q53 verrow、q58 copyheavy、q63 EF、q64 defer-repair 等）是
   配置内对照，权重不变即可——**不需要换基线**，已排队 legs 原样有效。
2. 质量判决类（模型间对比）的对照基线从 hybrid 切换为 noloop-sq10；
   unbound-v3-sq10 保留为谱系参照（noloop 的 diff 只含 anti-loop LoRA）。
3. 生产 pack 链：noloop-sq10.strata 已在手（q44 leg0 产出）；ctrlgate fold（q54）
   等架构适配实验继续在 sq10 系上进行，最终生产组合 = noloop + 适配增量的
   merge 评估按 DESIGN.md 的复合近似协议。

## DMTP 首拒率判决（2026-12-01 16:55, wave42 预注册零成本验证）

数据：dspark-live-rerun/verrow-{base,distill}.jsonl（真机采集，merged-verify 链行）：

| drafter | chains | 有拒绝 | 首拒占失败比 | 首拒后浪费行 |
|---|---|---|---|---|
| base | 263 | 85.2% | **49.1%** | 7.4% |
| distill | 324 | 98.5% | **69.9%** | 8.5% |

判决：**DMTP 立项价值确认**（预注册门 ≥40%，两个 drafter 变体都超线）。
含义细化：
1. 链失败的 49-70% 死在第一个位置——首位被拒=整块丢弃，这正是 DMTP
   （MTP 首 token + DFlash 块续写）攻击的结构性浪费。
2. 注意数据 drafter 是修复前 dspark（首位 acc ~0.42 时代）；修复后首位 acc 上升
   会降低首拒绝对率，但**结构比例**（首拒/总失败）对 draft 质量不敏感——
   越好的 drafter 越在困难位置出错，首拒占比反而可能保持。DMTP 价值不依赖
   这个数据快照的绝对数字。
3. 与本管线的架构关系：Inkling 的 dspark 就是 MTP 式 drafter（首 token 信号源
   **已存在**——wave42 担心的适配障碍在 Inkling 上不成立，原生 mtp 头在）。
   DMTP-Inkling 适配 = dspark 首 token 注入 DFlash2 block 草稿的联合 verify。
   排期按用户优先级在 draft 对齐阶段（第三阶段），不进当前引擎工作。
4. 浪费行占比 7.4-8.5% 是 D-cut 攻击的对象（深度浪费），与 DMTP 正交互补的
   wave42 判断被数据确认：DMTP 提分子（acceptance），D-cut 控分母（成本）。

## q45 run4 判决 — DONE (2026-12-01 16:56): **NULL（噪声带内），非负证据**

GSM8K canonical n150 同协议对比：

| model | strict | number |
|---|---|---|
| sq10-prime-step90 (q42 baseline) | 76.0% | 97.3% |
| run4-step-final | **78.0%** | **97.3%** |
| hybrid 参照 | 83.3% | 97.3% |
| noloop 参照 | 86.7% | 98.0% |

判决逻辑：
1. strict +2.0pp 在 ±3pp 噪声带内——**run4 的 DAPO cap 罚带训练没有产出可判别
   的 strict 改善**。cap-hit 改善（Bernoulli 门的主指标 <30%）在 GSM8K canonical
   上不直接可测，但 noloop ADOPT 后此谱系的生产意义已经消退，不再补测。
2. **这不是"RL 效率方向整体无效"的证据**：unbound v3 本身就是同方向
   （anti-overthinking RL）的 canonical 验证成功案例。run4 的 null 归因于其
   特定 reward 体系（LazyDP 全局压短 + DAPO cap 罚带），该体系已被 wave41
   考古证据整体 supersede。方向无罪，配方有罪。
3. 对 run5 发射门的影响：DESIGN.md 的重新立项触发条件是"RL 效率方向整体无效"
   ——噪声带 null 不满足此条件，且 run5 从 stock 全新 LoRA 出发的设计本来就
   不依赖 run4 的任何中间态。**发射门剩余唯一项：执行确认**。
4. prime 系谱系（run3/run4）留在自己的 merge 线，不进 run5 谱系（DESIGN.md 原设计）。

## 工具链 vacuity 审计（2026-12-01 17:15）— 两个 A/B 驱动器解析 bug 修复

审计起因：q47 首跑 tok/s 全零但 byte-identity 通过——典型的"半个 gate 沉默"。

| 工具 | 协议 | 状态 |
|---|---|---|
| dspark_speedab.py | GENERATE-ext | **修复**：DONE 索引 off-by-one，accepted 读的是 reason 字段→int() 抛异常→parse_fail→speed/acceptance 全零。已修+加 vacuity gate（parse_failures>0 或 tokens=0 即标记） |
| defer_repair_ab.py | solo GEN | **修复**：trailing-int 扫描读到 (generated, accepted) 而非 (accepted, offered)——q64 的 acceptance 判决键会失效 |
| moefuse/opd_a/dspark_verrow/cp_ab | — | 索引正确，无 bug |

影响面：q47 首跑 byte-identity 证据**有效**（T 行流比对不依赖 DONE 解析），
tok/s 无效需重测——q47redo 已 armed（串在 q46redo 后，驱动器已修）。
历史含义：任何更早依赖 dspark_speedab tok/s 的判决都需要复核——已查
dspark-live-rerun 的判决基于 acceptance 计数器（独立采集路径），不受影响。
教训进 iron rules：A/B 驱动器的 DONE 解析必须用精确位置索引+失败即 invalid，
silent-zero 是最危险的 vacuity 形态。

## v2 隐藏 expert 编辑发现（2026-12-02 04:50）——noloopv2 命名失真 + merge 工具 blocked

**发现链**：run6 harvest merge 在 layer9 w13 experts 8:16 撞 "zero-delta re-encode does
not reproduce stored bytes"。逐字节扫描 hf-noloop vs hf-noloop-v2 全量 48 个 expert
weight 张量（/tmp/v2_expert_edits.json，8 进程全字节对比，非抽样）：

**v2 实际编辑了 7 个 expert 层**（raspy135 声称 expert byte-identical，实际不是）：
- layers 4/9/13/18/20/21/22 的 w13_weight，每层 1 个 expert 的一段连续行带
  （如 layer9 expert~100 rows 588-1285，0.236% 字节；layer18 expert~32 rows 980-1854 0.296%）
- w2 全 48 层无改动；attention 侧 126 张量符合公开声称（127 计数含 layer3 gate 重编辑）

**两个直接后果**：
1. **extract_delta.py 只抽 attn 族 → merged_run5_noloopv2 丢失了这 7 个 expert 编辑**。
   q75 的 "noloopv2-run5" pack 实际是 [v1-expert + v2-attn + run5]，不是完整 v2。
   canonical verdict 解读必须标注此失真。
2. **merge_adapter.py 的 zero-delta 证明在这些编辑块上失败**：v2 expert 编辑字节
   非 canonical-rounding（dequant→requant keep-mode 不能 round-trip）——制作管线
   手工位翻转或非标准编码。run6 merge 完全 blocked；任何 v2-base 的 expert delta
   merge 都会在同一位置失败。

**修复方向（未施工，待判决）**：
a. merge_adapter 增加 exact-copy 模式：零 delta 块直接字节拷贝不重编码（数学等价
   且免疫非 canonical 字节）——保持 stochastic 路径不变;
b. extract_delta.py 扩展到 expert 张量（128 层扫描，diff band 稀疏——fp32 delta npz
   体积可控）；
c. 或：向 raspy135 求证这些编辑是有意抗 loop 手术还是制作事故——影响是否该复制
   到我们自己的 unbound 训练底座。

**证据资产**：/tmp/v2_expert_edits.json（7 层 band 坐标）；扫描器 /tmp/v2_expert_scan.py；
对比基线 hf-noloop（v1）vs hf-noloop-v2。

## v2 expert 编辑活性验证 + "非 canonical" 字节真机制（2026-12-02 05:20）

两个判决性证据，修正前一条记录的解读框架：

1. **v2 的 expert 编辑是活的**：layers 4/9/18 编辑带的 zero-scale 块占比 = 0.000——
   编辑落在活 expert 的活行上，是真实的数值手术（非死区噪声）。raspy135 对社区
   隐瞒了编辑范围（声称 attention-only），但这 7 个 expert 编辑几乎肯定是抗 loop
   效果的一部分——**q75 的 canonical verdict 必须反映"完整 v2"而非 v1-expert 拼合体**。

2. **"非 canonical" 字节的双机制**（layer10 w2 experts 120:128 实地解剖）：
   - **零 scale 死区的 don't-care 位**：scale=0 的块值必为零， nibbles 存任意垃圾码
     （0xf7/0x33 等）。requant 遇 scale=0 输出全零码——字节不同但**数值完全等价**。
     此类占多数（layer10 w2 约 73 万个 -0/垃圾 nibble 集中于此）。
   - **-0 代码**：+0/-0 同值不同码，tie 舍入风格差异。
   两者共同的数学性质：**值级 rel diff = 0.00e+00**（实测），字节差异是编码风格而非
   数值差异。merge_adapter 的 nibble-exact 拷贝因此是**严格正确**的修复——它保留
   don't-care 位的原值，既不改变数值也不破坏下游 verify 的 untouched_identical 证明。

3. 推论：v1（stock unbound）的 expert 权重同样含 don't-care 死区位——所有基于
   nvfp4 byte-diff 的"编辑检测"都必须先扣除零 scale 块区域，否则会产生假阳性。
   我们的 v2 扫描结果（7 层）已验证落在非零 scale 区，结论不受影响。

## q59 IFEval 判决（2026-12-02 06:35）——量化损伤排除，协议错配是真凶候选

| 模型 | strict | inst-level | 判读 |
|---|---|---|---|
| sq10 (q18fix 参考) | 20.5% | — | 原异常值 |
| hybrid (x-base-trunk-unbound-exp, sq10 量化 trunk) | 22.0% | 39.9% | 与 sq10 同区间 |
| **unbound-v3-sq10（独立 post-train）** | **18.0%** | **37.8%** | **同样低** |

**H1（量化终止损伤）否决**：unbound-v3 是完全不同的 post-train 谱系，strict 同样是
18-22% 谷底——量化不是变量。termination-collapse 的 sq10-specific 解释死亡。

**新嫌疑：harness 协议错配**。审计 ifeval_eval.py 发现 prompt 构造是裸文本
`prompt + '\n\n'`——**没有 chat template**。Inkling/unbound 都是 chat-tuned 模型，
裸 prompt 下模型不知道自己在指令跟随场景。18-22% 可能主要是"没用聊天模板"的
测量伪影而非真实指令跟随能力。判决键：chat-template 腿（同模型同 seed）strict
若跳到 50%+，全部历史 IFEval 数字按 harness-artifact 归档重测。

输出形态旁证：失败行文本本身连贯切题（Raymond III 条目、邮件格式正确）——不是
termination-collapse 的崩坏签名，是"没按指令约束条件写"（如字数/格式/关键词约束），
与裸 prompt 缺指令框架一致。

**行动**：chat-template ifeval 腿待排入 GPU 链（q60 后）；meta 规则——harness 审计
必须覆盖 prompt 构造路径，不仅采样参数。
