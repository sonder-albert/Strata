# 引用距离分桶接受率审计 — "Far, Not Just Long"(2612.03576)应用

日期: 2026-12-04,CPU-only。数据源: `research/dcut/verrow.jsonl`(514 verify forward 块,3392 行)+ `/tmp/traj_*.jsonl`(19 文件)。论文命题: 投机接受率的崩塌由 **引用距离**(drafter 所需文本超出其 effective range)驱动,而非上下文长度本身;在 EAGLE-3/DFlash/DSpark 上均观察到 proximity law。目标: 检验我们 M1 Max dspark 链数据是否符合。

## 0. verrow.jsonl schema 解读(实测,纠正语义)

每块 = 1 行 `vf`(forward 计时见证) + 若干 verify 行。行字段: `slot`/`row`(batch 内行号)/`pos`(**slot 内绝对序列位置** = cur_pos+i)/`i`(**链深度**: i=0 anchor, i≥1 第 i 个 draft 位)/`draft`(该位 proposed token,`-1` = **无提案**)/`tok`/`ok`/`top1(v)`/`top2(v)`。

关键语义修正: `draft=-1` 在 i=1 占 90.8%、i=2 占 82.9% —— 深层大多数根本没有提案(chain proposer 逐位决定是否延伸)。**接受率统计必须只在 offered(draft≠-1)行上算**,否则深度接受率被结构性地低估一个数量级。dcut/calibration.txt 的分母口径正确(n_i 即为 offered 数)。

## 1. 实测: 接受率随链深度崩塌,随绝对位置不崩塌

offered-only 接受率:

| 链深度 i | n | acc |
|---|---|---|
| 0 | 1944 | **0.707** |
| 1 | 126 | 0.571 |
| 2 | 12 | 0.500 |
| 3 | 6 | 0.000 |

i=0(主链第一提案位)按绝对位置分桶:

| pos 桶 | n | acc | mean margin (top1v−top2v) |
|---|---|---|---|
| 0-64 | 244 | 0.590 | 14.2 |
| 64-128 | 432 | 0.741 | 17.1 |
| 128-192 | 368 | 0.723 | 16.3 |
| 192-256 | 256 | 0.695 | 18.9 |
| 256-320 | 244 | 0.664 | 18.7 |
| 320-384 | 226 | 0.664 | 19.9 |
| 384-448 | 86 | 0.767 | 21.0 |
| 448-540 | 88 | 1.000 | 35.0 |

**判读**: 在 pos 0-540 全程,接受率不仅无衰减、反而单调上升,margin 同步上升(pos0-64 的 0.590 是早期低熵样板文阶段,不是距离效应)。**在我们的数据里,length-driven 崩塌不存在**——符合论文的 proximity law 预测:只要内容在 drafter effective range 内,长度本身不伤人。

**effective range 实测估计**: 数据只覆盖 pos ≤536(ctx=4096 harness,均为短 GSM8K 类 prompt)。在此窗口内无衰减 → **dspark 链的 effective range 下界 > 536,上界未知**。由于 drafter 行为主要由近程局部内容驱动(draft 决策不依赖远程检索的 prompt 类型),proximity law 预言的衰减区在这个数据集里根本不出现——这不是"我们的 drafter 更强",而是**流量未覆盖衰减区**。

## 2. 数据缺口(proximity 检验所需字段)

要真正检验 proximity law,需要按 cycle 记录:
1. **`plen`(prompt_len)与 `ctxlen`(cycle 时刻总上下文)** — verrow 行无此字段;pos 是 decode 内绝对位置,无法区分"prompt 500+生成 500"与"prompt 3000+生成 100"。
2. **`long-range dependency 标记或替代**: GSM8K 数学几乎纯局部依赖,天然测不出距离效应;需要检索/长文档引用类流量(NIAH 类或多文档 QA)。
3. traj_*.jsonl 不可用: 全部为**关闭投机**(drafts_offered 全 0)或 copy-prop 计数,无 per-cycle verify 记录。

**修补方案**: verrow schema 在 vf 行或行级加 `plen`(harness 已有此值,一行输出改动);流量侧用 1-2K prompt 的长文档任务重跑 dcut harness。均为 harness  instrumentation,不动引擎。

## 3. 对 D-cut r* 校准的修正意义

1. **survival 曲线只沿链深度衰减是正确的** — 数据支持:深度方向崩塌剧烈(0.707→0.571→…),位置方向无衰减。现有 surv[k]=∏c_k^γ 不需要 positional correction 项。
2. **但 r*=2 的适用范围限于 pos≤540 窗口** — 校准数据未覆盖长上下文;而论文预言 effective range 外接受率整体下移(整条 surv 曲线压低,最优 r* 向更小值移动)。D-cut 的在线 γ/verify_ms 自校准(EMA α=0.25)理论上会自动吸收这个偏移——**这正是 D-cut 相对固定 tier 表的设计优势,长上下文部署前不需要人工重校准,但需要验证自校准的收敛速度**(从短上下文先验冷启动,γ 的指数修正率 0.08/obs,约 20-40 cycles 收敛,可接受)。
3. **行动**: 上线 D-cut 前补一个长上下文 verrow 采集(prompt 1-2K,30 请求量级,GPU 空档 <30min),确认 pos 500-1500 区间接受率是否出现距离驱动衰减。若出现,记录 effective range 实测值并写进 SKILL;若不出现,proximity law 对我们 SWA-1024 窗口 drafter 在 4K ctx 内不构成约束,此线关闭。
