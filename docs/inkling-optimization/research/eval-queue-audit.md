# eval 队列 28 腿全量审计 — vacuous/陈旧/死腿排查

日期: 2026-12-04 · 只读审计,未改任何文件、未动队列。决策归 leader。
审计方法: 队列腿 × harness argparse 核对、env 变量在 engine/src/inkling2 与 engine/metal 源码中 grep 核实、已有 canonical 产出核对(/tmp/*.json + eval-results/ + eval_orch_state.json 52 腿记录)、PIPELINE-STATE.md 已关闭方向对照。

---

## 按优先级的 DROP/FIX 清单(先读这段)

| 优先级 | 腿 | 动作 | 一句话理由 |
|---|---|---|---|
| **DROP-1** | vsl-speedab (18) | **DROP** | vsl 方向已死亡封存(PIPELINE-STATE q52redo2 REJECT:byte divergence 8/8、speedup 仅 1.035 vs 预测 15-25%)——死腿,白烧 GPU |
| **DROP-2** | vsl-kld-gate (19) | **DROP** | 同上,方向死亡后 KLD 门失去意义 |
| **DROP-3** | vsl-multilingual-v2 (20) | **DROP** | 同上;且三条 vsl 腿打包的 sq10-vsl24k.strata 本身就是"修复后仍 REJECT"的 artifact |
| **FIX-1** | neartie-collect (14) | **FIX** | env `INK_DRAFT_LEN=4` 在引擎源码中不存在(已双重核实,dcut-implementation.md 明确"INK_DRAFT_LEN 确认不存在")——深度强制静默失效,应按 dcut costscan 的核实结论改用 `INK_SPEC_ND=4`(ink_serve.h:2245),否则收集的是默认深度的 verrow,与 neartie 分析设计不符 |
| **FIX-2** | ifeval-hybrid (4) + mmlu-hybrid (5) | **FIX** | 两腿 INK_TRAJ_LOG 指向同一文件 `/tmp/traj_hybrid-plain_4723.jsonl`,且引擎是 **append 模式**(ink_serve.h:920 ios::app)——该文件已存在 1.1MB 旧数据,两腿轨迹会混入陈旧+跨 bench 污染,下游 harvest 不可归因。修:每腿独立文件名(如 `_ifeval`/`_mmlu` 后缀) |
| **DROP-4(建议)** | mainstream-{humaneval,math500,mmlu}-run10-step12 (24/25/26) | **DROP 或降级 hold** | verdict_run10_base.py 的裁决输入只有 gsm8k+loopstress+ifeval——这三腿对 run11 base 判决零贡献;step12 未过门后其canonical 记录价值仅存归档。math500 n500 单腿估 3-4h GPU,是队列里最贵的低价值腿。若 leader 要完整 mainstream 档案再保留 |
| **DROP-5** | efprof-encode-probe (27) | **DROP** | eval_orch_state.json 显示 `efprof-encode-reprobe` 与 `efprof-gsm8k-probe` 均 verdict=ok coverage=1.0 已完成,/tmp/efprof_reprobe.json(22.2K)实物在——纯重复 |

预计节省:vsl 三腿 ~2-3h + mainstream 三腿 ~6-8h + efprof ~0.5h ≈ **9-11 GPU 小时**,可把 run11 点火前的验收窗口显著提前。

---

## 逐腿 verdict(队列顺序)

| # | 腿 | verdict | 依据 |
|---|---|---|---|
| 0 | noloopv2-ifeval | KEEP(在跑,按要求未审) | — |
| 1 | gsm8k-mma-on | **KEEP** | INK_MOE_MMA 核实存在于 ink_metal_runner.h:3219;speed-mma-ab 0.84× adopt=false 已决但 SKILL.md 明确"correctness gate(gsm8k ±1.3pp)still queued"——此腿正是该质量门,非 vacuous。输出不存在,脚本/参数核对通过 |
| 2 | timeline-probe | **KEEP** | INK_TIMELINE 核实(metal runner);T4 single-sync 设计的前置量化证据,~3-5min 便宜;输出不存在 |
| 3 | ifeval-base-gen4096 | **KEEP(用户质疑不成立,但需 leader 知悉理由)** | /tmp/ifeval_canon_base.json 是 **gen 1280** 协议(strict 0.2625),而 run11 验收腿全部 gen 4096——没有 gen4096 的 base,B1(+8pp)无法同协议对照。且 gen4096 测量的是"终止预算放大后 cap-out 病理变化多少",是 ifeval-attribution 的直接后续。INK_TRAJ_LOG 顺带收割 |
| 4 | ifeval-hybrid | KEEP+FIX-2 | 目的活(hybrid canonical ifeval 缺失);traj 文件互踩见 FIX-2 |
| 5 | mmlu-hybrid | KEEP+FIX-2 | 同上;mc_eval argparse 核对通过 |
| 6 | gsm8k-hybrid-canonical | **KEEP** | hybrid 系 canonical gsm8k 缺失;x-base-trunk-unbound-exp-sq10repack.strata 实物在 |
| 7 | gsm8k-dcut-off-speedab | **KEEP** | 12-03 两腿 BrokenPipe 失败无产出(orch log 实证),.done 仅为队列消费记录——非重复,是未完成的 retry;INK_SPEC_DCUT env 核实(ink_serve.h:1837);costscan 判决门依赖 |
| 8 | gsm8k-dcut-on-speedab | **KEEP** | 同上 |
| 9 | fg-probe-full | **KEEP** | fg_probe_run.py argparse 全部核对(--nd1/--n-math/--n-mix/--gen/--parallel 存在);Floodgates gate 探针,管线关键路径 |
| 10 | fg-probe-nd1 | **KEEP** | 同上 |
| 11 | dcut-longctx-collect | **KEEP** | 输出缺失说明未完成;harness argparse 核对通过;D-cut 长上下文成本数据是判决门输入 |
| 12 | loopstress-base33 | **KEEP** | /tmp 与 eval-results 均无 sq10 base 的 loopstress 存档(现存全是 run7-10/noloop/sf4 各派生),base 参照系缺失是真空白 |
| 13 | mmlu-ctrlgate | **KEEP** | ctrlgate_bias.safetensors 实物在、INK_CTRLGATE_BIAS env 核实(runner);mmlu-ctrlgate 是 ctrlgate 发布证据链 leg0(PIPELINE-STATE:1113),从未跑过 canonical n500(/tmp/mmlu_ctrlgate_leg_done 只是标记不是数据) |
| 14 | neartie-collect | **FIX-1** | INK_VERROW_DUMP/STRATA_INK_NO_AMAX 核实有效;但 INK_DRAFT_LEN 死 env——见 FIX-1 |
| 15 | traj-gsm8k-harvest | **KEEP** | INK_TAPDUMP 核实(ink_metal_runner.h:1950);traj/tapdump 文件名 per-leg 唯一,无碰撞;seed 1337 与 canonical seed 42 错开,harvest 设计正确 |
| 16 | traj-math500-harvest | **KEEP(附注)** | MATH500_MODEL 不是 math500_eval 的环境变量(正确名 MATH_MODEL)——**但默认值恰好就是 sq10.strata,行为巧合正确**,建议顺手修名防止未来改模型时静默错跑。timecap 参数核实存在 |
| 17 | bf16ctrl-speedab | **KEEP-WITH-CAVEAT** | BF16X 修复后 byte-identity 已证(01:35 推送),但"40.5MB/token DRAM 收益的端到端速度证据"仍欠(q46redo2 项)——此腿正是该笔欠账。**注意**:sq10-bf16ctrl.strata 文件时间戳 Dec 2 01:13 早于修复推送 01:35,无法从静态证据确认它是修复后重打包的 pack;若 leader 不确定,先花 2 分钟用修复后工具重打包再跑,否则可能复测旧腐败 pack(那会再次产出误导性发散) |
| 18 | vsl-speedab | **DROP-1** | 方向死亡封存 |
| 19 | vsl-kld-gate | **DROP-2** | 方向死亡封存 |
| 20 | vsl-multilingual-v2 | **DROP-3** | 方向死亡封存;v1 缺陷版已人工清理,但整个方向没了, v2 也失去意义 |
| 21 | niah-base33 | **KEEP** | sq10 base 的 niah 完全缺失(只有 niah-sf4 且 coverage 0);niah_eval argparse 核对通过 |
| 22 | niah-pf1 | **KEEP** | INK_PREFILL_PASSES env 核实(runner);**注意区分:死的是 decode pass 缩减(四次独立确认),prefill pass-skip 是 GLM-5.4/DeepSeek 移植线的开放方向**,此腿正是其质量门 |
| 23 | niah-pf2 | **KEEP** | 同上 |
| 24 | mainstream-humaneval-step12 | DROP-4 建议 | 见 DROP-4 |
| 25 | mainstream-math500-step12 | DROP-4 建议 | 同上,且单腿最贵 |
| 26 | mainstream-mmlu-step12 | DROP-4 建议 | 同上 |
| 27 | efprof-encode-probe | **DROP-5** | 重复腿,evidence 已完整 |

---

## 系统性发现(超出单腿)

1. **`.done` 后缀语义陷阱**:eval_dropdir 的 `*.json.done` 只是"编排器消费过"不是"跑成功"——dcut 两腿 BrokenPipe 失败也有 .done。leader 决策腿状态时要看 eval_orch_state.json 的 verdict 字段,不是 .done 文件存在性。
2. **env 名核实已是既有纪律但仍有漏网**:INK_DRAFT_LEN 这个死 env 恰恰出现在 dcut-implementation.md 已经明文记录"确认不存在"之后——说明 neartie 腿是在核实结论之前入队的,入队后没人回扫。**建议:队列注入时统一跑一遍 env-name linter( grep engine src),10 行脚本可防整类事故**。
3. **INK_TRAJ_LOG append 语义 + 共享文件名 = 跨腿污染**:这类互踩不产生错误,只产生沉默的坏数据——与 SCORE cand-path 教训同构("沉默的垃圾行才是主伤害")。建议 harness 层约定:traj 文件名必须含 leg name。
4. **队列里有 3 条腿(18-20)服务的方向 48 小时前已被本仓库自己的判决关闭**——关闭方向时同步清队列的流程缺失是根因,比单腿缺陷更值得修。

## 未决项(需 leader 信息,不影响上述判决)

- bf16ctrl pack 是否为修复后重打包(时间戳疑点,leg 17):leader 若记得重打包过则直接 KEEP,否则先重打包。
- mainstream-step12 三腿(24-26):若 run10 step12 预期还会作为候选对比对象长期存在(而非被 step16 取代后即弃),保留的归档价值上升——这取决于 step16 验收结果,DROP 建议可在 verdict 落地后再执行。
