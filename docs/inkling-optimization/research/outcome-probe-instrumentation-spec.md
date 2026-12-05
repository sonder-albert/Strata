# Outcome-probe 引擎埋点设计规格(pre-implementation, 2026-12-05)

目标实验(HeadStart/LOON mechanism-read 钦定的 cheapest gate):回放 draft-verify trace,pass3 各层 sweep 拟合 rank-256 probe,测 joint coverage@K=8,判决线 ≥70% GO / <50% 放弃。

## 现有 trace 的缺口(2026-12-05 核查)

| 需要的信号 | 现状 | 缺口 |
|---|---|---|
| verify 行 accept/reject 标注 | verrow 有(ok 字段) | 无 |
| verifier logits top1/top2 | cand 路径有(top1v/top2v,NO_AMAX 采集腿已入队 prio 56) | 只有 top2,probe 需要 top-8 池 |
| **drafter top-8 候选概率 q_i(v)** | **完全没有** | 核心缺口:drafter 每位置的 top-8 候选+概率从未落盘 |
| tap 层 hidden states(pass3 中段候选层) | taps 只收 4 个蒸馏层(draft 训练用) | probe 扫描需要 pass3 各层,层集合不同 |
| joint (pos,token) 对的 correction 标注 | 可离线推导(verify row 的 chosen vs draft) | 无 |

## 埋点方案(env-gated,默认 OFF)

### INK_DRAFT_TOP8_DUMP=<file>

在 dspark_draft_block8 完成后(runner.h:4471-4473 margins memcpy 的同一消费点),每 draft 行落盘:
```json
{"step":N,"slot":S,"apos":P,"i":I,"top8_ids":[...],"top8_probs":[...],"draft_tok":T,"fired":1}
```
- top8_ids/probs 来自 drafter chain head 每步的 logits softmax(数值已在 GPU,host 拷贝 8×4B×2 微不足道)
- 与 verrow 行可按 (slot,pos,i) join——与 fg_probe_run.py 同款 join 键,注意 P1-1 教训:必须加 plen 键防跨请求污染
- 成本:只在采集时开,IO 量约 verrow 的 1.5 倍,可接受

### INK_TAP_SWEEP=pass3(或显式层列表)

扩展现有 taps 采集:dspark taps 只服务 4 个蒸馏层,probe 扫描需要 pass3 全部 12 层候选。
**不需要新机制**——taps buffer 已存在 per-visit 结构,env 控制 visit 集合扩展即可。内存成本:12 层×4 taps×2304 fp16×行数,比现有 4 层版 ×3——采集腿专用,生产不开。

## 离线分析管线(零引擎改动部分)

1. `tools/outcome_probe_replay.py`(待写):读 verrow+top8 dump,重建每 cycle 的 outcome 标注(首拒绝位置、correction token、是否全收)
2. probe 拟合:rank-256 bilinear scorer s_i(v)=⟨UVh,E(v)⟩/√d,500-1000 AdamW steps——CPU 可跑,5M 参数级
3. sweep:pass3 物理层 23/17/11/5 各试一次(global 层优先,表示最分化)
4. 判决输出:joint coverage@K=8 per tap layer,与论文 79.9% 对比

## 排期与依赖

- 埋点实施:~2-3h 引擎工作,**不能与 T4-P0(Tesla,runner.h)同时进行**——串行排在其后
- 采集腿:埋点后入队,复用 dcut_longctx_collect harness(parallel 4),~30min GPU
- 前置:prio 56 margin 采集腿先落地(top1v/top2v 是 acceptance 特征 c_i 的一部分)
- 预注册判决线(照 headstart-loon-mechread):coverage@8 ≥70% GO packed-draft 设计;<50% 全线放弃;50-70% GRAY 加采 domain 内数据再判

## 不做清单

- 不做 whole-cycle CUDA graph 捕获(Metal 无对应物)
- 不做 green-context SM 分区(Metal 无)
- probe 不进生产路径——纯研究器械,判决 GO 之后才谈 engine 集成
