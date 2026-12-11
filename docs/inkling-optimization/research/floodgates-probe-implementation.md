# Floodgates mask-row 探针实现说明(INK_FG_PROBE)

日期: 2026-12-04。实现方: Cicero。设计文档: `docs/inkling-optimization/research/floodgates-maskrow-probe-design.md`(本实现忠实于它,一处偏差见 §5)。未 commit、未 push;GPU 全程未占用(GPU 被 run10 eval 占用,全部验证走 mock)。

## 1. engine 改动(ink_serve.h,3 处)

**compose 侧**(`compose_verify_rows`): 链行全部入批后、prefill riders 之前,每 drafted slot 追加 `INK_FG_PROBE_ROWS`(默认 2,钳 1-4)行:`batch.push(s, chain_end + k, fg_probe_tok, true)`。位置沿链尾延续(cur_pos+nd+1、+2),镜像 Floodgates mask-slot 几何;token 默认 `13`(newline,上下文无关固定值,`INK_FG_PROBE_TOK` 可换)。probe 行计入 `mv_row_count`(forward 行数/缓冲 sizing 正确),逐 slot 起始行号记录于 `fg_probe_base[]`(batch 绝对行号)。

**consume 侧**(`execute_verify_rows`): prefill consume 后、链验收循环前,dump probe 行到 verrow JSONL:`{probe:1, slot, row, pos, k, anchor_pos, nd, mask_tok, argmax, plen, ctxlen}`。argmax 提取按 forward 路径分流:amax→`amax_ids[lr]`;cand→`cand.idx[lr*STRIDE]`(即 verified greedy token 本身);full-logits→host argmax(仅 dump 用)。**probe 行永不作为 token consume、不参与验收、不影响任何状态**。

**bitwise 论证**: (1) probe 行位置 ≥ chain_end+1 > 任何 accepted 位,部分接受时 rollback 天然覆盖;(2) 全链接受时 probe 位被后续 decode/verify 的真实 token 覆写——与 verify 行无 rollback 时的既有语义同款;(3) probe 行不与任何链行竞争(追加在尾部,位置在链外),batch 内 attention 的读语义与既有 verify 行一致。mock 回归验证流 identity(见 §3)。

**verrow schema 修补(顺带)**: 链行(cand 与非 cand 两个变体)与 probe 行均增加 `plen`(prompt_len)与 `ctxlen`(cur_pos+i)字段——refdistance 审计发现的缺口,长上下文审计由此可分离 prompt 长度与生成位置。

## 2. mock backend 修复(ink_prefix_mock.cpp)——必要的正确性前置

实现暴露了一个 mock 与真实后端的语义鸿沟: mock 的 `require(position[s] == p)` 假设 position 单调前进,而真实后端(Metal/CPU)的 ring 语义允许**覆写**(投机行写过的位置被后续真实 token 重写,这不是错误)。probe 行使该差异从潜伏变致命(SIGABRT)。修复: 两处 forward 循环改为 `require(p <= position[s])` + 后退覆写时截断重算 recurrent(与 `rollback_slot` 同模型);`p > position[s]`(流空洞)仍是错误。这不是放宽测试而是让 mock 忠实于生产语义——verify 行覆写在 probe 之前就存在,只是旧流量从未触发。

## 3. 测试证据

- **mock 回归**: `test_shared_prefix.py` **82/82 PASS**(新增前 79/79;基线声称 27/27 指的是早期子集,当前全集即 79)。连续两轮全绿(无 flake)。
- **新增 ProbeMask 类 3 个测试**:
  1. `test_probe_on_off_emit_identical_tokens` — probe ON/OFF 流 identity + counters 正性。**注意**: draft 计数不纳入 identity 断言——mock 的 recurrent 哈希模型把 probe token 当普通输入 ingest(batch 内可见性),探针入批后 draft 链合法地分叉但自洽;真实后端 drafter 从不读 peer 行,生产契约就是流 identity。此点已写入测试注释。
  2. `test_probe_rows_are_dumped_not_consumed` — probe 行存在、几何正确(pos=anchor+nd+k)、schema 字段齐全(argmax/plen/ctxlen)、chain 行同样带 plen/ctxlen。
  3. `test_probe_off_emits_no_probe_lines` — 默认关闭无 probe 输出。
- **端到端手工验证**(mock): probe ON 时 verrow 出现 4 probe 行/10 chain 行/1 vf 块,probe 几何与 schema 全对,token identity 12/12,OFF 运行零 probe 行。
- **analyzer 自测**: `fg_probe_run.analyze()` 合成数据自测通过(h1=1.0/h2=0.0 正确识别命中/未命中,verdict 映射正确)。
- **GPU smoke 未做**: GPU 被 run10-format-step16 eval 占用(strata-inkling 进程在跑);按纪律不排队抢占。mac build 已 ninja 通过(含 probe 代码),GPU 冒烟留给 dropfile 腿本身——fg-probe 腿第一条即是真实冒烟。

## 4. dropfiles(已写入 /tmp/eval_dropdir/hold/,未入队)

- **37-fg-probe.json**: 两条腿。`fg-probe-full` 100 请求(50 gsm8k 数学 + 50 代码/散文混合),greedy、parallel 4、gen 256、ctx 4096,witness `[fg-probe] N/100 DONE`,verdict 由 frozen 门映射:h1<0.36 CLOSED / 0.36-0.60 GRAY / ≥0.60 ACTIVE;`fg-probe-nd1` 为 nd=1 降本变体(leader 定夺先跑哪条)。verdict 文件 `/tmp/fg_probe_full.json` 含 h1/h2、dspark_pos1 参照、matched/unmatched 计数。
- **38-dcut-longctx-collect.json**: NIAH 风格长上下文 verrow 采集(lengths 1024/1536/2048 × depths 0.3/0.7,6 cases,gen 256),产出 `/tmp/dcut_longctx.json` 含按 pos 桶的 i=0 接受率 + 深度曲线 + DECAY-CONFIRMED/NO-DECAY verdict,直接回答 r*=2 是否在 pos>540 窗口外成立。GPU 估计 <30min。

## 5. 与设计文档的偏差(一处,已论证)

设计文档建议"探针行追加在链尾部"(per-slot 链内)。实现改为**全部链行之后、prefill riders 之前的 batch 尾部**——链行逐 slot 连续布局(chain consume 的 `row_off` 索引)不被打断,probe 索引用独立的 `fg_probe_base[]` 绝对行号。语义等价(probe 位置本来就相对各自 slot 的链尾),实现风险更低。设计文档的 rollback/overwrite 论证原样适用。

## 6. 遗留与纪律

- probe 行消耗 verify 行预算: `mv_row_count` 含 probe 行。**vf witness 的 `rows` 字段在 probe 腿运行期间同样含 probe 行**(rows = mv_row_count - pf_rows,Planck P1-3 指出的口径事实)——语义自洽: ms 与 rows 同向膨胀,marginal cost/row 斜率近似无偏;且 probe 默认 OFF,生产 costfit 采集永远不受污染。此前文档"rows 不含 probe 是刻意口径"的说法作废,以此为准。38 号腿 env 不开 INK_FG_PROBE,无交叉。
- 跑腿期间不要用裸 socket 探 serve_pool(EOF-dirty-detach 教训)。
- 死刑线已在设计文档冻结: h1 判读后不得移动。

## 7. Planck 审查修复(2026-12-04 第二轮,harness-only,engine 未动)

- **P1-1 join 跨请求污染——已修**: join 键升级为 `(slot, pos, plen)`;同键二次命中(同长度 prompt 的跨请求残余碰撞)判为 provenance 不明,**丢弃并计入 `collisions`**,绝不构造匹配。论证(已写入代码注释):单 generation 内每个 chain pos 只到达一次,probe 行 k=1/k=2 位置互异不互撞,故首个 hit 在 provenance 干净时必属本 generation;第二个 hit 只作为歧义信号。残余风险: 同 slot 相邻同 plen 请求的尾 probe 会被丢弃而非误配——方向保守(压 h1 的量被消除,代价是少量证据损失),可接受。
- **P1-2 最小证据量门——已修**: `matched < 200` 强制 INCONCLUSIVE(依据: 100 请求 × gen256 正常应有数千 probe 对;低于 200 意味着 verify/probe 管线几乎没跑,即 vacuous 同族)。小样本不再可能出 ACTIVE/CLOSED。
- **P1-3 rows 口径——已对齐文档**: vf rows 在 probe 腿期间含 probe 行(事实),语义自洽(ms/rows 同向膨胀,斜率近似无偏;probe 默认 OFF 生产不受污染);作废先前"刻意不含"的错误声明。38 号腿 env 不含 INK_FG_PROBE,无交叉。
- **P2 部分**: cov/probe-evidence 对齐以 harness 日志行实现(`[fg-probe] evidence: matched/unmatched/collisions/gate` 与 verdict 同输出),dropfile 已在 ingest 前(note 无法改,ingest 已完成——但腿命令行不变,harness 修复自动生效)。**P2-1 rollback 调用计数断言未做**: 需要 mock backend 计数面 + serve 侧部分接受计数导出,超出 harness-python 范围;留下次 engine 窗口,已在本节记录。P2-2/P2-4 为知情项,按 Planck 建议不动。
- 合成数据自测 5/5 PASS(跨请求异 plen 阻撞 / 同 plen 歧义丢弃 / 干净 join 命中 / 小样本门 / 足量样本出 verdict);py_compile 通过;mock 回归 82/82 PASS 确认 engine 未受影响。
