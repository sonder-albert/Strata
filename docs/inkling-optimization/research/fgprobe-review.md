# Floodgates 探针(INK_FG_PROBE, commit 077d69943)独立审查

审查人: Planck(独立，未参与实现)。审查时间: 2026-12-04 上午，37/38 号腿已入队(pos 11/13)**但尚未开始执行**——eval_orchestrator.log 09:53:20 入队，当前队首仍在跑 noloopv2/82 系列，`/tmp/fg_probe_full.json` 不存在。本报告有时间价值: 若 P0 成立，应在腿到达队首前拦截。

审查范围: `ink_serve.h` probe 组合/消费逻辑、`ink_prefix_mock.cpp` 位置语义放宽、`test_shared_prefix.py` ProbeMask、`tools/fg_probe_run.py`、`tools/dcut_longctx_collect.py`、37/38 dropfile。

## 结论先行

**无 P0**。bitwise 铁律证明链基本闭合: 行索引错位风险(最高风险点③)不成立——chain 行与 probe 行都是 `want_logits=true` 且构成 want 行的连续前缀(ink_serve.h L2699-2706 链行、L2731-2735 probe 行,prefill riders `want=false` 在其后),want 序数 == batch 行号,amax/cand/full 三条提取路径的 `lr` 索引全部正确。真实后端 KV 覆写语义经逐 case 推演成立(§关键问题a),但有一个**新的 load-bearing 前提**值得明示(P1-4)。harness 侧发现两处会影响 verdict 效力的分析缺陷(P1-1 跨请求 join 污染、P1-2 verdict 无最小证据量门),建议**在腿开始前修 harness**(纯 python,不动 engine,不重排队)或接受其影响范围。

## P1 缺陷(应在腿执行前评估)

### P1-1 harness join 跨请求污染 — verdict 数据含系统性假匹配

`tools/fg_probe_run.py` L130-133: probe 与 chain 行的 join 键只有 `(slot, pos)`。serve 模式下 slot 跨请求复用、pos 每请求归零，单进程跑 100 个请求时，请求 A 末尾未匹配的 probe(EOS/截断导致链永远到不了 probe 位)会向后扫描**撞上后续请求 B 在同一 slot、同一 pos 的 chain 行**——假匹配。A 的 probe argmax(喂 newline 预测下一 token)与 B 的真实 token 几乎无关，匹配率趋近随机基线，系统性压低 h1。污染占比估计 4-8%(每请求末尾若干 unmatched probe 的暴露面),在 h1 落 CLOSED/GRAY 边界(0.36)附近时**可能翻转 verdict**。

证据: L130 `want = (r['slot'], r['pos'])`、L133 `(q['slot'], q['pos']) == want`，无请求边界护栏。schema 已有 `plen` 字段(077d69943 同 wave 加入,probe 行带 `plen`: ink_serve.h L2897),gsm8k prompt 各不相同,`(slot, pos, plen)` 三元组可以几乎无成本消除绝大多数跨请求假匹配。修法一行级。nd1 腿同受影响。

另注: mixed 组里若两条请求 tokenized prompt 长度相同,plen 键不绝对严密；真正严密需 verrow 加请求序号字段(engine 改动)。腿前低成本方案: plen 键 + 报告残留风险。

### P1-2 verdict 无最小证据量门 — 小样本可出 ACTIVE/CLOSED

`fg_probe_run.py` L154-160: h1 只在 `None`(零匹配)时 INCONCLUSIVE,`h1_n` 仅作报告字段不进判定。若 merged verify 因配置/回归几乎不跑(witness 100/100 DONE 只证明请求完成，不证明 probe 产出),10 行匹配、9 行命中即可出 ACTIVE——vacuous-pass 同族缺陷(vsl 审计已立过的门规: witness 必须覆盖判定输入本身)。修法: `h1_n < 200` 时 INCONCLUSIVE(100 请求 x gen256 期望数千 probe 行)。腿前一行级修复。

注: P1-1 与 P1-2 都只动 harness python,不动 engine、不需要重编、不影响排队中的腿命令行(脚本路径不变)。**建议 leader 决策: 腿到队首前修,或接受 CLOSED 方向偏保守、ACTIVE 方向需人工复核 h1_n 的判读纪律。**

### P1-3 vf witness `rows` 口径与注释/实现文档矛盾

ink_serve.h L2848 `rows = mv_row_count - pf_rows`,而 L2737 `mv_row_count += fg_n_probe_rows` 把 probe 行加了进去——probe 腿运行期间 vf 的 rows 含 probe,与 L2840-2846 注释("rows = chain rows only")和 floodgates-probe-implementation.md 末尾("vf witness 的 rows 字段不含[cost witness 保持生产口径,D-cut 校准不被污染]——这是刻意口径")**直接矛盾**。实际影响有限: probe 默认 OFF,生产 costfit 采集不受污染;probe 腿自身产出的 vf 行 ms 与 rows 同向膨胀,marginal cost/row 斜率近似无偏。但"刻意口径"声明与代码不符——要么修代码(rows 再减 `fg_n_probe_rows`),要么修文档。**不阻塞今晚的腿**(h1 不依赖 vf 行);38 号腿 harness env 不开 INK_FG_PROBE(dcut_longctx_collect.py L51-56),无交叉污染。P1 低优先，文档/口径缺陷。

### P1-4 全接受 regime 下覆写正确性首次成为 load-bearing(论证链缺口,非 bug)

bitwise 论证(implementation 文档): "全链接受时 probe 位被后续 decode/verify 的真实 token 覆写——与 verify 行无 rollback 时的既有语义同款"。逐 case 推演成立,**但有一个不对称性文档未提**: 在 probe 之前,全接受 verify pass 从不写 chain_end 之外的位置,任何位置最多被写一次、之后只有回退覆写(rejected 行);probe 行在全接受 pass 里写 chain_end+1..+k,**下一步真实行必然覆写这些位置**——"覆写后注意力读到新值"这一排序前提从部分接受路径的偶发依赖变成每个全接受步的必然依赖。Metal 后端的 batch 内写读排序(KV positional ring,ink_metal_backend.mm rollback_slot L193+ 的 replay 模型)使该前提成立,且 ProbeMask ON/OFF identity 测试在 mock 上通过。但 mock 的放宽恰好**结构上无法检验这个前提**(见 P2-1)——mock 对覆写是位置键控、顺序不敏感。结论: 逻辑闭合、实证缺口。建议: 今晚 fg-probe 腿本身就是第一次真机暴露,腿的 witness 之外应抽 1-2 个请求对比 probe ON/OFF 的 token 流 identity(真机),这是唯一缺的证据。不要求阻塞。

## P2 缺陷(健壮性,不阻塞)

### P2-1 mock 放宽漏检类别: serve 漏调 rollback 不再可检

ink_prefix_mock.cpp L287/L327 `require(p <= position[s])` + L288-292 后退截断重算。此前 `p == position` 严格语义下,serve 若在部分接受后漏调 `rollback_slot`,重喂已占用位置会立即 SIGABRT——可检。放宽后,mock 懒截断**恰好模拟了 rollback 的效果**,漏调 rollback 的 serve bug 在 mock 里完全隐形(而真实 Metal 后端的 ShortConv m_star replay 状态会真的坏)。这是放宽的固有代价,方向正确(probe 行本身不依赖该放宽——probe 永远写未被占用的未来位,真正触发放宽的是既有 verify 覆写语义,mock 注释 L281-286 说得对),但应在测试策略上补位: 建议加"verify 覆写必须经过 rollback_slot"的调用计数断言(mock rollback 计数 vs 部分接受次数)。P2。

仍可抓的类别: 流空洞(`p > position`,L287 保留)、覆写内容与 committed 前缀矛盾(recurrent 重算后 hash 校验仍生效)、跨 slot 串扰(slot 键控独立)。漏掉的类别: 漏调 rollback、以错误 token 覆写 speculative 位(mock 无法区分覆写该不该发生)、batch 内顺序错乱(mock 位置键控天然顺序不敏感)。

### P2-2 行预算口径: probe 行游离于 verify_row_cap 之外

probe 行在链行 push 完成后追加(L2720-2736),cap 的公平分配逻辑(L2657-2666)完全不知道 probe 的存在。cap=16、parallel 4、深链、fg_rows=4 的极端配置下实际行数可超 cap 40%。cand 路径 nrows>64 有拒收保护(ink_metal_backend.mm L823-830,降级 full-row 不腐数据),amax 路径**没有**该守卫(forward_batch_argmax L729-811 无 64 行检查,b_logits 分配上限 `min(max_batch,64)` 行,ink_metal_runner.h L894)——但这是 pre-existing 缺口(cap=0 + EMAK 深链 + parallel 4 无 probe 也能超 64),probe 只是加大暴露。默认配置(cap 16)离 64 很远,研究-only env 默认 OFF。P2 记录，不建议今晚动。

### P2-3 dropfile witness 与判定输入的覆盖缺口(orchestrator 层)

37 号腿 `cov_need 0.9` 统计的是请求完成率(planned_n 100),不覆盖 probe 行产出率——与 P1-2 同族，靠 harness 内修。`cap_min 180` 对 100 请求 x gen256 x parallel 4 的预算合理。命令行参数与 argparse 全部一致(核对: --out/--n-math/--n-mix/--gen/--parallel/--nd1 全对);`GSM8K_MODEL` env 与 harness 默认键一致;38 号腿参数同样一致。dropfile 本身无缺陷。

### P2-4 dcut_longctx_collect 的 needle_ends 死参数 + pos 分桶口径

`analyze(verrow, needle_ends)` 的 needle_ends 全程未用(L100-131)——proximity-law 的"参考距离"实际用绝对 pos 分桶代替,回答不了设计文档里"distance beyond drafter range"的精细问题,只能回答"绝对位置衰减"。verdict 文案(DECAY-CONFIRMED/NO-DECAY)与 prompt 长度/生成位置混杂(pos 桶混入 plen 差异;好在 plen/ctxlen 字段已在 schema 里,后处理可分离)。这是设计取舍而非 bug,但 38 号腿的 verdict 判读时要知道: 它测的是 pos 主效应,reference-distance 假设只被弱检验。P2 知情即可。

## 关键问题逐项结论

**a. bitwise 铁律证明链** — 闭合,附 P1-4 的实证缺口备注:

- ① KV 覆写: probe 位 chain_end+1..+k 严格大于任何 committed 位;部分接受 rollback 覆盖;全接受覆写如 P1-4 所述依赖 batch 内写读排序——与既有 rejected-verify 行同款机制,非新建模。跨 slot 串扰不可能(KV 按 slot 键控)。真实后端 rollback 是 ShortConv ring 逻辑回滚 + KV 位置覆写语义(ink_metal_backend.mm L193+),probe 行与之兼容。
- ② logits_buf 布局: want 行连续前缀论证(chain+probe 全 `want=true` 在前,riders `want=false` 在后),probe 行不引入错位。full-logits 路径 `logits_buf.resize(mv_row_count * V)`(L2829)含 probe 行,索引一致。
- ③ amax/cand 槽位: `amax_ids[lr]`(L2877)、`cand.idx[lr*STRIDE]`(L2879-2880)的 lr 是绝对 batch 行号 == want 序数,**与链消费路径(L2919/2933)同约定**;chain consume 的 `row_off` 遍历不被 probe 打断(probe 在全部链行之后的独立第二循环,L2720-2736 与链 push 循环 L2699-2706 分离)。错位风险不成立。

**b. mock 放宽方向** — 见 P2-1: 留住空洞/矛盾检测,漏掉漏调 rollback、错误覆写、batch 内顺序错乱三类。方向正确,是忠实化而非放水,需要补位测试。

**c. harness 非 vacuous 性** — 两处缺陷(P1-1 join 污染、P1-2 无最小 n 门)。verdict 输入链路本身是真实的(probe dump 存在性有 ProbeMask 测试保证,harness 对零匹配有 INCONCLUSIVE),但"判定输入是否足量、是否纯净"没有门。建议腿前修。

**d. dropfile 与 argparse 一致性** — 全部一致,见 P2-3。37/38 已入队未执行,干预窗口还在。

## 给 leader 的行动建议(按时间价值排序)

1. **腿到队首前**(预计还有数小时,队首 82/noloopv2 系列): 修 fg_probe_run.py 的 join 键(+plen)和 h1_n 最小门——两处合计 <10 行 python,不重排队、不动 engine。若不修,判读纪律: h1 落边界正负 0.05 内时人工复验 matched/unmatched 比例与 h1_n。
2. 38 号腿 verdict 判读时记住 P2-4: pos 主效应不等于 reference-distance 分离检验。
3. P1-3 的 rows 口径矛盾顺手修(代码或文档二选一),不阻塞。
4. 真机 ON/OFF token identity 抽查(P1-4)可作为后续小验证腿,利用 fg-probe 跑完后的 GPU 空窗。
