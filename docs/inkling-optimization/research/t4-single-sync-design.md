# T4 single-sync / concurrent-encoder 完整实现设计

- 日期:2026-12-04。纯设计文档,未修改任何代码、未运行任何权重进程。
- 优先级依据:SKILL.md 判决 T1(D-cut)第一、**T4 第二**(nanoattention 真正领先项);mma speed A/B 首判阴性(0.84×,commit ce2aaa4c0)后 T3 降档,T4 相对权重进一步上升。
- 硬约束:d2gate-race-audit.md §(d) 的前置义务——**任何流水线化落地必须同步实现 d2Keep 式 host 拷贝或 double-buffer**,否则 `b_logits`/`b_argmax`/`bd_fk_out`/`bd_dcut_margin`/`b_taps4` 这组单份复用 buffer 立刻从 SAFE 变 VULNERABLE。
- 量化输入:`tools/timeline_probe.py`(commit 5df9cfa55,已入队 prio 7)将产出 INK_TIMELINE per-pipeline 分段表;本文 §6 给出拿到表后如何验收/剪裁实现顺序。
- 参照:nanoattention(`refs/nanoattention` f90a5e8,解剖见 nanoattention-pipeline-anatomy.md / nanoattention-kernel-anatomy.md)、InkSplash、megakernel-zoo(归因见 mzk-gap-attribution.md)。机制移植,不照抄。

---

## 0. 结论先行

1. **"single-sync"在我方步内其实已经成立**:`forward_batch` 把 48 个 visit 全部编进**一个** MTLCommandBuffer(runner.h:3809 注释明写),`run_graph` 每次 forward 只有一次 `waitUntilCompleted`(mtl_rt.mm:517)。T4 攻击的不是 sync 次数,而是两件事:
   - **(a) buffer 内部**:concurrent encoder 里逐 dispatch 插的 `memoryBarrierWithScope`(mtl_rt.mm:504)造成的串行 drain/refill——这是 verify 小 kernel 串行链 ~21% 空洞(apple7-geometry-audit.md L5)和 verify 边际 8.25ms/row 中 ~5-9ms/row 利用率空洞(mzk-gap-attribution.md §2)的主要调度层成分;
   - **(b) verify cycle 跨 step**:verify forward → host 等死 → memcpy → host 判定 → draft propose forward → host 等死 → (partial accept 时) repair forward 的**多次 host/GPU 交替往返**,每段首尾有 commit→GPU 启动 ~580µs、GPU 结束→host 唤醒 ~200µs 的固定税(nanoattention 实测,MEGAKERNEL.md §4a;kernel-anatomy 引用)。
2. **两案对比的判决:主路线是 concurrent-encoder 静态依赖调度(去假 barrier)+ verify cycle 级单同步编排,两条是同一目标的内外两层,不是二选一;并行 command buffer + shared event 否决**(§2)。
3. **反面证据必须写在前头**:survey-wave42.md L72——single-sync pipelining 在 nanoattention 作者自己的 bench 矩阵里**没有带来额外提速**(3p_off mean_step 4.70→4.64 几乎不变);mzk run2 反面结论——"再进一步减少 host 往返需要固定行数,固定行数亏掉的和气泡省下的差不多"(mzk-gap-attribution.md §3-P1)。因此本设计的目标函数**不是零 sync,而是无依赖 kernel 并发**;verify 边际 8.25ms/row → 5.7ms/row 物理字节线是上限,预期只取其中串行化成分(30-50% verify 成本上限,实际落地应按 INK_TIMELINE 实测空洞比例重新校准)。
4. **分期**:P0 去假 barrier(静态读写集分析,无风险可逐位验收)→ P1 double-buffer + cycle 级单同步 → P2 并发 encode/提前提交。每期独立 A/B、可独立失败、带熔断回退(§6)。

---

## 1. 现状成本模型

### 1.1 一个 verify cycle 的 host 同步全景(merged-verify 主工况)

依据 ink_serve.h execute_verify_rows(:2762 起)与 backend 层调用链,一个典型投机 cycle 的 host 阻塞序列:

```
T0  host 编码 verify forward ds(48 visit,单 command buffer)
T1  cx->run_graph(ds)               ; runner.h:3904 区域——spin≤20ms + waitUntilCompleted,死等
T2  epilogue host memcpy            ; b_logits:4159 / b_argmax:4162 / taps:4136-4151
T3  host 逐行 verify_draft_logits / amax 比较(纯 CPU)
T4  (partial accept 且非 defer) repair forward:又一次 T0-T1 型死等  ; serve.h:2900-2918
T5  host 编码 draft propose(dspark_draft_block8:整条链一个 run_graph,backend.mm:834 → runner:4471)
T6  draft run_graph 死等 + margins memcpy(:4473)
T7  下一 cycle
```

**每个 cycle 2-3 次完整往返**(verify + draft + 可选 repair),每次往返的头尾固定税 ~780µs(commit→GPU 启动 580µs + 完成唤醒 200µs,nanoattention 实测值;我方 M1 Max 未实测,P0 先用 INK_EFPROF 量 encode/gpu 比)。在 verify step 时长 ~10-40ms 的尺度上,固定税占比 2-8%;**但在 draft forward(小模型、毫秒级)和 repair forward(M=1)上占比可达 10-30%**(kernel-anatomy §a 同结论)。这是 (b) 类成本的量级锚点。

### 1.2 buffer 内部:barrier 的计数与类型清单

机制:`Dispatch.barrier` 默认 true;`run_graph` 对 concurrent encoder 内 `ds[i].barrier==true` 的每个 dispatch 前插 `memoryBarrierWithScope:MTLBarrierScopeBuffers`(mtl_rt.mm:504)。该 barrier 的硬件语义是**等待此前所有 dispatch 完全 drain**——即使相邻两个 kernel 读写集完全不相交,也被强制串行化并各自支付 wave 填装/排空成本。

单 visit(runner.h:2081 的 `run_visit`)的串行链结构(`→` = 真依赖,`∥` = 已手工并发化):

```
attn_res_mix(+norm) → [ctrl_cat 3∥ / ctrl_gf 3∥,仅 messaged pass]
  → attnproj fused(6-8 投影单 dispatch,已融合)
  → sconv K/V + qr_clip → kv_store(INK_QKVR_FUSE 可再融合为 1)
  → attention splitk → attention merge/gqa_red
  → wo 投影 → sconv4_attn_res(fused residual add)
  → mlp_norm → router(topk8) → moe_plan(counting-sort)
  → moe gu(indirect dispatch)→ moe dn → moe_red8_sconv_add(fused)
```

- 真依赖链主干:**每 visit 约 14-18 个串行段**(每段内部可能 1-6 个并发 dispatch)。静态计数(runner.h:2081-3450 区间)`ds.push_back` 71 处、`barrier=false` 仅 9 处——但大量 push_back 在条件分支里,且 GEMM 类 helper(push_mpp_gemm/push_trunk_linear)内部还有多 dispatch,**精确 per-visit 计数必须以 INK_TIMELINE 实测为准**(它按 barrier 切段,段数即串行链长度)。注释内的既有手工优化记录:ctrl 3 路并发省 144+ barrier/token、fused attn_res_mix_norm 省 ~90 barrier/token(:85 注释)、attnproj fused 把 6-8 连发压成 1——**说明这条链已经被手工梳过一遍,剩下的 barrier 大部分是真依赖**,这是 P0 收益上限的重要约束,必须诚实承认。
- 未梳过的残余假 barrier 候选(§3 读写集分析逐对验证):attention splitk 的 partial 写与 kv_store 之间(不同 buffer)、bank copy 循环内部逐层、tap capture 与主干之间(tap 是只读旁路)。
- 跨 visit:visit N+1 的 attn_res_mix 读 visit N 的 sconv4/red8 输出(b_cur 残差流)——**真串行依赖,48 visit 无可避免是串行的**。verify 行内并行度只能来自:(i) 段内无依赖 kernel 并发(已部分手工实现),(ii) 段边界假 barrier 消除后的 wave 重叠,(iii) M 行维度本身的并行(已有)。**不存在"跨 visit 并行 trunk"这种自由**——除非双层流水线投机,那是 megakernel-zoo 也没走的方向,本设计明确排除。

### 1.3 哪些是真依赖、哪些是人为 barrier(证明草纲见 §3)

| 类别 | 例子 | 性质 |
|---|---|---|
| 残差流主干 | b_cur 逐 visit 链 | **真串行**,不可动 |
| 段内投影族 | q/k/v/r/gate 6-8 投影共享 b_in3 读、写 disjoint | 已融合/已并发,无残余 |
| KV/SC 追加写 | kv_k[visit]、sc_hist[visit] per-visit 私有 ring | 与下一 visit attention 之前的任何 kernel 无依赖——append-only,ordering 由"同 visit 内先写后读"保证;跨 visit 不互踩 |
| pass 边界 bank copy | b_blocks/b_bank_blk 在 pass 间 copy 循环 | copy 与下一 pass 首个 ctrl/attn_res_mix 有真依赖(读 bank),但 copy 内部逐层之间无依赖 |
| tap capture(INK_HTAP/DSpark tap) | 读 b_cur 写 tap buffer | **纯只读旁路**——与主干下游 kernel 读写集不相交,当前的 barrier 是纯税 |
| unembed/argmax epilogue | 读最终 hidden | 与最后一个 visit 真依赖,与彼此(red/merge 树)部分并发 |
| scratch 复用 | b_in3/b_cat/b_q/b_k_raw/b_v_raw/b_attn_out/b_wo_raw/b_mlp_in/b_moe_h/b_moe_yp | **跨 visit 串行复用同一 allocation**——这是 visit 间不能像 nano 那样自由 overlap 的结构性原因,P1 double-buffer 的关键对象 |

---

## 2. 目标结构:两案对比与推荐

### 案 A:single-sync verify cycle(nanoattention 式)

把 verify forward、GPU 侧 acceptance kernel、draft commit、下一 block propose 全部编进**同一批 command buffer**,全 cycle 一次 host wait(nano dflash2.zig:1771-1805 的四段编排;唯一 wait 在 finishWaitSplit :1805)。前提件:

- **形状静态化 + mask padding**:propose 形状固定 max_block,无效行 pad mask token,`pipe_state` 由 GPU 侧 accept kernel 写(dflash2.metal:952-976,单线程 23 行),下游 `_dyn` kernel 从 pipe_state 读位置。nano 的取舍是"浪费 draft 侧少量算力换零 host 往返"。
- **host 交叉校验**:host 醒来后用 CPU 重算 acceptance 与 pipe_state 比对(dflash2.zig:1849-1852,PipelineStateMismatch 即报错)——正确性锚在 CPU,GPU 决策只是性能投机。
- **适用性折扣(诚实评估)**:survey-wave42.md L86——CB server 下每请求 accept 数不同,静态 max_block padding 浪费乘 batch 放大;且 wave42 L72 实测 single-sync 在 nano 自己 bench 里无额外提速(其价值在消除方差/长尾与解锁 D-cut,不在均值)。我方当前 parallel=1 主工况下 padding 浪费可忽略,但这条线路工程量最大(所有位置相关 kernel 加 `_dyn` 变体)。

### 案 B:concurrent-encoder 静态依赖调度(去假 barrier)

planner 静态分析每个 dispatch 的读写集(nano plan.zig:234-330 的 LaunchAccess 6 读 6 写位集机制),无写重叠的相邻 dispatch 免 barrier,concurrent encoder 让它们在 GPU 上波前重叠。我方现状:barrier 默认 true 一刀切(mtl_rt.mm:504),`INK_NOBARR` 可全关但那是危险测试不是方案(runner.h:3866-3868)。

- **工程量**:中等。ds 构建时每个 dispatch 已带全部 buffer 参数(mtl::Arg::B),读写集可以**在 runner 层自动推导**(读=输入参数、写=输出参数的标注只需逐 kernel 补一处元数据),不需要 nano 那样的 IR 重写。
- **收益来源**:波前重叠消灭 drain/refill;对 ~4µs 级小 kernel 群(M=1 decode 每 step ~144 dispatch/visit 量级),重叠是唯一的利用率杠杆。mzk P4 的"保序 vectorize"证据(bitref 逐位不变、pass -10%)证明这条路在同类引擎上可行。
- **正面证据强度**:mzk-gap-attribution §3-P1 判"收益大,证据强",三方(mzk/nano/我们 moe-tile-gap)证据指向同一堵墙。

### 案 C(否决):并行 command buffer + shared event

多个 encoder/队列并行编码不同段,MTLSharedEvent 排序。否决理由:

1. 跨 command buffer 没有 memoryBarrier 语义,排序只能靠 shared event 的 wait/signal——**粒度是整个 buffer 而非单个 dispatch**,比 encoder 内 barrier 更粗,对段内并发毫无帮助;
2. run_graph_seg 的 shared-event 握手(mtl_rt.mm:590-643)已存在且服务于分段计时,它证明基础设施可行,但也暴露代价:每个 cut 一次 host 往返/事件等待;
3. 真正需要的跨 step 重叠(draft 与 verify 尾部)用案 A 的同 buffer 编排即可覆盖,不需要跨 buffer 并行;
4. 多 queue 提交引入调度非确定性,bitwise 铁律下的验收成本高于收益。

**例外保留**:INK_EARLY_FLUSH 的分段 commit(mtl_rt.mm:466-498,同 queue 保序)不是案 C——它不改变执行顺序只提前提交,已实现待 A/B,属于 P2 的组成部分。

### 推荐:A、B 不是二选一,是内外两层

- **B(去假 barrier)攻击 buffer 内串行空洞,是收益主体,先行(P0)**;
- **A(cycle 级单同步)攻击跨 step 往返税,在 B 之后落地(P1)**,且按 wave42 反证应把预期从"均值提速"修正为"消除方差 + 解锁后续 D-cut/pipeline 编排";
- C 否决。P2(并发 encode/提前提交)是 A 的完成态。

---

## 3. 依赖正确性证明草纲

### 3.1 方法

对 ds 构建(runner.h:2081-3450 的 run_visit + epilogue)逐 dispatch 标注 `{reads, writes}` 位集,buffer 粒度到 allocation + offset 区间(scratch 复用意味着必须带 offset,不能只到 allocation)。三类正确性命题:

**命题 1(段内免 barrier 安全)**:相邻 dispatch i,i+1 免 barrier 当且仅当 `writes(i) ∩ (reads(i+1) ∪ writes(i+1)) = ∅` 且 `reads(i) ∩ writes(i+1) = ∅`(WAR/WAW/RAW 全无)。**注意 concurrent encoder 内 dispatch 并发执行 ≠ 乱序完成**——免 barrier 只断言无数据依赖,不断言完成顺序。

**命题 2(per-visit 私有态的 append 序)**:kv_k/kv_v[visit]、sc_hist/sc_ring[visit] 是 per-visit 私有 allocation,写者是本 visit 的 kv_store/sconv,读者是本 visit 的 attention——**同 visit 内先写后读由真依赖 barrier 保证;跨 visit 无共享,无需任何排序**。pass 间 bank copy(b_blocks/b_bank_blk/b_bank_out)同理:copy 写 bank、下一 pass attn_res_mix 读 bank,真依赖已有 barrier;copy 源(上一 pass 终态)在 copy 前必须 drain——这是真 barrier,排除出 P0 候选。

**命题 3(scratch 串行复用的保守界)**:b_in3/b_cat/b_q 等 scratch 跨 visit 复用同一 allocation。只要 visit 边界保留**一个**全量 barrier(现状天然满足:visit 内链尾与下一 visit 链头本就有真依赖),visit 内的免 barrier 决策不跨 visit 泄漏——**P0 的作用域因此可以限制在 visit 内**,这大幅降低证明负担。P1 若要跨 visit overlap(如 tap capture 与下一 visit 投影并发),才需要 scratch double-buffer。

### 3.2 P0 候选对(按预期收益 × 证明难度排序,全部需逐对实证)

1. **tap capture 旁路**:读 b_cur(只读)、写 tap buffer(独占)——与主干下游任何 kernel 无交集,免 barrier 证明最短;
2. **attention splitk partial 写 vs kv_store**:splitk 写 partial buffer,kv_store 写 KV ring,两者 disjoint;但 attention merge 读 partial——merge 前的 barrier 保留;
3. **router 输入 norm 与上一段 residual add 的并发窗口**:mlp_norm 读 sconv4 输出——真依赖,**排除**;列出作为"看似候选实为真依赖"的反面例,提醒实证必须逐对做;
4. **unembed red/merge 树内部**:逐层 barrier 现状(:3675 注释记录了 row0 fk_a 被丢的历史教训)——merge 树同层节点间 disjoint 可并发,层间必须 barrier。**这一条有事故前科,实证门槛最高,放 P0 最后**;
5. **bank copy 循环内部逐层**:层间 disjoint,可并发;与下一 pass 的边界 barrier 保留。

### 3.3 验收铁律

- 每一对免 barrier 决策必须过 `--spec-check` 类逐位门禁(BITWISE-EXACT);**竞态的指纹是非确定性失败,确定性数值错误会稳定复现**(d2gate-race-audit.md §d 哨兵)——A/B harness 用同一输入多次重放检测非确定性;
- numerics 平面不变:免 barrier 不改变任何 kernel 的输入字节,只改变执行重叠——**按构造 bitwise 等价**,不需要新的求和顺序论证。这是 P0 与 INK_MOE_SPARSE 类数值平面改动的本质区别。

---

## 4. d2Keep / double-buffer 落点(硬约束)

### 4.1 义务清单(d2gate-race-audit.md §b.1/§d 直接映射)

| buffer | 尺寸 | 现状消费点 | 流水线化后的风险 |
|---|---|---|---|
| b_logits | n_lg×vn×4B,单行 ~800KB,8 行 6.4MB | runner.h:4159 memcpy | 下一 forward 覆写时 host 未读完 |
| b_argmax/b_argmax_p | 每行 4-8B | :4162 memcpy | 同上,但字节可忽略 |
| bd_fk_out(fused topk) | 每行 topk×(4+4)B | backend.mm:790-820 逐 key 拷贝 | 同上 |
| bd_dcut_margin | 链长×4B 级 | :4473 memcpy | 同上 |
| b_taps4/feature history | tap 点数×D×4B | :4136-4151 memcpy | 同上 |

### 4.2 推荐方案:分层施策,不要一刀切拷贝

1. **argmax/fk/margins 类(总计每行 <100B)**:直接在 epilogue 做 **GPU 侧 copy kernel 写入 double-buffer 的另一半**(ping-pong 两份,步号奇偶选择)。成本:每步 <1µs,零 host 参与。**这是 P1 的默认落点**。
2. **b_logits(大头)**:遵循审计 §d 第 3 条——**让流水线化只作用于不物化 logits 的路径**。merged-verify 主路径本来就是 argmax/cand fused 路径(forward_batch_argmax/cand,backend.mm:644/729),full-row logits 只在 logprobs 请求或 fallback 时出现。设计约束:**P1 流水线化先只覆盖 fused 路径;full-logits 路径保持现有同步形态**(显式放弃该路径的流水线收益,调用者无感知——该路径本来就是慢路径)。若以后必须覆盖,再做"只拷被消费行"的 d2Keep(单行 800KB memcpy @ ~30GB/s host 内存带宽 ≈ 27µs/行,可接受但不免费)。
3. **scratch double-buffer(P1 跨 visit overlap 的前提)**:b_in3/b_cat/b_q 等 ping-pong 两份,显存成本 = scratch 总量 ×2(scratch 单份量级几 MB-几十 MB,M1 Max 32GB 可承受,需在实现时实测报告)。**只在 P1 确认跨 visit overlap 有实测收益后才做**;若 INK_TIMELINE 显示空洞主要在段内而非 visit 边界,此项整个砍掉。
4. **落点**:全部放在 forward epilogue 对应的 ds 尾部——即 copy kernel 编进**同一个 command buffer 的末尾**,利用现有单次 wait 顺带完成,不新增同步点。

### 4.3 回归哨兵(无需新代码,审计 §d 原样继承)

INK_VERROW_DUMP 的 top1v 与 tok 不匹配/NaN/重放漂移;`--spec-check` 非确定性失败;INK_ACCLOG emit-len 直方图无原因漂移。P1 落地后这三项进 A/B harness 常规检查。

---

## 5. 与 megakernel-zoo / InkSplash 的对照定位(为什么不走更远)

- mzk 最终仍有 ~860 个相关小 dispatch 占 cycle ~3.4ms 没吃完(mzk-gap-attribution §3-P1)——**深度融合路线是有残余的,调度层并发是必做的底层**,两家互相不能替代;
- mzk 的 glue 融合(depth-mix+norm、message gates、k/v conv+clip、shortconv+residual)在我方大多已有对应物(§1.2),增量空间有限;
- megakernel-zoo 的 persistent kernel/ICB replay 路线是 CUDA/B200 语境;我方 mtl_rt.mm 已有 run_icb(:647+)基础设施但 ICB 不解决 barrier 语义,本设计不依赖;
- InkSplash 的 67 tok/s 证据是 kernel 几何(compute tile)+ 字节流优势,T4 与它正交——调度层空洞治理完成后,D1/D2/D3 类 kernel 件(INK_MOE_SPARSE 已落地第一件)的收益才能干净测量。**这是先做 T4 框架的隐藏收益:它是后续所有 kernel A/B 的测量地基**。

---

## 6. 实现分期(每期独立 A/B、可独立失败)

### P0:静态读写集分析去假 barrier(无风险合并)

- **内容**:给 ds 构建的每个 dispatch 补读写元数据;runner 层自动推导免 barrier 决策;visit 边界强制 barrier 保留;§3.2 候选对逐对实证。
- **不做**:不改任何 kernel、不动 host 编排、不动 epilogue。**按构造 bitwise 等价**。
- **预注册判读**:
  - 验收门禁:spec-check 逐位 PASS + 3 次重放无非确定性(竞态指纹);
  - TIMELINE 验收:**总段数不变(真依赖段不消失),但 T{M} 表 total_ms 下降**;预期落在小 kernel 密集的段——ctrl_*/attnproj 周边、kv_store/sconv 段、tap 段。预注册阈值:**T8 verify total −8% 以上判胜;±2% 内判平(说明残余 barrier 几乎全是真依赖,直接关闭本方向,转深度融合);倒退判负回退**。
  - EFPROF 辅助:enc/gpu 比不变(证明 encode 不是瓶颈成分变化)。
- **剪裁逻辑**:TIMELINE 表拿到后,若 total 中 moe_gu/moe_dn/attention 三大件占比 >80%,说明小 kernel 串行空洞占比小,P0 预期收益下调,阈值减半重议;若小 kernel 群(ctrl/norm/sconv/store/red 类)合计 >25%,P0 按原阈值推进。**这就是 timeline_probe 数据的第一用途:在写代码前先校准 P0 是否值得做**。

### P1:double-buffer + cycle 级单同步(verify cycle 编排)

- **内容**:§4.2 的 argmax/fk/margins ping-pong + copy kernel 进 epilogue;verify forward 尾部直接编码 draft propose 的 dispatch(同一 command buffer),host 每 cycle 从 2-3 次 wait 降为 1 次;acceptance 初版仍在 host(读回 argmax 后判定),**GPU 侧 accept kernel + pipe_state 作为 P1.5 可选子期**,按 wave42 反证不承诺均值收益。
- **硬约束履行**:§4 全部落地先于任何异步提交;full-logits 路径保持同步形态。
- **预注册判读**:
  - 门禁:同 P0 + INK_VERROW_DUMP/ACCLOG 哨兵无异常;
  - TIMELINE/wall 验收:**cycle wall time(非 GPU time)下降**——目标消去每 cycle 1-2 次往返税,按 §1.1 量级锚 ~0.8-2ms/cycle;verify-heavy 负载预注册 **tokens/s +5% 判胜**(draft forward 小,往返税占比高,主要收益在 draft/repair 侧);spec-check 逐位不变。
  - TIMELINE 表本身看不出 cycle 间收益(它测的是 buffer 内)——**P1 的主测量是 end-to-end accepted-token 速率,DONE 行的 dec_ms**,这是 probe 脚本已记录的字段。
- **可失败点**:若 padding/形状静态化浪费(draft 侧)> 往返税收益,判负,保留 double-buffer(它本身无成本)回退编排。

### P2:并发 encode / 提前提交(early-flush 完成态)

- **内容**:INK_EARLY_FLUSH 正式 A/B(已实现,mtl_rt.mm:466-498);若 EFPROF 显示 encode/gpu 比 >15%,把 ds 构建本身并行化(run_visit 的 48 次调用是 CPU 串行构建,可按 visit 分片给多线程构建分段 ds,再按序拼接——纯 host 侧并行,执行序不变);nano d2_gate 式"下一 cycle 预编码"作为最后子项,**前提是 P1 double-buffer 已在役**(d2gate 审计的核心结论)。
- **预注册判读**:EFPROF enc/gpu 比从实测值压到 <5%;verify cycle wall −3% 判胜。encode 占比若实测 <5%,**P2 整期取消**——这是 timeline_probe/EFPROF 数据的第二用途。
- **熔断**:参照 nano shouldDisableD2Gate(exec.zig:4066-4069)——性能计数器(慢于非门控 1.45× 连续 3 次或 redo≥2)自动降级,熔断逻辑是落地件不是可选项。

---

## 7. 否决条件与回退路径

| 条件 | 判据 | 行动 |
|---|---|---|
| TIMELINE 显示小 kernel 串行空洞 <10% total | P0 无的放矢 | 整项降级,T4 让位深度融合/其他 SKILL.md 项 |
| P0 出现非确定性 spec-check 失败 | 读写集分析有漏(竞态) | 逐对二分定位,修元数据;修不了的对恢复 barrier——**单对回退不扩散** |
| P0 实测 ±2% 内 | 残余 barrier 皆真依赖 | 关闭方向,结论写回 SKILL.md(防止后人重试) |
| P1 后 ACCLOG/verrow 哨兵异常 | d2Keep 落实有洞 | 立即回退异步化,保留 double-buffer,按审计 §d 重新核对消费路径 |
| verify 行数静态化在 CB(多 slot)下浪费放大 | survey-wave42 L86 预言成真 | pipeline 编排限定 parallel=1 主工况,CB 路径保持现状(显式分叉,不是失败) |
| GPU 侧 accept 与 host 交叉校验不一致 | nano PipelineStateMismatch 同款 | 即报错停机(正确性锚在 CPU,绝不容错运行) |

回退通用原则:每期 env-gated(参 INK_MOE_MMA/INK_MOE_SPARSE 纪律,默认 OFF 合并、A/B 后定默认值);P0 由于按构造 bitwise 等价且不改 kernel,可争取直接默认 ON,但仍在 env 下保留 90 天观察期。

---

## 8. 引用速查

- 单 command buffer 现状:runner.h:3809(注释)、mtl_rt.mm:459-533(run_graph)、:504(barrier 插入)、:517(waitUntilCompleted)
- 分段计时基建:mtl_rt.mm:590-643(run_graph_seg shared-event);runner.h:3810-3847(INK_TIMELINE)、:3869+(INK_SEGPROF)
- early-flush 已实现:mtl_rt.mm:466-498;EFPROF:463-466
- verify cycle host 编排:ink_serve.h:2762-2960(execute_verify_rows)、backend.mm:644/729/834/999
- d2gate 竞态审计:d2gate-race-audit.md 全文(§b.1 buffer 表、§c SAFE 依据、§d 义务清单)
- nano 四段编排:nanoattention-pipeline-anatomy.md Q1(dflash2.zig:1771-1805);accept kernel dflash2.metal:952-976;交叉校验 dflash2.zig:1849-1852;静态依赖 plan.zig:234-330(kernel-anatomy L26/L147)
- 反面证据:survey-wave42.md L72(single-sync 无提速)、L86(CB padding 浪费);mzk-gap-attribution.md §3-P1(固定行数亏盈相抵、~860 dispatch 残余)
- 目标函数:mzk-gap-attribution.md §6(verify 边际 8.25ms/row → 5.7ms/row 物理字节线)
- probe:tools/timeline_probe.py(commit 5df9cfa55)
