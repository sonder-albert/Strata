# draft-verify 单同步流水(single-sync pipeline)移植设计 —— 含我方同步成本解剖与诚实收益判决

- 日期:2026-12-04。纯只读分析文档,未改代码、未编译、未跑 GPU、未动 eval 队列。
- 前置阅读:t4-single-sync-design.md(Planck,同日;本文是它的 cycle 级深挖,不重复其 barrier 分析)、nanoattention-pipeline-anatomy.md、nanoattention-v034-teardown.md(`~/dageno-modelbench/research/`,Aristotle)、dspark-acceptance-gap-analysis.md(Turing)。
- 证据源:`engine/src/inkling2/metal/ink_metal_runner.h`、`ink_metal_backend.mm`、`engine/metal/src/mtl_rt.mm`、`engine/src/inkling2/ink_serve.h` 精读 + `~/dageno-modelbench/refs/nanoattention` 解剖文档。
- 证据分级:**[实测]** 已有测量 / **[代码]** 静态精读 / **[推断]** 参数化推演 / **[移植]** nano 实测外推。

---

## 0. 结论先行(三条)

1. **我们的同步开销是真的,但占比小:每 cycle 编排固定税 ~3-5ms(其中纯同步往返税 ~1.8-2.4ms),占行成本的 4-7%、cycle 总成本的 4-6%。teardown 归因"1.41× 主因是单同步"在其自家版本账上不成立**——v0.3.2/0.3.3(verify kernel MMA 化、group-tile MoE、draft Q8)贡献了 107.9→149.8 的几乎全部,v0.3.4 的 single-sync 本身只有 +1.6%(149.8→152.2),且 nano 自家 hillclimb 矩阵里 mean_step 4.70→4.64 几乎不变(survey-wave42 L72 已记)。**单同步不是收益主体,不应当作"infra 第一可迁移件"对待;它的正确身份是 D1/D2 落地后的乘性二次杠杆(P1.5 编排解锁件)**。
2. **每 cycle 真正贵的串行化不是同步税,是两件别的事**:(a) partial accept 后的 dsp_ctx repair forward——一次 M=1 trunk forward,约等于 plain decode 一步成本(~26-30ms),完全串行裸奔,这是 token-replay drafter 的架构税,INK_SPEC_DEFER_REPAIR / DFlash2 hidden-injection 复训已经在攻击它;(b) 下一 cycle 的 draft 无法与本 cycle 的 verify 尾部 + host consume 段重叠——这才是 nano pipe_state 机制真正解锁的东西,但它需要 GPU 侧 acceptance + `_dyn` 位置参数化 + double-buffer,工程量 2-3 周,收益按 (a) 消灭后残余的串行空洞计算。
3. **排期判决:正交且后置**。D1/D2(apple7 行成本攻坚)与单同步在代码面几乎不相交(kernel 几何 vs 提交编排),但**必须先做 D1/D2**:它们把边际行 15ms 压向 3-5ms 是数倍杠杆,单同步省的是 4-7%,量级差一个数量级。顺序:**T4-P0(去假 barrier)→ D1/D2 → T4-P1(double-buffer,d2Keep 义务)→ 单同步(本文件,点火条件见 §5)**。timeline_probe / EFPROF 数据是任何点火的前置门。

---

## 1. 我方引擎的同步成本解剖

### 1.1 同步原语清单(mtl_rt.mm + runner/backend)

`run_graph`(mtl_rt.mm:459-533)是唯一提交原语:整个 forward(48 visit,~1-2K dispatches)编码进**一个** MTLCommandBuffer,`[cb commit]` 后 spin-wait ≤20ms 轮询 `cb.status`,超时才 `waitUntilCompleted` 阻塞(:512-517)。`run_graph_range`(:534)同构。`run_graph_async`/`wait_async`(:558-588)存在但 spec 路径未使用。`run_graph_seg`(:590-643)shared-event 握手仅服务 INK_SEGPROF/TIMELINE 计时。

**spin 窗口注解**:20ms spin 覆盖多数 verify forward 的后段,阻塞唤醒(~0.5ms 一次,M5 Max 实测口径,mtl_rt.mm:460 注释)实际很少发生;但 spin 本身烧 CPU 核,multi-slot 下是共享资源的隐性税,测量归因时不可忽略。

### 1.2 一个 spec cycle 的完整 host 阻塞序列(solo chain,ink_serve.h:2100-2520 + backend 层)

```
S0  host 组装 batch 元数据 + memcpy 到 unified buffer(微量)
S1  backend.dspark_draft → dspark_draft_block8:整条链一个 run_graph     [sync 1]
    runner.h:4562,GPU ~1.5ms+一次权重流(draft 是小模型)
S2  host 读 bd_tok_chain(unified,wait 后安全)→ host 决策(D-cut/EMAK/行预算)
S3  backend.snapshot_slot(host memcpy,无 GPU)
S4  forward_batch_argmax/cand verify forward,单 CB 一次 run_graph       [sync 2]
    runner.h:3995,costscan 实测 depth1..7 = 53.0..121.8ms
S5  host 读 argmax ids / cand keys → CPU 逐行 acceptance 判定 → emit 协议输出
S6  partial accept(accepted ≤ nd)时:
    rollback_slot(host memcpy 态恢复,~10MB,~1-2ms,无 GPU)              [非 sync,纯 host]
    若非 INK_SPEC_DEFER_REPAIR:repair forward M=1 forward_batch         [sync 3]
    ink_serve.h:2900-2918/3016-3029,GPU ≈ plain decode 一步 ~26-30ms
S7  下一 cycle 回到 S1
```

merged-verify 主工况(n_active > 1)同构,但 S1 变成 **n_spec 个 slot 顺序各一次 draft sync**(compose_verify_rows,ink_serve.h:2694 区域 per-slot `backend.dspark_draft` 循环)——**槽位数越多 draft 同步税越重,这是 merged 场景比 nano(单序列)多付的一项**。tree/fused 路径(`dspark_spec_step_greedy`,backend.mm:963-1140):draft-beam-tree forward 一次 sync + verify forward 一次 sync,共 2 次,结构相同。

### 1.3 每次同步的固定税分解

| 成分 | 量级 | 出处 |
|---|---|---|
| commit → GPU 启动 | ~580µs | **[移植]** nano MEGAKERNEL.md §4a(M3 Ultra 实测;M1 Max 未实测,按外推上界用) |
| GPU 完成 → host 唤醒 | ~200µs(阻塞)/~0(spin 命中) | **[移植]** 同上 + mtl_rt.mm:460 注释 |
| GPU 编码期空转(整 CB 编完才 commit) | verify ~0.3-0.5ms、draft ~0.1ms 量级 | **[实测]** INK_TPROF build 0.28ms vs run_graph wall 32ms(SKILL 2026-11-28) |
| epilogue host memcpy | argmax/fused 路径 <100B/行 ≈ 微秒级;full-logits fallback 800KB/行 ~27µs/行 | **[代码]** runner.h:4159-4162、backend.mm:780-820 |
| host acceptance 判定 + rollback memcpy | ~1-3ms(rollback 占大头) | **[推断]** restore_verify_step 48 visit × 五类 hist buffer ≈ 10MB host memcpy,~30GB/s 内存带宽口径 |

**S1+S4+S6 三次同步的固定税合计:~1.8-2.4ms/cycle(移植口径 ~780µs×2-3,spin 命中时按下限)+ encode 空转 ~0.4-0.8ms + rollback host memcpy ~1-2ms = 约 3-5ms/cycle 编排税**。注意拆账:只有前两项是"单同步"能消灭的;**rollback memcpy 是状态管理税、repair 是架构税——这两件与同步次数无关**,单同步治不了。

### 1.4 占行成本/cycle 成本比例(costscan 实测校准)

solo depth-4 链典型 cycle:verify 5 行(anchor+4)~82ms(costscan logits 臂)+ draft ~1.5-3ms GPU + 编排税 ~3-5ms → 总 ~86-90ms,产出 ~2.1 tokens(实测 tokens/step)→ ~41ms/token,与生产观测吻合。

- 编排税占总 cycle **~4-6%**;摊到 verify 行是 **每行 ~0.6-1ms,即行成本 13-15ms 的 4-7%**。
- repair forward 另算:按 partial accept 概率摊薄,每 cycle 期望成本 ~8-15ms,**占总 cycle 10-17%,是编排税的 2-3 倍**——这是 defer-repair 实验存在的全部理由,也是 cycle 级最大的单项编排成本。
- **判决输入**:纯同步税 <10% 行成本 → 按诚实纪律收益必须打折(§4);但"host consume 段不可与 GPU 重叠"的串行化损失是另一笔账,它是 pipe_state 机制的真正标的(§2/§3)。

---

## 2. nanoattention 的机制细节(对我们缺什么)

全部细节已有 nanoattention-pipeline-anatomy.md(Q1-Q5 与复刻清单)。此处只提取与移植判决直接相关的三条架构差异:

1. **他们的 draft 消费 trunk hidden state,不消费 token 序列**(DFlash2 hidden-injection):partial accept 后 trunk 侧 rewind 是纯逻辑指针回退(exec.zig:1011-1027,"positions ≥ 0 are rewritten before any read"),**不存在 repair forward**。我们的 drafter 是 token-replay 架构,dsp_ctx 被污染行毒害,必须修。**单同步机制本身不解决这个差异——它是架构差异,由 DFlash2 复训路线治,不是编排问题**。
2. **形状静态化 + mask padding 是单同步的前置**:verify batch M 由 host 在每 cycle 开始时选定(D-cut),draft propose 形状是 compile-time 常量 max_block,被否决行 pad mask token——**GPU 不需要等 host 的 acceptance 数来决定下一个 kernel 的形状**。"浪费 draft 侧少量算力,换零 host 往返"(pipeline-anatomy Q1)。我方链长由 EMAK/D-cut/行预算逐 cycle 决定,且 verify 形状依赖 draft token 内容——结构性 host 依赖更多,改造代价更高。
3. **GPU 侧 acceptance 是单线程 kernel + host 交叉校验**:`df_accept_and_prepare`(dflash2.metal:952-976,23 行)在 device 内逐行比较 trunk argmax 与 draft proposal,写 `pipe_state`{kept, bonus token, 下一位置};host 醒来后用 CPU 重算并比对,mismatch 即报错停机(dflash2.zig:1849-1852)——**正确性锚永远在 CPU,GPU 决策只是性能投机**。这是逐位铁律下唯一可接受的形态,我们若做必须照搬。

**pipe_state 机制祛魅**:不是 fence/event 魔法,是**一个 device 内存字 + 下游 kernel 的 `_dyn` 变体从字读参数而不是从 host 常量读**。accept kernel 与 commit 用 `MTLDispatchTypeConcurrent` encoder 不插 barrier 并发(metal.m:607-620),依赖关系由 host 静态知晓。verify forward 结束后到 accept 执行完中间没有 host 往返,所以"acceptance 在 GPU 做"不是省算力,而是**消除一个数据依赖边界**,让 propose(k+1) 可以编进同一 CB。工作量的大头在 `_dyn` 化:rope/位置/ring 索引/anchor embed 等所有位置相关 kernel 都需要动态参数变体。

---

## 3. 移植设计

### 3.1 目标形态:cycle 级单同步 CB 编排

```
一个 command buffer:
  ① verify forward(本 cycle;draft token 已由上一 CB 尾部 device 侧拷贝进 b_tok_ids)
  ② ink_accept_prepare(新增单线程 GPU kernel):逐行比较 argmax 与 draft chain,
     写 pipe_state{kept, bonus_tok, 下一 anchor pos/rope 相位, accepted}
  ③ draft commit(dsp_ctx KV append,与 accept 无依赖可并发)
  ④ 下一 cycle draft propose 的全部 dispatch(_dyn 变体,位置/anchor 从 pipe_state 读)
一次 host wait(④ 完成之后)
```

host 醒来后的职责不变:读 argmax+pipe_state 交叉校验(不等即 fatal)、CPU 重算 acceptance、emit 协议输出、D-cut/EMAK/行预算决策、rollback 簿记。**决策权永远在 host;GPU 只是提前把形状无关的工作做完**。

### 3.2 分块可行性

| 组件 | 去向 | 理由 |
|---|---|---|
| verify forward 全部 dispatch | 已在单 CB(现状) | — |
| draft token → verify b_tok_ids 拷贝 | **可 device 化**:draft 输出本来就在 `bd_tok_chain`(device,runner.h:4556-4584),加一个 copy kernel 进 CB 尾部,消除"host 读 token 再上传"往返 | 拷贝源汇都在 device,构造性 bitwise |
| acceptance 判定(greedy 无 penalty 主路径) | **可 GPU 化**:amax 路径 acceptance = `ver_ids[i] == draft[i]` 纯整数比较,照搬 nano 单线程 kernel 形态 | cand/full-logits 路径(host 采样逻辑)保持同步形态,显式放弃流水线化(t4 §4.2 同一纪律) |
| emit/协议输出/stop 判定/anti-loop/vsl 映射 | **必须 CPU** | 用户可见输出与策略逻辑,vsl 映射表在 host |
| D-cut / EMAK / 行预算分配 | **必须 CPU** | 但 D-cut 置信度 readback 已在 draft epilogue,不新增同步 |
| rollback_slot 状态恢复 | **当前形态不可入 CB**(host memcpy ~10MB,restore_verify_step runner.h:1507);需改 GPU 编码 restore dispatch 或延迟到 wait 后(§3.3) | 移植第二大工程量 |
| repair forward | **随 defer-repair/hidden-injection 死亡**;过渡期仍是独立 sync | 架构税,非编排税 |
| 下一 cycle draft propose | **可入 CB,前提最重**:位置相关 kernel 全部 `_dyn` 化 + 形状静态化(max_block + mask) | nano 的取舍:浪费 draft 算力换零往返;我们 draft 小,浪费可接受 |

### 3.3 rollback_slot 的位置语义保持

现状语义(backend.mm:193-289):`keep_len` 是全局绝对位置;verify ring `ring[m]` 记录 batch row m 处理后的 conv state;m_star = 最后一个 committed row 的全局 batch 行号;ring hit 时 host memcpy 恢复,miss 时 snapshot+replay 兜底。**语义本身与同步编排无关——它已是纯逻辑契约**,不需要重新定义。

单同步下的三个风险点与对策:

1. **host memcpy 与在飞 GPU 的竞态**:rollback 目前发生在 wait 之后,天然安全。一旦流水线化(下一 cycle dispatch 已入队),host memcpy 的 unified buffer 读写可能与在飞 kernel 竞争。**对策:v1 保守形态——rollback 延迟到单 wait 后执行(放弃 rollback 段的一小块重叠收益,保留 draft 重叠的主体收益);v2 进阶——restore 改 GPU dispatch**(sc ring→hist 本是 device-to-device 语义,6 类 hist buffer × 48 visit 的小 kernel 链,工程量中)。rollback 只在 partial accept 时发生,draft 重叠每 cycle 都赚,v1 已拿到大头。
2. **ring 跨 cycle 覆盖**:若跨 cycle 重叠使"下一 verify 写 ring"早于"上一 rollback 读 ring",ring 需按 cycle 分代(double-buffer 化)。**这是 d2Keep 义务的 verify-ring 变体,必须进 T4-P1 double-buffer 清单**。
3. **replay 兜底**:snapshot+replay 在单同步下仍是 host 操作;它是 miss 冷路径,保持同步形态可接受(显式放弃)。

### 3.4 逐 bit 不变量保持论证

铁律:greedy 输出跨 no-spec/tree/block/链长/调度逐字节相同。逐条核对:

1. **算术不变**:本移植不改任何 kernel、不改求和顺序、不改 verify 形状(形状本来就由 host 在 cycle 始决定)——**所有 kernel 的输入字节与现状逐位相同,只有执行重叠变化**。这是与 INK_MOE_MMA(已死刑,改变求和顺序)的本质区别,与 T4-P0 同类。
2. **acceptance 决策位等**:GPU accept 的比较是整数相等(id==id),无浮点;host 交叉校验不等即 fatal——不存在静默错的可能。vsl remap 在 draft 侧已在 device(push_vsl_remap),比较域一致。
3. **调度语义输入不变**:链长/深度由 host 在每 cycle 边界决定,与现状相同;D-cut/EMAK 读的是上一 cycle 统计,单同步不改变其输入序列。**风险残余**:跨 cycle 重叠后 draft propose(k+1) 读的 dsp_ctx/tap 状态比现状"晚一个版本"(repair 未落或 accept 刚写完)——这正是 INK_SPEC_DEFER_REPAIR 已在 A/B 的语义变化(poisoned-tap read),**不是新问题,但它的判决变成单同步前置门**;若 defer-repair 判负,单同步收益窗口相应缩小。
4. **验收**:竞态指纹 = 非确定性失败(d2gate-race-audit §d);A/B harness 同输入多次重放 + spec-check 逐位 + INK_VERROW_DUMP/ACCLOG 哨兵,照 t4 §3.3 执行。

### 3.5 工程量估算(诚实版)

| 子项 | 工程量 | 依赖 |
|---|---|---|
| device 侧 draft→verify token 拷贝 | 小(半天) | 无,构造 bitwise |
| ink_accept_prepare 单线程 kernel + pipe_state 缓冲 | 小(1-2 天) | 无 |
| host 交叉校验 + fatal 路径 | 小(半天) | accept kernel |
| draft propose 形状静态化 + mask padding | 中(2-3 天) | 行预算/EMAK 语义重定义:链长不再是逐 cycle 变量,而是预算上限 + mask |
| 位置相关 kernel `_dyn` 化(rope/ring 索引/anchor embed/pos 相位) | **大(5-8 天)**,dspark 3 层 + markov + 全部位置相关件 | 形状静态化 |
| rollback GPU-dispatch 化(v2)/ ring 分代 | 中(2-3 天) | double-buffer 基建(T4-P1) |
| 跨 cycle CB 编排(CB 尾部接下一 propose) | 中(2-3 天) | 以上全部 + d2Keep 落地 |

**合计 2-3 周量级,是 D1/D2 的 2-3 倍工程量,直接同步税收益却小一个数量级**——排期判决的核心依据;唯一翻盘变量是 host consume 重叠(§4.1),它由第一刀实验定价(§6.3)。

---

## 4. 收益估算(诚实折现)

### 4.1 机械账

消除项:
- draft sync(S1)与 verify sync(S4)合并:省 1 次往返 ~0.8-1.3ms/cycle(spin 命中按下限);
- merged 场景 per-slot draft 串行 sync:每多一个 slot 再省一份,n_spec=2-4 时累计 ~1.6-4ms;
- repair sync(S6):**不由本项消除**(架构税);defer-repair 判胜后自然消失,与单同步叠加时 cycle 税再降 ~2-3ms;
- encode 空转:仅当 INK_EARLY_FLUSH(独立项,P2)叠加时回收;
- **跨 cycle 重叠(draft(k+1) 与 verify(k) 尾部 + host consume 段重叠):真正的大头**——host consume 段(acceptance+emit+rollback+决策 ~2-5ms)期间 GPU 不再空转,等效于把 host 时间藏进 GPU verify 尾部。solo 场景下 host consume 占 cycle ~3-6%,全部可回收。

量级:**每 cycle 省 ~2-4ms wall(当前 ~86-90ms cycle)→ solo +2-5% end-to-end;merged 场景上限 +5-8%**(但 CB 场景 padding 浪费反向放大,survey-wave42 L86,需实测)。

### 4.2 对照 Turing 的 3-5ms/行目标

dspark-acceptance-gap-analysis 方向 A 目标:边际行 15ms → 3-5ms(spec ROI 2.5-3×)。**单同步对该目标的直接贡献 ≤1ms/行,且大部分是宿主编排水尾而非行内成本**——它完不成 3-5ms 承诺,行成本攻坚只能靠 D1/D2/D4 kernel 几何(apple7 对照实测 0.093 vs 0.208ms/expert)。正确表述是乘性关系:

- 行成本 15ms 世界:单同步 +2-5%;
- 行成本 ~4ms 世界(D1/D2 成功后):cycle 成本大降,固定税/串行空洞**相对占比升到 7-13%**——单同步是 D1/D2 成功后的**二次杠杆**,两项相乘而非竞争。

### 4.3 负结论边界(诚实纪律)

若以下任一成立,本项降级或关闭:

1. EFPROF 实测 enc/gpu <5% 且 spin 命中率 >90%:往返税接近下限(~2ms/cycle),收益压到 +2% 以下,**不抵 2-3 周工程量,关闭**;
2. defer-repair 判负且 repair 保留:repair 串行 M=1 forward 仍是 cycle 最大编排税(10-17%),单同步只治小病,优先级再降;
3. INK_TIMELINE / verrow 证据显示 merged 场景 host consume 已被其他 slot 的 forward 自然遮盖:收益只剩 solo 工况,按 solo 占比重新折现;
4. 第一刀实验(§6.3)实测 <+0.5%:**整个方向关闭,结论写回 SKILL.md 防重试**。

---

## 5. 与 D1/D2(apple7)的关系与排期

**正交,不互斥**:

- 代码面几乎不相交:D1/D2 改 `ink_metal_codecs.metal` 的 MoE compute tile 与 dispatch 几何;单同步改 runner/backend/serve 提交编排 + 新增 copy/accept kernel。
- 测量面互相成就:t4 §5 已论——调度层空洞治理是 kernel A/B 的测量地基;反之 D1/D2 成功后单同步相对收益放大(§4.2),两项互为放大器。
- 资源面串行必要:两者都吃引擎改动 + spec-check/质量腿 GPU 验证带宽,同一验证队列,不能真正并行烧钱。

**推荐排期**(与 SKILL.md 既有判决一致,不重开):

1. **T4-P0 去假 barrier**(无风险;先等 timeline_probe 校准阈值)
2. **D1/D2 kernel 几何**(主杠杆;D2 sparse 已落地在 A/B,commit 6706be6aa)
3. **T4-P1 double-buffer**(本项硬前置,d2Keep 义务)
4. **单同步本件**:点火条件 =(a) D1/D2 落地后重测固定税占比 ≥7%;(b) defer-repair 或 hidden-injection 有结论;(c) EFPROF/哨兵数据齐;(d) 第一刀(§6.3)判胜。**在此之前不点火;若 (a) 或 (d) 不成立,正式关闭并写回 SKILL.md。**

---

## 6. 风险清单与最小落地切片

### 6.1 风险矩阵

| 风险 | 破坏面 | 缓释 |
|---|---|---|
| host consume 与在飞 GPU 竞读 unified buffer(argmax/fk/margins/taps) | byte-identity + 非确定性 | T4-P1 double-buffer 先行,argmax/fk/margins ping-pong 拷贝进 epilogue(d2gate-race-audit §d 义务) |
| verify ring 跨 cycle 覆盖(rollback 读 vs 下一 verify 写) | rollback 正确性 | ring 分代 double-buffer;v1 先用"rollback 延迟到 wait 后"保守形态 |
| GPU accept 与 host 校验不一致 | 正确性锚 | fatal 停机,不容错运行(nano 同款) |
| 形状静态化的 mask 行污染 draft 状态 | draft 质量(非 byte-id) | mask 行的 KV/conv 写必须不可观察到 commit 路径;nano 用 ring_cap 几何保证,我们需等价审计 |
| EMAK/D-cut 与固定链长上限的语义漂移 | 调度策略(影响收益归因) | 链长上限 = 预算,max_block 内 mask;EMAK tier 只改预算不改形状 |
| `_dyn` 化 kernel 参数读错相位 | byte-identity | spec-check 逐位门禁 + 重放非确定性检测;逐 kernel 灰度 env-gate |
| CB 多 slot 下 padding 浪费 × batch | 收益反转为负 | pipeline 编排限定 solo/小 n_spec 主工况,CB 路径保持现状显式分叉(t4 §7 同款) |

### 6.2 mock 测试矩阵扩展需求

现有矩阵(mock 82/82 等)覆盖 rollback/ring/SWA wrap 语义。新增:

1. **跨 cycle 状态代际**:cycle k 的 rollback 与 cycle k+1 的 ring 写交错,全部 partial-accept 位置 × accepted ∈ [0, nd] 组合(复用 INK_TEST_DSPARK_ERRATICS 注入机制);
2. **pipe_state 一致性**:host 重算与 GPU accept 在每个注入拒绝点的一致性证明(含 accepted=0、accepted=nd、bonus=stop-token 边界);
3. **mask 行不可观察性**:mask padding 行对 dsp_ctx/KV/conv state 零污染的读取审计型测试(不是输出对比);
4. **非确定性重放**:同输入 8 次重放逐位相同(竞态指纹);
5. **vsl 映射域**:crop-space argmax 与 original-id draft 比较,vsl active/inactive 两路。

### 6.3 最小落地切片(独立验证收益的第一刀)

**第一刀:draft 与 verify 合入同一 command buffer,不做 acceptance GPU 化、不做 propose 入 CB。**

- 内容:draft forward 与 verify forward 编进同一个 CB 顺序执行;verify 的 b_tok_ids 由 copy kernel 从 bd_tok_chain 填充(draft 永远起草 max_d,verify 行数用 host 已知的 nd——形状仍是 host 常数,合法)。消灭 S1/S4 之间的一次往返。
- 收益:仅 draft sync 税 ~0.8-1.3ms/cycle,**预期 +1-2%**——小,但工程量 2-3 天,且**构造性 bitwise(copy kernel 无算术)**,验收成本最低。
- 判别:若实测 <+0.5%(spin 命中使往返税本就近零),**整个方向按 §4.3 关闭**——花 2-3 天买决定性的 go/no-go 证据,比直接投 2-3 周便宜一个数量级。
- 不做:acceptance GPU 化、`_dyn` 化、跨 cycle 重叠——那是第二刀,只在第一刀判胜后 justified。

**第二刀(条件触发)**:ink_accept_prepare + host 交叉校验 + propose(k+1) 入 CB 尾部。这才是收益主体(host consume 重叠),也是工程量主体,且必须在 T4-P1 double-buffer 落地后开工。

---

## 7. 引用速查

- 同步原语:engine/metal/src/mtl_rt.mm:459-533(run_graph/spin)、:504(barrier)、:590-643(run_graph_seg)
- cycle 编排:ink_serve.h:2100-2520(solo chain)、:2563-3060(merged verify)、backend.mm:193-289(rollback)、:914-960(draft)、:963-1140(fused tree)
- draft device 输出:runner.h:4562(run_graph)+ bd_tok_chain device 链(:4556-4584)
- repair forward:ink_serve.h:2442-2520/2997-3030;defer-repair 实验同处
- costscan 成本曲线:SKILL.md 2026-12-04 17:00 §3(verify_ms[1..7] = 53.0..121.8ms)
- nano 机制:nanoattention-pipeline-anatomy.md Q1(四段编排 dflash2.zig:1771-1805)、Q2(hidden-injection 免 repair)、accept kernel dflash2.metal:952-976、交叉校验 dflash2.zig:1849-1852、concurrent encoder metal.m:607-620
- 反面证据:survey-wave42.md L72(single-sync 在 nano 自家 bench 无提速)、L86(CB padding 浪费);teardown §1(v0.3.4 只贡献 +1.6%)
- 目标函数:mzk-gap-attribution.md(verify 边际 8.25 → 5.7ms/row 物理字节线);dspark-acceptance-gap-analysis.md §3(3-5ms 目标与 ROI 账)
