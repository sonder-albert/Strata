# d2_gate logits 竞态审查:nanoattention `305cb37` vs strata 引擎

- 日期:2026-12-04
- 方法:纯静态源码分析,未编译、未运行任何二进制、未修改任何文件
- 参照:`/Users/sonder/dageno-modelbench/refs/nanoattention` commit `305cb375784386ae5a8ae9400118a3236a643bdf`
- 目标:`/Users/sonder/dageno-modelbench/strata-fork/engine/src/inkling2/` + `/Users/sonder/dageno-modelbench/strata-fork/engine/metal/src/mtl_rt.mm`

## 判决:SAFE(当前实现)

我方 verify 流水线是**完全 host-同步**的:不存在 nanoattention d2_gate 那种"下一个 forward 已提交进队列、host 尚未消费上一批 logits"的窗口。不存在该竞态不是因为巧合,而是结构性同步点叠加(见 §C)。**风险在于将来**:若有人把 nanoattention 式 early-commit/gated-forward 流水线移植进 `forward_batch` 或 serve 循环,`b_logits`/`b_argmax`/`bd_fk_out` 这组**单份复用 buffer** 会以完全相同的方式产生竞态——buffer 复用模式本身与 nanoattention 的 arena 一模一样,只是当前没有异步提交者去触发它。

## (a) nanoattention 竞态机制摘要(commit message + exec.zig diff)

d2_gate 下,`forward()` 返回时,**下一位置的 forward 已经编码并提交,在 GPU 侧 gate 后面等待**。于是:

1. 该等待中的 forward 与当前 token 的 logits 写入**同一块 arena 内存**;
2. gate 放开(正常推进)时,它写入的是下一个 token 的 logits;gate 放弃(patience 超时)时,kernel 提前退出但已写入 NaN/垃圾;
3. `logits()` 返回的是 arena 的**视图**而非拷贝——任何比 gate patience 慢的调用者(正在工作的 sampler、繁忙的 host),或先 settle 了 gate 再读的调用者,读到的都是错的数据。典型的 write-after-read 竞态,战场在 host 消费时机 vs kernel 覆写时机之间。

修复(`exec.zig`,+80/-15):

- `d2_logits` host 侧副本 + `d2Keep()`:`logits()` 首次被请求时,在本 token buffer 完成后、检查 `gate[1]`(等待中的 forward 的 embedding 最先拉起它)仍未置位的前提下,把 arena logits 拷到 host;若 gate 已放弃则以"无人在后面等待"的方式重算该 token 并重拷;
- `d2Settle()` = 先 `d2Keep()` 再 `d2Release()`;reset/rewind/batch-forward/重算等**不需要**保留 logits 的内部路径走 `d2Release()`(不拷贝,直接放 gate);
- 贪心 `next()` 路径零额外开销(不请求 logits 就不拷贝)。

要点:竞态成立的**前提**是 GPU 流水线里已有下一个 forward 在飞;修复的**本质**是在覆写发生前把数据搬进 host 私有内存。

## (b) 我方对应代码路径逐行对照

### b.1 我方确实有"同一份 buffer 反复覆写"的结构(与 nanoattention arena 同型)

| buffer | 写入者 | host 消费点 |
|---|---|---|
| `b_logits`(ink_metal_runner.h:857,`min(max_batch,64) x vocab_padded` fp32,一次性 alloc) | 每步 unembed(`push_trunk_linear`/`p_lin_sk6_mm8`,:3724-3746 区域)就地覆写 | :4159 `memcpy(logits_out, b_logits.ptr, ...)` |
| `b_argmax` / `b_argmax_p` | `p_argmax_prob`/`p_argmax_part*` | :4162 memcpy |
| `bd_fk_out`(fused topk 结果) | `p_unemb_topk_sk6_mm8` + merge tree | `forward_batch_cand`/`forward_batch_argmax` 逐 key 拷入 caller 的 `cand`/`out_ids`(backend.mm:790-820,689-697) |
| `bd_tok_chain` / `bd_dcut_margin` | dspark 链 kernel | `dspark_draft_block8` 尾部 memcpy `last_draft_margins`(:4473)+ 链拷贝 |
| `b_taps4` / feature history | verify forward 的 tap capture | 同函数尾部 memcpy 进 `feature_history`(:4136-4151 区域) |

**buffer 复用模式与 nanoattention 完全同型**:单份 arena、每步就地覆写、无任何 ring/double-buffer。差异只在消费时机。

### b.2 消费时机:host 读取发生在 GPU 完全排空之后、下一步编码之前

`forward_batch`(ink_metal_runner.h:1748)结构:

```
编码 ds(约 2400 dispatch,一个 MTLCommandBuffer)
  -> cx->run_graph(ds)              ; :3904 —— 死等到完成,见 b.4
  -> host 侧 memcpy:
      logits_out  <- b_logits        ; :4159
      argmax_out  <- b_argmax        ; :4162
      margins/taps/feature history  ; :4473, :4136-4151
  -> return
```

`run_graph`(mtl_rt.mm:459-533):spin <=20ms + `waitUntilCompleted`(:517),返回时 command buffer 状态必定是 `Completed`(否则 exit(5))。`run_graph_range`(:534)、`run_graph_seg`(:590,末尾 :639 `waitUntilCompleted`)同样。即:

- **T0** GPU 完成本步全部 kernel(包括最后一笔 logits 写)
- **T1** host memcpy 消费
- **T2** 调用者(serve 循环 / `dspark_spec_step_greedy`)做接受/拒绝判定、发射 token
- **T3** 下一次 `forward_batch` 被调用,才开始**编码**下一步

T0 < T1 < T2 < T3 由程序顺序严格保证,GPU 侧在 T1 时刻**没有任何在飞的 command buffer**(唯一例外见 b.4,已排除)。write-after-read 窗口不存在。

### b.3 各 verify 消费路径逐一对照

1. **merged-verify 主循环**(ink_serve.h `execute_verify_rows`,:2762 起):
   - amax 路径:`forward_batch_argmax` 在返回前已把 `b_argmax`/`bd_fk_out` 内容拷进 caller 的 `amax_ids`/`out_ids`(backend.mm:689-697 的 fused key 展开、:702-713 的 fin 检查)——此后消费循环读的是 host 内存。
   - cand 路径:`forward_batch_cand` 同样逐 key 拷进 `cand.val/idx/finite`(backend.mm:790-820)。
   - full-row 路径:`logits_buf.resize(...)` + `backend.forward_batch(batch, logits_buf.data(), ...)`(:2785-2790),memcpy 发生在 runner epilogue(:4159),**在返回之前**。
   - 消费循环(:2817-2910)逐行 `verify_draft_logits`/`sample_logits`/`amax_ids[lr]` 比较——全部读 host 副本。`INK_VERROW_DUMP` 的 top1/top1v/top2/top2v 也来自这份 host 副本。
   - **最微妙的点**:partial-accept 的 repair forward(:2900-2918)嵌在 per-slot 消费循环**内部**,它会覆写 `b_logits`/`b_argmax`——但后续 slot 读的是 verify forward 时已拷出的 `logits_buf`/`amax_ids`/`cand`(host 私有),而 repair 自己的 logits 读的是它专用的 `rlg` 副本。无交叉。
2. **单槽树/链 verify**(`dspark_spec_step_greedy` backend.mm:875-1092,`copy_spec_step_greedy` :1095-1145):`runner_.forward_batch(st, nullptr, ver_ids, err)` 返回时 `ver_ids` 已是 host 拷贝;之后的 `ver_ids[i] == tree.tok_ids[i+1]` 接受判定、`commit_tree_path`(:4498+)全在 host 内存上进行。`commit_tree_path` 的 GPU dispatch 是在判定**之后**编码的新命令,覆写的是 KV/scratch 而非已消费的 logits。
3. **drafter**(`dspark_draft_block8` :4246-4490):整条链(init -> 3层 -> unembed -> 7步 markov)一个 `run_graph`(:4471)排空后,`last_draft_margins` memcpy(:4473)、`bd_tok_chain` 拷贝才发生。DCut margin 读取同理。
4. **dflash2 IPC 探针路径**(backend.mm:884-941):`forward_batch` 返回后读 `ids[]`(host memcpy 产物)做匹配,`feature_history` 在 epilogue memcpy。同步。

### b.4 已排除的异步候选

| 候选 | 结论 |
|---|---|
| `run_graph_async`(mtl_rt.mm:561,第二队列,提交后不等待) | **inkling2 全树无任何调用点**;仅 hy4flash 使用。grep 验证。 |
| `INK_EARLY_FLUSH=N`(mtl_rt.mm:466-498) | 把编码切成多段**逐段 commit 不等待**,但 (1) 全部在**同一条 MTLCommandQueue** 上,队列保序;(2) host 仍然死等最后一个 segment 完成才返回(spin + waitUntilCompleted,:512-517)。host memcpy 依旧发生在全部 kernel 完成之后。它只是把"GPU 等 host 编码"的 bubble 前移,不构成 logits 覆写竞态。默认 off。 |
| `MTLDispatchTypeConcurrent` encoder | 步**内**并发,host 等的是整个 command buffer。步内 ping-pong 竞态(如 fused-topk merge tree)是另一类问题,且代码里已用逐层 barrier 处理(:3675 注释记录了 row0 fk_a 被丢的历史教训)。 |
| `INK_SPEC_DEFER_REPAIR=1` | 跳过 repair forward,把修正推迟到下一 cycle 的 anchor row——这是**显式放弃**本轮 repair 的 logits,由调用者知情,不是丢失消费。 |
| serve 层线程模型 | 单线程事件循环;prefill rider、coalesced pass、verify pass 串行交替,无后台 forward 线程。 |

### b.5 INK_EARLY_FLUSH 的一个理论边角(非竞态,记录备查)

early-flush 下 segment 边界处缺 `memoryBarrierWithScope`(barrier 只在 `i > seg` 即段内生效,mtl_rt.mm:490),依赖"同一队列 command buffer 严格顺序执行"的 Metal 语义。即使该语义在某种硬件上不成立,受害的也是**步内中间 tensor**;host 永远等最后一个 segment 完成才读 logits,对 host 消费侧无影响。仅记录,不要求行动。

## (c) 判决依据:为什么 SAFE

竞态的两个必要条件,我方一个都不满足:

1. **"下一个 forward 在 host 消费前已被提交到 GPU"** —— 不存在。serve/backend 全部路径都是"`run_graph` 排空 -> memcpy -> 消费 -> 再编码下一步"的严格串行;d2_gate 式的"提交后不等待、门后悬挂一个 forward"在 inkling2 没有任何对应物(`run_graph_async` 零调用)。
2. **"host 读取的是 GPU buffer 的视图而非拷贝"** —— 不存在。所有消费路径(merged-verify 三条支路、树/链 verify、dcut margins、taps)都在 forward 返回前把数据 memcpy 进 caller 私有内存;`forward_batch` 没有任何返回 buffer 视图/指针的接口。

具体同步点(可 grep 验证):

- `mtl_rt.mm:517` — `waitUntilCompleted`(run_graph)
- `mtl_rt.mm:639` — `waitUntilCompleted`(run_graph_seg)
- `ink_metal_runner.h:4159/4162` — epilogue host memcpy
- `ink_metal_runner.h:4473` — dcut margins memcpy
- `ink_metal_backend.mm:689-697` — fused topk -> host `out_ids` 展开

## (d) 风险登记:什么时候会变成 VULNERABLE

如果未来移植 nanoattention 的 d2_gate/early-commit 模式(这在优化方向清单里——"single-sync/concurrent-encoder pipelining"正是 SKILL.md 登记的未做杠杆),以下三条必须至少落地一条,且第一条最贴近 nanoattention 的修法:

1. **消费侧先拷贝后放行**:在提交下一 forward 之前,把本步的 `b_logits`/`b_argmax`/`bd_fk_out`/`bd_dcut_margin`/`b_taps4` 拷入 host(即 nanoattention 的 `d2Keep`)。注意我方是多行(M<=64)而非单行,拷贝成本 n_lg x vn x 4B(单行 800KB,8 行 6.4MB)——所以更合理的是**只拷会被消费的行**,或者:
2. **给 logits/scratch 做 double-buffer/ring**(ping-pong 两份 arena 交替),让在飞的 forward 写另一份;或
3. **利用零开销路径**:纯贪心 argmax verify 本质只需要每行 4B 的 argmax 结果,fused 路径本来就不物化 logits——流水线化时让"门后悬挂"只作用于不产生 host 消费的步。

**回归哨兵(无需新代码)**:一旦有人落地异步流水线,用现有观测手段即可探测症状——

- `INK_VERROW_DUMP` 的 `top1/top1v/top2/top2v` 来自 host 拷贝;若异步化后 verrow 行出现 `top1v` 与 `tok` 不匹配、`top1v` 为 NaN、或同一 pos 的重放值漂移,即竞态症状;
- `--spec-check`(BITWISE-EXACT 门禁)在异步化后若出现非确定性失败(同一输入多次跑结果不同),是 write-after-read 的指纹——确定性数值错误会稳定复现,竞态不会;
- `INK_ACCLOG` 的 emit-len 直方图漂移(接受率无原因下跌)是二级信号。

## 附:审查覆盖清单

- `ink_serve.h` spec 循环:coalesced pass、merged-verify(compose/execute)、单槽树/链、repair、defer-repair、EMAK/DCut/adapt governor 消费点
- `ink_metal_backend.mm`:`forward_batch`(含 slicing)、`forward_batch_argmax`、`forward_batch_cand`、`dspark_spec_step_greedy`(含 cooldown M=1 支路、dflash IPC 支路)、`copy_spec_step_greedy`
- `ink_metal_runner.h`:`forward_batch` 全文(嵌入 -> 48 visit -> unembed/topk/argmax -> epilogue memcpy)、`dspark_draft_block8`、`dspark_draft_beam_tree` 头段、`commit_tree_path` 入口
- `mtl_rt.mm`:`run_graph`/`run_graph_range`/`run_graph_seg`/`run_graph_async` 完成语义、EARLY_FLUSH 分段提交
- 未覆盖(判定为无关):CUDA/HIP/SYCL 后端(任务范围外)、vision 编码(非 verify 路径)
