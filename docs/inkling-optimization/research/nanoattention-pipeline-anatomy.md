# nanoattention spec-pipeline 解剖(供 strata ink_serve.h 复刻)

代码源:~/dageno-modelbench/refs/nanoattention @ f90a5e8(v0.3.4+1,2026-11-30)。
所有行号对应该 commit。核心文件:`src/mega/dflash2.zig`(host 编排)、
`src/mega/dflash2.metal`(GPU kernel)、`src/metal.m`(Metal 提交层)、
`src/mega/exec.zig`(trunk engine)。
**结论先行:nanoattention 没有 dsp_ctx repair forward 这个概念——它的 draft 不消费
token 序列而是消费 trunk hidden state,correction 信息在 verify 行内天然免费存在,
partial accept 后 trunk 侧 rewind 只是逻辑指针回退,从不重算任何东西。**

## Q1. single-sync 结构:一个 command buffer 里的四段编排

### 编排顺序(dflash2.zig:1771-1805)

```
1. target.forwardAsync(block[0..verify_size], 0)   // :1778  trunk verify,异步编码不等待
   └─ capture 把 verify 各行的 trunk hidden state 复制进 capture_buf(:1775-1776)
2. split_count = gpu.pending(ctx)                  // :1781  记住 verify 占几个 command buffer(计时用)
3. df_accept_and_prepare(32 线程单 kernel)         // :1796  GPU 侧 acceptance
4. commitContext(ctx, verify_size, false)          // :1799  draft KV commit(盲目提交全部 verify_size 行!)
5. self.ctx_pos = old_ctx_pos                      // :1800  host 侧把 draft 位置记帐**回滚**,让 GPU 侧自己决定真实位置
6. proposeCore(..., use_pipe_state=true, ...)      // :1801  下一 block 的 draft proposal,全部 kernel 从 pipe_state 读位置/anchor
7. finishWaitSplit                                 // :1805  **全程唯一一次 host wait**
```

### accept 计数在哪决定、形状问题怎么解决

**GPU 决定,CPU 只校验不决策**。`df_accept_and_prepare`(dflash2.metal:952-975)
是单线程 kernel(tid!=0 直接返回,:959),它在 device 内存里:
- 逐行比较 trunk verify 的 argmax(`target_arena[p.x + acc*p.xs]`)与上一轮 draft
  proposal(`prev_out_tokens`,:961-965);
- 写出 `pipe_state[0..3]` = {下一 draft 位置 pos+kept, bonus token, acc, kept}(:969-972);
- 把 bonus token 写进 draft 的输入 token 槽 `draft_arena[p.y]`,其余位置 pad mask token(:973-976)。

**关键设计:下一个 cycle 的 batch 形状是静态的,根本不需要知道 accept 数**。
- verify batch M = verify_size 在每 cycle 开始时由 host 选定(D-cut,见 Q3),
  verify forward 本身就是固定形状;
- draft proposal 的形状是 compile-time 常量 `max_block`(:1801),`df_accept_and_prepare`
  已经把位置 1..max_block-1 pad 成 mask_token_id(:974-975),`pipe_state[0]` 告诉所有
  `_dyn` 后缀 kernel 真实的 ctx_pos 和 rope 相位(`df_rmsnorm_rope_dyn` metal:1028-1040
  从 `pipe_state[0]` 读位置而不是常量参数);
- 被 mask 的 draft 行照常参与计算,结果进 `df_select_path_dyn` 时无效——
  **浪费的是 draft 侧的少量算力(draft 很小),换来零 host 往返**。
- host 醒来后(:1818-1822)用同样逻辑在 CPU 重算 acceptance 并与 pipe_state
  **交叉校验**(:1849-1852 `PipelineStateMismatch` 即报错)——正确性锚在 CPU,
  GPU 侧决策只是性能投机;不对就 fail,不是静默错。

**没有 indirect dispatch、没有 MTLCounter、没有延迟一拍**。秘诀是接受"形状静态化 +
device 侧数据流"而不是"形状动态化"。

### Metal 层的支撑(metal.m)

- `fm_d2_dispatch` + `FM_D2_CONCURRENT`(metal.m:607-620):`MTLDispatchTypeConcurrent`
  encoder,dispatch 间不自动插 barrier,只有显式 `FM_D2_BARRIER` 才排序
  (metal.m:519 `memoryBarrierWithScope:MTLBarrierScopeBuffers`)。
  verify 与 draft 的 kernel 因此可以在 GPU 上重叠执行,数据依赖靠 kernel 间的
  arena/pipe_state 读写顺序自然满足(同一 encoder 内 dispatch 顺序即提交顺序,
  concurrent 只放开无依赖 kernel 的并行)。
- 计时拆分:`finishWaitSplit`(metal.m:606+)按 split_count 把 GPU 时间拆成
  verify 段和 draft 段,喂给 D-cut 的成本模型(见 Q3)。

## Q2. correction-token feed:为什么他们没有 repair forward

**因为 draft 的输入不是 token 序列,而是 trunk hidden state**。

- verify forward 时 capture 机制(dflash2.zig:853-865 `makeCapture`)把 trunk 各层
  关键 hidden 复制进 `capture_buf`(:1775);
- `commitContext`(:1036-1050)把 capture 的行经 `fc` 投影压缩后写入 draft KV ring
  ——draft 的"context"是 trunk hidden 的压缩序列,token id 只在嵌入 anchor 时用一次。

**correction 信息为什么是免费的**:partial accept 时,verify batch 行 r 的 hidden
state 只依赖 token ≤ r(causal),而前 `kept` 行的 token 全是正确接受的——所以
capture_buf 里前 kept 行**本来就是正确的 correction 后的 trunk state**,包括
bonus token 位置(verify 的最后一个正确行产出的下一 token 分布)。被否决行的
hidden 在 capture_buf 里存在但永不被使用——因为 commitContext 的真实提交量由
accept 后的位置记帐决定。

**trunk 侧污染处理**:`target.rewind(pos_before + kept)`(:1848)——纯逻辑指针回退。
exec.zig:1011-1027 rewind 的注释点破机制:
```
/// Logical reset: positions >= 0 are rewritten before any read, and conv
/// reads of negative positions are zeros, so stale rows are never observed.
```
KV cache 里被否决行的物理数据**不擦除**——下一 cycle 的 verify 直接覆写同一位置
(position 语义保证先写后读)。滑窗模型的 ring 结构让这个问题自然消失。
约束:rewind 距离 ≤ batch(:1019),且 recurrent state 不支持 rewind(:1013)——
Inkling 的 conv state 类 recurrent 态在他们的设计里用"重写先于读"规避。

**对照我们的 dsp_ctx repair**:我们的 drafter 用 token 序列重放修正被污染的 draft
状态,所以要一次 M=1 repair forward。nanoattention 的 DFlash2 架构里根本不存在
"被污染的 draft token 序列状态"——draft KV 全部由 trunk hidden 派生,trunk hidden
的正确性由 causal attention 天然保证。**repair forward 是 token-replay drafter
架构的税,hidden-injection drafter 不交这个税**。这正是 incoai/DFlash2 schema
的设计意图,也印证我们 DFlash2 复训路线的正确性。

## Q3. D-cut 在线 verify 深度(dflash2.zig:177-274)

runtime 决策链:

**选择(selectVerifyLen :198-225)**:对候选 r ∈ [r_min, max_len]:
- utility: `util[r] = Σ_{k<r} surv[k]`,`surv[k] = surv[k-1] · c_k^γ`——
  c_k 是 draft selector 输出的第 k 个 proposal token 置信度,γ 是校准指数;
- cost: `cost[r] = draft_ms + verify_ms[r]`——verify_ms 是逐行数成本表;
- 取 `argmax_r util[r]/cost[r]`(:218-223)。直觉:置信度衰减快就少验证几行,
  避免为低概率接受的尾部支付 verify 算力。

**成本表在线拟合(observe :227-260)**:
- 每 cycle 实测 verify_ms[r_idx] 用 EMA α=0.25 更新(:245-246);
- 单调性约束:行数多成本不得更低(:247-258 前后双向 clamp 0.15ms 间隔);
- 首次用 default_verify_ratios {0.598, 0.710, 0.780, 0.838, 0.887, 0.941, 0.974, 1.000}
  (:178)按实测一次 verify 成本外推全表(:233-238)——**冷启动只需一次测量**。

**γ 在线校准(:261-272)**:比较预测接受数(用当前 γ 前向模拟 survival)与实测 acc,
`γ ← γ·exp(0.08·err)`,clamp [0.25, 4]。γ>1 表示置信度系统性高估(生存曲线衰减快),
γ<1 低估——这是 selector 校准误差的在线纠偏,不需要重新训练。

**数据源**:置信度在 propose 阶段由 selector 网络计算(df_top16_part/merge +
df_select_path,dflash2.zig:1541-1560),readDraftOutput(:1162-1176)随 token
块一起读回 host(dcut 决策在 host 侧做,因为它只影响下一个 verify 的**形状参数**,
而形状本来就是 host 决定的)。

注意 D-cut 与 pipelining 的交互:pipeline 路径里 D-cut 的 verify_size 选择发生在
**上一 cycle 结束后**(用 prefetch 的 conf, :1858),非 pipeline 路径在 propose 后
(:1741-1743,1761-1763)。

## Q4. 早 flush(exec.zig:1203-1205, 1283-1294)

机制简单:`early_on = (T ≤ 8 and trace == null and tap == null and concurrent_scratch)`
(:1203),编码过程中数 dispatch,到 **100** 个第一次 flush(`gpu.flushAsync` =
commit 不等待,metal.m fm_d2_flush_async)、到 **600** 个第二次(:1284-1293)。

省的同步:**CPU 编码后半段 kernel 时,GPU 已经在执行前半段**。没有它,整个 forward
的所有 kernel 编码完才提交,GPU 在编码期间空转(或 CPU 在 GPU 执行期间空转——
单 command buffer 模式下两者必居其一)。这与 single-sync 不矛盾:flush 只是提前
commit,host 仍然只在 finishWaitSplit 处等一次。省的是 **GPU 空闲 bubble**,
不是 host 往返。约束:tap/trace 打开时禁用(测量语义需要完整 buffer)。

另有 gpu.zig 层的 `commitAsync/reap/spin` 家族(gpu.zig:256-300)支撑 d2_gate
模式(exec.zig:4048-4110):非 spec 的普通 decode 用"下一 token forward 提前编码到
shared-event gate 后"的方法重叠相邻 token——d2GatedForward 把 pos+1 的 forward
编码在 gate 后面 commit,host spin 等设备内存里的 argmax sentinel 被改写
(:4096-4108),命中即省去下一次编码时间。这是 non-spec decode 的流水线化,
f90a5e8 新增了 arena hazard 防护和 redos/stall 自动禁用(shouldDisableD2Gate
exec.zig:4066-4069:redo ≥2 或连续 3 次慢于 1.45x 非门控则关闭)——**自适应关闭
逻辑本身值得抄:性能投机必须有失败计数器和回退**。

## Q5. 资源共享与 verify 形状

- **arena 分离**:trunk 与 draft 各有自己的 arena 和 KV ring(commitContext 里
  k_ring/v_ring 是 draft 私有,:1057-1120);共享的只是 capture_buf(trunk 写、draft 读)
  和 pipe_state/出 token 缓冲。无统一 KV arena。
- **同一 command buffer**:是的——verify trunk forward、accept kernel、commit、
  propose 全部编码进同一批 command buffer(早 flush 可能拆成 2-3 个,但都在
  finishWaitSplit 一次等待内)。
- **verify 形状**:**chain 不是 tree**。DFlash2 是 block parallel drafter:
  一次 propose 出 [anchor, d0..d_{B-1}] 单链,verify 把这 B 行当普通 batch 并行
  forward,逐位比较第一个 mismatch 截断。没有 EAGLE 式树注意力、没有 tree mask。
  selection 由 df_select_path 的 selector 网络完成(top-16 candidate + successor
  打分,dflash2.zig:1541-1560),但输出的仍是单链 block。
- trunk verify 的 capture 与 forward 同 kernel 流内联(makeCapture 配置后
  forward 内部复制,:1775-1778),无额外 pass。

## strata 复刻清单(按工程量排序)

| # | 项目 | 工程量 | 预期收益 | 备注 |
|---|---|---|---|---|
| 1 | **verify 行数静态化 + mask padding 替代动态形状** | 小(1-2 天) | 消除"accept 数决定下轮形状"的 host 依赖,是后面所有 pipeline 化的前提 | 我们 verify 行数已经是 host 决定的常数,真正要做的是 draft proposal 侧形状静态化 + mask_token 无效行机制 |
| 2 | **D-cut 在线 verify 深度(DCutState 移植)** | 小(2-3 天) | wave40 已判 ADOPT-candidate:acceptance-加权成本 -10% 门;置信度我们 selector 已有 | 照抄 dflash2.zig:177-274 全部公式;γ 校准和成本表单调性约束都要,少一个都会退化 |
| 3 | **早 flush(dispatch 阈值 100/600 分段 commit)** | 小(半天) | 消除编码期 GPU 空转;对 kernel 数多的 trunk(我们 48 次 visit)收益比例更大 | 零风险:纯提交层改动,语义不变;tap/trace 时要禁用 |
| 4 | **GPU 侧 acceptance kernel + pipe_state** | 中(3-5 天) | 消除每 cycle 的 acceptance 回读阻塞;但与 #1 联用才完整 | 单线程 kernel 极简(23 行 metal);pipe_state 需要 draft 全部位置相关 kernel 加 `_dyn` 变体——工作量在 roping/position 类 kernel 的改造 |
| 5 | **finishWaitSplit 式分段计时** | 小(半天) | D-cut 成本模型的输入;没有它 #2 是瞎拟合 | metal.m:606+ 模式,按 split_count 拆 GPU 时间 |
| 6 | **draft 侧 hidden-injection 重构(去 token-replay)** | 大(架构级) | **消除 dsp_ctx repair forward——每 cycle 省一次 M=1 trunk forward** | 这是治本:我们的 repair 是 token-replay drafter 的税。DFlash2 复训路线已经在走这条;若复训成功,repair forward 自然死亡,不需要单独工程 |
| 7 | **rewind 逻辑指针化(不擦物理 KV)** | 中(2-3 天) | 消除 partial accept 后任何重写/重算成本 | 前提:position 语义严格先写后读;recurrent/conv state 不支持 rewind 的约束要先解决(exec.zig:1013 他们也回避了) |
| 8 | **性能投机失败计数器 + 自动回退** | 小(1 天) | 防止 pipeline 化在病态输入下退化 | shouldDisableD2Gate 模式(exec.zig:4066-4069):redo/慢速 streak 计数,超阈值自动降级非投机路径 |
| 9 | **d2_gate 式 non-spec decode 重叠** | 中(2-4 天) | no-spec 路径的 token 间流水线;spec 路径之外的保底收益 | 独立项目,与 spec pipeline 无关,但同一套 commitAsync/spin 基础设施 |

**对 repair-forward 消除的核心判断**:#6 是唯一治本路径,但它本质上是 drafter
架构选择(DFlash2 hidden-injection)而非工程优化——**好消息是我们已经在这条路上**。
短期内 #1/#4/#7 组合能把 repair forward 的触发频率和成本压下去:即使保留
token-replay drafter,partial accept 后 trunk 侧 rewind 逻辑化(#7)已经能省掉
我们对 trunk 状态的重复计算,draft 侧的 repair 仍需要但变成纯 draft 成本(小模型)。
**建议优先做 #3(早 flush)+ #5(分段计时)+ #2(D-cut)——三件零架构风险的事,
然后以 #1/#4 为目标重构 spec 循环的 host 编排。**

## 引用速查

- 单 sync 编排:dflash2.zig:1771-1863
- GPU acceptance kernel:dflash2.metal:952-976
- pipe_state 消费例:df_rmsnorm_rope_dyn dflash2.metal:1028-1040
- 交叉校验:dflash2.zig:1849-1852
- commitContext(hidden-injection):dflash2.zig:1036-1145
- rewind 逻辑化:exec.zig:1011-1027
- DCutState 全部:dflash2.zig:177-274
- 早 flush:exec.zig:1203-1205,1283-1294
- concurrent encoder:metal.m:607-620;barrier metal.m:519
- finishWaitSplit:metal.m:606(fm_d2_finish_split)
- d2 gate non-spec 重叠:exec.zig:4048-4110
