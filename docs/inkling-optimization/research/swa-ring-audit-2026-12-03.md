# Inkling-2-Mini Metal 引擎 SWA ring 环绕边界 + 投机回滚 正确性终审

**审计对象**: `~/dageno-modelbench/strata-fork` @ `e5305bf6`(branch `inkling-metal-opt`)
**文件**: `engine/src/inkling2/metal/ink_metal_ops.metal` / `ink_metal_dspark.metal` / `ink_metal_runner.h` / `ink_metal_backend.mm` / `ink_metal_common.h`
**性质**: 只读代码审计,未做任何修改,未跑 GPU 实验。行号为上述 checkout 实测。
**对照物**: TrevorS/llama.cpp-inkling2 #19b277a —— free-list 分配器 + 回滚后写头归零导致的"写错 cell"。

---

## 判决一览

| # | 问题 | 判决 |
|---|------|------|
| 1 | KV 写路径是否纯位置函数 | **安全(是,100% 纯函数)** |
| 2 | SWA attention 读窗口/mask 在 wrap 边界是否正确 | **安全**(依赖 stride−win 余量不变量,见下) |
| 3 | 投机回滚后 stale KV 行是否会被读到 | **安全(主模型)/边界腐蚀(DSpark,见 Q5)** |
| 4 | swa_span_cap 的语义 | **是已知边界的正确缓解**,并非未爆弹 |
| 5 | DSpark context ring 回滚 | **性能级隐患(非输出正确性)**,stride=win 零余量 |
| 终 | seeded-sampling identity harness 优先级 | **可降级为 P1**(理由见总结论) |

---

## Q1 写路径:KV 写入是否 100% 由 pos 的纯函数决定 —— 判决:安全

**证据(全部四条写入路径逐一核对)**:

1. **普通 store** `ink_kv_norm_store_f16`(ink_metal_ops.metal 822-855):
   - 837 行 `const int kpos = is_swa ? (pos % kv_stride) : pos;`
   - `pos` 直接来自 `pos_buf[m]`(835 行),`slot` 来自 `slot_ids[m]`。无任何 seq-local counter、无 write-head 状态。
2. **QKVR fused 内嵌 store**(ink_metal_ops.metal 963-966):逐字相同 —— 965 行 `const int kpos = is_swa ? (pos % kv_stride) : pos;`,`pos = pos_buf[m]`(964)。
3. **tree commit** `ink_kv_tree_commit_f16`(ink_metal_ops.metal 2265-2297):
   - 2282 行 `kpos = is_swa ? (pos % kv_stride) : pos`,其中 `pos = anchor_pos + i`(2281)。`anchor_pos` 是 host 传入的常量(runner.h 4489 行 `mtl::Arg::V(anchor_pos)`),`i` 是 grid 索引 —— 仍然是位置的纯函数。
   - tree verify 期间草稿 KV **根本不写主环**:tree 节点 KV 进 scratch `tree_k/v`(按 node 索引,ops.metal 2261 行注释),只有被接受路径经 commit 写入主环。被拒绝的 tree 节点从未触碰主环 —— 比 linear verify 更干净。
4. **DSpark context store**(ink_metal_dspark.metal 97 `const int kpos = pos % kv_stride;`、1020 `kpos = (anchor_pos + i) % kv_stride`):同样纯位置函数。

**全代码库核查**: `write_head`/`wpos` 等状态变量在 KV 索引路径中**不存在**(grep 命中均为语义化读循环变量)。`pos_buf` 的值完全由 host 侧 decode 驱动决定(`st.pos[i] = anchor_pos + i`,backend.mm 893/979/1091),回滚不改写任何索引状态 —— 因为根本就没有索引状态。**llama.cpp-inkling2 19b277a 的故障机制(free-list cell 池 + 隐式写头)在本引擎结构上不存在,初审结论成立。**

**两个非投机写路径也核对过**:
- **LoopBridge fold**(runner.h 1234-1329):SWA 环做的是 **逐行同 index 拷贝**(pass-1 ring → pass-0 ring,`push_copy_bytes(kv_k[v1], o1, kv_k[v0], o0, ring_bytes)`,1278-1287 行),不重排、不换行号,仍是位置保持变换;一次性发生在 prefill→decode 边界,之后不再触发。
- **kernel 内无 aliasing 自洽性检查**:写哪行完全由 host 喂入的 pos 序列决定 —— 因此"批量并行写"的正确性转移给 host 侧的 span 纪律(见 Q4),这一点审计中重点验证过。

---

## Q2 读路径:窗口逻辑是"绝对位置遍历 + 行号取模" —— 判决:安全

**机制确认**:既不是 (a) 也不是纯粹的 (b),而是:

> 按**绝对位置 k** 遍历 `[max(0, qpos − swa_win + 1), qpos]`,用 `k % kv_stride` 映射到环行。

证据:
- `ink_relpos_sink_gqa`(ops.metal 1197/1209):`k_start = max(0, qpos - swa_win + 1)`,`k_end = qpos + 1`,循环 `for k in [k_start, k_end)` 步进,`kidx = (k % kv_stride)`。
- `ink_relpos_gqa_splitk`(ops.metal 1302/1315)、attention-tap 变体(1747/1753)、tree prefix scan(2347/2363 `k_hi = anchor_pos`,恰好不含 tree 节点 —— tree 祖先走 scratch+anc_mask 独立通道,2403-2448):完全一致。

**stale 行排除靠什么?** 不是代际标记,也不是位置比较(环上无 position tag),而是三条结构性不变量:

1. **窗口上界 k ≤ qpos**:任何查询永远不读比自己 pos 大的 key —— 未来/未提交的位置天然不可见。这直接回答了 Q3 的核心:pos 1021/1022 的 stale 行在 query pos=1020 的窗 `[997, 1020]` 之外,**不是因为被 mask,而是循环边界根本不会走到那里**(k 是绝对位置,k=1021 > k_end-1=1020)。
2. **stride ≥ win + 余量**:同一窗口内任意两个绝对位置距离 ≤ win−1 < stride,不可能映射到同一行 —— 窗口内每行恰好一个合法所有者(ops.metal 1800 行注释原文: "since hi - lo <= swa_win <= ring, coverage is exactly k in [lo,hi) residues")。跨 wrap 边界的窗口(如 pos=1200 窗 [177,1200])因此逐行无歧义。
3. **写覆盖时序**:写绝对位置 q 会覆盖环行 q%stride 上属于 q−stride 的旧数据;该行被再次读到的时刻是查询窗口含 q−stride 时,要求 `qpos' ≥ q−stride+win`……形式化展开(关键推导):

   - 设写 q 覆盖行 r,旧数据所有者 k₁ = q − stride。查询在 qpos' 读到 k₁(作为窗口成员)要求 `qpos' − win + 1 ≤ k₁ ≤ qpos'`。
   - 正常单调推进下查询都在写之后发生:`qpos' ≥ q` 时,`k₁ = q − stride ≤ qpos' − win` ⟺ `stride ≥ win`,**k₁ 已在窗口左缘之外(含 stride=win 的边界,因为窗口是闭区间 [qpos−win+1, qpos],宽度 win)**。
   - 即:**只要 stride ≥ win,任何一次写入覆盖掉的旧数据,在覆盖发生的同一时刻已经退出所有未来查询的窗口**。余量 stride−win 不是正确性必需,而是给"并行批内乱序"和"投机提前写"(Q3/Q4)买的保险。

**结论:pos ≥ 1024 后跨 wrap 边界的窗口逻辑正确**,前提是 stride ≥ win 不变量成立。需要警惕的缺口:`STRATA_INK_SWA_RING` 环境变量允许手工把 ring 压到 `v >= win`(runner.h 633-636),即允许 stride=win 零余量配置 —— 对无投机的纯 decode 仍安全(上述推导含等号),但会使 Q3 的投机场景退化为 DSpark 同款隐患(Q5)。建议在文档中标注或把下限抬到 `win + max_batch`。

---

## Q3 回滚场景:pos=1020 全拒情形逐步推演 —— 判决:安全(默认配置)

按题设构造(注意:**默认 stride 不是 1024**;win=1024(common.h 134)时 stride = 1024+max(max_batch,64) 再 64 对齐(runner.h 629-638),典型值 1088;STRATA_INK_SWA_RING=1024 时才是 1024。以下用 stride=S 一般化,结论对任意 S≥win 成立):

1. 草稿 verify 批写入 pos 1020/1021/1022 的 KV 到环行 1020%S/1021%S/1022%S(linear verify 是写完整个批,含将被拒的 token —— backend.mm 977-1002,`forward_batch` 一次执行,`restore_verify_step` 只恢复 ShortConv/f_rnn,**不动 KV 环**,runner.h 1447-1470)。
2. 回滚至 pos 1019。此后第一个 forward 是 query pos=1020:窗口 `[1020−win+1, 1020]`。**k 循环上界是 1020 本身**,pos 1021/1022 对应的环行只在 k=1021/1022 时才会被读到 —— 而这两个 k 不在窗口内。环行 1021%S 上残留的被拒数据**与该窗口无关**(它不是 k=1021 的数据就不可能被当成 k=1021 读到;它也不是任何合法 k∈[997,1020] 的所有者 —— 除非跨 epoch 别名,见下)。
3. 跨 epoch 别名检查(wrap 区):环行 1021%S 的合法当前所有者是绝对位置 1021−S(若 S=1088,不存在,因 1021<S;若 S=1024,亦不存在)。**关键:被拒写入覆盖的是否是"未来还需要被读的合法数据"?** 被覆盖行的旧所有者 k₁ = q−S(q 为被拒位置)。由 Q2 推导,k₁ 在 q 被写入的同一时刻已退出所有窗口,且由于 stride−win ≥ 64 > j ≤ 8(投机批最大长度),k₁ 距当前窗口左缘还有 ≥56 个位置的余量 —— 即便考虑"重新 decode 的查询 pos 会重走 [P+1, q) 区间",这些查询的窗口左缘也到不了 k₁。**形式化:重解码查询 qpos' ∈ [P+1, q),读到 k₁ = q−S 要求 qpos' −win+1 ≤ q−S ⟺ q−qpos' ≥ S−win+1;而 q−qpos' ≤ j−1 ≤ 7 < 64 ≤ S−win+1,不可能成立。∎**
4. 重写:正确 token 写 pos 1020 覆盖环行 1020%S,**写入发生在同一 forward 的 attention 之前**(sconv/store 在 dispatch 序中先于 attention,且 KV store kernel 与 attention kernel 之间有 barrier —— 批内 token 互相可见是设计前提,chunked prefill 依赖它)。不存在"attention 读到覆盖前的旧 1020"的窗口期。

**结论:题设场景无任何一个 forward step 会扫到 stale 行。mask 确实由绝对位置语义实现(循环遍历绝对 k,上界 qpos),而非环行号比较 —— 这正是它安全的原因。** 该结论对 linear verify、tree verify(scratch+commit)、copy-proposal verify 三条路径一致成立;tree 路径更强(被拒节点从不写主环)。

**残留风险点(不改变判决,但应知晓)**:以上推导假设"同一 slot 的 pos 序列单调且连续"。若上层 host(ink_serve)在 slot 复用时从非零 pos 续写、或 checkpoint 恢复后 pos 序列与环内容不对应,不变量会被外部破坏 —— 但这属于上层契约,引擎内 `save/restore_prompt_checkpoint` 已按 swa ring 快照/恢复对齐(backend.mm 244-293)。`reset_slot` 只清 ShortConv 不清 KV 环(runner.h 1200-1217)也是安全的,前提是复用 slot 的新序列从 pos 0 完整重 prefill —— 重新 prefill 会先写后读覆盖一切可见行。此依赖链建议在上层文档中显式化。

---

## Q4 swa_span_cap 的语义 —— 判决:已知边界的正确缓解

**定义**(runner.h 227/639):`swa_span_cap = (swa_ring > win && swa_ring < max_ctx) ? (swa_ring − win) : 0`,典型值 64。

**它解决什么问题**(backend.mm 457-476):**单批并行写入的环内自别名**。一个大 prefill 批内所有 token 的 KV 写在 GPU 上无保证顺序。若批内位置跨度 hi−lo+1 > stride−win,则批内靠后的位置 p₂ 与靠前查询 q 窗口内的某个 k₁ 可能满足 p₂ ≡ k₁ (mod stride):p₂ 的写会抢在 q 的 attention 读之前/之中覆盖 k₁ 的行 —— 同一批内部 corrupt。切片上限 stride−win 保证批内任意两个位置距离 < stride−win,从而任意写入位置与任何窗口成员位置不可能同余(推导同 Q2,把"未来写"换成"批内并发写")。

**它的语义恰恰确认了我们推导的正确性边界**:作者已经知道"写入领先于读取超过 stride−win 个位置即腐蚀"这条规则,并为 prefill 做了防御。它**不暗示存在未爆的正确性炸弹**;相反,它是把同一不变量应用到并行批场景的措施。投机验证批 M≤8 ≪ 64,天然落在 cap 内,无需额外防护。HIP 后端有同名逻辑(ink_hip_backend.hip.cpp 命中),跨后端一致。

---

## Q5 DSpark context ring —— 判决:性能级隐患(非输出正确性)

**事实**:
- drafter layers 0/2 是 SWA,`dsp_kv_stride = min(max_ctx, dspark_swa_win)`(runner.h 870),`dspark_swa_win = sliding_window_size + 1 = 1025`(common.h 323/170)—— **stride == win,零余量**,没有主模型 win+64 的保险。
- verify(linear/copy)期间,dsp_ctx_kv_store 把**整个验证批**(含将被拒 token)的 context KV 写入环(dsp.metal 97,runner.h 3499-3516);回滚时 `restore_verify_step` 只恢复 `dsp_frnn`(runner.h 1466-1469),**dsp_ctx 环无人恢复**;tree 路径则是 scratch+commit,被拒节点不写环(commit 本身也是纯位置写,dsp.metal 1020)。
- 窗口(dsp.metal 217-218):`c0 = max(0, apos − 1025 + 1)`,上下文区间 [c0, apos−1],宽度 ≤ 1024 < stride —— 稳态无别名。

**隐患构造(需要 pos ≥ 1025 才触发)**:被拒写入 q=P+j 覆盖环行 q%1025,该行旧所有者 k₁=q−1025。零余量意味着 Q2 的安全推导在 stride=win 处是**边界恰好安全**(k₁ 恰在窗口左缘之外一位)——对单调无回滚 decode 成立。但回滚重解码时,查询会重走 qpos' ∈ [P+1, q) 区间:qpos' = q−1 时窗口左缘 = q−1−1024 = **q−1025 = k₁ 恰好是窗口最左成员**,而此时 k₁ 的环行装着被拒草稿 q 的 KV,正确数据要到下一步 q 被重写才恢复。**即:在 pos ≥ 1025 的序列上,每次投机拒绝后的重解码第一步,drafter 的 context attention 最左一列是腐蚀数据。**

**为什么仍然不是输出正确性问题**:
1. 本引擎所有投机路径都是 **greedy argmax 验证**(`dspark_spec_step_greedy`/`copy_spec_step_greedy`,backend.mm 846/1066;greedy 下接受规则只依赖 target 分布,草稿任意腐败都不改变最终输出);serve 侧温度采样是在投机产出之后对 target logits 做的。
2. 即使未来引入 temperature 投机采样,数学正确性只要求 q(x) 是"提出 token 时所用的同一个分布"——腐蚀的 context 只是让 drafter 变笨(接受率下降),proposal 与其概率仍然同源。
3. 后果量化:单个 context 列(1024 列中的 1 列,且是最远端、swa 衰减最强的一列)错误,且仅存在于"拒绝后重解码的第一步"这一瞬态;下一步 q 被重写即自愈。

**处置建议(非紧急)**:把 `dsp_kv_stride` 对 SWA 层改为 `min(max_ctx, dspark_swa_win + 8)`(对齐到 64 更佳),一行改动消除整个类别;或接受现状并在文档中标注"接受率在 pos>1025 且高拒绝率场景有轻微下压"。验证方法:固定 prompt 长度 >1100,注入高拒绝率草稿(如随机 token 草稿),比较有/无 +8 修复时的 accept-length 直方图(INK_ACCLOG 已有现成 histogram)。

---

## 总结论:seeded-sampling identity harness 优先级 —— 可降级为 P1

**理由**:
1. llama.cpp 19b277a 的故障类别(write-head/free-list 状态错乱)在本引擎**结构性不存在**(Q1)。我们的写路径连"状态"都没有,回滚后不存在"写头归零"这个操作 —— 不存在的东西不需要 harness 去抓。
2. 主模型 SWA 环的正确性不依赖经验观察,而依赖三条可证明的不变量(窗口上界 qpos、stride>win 无窗内别名、写入领先量 < stride−win),且每条都在代码中找到了对应的强制执行点(k_end 循环界、ring 尺寸构造、span_cap 切片)。其中唯一未被强制的是 `STRATA_INK_SWA_RING` 允许手工压缩余量 —— 这是配置纪律问题,不是 harness 能抓的。
3. 唯一实测到的真实缺陷面是 DSpark 零余量(Q5),它是**接受率/性能**问题,greedy 验证下不影响输出分布 —— 正是"greedy 逐位一致"的反面教材在这里不适用:我们不是靠 greedy 文本相同来宣称正确,而是正确性由 target-only 验证规则独立保证。

**因此**:seeded-sampling identity harness 从 P0 降为 **P1**。它仍然值得做,但定位变了 —— 不是"抓捕中的正确性炸弹",而是:
   - 对"pos 序列单调连续"这条**上层契约**的端到端回归保护(slot 复用、checkpoint 恢复、多轮对话续写这些引擎外逻辑是唯一没被本次审计覆盖的攻击面);
   - 未来若引入 temperature 投机采样/验证(非 greedy)前的必备基础设施;
   - DSpark 修复前后的 A/B 量化工具。

若资源紧张,更低成本的替代:P2 级做一个 **pos≥1025 wrap 区的 deterministic-logit 对比 harness**(同 prompt 两次,一次带强制拒绝注入一次不带,比较前 N 个 decode 步的 target logits)—— 不需要 seeded sampling 就能直接检验 Q3 的核心不变量,因为 logit 级比较不受 greedy 掩盖效应影响(掩盖的是文本,不是 logit)。建议两者都做,先后者(P2,1-2 天),前者随 temperature 投机立项时再做。

---

## 附:关键代码位置速查(便于复核)

| 主题 | 位置 |
|---|---|
| 主 KV store 纯位置写 | ops.metal 837, 965, 2282 |
| 注意力窗口(绝对 k 遍历 + 取模) | ops.metal 1197-1209, 1302-1315, 1747-1753, 2347-2363 |
| 窗内无别名注释 | ops.metal 1800 |
| tree 祖先走 scratch 不写主环 | ops.metal 2403-2448;commit 4469-4532 |
| ring 尺寸构造 win+max(batch,64) 对齐 | runner.h 628-639 |
| span_cap 批切片 | backend.mm 457-476 |
| rollback 三路径 | backend.mm 189-218;restore_verify_step runner.h 1447-1470 |
| DSpark stride=win | runner.h 870;common.h 170/323;dsp.metal 97/217-218/1020 |
| checkpoint 环快照恢复 | backend.mm 219-300 |
