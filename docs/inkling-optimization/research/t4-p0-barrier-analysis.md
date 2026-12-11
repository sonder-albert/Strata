# T4-P0 去假 barrier:逐对读写集分析与落地记录

- 日期:2026-12-05。分支 inkling-metal-opt。方法:纯静态读写集分析 + env-gated 调度重排;未改任何 kernel,未运行任何 GPU 权重进程。
- 依据:t4-single-sync-design.md §3 的方法(命题 1 的窗口语义)+ d2gate-race-audit.md 的 buffer 消费边界。
- 窗口语义(本文统一):`memoryBarrier` 排序"此前全部 dispatch"对"此后全部 dispatch";`barrier=false` 的 dispatch 加入**自上一个 barrier 以来的开放窗口**,与该窗口内每个成员并发,故免 barrier 当且仅当它与窗口内所有成员两两无 RAW/WAR/WAW。窗口成员按发行序开始(in-order issue,重叠执行、完成无序)——与 nanoattention plan.zig LaunchAccess、mzk 保序 vectorize 同一模型,也是本仓库 ctrl_cat/ctrl_gf 等既有并发组赖以成立的前提。

## 1. 候选对判定总表

| # | 候选对(设计文档 §3.2) | 判定 | 处置 |
|---|---|---|---|
| 1 | attention splitk partial 写 vs kv_store | **真依赖,保留** | splitk 读 kv_k/kv_v[vread](含本位置,gateb_deep 默认 OFF 时 vread≡visit),kv_store 恰在本 visit 写入该 ring——RAW。barrier 保持 |
| 2 | tap capture 只读旁路 | **半假:入口 barrier 真依赖,但独立串行段是假成本** | 落地:延迟发射至 attention 尾部搭 wo 投影窗口(见 §3) |
| 3 | bank copy 循环内部逐层 | **假 barrier,确认** | 落地:循环内 bi>0 免 barrier,cur→bank_out 并入组(见 §4) |
| 4 | unembed merge 树 | **真依赖,保留** | 层间 ping-pong bd_fk_a/b 复用,且 :3675 注释有 row0 fk_a 被丢的事故前科,实证门槛最高,不动 |
| 5 | (追加)qr_clip vs kv_store | **假串行,确认** | 落地:发射序重排(见 §5) |
| 6 | (追加)prefill copyA(b_cur→b_blocks) | **假串行,确认** | 落地:并入 attention 尾部窗口(见 §6) |
| 7 | (排查)kv_store vs sconv K/V | **真依赖,保留** | kv_store 读 sconv 输出的 b_k/b_v,RAW;其 barrier 不可去 |
| 8 | (排查)splitk → splitk_red | **真依赖,保留** | red 读 partial,RAW |
| 9 | (排查)htap pass-exit / lcd_h1 copy | **真依赖,保留** | copy 读上一 pass 末尾 b_cur,RAW;无更早窗口可搭(下游 copy3 立即覆写 b_cur),且皆 probe/非默认路径 |
| 10 | (排查)trace_experts topk copy | **真依赖,保留** | 读 plan 刚写的 b_topk_idx,RAW;probe-only |
| 11 | (排查)epilogue dsp ctx k/v proj + dsp_ctx_kv | **真依赖链,保留** | dsp_ctx_kv 读 k/v proj 输出;dl 间 WAR(scratch b_k_raw 复用)由 k_proj 的 barrier 正确承担 |

## 2. 关键教训:设计文档候选 #1/#2 的修正

设计 §3.2 把"attention splitk partial 写 vs kv_store"列为候选,方向反了:读写集 disjoint 的是 **kv_store 的写集与 splitk 的写集**,但危害方向是 splitk **读** kv ring(RAW,真依赖)——kv ring 正是 kv_store 追加写、splitk 按 pos 含本位置回读的同一份存储。gateb_deep(vread≠visit,实验路径)下两者才真正不相干,但默认值下必须按真依赖保留。同理 tap capture 的入口 barrier 是真 RAW(copy 读上一 visit moe_red8_sconv_add 刚 `+=` 写过的 b_cur);但"copy 独占一个串行段"是假成本——因为下游 attn_res_mix_norm 的 RAW 依赖的是 red8 而非 copy,两者本可同窗口,只是 barrier 原语表达不了选择性等待。**修法不是删 barrier,而是把 copy 移到已存在的等待窗口里搭车**。

## 3. 落地对 A:tap capture 延迟发射(DSpark visit5/23/41 + INK_HTAP)

读写集:copy reads={b_cur},writes={b_taps4[ti] 或 b_htap[slot]}。原位(visit 头)发射时它自成一段:red8 →[B]→ copy →[B]→ attn_res_mix_norm,两头各付一次 drain/refill。

证明要点:
- 值等价:b_cur 在 visit 内首次被写是 attention 尾部的 sconv4_attn_res 族(线性 `cur_buf += y` / save_block 覆写、树模式同、prefill 路径的 copyB/add 更晚);其前的 norm/ctrl/投影/sconv/qkv/attention/wo 全写 scratch(b_in3/b_cat/b_q/…/b_attn_out/b_wo_raw)。故 visit 头与 wo 投影之后读到的 b_cur **逐字节相同**;
- 并发安全:延迟后的 copy 落在 wo 投影(或 MPP 变体)所在窗口——wo_proj 写 b_wo_raw、读 b_attn_out,与 copy 两两 disjoint;sconv4_attn_res 自带的真依赖 barrier 同时排空 wo 与 copy,copy 先于 b_cur 首次覆写完成;
- 消费端安全:b_taps4/b_htap 在步内无任何 kernel 读取(仅 host 在 run_graph 返回后 memcpy),无下游 RAW 需要排序。

## 4. 落地对 B:pass boundary bank copy 组

循环结构(p_idx>0):`copy_bi(b_blocks[prelude+1+bi]→b_bank_blk[bi]) × bank_n` → `copyB0(b_cur→b_bank_out)` → `copyB1(b_prelude→b_cur)` → 逐层 dm(attn_res_mix,boff 无关)。

读写集:
- copy_bi:reads={b_blocks slot (prelude+1+bi)},writes={b_bank_blk slot bi}——跨 bi 两两 disjoint(不同槽位,b_bank_blk 容量 2 槽且不与 b_blocks/b_cur/b_prelude 重叠,:815-817 各自独立 alloc);
- copyB0:reads={b_cur},writes={b_bank_out}——与 copy_bi 读写集均 disjoint,可同组;
- copyB1:reads={b_prelude},writes={b_cur}——与 copyB0 构成 WAR(copyB0 读 copyB1 写),**barrier 保留**;
- 组入口 copy bi=0 的 barrier 保留:copyB0 需要上一 pass 末 visit 的 moe_red8 已写完 b_cur(red8 `+=` b_cur 是 RAW 源);
- 兜底:bank_n==0 时 copyB0 无组入口可搭,回退 barrier=true(代码注释处)。
- dm 与 epilogue 均自带 barrier,组内 copy 的完成被正确排序;visit 内 sconv4_attn_res 写 b_blocks slot 与 copy_bi 读源 slot 错开(block_offset=prelude_n_blocks+1),跨 pass 由 dm/copy3 的 barrier 保序。

## 5. 落地对 C:qr_clip 与 kv_store 发射重排(非 fused 路径)

原序:`sconvK(B) sconvV qr_clip(ub) | kv_store(B) | attention(B)`。kv_store 的 barrier 排空整个窗口,把 qr_clip 的尾部也算进等待——但 kv_store reads={b_k,b_v,b_slot_ids,b_pos}、writes={kv_k/v[visit]},与 qr_clip(in-place b_q/b_r,读 b_pos)完全 disjoint。重排为 `sconvK(B) sconvV qr_clip(ub) | kv_store(B) qr_clip'(ub) | attention(B)`(nofake 下 qr_clip 移至 kv_store 之后,barrier=false):
- kv_store 只需等 sconvK/V(它真正 RAW 的对象),qr_clip 尾部改为与 kv_store 重叠;
- attention 的 RAW 依赖(qr_clip 的 b_q/b_r + kv_store 的 ring)由 attention 自身 barrier 完整保留;
- 输入字节、输出字节不变——仅调度重排,按构造 bitwise 等价;
- qkvr_fuse 路径(INK_QKVR_FUSE,非默认)无此发射序列,不涉及;prefill/tree 两种 flavor 共享同一重排(disjoint 论证与 flavor 无关)。

## 6. 落地对 D:prefill copyA(b_cur→b_blocks,M≥16 单槽 prefill)

原序:attention →[B]→ sconv_attn_main(B) → commit(B) → copyA(B) → copyB(B)。copyA reads={b_cur}、writes={b_blocks[slot n_blocks]}:与 commit 上游窗口两两 disjoint;ink_sconv4_prefill_single/commit 不读 b_blocks、不读 b_cur(kernel 源码核实,ops.metal:ink_sconv4_prefill_single 仅 x_in/static/dyn/hist/y_out)。免 barrier 后 copyA 搭 attention 尾部窗口;copyB(b_wo→b_cur)的 barrier 保留——它 RAW 于 sconv 输出 b_wo,且与 copyA 构成 WAR(copyA 读 copyB 写),天然兼作 copyA 的完成排序。verify 链(M≤32 树/线性多槽)不走此路径,列为 prefill 顺面带过。

## 7. 环境开关与验收

- `INK_NOFAKEBARRIER=1` 启用全部四处(默认 OFF 时逐位等于改动前发射序;A/B 后按设计文档 §7 再议默认值)。
- 编译:ninja engine/build/inkling-mock + engine/build/inkling-mac 双树零错误(2026-12-05)。
- 门禁:python3 engine/src/inkling2/test_shared_prefix.py engine/build/inkling-mock/src/inkling2/ink_prefix_mock ——默认态 97/97 OK;INK_NOFAKEBARRIER=1 同 97/97 OK。mock 是 host 侧协议/bitwise 门禁,不触 GPU;GPU 侧 spec-check/重放非确定性检测按设计 §6 留待 eval 队列的 A/B。
- 熔断预案(预注册):若 A/B 出现非确定性失败,回退单位是单对——tap 延迟发射、bank 组、qr_clip 重排、prefill copyA 各自独立可拆(`nofake` 分支逐块移除即可),不扩散。

## 8. 存疑/未动清单(给 P1 的交接)

1. **scratch 复用链**(b_in3/b_cat/b_q/…跨 visit 串行复用):P0 按设计限域 visit 内,未动;跨 visit overlap 是 P1 double-buffer 的前提件。
2. **ctrl 链内部**(has_msgs 路径):已手工梳过(3 路并发 + fuse_norm),复核未见残余假 barrier;M>8 MPP 分支的 f32_to_f16 转换串行是真依赖链,排除。
3. **MPP attention prep→gqa_pf**:RAW,真依赖。
4. **epilogue ee/unembed 各 argmax partial→reduce**:RAW,真依赖。
5. **draft 链(dspark_draft_block8)与 commit_tree_path**:非 verify 链,出 P0 范围;静态扫过未见明显假 barrier(q/k/v proj 已并发、commit 全 barrier=false)。
6. **splitk 与 kv_store 的细粒度重叠**(kv_store 只追加当前 pos、splitk 读历史 pos 的波形级重叠):dispatch 粒度 barrier 表达不了,需 kernel 内或 seg 级手段,超出 P0 "不动 kernel" 约束,记录为否决而非遗留。
