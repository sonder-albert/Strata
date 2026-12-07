# fp8 KV write-layout + zero-copy rollback audit (2026-12-07) — LOON item 3 CLOSED

代码锚定审计(只读,未改代码)。回应 cb-server-v2-design.md LOON 修正项 3:
"write KV in the attention kernel's native consumption layout at insert time,
never repack on read"。

## Verdict: 两项全部 PASS — 无 repack 可消除,无重构收益

### 1. fp8 KV 写路径 = attention 消费 layout 直写,零中间态

**写**(`ink_metal_ops.metal:819-851, 906-980`):投影 kernel 在生成 K/V 的同一 pass 内
就地量化并写入 cache——`k_cache[dst_off] = ops_f32_to_fp8e4m3((kv * kfac) * (1.0f/INK_KV_FP8_KSCALE))`。
dst_off 直接落在 attention 读取的 row-major `[pos][head][dim]`(n_kv=8, head_dim=128)布局。
**不存在 fp16 中间 buffer、不存在独立的 repack/transpose pass。**

**读**(`ink_metal_ops.metal` attention kernels, ~1157-1200):`k_cache/v_cache` 以 fp8 bytes
直接从同一行读入点积;K 的反量化 scale **编译期常数折进 q 一次**(`q_sc = A.scale * KSCALE`,
乘法线性,零额外成本),V 的 scale 折进累加器。读路径零重打包。

`ink_metal_runner.h:806-845`:分配即按 dtype 定 element bytes(fp8=1B/elem),
blob save/restore 也按同 dtype 字节拷贝,跨 dtype blob 直接拒绝重compute(契约正确)。

### 2. rollback = zero-copy 确认

**KV**:rollback_slot(`ink_metal_backend.mm:199`)对 KV 不做任何字节移动——
拒绝位置的行留在 cache 中,attention 按 committed len 因果掩码不读它们,
下一次写入同地址覆盖。zero-copy 语义成立。

**ShortConv state**(非平凡部分):O(1) zero-replay 回滚经 verify ring 实现——
`restore_verify_step(slot, m_star)` 用 ring 中提交前缀的精确 post-step conv state
恢复;ring miss/组成过期时 fallback 为 **精确重放**(restore pre-verify snapshot +
重放已提交行),重放的 capture_taps 语义在注释中被论证为逐位正确。
tree commit 同样有 zero-replay 早停路径。**这不是"无快照重算"的反模式,
是 ring-hit 时 O(1)、miss 时精确重放的正确实现。**

### 3. 残余观察(非缺陷,不入主线)

- fp8 KV 用**编译期全局常数 scale**(KSCALE/VSCALE),不是 LoomKV 式逐 head 校准码本。
  per-head 校准 scale 是质量改进候选(与 LoomKV 思路同族),但属于质量线立项,
  不属于本审计的 infra 重构范围——且 SQ-10 主车道 KV 当前默认 fp16,
  fp8 KV 仅显存受压时启用,优先级低。
- SNAP conv snapshots(cut 2 已降级)结论不变:verify ring 已覆盖投机回滚,
  preempt 重算(cut 5)走另一条路,64 位置 cadence 快照仍无收益。

**行动:无。** RoundKV 的 -142ms 消重打包收益在我们架构中不存在对应物;
本条从 cb-server-v2 待办清单关闭。
