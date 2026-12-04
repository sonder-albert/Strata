# dflash PR #183 对照静态审计 — INK_SPEC_DEFER_REPAIR 覆盖矩阵

日期:2026-12-04。纯静态分析,无 GPU 运行。快照:`/tmp/dflash183/pr183.patch`(390 行)+ `model.py`(main HEAD,655 行)。
标注:[PR] = z-lab/dflash PR #183 补丁事实;[code] = strata-fork 源码实读;[推断] = 分析性结论。

## 一、PR #183 实际修了什么(8 commit 中只有 2 个与投机解码正确性相关)

PR 标题链:依赖升级 → **Fix DFlash2 convolution for short verification blocks** → README/cache API/EOS/版本号杂项。真正涉及"部分接受后回滚"语义的是 commit 1/8 与 2/8:

### 修复 A(1/8,正确性 —— 与我们撞的同一个 bug)
`model.py:146`: `_make_cache` 的 `cache.activate_past_recording()` 改为 `activate_past_recording(recurrent_states_to_keep=block_size)`。

含义 [推断]:z-lab 的目标模型是 Qwen3.5 系混合架构(GDN gated-delta-net 循环状态),verify 一次前向推进 verify_size 步循环态;部分接受后 `_crop_to(past_key_values_target, start)`(`model.py:304`,crop 到 committed 前缀)需要把 recurrent state **回卷**到接受边界。HF DynamicCache 的 past-recording 深度若不够 block_size,最大拒绝长度时无快照可回 → recurrent state 被拒绝 token 污染,verify 不再无损。这正是我们"循环/卷积状态必须是 committed prefix 纯函数"的同一原理。他们的修法是把 HF cache 的录音深度钉到块大小;verify 循环里 `_crop_to` 顺带回卷 KV + recurrent。

### 修复 B(2/8,crash/shape bug —— 不同性质)
`model.py:484`: `_grouped_dynamic_convolve` 的 `for offset in range(base.shape[0])` 改为 `range(min(base.shape[0], length))`。verify block 长度 < conv kernel 时,`F.pad(blocks[:, :-offset], ...)` 切出空/负维张量,broadcast 崩溃或静默零填充错误。这是**张量形状边界 bug**,不是状态回滚 bug。且该 conv 属于 **draft 模型**(`attention_conv`/`mlp_conv`,噪声嵌入上的动态卷积,model.py:428-465),draft 错了只影响接受率,不影响无损性。

## 二、我们的实现对照(覆盖矩阵)

我们的回滚架构(全部 [code] 实读):

| 后端 | 机制 | 单 slot verify | 多 slot merged verify |
|---|---|---|---|
| CPU | 逐位置快照数组 `sconv_snaps[9]`,按 `pos_b - snap_seq_len + 1` 记录后写入态(ink_cpu_backend.cpp:589-602, 702+) | ✅ 精确 | ✅ 逐 slot 逐位置记录,精确 |
| CUDA | tree-verify staging + `k_ink_commit_sconv_all48` 按路径重放 `n_keep` 步(ink_cuda_backend.cu:643-675, 908-930) | ✅ 精确 | ✅ `snap_active_` 逐 slot,M≤16 每 slot 独立 staging |
| HIP | per-slot snap+rec 缓冲,`k_sconv_rollback_pair` 索引恢复(ink_hip_backend.hip.cpp:1615-1665) | ✅ 精确 | ✅ 逐 slot 缓冲 |
| Metal | verify ring `[8×32×C]` per-step 快照,`restore_verify_step` O(1)(ink_metal_runner.h:1495-1511);**但 ring 只在单 slot batch 记录**(ink_metal_ops.metal ink_sconv4_multi `si==0` 分支;backend gating ink_metal_backend.mm:503-510) | ✅ 精确 | ⚠️ 见缝隙 S1 |

回滚语义全部一致:`rollback_slot(slot, pos0+accepted)` 恢复"最后一个 committed token 之后"的精确 conv/recurrent 后写入态——等价于他们的 `_crop_to` + recurrent rewind,且我们更强:显式快照/重放,不依赖 HF cache 录音深度。

### 场景 × 覆盖矩阵

| 场景 | 状态 | 证据 |
|---|---|---|
| 部分接受后 trunk recurrent/conv state 回滚到接受边界(修复 A 同款) | ✅ **已覆盖,且比他们早** | 四后端全部实现精确恢复;`ink_prefix_mock.cpp:220` mock 也有"committed prefix 纯函数"语义(注释明确引用 nanoattention 分析) |
| 接受边界处 conv 窗口包含被拒 token | ✅ **设计上不存在此场景** | 我们不做窗口重算,恢复快照/重放的就是"已接受输入序列"的后写入态——`ink_sconv4_multi` 逐 token 串行推进 committed hist + batch 内前行,ring[k] 数学上等于 pos0+k 之后的精确态。部分填充窗口问题被快照语义整体绕过 |
| verify block 短于 conv kernel 的 shape 边界(修复 B) | N/A **不适用** | 我们的 conv 是逐 token 因果状态机(静态 kernel 4-tap + 可选 dynamic taps),不存在"块内卷积"算子,无此 shape 面。他们的 bug 是 draft 模型块卷积实现细节 |
| draft 侧 cache 回滚(dsp_ctx/f_rnn) | ✅ 已覆盖(独立机制) | dsp_ctx 是另一套污染问题(#rejfix repair / INK_SPEC_DEFER_REPAIR defer 实验),f_rnn 在 Metal ring/CPU snaps 同步恢复;DeferRepair 测试字节级回归(test_shared_prefix.py:1587+) |
| 多 slot merged verify 部分接受 | ✅ CPU/CUDA/HIP;⚠️ Metal 见 S1 | 见下 |

### 缝隙 S1(唯一发现,低危/当前为死路径)

**位置**:`ink_metal_backend.mm:503-510`(ring gating)+ `ink_metal_ops.metal` `ink_sconv4_multi` 的 `if (save_ring && si == 0 && k < 8)` 快照条件。

**缝隙**:Metal backend 的 O(1) verify ring 只在"整个 batch 全是同一 slot"时启用(`same_slot` 检查)。多 slot merged verify 部分接受时 `rollback_slot` 落到 generic fallback `restore_slot(snaps_[slot])`(ink_metal_backend.mm:212-216)——恢复到 **verify 前**的 pos0 快照,已接受的 a 个 token 的 conv 贡献全部丢失,conv state 不再是 committed prefix 的纯函数 → 此后 verify 非无损(输出流被污染,不是仅性能损失)。

**为何低危/当前死路径**:
1. Metal 的生产 spec 路径是 `ink_metal_main.cpp` 内部融合循环(copy_spec/chain/tree),全部单 slot,ring 命中;
2. `ink_serve.h` 的 merged multi-slot verify 是 serve 层协议路径,主服务后端为 CUDA/HIP/CPU;Metal host 是否启用 serve merged verify 未在任何激活配置中见到;
3. CUDA staging 路径对多 slot 也无此问题(逐 slot staging),说明架构层面"跨 slot 共享一份 ring"是 Metal 独有简化。

**最小修复方案**(仅报告,不改代码,决策归 leader):
- 方案 1(推荐,对齐 HIP/CPU):`ink_sconv4_multi` 的 ring 写出条件从 `si == 0` 改为**逐 slot 分段**——ring 缓冲扩为 `[max_slots][8]` 或在 verify 组合期约束每个 slot 的行连续且记录 per-slot 起点,`restore_verify_step` 按 slot 索引。改动量:~30 行 metal + ~20 行 backend gating(去掉 same_slot 限制改为逐 slot ring 命中判断)。
- 方案 2(更省,保守):merged batch 含多 slot 时**显式禁用 ring 并拒绝 merged spec**(fallback 到逐 slot 单独 verify pass)——正确性立刻恢复,代价是多 slot 并发时失去 merged 权重流摊销。改动量:~10 行 gating。
- 方案 3(零改动,文档):在 `ink_serve.h` merged-verify 组合处加 `assert`/guard——若 backend 是 Metal 且 n_spec 跨多 slot,直接禁用 merged verify。防呆不修复。

**mock 回归可否复现**:可以。`ink_prefix_mock` 的 rollback 已是纯函数语义;写一个多 slot 混合 batch 的 mock 测试(driver 在 test_shared_prefix.py 同款 harness,`GEN` 两 slot 并发 + erratic partial accept),断言 mock `rollback_slot` 收到的 keep_len 序列与后端 ring 命中/未命中模式一致——但注意 mock 测的是 serve 层逻辑正确性,**不能**复现 Metal kernel 的 `si==0` 快照缺失(那是后端内部行为)。真正复现需要 Metal 真机跑 merged-verify A/B:同 prompt 两 slot,一轮强制 partial accept,比较 merged-on 的输出与 solo 逐 slot 输出是否字节一致。当前无 Metal 真机验证条件(本地 GPU 被 eval 占用),故标 BLOCKED-untested。

## 三、结论

双向验证成立:上游独立撞上 recurrent-state-rollback 并修复,证明问题真实且我们的架构方向正确。我们的覆盖**严格强于**他们修复 A 的范围(显式快照/重放 vs HF cache 录音深度;四后端 vs 单 HF 路径),修复 B 对我们不适用(算子形态不同)。唯一缝隙 S1 是 Metal 多 slot merged verify 的 ring 覆盖缺口,当前为未激活路径,建议方案 1 或 3,leader 裁决。

---

# 顺手任务:PR #7750(logprobs 草稿)rebase dry-run 评估

- 事实:PR head `a409bf4dd`(2026-12-04 02:53,+1 commit 3 文件)基于 `03bb4f48b`(12-02 08:17);`upstream/main`(Niko1221/Strata,即公共 main)已前进 **744 commits**(tip 781d7d55a,12-03 21:12)。注意:`sonder-albert/Strata` 的 refs/heads/main(c23477403)停在 11-25,公共演进在 upstream 侧——以 upstream/main 为 rebase 目标是唯一合理解读。
- 方法:`git merge-tree --write-tree --merge-base=03bb4f48b upstream/main upstream/pr7750`,纯对象计算,工作区零接触,无任何 push。
- 结果:**rc=1,2 个文件冲突**:
  1. `engine/src/inkling2/ink_prefix_mock.cpp` — 1 个 hunk:上游 #7620 会话 park/serialize/unpark 特性(MockParked、identity、can_park)与 PR 的 mock 改动落在同一区域。不是机械冲突:rebase 需要把 logprob mock 行为移植进含 park 特性的新 mock。**估 0.5-1h**(语义整合,需读懂 park 契约)。
  2. `engine/src/inkling2/test_shared_prefix.py` — 3 个 hunk:测试脚手架签名重叠(`__init__` 的 `extra_env` vs PR 的 `dspark` 参数)+ 上游新增 vision/PNG 测试夹具与 PR 测试插入点碰撞。**估 15-30min**,机械为主,合并两个参数化途径即可。
  3. `engine/src/inkling2/ink_serve.h` — **自动合并干净**(PR 主战场反而零冲突,上游 293 行演进不触及 logprobs 改动区)。
- 总预估:**rebase 成本 1-1.5h**,轻度。风险点不在冲突大小而在 mock 语义:rebase 后必须重跑 host-mock 回归(PR 自述 28/28 基线)验证 park+logprobs 共存。
- 一个诚实的提示:上游演进速度(~740 commits/2 天,活跃发布期)意味着这个 PR 每拖一天成本都在涨;若 Tinker run11 要继续吃 logprobs 字段,早日 rebase 比晚点便宜。
