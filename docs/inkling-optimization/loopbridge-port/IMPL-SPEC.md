# LoopBridge Metal 移植实施规格（v1，2026-12-02）

目标文件：strata-fork/engine/src/inkling2/metal/ink_metal_runner.h（+ ink_metal_ops.metal）
黄金参照：research/loopbridge-port/fold_ref.py（xvalidate PASS vs 论文 torch）
适配器：research/loopbridge-port/adapter-3x2-v2-48m/loopbridge_adapter.safetensors

## 引擎事实（已核实）

- 访问布局：visit v ∈ [core_start, core_start + ap*12) 为 loop core；pass_for_visit(v) = (v-6)/12；phys_for_visit 取模。pass0 core = visits 6..17，pass1 = 18..29，pass2 = 30..41。
- KV 存储：kv_k[v]/kv_v[v] 每 visit 一个 Metal buffer，[max_slots, stride, n_kv*head_dim] fp16（kv_fp8=0 默认）。global 层 stride=max_ctx，SWA stride=swa_ring。
- full attention 层：is_swa[ip]==0 的层是物理 L5/L11/L17/L23。loop core 内 global = L11(phys)、L17(phys)；post-loop = L23。
- INK_PREFILL_PASSES 已存在但语义不同（那是减少 prefill pass 数；LoopBridge 需要 prefill 全 3 pass，decode 减到 2 pass——注意方向相反！）
- ctrlgate 集成模式（b_ctrlgate_bias 加载 + safetensors sidecar + 内核内 additive bias）是 loopbridge 注入的模板。

## Cut 分解

### Cut-0: INK_DECODE_PASSES（方向解耦，无 fold）

现有 INK_PASSES 是全局生效。需要：decode steps（非 pure-prefill）的 num_passes_eff 可独立设为 2。
- 新增 env/flag INK_DECODE_PASSES（默认 0=不变）。pure_prefill 步不受此影响（仍跑 m=3 或 INK_PREFILL_PASSES）。
- ⚠️ 已知陷阱：decode pass 数 < prefill pass 数意味着 decode pass 2 的 KV slot 永远不会被 decode 写入——这正好是 LoopBridge 的语义（pass2 slot 只有 prefill 写的 fold 前数据，decode 不读它）。
- 验收：INK_DECODE_PASSES=2 单 prompt 生成不产生崩溃/乱码恶化（质量下降预期内——TF 对照会崩，这正是 fold 要修的）。

### Cut-1: KV fold kernel + prefill-end hook

- Metal kernel `ink_kfold`：对 global 层（L11/L17/L23 对应 visit slot），执行 cross-pass 线性融合：
  对每个 decode pass k∈{0,1}、每个 slot row、每 head：
    K_out[k] = K_pre[j(k)] + Σ_{p=0}^{2} ΔK[k, off, slot(p)] @ K_pre[p]
  j(k) = tail pairing = k+1（m=3,n=2）；off 索引：L11→0, L17→1（in-loop）；L23 用 k_post[0]。
  slot(p) 映射：cross-pass 参数 slot_offset = max_m - m_cur，tail 规则同 fold_ref.py。
- fp16 存储：读取 fp16 → fp32 累加 → 写回 fp16。fp8 KV 模式下先禁用 fold（报错退出）。
- 触发点：在最后一个 pure-prefill step 完成后、第一个 decode step 前。实现上：检测 step 从 prefill→decode 转换（slot 的 cnt_p 从 >1 变 1 的边界），在每 slot 基础上执行一次。多 slot 逐 row 处理。
- SWA 层 + conv 状态：按 tail pairing 直接 copy（pass0 slot ← prefill pass1 slot；pass1 slot ← prefill pass2 slot）。注意 conv 状态 sc_hist_* 也需同样 copy——fold_ref.py 只管 KV，引擎实现必须包含 sc_hist 复制！
- 适配器加载：sidecar safetensors（kv.k_loop.2 [2,2,3,8,128,128], kv.v_loop.2, kv.k_post.2 [1,8,128,128], kv.v_post.2），INK_LOOPBRIDGE=<path> 启用。加载后 fp32 常驻（~53MB）。
- bit-identity 不变量：INK_LOOPBRIDGE 未设置时零额外 dispatch（与 ctrlgate 同模式）。

### Cut-2: decode LoRA/router/attnres 注入

- q/k/v/o/rel/sink LoRA rank-128 delta：W'x = Wx + (B@A)x。内核内加一步小 matvec（2304→128→out）。
  对 decode steps only（prefill 用 base）。18 层 × 7 族。
- router delta：logits += x @ ΔW（[128,2304]）。
- attnres query delta：attention_input/mlp_input delta_query（注意 L11 是 [3,2304] per-pass！逐 pass 索引）。
- message-gate LoRA：q/k/v/mlp gate down_proj，仅 12 个 loop 层。
- 全部加载自同一 sidecar safetensors；decode-only 生效通过 num_passes_eff/pure_prefill 判断门控。
- 这是最大的一块工程量。可以先做 Cut-0+1（KV-only LoopBridge，论文实测 KV-Only 也显著为正）验证管线，再做 Cut-2。

## 验收门

1. 黄金向量单测：用 fold_ref.py 生成固定随机 KV dump + expected output，Metal kernel 输出 fp32 对比 ≤1e-3（fp16 存储噪声）
2. INK_KV_DUMP 端到端：跑一次真 prefill，dump fold 前后 KV，CPU fold_ref 重放对比
3. 生成质量：stock sq10 + LoopBridge 3/2 vs sq10 baseline，gsm8k n150 + mmlu n500 canonical；目标 3/2+LB ≥ baseline，且 decode tok/s ≥ 1.25×
4. 无 regression：INK_LOOPBRIDGE 未设置时全部既有测试字节不变

## 明确不做（本阶段）

- fp8 KV 模式下的 fold（先 fp16）
- multi-turn KV 复用语义（先 reprefill 正确优先）
- floodgates/dspark 组合（后续）
- noloop v2 trunk 组合实验（等 v2 验收后）
