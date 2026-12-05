# LoopBridge → strata Metal 移植设计（2026-12-02）

## 算法本质（已 xvalidate 锁定）

LoopBridge 把 prefill/decode 的 loop 深度解耦为 m/n（3/2）：
1. **prefill 用 m=3 原生权重**（adapter OFF），跑完整个 prompt，产出 3-pass per-slot KV cache
2. **fold 一次**：对每个 decode pass k，把 m 个 prefill pass 的 KV 经 cross-pass 线性融合
   折叠进 pass-k 的 slot（`K_bridge[k] = K_pre[j(k)] + Σ_p ΔK[k,p] @ K_pre[p]`，
   tail pairing：decode pass0←prefill pass1，pass1←prefill pass2）
3. **decode 用 n=2 merged 权重**（base+LoRA+router-delta+attnres-delta，零额外 FLOPs）

只 remap full-attention 层（L11/L17 in-loop，L23 post-loop）——SWA 层 + conv 状态按
tail pairing 直接复制。适配器总参数 65.8M（v2-48m），其中 KV maps 仅 ~6.6M。

## 已有证据链

- checkpoint SHA256 双验证一致（24m + v2-48m 均匹配 provenance.json）
- fold CPU 参照实现与论文 torch 参考在真实权重下 max|Δ|=4.8e-07（fp32 rounding 级）
- 论文实测（Inkling-2-Mini，5×avg@4，CI 排零）：
  3/2 v2-48m：GPQA 82.8 / LCB 66.9 / 3-Long 47.3 / 5-Bench 58.3，decode 1.37×
  vs Orig 2/2 直接 5-Bench 52.0 → +5.7pp，3-Long +9.4pp
  关键：TF（training-free）3/2 全崩（GPQA 3.0）——fold 训练是不可省略的
- 我们自己的 wave20 证据：prefill-1pass garbage-KV 下 gsm8k 不崩（74.7% vs 68.7%），
  佐证 prefill 保真度不是一阶变量——LoopBridge 是这个方向的训练完备版

## strata Metal 移植分解（依赖序）

### A. 权重侧（纯 CPU，可立即做）
- [x] 适配器导出：research/loopbridge-port/adapter-3x2-v2-48m/（152M fp32 safetensors）
- [ ] merged decode 权重 repack：stream_teacher.py 式逐层 dequant→merge→requant 流水线，
      产出 run5-noloopv2-loopbridge-sq10.strata（基于 v2 编辑后的 trunk）
      ⚠️ 组合一致性开放问题：adapter 在 stock trunk 上训练，v2 trunk 有 127 张量编辑。
      B-plan：先在 stock sq10 上验证 LoopBridge 复现，再测组合。
- [ ] KV maps 打包进 .strata 或旁车文件（fp32，~53MB，一次性加载）

### B. Metal 引擎侧（核心工程量）
1. **prefill/decode pass 解耦**：INK_PREFILL_PASSES 已存在（wave20），需升级为正式配置
   + prefill 用 base 权重、decode 用 merged 权重。两套 dense trunk 权重常驻：
   内存增量 = dense 非专家层 bf16 大小（待测量，估 1-2GB bf16，SQ10 下更小）——
   或用单套 merged 权重跑 prefill 作 B-plan 实验。
2. **KV fold kernel**：一次性 per-prompt。对 global 层 per pass per head 128×128 线性映射，
   计算量 ~2 passes × 3 layers × 8 heads × 128² × L_flops——L=8K prompt 时 ~2 GFLOP，
   M1 Max 上 <1ms。直觉放 prefill 末尾、首个 decode step 前。
   ⚠️ 注意力 numerics 约束：KV cache 是 fp16 还是 bf16/fp32 存储？fold 用 fp32 累加再
   cast 回存储格式（与参照实现一致）。
   ⚠️ SWA ring 交互：SWA 层不 remap 直接复制——但 chunked prefill 的 ring 状态必须
   按 tail-paired pass 的语义对齐。
3. **cache slot 布局**：48-visit per-pass slots 已存在于 runner（alloc_passes 机制），
   fold 只是 prefill 末尾的一次 slot-to-slot 拷贝+变换。

### C. 验证门（质量不降级是硬约束）
1. fold kernel 单测：fold_ref.py 黄金向量 bit 级对照（fp32 ≤1e-6，fp16 存储级放宽）
2. 引擎端到端：同一 prompt，LoopBridge 3/2 输出与 HF transformers 参考（CPU/GPU）贪心
   token 一致率 ≥95%（engine dtype 差异允许少量分歧）
3. canonical bench：GSM8K n150 + MMLU n500 vs sq10 基线（95.3/58.2），
   目标 5-Bench 正向 + 速度 ≥1.3× decode
4. 主流 bench 一轮（用户要求）：加 GPQA-Diamond 子集 + MRCR/LongBench 任一项

### D. 组合实验（后置）
- noloop v2 编辑 trunk + LoopBridge：数学上不一致，但 v2 编辑 |ΔW|/|W|≈0.5% 很小，
  实测若组合后仍优于各单项则采用
- ctrlgate bias（additive logits 偏置）与 loopbridge gate LoRA（logits 输入端）可叠加，
  不冲突
- dspark draft：draft model 跑在 merged decode 权重上，accept 率需重测——
  LoopBridge 改变 decode 分布，原 dspark 对齐会漂移

## 与 Floodgates / DFlash2 的关系

LoopBridge 与 draft-verify 正交：decode 仍是标准 n=2 自回归，dspark/Floodgates 作用于
merged 权重之上。收益可叠乘：1.37×（LoopBridge）× 1.35×（dspark）≈ 1.85× 合计。

## 风险登记

| 风险 | 等级 | 缓解 |
|---|---|---|
| SQ10 量化下 KV map fp32 与量化 KV 的数值交互 | 中 | 先 fp16 路径验证，再 SQ10；质量门卡住 |
| 两套 dense 权重内存增量 | 低-中 | SQ10 下 dense 占比小；不行则用 merged-everywhere B-plan |
| v2 trunk 编辑组合不一致 | 中 | 先 stock 复现，再组合实测 |
| multi-turn 会话的 KV 复用（turn 边界 fold 语义）| 中 | vllm_loopbridge.py 有 reprefill/d0/suffix_fold 三策，先实现 reprefill（正确优先） |

## 下一步（GPU 恢复后）
1. GPU 空闲时：bench 链恢复（低内存模式）→ noloop v2 验收
2. Metal 引擎：prefill/decode 权重分离（cut-0）——这是 fold 的前置
3. fold kernel 实现 + 黄金向量单测
4. stock sq10 + LoopBridge 端到端复现 → canonical bench 对照论文数字
