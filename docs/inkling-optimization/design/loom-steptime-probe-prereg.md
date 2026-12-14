# loom v7 步时归因探针设计（2026-12-14，12-19 配额窗第一优先微探针）

> 背景：loom v6 首轮（12-12）实测 T4 步时 **154 s/step**，使任何多臂训练在 30h 周配额内
> 物理装不下（v6-s1-harvest-analysis 方案 B）。本探针是配额窗点火序列的前置微探针，
> 成本上限 1h GPU，目标产出 = 归因分解表 + v7 预算数学重写输入。
> **纯测量任务，不做机制判决；无判决门可搬。**

## 1. 已知事实（v6 日志锚定）

- T4 "does not support bfloat16 compilation natively, skipping" → torch.compile 静默失效，
  可能连带 inductor 融合全部落空（trunk attention/conv 的 eager 开销放大）。
- causal_conv1d 落 reference PyTorch 实现（"correct but much slower"）。
- dequant 链已优化：chunk-8、bf16-exact nvfp4、compiled 3.7ms/128-tensor（A10 实测口径，
  T4 fp32 fallback 下数字未知）。
- ExpertLinear backward **重跑 dequant_fn**（内存必要性，但有缓存替代空间）。
- batchsize 4 × seq 512，CE 走 chunked softcap。

## 2. 测量矩阵（单 kernel 内串行，每格 5 步计时，前两步 warmup 不计）

| 变体 | 内容 | 假设 |
|---|---|---|
| V0 | 现状基线 | 锚定 154s 复现（若偏离 >20% 则步时不稳，归因结论降级） |
| V1 | V0 + `torch.compile` 强制 fp16（`torch.backends.cuda.matmul.allow_fp16_reduced_precision` + 模型 cast fp16 trunk） | compile 失效是大头 |
| V2 | V0 + backward W 缓存（save detached w in forward, reuse in backward） | backward dequant 重复是大头 |
| V3 | V0 + causal-conv 手写片段替换（短 kernel conv 等价的移位乘加，T=512 kernel=4 时参考实现开销可测） | conv 参考实现是大头 |
| V4 | V1+V2+V3 全开 | 下界估计 |
| V5 | V0 + CPU 级 cProfile 单步（torch.profiler key_averages top30） | 兜底归因，若 V1-V4 都解释不了 |

实现注意：V2 的内存风险用 per-layer ring（每 expert firing 只保留当前 step 的 w，
backward 同 step 内消费后释放——pytorch autograd 本来就在 step 内 backward，
驻留时间与现状 forward 一致，峰值增量 = 单层 uniq×15MB，典型 <200MB）。
V1 若 fp16 trunk 改变数值路径，仅用于计时探针，**不进训练臂**（训练数值纪律不变）。

## 3. 判读规则（预冻结）

- 若 V1 单变体步时 < 60% V0 → compile 失效是主因；v7 训练臂改投 fp16-compile 形态
  （需先做 bf16-vs-fp16 训练曲线等价性 50 步对照，作为第二个微探针）。
- 若 V2 单变体步时 < 75% V0 → backward dequant 重复是主因；cache 实现进训练 payload
  主线（需在 payload 做 bit-exactness 验证：cache 版 vs 现状 loss 曲线前 20 步逐位一致）。
- 若 V4 仍 > 100s/step → T4 物理瓶颈坐实，v7 预算数学按实测重写：
  臂数砍到 2-3（lora + headattn 主线），sidecar/headcar 永久降级或放弃。
- 若 V0 复现偏离 154s ±20% 以外 → 步时本身不稳，所有结论标 low-confidence，
  先修计时口径再谈归因。

## 4. 配额会计

- 6 变体 × 7 步（2 warmup + 5 timed）× 154s ≈ 1.8h 上限；加 kernel 装载 ~20min，
  合计 ~2.2h 单 session。若 V0 复现成功且 V1/V2 早期即显著，允许提前截断
  （探针不是判决实验，截断不违反预注册——判读表按已有格子落）。
- **与 hfcapture/codecprobe 的关系**：步时探针是 loom v7 点火的前置依赖，
  三者在同一配额窗内串行——hfcapture（~1h）→ 步时探针（~2.2h）→ codecprobe（~2h）→
  loom v7 缩编臂（按探针结果定预算）→ depthkv/engram 余量。总需求在 30h 内可行。

## 5. 交付物

- research/loom-steptime-attribution-verdict.md（归因分解表 + v7 预算数学）。
- 若 V2 有效：payload patch（cache 实现 + bit-exactness 对照证据）随判决一并提交。


## 实现状态（2026-12-14 16:50）：payload 落地，blob 全量验证 PASS

- `~/dageno-modelbench/kaggle-steptime/`：kernel.py（gzip+base64 四 payload 全验证）+
  kernel-metadata.json（canhun2026/inkling-steptime-probe，三 dataset mount 同 loom v6）。
- 变体进程隔离（STEPTIME_VARIANT env + subprocess）：v0→v1→v2→v4→v3（profiler 殿后）。
  每变体付一次 ~15-20min 装载税；总预算 ~2.2h 单 session，中途死亡已完成变体不丢
  （stdout 先行打印）。输出契约 `PROBE_VARIANT <v> step_times [...] mean <f>`。
- V2 wcache 实现要点：monkey-patch depthkv_common.ExpertLinear，forward 保留 dequant
  w 供 backward 复用（dequant 确定性 ⇒ bit-exact）；V1 fp16 cast 仅计时用不进训练臂。
- 变体裁剪说明：原预注册 V3 conv 替换与 V5 cProfile 合并为 v3 profiler 诊断格——
  先量化再决定是否值得手写 conv 替换（避免为不可测瓶颈预付实现成本）。
- **点火顺位确认**：12-19 配额窗 hfcapture（~1h）→ **steptime 本探针（~2.2h）** →
  codecprobe（~2h）→ loom v7 缩编臂（按本探针归因定）→ depthkv/engram 余量。
  watchdog 待配额窗临近时按 hfcapture 同款 quota-window 模式武装。
