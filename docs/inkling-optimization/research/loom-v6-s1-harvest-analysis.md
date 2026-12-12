# loom v6 session-1 收割分析：12h cap 截断，步时标定 154s/步（2026-12-12 21:40）

## 实测事实（kaggle-out/inkling-loomsidecar-adapt 收割，cancelAcknowledged）

- kernel 在 12h cap 被取消；输出可收割（loom_journal/base.log 完整保到 step 225）。
- **只有 base 臂在跑**：step 225/250 截断。lora/headattn/headattn-topn/sidecar/headcar 全部未开始。
- 判决：NO-CONTROL（lora 缺失）——按预注册，本轮不产生任何机制判决，这是**步时标定轮**，不是失败轮。
- base 曲线（25 步间隔）：2.6089 → 2.4319(25) → 2.4220(50) → 2.3835(75) → 2.3789(100) → 2.3408(125) → 2.4191(150) → 2.4735(175) → 2.4287(200) → 2.4242(225)。
  **step 125 后进入 2.34-2.47 噪声带震荡**——forward-only anchor 无下降空间是预期的（base 无 patch，纯参照）。
- selftest 三臂 PASS（headattn/headcar/sidecar），载荷完整性无问题。

## 步时标定（决定性数字）

- step 25→225 = 200 步耗时 30,775s → **154 s/step**（batchsize 4 × seq 512，T4）。
- 原设计假设 12s/step（注释自述）与 v7 审计 68-69s/step 都被推翻；当前实测是**最坏口径**。
- 已知嫌疑（未定罪，按可能性排序）：
  1. **T4 不支持 bf16 编译**（日志明写 "Tesla T4 does not support bfloat16 compilation natively, skipping"）→ torch.compile 静默失效 + 可能 fp32 fallback 计算；
  2. causal_conv1d reference PyTorch 实现（"correct but much slower"）；
  3. JIT native-quant experts H2D-on-demand 的去量化开销在 fp32 路径下放大。
- **配额物理数学**：单臂 250 步 = 10.7h；六臂串行 ≈ 64h+，任何单周 30h 预算都装不下。原"一周完成六臂"计划在此步时下**物理不可能**，必须重设计。

## 收割链修复（本会话已落地）

1. loom_v6_harvest.sh 终态集合缺 `cancelAcknowledged`（Kaggle 实际取消终态）→ watcher 永不触发。已 patch。
2. fetch 的 kernel.log 是 JSON 事件流（`{"stream_name":...,"data":"..."}`），parse_loom_verdict 需要纯 stdout——必须先 unwrap 再 parse。本轮已手工 unwrap 到 /tmp/loomfinal_v6.log。
3. watcher 已退役（mission complete），verdict 文件在 /tmp/loom_v6_verdict.{json,txt}。

## v7 重设计方向（草案，待 leader 裁决——不点火）

利用已到手资产：**base 臂曲线已收割，重跑不再需要 base**；curve 在 step ~125 进入噪声带，支撑"截短步数"设计。

候选方案 A（推荐初稿）：
- 砍掉 base 臂（已有数据）；sidecar/headcar 降为第二批次（先判 headattn 主线）。
- 首轮 3 臂：lora（控制）+ headattn + headattn-topn，每臂 **100 步**（噪声带起点后25步余量）。
- 预算：3 × 100 × 154s ≈ 12.8h GPU + 每 kernel 1h 装载/selftest。
- 拆两个 kernel 并行（2-session 上限）：kernel1 = lora+headattn（~9h），kernel2 = headattn-topn（~5h+selftest）——总配额 ~14-15h，墙钟 ~9h。下周 30h 预算内与 depthkv v8 续训（~6h）+ engram（~2h）共存，余量 ~6h。
- 风险：100 步截断曲线做 ±0.05 nats 判决的噪声底需重估；若 lora 臂 100 步未走出噪声，按预注册"INSUFFICIENT DATA 非判死"处理并顺延。

候选方案 B：先在 T4 上做步时归因微探针（bf16→fp16 强制、causal-conv 替换、单步 cProfile），若步时可压到 <80s，全部预算数学重写。成本 ~0.5h 配额，收益杠杆最大。**建议在任何 v7 点火前执行**。

候选方案 C：等魔搭/百度人工解锁后把 loom 移到 V100/A800（bf16 原生支持，步时可能 3-5× 改善）——用户侧动作依赖，不可控但零配额成本。

## 纪律沉淀

- **任何云训练 kernel 设计必须先用实测步时做配额物理数学**；"装得下"的断言必须给出步时来源。这是本周第二次步时估计崩塌（12s→69s→154s），根因是 T4 bf16 不可编译这一平台事实直到实跑才暴露。
- harvest 链终态集合必须与平台实际终态字符串全集对齐（complete/error/cancel/cancelled/cancelAcknowledged）。
