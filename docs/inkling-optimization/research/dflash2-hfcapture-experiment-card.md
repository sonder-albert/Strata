# DFlash2 bf16-HF 特征捕获决定性实验卡（2026-12-13 预注册，GPU-free 设计）

## 要回答的问题（价值定位）

dflash2-offline-eval（12-04）已判：官方 DFlash2 草稿在 SQ-10 capture 上接受率≈0，
**故障定位在特征摄入层**——但无法区分两个亚型：
- H-Q（quantization shift）:SQ-10 量化激活本身让特征落在草稿训练分布（bf16 target）之外；
- H-T（tap semantics）:我们 capture 的"进入 visit"语义与草稿训练的 visit 5/23/41 输入侧语义错位。

判别实验：**在 bf16 原生精度（hf-orig 未量化前向）上采集同一组 tap，重跑同一接受率协议**。
- bf16 接受率健康（≈0.5+/pos0)→ H-Q 坐实 → 对策是"校准/适配量化特征"或 fp16 服务塔，draft 对齐工程量已知；
- bf16 也 ≈0 → H-T 坐实 → tap 捕获点/语义必须重审（wave34b 重开）,draft 全线暂停先修这个。
**这是 draft 阶段总开关级别的判决**：两条出路的工作量差一个数量级。nano mean_step 4.64 vs
我们 ~2.06 的 2× 缺口是否可追，全部取决于此。

## 为什么不在本地 M1 Max 跑（物理数学，2026-12-13 核）

- bf16 反量化全模型：专家反量化后 fp 权重 ~50GB+，本机不可能；必须 JIT dequant 原生量化 blob。
- JIT 路径在 CPU 上是死路：每 token 需流过全部专家字节 w13+w2 ≈ 5.9GB(nvfp4+mxfp8 源），
  seq64 + prompt 的前向 ≈ 70 tokens ≈ 410GB CPU 侧 dequant+matmul —— 数小时级。GPU 上
  T4 有效带宽 ~130GB/s 下同样流量 ≈ 45ms/token 量级，seq64 全程 ~3min。**此实验只在 Kaggle 可行。**

## Kaggle 实现路径（全部复用已验证设施）

1. loader:`depthkv_common.load_native_inkling`(engram/depthkv/loom 三 kernel 已验证）,
   JITExperts memmap 原生量化 blob,fwd-only 无 backward——显存压力远小于训练。
2. 捕获：forward hooks 在 loop 层 visit 5/23/41 输入侧 + final-norm（与 dflash2_hf_capture_eval.py
   的 tap 规格一致；该脚本本是 MPS 版，移植点是 device='cuda' + JITExperts 已在)。
3. 协议：与 dflash2_offline_ep_eval.py 完全同一接受率协议（92 anchors 复刻版或 64-token
   greedy continuation + teacher-forced pos-wise acc)——**指标定义不变，唯一变量是特征精度**。
4. 反空转门：bf16 capture 的 hfin rms/cos 统计必须与 SQ-10 capture 同量级（幅度健全性）;
   若 bf16 特征本身病态（rms 爆炸/坍缩）,probe 标记 FEATURE-BROKEN 而非接受率判决。
5. 成本：fwd-only，装载 ~17min + 捕获+评测 ~30-40min ≈ **1h 配额**。

## 判决门（预注册）

| bf16 pos0/pos1 接受率 | 判决 | 后续 |
|---|---|---|
| pos0 ≥ 0.4 | H-Q CONFIRMED | draft 对齐立项=量化特征校准（LoRA 小适配器，draft 阶段第一项训练任务）；同步评估 fp16 服务塔成本 |
| pos0 ∈ [0.1, 0.4) | PARTIAL——两因素叠加 | 加做 SQ-10 特征 + bf16 特征混合消融（tap 逐个替换）定位贡献比 |
| pos0 < 0.1 且特征健全 | H-T CONFIRMED | wave34b 重开，tap 语义审计优先于一切 draft 工作 |
| 特征病态 | FEATURE-BROKEN | loader/hook 实现 bug，修复后重跑，不产生科学判决 |

## 点火纪律（队列位置）

- 当前不点火：engram RUNNING + depthkv 僵尸排队，双槽满。
- 顺位：depthkv v8（在队）→ **本实验**（与 codec probe 竞争下一空槽——leader 裁决：
  本实验优先，因为它是 draft 总开关且仅 1h;codec probe 2h 且服务于 infra 压缩线）。
- 若 stepattrib 探针先跑（0.5h)——三者总成本 ~3.5h，下周配额周（12-19 起）第一梯队。
- 与 engram/depthkv 训练线完全正交（不同权重、无共享状态）。

## 已在位/缺口

- 在位：loader、JITExperts、接受率评测器（offline_ep_eval 全套）、hf-orig ckpt dataset
  (inkling2mini-raw-nvfp4)、incoai DFlash2 权重（HF，需打包为 dataset 或 internet 下载——
  kernel enable_internet=true 已在 engram 证明可行，或建 dataset 更稳）。
- 缺口：kernel 骨架（capture hooks + 评测 glue 的组装，估计 ~150 行新增）、DFlash2 权重的
  dataset 化（944MB,hf-dflash2-official 本地已有，上传即可）。**组装是点火前的最后一步，
  触发条件满足时再做，避免设计漂移后返工。**
