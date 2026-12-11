# nvfp4/int4 loop-trunk 量化质量修复:预注册设计(2026-12-08)

> 触发:verify-kernel-utilization-probe.md §10 判决——每 token 2077MB 字节流中 loop trunk
> 1365MB(66%)是最大单点杠杆;但 nvfp4-validation-verdict.md 实锤离线 Q8_ROW→SF4
> 重量化 gsm8k strict -26pp 质量不可接受。本文预注册质量合格的 trunk 量化路线。
> 状态:预注册冻结,启动条件=GPU/云训练车道可用(不阻塞,属架构魔改主线)。

## 1. 目标与非目标

目标:loop trunk(L6-17 共享层)attn+ctrl 矩阵的无损(验收门内)4bit 量化,
使每 pass trunk 流量 467MB → ~235-290MB,进入 SLC 射程触发跨 pass 缓存命中,
预期端到端 decode 收益 1.3-1.8×(字节流 2077→~1400MB,叠加缓存命中上界更高)。
非目标:expert 量化(已是 sk2/3/SF4)、unembed 量化(单独项目)、fp8 KV(已判死)。

## 2. 为什么是 activation-aware 而不是更好的舍入

nvfp4 verdict 的剪刀差(acc 96%/strict 67%)= 长链收尾破坏,CHALICE-lite 实锤 E2M1
网格主导(6 张量 scale 精细化仅 1.001×)。结论:网格/scale 微调空间已尽,
唯一出路是**用激活分布引导量化误差分配**(GPTQ/AWQ 系),把误差推向对输出
影响小的方向。质量余量排序(native QAD > GPTQ-style > naive)已在 CHALICE 判决中立档。

## 3. looped 特有的核心风险(本项目存在的理由)

共享层在 pass1/2/3 看到的激活分布**不同**(loop 的意义就是逐 pass 深化)。
单 pass 校准的 GPTQ 在另外两个 pass 上可能是错的量化点。这是任何现成
GPTQ 实现都不会处理的结构问题,也是本项目的主要研究成分。

预注册的判别实验(第一阶段,纯 CPU/GPU 采集,无训练):
1. 用 run10-step16 SQ10 权重跑 200 条校准 prompt(覆盖 gsm8k/math/code/essay),
   采集 L6/L11/L17 三个代表层在 pass1/2/3 的 attn 输入激活二阶统计(对角 Fisher
   近似或 hessian 对角,不存全矩阵)。
2. 判据 A:pass 间激活分布的 effective rank/幅度谱差异。若 pass 间余弦相似度 >0.9,
   单 pass 校准即可,项目降级为工程任务;若 <0.7,必须多 pass 联合校准
   (误差目标 = Σ_pass w_p·E[act²]·quant_err²,权重 w_p 预注册为 pass 输出对
   final logits 的梯度敏感度,用 50 条样本反向估计)。
3. 判据 B(中止门):pass3 激活幅度若系统性超出 nvfp4 动态范围(E2M1 max 6.0
   × per-group scale),4bit 在本架构结构性不可行,转 int5/int6 mixed 或放弃。

## 4. 量化管线(第二阶段)

- 基线臂 A0:现有 naive requant(已完成,-26pp,质量地板参照)。
- 主臂 A1:GPTQ-style per-column 激活感知量化,多 pass 联合校准(若第一阶段判据通过),
  group size 128,SF4 编码(native nvfp4 kernel 已就绪,PR #8640)。
  备用编码:int4 LUT(若 SF4 网格误差不合格但 int4 网格合格——CHALICE 数据可做预判)。
- 对照臂 A2:同参数量 LoRA 修复微调(量化后 50-200M token 蒸馏修复,
  云车道,复用 distill-windows 数据)——区分"量化误差不可修复"与"需要适应期"。
- 验收门(与 nvfp4 PR 同口径+收紧):gsm8k strict ≥ 0.90(baseline 0.933,-3.3pp 内)、
  math500 ≥ -2pp、loopstress 0/24、bfcl 无回归、**think_tok 中位数漂移 ≤+15%**
  (zsloom 教训,防元叙述膨胀掩盖质量损伤)。
- 速度验收:parallel-1 draft-off tok/s 提升 ≥+20%(字节流 2077→1400MB 理论 +48%,
  扣除 kernel 效率与未覆盖区段的保守估计),不达此线即使质量合格也不进生产。

## 5. 预算与车道

- 第一阶段(激活采集+判别):本地 GPU 空闲窗口 2-3h,无云成本。
- 第二阶段 A1:本地量化计算(hessian 在采集时已完成,量化本身 CPU/分钟级)。
- A2 修复微调(仅当 A1 质量不合格但差距 ≤8pp 才启动):Kaggle/云,
  12-12 后与 loom v6 排队仲裁——loom v6 优先,本项目排第二。
- 预计总成本:本地 ~4h GPU + 云端可选 ~30 GPU-hours。

## 6. 明确不做

- 不做 QAT 全量重训(成本数量级不符)。
- 不动 expert/unembed(单独项目,unembed 358MB 是下一个字节目标但 SF4 网格
  对 logits 精度的影响需要单独论证)。
- 不在质量门前合并到生产 pack;所有实验在专用 repack 上进行。
