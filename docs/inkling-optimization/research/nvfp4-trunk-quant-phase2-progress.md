# nvfp4 trunk 量化 phase-2 进展与判决修正(2026-12-08 上午)

> 承接 nvfp4-trunk-quant-phase1-results.md(判决 A/B 双过)与 preregistration §4。
> 本文档修正 nvfp4-validation-verdict.md 的一个错误基线数字,并记录三个判别性实验。

## 1. 已实锤的事实链

### 1.1 GPTQ 实现正确性(合成+真实权重双验证)

- 合成相关激活:activation-weighted err naive 0.896% → GPTQ 0.452%(2.0× better)。
- 真实 wq_du L6(stock sq10 Hessian):**naive 0.682% → GPTQ 0.074%(9.19× better)**。
- 代价符合理论:weight-space err 升高(9.4% → 12.8%),因为 GPTQ 把误差推向
  激活能量低的方向 —— 这正是设计目标,不是缺陷。
- 实现注意:补偿 err 必须是权重单位(非网格单位);per-group 边界必须重分解
  Cholesky(K=2304 时 144 个小分解,成本可忽略)。两坑均已在工具注释记录。

### 1.2 strict 坍塌与量化误差无关 —— verdict 基线数字修正

gsm8k chat0.9+boxed n100 同协议四肢对照:

| pack | strict | number_acc | fmt_fail(带单位/文本 boxed) |
|---|---|---|---|
| sq10 **未量化 baseline** | **0.60** | 0.95 | 35/100 |
| sq10-sf4gptq(stock,full) | 0.68 | 0.94 | 28/100 |
| sq10-sf4gptq-nowo(stock) | 0.66 | 0.95 | 31/100 |
| sq10-nvfp4(naive A0) | 0.67 | 0.96 | 31/100 |

判决:
1. **nvfp4-validation-verdict.md 的"baseline strict 0.933"是错引数字** —— 同协议
   实测 baseline 仅 0.60,-26pp 的坍塌叙事不成立。strict 口径被 boxed 格式噪声
   (单位/文本混入)主导,根本不是质量敏感指标。0.933 的来源待查(可能是不同
   协议或不同权重版本的陈年数字),在查清前禁止再引用。
2. naive/GPTQ/nowo 三配置 strict 在噪声内无差异(0.66-0.68),且全部略高于
   baseline —— **SF4 trunk 量化对 gsm8k 数学能力零损伤**(number_acc 0.94-0.96
   vs baseline 0.95,全部平)。原 verdict 的"requant 质量不可接受"判决随基线
   崩塌自动失效;真正质量敏感门改为 math500(0.944 run10 baseline,进行中)。
3. wo_ud naive fallback 无罪(nowo 与 full 无差)——但仍无理论保障,wo 的
   Hessian 捕获是完备性工作而非紧急修复。

### 1.3 权重身份错误与纠正

phase-1/2 采集与量化误用 stock sq10.strata;生产目标是 run10-format-step16
(math500 0.944 的最强基线)。实测 trunk attn 权重两者差 1.8%(wq)-6.3%(wo)
——微调动了 trunk,**量化必须重做(已在跑)**,Hessian 因激活分布对 2% 权重
扰动近似稳定而保留复用(记录为 caveat;若 math500 出现边界结果,用 run10
重采 Hessian 是第一修正动作)。

### 1.4 量化范围决定

loop-core L6-17 的 6 个 attn 矩阵(5 input-side GPTQ + wo naive),prelude/coda
保持 Q8(每 token 只跑 1 次 vs core 3 次、无 Hessian、收益边际)。节省流量
~260MB/token(full 配置)。

## 2. 待决实验(队列中)

1. run10-step16-sf4gptq math500 n500 同协议(gen4096/temp0.6/chat0.9)——
   门:-2pp vs 0.944。**这是真正的质量判决**。
2. decode tok/s A/B(draft-off parallel-1):门 ≥+20%(260MB/2077MB 流量削减
   的理论上界约 +14% 若全程带宽bound —— 注意预注册按 2077→1400MB 即 -33%
   估算 +48%,但那是含 unembed 覆盖的口径;仅 attn trunk 的实测预期应下修,
   dualsmoke naive 版实测 -1% 提示 SF4 GEMV 效率可能吃掉流量收益,须实测)。
3. loopstress 0/24 与 think_tok 漂移 ≤+15% 门(预注册要求,未跑)。

## 3. 对 PR #8640 的修订建议(待质量门齐后执行)

原 PR 正文"requant 质量不可接受、仅 kernel 路径验证"的定位应修订为:
GPTQ 激活感知重量化在 gsm8k/number 口径与 baseline 无差(若 math500 通过),
PR 价值从"native 就绪路径"升级为"立即可用的流量削减 + native 就绪"。
math500 不通过则维持原定位。
