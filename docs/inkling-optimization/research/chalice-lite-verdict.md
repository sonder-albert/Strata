# CHALICE-lite 实锤判决:scale 精细化在 E2M1 NVFP4 下增益可忽略(2026-12-07 21:15)

## 实验(纯 CPU,tools/chalice_lite_probe.py)

对象:sq10.strata 6 个采样 attn Q8_ROW 张量(132 个总体的均匀抽样)。
naive(现 repack 的 amax/6 + E4M3 最近舍入)vs 9 点 sweep(outer multiplier 0.95/1.0/1.05/1.1 ×
scale exponent shift -0.5..+0.5)的 weight-MSE 对比:

| 张量 | naive relerr | refined best | gain |
|---|---|---|---|
| 6 样本均值 | 9.4489% | 9.4441% | **1.001x** |

## 判决:NOT-WORTH-IMPLEMENTING(当前形态)

1. **误差被 E2M1 代码网格主导**:4-bit 每 16 权重共享 scale 的结构误差 ~9.4% RMS,
   scale 舍入的贡献在噪声内。sweep 的 outer multiplier 全部落在 0.95-1.1 且收益 <0.01pp。
   CHALICE 论文的耦合 sweep 在 MXFP4/NVFP4 上的增益主要来自 output-aware 目标(逐层输出误差)
   而非 weight-MSE——但即便是 output-aware,scale 亚步进自由度在粗网格下仍然边际。
2. **真正的质量余量在别处**(按预期收益排序):
   a. native QAD 权重(训练期量化感知)——repack 重量化本就标注为"validation artifact";
   b. GPTQ/AWQ 式 output-aware 逐列补偿(改动大,进远期);
   c. unembed/expert 覆盖扩大——字节收益远大于质量微调。
3. **repack 工具维持 naive amax 规则不变**——简单、可复现、与 host_quant_row_sf4 镜像一致,
   不引入第二变量。本判决关闭 CHALICE-lite 方向;若未来 native SF4 权重到位后 P3 parity
   显示质量缺口,重开时第一候选是 GPTQ 式 output-aware 而非 scale sweep。
