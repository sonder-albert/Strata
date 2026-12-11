# Wave 45 调研报告（2026-12-02 凌晨）

调研员：wave 45。范围：TensorFold Inkling-2-Mini 设计文档全文（`grantoverton/TensorFold-pr` inkling2-exl3 分支）+ EXL3 量化生态位评估。对照 wave36-44 去重。

## 一、TensorFold Inkling-2-Mini 计划 —— 生态位情报（★★ 上游通道）

来源：`/tmp/tensorfold/docs/design/inkling-2-mini.md`（maintainer 在 PR #4274 2026-11-21 已批准的计划）。

### 关键事实
1. **maintainer 自己在建 host slices + CUDA/Metal/HIP 三个 backend**，社区贡献者只能认领明确未占的 slice 且必须先在 #4274 讨论串声明——**TensorFold 不是我们的上游 PR 主通道**（他们的完成度已经超前且排他）。我们的上游通道维持 strata/llama.cpp/mlx 不变。
2. **专家合约与我们 strata kernel 完全一致**："stored NVFP4/MXFP8 decoded in registers, bf16 activations, FP32 sums, per-expert NVFP4 factor rounded to bf16 on load"——这是第二家（第一家 llama.cpp）独立确认同一合约。**我们 nvfp4 PR 的格式选择获得交叉验证**。
3. **SGLang PR #51926 的 activation quantization 不是合约**：hf_quant_config.json 声明的激活量化在 SM100/SM120 两条路径上 rounding 不同——这是"strictly speaking 有损"的第三方证据，支持我们 nvfp4 kernel 走 lossless dequant 路线而非激活量化路线。
4. **transformers 的 loop 参考实现仍在 open PR**（huggingface/transformers#51050, head 6173a2f6）——transformers 5.24.1 已合入 inkling2_loop 但 loop 部分参考语义以该 PR 为准。
5. 他们的 KV 账与我们独立推导一致：global layers 8 visits × 32KiB/token = 4GiB@128K,32GiB@1M——KV 压缩（LoomKV 类）在 looped 模型上的收益倍率被循环放大 3×，**验证了我们把 KV 压缩列为高优先的判断**。

### 可认领的开放 slice（若未来想贡献）
- CUDA 侧 C1/C2 方向已被 maintainer 排他；EXL3 loader（#3612）状态未明。**Metal slices 全部由 maintainer 自建**。结论：不投入。

## 二、EXL3 生态位评估（★）

- grantoverton 的 Inkling-2-Mini-EXL3 是 EXL3 trellis 量化（turboderp 格式）+ TensorFold engine 承载，目标是给 CUDA/exllama 生态一个高质量低 bit 选项。
- 对我们的意义有限：(a) 我们已有 SQ-10 生产位 + nvfp4 kernel PR（lossless 路线），EXL3 是有损路线替代品；(b) 其量化配方/recipe 仓库（grantoverton/Inkling-2-Mini-EXL3）的 eval 方法论（Top-and-KLD float64 evaluation, ViC305 提出）与 Zeno 的 q66 KLD float64 设计同源——**方法层面已吸收，无需重复**。
- 结论：一档（★），归档不投入。

## 三、合并行动项
1. nvfp4 PR 的 PR 描述里加一句"kernel contract cross-validated against TensorFold's agreed arithmetic (PR #4274) and llama.cpp"——增强 reviewer 信心。
2. KV 压缩优先级维持：looped 模型 KV 放大 3× 是结构性的。
3. TensorFold/EXL3 封闭，不再投入调研资源。
