# Wave 9 社区引擎增量侦察(2026-12-03/04)

范围:nanoattention 浅克隆更新到 `origin/main` 后的 v0.3.4 之后增量;四个社区仓自 2026-12-03 以来的提交增量。只读侦察,未编译、未加载权重。

## 1. nanoattention(`justrach/nanoattention`)

本地状态:原 HEAD `cf13d07` 在 v0.3.5 后;fetch 后 `origin/main` 推进 9 个提交到 `56a44b9`,新增 tag `v0.3.6`、`v0.3.6.1`。v0.3.4 之后实质增量如下。

| commit | 机制一句话 | 判决 | 理由 |
|---|---|---|---|
| `305cb375784386ae5a8ae9400118a3236a643bdf` (`305cb37`) | d2_gate 下把已完成 token 的 logits 在 host 侧复制保存(`d2Keep`),避免等待在 gate 后的下一轮 forward 覆写同一 arena;若 gate 已放弃则重算。 | **ADOPT(正确性必修)** | 这修的是流水线解码读错 logits 的竞态,不是可选加速。贪心 `next()` 路径不增加工作;若采用/对齐 DFlash2 单同步流水线,必须吸收该协议。 |
| `a56a5ef948f12f9ff7e46cebb32258e000988262` (`a56a5ef`) | 把语言引擎导出成 Zig module `nano`,带 `generate/reply`、max_tokens/stop 条件,并用“状态保留 tokens、相同前缀只读差异部分”的会话续接。 | **WATCH** | 是集成接口而非新 kernel/调度优化。prefix reuse 对交互有用,但我们的目标接口已有自有 harness;先记 API 形状,不急着迁。 |
| `02d0edb2a67fec7f938ea984e31724cb1298988b` (`02d0edb`) | Parakeet 语音解码加速:投影权重一次性转置后用 Accelerate `cblas_sgemm` 批量做 RNN-T 输出层,LSTM 门控改用 `vvexpf/vvtanhf`,blank lookahead 以 8 帧一块批打分;encoder 缓存最长相对位置正弦表。 | **REJECT(对 loop decode)** | 数字漂亮(M3 Ultra JFK 52.59→36.17 ms,1.45×;对 MLX 2.25×)但对象是 ASR RNN-T/FastConformer,不是 Inkling looped decode。可借鉴的只有“小循环 batching + host BLAS”的通用思想,非可直接移植机制。 |
| `fcfe14f4ae3f6cb7e334c003f2d891e46b2d9c6a` (`fcfe14f`) / `a13a71cda8f2a4beea10e8cf71c7277eb7bf8b21` (`a13a71c`) | v0.3.6 / v0.3.6.1 版本号、CLI 聚合与发布整理。 | **SKIP** | 无独立推理机制;只作版本锚点。 |
| `0e87654b20d3b09decd6ef23f9a7b5067f0b24b5` (`0e87654`) / `6d02bd023af8193e2cb001ec5850361f52111f88` (`6d02bd0`) / `56a44b9ace39cdc0b7a6ee40ab9316301a68ffb1` (`56a44b9`) | PR 合并节点:分别合入 d2-gate logits fix、nano module、voice engine。 | **SKIP** | 机制已计入对应实质提交。 |
| `90e23ac18ef3e89e1453ad980c1db4dd1aeaf3dc` (`90e23ac`) | 新增 host 端 CAM++ speaker embedding engine,直接读 ONNX wire format 并重打包成 config+safetensors。 | **REJECT** | 声纹/语音应用功能,与 loop 模型 decode 速度无关。 |

结论:nanoattention 本轮唯一必须吸收的是 `305cb37` 的 **d2_gate logits 保持协议**;`a56a5ef` 的 module API 值得观察但不构成 decode 优化。

## 2. `ashhart/TensorFold`

12-03 增量很多。与 decode 速度相关的代表性增量:

| commit | 机制一句话 | 判决 | 理由 |
|---|---|---|---|
| `004b2c9359` 及同组 `TF_GLM_GRAPHS` 系列(至 `1d9a7aef34`) | GLM CUDA 把 verify windows 重放为 CUDA graphs,并以 eager index geometry 作为 graph cache key;失败首启会清除缓存项。 | **WATCH** | 训练后可用且有 byte-for-byte graph-check 思路,但目标是 GLM/CUDA,不是 Apple Metal/Inkling decode。借“按 eager geometry key 防错 replays”的正确性模式。 |
| `3de36f7a3d` / `af043bcc30` / `b7d72816c3` 等 HIP 系列 | Inkling 2 的 short conv/router 在 HIP 下补齐 baseline 与 kernel-contract。 | **REJECT(当前目标)** | HIP 平台地基,不服务 Metal;不影响我们 M 系列 decode。 |
| `569d68ca57` 等 mlx_tf 拆分系列 | 大量 `engines/mlx_tf` 文件拆分,明确标注“without body edits / identical concatenation”。 | **SKIP** | 结构性整理,不改变 kernel 或速度。 |
| `9c0837aece` | Vulkan config 拒绝没有可用 per-token count 的 routed experts。 | **SKIP/WATCH** | 防御性配置校验,非 decode 加速。 |

关键观察:**Inkling 2 Mini EXL3 Metal trellis engine 已上游合并**。上游 PR #5610 标题即 “Inkling 2 Mini on Metal: full EXL3 trellis engine and DFlash2 stack”,merged 2026-12-01,merge commit `a7c58712d5dc7460a3435ae08e49681db2d8352d`,head `8267b6afb179bc2bcf2682d4bfb61999d53ec449`。因此社区主线的 EXL3 Metal 不是私有碎片,已在 `ashhart/TensorFold` 主线可读。

## 3. `grantoverton/TensorFold-pr`(`inkling2-exl3` 系列)

- 分支头:`inkling2-exl3` = `8267b6afb179` (2026-12-01),已作为上游 PR #5610 合入;`inkling2-exl3-speedups` = `2864e2bdba87` (2026-12-03 10:34Z),主题 “changelog: #5791 under Unreleased”。
- 12-03 以来对 `inkling2-exl3` 本身无可列新提交;`inkling2-exl3-speedups` 有新推进,需下一轮看 diff 是否只是 changelog 还是真实 decode 改动。
- EXL3 Metal kernel **开源可读**:`zig/kernels/metal/core/exl3_projection.metal`、`exl3_rows.metal`,加上 host/oracle/bench(`zig/src/core/exl3_projection.zig`,`zig/exl3_projection_bench.zig`)。核心机制一句话:存储态 trellis tile 经映射窗口解码,rotate-in 用固定序 Hadamard,行无关 compensated dot(TwoSum),再 rotate-out;decode row kernel 每 lane 一列按升 k 累加,多行 kernel 在 3–16 行时按测得 crossover 选择 hoisted 路径。
- **没有发现 M1 Max 实测数字**:GitHub code search 对 `grantoverton/TensorFold-pr` 的 `"M1 Max"`/`M1Max` 命中为 0;可见公开数字主要是 M4 Pro / M5 Ultra crossover 或 M5 Ultra decode 改善。判决如下。

| 对象 | 机制一句话 | 判决 | 理由 |
|---|---|---|---|
| `8267b6afb179` / upstream `a7c58712d5dc7460a3435ae08e49681db2d8352d` | Inkling2 Mini EXL3 Metal 全 trellis engine + DFlash2 stack 已上游。 | **TEST** | 完全命中目标(训练后可用、面向 decode、声称 exact)。但无 M1 Max 数字,不能直接 ADOPT;下一步应静态阅读 kernel contract,再在 GPU 空闲时用真实 Inkling2 EXL3 checkpoint 做小面积验证。 |
| `2864e2bdba87` (`inkling2-exl3-speedups`) | 12-03 新推进的 speedups 分支头。 | **WATCH** | 名字高度相关但当前证据只到 changelog 主题;需要看 diff 才能判断是否有可收割机制。 |

## 4. `simplexai-labs/linger`

- `main` HEAD `7a34e9fbd103` (2026-12-03)。12-03 增量集中在 computer-use/团队产品/语音模型下架等,例如 `25d626f3e1` “hide retired voice models”。
- 代码树中未找到 LoopCD/DFlash/Metal/EXL3/Inkling 相关推理路径;近义命中只是 agent `run-loop` 应用逻辑。

| 对象 | 机制一句话 | 判决 | 理由 |
|---|---|---|---|
| `7a34e9fbd103` 等 12-03 增量 | 个人 agent 产品功能与模型目录维护。 | **REJECT** | 不是 LoopCD Metal 推理引擎仓;本轮无 decode kernel/调度机制可收。 |

## 5. `MisakiTaro0414/floodgates`

- `main` HEAD `351b77a66f18` (2026-11-26),12-03 以来无新提交。
- README 关键事实:论文 “Looped Models are Fast Multi-Token Predictors”(arXiv 2611.33896),提供 7 个 pretrained drafters;GSM8K batch1 greedy 加速 3.70×–6.73×(Ouro/Recurrent/Huginn),数字来自单张 A100-80GB。

| 对象 | 机制一句话 | 判决 | 理由 |
|---|---|---|---|
| `351b77a66f18` | 训练 looped model 自身成为多 token predictor/drafter,并发布可下载 drafters 与训练/评测脚本。 | **WATCH** | 不是 Metal kernel,也不是 Inkling2 现成加速;但它是“训练后可用”的 draft 模型路线,和 DFlash2/LoopCD 同源竞争。若我们评估训练型 drafter,优先用它做质量-接受率基线。 |

## 6. 总结判决

- **ADOPT**:nanoattention `305cb37` 的 d2_gate logits host-keep/recompute 协议(正确性前提)。
- **TEST**:TensorFold 上游 Inkling2 Mini EXL3 Metal engine(PR #5610 / merge `a7c58712d5dc`, head `8267b6afb179`),先做静态 contract 阅读,GPU 空后小面积实测;公开证据里 **没有 M1 Max 数字**。
- **WATCH**:`grantoverton/TensorFold-pr` `inkling2-exl3-speedups` (`2864e2bdba87`)、nanoattention `a56a5ef` module API、floodgates 训练型 drafter 路线、TensorFold GLM CUDA graph 正确性模式。
- **REJECT/SKIP**:Parakeet 语音优化、CAM++ voice、linger 12-03 产品增量、HIP/Vulkan/纯重构增量。

## 7. 证据锚点

- nanoattention:`cf13d07..56a44b9`(含 tag `v0.3.6`, `v0.3.6.1`)。
- TensorFold upstream:`main` HEAD `dfd5bb66320e`(2026-12-03 20:47Z);PR #5610 merged 2026-12-01。
- TensorFold-pr:`inkling2-exl3` `8267b6afb179`;`inkling2-exl3-speedups` `2864e2bdba87`;`inkling2-exl3-metal-exl3` `99006e55dd3a`。
- linger:`main` `7a34e9fbd103`。
- floodgates:`main` `351b77a66f18`。
