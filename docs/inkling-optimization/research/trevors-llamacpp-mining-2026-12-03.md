# TrevorS/llama.cpp-inkling2 完整解剖报告

**仓库**: https://github.com/TrevorS/llama.cpp-inkling2（clone 于 `~/dageno-modelbench/refs/llama.cpp-inkling2`，2026-12-03）
**构成**: upstream llama.cpp `9c003a97a` + 17 个 fork commit（`19b277a`..`12de546`）
**核心文件**: `README.md`（benchmark + 放弃清单 + 下一步）、`scripts/inkling2/REVIEW.md`（全部验证证据）、`scripts/inkling2/serve.sh`（服务参数）

先给一句总判断：**他们和我们走的是同一条路（dispatch 数、bitwise、接受率驱动选型），但他们在"图级融合深度"和"验证矩阵"上比我们系统得多；我们真正缺的不是 kernel，而是（a）n-gram 投机通道、（b）MXFP8 原生专家路径、（c）他们那套 exact-matrix/SWA-ring 对抗验证。对照下来我们的融合深度在很多点上反而更深（他们 2105 dispatch/step，我们 M=1 大约同量级但单 CB），最大的纯增量在投机侧。**

---

## A. Commit 清单（17 个，旧→新，按主题排序）

| # | commit | 一句话 | 预期收益 | 移植复杂度 | 移植优先级 |
|---|--------|--------|----------|-----------|-----------|
| 1 | `19b277a` kv-cache: SWA 环尾删除后从第一个被删 cell 续写 | 修复被拒草稿跨过 SWA ring 末端后写头归零的 bug：非 speculative bitwise 不一致，15 token 内 logprob 差涨到 0.2 | 正确性（不修则 spec 输出≠plain decode） | 低 | **P0 — 我们先查自己有没有同样的坑** |
| 2 | `813d02d` graph: 同设备 conv 层共享 slot order | 每层不再重复建 arange/scale/cast 链 | 减节点数，间接减 dispatch | 低 | P3（我们已融合 conv store，可能已隐含） |
| 3 | `0bb588a` common: rollback slots 取 max(draft.n_max, ngram_mod.n_max) | ngram-mod 草稿（最长 7）与 DSpark 草稿共用回滚槽，槽位数要按更长的算 | 正确性（混合投机的前提） | 低（serve 层一行逻辑） | 随 E 项一起 P1 |
| 4 | `184cf07` server: 多于一个 slot 在生成时不发新草稿 | batch 已经够宽时草稿净亏 | 并发场景省 GPU | **极低（几行）** | P1，我们 serve 直接抄 |
| 5 | `0a8d260` metal: Inkling 2 kernels + fusions 主体 | ①2-8 行小批量用 decode kernel、src0 跨行共享读取→每行 bitwise= batch1 ②NVFP4 每 simdgroup 4 行、MoE mat-mat 用 half 不用 bfloat（KLD 0.0016 差异）③FA：>8 query 才用 indexed bias，≤8 用 dense mask per-head ④全套融合：depth mix、short conv+state store、残差+scale、控制器 tanh gate、L2 norm+weight+scale、SITU、per-expert scale、attention output gate、controller norm ⑤FUSION_MAX 16→48 ⑥GGML_METAL_N_CB 可调 | 3541→2105 dispatch/step，这是他们从 37→47.6 tok/s 的主体 | 高（但多数我们已有等价物） | 大部分已持有，差异项见 D |
| 6 | `8badc30` inkling2: 保持 depth mix 布局和节点顺序 | mix() 输出 [n_embd, n_queries, n_tokens] 免去每个输入的 CONT；stack/query/conv taps/残差贴着消费节点进图 | 这是 3541 vs 2105 的一半原因（upstream 布局每个 mix 输入要一个 CONT） | 中 | 我们手写 runner 天然控制顺序，已持有等价物 |
| 7 | `c28b239` metal: 长行二值算子拆到多个 threadgroup | 草稿输出 200k 宽的 add 原来跑在单个 threadgroup，每个 0.3ms | 草稿路径省 ~1ms/步级 | **低** | P2（先 profile 我们 unembed/argmax 之后有没有单 TG 宽 elementwise） |
| 8 | `60ef50e` dspark: 贪心草稿只走 argmax 链 | 每步草稿省 3 次全词表 top-k（贪心根本不用采样分支） | 草稿省时间（他们草稿 5ms 里的可观部分） | **低** | P1（我们 drafter 全在 GPU 上，查一下有没有等价浪费） |
| 9 | `1597454` scripts: 草稿只用 1 个 CPU 线程 + 独立 Q8_0 lm head | 12 线程启动一次要 1.7ms；草稿唯一 CPU 算子是一行 embedding | 服务端草稿延迟 | 低 | P2（我们 drafter 全 GPU，此项多半不适用，验证即可） |
| 10 | `59fbcf2` readme 更新 | — | — | — | — |
| 11 | `9ee682f` ggml: MXFP8 类型（E4M3 + 每 32 值一个 E8M0 scale，128 值块） | 基于 open upstream #26157 改成 128 值块（行 1152 恰好整除），type 44 仅 fork 内 | MXFP8 的地基 | 中 | 见 C |
| 12 | `fb5c63a` metal: MXFP8 mat-vec/mat-mul 复用 BF16 kernel 的求和顺序 | **"E4M3 值 × 2 的幂 scale 在 float/bfloat 里精确，所以来自 BF16 的 MXFP8 权重给出 bitwise 相同结果"** | 无损省一半专家字节 | 中 | 见 C |
| 13 | `db15eb5` llama: 加载时转换权重，模型文件不动 | BF16 专家逐 tensor 验证 roundtrip 逐位相等才转 MXFP8；不精确就留在 BF16；draft 共享 target lm head 时复制一份 Q8_0 | 7.6→3.9 GiB，模型文件保持官方格式 | 中 | 见 C |
| 14 | `9eaaaad` llama: loader 内转换、不进 mapped buffer | 转换后的 BF16 原数据不进 device buffer、用完 unmap；转换缓冲来自 CPU buffer type | 再省 1.1 GiB（净省 3.7 vs 2.6） | 低 | 随 C |
| 15 | `12de546` scripts: prefill ubatch 2048 | 长 prompt 比 512 快 12%，mean KLD 0.0004 | prefill 12% | **低** | P1（我们 prefill 路径值得试 2048/1024 扫描） |
| 16 | `b3708c4` scripts: serve/check/profile 全套工具 | exact-matrix.sh、identity.sh、census.py、spec-sweep.sh 等 | 验证基础设施 | 中 | P0 级价值，见 F |
| 17 | `bfdc9b6` readme: 变更清单 | — | — | — | — |

---

## B. "测过并放弃"清单 + 与我们已知死路对照

README "Measured and dropped" + REVIEW.md 散落条目，逐条对照我们 SKILL.md 里独立验证过的结论：

| 他们测过并放弃的 | 他们的结果 | 我们的对照 | 结论 |
|---|---|---|---|
| 专家权重只过 cache 读一次（streaming load） | 更慢 | 我们 lane-run layout / x-full-staging 也是死路 | **互证**：M1/M4 的统一内存下 expert re-stream 避免不了，省字节只能靠前道压缩和 dedup |
| 多 token NVFP4 MoE mat-vec（每个专家对全部 token 解码一次权重） | 慢 17-25%，寄存器压力 | 我们 INK_MOE_FUSE 0.44x regression、tile tables 移植被降级 | **互证+升级**：在-kernel 复用/寄存器压力路线在 Apple GPU 上双线证伪，别再试 |
| depth mix kernel 加更多 threadgroup | 只占 decode 1% | 我们 megakernel fusion 是主杠杆但 depth mix 本身不是热点 | **互证**：大头在 unembed + expert 流 |
| Q4_0 draft head | 无收益 | 我们 nvfp4 draft 决定性负面、s5k 是甜点 | **互证**：draft 量化越狠越亏，Q8_0/高质量是正确区间 |
| Q8_0 `markov_w2` | 无收益 | （我们未独立测） | 预警：markov head 已经够便宜 |
| target 用 backend sampling | 无收益 | — | 中性 |
| 2 个 command buffer（vs upstream chunked） | 无收益 | 我们单 CB 架构 + host encode 0.28ms vs GPU 32ms | **互证**：CB 数量不是瓶颈，GPU 执行才是 |
| `--spec-draft-p-min` 无 confidence head 时 | 概率确实预测接受率（p≥0.99 → 98% 接受）但每步要给全部 7 个草稿 token 打分，亏大于赚 | 我们 D-cut confidence truncation 是 training-free 方向 | **预警**：纯概率截断死路；但注意他们否定的是"事后打分截断"，不是训练期 confidence head——DFlash recipe 带 confidence head 仍然成立 |
| expert 激活量化（NVFP4/MXFP8 rounding of expert inputs as trained，bitwise 对齐 vLLM） | PPL +0.17-0.19% 变差，GSM8K 打平（McNemar p=1.0），decode -4% → 不合并 | 我们 act-quant 未独立测 | **预警**：激活量化即使"按训练方式对齐"也是净亏，别投 |
| 图缓存（graph rebuild 5ms，1-6% 步触发） | 不值得 | — | 中性 |

**他们还在做但我们已经证伪/降级的**：无——方向上两家高度一致。
**我们知道而他们不知道的**：LoopCD pass-reduction OOD（他们没碰 pass 数）、M=2 近并列 argmax 发散（他们 batch ≤8 bitwise 验证全过，值得用我们的 near-tie case 打他们的 exact-matrix——如果他们也发散，说明这是模型固有而非实现 bug）。

---

## C. MXFP8 专家压缩：无损条件、我们的现状、移植路径

### C.1 bitwise 无损的数学条件

`fb5c63a` commit message 原文：*"E4M3 values times their power-of-two scale are exact in float and bfloat, so MXFP8 weights that come from BF16 give the same results bitwise."*

拆开是两个条件，缺一不可：
1. **可表示性**：每个 BF16 权重值 = E4M3 值 × 2^k。E4M3 有 4 位有效数（1+3），BF16 有 8 位（1+7）；只有当 BF16 值的有效数低 4 位全为 0、且指数范围对齐时，才可逆。这恰好是"从 MXFP8 训练/量化上转 BF16"的权重天然满足的性质。
2. **求和顺序**：mat-vec/mat-mat 必须使用与 BF16 kernel **完全相同的累加顺序**（他们直接复用 BF16 kernel 的 sum 结构，只是把 dequant 换成 `half4(e4m3) * scale`，其中 scale=2^(e-127)×256，整个乘法在 float 中精确无舍入）。

**已验证 Inkling-2-Mini layers 20-23 专家原生就是 MXFP8 量化**：`hf-orig/hf_quant_config.json` 里 layers 20-23 的 expert group 是 `weight_transform: mxfp8_nearest, weight_block_shape: [32,32], scale ue8m0`；layers 0-19 是 nvfp4。GGUF 发布版把这些上转成 BF16，所以"转回 MXFP8"是无损还原，不是再量化。Trevor 的实现甚至不预设这一点——loader 对每个 tensor 做 **roundtrip memcmp 验证**，不精确的留在 BF16（`db15eb5`），这是可以照抄的防御设计。

### C.2 我们的 SQ-10 pack 满足吗？——不满足，而且路径不同

解析 `~/dageno-modelbench/sq10.strata` manifest（v1.1，我直接解了 section 0）：
- trunk 646 个 tensor：500 F32 + 133 Q8_ROW + 12 BF16（全部是 layers 5/11/17/23 的 attn wk_dv/wr_du/wv_dv，小投影）+ 1 S6_K（unembed）
- 专家在 section 4，共 8.0 GiB，codec 组合 `S3_K+S3_K: 658, S3_K+S2_K: 1814, S2_K+S2_K: 585, SF4+SF4: 15` —— **SQ-10 的专家根本不是 BF16，是我们自己的有损 S2/S3 码**（平均约 2.6 bit/值）

所以：**MXFP8 bitwise 无损对 SQ-10 的专家不适用**——S2/S3_K 已经把权重压到 2-3 bit，比 MXFP8（8 bit+scale≈8.25bit）小 3 倍，代价是有损。这不是可逆/不可逆的选择题，是两条路线：

| 路线 | 专家字节 | 正确性 | 32GB M1 Max 适配 |
|---|---|---|---|
| SQ-10 现状（S2/S3_K） | ~8.0 GiB | 有损（但 drafter 已适配，verify 保真） | 能跑，31-42 tok/s 现状 |
| 原生 MXFP8+NVFP4 | ~15+ GiB（MXFP8 4GiB + NVFP4 9GiB+） | bitwise=官方 | **超内存，不可行** |
| 混合：layers 20-23 MXFP8 + 0-19 S码 | ~4+6.7 GiB | 20-23 bitwise、0-19 有损 | 可行但专家总量反而比 SQ-10 大 |

**结论：MXFP8 移植对我们的真实价值不在"省 3.7GB"——我们在 SQ-10 上省不出这个数。真正的移植价值有两个**：
1. 若做原生 NVFP4 pack（SKILL.md 里已定方向：port 原生格式读取 + fp4/e4m3 LUT dequant），layers 20-23 应该同步走 MXFP8 而不是任何再量化，Trevor 的 128 值块布局 + BF16-sums kernel 是现成的 bitwise 参考实现；
2. 他的 **loader 内 roundtrip-verify 模式**（量化后 memcmp 回原值，不合格留原格式）应该成为我们所有重打包工具的标准门禁——我们 SF4 trunk requant 出过 rms_err 9.4% 杀死 drafter 的事故，这个模式本可以当场拦住。

**32GB 机器上省 3.7GB 的正解不是 MXFP8，而是我们已经知道的：unembed S6 358MB、专家 dedup、KV2B**。MXFP8 作为格式进 native pack 计划，不单独排期。

### C.3 顺带可抄：`llama_model_copy_lm_head`（draft 共享 target lm head 时现场量化一份 Q8_0）

他们 drafter 的 lm head 不再随 draft 文件发行，而是加载时从 target 复制并量化成 Q8_0，多线程分行做。我们 drafter 是 3-layer on-GPU，head 路径不同，但如果哪天做 head 瘦身，这个加载时转换模式比离线重打包灵活。

---

## D. Barrier 削减：他们的瓶颈 vs 我们的架构

### D.1 他们的账（README "Next" §1 + REVIEW.md）

- 2105 dispatch/decode step 里有 **1701 个 memory barrier**，每个约 2µs → 理论上限 ~3.4ms/步被 barrier 串行化吃掉（47.6 tok/s ≈ 21ms/步，占 ~16%）
- 实验：把所有 norm→mat-vec barrier 全去掉（输出错误，纯计时）decode 快 4.2%、pp4 快 2%
- 正确做法是把 norm 折进后续 mat-vec kernel，但 BF16/F32 mat-vec 每个 threadgroup 要重算 norm 的和，预期收益减半
- dispatch 构成：530 MUL_MAT、288 controller dispatch（96 控制器的 concat-norm+down+tanh）、94 MUL_MAT_ID、92 SET_ROWS（KV store）、53 RMS_NORM、46 PAD

### D.2 我们的账

我们的架构差异很大：**单 command buffer 48-visit 融合**，barrier 不是 CB 边界而是 encoder 内 `memoryBarrierWithScope:MTLBarrierScopeBuffers`（mtl_rt.mm 确认）。注释里能数出的已做优化：

- fused attn_res_mix_norm：消 ~90 barrier/token
- 3 个（attn,k,v）控制器并发：3 barrier 替代 9，省 144+/token；gain&forget 三路网并发省 96
- fused wo_ud + 4-tap attn_sconv + 残差：消 56+/token
- router+top8+moe_plan 融合：消 48
- 其余大量 `barrier=false` 并发标记

也就是说**他们 README 里"下一步要做"的 norm→matvec 融合，我们在 attn_res_mix_norm/mlp_norm 上已经做掉了一大块**——这是我们的先行项。但注意两点：
1. 他们 barrier 单价 2µs 是 M4 Max 数据；我们 M1 Max `INK_SEGPROF` 在 M=1 上出过 phantom 计时（30-50s/段），**我们没有可信的 per-barrier 成本测量**。他们 2µs/barrier × 我们的剩余 barrier 数是不是值得追，需要先修好 M=1 的段计时或用 INK_TIMELINE 在 verify 步上估。
2. 每 token 32ms 里 ~2.1-2.8GB DRAM 流量是物理下限的大头，barrier 开销即使全消也只是 ~10-15% 量级——**barrier 削减对我们是第二梯队杠杆，排在 unembed/专家字节和 D-cut 之后**。

### D.3 他们有而我们没有的 kernel 级优化

- **≤8 query 用 dense-mask FA**："dense mask per head for up to 8 queries is faster and matches a batch of one"。我们 verify 窗 M=k+1≤8 恰好落在这个区间，要查我们的 FA 路径在 verify 时是否用了 per-head dense mask 等价物，还是走了通用 indexed/sparse 路径。这是**精确性论证**的核心：dense mask 下每行的 softmax 归约顺序与 batch=1 完全一致，所以 bitwise 成立；他们 >8 query 才切 indexed bias（#32740）。
- **2-8 行 decode kernel 共享 src0 读取**：小批量 GEMV 一次读权重服务全部行，既快又保证每行 bitwise=batch1。我们 verify kernel 已有 bitwise-exact 自证（spec-check BITWISE-EXACT），但如果我们的实现是按行独立读取，M=4-8 时他们在权重复读上比我们省 3-7 倍流量——**这可能是 42 vs 113 tok/s 差距的最大单点之一**，需要对照 ink_moe_gu/dn 的行共享结构确认。
- **NVFP4 mat-vec 4 rows/simdgroup + UE4M3 经 fp16 解码**：比 upstream 快 2%，属微调，随 native pack 一起带走。
- **长行二值算子拆 threadgroup**（`c28b239`）：200k 宽 add 单 TG 跑 0.3ms——我们 unembed 之后的 elementwise 链值得同样检查，一行 kernel 配置改动。

---

## E. n-gram + k3 混合投机：机制解剖与 serve 层移植

### E.1 确切机制（common/speculative.cpp + serve.sh）

**不是"组合进同一验证树"，而是串行 fallback + 共享验证槽**：

1. serve.sh 配 `--spec-type ngram-mod,draft-dspark`，n-gram 参数 `n-match 24, n-min 2, n-max 7`，DSpark `n-max 3`。
2. 每个 decode step，`common_speculative_draft()` 按列表顺序调用 impl：**ngram-mod 先**。ngram-mod 拿当前序列末尾 24 个 token 在全局共享的 n-gram 表（4M entries，存的是全 session 历史里出现过的 24-gram 后继）里查：命中且续写 ≥2 token → 产出最长 7 个草稿 token，本步结束（`dp.drafting=false`，后面的 impl 不再跑）；查不到/太短 → 落空，**DSpark 兜底**给 k=3 链。
3. 验证就是普通的多行 verify（n+1 行），**关键约束：batch 总行数 ≤8**——这是他们 FA dense-mask ≤8 优化的配套边界（serve.sh 注释 "batches stay within 8 tokens"）。
4. rollback slots 按 max(draft.n_max=3, ngram_mod.n_max=7) 配（`0bb588a`）——不修这个，n-gram 7 连拒会踩 SWA ring bug（`19b277a`）。
5. 质量反馈环：连续 5 轮接受率 <25% 重置 n-gram 表（n_low 机制）；表占用 >25% 也重置。
6. 服务端调度（`184cf07`）：**多于一个 slot 在生成时完全不发新草稿**——宽 batch 下草稿净亏。

效果（M4 Max，greedy，输出与 spec-off 逐字节相同）：short 47.7→65.0，edit 46.5→**113.3**，replay 45.6→68.6。edit 类 prompt 翻 2.4 倍几乎全来自 n-gram（k3 单独只到 78.9）——**n-gram 吃"回复复述输入"的场景，这恰是 agent 编辑工作负载的主体**。

### E.2 我们 serve 层移植需要什么

我们现状：DSpark 3-layer on-GPU drafter + tree verify，accept 97/117，dspark ~42 tok/s；ink_serve.h 有 STRATA_INK_SPEC=block/tree；**完全没有 n-gram 通道**。

移植清单（按依赖序）：
1. **n-gram 表 + 查找**：纯 host 侧，~200 行。24-match 哈希表、per-seq i_last 增量添加、n_low 重置逻辑。照抄 `common/ngram-mod.cpp` + `speculative.cpp:2562-2740`，无 GPU 涉及。
2. **草稿仲裁**：我们的 spec 驱动目前是单一 drafter；需要在 verify 步前加一个"n-gram 先查，落空再走 GPU drafter"的分支。注意 n-gram 命中时**整个 GPU 草稿 forward 都省了**——edit 场景下 drafter 的 5ms/步大部分被跳过，这是他们 113 tok/s 的一半来源（另一半是接受长度）。
3. **verify 窗兼容**：n-gram 草稿最长 7，需要 verify M=8 行的路径。我们 tree verify 已支持多行，但要确认 M=8 的 verify kernel 行共享/数值与 M=1 bitwise 一致（spec-check 扩展矩阵）。
4. **SWA ring 正确性**：先自查我们有没有 `19b277a` 同款 bug——我们的 SWA ring 是 `pos & 1023`，被拒草稿回滚时写头逻辑要对照审查。**这是 P0 正确性项，比性能优先**。
5. 多 slot 策略（`184cf07`）：我们 serve 层多 slot 并发时草稿开关，几行的事。

预期收益锚点：我们 edit/replay 类负载占比高的话，42 → 80-100+ tok/s 的服务端数字不是夸张——他们在 M4 Max 上 no-spec 47.7 → edit 113.3（2.37x），我们的 drafter 已经在 GPU 上，n-gram 命中时连 drafter 都跳过，理论上我们的上限比他们更高（他们 draft 还有 5ms CPU/GPU 混合成本）。

---

## F. TOP5 移植行动排序

| 排名 | 行动 | 为什么是这个位置 | 复杂度 | 预期收益 |
|---|---|---|---|---|
| **1** | **n-gram 投机通道**（E 项全套：ngram-mod 表 + fallback 仲裁 + 多 slot 停草稿 + rollback  sizing） | 收益/代价比全场最高：纯 host 侧几百行，不动 kernel，直接对标 47.7→113.3 的 edit 场景；我们 agent 编辑负载正是 n-gram 甜点 | 中（serve 层，3-5 天） | 服务端 edit 类 +100-150%，replay +40% |
| **2** | **SWA ring 回滚写头审查 + 修复**（`19b277a` 同款自查） | 正确性炸弹：如果我们的 ring 有同款 bug，所有 spec 数据都在悄悄错；他们证明 greedy 文本能掩盖它、只有 seeded sampling 才暴露——**意味着我们现有的 bitwise 检查可能漏** | 低（审查 1 天，修复几行） | 正确性（无上限） |
| **3** | **verify 窗 M=4-8 的 src0 行共享审查**（对照他们 2-8 行 decode kernel） | 若我们 verify 每行独立读权重，M=4 时浪费 3 倍专家流量——这是 42→60+ 的单点候选；先读 ink_moe_gu/dn 确认，已共享则此项关闭 | 低（审查）/中（改造） | 可能 +20-40% spec 吞吐，或确认已持有 |
| **4** | **seeded-sampling identity 检查**（移植 identity.sh 思路：温度 0.8 固定种子下 spec on/off 的 token+logprob 必须逐位一致，覆盖 ring 末端跨越） | 他们发现 greedy 会掩盖 ring bug——我们所有 spec-check 都是 greedy bitwise，存在同样的盲区。这是把 #2 的修复变成"可验证"的唯一手段 | 低（1-2 天 harness） | 验证基础设施，保护一切后续 spec 工作 |
| **5** | **prefill ubatch 2048 + 长行 elementwise 拆 TG**（`12de546`+`c28b239`） | 两个一行级配置/kernel 改动，合计 prefill +12% 和草稿 elementwise 省 ms 级；风险近零 | 低 | prefill +10% 量级 |

**明确不排进 TOP5 的**：
- MXFP8/原生格式：随 native NVFP4 pack 计划一起走（SKILL.md 已立项），不单独插队；SQ-10 专家是 S 码，省不出 3.7GB
- barrier 削减：我们是单 CB + 大量并发标记，他们 2µs×1701 的账对我们不直接成立；先修 M=1 段计时拿到真实 barrier 成本再说
- 图级融合深度：我们手写 runner 已控制节点顺序，2105 vs 3541 的仗我们早就用另一方式打赢了

---

## 附：可复用工具清单（scripts/inkling2/，直接借鉴价值排序）

1. `identity.sh` — seeded 温度采样下的 spec on/off 同一性检查（他们的"敏感检查"，greedy 遮不住的 bug 它能抓到）
2. `exact-matrix.sh` — batch 1-8 × 回滚槽矩阵 + SWA ring 跨越 8 案例 + dispatch census 三合一
3. `census.py` — GGML_METAL_GRAPH_DEBUG 日志→ dispatch  census，融合回归的报警器（我们可用 INK_SEGPROF 数据做等价物）
4. `decode-dump.cpp` — logits 全量落盘 cmp 对比，可移植为 strata 的 golden 工具
5. `spec-sweep.sh` — k 扫描 + 每次验证文本同一性 + 热漂移控制（他们的血泪：热节流能让数字漂 15-25%，A/B 必须交错跑）
6. `gpu-clocks.md` / `soc-sample.py` — IOReport 免 sudo 功耗/热/带宽计数器
