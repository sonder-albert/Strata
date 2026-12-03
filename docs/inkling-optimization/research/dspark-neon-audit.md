# dspark tap 正确性审计 + Neon-Kernels 移植评估

日期: 2026-12-04 · 纯静态分析(未编译/未运行任何二进制) · 证据全部为行号引用

---

## 第一节:dspark-tap-audit

### 判决: SAFE(默认 3-pass 配置)— 两个怀疑点均不成立;存在一个减-pass 配置的次要缺陷

### 怀疑点 (a):embedding norm —— SAFE

parth-thakre 的跨平台要点:"The drafter's anchor and mask tokens also need Inkling's embedding norm … Without the embedding norm the drafter accepts nothing."

我方实现正确接线,三处独立的 dspark draft 调用点全部传入 `model.llm.embed_norm.weight`:

- `metal/ink_metal_runner.h:4316`(非 tree decode)、`:4636`、`:5013`:
  ```
  d.args = {mod->tw("model.llm.embed.weight"), mod->tw("model.llm.embed_norm.weight"),
            mod->dw("dspark.mask_embed"), mtl::Arg::B(bd_cur), mtl::Arg::V(anchor_tok)};
  ```
- GPU kernel `metal/ink_metal_dspark.metal:111` 注释与实现一致:`slot 0 = rms_norm(embed(anchor_tok), embed_norm_w); slots 1..7 = mask_embed`;`dspark_init_block_bf16`(行 114-139)先对嵌入行求 sum-of-squares 再乘 `norm_w[d]`(`dsp_bf16_to_f32(row[d]) * inv * norm_w[d]`,行 134)。Q8ROW 变体(行 141+)同构。
- 参考侧佐证:sglang `srt/models/inkling2.py` 的 `get_input_embeddings()` 就是 `self.embed_norm(self.embed_tokens(input_ids))`;Neon 的 dflash2.py `draft()` 通过 `self.target.model.language_model.embed(anc)` 复用 trunk 的 normed embed,与我方“trunk embed_norm 权重直接用于 draft 初始化”语义相同。

### 怀疑点 (b):tap 索引按执行计数而非物理层 —— SAFE

parth 原文:"The drafter's taps count executions of Inkling's looped layers and end at the final norm, the convention of Inkling's built-in MTP head."

逐项对照:

1. **tap 集合来源正确**:`metal/ink_metal_common.h:171` 默认 `dspark_taps[4] = {5, 23, 41, 48}`;解析 mtp_config 的 `target_layer_ids` 覆盖(行 325),`.strata` manifest 的 `target_visits` 覆盖(行 676)。HF 原版 `hf-orig/config.json` 的 `target_layer_ids` = `[5, 23, 41, 48]`——48 超出物理层数(24)和 visit 数(48,合法 visit 为 0..47),按定义就是“执行计数 + final norm”语义,物理层计数解释在此处直接不可能。
2. **捕获按执行 visit 索引比对**:`ink_metal_runner.h:2070-2075`,`run_visit(ip, visit, …)` 内 `if (visit == c.dspark_taps[ti])` 在 visit **开始时**把 `b_cur` 复制进 `b_taps4` 槽 0..2。主循环 visit 计数器(:3426 prelude 0..5、:3431-3456 core 三遍 6..41、:3521 coda 42..47)正是执行展开编号。
3. **tap3=48 取 final-norm 输出**:`ink_metal_runner.h:3539-3541`,attn_res_mix + `model.llm.norm` 之后的 `b_h_norm` 复制进 `b_taps4` 槽 3。注释(:3538)明确写 "visit 48 = h_norm"。
4. **参考实现同构**:sglang `srt/models/inkling2.py` 的 `_capture(captures, visit, state)` 同样在每个 layer **执行前**捕获 `state.partial`(prelude `self._capture(captures, i, state)` 在 `layer(...)` 之前;loop core 用 `first_visit + offset` 执行计数),final 捕获 post-final-norm hidden。我方 visit-start 捕获与之逐点对应。
5. **pass 边界语义对齐**:pass_idx>0 时我方先把上一 pass 尾部存入 bank、再把 `b_prelude` 复制回 `b_cur`(:3437-3441),sglang 同样把 state 重置为 prelude_partial。因此 visit 23(pass-1 起点后第 6 层输入)等 tap 点捕获的张量语义两边一致。incoai 官方 sglang patch(`sglang_inkling_dflash2.py`)要求 capture ids "sorted, unique, and end at the final-norm layer visit",且 `set_dspark_layers_to_capture` 注释 "Both drafts use native post-residual visit features and final norm"——我方全部满足。

**残余不确定性(不影响 SAFE 判决的定性,列出以便后续验证)**:tap 捕获的是 visit-start 的 `b_cur`(层输入/部分残差流),与 sglang `state.partial` 结构同构;由于 attn-res 架构中 `partial` 是中间量、spec-check 的逐比特等价只约束最终 logits,tap 张量与 HF/sglang 参考的逐比特一致性从未被独立验证过。但由于训练数据(INK_TAPDUMP)与推理用**同一条捕获路径**收集,即使存在系统性偏差,对原生 dspark 来说训练-推理也是自洽的——这不构成 bug,只影响跨实现蒸馏数据的混用。

### 次要缺陷(非默认路径):减-pass 配置下 tap 41 静默陈旧

- `INK_DECODE_PASSES` / `INK_PREFILL_PASSES` / `INK_PASSES` < 3 时,核心循环只跑 `num_passes_eff` 遍(:3431),执行 visit 永远到不了 41(pass-2 最后一层);coda 锚定(:3521)保证 coda KV 正确但**不补 tap**。结果 `b_taps4` 槽 2 保留上一 decode step 的陈旧值喂给 drafter,无任何告警。
- 该缺陷不影响默认 3-pass 生产配置,但当前 LoopBridge/pass-reduction 实验(ctrlgate leg5/leg6 交互测试)恰好会踩到。
- 最小修复:`num_passes_eff < 3 && step.capture_taps && use_dspark` 时 init 或 step 边界把 `b_taps4` 槽 2 清零并 `fprintf` 一次性警告;或直接在该组合下禁用 dspark draft(fallback draft-off),与 `ee_ok` 已有的 `!step.capture_taps` 互斥模式(:3419)一致。

### 低接受率(23-36%)的正确解释

tap 管线无罪。既有证据(`research/dspark_accept_eval.py` 本地 CPU harness,2026-11-29)已量化:原生 MTP 在 SQ-10 taps 上 teacher-forced per-pos 接受率 [0.42, 0.33, 0.24, 0.19, 0.18, 0.16, 0.16],greedy 前缀 0.77/7,但链式接受塌缩——这是 **bf16 训练分布 vs SQ-10 量化推理分布的 distribution shift**,而非实现错误。社区 31.63% 参照系(incoai 卡 acceptance length 2.95-3.66,MTP/DSpark 列)是 bf16 原生权重上的数字,不可直接比对。既定修复路线不变:用 SQ-10 服务 on-policy 重采 INK_TAPDUMP + DFlash recipe 重训(随机 anchor、position-decay、冻结共享 embed/unembed、Muon+AdamW)。

---

## 第二节:Neon-Kernels 移植评估

仓库: `austindixson/Inkling-2-Mini-Neon-Kernels`(sha b09d6e9,Apache-2.0,纯源码无权重)
基线声明: M3 Max 128GB,MLX 0.32.4,4-bit affine g64(4.668 bpw);stock 48.41 → fused 58.70(+21.2%)→ fused+DFlash2 64.88(+34.0%)tok/s;SHA-256 输出与 unfused 参考 114/114 逐比特一致。M1 Pro:24.53 → 29.16 fused(+18.9%),但 DFlash2 反而 24.25(净亏)。

### 九个 fused kernel 的融合清单(fused_kernels.py 行号)

1. `fused_message_input`(:121-233):一个 dispatch 内完成 unweighted rms_norm(partial) + 12× depth_attention(bank, queries) + 48× unweighted rms_norm(messages)→ 每次 pass 的 message-gate 输入预处理全部合并。
2. `fused_pre_depth_rmsnorm`(:252):非 loop 层 attn-res depth_attention + vec4-strided rms_norm。
3. `fused_pre_depth_down`(:365):loop 层 pre-attn:depth_attention + rms_norm + down_proj GEMV(BN=8/SN=32/TN=4)经 threadgroup 缓冲。
4. `fused_up_tanh_mix + fused_batched_rmsnorm`(:522):up_proj + tanh + forget/message 门控混合 + 批量 rms_norm。
5. `fused_post_conv_depth_down`(:693):post-attn conv 后的 depth_attention + down_proj。
6. `fused_post_conv_depth_rmsnorm`(:891):非 loop 版本的 post 侧。
7. `fused_sliding_qkvr_prep`(:1052):k_sconv + k_l2_clip + v_sconv + v_rms_norm + q_l2_clip + rel_l2_clip + transpose 合成单 dispatch(64 simdgroups,零中间 barrier),40 个 sliding visit/每 token。
8. `fused_moe_sum_post_conv_res`(:1224):MoE 专家加权和 + conv + residual,48 visit 通用。
9. `fused_router_gemv`(:1291):router GEMV,复刻 MLX gemv.h BN=8/SN=32/TN=4 归约序,bf16 权重读带宽减半。

### 实现方式与对 MLX 的依赖

- 全部经 `mx.fast.metal_kernel` inline MSL 注入,**逐 bit 复刻 MLX 的归约树**(rms_norm vec4_strided、depth_attention strided TG=288、gemv.h BN=8/SN=32/TN=4),目标是与 unfused MLX 0.0 max-abs-diff,而不是数学等价——这是其 SHA-256 114/114 的由来。
- `#pragma clang fp contract(off)` + `mul_add_nofma` 精确控制 FMA 收缩;threadgroup 归约完全按 MLX 内部布局(如 2304 维下 TG=288 = 18 simdgroup × 4 元素的双段树)。
- 权重侧依赖 MLX 的 bf16/4-bit affine(g64)格式与 `mx.quantized_matmul`;drafter 侧(dflash2.py)用 `mx.compile` 编译 selector 7 步循环、`_RollingKV` 环形上下文缓冲消除全量 KV copy、32-token 滑动接受率门控 + 自适应 k(bandit EMA 策略,spec_neon.py:52-130)。

### 与我方 strata Metal(C++ MSL)路径的可移植性差距

**差距大,直接移植价值有限;设计模式可借鉴的有两类。**

1. **不可移植的核心**:九个 kernel 的正确性定义是“复刻 MLX 归约树”,而我方正确性定义是“复刻我方 C++ 管线的逐比特行为”(spec-check bitwise 铁律)。两者归约序不同,Neon kernel 抄过来既不会 bit-exact 也不比现有 kernel 更快——我方 trunk 早已是 Q8ROW/SF4/S6 量化格式直读(Neon 是 bf16/affine-4bit),融合面也不同:我方 attnproj 已单 dispatch 融合(ink_attnproj_fused),ctrlcat 并发化已消掉同类 barrier。
2. **可借鉴的模式 A——单 dispatch 内多阶段串联、零中间 barrier**:fused_sliding_qkvr_prep 把 6 个逐元素/小卷积操作合并,正是我方 dispatch-boundary bubbles(M1 Max ~45% 气泡)的削减方向。我方 ShortConv/clip/norm 链在 SWA visit 上仍是多 dispatch,可参考其 TG 布局做一个 strata 原生版本(注意:我方 SWA clip 参数不同,qk_l2_clip=22.627/rel_l2_clip=8.0,语义已在 codecs.metal 有现成实现可组合)。预期收益按我方既有测量纪律属于“dispatch 数不是 M1 瓶颈”的反例区——SF4 fused-attnproj 已证明字节节省≠加速,故优先级中低,只适合在 verify M≥2 的批行上试。
3. **可借鉴的模式 B——drafter 工程而非 kernel**:Neon 的 DFlash2 集成里真正有价值的是三件宿主侧机制:(i) 滚动上下文 KV 环形缓冲(`_RollingKV`,chunk 512,避免每步全量 copy——我方 dspark ctx KV 已是 ring,已具备);(ii) `mx.compile` 化的 7 步 Markov selector——我方 GPU 端 7 步 recurrent 已经零 host sync,已具备且更强;(iii) **32-token 滑动窗口接受率门控 + fallback-to-plain 自适应 k**(spec_neon.py:122-160):接受率跌破阈值时自动退回非 spec 并按 32→64→96 退避探测恢复。这个机制我方 serve 没有,是实现级小成本、鲁棒性收益明确的移植候选(纯 host 逻辑,不需要 Metal 工作)。

### M1-class 上 DFlash2 减速(24.53→24.25)与我方正收益的矛盾解释

不矛盾,差异来源清晰:

1. **MLX 的 verify 成本结构病态**:AUDIT_OPUS.md Finding 1 实测,MLX `ExactQuantizedLinear` 除 lm_head 外全部走 stride-0 batched `quantized_matmul`,**verify 时 S 行各自独立重读全部 attention 投影权重**(S=8 时 attn_linears 4.40→12.58ms,8× 流量);另有 L 份独立 SDPA dispatch/visit(:382-419,8×48=384 次)+ drafter 本体未编译时每块 ~3.65ms。Neon 的 fused kernel 修复了大部分,但 4-bit 量化权重在 verify window 的重读无法靠融合消除——M1 Pro(200GB/s 级带宽)上 verify 边际成本吞掉全部接受率收益。M3 Max(~400-800GB/s)带宽余量大,同一开销占比小,DFlash2 才净赚。
2. **我方架构没有这个问题**:strata verify 路径 M 行共享单次权重流(ink_moe_plan counting-sort 去重 + GEMV 行批化),tree GPU verify 逐比特精确,边际成本 ~15ms/row 且主要是 MoE scatter;host 端无 Python/eager-op 开销(原生 C++ serve,单 command buffer 编码 48 visits)。drafter 本体 100% on-GPU、7 步零 host sync。因此同样 ~3 的 acceptance length 在我方是正收益,在 MLX/M1 上是负收益。
3. 佐证:Neon 自己在 chat 上也要靠 32-token 接受率门控把不赚钱的 drafting 关掉——等于承认其 verify 成本边际紧贴盈亏线。megakernel-zoo 的 M5 Max 数据(copy+verify 合并)同样说明:**当 verify 边际行成本足够低时 spec 是最大单项收益**,问题从来不在 spec 本身,在每行验证的字节成本。

### 结论

- 移植评级:**不移植 kernel,移植机制**。唯一值得落地的两项:(1) host 侧接受率滑动门控 + 自适应退避(对应 nanoattention 的 shouldDisableD2Gate 同款模式,我方研究笔记已标记“每个性能投机需要失败计数器+fallback”);(2) verify M≥2 的 SWA qkvr-prep 单 dispatch 化可作为低优先级实验,须用 TPROF 而非期望值验证。
- 反向证据核对完成:M1 减速是 MLX 框架性 verify 成本(8× 权重重读 + 未编译 eager drafter),与我方原生 C++ 管线的正收益不矛盾。
