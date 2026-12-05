# DSpark acceptance 差距的引擎侧归因分析

日期：2026-12-04
范围：vllm PR #69028(merged 2026-11-21)对照我方 strata-inkling 引擎的 acceptance 差距归因 + M1 Max 盈亏平衡分析。
方法：纯静态代码 + 已有测量数据；未 rebuild 引擎、未跑任何 GPU 实验。
证据分级同 wave53:**[实测]** / **[原文]** / **[推断]**。

---

## 0. 三句话结论

1. **拓扑不是差距来源。** vllm 的 DSpark 与我方是同族架构：block 并行 backbone 一次出全部位置 + sequential recurrent Markov head 注入块内依赖 + 每步一条线性链(chain,非 tree)送 target 一次 forward 验证，`num_speculative_tokens` 两边都是 7。2.088 vs 3.58 的差距发生在**同架构族内部**，排队归因为：draft 权重/tap provenance 未对齐 > trunk 动力学错位(ctrlgate 证据)> 量化目标错配(SQ10 verify vs bf16 训练参照)。
2. **但 acceptance 只是半场比赛。** vllm 的 3.58 在 GB200 上 verify 整步 5.87ms/请求 `[原文]`——边际行接近免费；M1 Max 上我方边际行 ~15ms `[实测]`，紧贴 plain decode ~26-38ms/token 的盈亏线。**相同 acceptance 在两个平台上价值完全不同**：在 M1 Max 即使把 acceptance 修到 3.58,ROI 也被 verify 行成本吃掉大半。修复方向因此是两条腿：acceptance 质量(P0/P1 路径，已在 wave53 立项)+ verify 边际行成本(apple7 D1/D2 移植，infra 线第一杠杆)。
3. **最反直觉的一条**:ctrlgate 把接受率从 62.7% 推到 86.5%(+23.8pp)却只换来 +2% gsm8k wall tok/s——但这个数字**不能**作为"verify 成本吃掉收益"的证据：gsm8k 腿是 `--draft off` 跑的质量对照，+2% 不是 draft-on 端到端数字 `[实测,canonical-evidence.md q54]`。真正的 draft-on 收益证据缺口与 solo-chain 成本曲线缺口是同一个：**混合流量成本拟合非物理(外推负成本),solo 深度扫描从未做过**。这是 infra 测量线的第一优先级。

---

## 1. vllm #69028 的 verify 拓扑(从 patch + upstream main 精读)

来源:`/tmp/vllm69028.patch`(5937 行)+ upstream `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`(main,509 行)。PR 作者 WoosukKwon,merged 2026-11-21。

### 1.1 draft 生成(DSpark speculator)

- **一次并行 backbone forward** 出 `N = num_speculative_tokens` 个 query 位置(anchor-as-first-prediction:anchor 位置预测第一个 draft，不是 bonus),然后 **sequential Markov 采样**从左到右逐个注入前缀依赖：每步把上一个已采样 token 的 Markov embedding 作为 bias 加进当前位置的 base logits `[原文,speculator.py 模块注释]`。
- **linear chain，不是 tree**：每请求每步恰好 N 个 draft,`draft_tokens[:, i]` 逐列写出，无分支。
- 采样是**概率化的**(Gumbel + draft logits cache，供 rejection sampling 保持 target 分布),`draft_logits is None` 时才退化 greedy argmax `[原文]`。confidence head 支持 adaptive verification。
- 全 draft step(backbone forward + Markov loop)被 FULL CUDA graph 捕获，host 零参与。

### 1.2 verify 与 KV/状态管理

- target 一次 forward 验证全链(7 行 draft + anchor 上下文),**loop 模型每个 pass 有独立 KV 与 conv state cache**(`Inkling2AttentionPassCache`),KV manager 与 prefix caching 无需改动 `[原文,PR body]`。
- **per-pass 独立 cache 意味着部分接受回滚天然干净**：被拒位置的 KV 行只是未提交的空闲行，conv state 按 pass 独立快照——这正是我们 INK_SPEC_DEFER_REPAIR 在 Metal ring 上对齐的同一语义(dflash183-cross-audit.md 已审),双方独立撞上验证了设计 `[推断]`。
- `loop_share_cache` 变体(variable-loop research checkpoint)才引入跨 pass 共享，且 DSpark 要求 checkpoint 原生 pass count `[原文]`——生产固定 3-pass 路径不走共享，verify 语义最简单。

### 1.3 官方测量环境(重要：3.58 的成色)

- GSM8K 200 题、**temperature 0**、DSpark 7 tokens、**TP1 GB200**:97.0%,mean acceptance length **3.58** `[原文,PR body]`。
- **verify 成本**:51K context 下 `vllm bench forward`,verify 1/8/32/64 请求整步 **5.87 / 10.40 / 21.16 / 35.02 ms**——1 请求整步(含 draft)<6ms `[原文]`。
- 硬件覆盖 SM90/SM100/SM120-121,**DGX Spark(GB10，统一内存 ~273GB/s，与 M1 Max 同量级带宽)有完整 DSpark 配置**(humming MoE + FP8 target KV + BF16 draft KV + full decode graphs)——证明 DSpark 在带宽受限统一内存平台上也是官方支持路径，不是 HBM 特权玩法 `[原文,docs/models/inkling2.md]`。
- 精度：BF16 projections、FP32 logits、**原始 NVFP4/MXFP8 checkpoint 权重，零转换**;draft KV 在 SM120 强制 BF16(target FP8 cache 描述不了 draft 未归一化值)`[原文]`。

## 2. 我方对照(ink_serve.h + metal runner)

| 维度 | vllm | 我方 strata-inkling | 判定 |
|---|---|---|---|
| draft 拓扑 | block 并行 + sequential recurrent Markov | **同款**:Block-8 Recurrent Markov,GPU 端 7 步零 host sync(`dspark_markov_joint`/`rnn_update` kernels,ink_metal_runner.h L4323-4459) | **同族，非差距** |
| 链结构 | linear chain,N=7 | linear chain,INK_SPEC_ND 默认 7(EMAK 自适应 2/3/5/7) | 一致 |
| verify | target 单 forward 全链 | merged-verify(多 slot 共享 batch)+ copy-prop fused | 我方编排更强 |
| host 开销 | CUDA graph 全捕获 | command buffer 级编排，零 python | 打平 |
| 采样 | 概率 Gumbel + rejection(保持 target 分布) | greedy argmax 为主 | 小差异，wave53 §1.2 已证非主因(T 最优 alpha 也只 0.363 vs greedy 0.362)`[实测]` |
| 验证目标精度 | NVFP4/MXFP8 原始权重，FP32 logits | **SQ10 量化 trunk** | **候选差异点** |
| draft 权重 | 官方 bundled mtp.safetensors | 我方 kaggle 蒸馏 `mtp_ft.safetensors`(3000 步) | **核心差异点** |
| 状态回滚 | per-pass 独立 cache，天然无损 | INK_SPEC_DEFER_REPAIR + Metal ring S1 fix 已对齐 | 已齐平 |

**我方实测 acceptance 现状**(均有出处):

- 离线 teacher-forced gold context:`acc/pos = [0.498, 0.362, 0.313, 0.303, 0.29, 0.265, 0.255]`,prefix_run 1.088/7 `[实测,draft-temp-calibration]`。**pos1 只有 0.50 是第一墙，不是链式衰减**——vllm 若按恒定条件概率反推，3.58 对应每深度约 0.75 的等效条件接受率 `[推断]`。
- 生产 verrow:i=0 接受 0.707,**i3 之后 acceptance 归零是硬墙** `[实测,canonical-evidence.md q54]`。
- 同口径 tokens/step:我方 **2.088** vs 官方 MTP(DSpark)3.52 vs vllm 实测 3.58 vs DFlash2 4.96 `[wave53 §1]`。
- ctrlgate(pass-bias 修 trunk 动力学):接受率 62.7% → **86.5%(+23.8pp)** `[实测,q54]`——**trunk 轨迹错位是 acceptance 的已实证杠杆**。

## 3. Breakeven 量化：M1 Max 的 spec ROI 账

### 3.1 成本结构(实测与缺口分级)

| 项 | 数值 | 出处/置信 |
|---|---:|---|
| plain decode(sq10) | ~26-38 ms/token(37.2-38.0 tok/s 的倒数) | [实测，q54 gsm8k tok/s] |
| verify 边际行(merged batch M>=4) | ~15 ms/行 | [实测，ink_serve.h L1630 注释] |
| vf 行 8-10 rows 中位 | 134-175 ms/周期 | [实测，dcut-implementation]——但线性拟合外推负成本，**非物理，构成混杂** |
| solo-chain 深度成本曲线 | **未测量**——dcut 判决门因此卡住 | 第一优先测量缺口 |
| draft step 成本 | block-8 一次前向 + 7 步 Markov(~0.1ms/步) | [实测，ink_metal_runner L4458 注释] |
| GB200 参照：verify 1 请求整步 | **5.87 ms**(51K ctx，含 draft) | [原文，PR #69028] |

### 3.2 账面推演(参数化，标注假设)

设行成本 c=15ms、链长 nd=4(EMAK 中位)、tokens/step t=2.088:

- verify 成本 ~4x15=60ms + draft ~5ms 约 65ms/周期(未计 base 摊销递减)→ ~32 tok/s,**几乎不赚**(plain 26-38ms/token 区间下沿才持平)`[推断]`。
- 若 t 修到 3.52(官方 MTP 水平)且 nd=7:verify ~105ms + draft → ~45 tok/s——**acceptance 修复单独只值 ~1.3-1.7x，被行成本吃掉大半** `[推断]`。
- 若行成本 c 降到 ~3ms(apple7 D2 column-tile 方向：稀疏 tile 0.093 vs 0.208ms/expert 量级，对方 M1 Max 实测)`[实测]`:t=2.088/nd=4 → ~17ms/周期 ≈ **120+ tok/s 等效，3-4x**；再叠 t=3.5 → 50ms/周期出 4.5 tokens ≈ 90ms plain 等价，**~2.5-3x** 稳定 ROI `[推断]`。
- **结论：在 M1 Max 上，行成本削减的收益兑现乘数大于 acceptance 修复；但 acceptance 不修，行成本再低也只是在错误的链上跑得快。两条腿无先后，可并行。**

### 3.3 ctrlgate +24pp 只换 +2% 的正确读法

gsm8k tok/s 腿是 `--draft off` 质量对照 `[实测,q54 边界澄清]`——**不能**当作"verify 成本吃掉接受收益"的证据。draft-on 的 q53 D-cut 重估才是效率口径：接受率代入后 r*=2 效用效率 0.152→0.197(+30%)，但更深链无用(i3 后硬墙)`[实测]`。EMAK 自适应会在 acceptance 升高时加深链长(nd 5/7 档),把收益再投资进更多 verify 行——**固定 nd 的 A/B 才能分离"收益被行成本吃掉"与"收益被链长再投资吃掉"**，列入待执行。

## 4. 归因候选排序(acceptance 质量轴，怀疑度降序)

1. **draft 权重/tap provenance 未对齐(engine x training 交界)——最高怀疑。** 架构同族已排除拓扑解释；pos1=0.5 的硬墙 + nanoattention 同官方权重实测 4.64 `[wave53 引用]` vs 我方蒸馏权重 2.088 的对比强烈指向权重/摄入路径。tap 的 pass index、层号、位置对齐、unembed 低秩等价性任一 off-by-one 都足以制造 pos1 崩塌。wave53 P0(官方权重摄入判别实验)是**分流器**：官方权重在我方引擎若也只有 ~2.1，立即停止训练线，问题在引擎 tap/verify 路径；若到 4.2+，问题锁定在 distill/repack 链路。
2. **trunk 动力学错位(已实证成分)。** ctrlgate +23.8pp 证明 acceptance 对 trunk 循环轨迹高度敏感——trunk 修对轨迹后 draft 提议被接受率大增。这意味着至少一部分"draft 差"实为"trunk 偏离了 draft 蒸馏时的轨迹分布" `[实测,q54]`。ctrlgate 与 dspark-distill 的联合重校准是 q54 已立的下游项。
3. **量化目标错配(待量化)。** vllm 用原始 NVFP4/MXFP8 + FP32 logits 验证；我方生产是 SQ10 trunk。q43 已实测 SQ10 引入 termination 损伤(noparse 32.8% vs unbound 14%)——logits 噪声同样会移动 argmax、打破 draft 对齐。wave53 P1.5 已立判别式：同 drafter 权重下 bf16 vs SQ10 trunk 的 pos1 差 >5pp 才需适配。注意蒸馏 checkpoint 名 `sq10-dsparkdistill` 暗示教师可能已是 SQ10——若如此此项降级，需核实蒸馏教师配置 `[推断，证据不足]`。
4. **merged-verify batch 效应——低怀疑。** acceptance 是 per-chain 语义，merged 只摊销权重流，不稀释单链接受率；无反证。
5. **copy-prop FAILURE 后遗症——排除。** copy-prop 是收益兑现优化(7.44→5.31ms/event `[实测,M5 Max]`),不影响 acceptance 分子。

**verify 成本轴(独立排序)**:expert scatter/tile 的 GEMV 重复点积(D1)+ 稀疏 tile 无 column 逃逸口(D2)+ dn 侧 t0+=2 多遍点积，均为实现 artifact 非物理墙，apple7 已给出对方 M1 Max 实测参照 `[实测]`。

## 5. 修复方向(按预期收益排序)

### 方向 A:verify 边际行成本削减(infra 线第一杠杆，纯 engine)

- 内容：apple7 D1(live-row 自适应 tile 高度 MMA，约六成已在 `ink_moe_*_sk23_mma` 躺着，缺 live-row 分档)+ D2(1-2 行稀疏 tile 走 column-GEMV 逃逸口 + MOE_MMA_SPLIT=2 K-split)。
- 预期：边际行 15ms → 3-5ms 量级 `[推断，基于对方 M1 Max 实测 0.093 vs 0.208ms/expert]`;spec ROI 从"紧贴盈亏线"变成稳定 2.5-3x。
- 风险：低——行内 chain 固定顺序保逐位；字节共享前提(counting-sort binning)已满足。
- 前置:solo-chain 深度成本曲线测量(见待执行 #1),否则优化前后无法归因。

### 方向 B:acceptance 质量修复(wave53 P0/P1 已在案，本文只补优先级论证)

- P0 官方权重摄入判别(0 训练，半天):DFlash2 官方权重在我方引擎目标 mean_step >= 4.2。**这是分流器，先于一切训练投入。**
- P1 tap provenance 五项审计(0 训练，1 天):pass index / 层号 / 位置对齐 / unembed 低秩等价 / SQ10-vs-bf16 pos1 差。
- 预期：若 P1 命中,pos1 0.5→0.85、tokens/step 2.088→~3.5,叠加方向 A 后 M1 Max 生产 prose 从 ~38 tok/s 向 90-120 tok/s 量级移动 `[推断]`。

**不建议现在做**：架构升级 DFlash2 式 selector(P3)与 OPD(P4)——在 pos1=0.5 的 drafter 上叠架构/训练花哨是在错误的轴上花钱(wave53 §0.3 原判，本文复核成立)。

## 6. 待执行实验清单(GPU 空档后，按序)

1. **solo-chain verify 成本曲线**：深度 1..7 各 >=30 次干净测量(单 slot、无其他流量),定成本表形状——dcut 判决门与方向 A 归因的共同前置。
2. **P0 官方权重摄入判别实验**(wave53 已立项):官方 DFlash2 权重 + 官方 trunk,3-5 个生产 prompt，判 mean_step 与 pos1。
3. **固定 nd 的 ctrlgate speedab 复测**：锁 nd 在 {2,4,7} 三档 ctrlgate on/off,分离"行成本吃掉收益"vs"EMAK 链长再投资"。
4. **蒸馏教师配置核实**(0 GPU):确认 `sq10-dsparkdistill` 的教师是 SQ10 还是 bf16 trunk——决定归因 #3 升级还是排除。
5. **方向 A 落地后的 before/after**：同负载 verrow + speedab,验收标准边际行 <5ms 且 tokens/step 不变(无损)。

---

### 附：本文引用的外部证据快照

- vllm PR #69028 patch 全文:`/tmp/vllm69028.patch`(5937 行，2026-12-04 拉取)
- upstream DSpark speculator:`/tmp/dspark-src/speculator.py`(509 行，main 分支)
- 关键原文(PR body):"verify 1 / 8 / 32 / 64 requests 5.87 / 10.40 / 21.16 / 35.02 ms per step"(51K ctx,TP1 GB200,DSpark);"Inkling 2 Mini TP1 97.0% (mean acceptance length 3.58)"
