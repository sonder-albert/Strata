# DSpark tap provenance 五项审计 + 蒸馏教师配置核实(#4)

日期：2026-12-04
范围：Turing `dspark-acceptance-gap-analysis.md` 归因候选 #4(0 GPU 核实)与 #1 五项清单的静态审计。
方法：纯静态——引擎/vllm/训练 payload 源码对照 + sq10.strata manifest 直读 + unembed 量化链 CPU 数值实验。**未跑 GPU、未 rebuild、未加载模型权重进任何引擎进程**(数值实验只读 safetensors 张量字节)。
仲裁源：vllm upstream main `vllm/models/inkling2/nvidia/dspark.py`(589 行)、`vllm/models/inkling2/nvidia/loop.py` patch 段、`vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`(1051 行)、`vllm/models/inkling2/speculator.py`——快照在 /tmp/vllm-ink-*.py、/tmp/vllm69028.patch。
证据分级：[实测]=本次静态数值实验;[原文]=vendor/vllm 源码直接证据;[推断]=推理结论。

---

## 0. 三句话结论

1. **#4 verdict：教师数据确实是 SQ10 on-policy 采集的**(`--model sq10.strata` 上 INK_TAPDUMP)，归因 #3 在这条轴上按预注册降级；**但核出五个新的/更具体的错配面**，其中两个是确定性语义 bug(ctx anchor off-by-one、f_rnn 错行)、一个是数据构造 bug(变长 ctx 无 mask)、一个是训练稳定性失败(loss 剧烈震荡未收敛)、一个是 vendor-rope provenance 错配(影响 P0 判别实验的正确执行)。
2. **五项清单里"pass index/层号/位置对齐"三项结构性一致(训练↔我方引擎自洽),但与 vendor 语义在 rope 位置上系统性差 +1**——这解释不了蒸馏权重自身的问题(蒸馏是自洽的),却能解释官方 mtp 在我方引擎的崩塌，并且**是 wave53 P0 判别实验(官方权重摄入)的隐藏混淆变量：P0 若不修 rope 直接跑，测的是"rope 错位的官方权重"而不是官方权重**。
3. **归因排序影响：#1 从"未对齐嫌疑"升级为"已坐实多处错位"**——但错位大头在**训练数据构造与训练过程**，不在引擎采集侧。修复优先级：重训数据管线(ctx 去掉 anchor 行 + 变长 mask + 稳定训练)> f_rnn 行选择修复(引擎小改)> rope 对齐(引擎小改,P0 前置)> 量化面(已量化，非主因)。

---

## 1. #4 蒸馏教师配置核实——verdict

| 面 | 事实 | 出处 |
|---|---|---|
| tap 数据采集引擎 | `sq10.strata` + `--draft off`，INK_TAPDUMP 二进制行 | `terminal/tools/inkling_tap_collect.py` 头部注释 + run_engine() |
| 训练 payload 数据 | `inkling-sq10-distill-taps`/`distill_windows.npz`,3000 窗 × 77 pos,"reassembling 4 parts" | `dspark_distill.py` main;train_log.txt 首行 |
| 训练中 embed/unembed/embed_norm | **bf16 HF 原始权重**(`thinkingmachines/Inkling-2-Mini` 的 model-00001),非 SQ10 量化版 | `dspark_distill.py` weights 段 |
| 生产 SQ10 pack 的 embed/unembed | **embed.weight = Q8_ROW,unembed.weight = S6_K**(manifest 直读，见 §3.4) | sq10.strata section 0 |
| 生产 dspark 权重格式 | matmuls S5_K、markov_w1/rnn_proj/hidden_out Q8_ROW、norms F32(manifest 直读) | 同上 |

**Verdict：教师(hidden/tap 分布来源)= SQ10 trunk,✅ 符合 on-policy 意图，归因 #3 在"教师 trunk 精度"轴上降级。[原文]**
**但蒸馏暴露了一个更细的错配：训练时 draft 的 base logits 走 bf16 unembed、embed 行走 bf16 embed，而生产二者都被量化(Q8/S6)。蒸馏学到的补偿对象因此少算了 embed/unembed 量化噪声——见 §3.4 的量化影响实测。[原文+实测]**

附带事实(重要):train_log.txt 显示训练**未收敛**——3000 步全程 loss 在 0.64↔7.59 间剧烈震荡、acc 在 0.07↔0.79 间跳变(batch=2、Muon lr=1e-3、无 warmup 的直接后果)。final checkpoint 是"最后一个落点",不是收敛点。wave34/q42 观察到的 offline 改善+live 劣化，在"训练本身不稳定"之外还有 §2 的结构性原因。[原文]

## 2. 本次新坐实的三个确定性错位(按严重度排序)

### 2.1 [BLOCKER] 训练数据 ctx 包含 anchor 行，生产引擎(我方与 vendor 皆然)不可能有该行 —— 数据构造 off-by-one

- **训练**:`t4[bi, :a_+1] = taps[w_, :a_+1]`(dspark_distill.py:374)——ctx 含窗口内 `0..a_` **含 anchor 自身**的 target 特征行;`apos[bi] = abspos[w_, a_]`(:379)。
- **生产物理事实**：草稿时刻 anchor token 是最新采样、**尚未被 target 处理**的 token——它的 tap hidden state 根本不存在。我方 ctx cache 来自 verify forward 行(anchor 行在 verify 批里被处理，但那发生在草稿**之后**),`dspark_block_attn` 的 `n_ctx = max(0, apos - c0)`(ink_metal_dspark.metal:218)只读 `[c0, apos-1]`;vendor 同样：`valid_ctx_end` 只到已处理行(dflash/speculator.py:838-848),bonus/anchor 的 input 行在草稿时还未进 target forward。
- **后果**：训练时 draft attention 的 ctx 里总有最相关的一行(anchor 位置，SWA 层还是 rope 距离最近的 key);生产时该行**确定性缺失**。每个 decode 草稿都在训练分布外运行，且缺失的恰好是条件信息最强的一行。[推断：pos1 崩塌的可信主贡献者之一]
- **修法(零引擎改动)**:`Cs = [a_+1]` → `Cs = [a_]`,ctx 只取 `taps[w_, :a_]`,ctx rope 位置同步截断。引擎侧无需也无法"补上"anchor 行。

### 2.2 [BLOCKER] f_rnn 行选择三方全错位：vendor 语义 = apos-1(最后已提交行),我方引擎写链尾草稿行,v1 训练用 anchor 行

勘误(2026-12-04 v2 管线编写时复核):本节初版把 vendor 语义误述为"anchor 行"。严格推演 `prepare_context_anchor`(inkling2/speculator.py:52-58)后正确结论是：
- **vendor**:`ends = query_start_loc[i+1] - num_rejected`,`rows = hidden_states[ends - 1]`——最后 valid **输入行** = anchor 输入行 + 被接受草稿行中的最后一行 = **最后已提交 token(apos-1)** 的特征。引擎 buffer 注释 "for pos = apos - 1"(ink_metal_runner.h:263)与之一致，是同一契约。[原文]
- **我方引擎**:`run_graph` 尾部 `if (step.capture_taps && use_dspark && !is_tree)` 对**所有 M 行**循环覆写 `dsp_frnn_slot`(ink_metal_runner.h:4228-4233)。verify 批的行序是 row0=anchor、row1..7=链上草稿 token,**最后写入的是 row M-1(链尾草稿行)的 f_rnn**——只在全接受时恰好等于正确行；部分接受时是未 commit 的拒绝行，纯粹错误。[原文+推断]
- **v1 训练**:anchor_taps = `tt4[bi, Cs[bi]-1]`,v1 Cs-1 = a_ = **anchor 行(apos)**——比正确值(apos-1)偏 +1,是数据侧第四个错位(初版漏报，v2 管线已修:gather 行 clens-1 = a_-1)。
- **修法**：引擎侧 accept 解析后按 committed 前缀末行(row index = n_accepted,row0 为 anchor 输入行)回放写入 `dsp_frnn_slot`(`dsp_frnn_tmp` 每行都在,行索引已知);训练侧已随 v2 修复。引擎改动列入 wave53 P1，需 leader 决策是否进 binswap 序列。

### 2.3 [HIGH] 训练 ctx 变长无 attention mask：尾部 zero-tap 行以满分注意力权重参与

- 训练 batch 内不同 anchor 的 ctx 长度不一,`C = max(Cs)`，短样本 ctx 尾部填零(dspark_distill.py:365-377)。`kmask` 只屏蔽 SWA 窗口外位置(:146-151),**不屏蔽 padding**。zero tap 行 → mix=0 → rmsnorm(0)≈0 → k=v=0 → qk=0,softmax 权重 e^0=1 为满分;C-a-1 个幽灵行分走注意力质量，且越是早期位置(短 ctx)稀释越重。[原文]
- 生产无任何幽灵行。后果：训练学到的 attention 分布系统性偏"软",与 2.1 叠加放大分布错位。[推断]
- **修法**：按 pos_ctx 构造 padding mask(`pos_ctx` 尾部为 0 与真实 pos0 区分，或直接用 `arange(C) < Cs[bi]`)。

## 3. 五项审计逐项结论

### 3.1 pass index —— 结构一致 ✅(附一个语义边界)

- 引擎 capture:`b_taps4[0..2]` = visit 入口(即上一 visit 输出)的 `b_cur`,visit {5,23,41}(ink_metal_runner.h:2104-2109);`b_taps4[3]` = `b_h_norm` post-final-norm(:3576-3578)。
- vendor:`if visit in self.aux_hidden_state_layers: aux_hidden_states.append(stack[num_blocks].clone())` 在 `_run_layer` **之前**(vllm loop.py patch:+378-379)——同为"visit 入口/输入"语义;patch 注释从 "target layer ids" 改为 "target layer visits",确认编号是 unrolled visit 轴。[原文]
- visit 映射(loop_config core_start=6/core_end=18/num_passes=3,manifest 直读):v5 = prelude 末层输入侧、v23 = pass1·phys11 输入、v41 = pass2·phys17(末 core 层)输入、v48 = 最终 norm 输出。**引擎与 vendor 的 capture 时点与编号方案一致。**
- 语义边界：vendor 抓的是 attn_res `stack[num_blocks]`(partial hidden),我方抓的是 `b_cur`——两者是否逐位等价属于 target 前向本身的等价性(wave34b 已审计关闭 capture 点位；本文不重复数值论证)。训练/生产同源(都来自我方 tapdump),**对蒸馏而言此轴自洽，不构成 provenance 错位**。[推断]

### 3.2 层号/visit 编号 —— 一致 ✅

sq10.strata manifest `mtp_config.target_layer_ids = [5,23,41,48]`(直读 section 0),与引擎默认 `dspark_taps[4]={5,23,41,48}`(ink_metal_common.h:171)、训练注释期望、vendor mtp_config 全部一致。capture 与 mix 的 fuse_weight 行序(li=0,1,2 + row3)两侧一致。[原文]

### 3.3 位置对齐 —— 数据面一致 ✅,但 rope provenance 与 vendor 差 +1 ⚠️(P0 前置项)

- tapdump `pos` = `step.pos[row]` 绝对流位置(ink_metal_runner.h:4108);npz `pos` 透传；训练 `abspos` 用于 query rope(`apos + row`,dspark_distill.py:129)与 ctx rope——**内部自洽** ✅。[原文]
- **vendor 分歧**:fill-in 布局 `query_pos = last_valid_pos + 1 + query_off`(dflash/speculator.py:895)——anchor query 的 rope 位置是 **apos+1**(语义：anchor 是要预测 apos+1 的输入，按"输出位置"编号)。我方 metal `ang = float(apos + b) * freq`(ink_metal_dspark.metal:183)与训练 harness 都用 **apos**。[原文]
- 后果分层：
  a) **蒸馏链自洽**(训练与我方引擎同用 apos)——不构成蒸馏内的错位；
  b) **官方 mtp 是按 vendor apos+1 训练的**——它在我方引擎上跑动时所有 draft 行 rope 系统性移一位。theta=1e6 下低频维几乎无感，但最高频维(freq≈1)相移 1 rad——**这是官方权重在我方引擎崩塌的一个独立候选机制，且与量化无关**;
  c) **wave53 P0 判别实验直接被污染**：不修 rope 就用官方权重测,"mean_step≥4.2 则问题在 distill/repack"的分流逻辑不成立——测低分可能是 rope 而非摄入链。**P0 执行前必须先决策 rope 对齐**(或至少双臂：官方权重 × 引擎现状 vs 引擎 rope+1 补丁)。[推断，P0 前置]
- SWA ctx 窗口：训练 `c0 = apos-1024` 含 anchor 共 1025 keys;metal `c0 = apos-1024` 但 n_ctx 不含 anchor 共 1024 keys——随 2.1 一并修复;vendor `window = sliding_window_size + block = 1032`(paged cache 口径,含 block 自身 8 行 → ctx 侧 1024 keys,与 metal 一致、与训练差 anchor 一行,再次指向 2.1 的数据侧错位)。[原文]

### 3.4 unembed 低秩等价 —— 线性折叠恒等式成立 ✅,但生产精度链有损且训练未按此对齐 ⚠️(已量化，非主因)

- 恒等式:`(h + bias) @ U^T + latent @ (U @ H_o)^T` vs `h @ U^T + (H_o·latent + bias) @ U^T` —— 矩阵乘线性性下严格恒等。engine 用 fold 路径(省一半 unembed 流量),数学上无近似。[原文]
- **但三条精度链互不相同**:
  - vendor:fp64 fold(`hidden_out.weight.double()`,`lm_head @ projection` in fp64,nvidia/dspark.py markov_head.fold)+ bf16 lm_head——近无损;[原文]
  - 训练:fp32 直乘 bf16 unembed——无损;
  - 我方生产:unembed **S6_K**(manifest 直读)× hidden_out **Q8_ROW** → fp16 转置 → fp32 累加 → **M_eff 再 per-row Q8**。[原文]
- **静态数值实验(本次，CPU,hf-unbound 原始 bf16 权重)**:[实测]
  - unembed S6_K 矩阵相对误差 **2.41%**;hidden_out Q8_ROW 0.70%;fp16 化 ~0%;
  - M_eff 生产全链 vs 精确值相对误差 **2.17%**(其中 q8 终量化贡献 0.70%,S6 unembed 是主源);
  - 合成 latent/hidden 下 base logits(S6 vs bf16)argmax 翻转率 **6.7%**,全 logits(含 M_eff 修正项)翻转率 **4.7%**;correction 项 RMS 1.045 时量化噪声 RMS 仅 0.022。
  - 解读：量化噪声把 draft logits 面推离训练所见(bf16)面，单层噪声 ~2% RMS、top1 翻转个位数百分比——**显著但不足以解释 pos1=0.5 vs 离线 0.79 的崩塌幅度**;且 ctrlgate 系实验已证明 trunk 轨迹对 acceptance 的一阶影响更大。**结论：量化面是二阶劣化项，非主因；与归因 #3 的"降级"判决一致，但理由从"教师已是 SQ10"精确化为"教师是 SQ10 而 embed/unembed/meff 面未对齐,残差 ~2% 量级"。**
- 附带：SQ10 pack embed.weight = Q8_ROW,anchor embed 输入同样带噪；训练用 bf16 embed。[实测/原文]

### 3.5 SQ10-vs-bf16 pos1 差 —— 需 GPU(维持 wave53 P1.5 判别式)

静态无法替代：需要同一 drafter 权重在 SQ10 trunk vs bf16 trunk 上的 pos1 对照(预注册阈值 5pp)。标注 **需 GPU**。注意执行时若用官方权重必须先处理 §3.3 的 rope 问题，否则测量被污染。

## 4. 归因排序影响(对 Turing 排序的修正)

| 原排序 | 修正后 | 依据 |
|---|---|---|
| ① draft 权重/tap provenance | **坐实并分解**：引擎采集侧 capture 点位无罪(3.1/3.2 一致),错位在 (a) 训练数据构造 ctx+anchor off-by-one (b) f_rnn 错行 (c) 变长无 mask (d) 训练未收敛——**四个都是可修复的实现 bug，不是架构或方法论问题** | §2 |
| ② trunk 动力学错位 | 维持(ctrlgate +23.8pp 实证不动) | — |
| ③ 量化目标错配 | **降级但保留二阶项**：教师确为 SQ10;embed/unembed/meff 面残差 ~2% RMS、top1 翻转 4.7-6.7%,不足以解释主崩塌 | §1/§3.4 |
| ④ 蒸馏教师配置 | **已结案(本文)**:SQ10 教师确认 | §1 |
| (新增⑤) rope provenance vs vendor | **升级独立项**:apos vs apos+1,影响官方权重摄入与 P0 判别实验的正确性 | §3.3 |

**对 wave53 执行顺序的直接修正**:P0(官方权重摄入判别)之前必须先决策 rope 对齐，否则分流器读数无效;P1 五项审计中四项已被本文静态关闭，剩 SQ10-vs-bf16 pos1 差一项需 GPU。

## 5. 修复建议(按杠杆排序，全部留给 leader 决策)

1. **重训数据管线修复(零引擎改动，纯 payload)**:ctx 去 anchor 行(Cs=a_)+ 变长 padding mask + 训练稳定化(batch≥16 或梯度累积、lr warmup/衰减、loss 监控早停)。这是 acceptance 修复的第一杠杆——现有 mtp_ft 是在三个结构性错误上训练的，继续迭代它是浪费 Kaggle 配额。
2. **f_rnn 行选择修复(引擎小改)**:verify 后按 committed 前缀末行(row index = n_accepted)写 dsp_frnn_slot。bitwise 影响面限于草稿链，verify/输出流不变。进 binswap 序列需 leader 排期。训练侧对应错位已随 dspark_distill_v2 修复(见 §2.2 勘误)。
3. **rope 对齐决策(引擎小改，P0 前置)**:draft query rope 从 apos+b 改 (apos+1)+b 以匹配 vendor——改动后我方自训权重需同步重训(训练 harness 同改),或保持 apos 但 P0 实验必须双臂对照。**不应静默改，需 leader 裁决。**
4. 量化面(meff/unembed)暂不动作——2% 量级二阶项，等前三项落地后复测再定。

## 6. 本文证据快照位置

- vllm 源码快照:/tmp/vllm-ink-nvidia-dspark.py、/tmp/vllm-ink-speculator.py、/tmp/vllm-dflash-speculator.py、/tmp/vllm69028.patch(loop.diff 截取 /tmp/vllm69028-loop.diff)
- 数值实验：一次性 python(未存盘，参数与结果在 §3.4 全文)；输入权重 ~/dageno-modelbench/hf-unbound/{model-00001-of-00001.safetensors, mtp.safetensors}
- manifest 直读:sq10.strata section 0(build=SQ-10,格式表见 §1)
