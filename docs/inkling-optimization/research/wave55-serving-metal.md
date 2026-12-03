# Wave 55 — Serving / Metal 生产级优化增量：host 往返、带宽摊销、量化直读、分配复用

调研日期:2026-12-03 · 预算:最多 12 次外部检索(实际用 10 次,全部 GitHub 一手 commit/release/文件)
范围:continuous batching、row-packing、Metal/MLX/oMLX/vllm-mlx 生态中 2026-09 末~12-03 的可移植证据。
排除(不再重复):wave53-cbserver 全部结论(vLLM/Sarathi/SGLang/SpecDecode-Bench 文献判决、mlx-lm BatchGenerator 分 pass 语义、vllm-mlx 5 并发曲线)、wave54-floodgates、survey-wave8 的 oMLX PR5836/5838/5837/5845/5874、nanoattention 152tok/s 拆解、ExactLoop/PackLoop。
本地锚点:`engine/src/inkling2/ink_serve.h`(serve_pool 调度)与 `engine/src/inkling2/metal/{ink_metal_backend.mm,ink_metal_runner.h}`、`engine/metal/src/mtl_rt.mm`,均在 strata-fork 当前工作区读取,行号为本次调研快照。未跑 GPU、未改代码。

证据分级:[PR]=GitHub PR 原文/合并记录,[commit]=合并 commit 原文,[release]=发布说明,[原文]=仓库内文档原文,[推断]=本地推断(无直接外部出处)。

---

## 0. 一句话总览

本轮最大增量不是"再发明一个调度器",而是三件可立即写进 cb-server v2 零件清单的事:

1. **mlx-lm 上游已经长出一个全新的 Server V2**(server_v2,2026-11 月持续合并),把 batch prefill、内存 checkpoint、decode 并发、分布式多机放进一个 engine——它与 strata 的 row 级 PassComposer 在"prefill 不阻塞 decode"上方向一致,但它官方承认 **decode 仍是 padding 批、无投机解码、无 KV 量化**。这说明 wave53 的分 pass 判决在上游已经被重写了一遍,而 **row-packing/verify/量化这三件事依旧只有 strata 自己在做**。[commit/原文]
2. **verify 侧"进一步批化"在 oMLX 已被实测否定**:multi-row 的 MTP top-k/验收批化在 batch 2/4 **无收益,代码被回撤**;同时 4-bit kept-context 这种省带宽优化在一天之内就制造了一个"静默形状回退→引擎报错"型故障(commit `cfcfc5b`)。对 strata 的直接含义:verify 的跨行摊薄必须停留在 **权重流/解量化一次** 这一层(graft 一次 expert/unembed,服务所有行),不要下沉到 acceptance/top-k 的跨行批化。[commit]
3. **Metal/MLX v0.32.5 已经成体系地提供了"量化直读 + spec 中行数专用 kernel"**:`affine qmv_mma`/`qmv_nax`(支持 2/3/4/5/6-bit、3–16 行、M1/M2 从 4 行启用)、`sdpa_split`(明确为 speculative decoding 的中等行数而加)、fp4 直读 qmm、split-k 路径。这是 verify gather/attention 量化直读在框架层的官方先例,和 wave8 的 oMLX 2/3-bit gather 是同族证据但来源不同。[release]

---

## 1. Server V2(mlx-lm upstream):prefill/decode 分离被官方重写,但 verify/量化仍未进场

### 证据

- mlx-lm `main` 在 2026-10 末~11 月合并了一个大 commit `Server V2 (#2040)`(合并时间约 2026-11-24),`server_v2` 目录成为独立 engine。其 squashed commit 序列里明确出现:`Add initial scheduler`、`Distributed server`、`Create/free gen and cache`、`Expose cache limit to serve`、`Better max tokens given memory`、`Use ckpts to restore when computing the mem`、`Free memory before request`、`Add back batched prefill`、`Use decode_concurrency`、`Drop the scheduler`(最终合入一个 engine/worker 模型)。[commit `6fe0ce48`]
- `mlx_lm/SERVER_V2.md`(main,2026-11-30 快照)明说:
  - "**The decode batch pads each request to the longest one**, so with long prompts, lower `--decode-concurrency` to use less memory. Paged attention, which does not pad, will be explored in the future."
  - 与 `mlx_lm.server` 的差异:`--prefill-step-size` 默认 **512**(旧 server 2048)、`--max-tokens` 8192。
  - 尚未支持:speculative decoding、images、KV cache quantization、不可 batch 的 cache。[原文]
- 同一文件还说 `With mlx.launch, it serves one model from several machines, and rank 0 serves HTTP`。[原文]

### 对 strata 的判断

- 方向确认:上游正式把 **prefill 分块(step 512)+ decode 独立调度 + 按内存算 max tokens/checkpoint 恢复** 做成默认路径,而不是把 prefill 混进 decode 行。这与 wave53 对"prefill 不得阻塞 verify"的结论一致,且现在有了 upstream 的工程形态背书。[推断]
- 但它在 decode 上仍是 **padding 批** 且没有 spec/量化。也就是说:strata 的"按行打包 verify 窗口、按槽 grouping、量化直读"在上游没有替代实现,**不需要照抄 server_v2 的 padding 批形**。[推断]

### 可移植 patch 点

- `engine/src/inkling2/ink_serve.h` ~L1850 `fill_prefill_rows` + cut-3 注释(L1609-1640):把 `prefill-step-size=512` 作为 chunk 上限参考(现有 chunk 512 与上游默认值同量级,无需改默认值);真正要补的是**显式把"prefill 不阻塞 verify"写成 PassComposer 的验收 KPI**(wave53 §5.1 的三条),上游没有替你做这一步。[推断]
- 可失败验证:固定同机同负载,对比 (a) 现状 (b) prefill chunk 减半/加倍 时 decode slot 的 ITL 退化;若 ITL 退化 <10% 说明阻塞不在 prefill,继续压缩 PassComposer 无收益。

---

## 2. verify 侧"再批化"已被证伪:batch 2/4 的 multi-row top-k 无收益

### 证据

oMLX `main` commit `dd655ac`(`perf(sampling): select sorted top-k log-probs in Metal to shorten MTP cycles (#5883)`,2026-12-03 合并)的第二段 commit message:

> "fix(sampling): wait for every simdgroup before the top-k merge reuses its scratch … **Multi-row verification goes back to the existing path, since batching its top-k showed no gain at batch 2 or 4**, and the unused normalize argument of _sample_draft_sparse is gone."

同一段还记录了一个 simdgroup race(某 simdgroup 未写完 scratch,下一个 merge 就读,导致 log-prob 被 block-max 污染)。[commit]

### 对 strata 的判断

- strata 的 target verify 本来就是"一次 unembed 流 + 每行各自 argmax/top-k"(`forward_batch_cand`/`forward_batch_argmax`,`ink_metal_backend.mm` L644-723 / L729-820),**权重摊薄发生在 unembed 这一层,不在 acceptance 层**。oMLX 的负结果正好印证了这条边界:把 **acceptance 的 top-k/归并** 再按行批化,没有收益还引入 race。[推断]
- 因此对 cb-server v2,merged verify 的正确优化方向是 **减少每行权重/解量化字节**,不是给 verify 的 top-k 再套一层跨行 batch。[推断]

### 可移植 patch 点

- 保持 `ink_serve.h` L2290-2316 的优先级(`use_amax` → `use_cand` → full logits)不变;**不要**在 serve 侧引入"多 slot 共享一个跨行 acceptance kernel"的实验。[推断]
- 需要补的小修:`forward_batch_argmax` 在 `nrows>4 且非 fused` 时走 b_logits 材料化回退(L707-715),这里的 finite 检查是 host 侧 g%67 采样。若未来把 fused 路径扩展到 >16 行,必须同时把 finite-flag 写回路径一并扩展,否则大窗口 verify 会静默丢失 nonfinite 保护(q50 教训同族)。[推断]
- 可失败验证:在 `--spec-check` 下强制 `STRATA_INK_NO_FUSED_TOPK=1` 与默认 fused 对比,确认 bit-exact;并人为注入一个 NaN 行验证 finite 标志在每条允许路径都生效。

---

## 3. 量化直读的框架层先例:MLX v0.32.5 的 spec/verify 专用 kernel

### 证据(v0.32.5 release,2026-11-25)

以下条目全部出现在 `mlx` v0.32.5 的 "What's Changed":[release]

- `[Metal] Add sdpa_split kernels for mid rows for speculative decoding`(PR #4723)——明确按"speculative decoding 的中等行数"命名。
- `[Metal] Add affine qmv_mma for 3-16 rows`(PR #4787)、`[Metal] Use affine qmv_mma on M1 and M2 Ultra from 4 rows`(PR #4890)、`[Metal] Add 2,3,5 and 6 bits to affine qmv_mma`(PR #4860)。
- `[Metal] Add qmv_mma/qmv_nax kernels for 6-16 rows with large N/K`(PR #4712)、`[Metal] Add staged affine_qmm_t_nax kernels with split-k`(PR #4682)、`[Metal] Add fast route for dequantizing fp4 to half in fp_qmm_t`(PR #4709)。
- 底层基建:`MetalAllocator::malloc(0) leads to undefined behavior`(PR #4881)、`Do not wire user provided buffers`(PR #4883)、`Fixed the race on the Metal allocator's memory stats`(PR #4885)、`Don't allocate inside quantize_impl`(PR #4930)。

### 对 strata 的判断

- 这给出与 wave8 的 oMLX 2/3-bit gather 同族的**框架级证据**:量化权重的"行数 3–16 的 GEMV 直读"是上游已经精细调优的方向,而不是一个边缘技巧。对 M1 Max 的 verify 边际(~15ms/行,其中 ~5.7ms/行是不可约权重字节),方向是把每行读权重的 **字节数** 降下来(S6/SF4/NVFP4 直读),而不是靠再堆行。[推断]
- 注意:这些是 MLX 的 kernel 名,**不能直接搬进 strata 的 Metal 代码**(两套 IR/调度)。可移植的是 **设计参数**(行数分段、bits 覆盖、split-k、mid-rows 专用 sdpa)而非代码本身。[推断]

### 可移植 patch 点

- verify unembed:`ink_metal_backend.mm` L683-689 目前 fused unembed+topk 只在 `nrows ∈ [5,16] 且 unembed 为 FMT_S6` 时启用。若未来把 unembed 换成 SF4/NVFP4,需要同步扩展 fused 分支的格式谓词,否则 verify 会静默退回材料化路径。可失败验证:`--lin-sf4-check` 类合成检查 + `--spec-check` 在 unembed 新格式下保持 bit-exact。[推断]
- attention verify 行数分布恰好在 2–8(DFlash2/copy 链)区间,与 `sdpa_split` 的"mid rows"定位一致;strata 侧对应的是每个 visit 的 SWA/global attention decode kernel。这是一项**结构性对照**,不要求立刻改 kernel:先确认我们的 attention kernel 在该行数区间没有走为大 batch 设计的高开销路径。[推断]

---

## 4. 4-bit/压缩中间态的"静默形状回退"是新的已证实故障模式

### 证据

- oMLX `main` commit `cfcfc5b`(2026-12-03):`fix(speculative): store the kept 4-bit drafter context as a tuple`。[commit]
- 对应的 PR #5895(未合并,但完整记录根因)说明:`#5845` 起,`release_request` 在 context 宽度为 64 倍数时把 kept context 存成 4-bit;MLX 0.32.5 的 `mx.quantize` 返回 **list**,而 `prepare_request` 只对 tuple 走 4-bit 恢复,list 走 `.shape` 直接 `AttributeError`。真实 Inkling-2-Mini 会话第二轮必现。[PR]

### 对 strata 的判断

- 这是与 wave8 `DFlash2 config 静默退化为无投机` 同族的第二类故障:**省带宽的中间态(4-bit hidden/kept context)在类型/形状边界上静默退回,直到引擎炸**。strata 的 dspark tap/hidden 路径(`--tap-collect`、`dsp_frnn_slot`、`dsp_frnn_tmp`)目前不走 4-bit,但若引入压缩 hidden/kept-state 以省 DRAM,必须把它当作 **数据布局变更** 处理,而不是透明优化。[推断]

### 可移植 patch 点

- `ink_metal_runner.h` 的 DSpark 状态缓冲(`dsp_frnn_slot`/`dsp_frnn_tmp`/`bd_beam_*`):任何"压缩存储"改动都必须伴随 (a) 形状/stride 的显式断言,(b) `--spec-check` bit-exact 回归,(c) 失败计数器(参考 nanoattention `shouldDisableD2Gate` 的模式)。可失败验证:构造一个多轮会话,第二轮命中 cache,验证不报错且输出与第一轮 bit-exact。[推断]

---

## 5. 减少 host 往返:strata 已是单同步,真正剩下的杠杆是 early-flush,不是再加同步原语

### 证据(本地结构 + 上游对照)

- strata `Context::run_graph`(`engine/metal/src/mtl_rt.mm` L459-532):每个 forward 编码成**一个 command buffer**、commit 后最多 20ms spin-wait 再阻塞,单次 host sync。`run_graph_async` 已有,但 decode 主路径未用。[原文/本地]
- `INK_EARLY_FLUSH=N` 已存在(experimental,默认 off):把编码切成 N 段、逐段 commit 不等待,依赖"单 MTLCommandQueue 按 enqueue 顺序执行"的正确性前提,并以 `INK_EF_PROF` 的 enc/gpu 比值作为是否采纳的门槛。[原文/本地]
- mlx-lm server_v2 没有提供任何"多 command buffer overlap"的新机制——它把工程重心放在 batch/cache,不在 command 级流水。[推断]

### 对 strata 的判断

- 在 M1 Max 上 host encode 占比很小(SKILL 记录 TPROF build≈0.28ms vs run_graph wall≈32ms/step),所以 host 往返的主问题不是"再减一次 sync",而是 **GPU 在 step 开头的 idle 气泡**(encode 期间 GPU 空闲)。early-flush 是针对它的正确工具,但必须先过 byte-identity gate。[推断]

### 可移植 patch 点

- 运行 `INK_EF_PROF=1` 在 M=1 与 M=4/8 各收集 ≥64 step,若 enc/gpu ≥15% 再做 `INK_EARLY_FLUSH` A/B;判据:输出 bit-identical 且 tok/s 提升 >2%。否则保持现状,不要为 <15% 的气泡引入 split-commit 复杂度。[推断]

---

## 6. 分配/内存复用:已证实有效的三件小事,以及一个反模式

### 证据

- vllm-mlx `Checkpoint Gemma 4 sliding window caches at conversation boundaries`(2026-11-28 合并)与 `Reuse full prompt cache hits with safe one-token replay`(2026-10-26)——SWA 类模型在**对话边界**做 cache checkpoint、在全命中时用一 token replay 复用 cache,而不是整段重算或丢弃。[commit]
- mlx-lm server_v2 commit 序列里反复出现 `Create/free gen and cache`、`Expose cache limit to serve`、`Better max tokens given memory`、`Use ckpts to restore when computing the mem`。[commit]
- strata 侧已有:`forward_batch` workspace 统一 `cx->alloc` 一次(`ink_metal_runner.h` L265-334 区域,`b_logits` 按 `min(max_batch,64)` 一次性分配,L854)、`forward_batch_cand` 对 `out.val/idx/finite` 用 reserve-then-overwrite 避免每步 realloc(`ink_metal_backend.mm` L795-804 注释明确写了"decode loop 30-40x/s")。[原文/本地]

### 对 strata 的判断

- 反模式:serve 侧 `logits_buf.resize((nd+1)*V)`(`ink_serve.h` L2311)在 full-logits 回退时仍然按行数分配大缓冲;g13/M1 Max 上应尽量避免进入该分支(这正是 use_amax/use_cand 存在的理由)。不要为它做 pooling——正确做法是**不走到这里**。[推断]
- 增量:slot 级 KV/ShortConv 在**对话边界**(一轮请求结束、下一轮新 prompt 开始)做 checkpoint/复用决策,是 vllm-mlx 已验证的形态;strata 现在按 slot 生命周期管理,但缺少"跨轮 boundary 复用 SWA 窗口"的显式策略。[推断]

### 可移植 patch 点

- `ink_serve.h` slot reset / prompt 接收路径:为 SWA ring(`pos & 1023`)增加一个"对话边界可复用前缀"的保守策略——只在 token 前缀完全相同时复用,复用失败静默回退到重算(不可出现 wrong-but-silent)。可失败验证:构造两轮共享长前缀的请求,第二轮 TTFT 应显著下降且输出与不复用时 bit-exact。[推断]

---

## 7. 明确不要做的事(本轮负结论)

1. **不要**把 verify 的 acceptance/top-k 做跨行批化——oMLX 实测 batch 2/4 无收益。[commit]
2. **不要**照搬 server_v2 的 padding decode 批形——strata 的行打包/槽 grouping 已经比它细。[commit/推断]
3. **不要**把"压缩中间态(4-bit hidden/kept context)"当透明优化——它属于数据布局变更,需 hard assert + bit-exact gate。[PR/commit]
4. **不要**为了 host 往返继续叠加同步原语——剩余杠杆是 early-flush,且有明确的采纳门槛(enc/gpu≥15%)。[推断]

---

## 8. 对 cb-server v2 的落地优先级(半天级)

1. **(最高)** 在 `ink_serve.h` 明确 PassComposer 的验收 KPI:prefill 期间 decode ITL 退化 <10%、prefill TTFT 退化 <10%、8 槽聚合 ≥ 单槽 2.0×。Server V2 的出现强化了"这就是正确问题"的判断。[推断]
2. **(高)** 用 `INK_EF_PROF` 决定是否启用 `INK_EARLY_FLUSH`;不达 15% 门槛就关闭这条线。[推断]
3. **(中)** 为 SWA ring 增加"对话边界前缀复用"的保守策略(见 §6),以 TTFT 为唯一指标。[推断]
4. **(中)** 若引入任何 4-bit/压缩 hidden/kept-state:先做形状断言 + bit-exact gate + 失败计数器,再谈收益。[推断]
5. **(低,结构性)** 对照 MLX `sdpa_split`/qmv_mma 的行数分段,审查我们 attention/unembed kernel 在 verify 行数 2–8 区间的路径选择;只在确认走错路径时才动 kernel。[推断]

## 覆盖缺口(诚实声明)

- 未扫描 HuggingFace(网络限制同 wave8)、X/Twitter。
- TensorFold 主仓本轮无可证实的 serving/Metal 增量;megakernel-zoo、nanoattention 无 12-02 后新 commit(survey-wave8 已记)。
- oMLX PR #5251(hybrid/GDN 模型 branch-point resume,TTFT 16.4s→2.9s 于 245K)**状态为 closed 且未合并**,且针对 Gated DeltaNet 混合模型,对 Inkling 的 SWA+global 结构不直接适用,本报告不采为 patch 依据,仅记录。[PR]
