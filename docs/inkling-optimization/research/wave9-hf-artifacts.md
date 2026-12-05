# Wave 9 — HuggingFace Inkling-2-Mini Artifacts 净增量扫描

扫描时间: 2026-12-04。方法: HF API `search=Inkling-2-Mini / inkling2` 按 lastModified 排序，取 2026-12-01 之后更新/新建的仓库（共 58 个命中），逐个读 README 原文，不下载权重。生产基线: 我们维护的 M1 Max SQ-10 (2–3bit 混合) .strata pack, 31–42 tok/s。已知 artifacts: raspy135/noloop、nokeepai/unbound v3、grant-ai EXL3、incoai/DFlash2。

## 判决总表

| Artifact | 类别 | 关键原文数字 | 判决 | 一句话理由 |
|---|---|---|---|---|
| austindixson/Inkling-2-Mini-Neon-Kernels | 推理加速 (MLX Metal fused kernels + DFlash2 实现) | M3 Max: stock 48.41 → fused 58.70 tok/s (+21.2%), best code 94.91; SHA-256 bit-exact 114/114。M1 Pro: 24.53 → 29.16 fused (+18.9%), **DFlash2 on M1-class slower (24.25)** | **TEST** | 唯一直接命中我们 M1 Apple Silicon 提速目标、且输出 bit-exact 的 artifact；需验证 fused kernel 是否可用于/移植到 strata Metal 路径 |
| Lanilen/Inkling-2-Mini-Expert-Predictor | expert offload predictor (非量化非 drafter) | predictor v7 (2026-12-03), 17.3 MiB, H=128, 718 traces, 0.64 ms/pred; 配 Polaris llama.cpp fork `--moe-cache-predictor` | WATCH | 只对 RAM 放不下全模型的场景有用；M1 Max 32GB 若专家驻留 GPU 则无效，但若我们做 flash/offload 路线这是最好的现成 predictor |
| benthecarman/Inkling-2-Mini-uncensored-GGUF | post-train + 定制 DFlash2/DSpark drafter | RTX 5090 Q4_K_M: none 114.0 → DFlash2 Q8_0 165.2 tok/s; draft_acc 31.29% (len 3.19), 对 incoai 原版 31.63% 持平 | REJECT (drafter 权重) / WATCH (方法) | drafter warm-start 自 uncensored 基座，不适用我们 stock SQ-10；但证明 finetune 后 warm-start DFlash2 可保接受率——对训练配方有参考价值 |
| parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw | DFlash2 drafter 量化 (EXL3) | RX 9070 XT: MTP 64.1 → DFlash2 8bpw 82.7 tok/s 单请求, 165.9 三并发; 需 ExLlamaV3 patch 0016 修 looped target layer ids + embedding norm，"without the embedding norm the drafter accepts nothing" | WATCH | AMD/ExLlama 专用与 Metal 无关；但 patch 揭示的跨平台正确性要点（drafter taps 按 loop 执行次数计数 + embedding norm 必要）我们 verify 路径应自查 |
| Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw | DFlash2 drafter 量化 (FITQ) | 配 FITQ 目标: RTX 3090 238→625 tok/s | REJECT | 与 FITQ target 绑定、CUDA 专用，不适用 M1 Metal |
| RoundRobin237/Inkling-2-Mini-SQ-10-15-20-Heretic-ARA | SQ-10/15/20 .strata pack + ARA 消 refusal | SQ-10 10.48 GB (S2_K/S3_K/SF4)，按官方 SQ 精度分配重建；ARA rank16 只改 24 层 attn o_proj；仅冒烟验证（韩文问答/图像红方块），**无 canonical bench/质量数字** | WATCH (方法) / REJECT (artifact) | 首个第三方重建官方 SQ 精度分配的 .strata；"按物理层+expert ID 对齐、Gate/Up 与 Down 分开比较"的分配恢复笔记对我们 pack 制作有参考，但本身无质量证据且叠加 refusal 编辑 |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ | 量化 pack (GGUF 2bit 系) | 192×65,536-token KLD/EAR@10/GPQA 评测，含 19 个第三方 quant 横向对比图 | WATCH | KLD-vs-VRAM 帕累托评测方法学是选 quant 的最好公共参照；GGUF/llama.cpp 与我们 strata 栈不兼容 |
| kiteteam/Inkling-2-Mini-q3a6-MLX | 量化 pack (MLX mixed) | M4 Pro 36.9→55.8 tok/s (1.51×), 0.02688 KLD, 96K ctx in 24GB, 75.1% pass; loop-aware 分配: looped core 保 NVFP4, outer 单层 experts 2-bit | WATCH | 分配策略证据（looped core 必须保高位、outer 单层可 2bit）直接佐证我们 SQ-10 混合位宽方向；MLX 运行时非我们生产栈 |
| kiteteam/Inkling-2-Mini-q2ia6-MLX | 量化 pack (MLX+GGML) | 16GB Mac 64K + 4bit DFlash2; KLD 0.0722 (89.0% top-1) | REJECT | KLD 0.0722 质量损失太大，不符合提速不降质 |
| austindixson/Inkling-2-Mini-ToolCall-Cartridge | post-train adapter (Sparse-XOR mask) | ToolAlpaca 33.0%→68.0%, MMLU −0.4pt, 不减速 | REJECT (权重) / WATCH (技术) | 改善 tool-calling 非速度/接受率，且仅 4-bit MLX 适用；XOR dial 思路新颖 |
| mr-andrey-isachenko/Tenet-*-Unslop-v3 系列 (4 repos) | post-train 消融微调 + .loom kernel | IFEval/MMLU-Pro +0.02, 声称 H22 Coupled MTP/Looped Drafter Sync 保持 drafter 完整 | WATCH | H22（微调后同步 drafter）概念对我们 finetune 后保持接受率重要；无独立可验证数字 |
| Cold-ServeLabs/Inkling-2-Mini-Mimic-Human (-GGUF/-LoRA) | post-train 文风微调 | EQ-Bench −1.8, IFEval −1.3pp | REJECT | 文风取向，对速度/接受率无贡献 |
| Private-AI-US/Inkling-2-Mini-Abliterated-ShortThink-V2-CodingAgent-GGUF | post-train + GSQ-RCO 量化 | math 4/4 保持; "upstream draft 兼容"仅为 L2 0.422% 推断无实测 | REJECT | llama.cpp GGUF 栈、无速度优势 |
| benthecarman/Inkling-2-Mini-uncensored (safetensors) | post-train 基座 | NVFP4/MXFP8 + finetuned mtp.safetensors | REJECT | 非我们基座方向 |
| kevinexus/Inkling-2-FlashPin-26B-GGUF | 量化+蒸馏 pass-reduction | iPhone 15 Pro 19-23 tok/s flash offload; **1-pass K=4 自蒸馏 (3-pass K=8 teacher)**; 2-pass 无训练 reasoning 掉至 56.7 | WATCH (方法) | 唯一新的 loop pass 缩减训练证据：1-pass 蒸馏可行但 pass 数须与训练匹配；手机 CPU 场景与我们无关 |
| kabcnd/Kenzan-Inkling-2-mini-26B-HexaCore-GGUF | 量化+adaptive pass routing | M6 16GB: Q2_0 8.09GiB BENCH_12 8/12 vs core-Q4_0 11/12; adaptive 15.36 tok/s e2e | REJECT | 质量损失大、llama.cpp 栈；adaptive pass routing 无受控质量证据 |
| Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150 | 量化 (Tenstorrent) | P150: KL −31.2%, RTK top-k +3.17% decode | REJECT | Tenstorrent 硬件专用 |
| Mihai-LeanZero/Inkling-2-Mini-MLX-head-{4,8}bit-LeanZero | 量化 (只量化 lm_head) | 18.6GB byte-for-byte 官方 + head affine; logits diff 0.0 | REJECT | 不省内存不提速 |
| netprojects codex-adapted LayerFit 系列 + hermes | post-train adapter | 自述 "upstream draft not validated against this adaptation" | REJECT | 作者未验证 spec 兼容，无 bench |
| loom-fun/unsloth-Inkling-2-Mini-loom | 推理引擎包 (.loom, AMD) | Radeon drafting 接受 70%, prefill +313-692%; R9700 不编译 | REJECT | AMD 专用引擎 |
| espressocheese/flipper-one-assistant | 应用打包 | v0.1 为 Unsloth stock quant | REJECT | 设备应用无新方法 |
| garipovroma run-f/g、rohansheth/amrsobhy/david-vodopija/albot2/aashr-n lens 系列、jgk948 causal-readers | interpretability/数据 | logit-lens readouts | REJECT | 机制分析数据，与推理优化无关 |
| brendanboyle Pi/Codex/Hermes-MLX 系列 | post-train adapter | 无 bench 数字 | REJECT | 无证据 |
| raahemnabeel、SoAIHQ、mradermacher、mlx-community oQ4e、miles76 Cyber-Coder、RenaissanceLabsEU sv-hemma、OS-Software Heretic、eaddario DKL、plastiqq RSI、iammephisto CHiPS、chronarion ink2、AMAImedia BF16、TooSlow79 iq4r-v4 等余量 | 搬运/普通量化/小众微调 | 无增量证据 | REJECT | 常规搬运或无 canonical bench |

## 特别核查结论

1. **新 SQ10/Q8 级量化带 canonical bench?** 否。RoundRobin237 SQ-10/15/20 是首个第三方 .strata 重建，但验证止于冒烟+hash 自检，无 KLD/benchmark。Q8 级新货只有 SoAIHQ Q8_0 (GGUF) 与 WarlaxZ NInfer V100 移植，均非 Metal/strata 路线。kiteteam q3a6 的 loop-aware 分配（looped core 保 NVFP4、outer 单层可 2bit）是最有价值的量化方向佐证。
2. **新 DFlash2 兼容 drafter / 接受率改进?** 无超越 incoai 原版的接受率声明（benthecarman fine-tuned 版 31.29% vs incoai 31.63%，持平略低）。两个工程要点新增: (a) parth-thakre patch —— drafter taps 必须按 looped 层执行次数计数且需要 embedding norm，缺了 norm "accepts nothing"; (b) benthecarman 证明 finetune 基座 warm-start DFlash2 可保接受率。另注意 Neon-Kernels 实测: DFlash2 在 M1-class 上反而减速（M1 Pro 24.53→24.25 tok/s）。
3. **unbound v4?** 未发现。v3.1 (GSQ-RCO 等 GGUF 搬运) 是当前最新，无 v4 痕迹。

## 行动建议（排序）

1. **TEST Neon-Kernels**: 取 `src/inkling2/fused_kernels.py` 评估 strata Metal 路径可复用性；其自身实测建议 M1-class 只用 fused kernels、不开 DFlash2，与我们经验对照验证。预期收益 ~19-21% decode。
2. **WATCH 两条训练配方线索**: FlashPin 1-pass 蒸馏配方、Tenet H22 coupled drafter sync —— 若做 pass-reduction 或 finetune，这两条决定接受率存亡。
3. 其余全部归档，无需动作。
