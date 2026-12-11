# Engram memory-graft adaptation: training data + objective for frozen Inkling-2-Mini

Research date: 2026-11-29. Primary sources: arXiv 2605.20948v1 (Memory Grafting, full HTML), arXiv 2601.07372v1 (Engram, full HTML), live HF hub API/config queries, live nokeepai/inkling-2-mini-unbound GitHub repo. Where a fact matters it carries a citation inline.

---

## 0. What the Memory Grafting paper actually proves — read this first

**Correction to the project premise.** The Memory Grafting paper (arXiv 2605.20948) does **not** graft onto a frozen pre-trained backbone. All its experiments train the *recipient from scratch* (2.8B/0.92B MoE models trained on 100B/50B tokens of Nemotron-CC, 50,000 steps, AdamW, base lr 5e-4, cosine-with-warmup, wd 0.1 — paper Table 4, Appendix A.1). What is frozen in their setup is only the *donor memory table* (`Memory Grafting Trainable: False`, Table 4): "The table W_mem is not updated during recipient-model training; only the recipient-side projection and gating parameters are learned" (§3.2).

Attaching a bank to an *already-trained* recipient is in the paper only as **proposed future work** (§C.2): "a freshly built bank can be attached to an already-trained recipient to inject domain- or task-specific knowledge during SFT, instruction tuning, or domain adaptation" — presented as a plausible direction, not a demonstrated result. So: frozen-backbone engram grafting is a reasonable extrapolation, but we are the experiment. The Kaggle zero-init sanity kernel is exactly the right first probe.

### Training objective (answer to "distill from donor? next-token CE? both?")

Plain **next-token cross-entropy only**. There is no distillation anywhere in the paper — they explicitly reject online KD as too expensive (§C.1: teacher forward adds ~5x the recipient's own compute, "making the total cost about 6x solo recipient pre-training"). The grafted knowledge enters only through the memory lookup itself; the recipient adapts to it with ordinary LM loss. Nothing more exotic exists in the recipe.

### Data and budget in the paper

- Nemotron-CC subsets: 50B tokens (0.92B scale) / 100B tokens (2.8B scale), LLaMA-3-8B tokenizer, seq len 2048, 50k steps (Table 4). This is generic web pre-training data, not curated — the memory mechanism is distribution-agnostic by design.
- Donor memory construction cost is trivially small: "extracting a 3M n-gram memory from Qwen3.5-35B-A3B requires only about 3 A100 GPU-hours" (§4.3.5). We skip this entirely — Hy4-flash ships its table pre-trained.

### How their fusion pathway is initialized

The paper's interface: longest-match exact retrieval → linear projections W_k/W_v → query-key sigmoid gate → **depthwise causal convolution** → additive residual update, at two recipient layers (§3.2, A.4). Init details are not spelled out in the grafting paper, but the Engram paper — whose fusion block the grafting paper copies — states: "the convolution parameters are initialized to zero to strictly preserve the identity mapping at the start of training" (2601.07372 §4.1, "Engram Conv Zero Init: True", Table 5). Zero-init of the output-side weights is the canonical trick: at step 0, ΔH = 0, the network is exactly the unmodified backbone.

## 1. How engram addressing works (arXiv 2601.07372) — and what data statistics matter

Mechanism, end to end (§2.2–2.3):

1. **Tokenizer compression**: raw token ids are mapped through a surjective canonicalization function P (NFKC normalize + lowercase etc.; merges whitespace variants, case variants, accent variants — 23% vocab reduction on a 128k tokenizer; appendix Table 6 shows `' ', '\t', '\n'` and `'a','A',' a','á'` collapsing). Trigrams like "the capital of France" hit the same row regardless of case/whitespace noise.
2. **Multi-head hashing**: for each n-gram order n ∈ {2,3} and each of K=8 hash heads, a lightweight multiplicative-XOR hash φ_{n,k} maps the compressed suffix n-gram to a row of a prime-sized table E_{n,k}. Concatenating the 16 retrieved chunks (8 heads × 2 orders) yields the static memory vector e_t.
3. **Context-aware gating**: the hidden state at the insertion layer is the query; the memory vector produces key/value through learned projections; a sigmoid scalar gate on the RMSNormed q·k cosine suppresses memory that contradicts the context; then a depthwise causal ShortConv refines the gated value; residual-add.

Because addressing is **deterministic hashing, not learned**, the table keys are fixed forever. What training data statistics matter:

- **Hit distribution = function of input token ids only.** Which rows get trained (if the table trains at all) and how much signal the gates see per context type is entirely determined by the n-gram frequency profile of the adaptation corpus. A narrow corpus (math-only) trains the fusion pathway for the narrow slice of rows it hits; the rest of the table never participates and the gates never learn when to *suppress* memory in other contexts. N-grams follow a Zipfian distribution (Engram §2.5), so a few patterns dominate — mixing diverse natural text spreads training coverage across many more rows than repetitive SFT data does.
- **Collision noise is the main thing the gate has to learn to police.** Hashes collide by construction (vocab → prime-sized table); the gate exists precisely because "hash collisions or polysemy" make raw retrieved embeddings noisy (§2.3). If adaptation data is too homogeneous, the gate degenerates to always-open on that distribution's contexts.
- **Language mix matters**: the donor table was trained on Hy4-flash's heavily multilingual/Chinese-weighted corpus. If adaptation is English-only, rows for Chinese n-grams get zero gate training. Not fatal for a POC, but a real covariate if evaluation includes Chinese.

### Donor (Hy4-flash) config, verified live 2026-11-29 from `tencent/Hy4-flash` config.json

- `engram_layer_ids = [2, 12, 22, 32]` (42-layer model), `engram_max_ngram_size = 3` (n-gram orders {2,3}), `engram_n_head_per_ngram = 8`, `engram_n_embed_per_ngram = 768`, `engram_vocab_size = [10312000, 10312000]` rows per order, per-head row counts ≈ 10.31M with slight per-layer/prime variation (`engram_layer_head_vocab_sizes`).
- **Scale-check RESOLVED (2026-11-29, verified against the downloaded layer-1 tables at ~/dageno-modelbench/engram-tables-fp16)**: the 31.6 GB/layer figure is **correct**. The layout is per-head tables: 8 heads × 2 orders = 16 separate tables per layer, each 10.31M rows × **96 dims per head** fp16 ≈ 1.98 GB per table file (byte-verified: rows×96×2 matches file size exactly) → 16 × 1.98 ≈ **31.7 GB per layer**. The earlier 3.96 GB/layer estimate mistakenly treated 96 as the whole-row width instead of the per-head width. Rows per order total ~82.5M (8 prime-sized tables). Disk budgeting must use 31.6+ GB per grafted layer — on Kaggle, tables for even a single layer go to `/tmp` (overlay ~8TB), never `/kaggle/working` (20 GB cap).
- **License**: Tencent Hy License v1.0 (verified live in repo LICENSE) — Apache-2.0-derived but explicitly *not* Apache 2.0; extra clause 10.2 requires a separate license for MaaS operators with >$50M revenue or >100M MAU. Fine for research use; flag for any commercial productization. The donor table is a derived work of the Hy4 weights for license purposes.
- The brief mentions "n_slots ≈ 120k". Nothing in the config supports 120k slots; the tables are 10.31M-row hashed embeddings. If our grafting pipeline down-projects/clusters to ~120k slots, that is our construction choice, not the donor's design.

## 2. Is replay data needed? — No; catastrophic forgetting is structurally impossible here

Forgetting requires weight change. The 27B backbone is frozen — it cannot drift no matter what the adaptation data is. What zero-init identity mapping protects is the *starting point*: at step 0 the grafted model is exactly the stock model, so training starts from full capability instead of repairing damage (the mechanism the Engram paper itself uses, §4.1). There is one subtlety: zero-init of the **convolution alone** does not zero the output, because the non-conv branch U = α·v bypasses it. For exact identity at init, also zero-init **W_v** (or a scalar output multiplier). This is the LoRA-style pattern: B=0 makes the whole pathway a no-op regardless of the gate.

The residual risk is not forgetting but **interference inside the adaptation itself**: training only on math data makes the gates math-shaped, degrading general use — but it degrades them *only relative to what they would have been*, never below stock (stock is always recoverable by removing the adapter). Standard mitigation is the same as for any adapter: match the training distribution to the deployment distribution. The Memory Grafting paper's coverage-bias analysis reinforces this from the memory side: tokens that hit memory vs. tokens that don't create a systematic bias, which is why their final design keeps a hash-Engram fallback for misses (§4.3.3). For our graft the analogue is: **training data must contain plenty of tokens that hit AND plenty that miss**, so the gate learns the hit/miss distinction rather than a constant.

Optional luxury (not required): an on-policy KL anchor against stock outputs — the Unbound team used exactly this ("a self-distillation anchor: the original model's own best answers, which the model was trained to keep matching") for their RL adapter. Cheap insurance if adaptation goes aggressive; unnecessary for a first CE run with zero-init.

## 3. Dataset recommendations (verified live 2026-11-29)

| Dataset | Hub id | License | Size / rows | Role in the mixture |
|---|---|---|---|---|
| OpenR1-Math-220k | `open-r1/OpenR1-Math-220k` | apache-2.0 | config `default`: 93,733 rows / 2.15 GB (parquet orig); `all`: 225,129 rows / 4.2 GB | **Reasoning-trace component.** DeepSeek-R1-generated, verified long-CoT math solutions in think-format — matches Inkling's native thinking format. High n-gram stereotypy in the think scaffolding ("let me", "wait,", "so we have") is exactly what engram memory keys off. |
| fineweb sample-10BT | `HuggingFaceFW/fineweb`, config `sample-10BT` | odc-by | ~10B tokens (deduplicated filtered web); stream only what you need | **Hit-rate + coverage component.** Natural web text is what n-gram memory was built for (Engram's own training corpus is uncurated web; Memory Grafting used Nemotron-CC). Provides the diverse miss/hit mixture the gate needs and covers far more table rows than any SFT set. |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | cc-by-4.0 | 21.97M rows; 12.6 GB original parquet (~26 GB in-memory) | **Optional third leg.** Llama-3.1-405B-generated math SFT solutions, permissive license, but large and repetitive (up to 32 augmented solutions per seed problem). Use only the 1M-row split if at all — redundancy fights the row-coverage goal. |

Streaming commands (Kaggle notebook):

```python
import os
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"
from datasets import load_dataset

# reasoning traces — small enough to just download
r1 = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train")          # 93.7k rows, ~2 GB

# web pre-training-style text — stream, never materialize
fw = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)

# math SFT (optional) — stream the 1M split
omi = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M", streaming=True)
```

Mixture proposal for a reasoning-model graft: **~60% fineweb / ~30% OpenR1-Math / ~10% optional OpenMathInstruct-2**. Rationale: engram's benefit accrues to static local patterns, which dominate natural text; the reasoning traces exist to keep the graft tuned for Inkling's actual usage distribution (think-style long reasoning), not to teach math. Do not invert the ratio toward math-only — see §1 on row coverage and §2 on hit/miss balance.

## 4. Concrete training recipe draft (Kaggle T4x2/P100, ~9 h, 20 GB working disk)

### The hard compute ceiling — do this math before anything else

Training requires forward+backward through the frozen 27B MoE. Even at a charitable sustained few-TFLOPS effective rate per T4 pair (bf16 on T4 ≈ 65 TFLOPS peak, expect a fraction of that through offload-heavy plumbing), the token budget is **single-digit to low-tens of millions of tokens per 9-hour session** — two orders of magnitude below the paper's 50B. Treat the Kaggle run as a *plausibility probe* (does heldout loss drop? do gates open selectively?), not a capability run. Also: 27B bf16 ≈ 54 GB ≫ 2×16 GB VRAM — the weights themselves must stream from CPU RAM/disk per forward, so weight reads and interconnect will dominate wall time regardless of FLOPS. NVFP4 weights don't help unless the training path dequantizes efficiently; the existing local pipeline (hf-orig nvfp4 → convert_nvfp4_to_bf16.py → AutoModel) is what the zero-init eval kernel already uses.

### Recipe

- **Objective**: next-token CE, end-to-end, frozen backbone. No distillation term for v1 (matches both source papers).
- **Trainable params**: W_k/W_v per insertion layer, gate-norm params, ShortConv, plus optional tiny per-branch scalars. bf16 compute with fp32 master weights.
- **Frozen**: entire backbone, embeddings, unembed, **and the donor table itself** (phase 1 — see below).
- **Init**: W_v (or output scale) AND ShortConv zero-initialized → exact identity at step 0. W_k small random (needed so the gate input isn't degenerate).
- **Insertion layer**: single layer first (paper ablation B.5 supports single-layer grafting; CKA analysis shows shallow recipient layers align best with mid-level donor representations — layer 3 as in the existing eval pipeline is in Inkling's pre-loop region, consistent).
- **Tokens**: target 20–30M in one session; seq len 2048 (papers use 2048/4096); global batch 64 seqs = 131k tokens/step via grad accumulation → only ~150–230 steps. If throughput is worse, cut batch to 32 seqs and accept ~2x the steps; **the step count, not the token count, is what the optimizer needs** — 150+ optimizer steps minimum for the cosine to mean anything.
- **Optimizer**: **AdamW** for everything trainable, lr 3e-4 (small-parameter adapter regime), β = (0.9, 0.95), wd 0.0 (we want the pathway free to grow; it starts at zero), warmup 20 steps then cosine to 10% of peak. Reference points: Memory Grafting used AdamW 5e-4 cosine wd 0.1 for full-from-scratch training; Engram used Adam with lr ×5 and wd 0.0 specifically for the embedding table. For a tiny adapter on a frozen backbone, 3e-4 with no decay is the conservative middle.
- **Eval**: heldout wikitext-2 loss (already in the pipeline), plus gate-statistics logging (mean α on hits vs misses — a dead-at-zero or saturated-at-one pathway is the failure mode to catch early).

### Does Sparrow apply? No — twice over

1. The Sparrow paper's own grouping rule (arXiv 2611.31513, deep-dive at `research/sparrow-deepdive.md`) keeps **embeddings, heads, gains, biases, and small/wide matrices on AdamW** even when Sparrow trains the rest. An embedding lookup table is the canonical "stays on AdamW/Adam" shape — spectral orthogonalization of a table update is meaningless when each step touches a handful of rows.
2. More importantly: **phase 1 doesn't train the table at all.** Both source papers support this: Memory Grafting never trains the grafted table (`Trainable: False`), and its gains over vanilla Engram come precisely from using *pre-trained, representation-rich* frozen memory. The donor table is the whole point of the exercise — it already knows what it knows. Train-table variants are a phase-2 experiment only if phase-1 hit-rates are high but fusion is weak.

If a later phase does fine-tune hit rows of the table: sparse Adam (not AdamW — you want wd 0.0), lr multiplier ~5× over the adapter lr per the Engram recipe, fp32 master rows, and expect the optimizer state cost (2×fp32 per trained row) to dominate memory.

## 5. NokeepAI Unbound/Prime — what's public and reusable

Verified live 2026-11-29, repo `github.com/nokeepai/inkling-2-mini-unbound` (v3, released 2026-11-27; 26 stars):

- **License correction**: the README states "The models are released under Apache 2.0" — that covers the *model weights* on HF. The **GitHub repo itself has no LICENSE file** (GitHub API `license: null`), so training/eval code is technically all-rights-reserved reference material. Re-implement rather than copy; the same caveat applies as with the Sparrow repo.
- **What the "stop thinking when done" artifact actually is**: the **Prime add-on**, a rank-16 alpha-32 LoRA on attention `o_proj` of layers 4–23 (verified in `peft/adapter_config.json`; 144 attention LoRAs + an expert part in the full merge), trained on the *stock* model with harmless prompts only. The Unbound line itself is abliteration + preference-style self-training (`scripts/v3/train_dpo.py`), unrelated to our use.
- **Recipe, as published**: GRPO-style RL via the **Tinker API** (Thinking Machines' proprietary training service — external dependency, key required, not runnable on Kaggle): group rollouts per prompt, centered within-group advantages, importance-sampling loss, Adam β2=0.95; the smoke command shows `--group 8 --prompts-per-step 16 --rank 32 --lr 1e-4`; rewards are rule-based (loop detection, overlong, runaway, brevity) plus judge scoring and the self-distillation anchor. The shipped adapter `w11_off_step30` is ~30 RL steps. Task set is 24 synthetic agent/debugging/math modules, all in-repo.
- **Reusability verdict**: the *recipe* is fully documented and the task generators are public, but it solves a different problem (behavioral anti-stall RL on attention projections) at much smaller compute. Not needed for memory-graft adaptation. The one transferable piece is the **self-distillation anchor** as optional drift insurance (§2). Also note Prime merges cleanly onto stock Inkling — so grafting and Prime are orthogonal adapters, compatible in principle.

## 6. Bottom line for the Kaggle kernel

1. Train **next-token CE on ~60/30/10 fineweb/OpenR1(/OpenMathInstruct)** — no distillation, no replay needed; zero-init fusion is sufficient by construction (zero W_v *and* ShortConv, not conv alone).
2. **Freeze the donor table**; train only the fusion pathway (~tens of M params). Table fine-tuning is a separate later experiment.
3. AdamW 3e-4, cosine, wd 0, seq 2048, as many optimizer steps as the session affords (~150–300). Sparrow is inapplicable by its own rules.
4. Expect this to be a plausibility probe: papers used 50–100B tokens; we have ~20–30M. Success = heldout loss below the zero-init baseline + sensible gate statistics, not benchmark gains.
5. Donor license: Tencent Hy License (fine for research); table-size arithmetic in the brief doesn't match the public Hy4-flash config — verify the real checkpoint layout before finalizing disk/kaggle budget.

### Sources

- arXiv 2605.20948v1 "Memory Grafting: Scaling Language Model Pre-training via Offline Conditional Memory" — html full text, all sections incl. Table 4, §3.2, §4.3, §C.
- arXiv 2601.07372v1 "Conditional Memory via Scalable Lookup" (DeepSeek) — html full text, §2, §4.1, Table 5, Appendix C.
- `huggingface.co/tencent/Hy4-flash` config.json + LICENSE (live, 2026-11-29).
- HF datasets API + datasets-server (live): `nvidia/OpenMathInstruct-2` (cc-by-4.0, 21.97M rows, 12.6 GB orig), `open-r1/OpenR1-Math-220k` (apache-2.0, 93,733/225,129 rows), `HuggingFaceFW/fineweb` (odc-by, sample-10BT config exists).
- `github.com/nokeepai/inkling-2-mini-unbound` main branch: README.md, CHANGELOG.md, PLAN.md, scripts/tinker/train_rl.py, scripts/v3stack/README.md, adapter_config.json (live, 2026-11-29).
- `research/sparrow-deepdive.md` (workspace) — arXiv 2611.31513 Sparrow optimizer.


## 4. 数据管线落地(2026-12-07,mixture v1 建成)

**产物**(~/dageno-modelbench/engram-data/):
- `engram_mix_train.jsonl` 35,874 行 / 76.6MB + `engram_mix_heldout.jsonl` 732 行(分层 2% 留出,源不重叠);
- 组成:fineweb 18,000 + fineweb_seed 6,606(已有本地料并入)+ openr1_math 9,000 + omi2 3,000,
  自然文本：推理轨迹 ≈ 68:32,符合 §3 配比意图;
- `mixture_manifest.json` 幂等重建记录;`build_mixture.py --force` 可复跑。

**实测覆盖率(coverage_report.py,3000 doc 样本)**:
- bigram/trigram hit rate **1.0**(canonical 映射无 unmapped token,英文语料)——§1 的 hit 通道全通;
- distinct 行覆盖:bigram 每 head ~0.81%(10.31M 行中 ~84k distinct),trigram ~1.9%(~197k distinct)
  ——Zipf 集中如预期,门控训练只触及小比例行,与论文语境一致;训练数据扩大到全量 36k 文档后
  覆盖率按比例上升(行数亚线性增长,Zipf 长尾);
- **含义**:不需要刻意追求高覆盖百分比;文献设计本身假设大部分行永远冷。hit/miss 平衡已在
  语料天然分布中满足。
- 中文覆盖未测(语料全英文);若评测含中文,需要加中文 leg——记录为 v2 候选。

**通道教训(进 colab-loomv6-lane.md 同族)**:
- HF xet/parquet 大文件:hub streaming 和 aria2 x8 都在 ~30-38MB 处被截断重试死循环;
  **唯一可靠通道 = hf-mirror 直连 + 并行 curl range 分段**(单 range ~1.3-1.7MB/s,20 workers 聚合 ~25MB/s+,
  217MB 分片 1-3 分钟);工具:`engram-data/pardl.py` / `pardl2.py`(可复用于任何 HF parquet);
- HEAD 探测在 xet-bridge 重定向链上拿不到 Content-Range,必须用 GET -r 0-0 -D -。

**训练启动就绪清单更新**:数据 ✅(本文)、tables fp16 layer1 ✅、int8 转换件 ✅(engram-int8-out)、
hy4 tokenizer/id2cid ✅、train_engram_cloud.py 语法验证 ✅。唯一缺口:**GPU 宿主**
(Kaggle T4×2 设计下限 / A800 / 192GB 魔搭——全部等配额或用户动作)+ fp16 probe 消融判决
(shuffled-vs-exact,引擎集成的前置门,本身也要 GPU)。
