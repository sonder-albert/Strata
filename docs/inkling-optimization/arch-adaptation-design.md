# Arch-adaptation design — Inkling-2-Mini on Metal (M1 Max)

2026-11-29. Ordered per the user's pipeline: **arch mods + adaptation first**
(this doc), then prompt/trajectory capture, then infra/CB-server, then draft
alignment. Local box does ai-infra only; every weight-changing recipe runs on
Kaggle (>20 GB → cloud). Optimizer: Muon uniformly.

All numbers below were re-verified against real configs/weights this session —
no model-card inference.

## Inkling-2-Mini actual geometry (`hf-orig/config.json`, `hf-bf16`)

| field | value | meaning |
|---|---|---|
| hidden_size | 2304 | |
| num_hidden_layers | 24 | logical; looped |
| loop_config | `{core_start:6, core_end:18, num_passes:3, gate_rank:64, is_varloop:false}` | 12-layer core, 3 passes |
| local_layer_ids | 20 ids (missing {5,11,17,23}) | SWA-1024 layers; the 4 gaps are global |
| sliding_window_size | 1024 | ring |
| swa_num_attention_heads / kv | 24 / 8, head_dim 128 | GQA |
| n_layers_per_attn_res_block | 6 | attn-res cadence; globals sit on block boundary |
| n_routed_experts / per_tok | 128 / 8, shared 0 | MoE |
| qk_l2_clip | 22.6274… | hardcoded in `ink_metal_ops.metal` (KV-write clip) |

Physical-visit accounting: 20 local + 4 global = 24 per pass; layers 6–17
repeat for passes 2–3 → SWA visits = 20 + 12·2 = **44** (`n_swa_visits`), global
visits = 4 + 6·2 = **16**. `ink_batch.h` uses the equivalent 40/… over
`min(max_ctx,1024)` for the reserve bound — recompute both once DSA/ring changes.

## Attention compute today (the seam for every mod)

- `ink_metal_common.h`: `is_swa[n_phys]` marks each physical layer
  (1=SWA-1024 ring, 0=global). DSA/global share `kv_k`/`kv_v`; SWA uses the
  paged ring `swa_{k,v}_pages` (`ink_batch.h`).
- KV-write clip (`ink_metal_ops.metal` ~L678-735): `kpos = is_swa ? pos % kv_stride : pos`;
  QK L2 clip `22.6274` is **hardcoded** — promote to config for adaptation.
- Attention mainloop (`ink_metal_mpp.metal` ~L955-1075): cooperative-tensor
  flash over `k_min = is_swa ? max(0, qpos0 - swa_win + 1) : 0`;
  SWA fetch indexes `kidx = kpos & 1023`. **This `is_swa`/`k_min`/`kidx` triple
  is the single injection point for DSA.**
- attn_res fused kernels exist: `ink_attn_res_mix`, `ink_attn_res_mix_norm`,
  `ink_sconv4_attn_res`, `p_sconv4_attn_res_tree`, keyed on `block_size=6`.
- Draft head has its own `dspark_is_swa[3]={1,0,1}`, `dspark_swa_win=1025`,
  `dspark_block_size=8` — any attention change must mirror here or spec-verify
  breaks bitwise.

## The five mods, code-anchored

### 1. swa→dsa  (indexer + sparse retrieval)

Kimi-K3.1-Pro real `text_config.dsa_config` (verified 2026-11-29 against the
published `config.json`, closing the "needs re-verification" gap from the prior
K3→K3.1 weights-diff task): `index_num_heads=32`,
`index_head_dim=128`, `index_topk=2048`, `index_rope_dim=0`,
`index_k_norm_type=layernorm`, `index_topk_freq=1`, `index_skip_topk_offset=1`,
`dsa_layers={4,8,…,92,93}` = the **global** layers, over `kv_lora_rank=512`
/`q_lora_rank=1536` MLA, `attn_res_block_size` present.

The loop-relevant pattern is **cross-layer DSA index reuse**, confirmed in
GLM-5.4 (z.ai/blog/glm-5.4, released 2026-11-23; verified 2026-11-29 — an
earlier note in this doc claiming GLM-5.4 was non-looped was wrong; it relied
on arXiv 2602.15763, which is the GLM-5 foundation report, not 5.4).
GLM-5.4 is a Loop Transformer: 78 layers as 26L prelude + 28L looped ×2 passes
+ 24L coda, tokenizer-free byte input, Muon optimizer, attention residual
layers every 4 layers (initial value + damp gate), MuonClip for attention-res
training instability, and DSA everywhere with sliding-window attention
interleaved (SWA block 2048, 16 consecutive global):
DSA indexer every 4 layers with **index reuse across downstream layers AND
across loop passes** — one index computation serves several visits, which is
exactly the amortization a 3-pass loop wants. GLM-5's every-layer DSA and
GLM-5.2's IndexShare are the non-loop/flat variants.

Inkling's SWA KV is a **1024 ring** — `pos & 1023`, `pos % kv_stride`. Distant
KV is *destroyed*, not merely un-attended. So two designs:

- **(a) Local-DSA / hybrid retrieval** — keep the ring as the always-on local
  top-k floor; add an indexer over a *parallel* global `index_k` cache to
  retrieve beyond the window. Retrieval returns full KV → needs global KV for
  retrieved positions. Recommended: matches GLM-5 "every layer" and preserves
  local fidelity; biggest KV growth (store global index_k + retrieved KV).
- **(b) Pure sparse top-k over a global index cache** — replaces the window
  entirely; single `index_k` cache (K-only or compressed), top-k gathers
  actual K+V. Smaller memory if we adopt the KV-share in (3).

Minimal viable surface (both): an `index_q`/`index_k` projection pair per
indexer layer (small, 128-dim), a top-K select, and a gather into the same
`sKV` staging the flash kernel already uses. Follow cross-layer index sharing — indexer
every `block_size` layers, index reused within the block and across the 3
passes — rather than per-SWA-layer indexers (20 indexers is wasteful when
visits repeat). The `index_skip_topk_offset`/`_freq` knobs map to "always
attend the last-W locally + retrieved global" — reuse the ring as the local
floor.

**Gate:** none on the current checkpoint (SWA weights have no index proj) →
needs (i) an index-projection **graft** (init from existing QKV, like the
engram cold-start) + (ii) the GLM-5 two-phase recipe: ~1k-step dense-warmup
that distills index scores toward main-attention logits (L1 align, init-only
main forward), then ~20B-token sparse adaptation activating all params,
indexer frozen in RL. Runs on Kaggle, Muon. Bitwise-exactness is void until
weights exist.

### 2. latentmoe  (project to latent for routing + routed-expert compute)

LatentMoE (arXiv 2602.21113 / 2602.23511 / 2604.10266, surveyed): routed
compute at ~1/8 hidden dim, +80% MFU, proven 7B–150B. Down-project hidden
2304→ℓ once per token; router AND routed experts run in ℓ; up-project back.
On a DRAM-bound M1 Max this is the single biggest lever: per-expert bytes drop
~2× and routed-expert weight traffic scales with ℓ — directly attacking the
75–80% DRAM-bound bottleneck.

Code surface: the GPU expert-descriptor array `experts[layer*128+eid]`
(`InkExpertDev`) + fused `ink_moe_red8*` kernels carry per-expert offsets; the
ℓ-bottleneck changes each expert's in/out dims and the router input. Weight
work is a conversion (down/up projections + re-seeded experts) → **training**:
graft + adapt on Kaggle, Muon. Not a pure-infra change.

### 3. yoco/CED-style prefill  (pass-skip under last-pass-KV, not KV surgery)

DeepSeek V4.1-Flash CED (surveyed): decoder-only CED — halved-encoder prefill
with a decoder-only mask so the encoder KV **is** the full decoder KV (~half
cache); decoder prefill reuses it; 64KB shared KV/compressor pool. The
portable idea for a loop model is NOT a YoCo KV-layout conversion — it is
**prefill pass-skip under the last-pass-KV discipline** (loop-count schedules
arXiv 2611.29704: keep only the last loop's KV → KV stays 1× at any depth).
Prefill runs fewer passes only if decode reads final-pass KV — that is one
adapt program, shared with the loop-gate work (ctrlgate kernel is its probe).

Inkling already has the topology: 20 SWA (self-decoder) + 4 global (cross-decoder)
on the `block_size=6` boundary. The mod is a **KV-layout** change, not new
weights **only if** we keep last-pass-KV; a genuine cross-decoder shared cache
is further surgery. Payoff lands in the CB server under concurrent prompts
(one shared prefill KV for a shared system prompt = prefix-cache cut #4 too).

### 4. attention-residual × loop composition

Inkling's `attn_res` is already a residual/value-mixing surface across the
6-layer block (`attn_res_mix`, `sconv4_attn_res`, `attn_res_normalize_values`).
The loop-aware version (surveyed as LoopRes/MoLT + gated residual
writes) is to carry the residual **across passes**: treat each pass's attn_res
output as a residual the next pass's block attends/accumulates into — early
passes write a fraction, later passes widen (per-token gated writes at
re-entry). Pure structure change (extra residual buffer + mix into
`p_ctrl_fuse_norm`/`attn_res_mix_norm`); the ctrlgate kernel already adds a
per-pass additive bias to the message/forget logits — this is the same family,
applied at the residual stream instead of the gate logits. Evidence that
cross-pass signal exists; needs adapt training.

### 5. engram  (static n-gram memory to offload retrieval)

arXiv 2601.07372: N-gram embedding tables + context-dependent gating; a
U-shaped MoE-vs-memory tradeoff shifts retrieval to static memory, freeing
compute for reasoning ("预算集中到高阶思考"). Kaggle kernel `inkling-engram-graft`
is **running** — it grafts a seed adapter onto `engram-tables-fp16` over
`hf-bf16`. On completion the watchdog fetches `engram_adapter_seed*.pt` →
`tools/engram_eval_local.py` PPL eval (heldout `engram_heldout.jsonl`). Cold
start = graft donor engram tables + train adapter on natural text
(fineweb/wikitext), Muon. Gotchas from the live run: `/kaggle/working` is only
20 GB — bf16 ckpt (26 GB) + fp16 tables (31.6 GB) go to `/tmp` (8 TB overlay,
non-resumable); Hy4-flash HF donor repo is gated (401) → use ModelScope range
streaming.

## Cross-cutting ordering (dependency-ordered, GPU-independent design)

1. **engram** — kernel running (leg5 resubmits the FIXED dual-loader build on
   drop); only needs fetch+eval. VERIFIED loader + eval path.
2. **swa→dsa** — `train_dsa_graft_cloud.py` VERIFIED on real-arch tiny model
   (20 sliding grafts, eager hook, KL distill, Muon). Queued `inkling-dsa-graft`.
3. **yoco/prefill pass-skip** — `train_loopgate_cloud.py` (last-KV discipline =
   the pass-skip enabler). Queued `inkling-loopgate-adapt`.
4. **latentmoe** — `train_latentmoe_cloud.py` train-path verified; queued
   `inkling-latentmoe-adapt`. MEASURED verdict (prior spectral analysis): expert
   weights full-rank + routed activations mid-rank (r90~900-1026/2304), so this
   is from-scratch latent-expert TRAINING not conversion. Queued at
   LATENT_DIM=900 (~90% input fidelity, ~2.4x traffic win) — the l=288/8x option
   needs far more steps and is a separate experiment. Lowest priority.
5. **attn_res × loop** — Inkling ALREADY implements cross-pass residual
   retrieval (`Inkling2LoopMessageAttentionResidual` per-loop-layer queries);
   graft = retrain zero-init queries, same family as ctrlgate. No new payload.

All payloads carry the ImageTextToText dual-loader (composite-ckpt fix).
Every named arch mod now has a staged artifact or is covered by existing
machinery. Remaining work is GPU-gated (Metal verify, CB server, megakernel,
nvfp4 PR) or Kaggle-slot-gated (training runs).

Draft alignment stays **last** per the standing order — dspark mirror changes
(`dspark_is_swa`, `dspark_swa_win`, `dspark_block_size`) only after the target
attention settles, else we re-distill against a moving target.

## What does NOT need a GPU right now

- Convert `qk_l2_clip` 22.6274 + `swa_win`/`block_size`/`is_swa` to config-driven
  (GGUF `attention.sliding_window`, `attn_res.block_size` already parse) — pure
  plumbing, mock-testable.
- The `index_k` cache layout + top-k select against `ink_batch.h` paged KV —
  host-side data structure, mock-testable.
- The engram fetch/eval and dspark fetch/eval legs (watchdog, CPU).
- Writing the Kaggle graft payloads (dsa index-proj seed, latentmoe convert).

## Blockers carried from prior session

- **GPU wedged** (status=2 forever, ~40 `?E` zombies, up 14h+) — needs a user
  reboot. Gates every Metal A/B + the megakernel→nvfp4 chain. Watchdog leg 1
  resumes automatically on recovery.
- Kaggle 2-slot cap full (engram + dspark running) → loopgate, then ctrlgate
  auto-push on free.

## Iron rules (unchanged)

greedy byte-identical across paths · spec-check bitwise-exact · trust TPROF not
tok/s · one weight-loading process at a time · long pollers = `screen -dmS`/tty ·
watchers stat done-markers not byte counts · an A/B that can't fail isn't a gate.

## 6. one-loop inference (2611.37142) — design entry added 2026-12-01

Evidence base (this session): wave35 paper review ADOPT-verdict; wave36/q40 htap
empirics — same-token pass1→pass3 linear predictability cos 0.8817 (n=79), while
cross-token linear transfer fails (FlyingStart rejection). Together these say:
**within-token pass-state prediction is learnable; across-token is not the right
target**. 2611.37142's nonlinear masked-attn predictor is the correct model class.

Design sketch for Inkling (48-visit, 3-pass, message-passing core):

- predictor input: pass-1 exit states at core layers (the htap {6,18} boundary taps)
  plus token embedding context; output: predicted pass-2 message inputs. The final
  loop (pass 3) ALWAYS runs native — the paper's safety margin K_G·||ŝ−s||<m.
- integration point: ink_metal_runner pass loop — pass 2 compute replaced by a
  small predictor forward (host or Metal, ~1-2% of one pass cost), pass 3 reads
  predicted messages instead of computed ones. Verrow probe margin metric already
  exists for acceptance monitoring.
- training: cloud (A800 pipeline now proven), same data as ctrlgate, target =
  MSE(ŝ, s_pass2) + CE(final logits with predicted messages) — the paper's key
  ablation shows the task-output term is required, state-MSE alone degrades.
- acceptance gates (pre-registered): GSM8K ≤2pp drop, ARC-C ≤1.5pp drop,
  tok/s ≥1.25× on canonical traffic, KLD gate vs baseline ≤ noise floor.
- queue position: after ctrlgate validates the adapter-training pipeline end to end
  (same cloud path, same fold-to-safetensors mechanics, same A/B harness).

Data dependency: PARTIALLY satisfied. tools/oneloop_dataset_build.py (seq-aware
segmentation, tag-corrected) extracted 2467 aligned (pass0-exit, pass1-exit,
pass2-exit) triples from q40+q27 taps -> research/oneloop/oneloop_tap_v1.npz.
TAG BUG CORRECTED 2026-12-01: INK_HTAP tag is the target index into the visits list,
not the pass index — the wave36 "pass1->final 0.8817" figure was actually
shallow->pass1-exit and is retracted. Corrected linear floor (shuffled 80/20):
ridge cos ~0.52-0.64 within-token vs persistence ~0.11 — learnable structure exists
but far below substitution grade; the nonlinear masked-attention predictor is
justified as NECESSARY, not optional. Remaining gap: positions only reach ~90
(gen64) / ~400 (q27), so long-range behavior is unmeasured — a gen512+ collection
leg is still required before training, and the CE term in training must come from
real rollouts, not the tap fit.
