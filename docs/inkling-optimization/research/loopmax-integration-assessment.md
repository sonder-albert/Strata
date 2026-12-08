# LoopMax (arXiv 2612.11533) integration assessment for Inkling-2-Mini

2026-12-09, leader. First-hand read of full text (12pp, NUS, code+models promised).
Status: pre-registered input to the draft stage (last priority). NOT an action item yet.

## What LoopMax actually is (correcting the abstract-level impression)

Three separable mechanisms, in decreasing order of independence:

1. **Parallel block drafter on shared frozen backbone** — B=16 (anchor + 15 masks),
   bidirectional attention within block, initialized from target attention weights,
   ONLY attention projections trained (backbone frozen), loss λ·CE + (1-λ)·L1(p,q)
   with position-decayed weights γ=7, ~1.4M regenerated conversations (Open-PerfectBlend
   prompts, target-regenerated responses). Reads the target's FINAL-loop prefix KV cache
   instead of recomputing/reprojecting prefix features (vs DFlash which projects fused
   target features). This is "DFlash with deep-cache reuse + target-frozen attention-only
   training".
2. **Speculative verification across depths** — shallow loops 1..d pre-verify each block
   causally; k consecutive matches (k=8) decide whether to draft ANOTHER block; final
   verification resumes from saved depth-d states and runs loops d+1..R once over ALL
   blocks in one pass. Cost per round: n·d + (R−d) loops instead of n·R. Lossless
   (rejection sampling against the true proposal distribution q or shallow s_i).
3. **Amortized multi-block verification** — one full-depth pass verifies multiple blocks;
   mean acceptance τ=13-21 tokens (Ouro 1.4B/2.6B greedy), speedup 8.9-9.4× AR, ~1.9×
   DFlash trained on the same data/protocol.

Key evaluation fact: all three models (Ouro-1.4B/2.6B R=4, Huginn-3.5B R=32) are
recurrent-depth models trained such that shallow readouts are meaningful. Speedups
are vs their own AR implementation on H200 — NOT transferable numbers to M1 Max.

## Applicability verdict for Inkling-2-Mini: SPLIT

### Mechanism 1 (parallel drafter + final-pass KV reuse): ADOPT-candidate, high value
- Directly comparable to our DFlash2 line, with two concrete upgrades over the
  community DFlash2 drafter: (a) reads final-pass KV directly rather than fusing/
  projecting target features — Inkling's per-pass KV caches already exist in the
  engine, the drafter can read pass-3 (final) cache rows verbatim; (b) attention-only
  training on frozen backbone is cheap (fits Kaggle T4 budget; dataset regeneration
  with the target is the dominant cost).
- Inkling-specific complication register: message-passing gates (block_states),
  MoE expert routing, and ShortConv are all inside the "shared backbone F"; the
  drafter's one-loop pass must reproduce them faithfully. Attention-only training
  may underfit because Inkling's inter-pass information flow is gate-mediated,
  not attention-mediated (unlike Ouro/Huginn where H(r)=F(H(r-1)) is pure).
  Mitigation: trainable gates+attention, still frozen experts/FFN — parameter cost
  stays small. Must be decided by ablation, not assumption.
- Acceptance-length upside is the whole game: our sampled-spec grid verdict
  (12-08) showed spec net-negative at accept 0.21-0.26 with chain ~1.3; LoopMax's
  τ≈13-21 is an entirely different regime. Even τ=4-6 would flip the sign.

### Mechanism 2 (shallow pre-verification across depths): REJECT for Inkling, structural
- Requires shallow readouts to correlate with full-depth output. Inkling evidence
  is terminal and multi-angle: bare1pass gsm8k = 0.0% strict (n150), shallow-readout
  agreement 2.13%, passskip prescreen cos-gap 0.725 (HARD). Inkling's fixed-3-pass
  training never shaped pass-1/pass-2 hidden states to be read out — Ouro/Huginn
  were trained with varying-depth unrolling exactly so that depth-d readouts mean
  something. Retrofitting shallow readouts = training project (FLM/MoR territory),
  not a draft-stage freebie.
- With R=3 fixed there is also no depth budget: d=1 pre-verification costs 1/3 of
  a full pass; even if it worked, the amortization arithmetic (n·d + (R−d) vs n·R)
  at R=3, d=1 saves at most 1 loop per extra block — marginal.

### Mechanism 3 (multi-block amortized verification): DEFER, engine-cost dependent
- Verifying several draft blocks in one full-depth pass is architecturally neutral
  (no shallow readout needed!) — but its value is τ-driven: it pays when consecutive
  blocks survive verification, which requires very high draft quality. With current
  acceptance (~1.3 chain) multi-block is pure rollback overhead. Revisit only after
  mechanism-1 drafter shows τ ≥ 4 on Inkling traffic.
- Engine cost is real: verify windows over multiple blocks × rollback of partial
  block chains × conv-state snapshot alignment (SNAP points, cb-server-v2 defect #3).
  Not a kernel tweak — a verify-scheduler feature.

## Draft-stage experiment pre-registration (when draft phase opens)

Arm A: DFlash2-official ingestion (baseline, already in matrix)
Arm B: LoopMax-style drafter — attention-only trained, frozen backbone, reads
       final-pass KV, B=16, loss λ=0.1 CE + L1, γ=7, ~1.4M target-regenerated
       conversations (Kaggle T4 feasible: inference-pass data generation dominates)
Arm C: B + trainable message gates (Inkling-specific ablation from the register above)
Decision metric: mean acceptance length τ on production-mix traffic (not benchmark
win-rate), cost per committed token vs spec-off at parallel=1 AND parallel=4,
greedy losslessness byte-exact. τ ≥ 4 flips spec positive (spec-cost-table);
τ ≤ 2 closes the whole trained-drafter line in favor of EcoSpec-style selection.
Multi-block verification (mechanism 3) is a separate gated follow-up, only if τ ≥ 4.

## Threat register
- Floodgates (2611.33896) is the same family (LoRA shallow multi-token). LoopMax's
  edge: no backbone LoRA at all + deep-KV reuse + multi-block verification. If both
  train, A/B them head-to-head; do not portfolio them.
- LoopD (2612.03418) diffusion drafting: orthogonal generation scheme, assess separately.
- Ouro/Huginn numbers are small-model H200 numbers; Inkling is 27B-A3B-ish MoE on
  M1 Max memory-bound — the verify cost structure differs fundamentally (expert
  bytes dominate). τ threshold must come from OUR spec-cost-table, not their 9.9×.
