# Engram engine integration design (strata Metal)

2026-12-02. Pre-registered: integration is GATED on the fp16 probe ablation
(probe_results2.jsonl) — exact must beat base AND beat shuffled/noise before
any engine work is justified. This document exists so a positive probe verdict
converts directly into implementation without re-deriving any of the math.

## What engram is (canonical, from probe + trainer)

- N-gram embedding lookup layer grafted after transformer layer 3
  (INSERT_AFTER_LAYER=3) of the 24-block trunk.
- 16 tables total: 8 heads x {2-gram, 3-gram}, each row-count prime ~10.31M,
  row dim 96 → per-token concatenated vector 16x96 = 1536 (E_DIM).
- Hash: canonical-id spans multiplied by per-layer multipliers
  (PRIME_1=10007 * layer_id seeded RNG, half-bound M_max//2), bitwise-xor
  reduce, modulo table rows. Content-addressed, collision-tolerant.
- Adapter (trained, engram_step1180.safetensors): key_proj/norm_k/norm_q,
  gate = sigmoid(sqrt|rmsnorm(k)·rmsnorm(q)|·sign) / sqrt(D_HID), conv_w
  causal depthwise, value_proj, out_scale=1.113. Residual add into h.

## Memory/compute budget on M1 Max

- fp16 tables: 16 x 10.31M x 96 x 2B = 31.7GB total. EXCEEDS 32GB unified RAM
  alongside the 10-17GB weight pack — naive residency is impossible.
- Required: row-paged cache (LRU over hot n-gram rows), or fp8/int8 requant
  of tables (15.9GB fp8 — still heavy), or head-pruned subset.
- Probe verdict determines whether tables earn ANY DRAM; do not pre-optimize
  the paging layer before the verdict.
- Compute per token: 16 hash+gather (8 bigram + 8 trigram heads) + tiny
  adapter MLP. Gather is DRAM-bound random access — worst case ~16 x 192B
  rows per token per pass. At 3 passes x 31 tok/s this is trivial bandwidth
  (~18KB/token vs the multi-GB weight streaming) but latency-critical because
  it sits inside the layer-3 dependency chain.

## Integration shape (serve engine)

1. Token-stream maintain canonical-id mapping: the probe uses Hy4 tokenizer
   ids mapped via id2cid (88501 canonical ids). Engine needs the same table
   compiled in (id2cid is a 262144-entry int32 lookup, 1MB — trivial).
2. Per decode row: maintain rolling 3-token window of canonical ids per slot
   (int32 x3 per slot — trivial).
3. Lookup kernel: xor-fold multipliers, modulo, gather 16 rows. Preliminary
   implementation host-side memcpy before the layer-3 hook; if TPROF shows it,
   move to a small Metal gather kernel with the tables in shared memory.
4. Adapter forward: 1536->256 key proj, RMSNorm pairs, sigmoid gate, causal
   depthwise conv (small kernel over last K positions of h), value proj,
   scaled residual add. All shapes tiny — MPS matmul or simdgroup manual.
5. Spec-decode interaction: DRAFT rows must NOT inject engram (draft chain
   tokens are unverified); verify rows inject using the verified prefix
   window. This is the only subtle correctness point — the engram path
   conditions on committed tokens only, so the verify chain's first row uses
   the window ending at the last accepted token.

## Correctness invariants (same iron rules)

- Greedy byte-identical vs sequential serving.
- Shuffled-row ablation (probe) is the negative control: if engine engram
  shows gains but probe shuffled also gained, the gain is noise/adapter-bias
  not content addressing — REJECT.

## Open question carried from probe-readiness.md

- The adapter was trained on A800 against Hy4-train hidden statistics. The
  out_scale=1.113 calibration assumed exact-offset alignment; the engine
  serves decode-time positions where alignment is trivially exact (positions
  are linear). No rescaling expected, but the probe's exact-vs-proportional
  gap quantifies alignment sensitivity.
