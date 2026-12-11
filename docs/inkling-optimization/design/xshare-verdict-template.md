# XShare-style window-aware expert co-selection — verdict template (2026-11-30)

## Decision inputs (q33 legs, expert_trace_measure.py)

| measurement | what it answers | threshold for action |
|---|---|---|
| TRACE-B distinct/(8M) ratio (verifyheavy, draft on, parallel 8) | how much expert sharing already happens naturally across verify rows | <0.55 → dedup headroom small, XShare marginal; ≥0.55 → significant sharing, XShare prefetch can hide latency |
| TRACE-C adjacent-token overlap /8 | whether consecutive positions share experts (XShare's premise) | <2/8 → positional correlation weak, co-selection won't predict; ≥3/8 → strong prior |
| TRACE cross-pass overlap p01/p02/p12 (singlestream) | whether the SAME token revisits the same experts across loop passes | ≥3/8 → cross-pass expert caching/prefetch viable (3 passes re-read same experts); <1.5/8 → routing is pass-decorrelated, dead end |

## Decision tree

1. cross-pass overlap high + distinct ratio low → implement pass-1-to-2/3 expert
   PREFETCH: during pass-1 expert load of layer L, speculatively begin loading the
   same experts for the pass-2 visit of L (they're the same physical weights! free
   if already resident — the win is NOT re-streaming them 3×). This is the big one:
   looped models revisit each layer 3×, so cross-pass correlation directly attacks
   the 28-40% DRAM-utilization bottleneck.
2. adjacent overlap high + distinct ratio high → window co-selection (XShare proper):
   prefetch union of predicted experts for the verify window.
3. all overlaps low → routing entropy is intrinsic; execution-side kernel work
   (INK_MOE_FUSE, q30) is the only lever; close this line.

## Falsification notes
- overlap is necessary not sufficient: even high overlap only pays if the prefetch
  can overlap compute (memory-bound already, so extra reads compete — the win must
  come from ELIMINATING re-reads not adding them)
- verify rows already merge ideally (impl/ideal=1.0, wave28) — XShare must target
  the loop-pass dimension, not the verify-row dimension

## CORRECTION (2026-11-30, same-day self-review): the cross-pass "free lunch" is mostly illusory

The initial framing — "pass-2/3 expert traffic can be eliminated because pass-1 already
loaded those experts" — was wrong about the memory hierarchy:

1. **Unified memory means weights have exactly ONE home: DRAM.** There is no
   GPU-side weight persistence at all. Every expert byte must stream through the
   memory controller every time it is read, regardless of which pass reads it.
   "Already loaded in pass 1" is meaningless — nothing stays loaded.
2. **GPU cache rescue is hopeless across passes.** Within one token, pass-1 of
   layer L and pass-2 of layer L are separated by ~11 other layers x 3 passes of
   streaming (~hundreds of MB) — any cache line is evicted orders of magnitude
   before the revisit.
3. **What actually works is simultaneous consumption** — rows that read the same
   bytes at the SAME time share one streaming. That's exactly what batching and
   merged verify already do (impl/ideal=1.0). The only remaining reorganization
   lever: pipeline multiple tokens staggered through the loop structure so that
   pass-2-of-L for token T coincides with pass-1-of-L for token T'. But this is
   just another form of batching — and CB already merges rows across slots whose
   positions naturally differ. The marginal value is bounded by how much the
   natural position spread already covers the pass structure.

Net: q33's TRACE-B distinct ratio remains meaningful (it measures how much
sharing the CURRENT batching already achieves vs the theoretical union), but
the cross-pass overlap measurement (TRACE p01/p02/p12) does NOT license a
prefetch design. Its remaining value is narrower: if cross-pass overlap is
high, then serving K tokens in lockstep passes (loop-aware batching) dedups
expert reads by up to 3x vs scattered serving — a claim about batching policy,
not about caching. The execution-side kernel line (INK_MOE_FUSE, q30) stays
the primary lever regardless of what q33 shows.


## Structural analysis addendum (same review): why the remaining levers are exactly three

Apple GPU unified memory means expert bytes live once in DRAM and EVERY read consumes
memory-controller bandwidth — there is no compute-side persistence. L2 (~tens of MB)
cannot rescue loop revisits: within one token, the pass-0/pass-1/pass-2 visits of layer L
are separated by hundreds of MB of other streaming, so the intrinsic cost is 3x expert
streaming per token (once per pass), structural to looped models.

Since bytes-read-per-token is the currency, only three levers remain:
1. **Fewer unique experts per visit** — batching/merged-verify dedup (impl/ideal already
   1.0 for verify rows; q33 TRACE-B measures the residual for loop visits under CB)
2. **Smaller bytes per expert** — nvfp4 halves expert traffic (the nvfp4 Metal PR #7458
   is therefore not just storage, it's a decode-speed lever)
3. **Better utilization of the same bytes** — INK_MOE_FUSE q30: 28-40% DRAM utilization
   of the expert phase means the same traffic can be moved faster

Corollary: any paper or proposal claiming to reduce loop-model decode cost via
"cross-pass reuse/caching/prefetch" is selling a memory-hierarchy misunderstanding
unless it specifically means batching-policy dedup. This kills several survey items
preemptively and sharpens what to look for in wave30.