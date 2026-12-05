# DSpark distill v2 — on-policy redesign (wave27b, RCA-driven)

Status: design, awaiting cloud GPU slot (kaggle frozen till weekly reset; A800/Tinker busy).
Depends on: research/dspark-live-reversal-rca.md (root cause), survey-wave27.md direction 2 (Draft-OPD framework).

## Why v1 failed (evidence recap)

v1 trained on gold-window teacher forcing: CE(logits_s, stream[apos+s]) with the
prefix context always being REAL tokens. Live, the draft chains its own predictions
into the context AND the verify-repair/rollback path leaves repaired states the
training distribution never saw. Measured: offline argmax-match 0.362 but live
conditional acceptance 0.405 with coverage 20.5% (offer rate 50.5% vs base 90.1%) —
the draft both hits less AND quits earlier, the classic exposure-bias signature.

Draft-OPD (arXiv 2611.20205) reports +25% acceptance length from on-policy
distillation [author-claimed]; 2611.32129 documents the acceptance-position
profile degradation; OnlineSPEC (2611.35940) same-direction online variant.

## v2 deltas over payload/dspark_distill.py (minimal-change list)

1. **Mixed on-policy windows** (the core fix). For a fraction ρ of training windows
   (start ρ=0.5, ablate {0, 0.5, 1.0} if budget allows), construct the context by
   draft self-rollout: run the student chain for the 7 draft steps using its own
   argmax predictions as the prefix continuation instead of gold tokens. Loss is
   still CE against GOLD targets at each position (the teacher correcting the
   student on the student's own distribution — this is the OPD mechanism, not
   self-training on own outputs).
   Implementation: two-pass per window — first a no-grad rollout pass to build
   the corrupted context, then the graded teacher-forced-on-corrupted-context pass.
   Cost: ~1.5-1.8x step time on the same GPU budget; window count can drop
   proportionally, total compute unchanged.

2. **Verify-repair state injection**. After the student chain diverges (first
   position where argmax != gold), emulate the rollback-repair state: replace the
   diverged suffix with gold tokens at the repair boundary — matching what the
   engine's verify loop actually leaves in KV. Fraction of windows: all on-policy
   windows. This is the piece of live state distribution pure OPD papers don't
   cover (they assume standard speculative inference without our merged-verify
   rollback); include because RCA identified repair contamination as a contributor.

3. **Position-weight recalibration to live chain stats** (zero-data-cost).
   v1 used linear position decay across the 7-step window. v2 must weight by the
   measured live acceptance-position curve (verrow per-position acceptance from
   queue25's dspark-live-rerun). If live acceptance collapses after position 2-3,
   late-position training signal is wasted budget — truncate or downweight.
   Gate: re-derive weights from queue25's per-position data when it lands; do NOT
   ship v2 training with v1's uniform-decay assumption.

4. **Chain-length decision training (offer-rate fix)**. v1's draft quits early
   live (offer 50.5% vs base 90.1%). The draft-length controller (cumprob/D-cut
   thresholds) must be recalibrated against live windows, not offline. Cheap:
   post-training calibration sweep on live traffic, pick threshold matching the
   acceptance-length optimum, verify with clean A/B.

## Promotion gates (binding, replaces the demoted offline gate)

offline prefix_run is a SANITY CHECK ONLY (catches broken training, says nothing
about promotion). Promotion requires ALL of:
- live clean A/B tok/s improvement over base (same traffic mix, queue25 protocol)
- coverage (accepted/generated) >= base coverage
- conditional acceptance >= base conditional acceptance - 2pp
- repetition-rate parity (ngram stats, no degradation)
- byte-exactness NOT required (spec-verify guarantees output equality by construction;
  what matters is speed at equal output)

## Cloud execution notes

- Same NF4 training format as v1 payload (fits 24GB tiers); on-policy rollout adds
  activations for the extra pass — batch size may need halving on 24GB, fine on A800/80GB.
- Muon/Sparrow optimizer unchanged (matrix params); gate biases stay AdamW.
- Data: same openr1/fineweb windows; corruption happens on-the-fly, no extra dataset.

## Addendum 2026-12-04 — LoopD distillation loss (TV+KL+CE) merged into v2 (leader decision)

LoopD (2612.03418, full-text review in research/loopd-integration-spec.md) trains its
drafter with a loss whose first term is exactly the acceptance-rate bound:

    L_pos = ||p - q||_1 + 0.1*KL(p||q) + 0.1*CE(q, argmax p)
    (p = teacher next-token distribution at the position, q = student)

||p - q||_1 = 2*TV, and (1 - TV) is precisely the per-position acceptance probability
under lossless speculative verification — so unlike pure CE, this loss optimizes the
quantity the engine actually harvests. v2 adopts it as the loss core:

1. Teacher forcing on (possibly corrupted) context already requires teacher logits at
   every position — the p tensors are free byproducts of the training forward, no extra
   teacher pass needed.
2. CE-to-gold is RETAINED but demoted to the lambda-weighted sharpening term (as in
   LoopD): hard-target CE alone over-trains tail mass the verifier never accepts.
   Default: total = TV + 0.1*KL + 0.1*CE. Ablation arm: pure CE (v1 parity) if budget allows.
3. Compatibility check vs the wave-28 draft-training verdicts: REAL/FreDraft warned that
   surrogate losses can reverse gradient direction when their covariance with acceptance
   is wrong-signed. TV is not a surrogate — it IS the acceptance bound, so that failure
   mode does not apply; SpecOPD remains the outer protocol (branch-parallel on-policy),
   LoopD loss replaces the inner objective. Recorded as compatible-by-construction.
4. Implementation note for the payload: q must be the FULL softmax (not top-k truncated)
   or TV is biased upward by the truncated tail mass; fp32 accumulate for the L1 sum —
   bf16 rounding on 200k-vocab tails is large enough to matter at the margins we care about.
