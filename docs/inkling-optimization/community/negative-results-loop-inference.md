# Negative results on looped-transformer inference optimization (Inkling-2-Mini, fixed-3-pass)

Measured on Apple Silicon (M1 Max) with the strata Metal engine, SQ-10 quantization,
greedy/sampled exact-match harnesses with fixed seeds. Every claim below has a
same-protocol control measured with the same binary, prompts, and seeds — cross-binary
comparisons are marked and discounted. We publish these because each of these ideas
looks promising in the literature or in community implementations, and several have
positive results *on models trained for them* — but they do **not** transfer to a
fixed-pass production checkpoint. Detailed evidence trails: `docs/inkling-optimization/SKILL.md`
(waves 13–24).

## 1. Runtime loop-count reduction is OOD collapse, not free speed (DEAD, measured ×3)

Inkling-2-Mini applies its 24-layer core 3 times per token. Halving passes at
inference (the LoopCD paper's FLOPs saving on Ouro/Huginn) does not degrade gracefully:
GSM8K accuracy collapses to **3.3%** (n=150, temp 0.6, seed 42, gen 768; control 79.3%
at 3 passes, same protocol and binary). Failure mechanism is not noise but
*answer-correct-then-never-terminating meta-commentary repetition* — the model reaches
the right answer and then loops structural filler. Nanoattention independently reports
the same floor: 2-pass + LoopCD produces syntax glitches and fails 32K needle retrieval.
**Pass reduction requires training for variable depth (MoR/Ouro-style). It is not an
inference-time lever on fixed-pass checkpoints.**

## 2. Token-skipping / early-exit across loop passes has no signal to exploit (DEAD, measured)

FlashLoop-style per-token pass skipping: the hidden-state delta across passes is
diffuse — top-10% dimensions carry only 0.13–0.16 of delta energy, and token-level
skip-or-not agreement with the oracle is at noise floor (Jaccard ≈ baseline). LoopSpec
zero-training early exit: 27.7% GSM8K vs 79.3% control. The loop passes do not compute
a monotone refinement you can truncate; they write structurally different things into
the residual stream. **There is no free depth redundancy in the pass dimension.**

## 3. Cross-pass attention reuse lives in the read path, not the write path (measured)

Per-visit KV dumps probed three reuse hypotheses. Result: the reusable structure is in
*which positions pass p+1 attends to* (the attention index), not in the K/V values pass p
wrote. ARLoop (arXiv 2611.05234) independently supports a windowed variant: depth-attention
over a small trailing window matches full-history quality at large depth counts — consistent
with our 6-layer attention-residual window being sufficient. Recomputing or rebuilding
K/V values in place has no theoretical payoff; indexing/selection kernels are where the
attention-side headroom is (this is also why DSA-style sparse indexing is the right
direction for looped SWA models, not value compression).

## 4. Draft-model temperature calibration is not a lever under greedy verify (DEAD, trivially)

Speculative acceptance depends only on the target's argmax; temperature-scaling the
*target* distribution cannot change acceptance under greedy verification, and the draft's
own temperature sweep confirmed zero gain everywhere. Measured draft/target disagreement
is structural: the draft's argmax differs from the target's at 64% of positions — no
sampling trick closes that; only training does (HSM/HSGD/NarrowSpec-style objectives,
or on-policy distillation against the *quantized* target — see positive note below).

## 5. MoE expert merging/rank-compression does not fit this router regime (DEAD, measured ×2)

Latent-MoE style expert compression: routed-expert weight spectra are flat
(r90 ≈ 47–65% of dimension), and cross-expert subspaces are near-orthogonal — there is
no shared low-rank basis to factor through. Conversion-based expert merging loses the
routing entropy that carries the capacity. Positive redirect: the only promising form is
*dedup/merge analysis on the output side* plus train-time restructure, not post-hoc
conversion.

## Positive results in the same series (for contrast)

- **On-policy MTP re-distillation against the quantized target works**: DSpark pos-1
  acceptance +18%, greedy prefix run +41% (0.77→1.08/7, n=600 anchors) after distilling
  on SQ-10's own tap distribution with position-decay weighting. Drafts trained against
  bf16 taps collapse on quantized targets; the fix is data, not architecture.
- **Merged continuous-batching verify is numerically clean**: byte-identical tokens with
  spec_batch on/off; near-tie top1/top2 logit margins are absent on natural traffic
  (p10=1.84 over 370 candidate rows); keeping merged verify live across other slots'
  prefill does not disturb numerics.
- **Prefill pass-count reduction (1-pass prompt processing) does not collapse GSM8K**
  (74.7% vs 79.3% 3-pass control — the 4.6pp gap is within noise-edge and under
  long-context investigation) *unlike* decode pass reduction. Asymmetry makes sense:
  prompt processing doesn't need the terminal refinement the generation loop depends on.

## Methodology notes

- All accuracy numbers: GSM8K exact-match, n=150, temp 0.6, seed 42, gen 768, parallel 4,
  same binary. We have evidence of cross-binary baseline drift (68.7% vs 79.3% same-protocol
  on different builds), so no cross-binary comparison is ever load-bearing in this document.
- "DEAD" means dead *for fixed-pass checkpoints without retraining*, not dead as a research
  direction. Several of these (MoR, variable-depth training, trained expert restructure)
  are live training-time directions.

*Maintained at github.com/sonder-albert/Strata (branch inkling-metal-opt), docs/inkling-optimization/.
Hardware: M1 Max 64GB. Model: Inkling-2-Mini SQ-10 (9.75GB) unless noted.*

## Pass-ahead expert prefetch — DEAD (2026-12-01, measured)

Cross-pass same-layer routing Jaccard on Inkling-2-Mini (sq10, greedy, 1267 decode
steps × 48 visits × top-8 experts): pass0↔pass1 = 0.504 mean, pass1↔pass2 = 0.466,
pass0↔pass2 = 0.373. Monotonic decay with depth (phys8: 0.54-0.57, phys17: 0.27/0.18).
Chance level across different layers: 0.034. Conditional prefetch hit rate
P(expert reused in pass1 | active in pass0, same layer) = 0.644.

The 0.94-0.97 temporal routing locality reported for ordinary transformers
(temporal-expert-caching 2611.36634) does NOT transfer to looped models: each pass
rewrites the hidden state through the recurrent core, so routing drifts structurally.
On a DRAM-bound serving stack, prefetching with 50% false-positive rate burns more
bandwidth than it saves. Not funding. A logits-predictive variant has a low ceiling
for the same reason (the distribution itself shifts, not just its realization).
Source data: research/crosspass-routing-jaccard.json.

## One-loop pass1→pass2 hidden-state prediction — DEAD on short sequences (2026-12-01, measured)

arXiv 2611.37142-style one-loop adaptation requires predicting the pass-2 exit hidden
state from the pass-1 exit state at cosine >> 0.9. Measured on Inkling-2-Mini v1 tap
dataset (23 generations, 2467 triples, positions ~11-431):

- causal-attention transformer (5.9M params, cross-token context): test cos 0.7017
- pointwise MLP control (4.3M, no context): test cos 0.7129
- context value ctx − MLP = −0.011, replicated across 3 independent per-generation
  splits (−0.0112 / −0.0052 / −0.0119)
- per-position curves parallel out to pos 430 (>150 tokens of available context):
  context length contributes exactly zero marginal predictive power
- persistence baseline cos 0.055 — the 0.70 ceiling is genuine reconstruction, but it
  sits entirely in the context-independent part and far below the 0.9 funding line

Both models overfit after epoch 20-40 on 18 train generations, so 0.70 is a data
ceiling, not undertraining. The paper's load-bearing variable (sequence context) is
a NEGATIVE contribution on Inkling — the hidden state at pass boundaries is nearly
memoryless across tokens. Final verdict deferred to the v2 long-sequence dataset
(positions ~600, queue leg 56) using the same script, but reversal would require the
context term to flip sign AND grow by 0.2 cosine — no mechanism in evidence suggests
either. Script: tools/oneloop_ctx_probe.py; data: research/oneloop/ctx_probe_v1.json.
