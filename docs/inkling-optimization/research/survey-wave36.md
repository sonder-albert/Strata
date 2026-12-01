# Survey Wave 36 (2026-12-01) — 4 incremental papers after wave35 dedup

Coverage: arXiv recurrent-depth/looped-transformer feed through 2026-11-27.
Dedup vs waves 6-35: 2611.37814 (rectifying latent dynamics), 2611.37142 (one-loop, ADOPT wave35),
2611.36567, 2611.35712, 2611.34923 already covered. New this wave: 4 papers.

## 1. FlyingStart (2611.34492) — ADOPT-CANDIDATE, highest priority this wave

Claim: in recurrent-depth decoding every token starts iteration from random noise and pays
full convergence cost. The fixed point of token t+1 is predictable from the state where
token t stopped, after a learned change of coordinates. A **linear warm start fitted in
closed form on the frozen model** costs <5% of one loop; the iteration and stopping rule
are unchanged, so the exit criterion still certifies the same distance to the fixed point
— loops are removed at unchanged accuracy BY CONSTRUCTION of the certificate.

Results: Huginn-0125 matches strongest training-free baseline with 14-19% fewer decoding
layers, +16-18% batched throughput in two serving engines, further +10-14% on top of
self-speculative decoding. Contraction analysis predicts loops saved on all four models.

Why it matters for Inkling specifically:
- Inkling fixed-point-ish recurrence (looped core, per-pass messages) has exactly the
  "every token restarts from scratch" cost structure this attacks.
- Training-free + closed form = no cloud training needed, pure host-side linear algebra
  collected from decode traces (the pass-convergence tap data q40 is collecting is almost
  exactly the fitting input).
- Stacks multiplicatively with spec decode (their own +10-14% on top of self-speculation)
  — directly relevant to our dspark path, not competing with it.
- Exit-certificate argument is the key safety property: quality cannot silently degrade
  because the stopping rule still measures distance-to-fixed-point honestly.

Caveats: Inkling's recurrence is NOT a strict fixed-point iteration (per-pass messages
inject new information each pass, passes are not interchangeable). The warm-start
predicts the converged state; with message-passing structure the right target is
"pass-3-equivalent state" — needs adaptation, not literal port. Verify on q40 data first.

Action queue: after q40 pass-convergence data lands, fit the linear map W: s_t^final ->
s_{t+1}^final in closed form, measure contraction factor, decide whether a 2-pass+
warm-start beats native 3-pass at iso-quality on GSM8K/ARC-C. Pre-registered gate:
tok/s gain >= 1.15x at <=1pp quality delta on canonical.

## 2. Scaling Looped MoE under Matched Budgets (2611.34276) — ARCH-GUIDE, not inference

Systematic iso-param/iso-FLOP design study. Findings: (a) gated inner-loop state updates
+ cross-stage residual improve information flow; (b) best config: single-pass Core depth
= 25-35% of total unrolled depth, saved params reallocated into extra routed experts per
layer, zero extra compute; (c) after 1T tokens, 69B MLA / 51B KDA MoE beat budget-matched
non-recurrent baselines by +1.16/+2.29pp avg over 4 benchmarks.

Inkling relevance: Inkling-2-Mini is 12/24 = 50% looped-core depth — OUTSIDE their
25-35% optimal band. Interpretation caution: their "Core depth" definition differs
(shared block vs our 6-17 loop window). If the band transfers literally, Inkling is
over-looped and some quality/efficiency is being left on the table — supports the
direction of ctrlgate/one-loop adaptations that effectively re-balance depth allocation
at inference time without retraining. Not directly actionable for inference optimization;
file under arch-morphing background evidence.

## 3. DuoMI (2611.33952) — TRAINING-SIDE regularizer, moderate priority

Dual mutual-information regularization for expert routing across loop rounds: round-level
marginal MI limits dependence of aggregate expert usage on the round; token-level
conditional MI penalizes cross-round routing changes outside a target interval. No extra
params, sparse top-k unchanged at inference. +1.74pp avg over 15 tasks on looped OLMoE.

Relevance: this is a TRAINING-time regularizer — belongs in the ctrlgate/adapter training
recipe family, not inference. Connects to our verify-window expert-dedup observation
(experts repeat across passes → cache/dedup opportunity): DuoMI explicitly shapes that
reuse pattern during training. If we ever do a full fine-tune round (tinker/a800 scale),
adding DuoMI-style penalties costs nothing and buys both quality AND a more compressible
expert-access pattern. Filed for the training-recipe skill.

## 4. Preference write-back (2611.33468) — VALIDATES our ctrlgate protocol

Deep passes mostly redistribute probability among already-high-ranked tokens. Training
ONLY the shared block through ONE pass on deep-pass continuations (no reference answers,
no correctness filtering) — "preference write-back" — improves both one-pass and
multi-pass accuracy. At target depth, models beat non-recurrent controls matched for
data/token budget on all six math benchmarks, mean relative gain up to 46.2%.
Key finding: **one-pass training outperforms full-depth training** at 4-pass inference.

Relevance: direct external validation of the ctrlgate/loopgate training design choice —
cheap-pass supervision transfers to deep-pass deployment. Their no-reference,
no-filtering result also relaxes our data requirements: trajectory quality filtering is
less critical than coverage. Cross-confirms the Sparrow/constrained-Muon direction
(wave33-35): the adaptation surface is small and structured.

## Wave 36 verdicts

| paper | verdict | next action |
|---|---|---|
| FlyingStart 2611.34492 | ADOPT-candidate, training-free | fit linear warm-start on q40 data; pre-registered 1.15x/1pp gate |
| scaling 2611.34276 | arch-guide background | cite in latentmoe/arch-morph design docs |
| DuoMI 2611.33952 | training-recipe addition | add penalty terms to adapter training recipes when next edited |
| write-back 2611.33468 | protocol validation | cite as external evidence for ctrlgate design; relaxes data filtering |

Death-list update: no new entries. One-loop exclusion stands revised (wave35): learned
state-prediction pass-skipping remains legal; FlyingStart is a third independent
confirmation that learned state initialization/prediction is the live frontier.

## FlyingStart first empirical check on Inkling data (2026-12-01, pre-registration data)

**CORRECTED numbers (2026-12-01 later same day) — the table below replaces the
original fit, which had a tag-semantics bug**: INK_HTAP writes tag = target index
into the visits list {6,18,30,42}, NOT the pass index. The original fit read
final=tag2 (pass-1 exit) as "final" and first=tag0 (shallow control, mid pass-0)
as "pass-1 state", so the quoted 0.8817 was actually shallow->pass1-exit — a pair
nobody asked about. Corrected fit (final=tag3 pass-2 exit, input=tag1 pass-0 exit):

| fit | test cos mean | persistence | verdict |
|---|---|---|---|
| cross-token s_t -> s_{t+1} (pass-2 exit) | **0.5546** | 0.5443 | lift only **+0.010** |
| same-token pass0-exit -> pass-2-exit | **0.61** | — | learnable but far below substitution grade |
| spectral radius of cross-token W | 0.9928 | — | mildly contracting, but irrelevant at this fit quality |

Independent replication with the new dataset builder (tools/oneloop_dataset_build.py,
seq-aware segmentation + shuffled 80/20, n=1267 q40-only triples): ridge
pass1->pass2 cos **0.639** vs persistence 0.173; with q27+q40 merged (n=2467):
cos **0.523** vs persistence 0.109 — the q40-only number inflates because gen64
tails are low-entropy. Honest current floor: **linear within-token predictability
~0.52-0.64 cosine**, nowhere near substitution grade; the paper's nonlinear
masked-attention predictor exists precisely because linear underfits. In-sample
cos 0.9998 shows capacity is not the constraint — generalization is.

Pre-registered gate outcome: **flyingstart_viable = FALSE on current data** (lift
+0.010 << 0.02, and that was WITH the inflated wrong-tag numbers). The one-loop
direction survives but is now correctly calibrated: linear floor ~0.6 cosine;
the nonlinear predictor (2611.37142) must deliver >>0.9 cosine or the pass-substitution
is unsafe. Dataset v1 (2467 triples) extracted at research/oneloop/oneloop_tap_v1.npz;
longer-horizon collection (gen512+) still needed — positions in both captures
only reach ~90/400, so long-range predictability is unmeasured.
