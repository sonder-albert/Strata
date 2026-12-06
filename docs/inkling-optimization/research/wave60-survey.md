# Wave 60 survey — 2026-12-06 scan of 12-04..12-06 arrivals

Scope: arXiv listing search `looped transformer` / `recurrent depth` / `cross-head attention` sorted by
submission date, 12-04 through 12-06 inclusive, plus cross-head attention tail back to Oct. Primary
abstracts fetched to `wave60-sources/`. Filtered against settled verdicts in the hub SKILL.md before
reading: LoopAhead training-free family DEAD, TALA/MoLT/U-MoLT closed, pass-reduction dead,
Floodgates deferred, draft alignment is a TRAINING-stage item not current work.

## Verdicts

### 2611.40948 — "What Survives a Loop?" Looped Attention Residuals — REGISTERED as convergent evidence
Trained-from-scratch (3B FineWeb-Edu tokens, 8 variants): replacing additive residuals with depth reads
where each sublayer reweights earlier outputs of the current pass individually and reads a tokenwise sum
from each completed pass: **+10.23pp held-out accuracy encoder / +0.96pp decoder** at 4 passes.
- This is the mechanism family our headattn loom arms generalize (head-level content routing instead of
  per-sublayer scalar weighting). Decoder gain is small — consistent with our design constraint that
  cross-pass reads matter more than within-pass reads for causal decode.
- Action: none (loom v6 headattn arms ARE the experiment). Cite in loom verdict writeup as independent
  convergent evidence that depth-history reads beat additive residuals at 4-pass scale. NOT a death
  sentence for additive residuals — their residual read is per-pass tokenwise sum, cheaper than ours.
- Inference-cost note: their encoder number is irrelevant to us (bidirectional); the decoder +0.96pp
  is the honest anchor for causal-loop expectations at this scale.

### 2611.38680 — "Your Query Is My Key" cross-head cyclic rings — shelved, scratch-only
Cross-head cyclic ring: one projection per head, borrow the other from a neighboring head, halving
QK params/GEMM/optimizer states with competitive small-scale results. Interesting but scratch-training
only — cannot retrofit onto a fixed checkpoint (Q/K are baked). Registered in the train-from-scratch
architecture candidate list. NO action; Inkling adaptation path unaffected.

### 2610.35544 — StateLoop persistent gated state — convergent with ctrlgate family, no new mechanism
One persistent state per token across iterations, learned gate controls retain-vs-incorporate, projected
back into backbone output. Pile PPL and 8 zero-shot tasks improve over vanilla looped; advantage grows
with trained loop depth. Mechanism is isomorphic to Inkling's existing LoopMessageGate family (which
ctrlgate already adapts): scratch-trained validation of the gating family we are already exploiting.
No action — ctrlgate v2 (Paddle/A800, user-click-gated) remains the incumbent.

### 2612.03418 — LoopD diffusion drafting — DUPLICATE of already-integrated wave entry
Single shallow loop + LoRA as diffusion drafter, token-tree scheduler, up to 5.76x on Ouro-1.4B.
Already integrated 12-04 (draft-stage reserve). Confirm no new content; keep deferred behind
arch → infra → draft ordering. Speculative Loop 2612.00989 (draft-depth cost analysis, native drafting
loses to trained EAGLE-1 at depth 8 on Huginn) reinforces the SETTLED verdict: training-free shallow-loop
drafting is inferior to trained drafters — DFlash/DSpark training path stays the draft-stage plan.

### LoopDrive / BiLoopFormer / MoLo / IGGLoop — out of scope (vision/driving/multimodal)

## Net change to the research program
Zero re-planning. Convergent-evidence citations for the loom verdict writeup (2611.40948) and the
ctrlgate family (2610.35544). The cross-head attention literature outside Loom remains parameter-sharing
tricks (2611.38680) — no other entity-routing heir has appeared; loom headattn remains the open frontier.
