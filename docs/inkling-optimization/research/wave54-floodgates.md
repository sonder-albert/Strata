# wave54 — Floodgates (arXiv 2611.33896) vs Inkling R=2: verdict and the transferable parts

Paper: "Looped Models are Fast Multi-Token Predictors" (Suleymanzade et al., EPFL/UMD/KAIST).
User-sourced 2026-12-03. PDF mirror: ~/dageno-modelbench/papers/floodgates-2611.33896.pdf

## What they actually did

LoRA-adapt a SINGLE shallow loop of a looped model (θ frozen) to draft k future
tokens in parallel from mask tokens, attending to the DEEP (final-loop) prefix
cache that verification already computed. Self-generated training data, CE over
k future positions, ~61M adapter params. Elastic drafting (extra passes of the
pretrained loop) only pays when R is large (32-loop models: E=24 best).

## The decisive comparison for us (their Table 3, Ouro 1.4B, R=4)

| drafter | params | depth cost | GSM8K speedup (tokens/step) |
|---|---|---|---|
| separate 1-layer EAGLE | 56M | 1% | 2.55× (2.9) |
| separate 4-layer | 210M | 4% | 3.70× (4.5) |
| separate DFlash 5-layer | 278M | 5% | 4.32× (5.1) |
| Floodgates single loop | 61M | 25% | 5.48× (7.6) |

Acceptance is dramatically better for the shared-loop drafter (7.6 vs 5.1
tokens/step) because it uses ALL model parameters + deep prefix cache. BUT the
drafting cost column is what transfers to Inkling — and it kills the naive port.

## Inkling-2-Mini verdict: R=2 is the worst case for loop-drafting

Inkling runs R=2 loops per decoding step (production). A single loop therefore
costs **50% of a decoding step**, not 25% (Ouro R=4) or 3% (32-loop models):

    cost/step  = draft(0.5) + verify(1.0) = 1.5 decoding-steps of weight traffic
    break-even tokens/step = 1.5  (i.e. acceptance must exceed 1.5 just to tie)
    vs DFlash2 separate drafter: draft(~0.05) + verify(1.0) = 1.05 → break-even 1.05

Scaling their Ouro acceptance optimistically (R=2 shallow loop is weaker than
R=4's first loop — less all-depth supervision pressure at depth 1 of 2):
even at their 7.6 tokens/step, Floodgates-on-Inkling gives 7.6/1.5 = 5.1
tok/step-equivalents vs DFlash2's 5.1/1.05 = 4.9 — a wash under generous
assumptions, a loss under realistic ones. And elastic drafting is impossible
(each extra pass costs another 50%).

**Verdict: do NOT port Floodgates to Inkling R=2 as the primary drafter.**
DFlash2 remains the correct architecture for a 2-loop model: near-zero draft
cost with acceptance that the P0 intake test will now measure with official
weights (gate: mean_step >= 4.2).

## What IS transferable (ranked)

1. **Self-generated training data is the paper's own protocol** (x ~ D
   self-generated in Algorithm 1) — third independent confirmation after the
   q57 i0-degradation evidence and the DFlash2 authors' own recipe. The
   wave53 data-domain verdict is now triple-sourced. run9 rollout harvesting
   (already wired with raw think_ids) is the correct data path.

2. **Deep-prefix-cache conditioning is already Inkling's architecture** — the
   looped block at pass r attends to keys/values of the current pass. Our
   drafter taps {5,23,41,48} which are pass-2 (deep) layer outputs for the
   looped trunk. The paper's +1.3× from deep-cache conditioning is evidence
   FOR our tap design, not against it — consistent with the wave53 closure of
   the tap-pass-index suspect.

3. **The R-elasticity tradeoff is a real design axis we have not costed**:
   running Inkling verification at R=3-4 (it is a looped model — pass count is
   a runtime knob) raises draft quality for ANY loop-drafting scheme and the
   paper shows acceptance scales with supervision depth. If a future experiment
   runs the target at R=4 (2x verify cost), loop-drafting at 25% cost becomes
   Ouro-shaped and the comparison flips. This couples directly to the
   ctrlgate/loopgate adaptive-pass line: pass-count policy and drafting
   architecture are ONE joint optimization, not two separate ones. Logged as
   design axis, not action — pass-count escalation is a training-time decision
   (quality degradation at untrained depths is unknown for Inkling).

4. **Training recipe trivially reusable**: LoRA on shared block + learned mask
   embedding + CE on k future tokens + self-generated data + w_j loss weights.
   If ever needed, k=8..12, 32K steps, matches DFlash2 optimizer settings.

## Cross-links

- wave53-draftalign: P0 intake test decides engine-vs-training attribution;
  this paper does not change that gate, it only sharpens what to do in each
  branch. P0 >= 4.2: fix our distill data (self-generated) — triple-confirmed.
  P0 ~2.1: engine/tap bug — this paper's deep-cache evidence slightly raises
  the prior that the bug is in HOW taps feed the drafter vs the deep cache,
  not WHICH layers are tapped.
- Draft-OPD death verdict: unchanged (independent mechanism).
