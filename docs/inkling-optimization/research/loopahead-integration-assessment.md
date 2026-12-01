# LoopAhead (arXiv 2611.40037) integration assessment — 2026-12-02

## What it is (abstract-level, full read pending)

Training-free decoding framework for looped transformers, three mechanisms:
1. **Early bonus logits sustain longer drafts**: instead of a separate drafter, shallow
   passes' logits draft multiple tokens ahead (block drafting, not token-wise).
2. **Online draft automaton**: incorporates first-stage top-k predictions BEFORE final
   verification completes — fresh contextual candidates for compact draft trees.
3. **Block wavefront pipeline**: shallow verification selects sequences whose computed
   states advance TOGETHER through remaining loops — overlapping drafting with verification.

Claims: 3.75-7.97x over SGLang autoregressive, greedy, six models five benchmarks.

## Fit against our current state

- **vs dspark**: our distilled drafter pos0 acceptance 0.707. LoopAhead's bonus-logits
  drafting is training-free but shallow-logit drafts are inherently weaker than a
  distilled MTP. HOWEVER the block/wavefront machinery is orthogonal to WHO drafts.
- **vs our merged-verify CB server**: the wavefront pipeline IS a continuous-batching
  scheduling design — states advance through remaining loops as blocks while drafting
  overlaps. This is exactly the cb-server-v2 problem (PassComposer). The automaton
  feeding candidates before verification completes is precisely the pipeline-bubble
  killer our q55 serial-chain measurement is quantifying.
- **Key difference from Floodgates**: Floodgates trains LoRA for multi-token drafting;
  LoopAhead is training-free. Lower adoption cost, but our dspark already exists —
  so LoopAhead's marginal value for us is the PIPELINE, not the drafting.

## Verdict: WATCH-then-ADOPT for the pipeline pieces

Action order:
1. Wait for q55 (serial-chain bubble quantification) — it measures exactly how much
   the wavefront overlap would buy us.
2. Read the full paper + inspect their code (github linked in arxiv page) for the
   shallow-verify block-selection algorithm — is it compatible with our tree-verify?
3. The automaton is the cheapest piece to adopt: host-side candidate management,
   no kernel work.

NOT a drafting replacement for us — our distilled dspark is stronger than any
training-free shallow-logit drafter. The value is scheduling.
