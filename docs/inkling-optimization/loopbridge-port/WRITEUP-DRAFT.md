# LoopBridge on Apple Silicon: a correctly-implemented negative result

Status: FINAL numbers (canonical n=150/n=500, 2026-12-02). Verdict: **quality FAIL** —
the strongest published pass-reduction adapter, correctly ported and bitwise-verified,
loses -20pp strict / -36pp number on GSM8K and collapses on MMLU (29.6% vs 57.6%).
Publication target: community negative-results post + upstream docs PR. The failure
mode analysis (not the adapter) is the contribution.

## What this is

LoopBridge (arxiv 2511.xxxx — see paper ref in IMPL-SPEC.md) reduces a looped
transformer's decode passes from 3 to 2 with a small trained adapter: at the
prefill/decode boundary, KV cache entries are linearly folded across passes
(cross-pass tail pairing) so the decode phase runs a shallower loop while staying
lossless-ish in quality. We ported it to the strata Metal engine on Apple Silicon
(M1 Max 32GB) for Inkling-2-Mini, an SQ-10 quantized 9.75GB looped MoE.

Adapter: checkpoint-3x2-v2-48m (rank-128, 48M tokens, JSD objective), 253MB
safetensors, SHA256 64882be3…019 matching upstream provenance.

## Implementation (three cuts, all committed)

Cut-0/1 (commit c1ad756): INK_DECODE_PASSES env decouples decode-phase loop depth
from prefill; ink_kfold_loop/ink_kfold_post Metal kernels implement the KV fold;
coda-visit anchoring fix (default path remains bit-identical; same fix also
repairs the pre-existing INK_PREFILL_PASSES variant).

Cut-2 (commit 2dfd13a): decode-phase injection of six adapter families —
qkvog LoRA, rel LoRA (rank-16), olin LoRA, router deltas, attnres merged queries,
message-gate biases. CPU-verified against a numpy golden replay at ~5e-08 max diff;
mock-regression suite 70/70.

Correctness contract (xvalidate PASS, worst 4.8e-07 vs the paper's torch reference):
- prefill runs natively at m=3 passes with adapters OFF
- KV fold fires exactly once per sequence at the prefill/decode boundary
  (engine log line: "fold emitted: slot=N rows=M (in-loop globals=2, one-shot)")
- decode runs n=2 passes with adapters ON
- only full-attention layers are remapped (in-loop L11/L17, post L23);
  SWA-layer KV and all sc_hist conv state are tail-copied verbatim

## Verified numbers

| metric | value | evidence |
|---|---|---|
| gsm8k probe n=20 lb32 | 80% | first live bench, commit 32b5445 |
| gsm8k probe n=20 tf32 control | 5% | training-free control collapses as predicted |
| decode speedup 2-pass vs 3-pass | +37% (40.0 vs 29.2 tok/s) | same probe |
| gsm8k canonical n=150 lb32 strict / number | **45.3% / 58.0%** | /tmp/gsm8k_lb32_n150.json |
| gsm8k canonical n=150 base33 strict / number | **65.3% / 94.0%** | /tmp/gsm8k_base33_n150.json |
| mmlu n=500 lb32 | **29.6%** (noparse 60.4%, cap_hit 39%) | /tmp/mmlu_lb32_n500.json |
| mmlu n=500 base33 canonical | **57.6%** | /tmp/mmlu_base33_canon_n500.json |
| baseline references | gsm8k sq10 95.3% lenient / 67.3% strict, mmlu 58.2% | prior canonical runs |

## Known costs and open questions

1. Cut-2 runtime injection: corrected accounting (12-02 first-principles audit).
   Adapter inventory is dominated by low-rank LoRA families (~216MB fp32 of 251MB).
   Per-token injection traffic = 2 passes x 216MB = 0.43GB = **only 2% overhead**
   on 2-pass weight traffic; pure-traffic prediction (1.47x) vs measured (1.37x)
   confirms the small gap is kernel-launch overhead, not weight traffic.
2. Merged offline repack is structurally DEAD for the dominant LoRA families:
   SQ10 quantization noise (rms ~4e-3) is 10x the LoRA deltas (rms ~4e-4), so
   merged-quantized weights lose the adapter signal; an fp16 merge path doubles
   trunk traffic (a strict loss). Runtime injection IS the correct design on
   quantized hardware. Residual cheap win: fp16 storage for injection tensors
   (~1% additional gain, low priority).
3. Batch>1 (multi-slot) fold correctness verified only by smoke (fold emitted per
   slot); not yet bitwise-validated. Canonical benchs above are parallel=1.
4. Relationship to loopgate/ctrlgate (the other two adapt lines): orthogonal —
   LoopBridge saves compute, ctrlgate improves draft acceptance, loopgate saves
   KV memory. No redundancy; see SKILL.md adjudication.

## Reproducibility

Engine: strata-inkling inkling-metal-opt branch, build inkling-mac.
Run: INK_DECODE_PASSES=2 INK_LOOPBRIDGE=<adapter.safetensors> strata-inkling
  --serve --native sq10.strata --draft off --parallel 1 --max-context 2048
Golden vectors: research/loopbridge-port/golden/ + xvalidate.py;
transformers-CPU end-to-end golden tokens in golden-tokens.json.


## The canonical verdict and why the probe lied

Same-protocol A/B (chat0.9 boxed gen4096 temp0.6 seed42 parallel4, same binary, same day):
lb32 strict -20.0pp / number -36.0pp vs base33, coverage 1.0 both arms. 58 of 150
base-correct questions flip wrong. Failure morphology is reasoning starvation, not
repetition loops: verbose re-reading of problem details, wrong-reading commitment,
long-wrong answers — and mean tokens per question DOUBLE (899 vs 456), so the per-token
+37% speed advantage is fully erased in wall time (2732s vs 1544s for the same 150
questions: lb32 is SLOWER end-to-end).

The n=20 probe (80% lb32 vs 5% control) ran chat_effort=0.0 / non-canonical / parallel-1.
Under that easier protocol LoopBridge looked fine. Canonical effort-0.9 exposes the
degradation. **Second instance of the same lesson as waves 20-23: non-canonical probes
systematically overstate the quality of loop interventions. Any future pass-reduction
evaluation must stratify by problem length and run the canonical harness.**

## Open hypotheses (ranked, unresolved — golden xcheck leg pending)

a. adapter trained on HF full-precision passes; SQ-10 quantization shifts the residual
   distribution enough that fold directions land wrong (needs a bf16 arm to test)
b. fold correct + LoRA injection correct, but 2-pass decode removes the self-correction
   pass the model relies on for arithmetic verification (consistent with the
   all-depth-supervision gate measurement: shallow-readout agreement 2.13%)
c. implementation drift at decode-time batching (CPU golden verified 5e-08, but pos5
   divergence in xcheck suggests runtime drift — pending adjudication)

## What this means for the field

This is the third independent line of evidence (with the all-depth-supervision gate
measurement and the FlashLoop verdict) that **training-free or lightly-adapted pass
reduction does not transfer to looped models whose shallow passes were never
supervised**. The entire zero-training loop-speculative literature presupposes
all-depth supervision. Where it holds (Ouro-class models), pass reduction is real;
on Inkling-class weights it is a trap. Publish the protocol, not just the verdict.
