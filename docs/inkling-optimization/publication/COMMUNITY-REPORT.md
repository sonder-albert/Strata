# Inkling-2-Mini on Apple Silicon: what actually works — an evidence-first optimization report

**Status: DRAFT v0.3 — sections marked [PENDING] fill from the canonical bench chains
completing 2026-12-02/03. Every number quoted here is reproduced by artifacts in the
strata fork (branch inkling-metal-opt, docs/inkling-optimization/).**

Community targets: r/LocalLLaMA + Hugging Face model cards + upstream strata PRs.
Audience: anyone running looped/recurrent-depth models on unified-memory hardware.

## TL;DR (verified results only)

1. **CtrlGate: 1.7MB, 442k params, zero inference cost — +4.0pp GSM8K strict and
   +23.8pp speculative-draft acceptance** on quantized Inkling-2-Mini (SQ-10, Metal).
   The first training-based adaptation with a canonical positive verdict on this model.
2. **Decode-pass reduction is a trap on non-all-depth-supervised looped models.**
   LoopBridge (the strongest published adapter, correctly ported, bitwise-verified
   implementation) loses -20pp strict / -36pp number under canonical evaluation,
   while non-canonical probes of the same setup showed 80% accuracy. Protocol determines
   the verdict; we publish both.
3. **The entire training-free loop-speculative literature presupposes all-depth
   supervision** — Inkling's shallow-readout agreement with its final pass is 2.13%
   (measured, n=1267). Every zero-training method in this family is inapplicable by
   construction. The trained-drafter lane (DFlash2/Floodgates-style) is the only exit.
4. **fp8 KV cache on Metal: quality-neutral within noise (fp8 acc 65.3% vs fp16 control
   68.7% at n=150) with half the KV footprint** — doubling the continuous-batching ceiling.
   NOTE: upstream strata shipped a more complete implementation independently (UmiAoi's PR,
   merged 11-30); our M1 Max/SQ-10 measurements stand as independent non-M5 validation.

## 1. The model and the hardware constraint

Inkling-2-Mini: 24-layer looped MoE (48 invocations/token, 3 passes), 128 experts,
NVFP4/MXFP8 native quantization, ~25.5B params in experts alone. On Apple Silicon the
deployment of record is SQ-10 (9.75GB .strata pack): attention Q8_ROW, experts carried
in their native NVFP4/MXFP8 bitstreams. Decode is 75-80% DRAM-bandwidth-bound on M1 Max
(400GB/s theoretical, ~150GB/s achieved in microbenchmarks) — every optimization is
ultimately a bytes-per-token argument.

## 2. CtrlGate — the positive result

[mechanism + evidence table — see ctrlgate-v1/README.md; mmlu canonical PENDING leg0]

Training protocol: 2-rollout last-KV. Rollout A builds pass-2/3 KV; rollout B reuses it
while the gate biases learn to make the final pass commit to what earlier passes
computed. The trained bias does exactly that behaviorally: on problems it fixes,
deliberation length halves (mean ntok 1865 → 951) and answers arrive properly boxed.

Honest scope: number accuracy unchanged (94.0% = 94.0%) — this is a commitment/format
reliability gain plus a large draft-acceptance gain, not new reasoning capability.

## 3. LoopBridge — the negative result worth publishing

[full writeup in research/loopbridge-port/WRITEUP-DRAFT.md — auto-filled when legs 5/6 land]

Key methodology finding: n=20/chat0.0/parallel-1 probes showed lb32 at 80% vs 5% control.
The canonical n=150/chat0.9/parallel-4 A/B shows 45.3% vs 65.3% strict — the opposite
verdict. Failure morphology: not repetition loops (8/58 flips) but reasoning starvation
(42/58 long-wrong, verbose re-reading, wrong-reading commitment). Short problems don't
need the third pass; long-tail problems expose its absence. Any future pass-reduction
evaluation must stratify by problem length.

## 4. The measurement infrastructure (reusable)

- canonical eval harnesses: gsm8k/mmlu/math500/ifeval through the serve protocol,
  parallel slots, strict+number dual scoring, coverage guards (rows that never ran
  are not_run, never wrong)
- loopstress: 24-prompt hard-reasoning stress suite, full-text capture, span32x3/gram30x20
  word-level detectors (same definitions as the training-time reward)
- INK_KV_DUMP + kv_entropy.py: FP16 KV high-byte entropy — LoomKV-style lossless
  compression measured DEAD on FP16 KV (top-7 coverage 29%, est. ratio 1.04×);
  fp8 KV is the correct capacity answer
- pass-convergence probe: per-pass Q/K/V cosine + shallow-readout agreement —
  the gate measurement for the entire loop-spec family

## 5. New since the draft (2026-12-04)

- **IFEval canonical is in: sq10 base strict 26.2% / inst 41.1% (n=541 full)** — and the
  unbound RL checkpoint scores WORSE (0.18) despite better gsm8k/mmlu. Base selection is a
  two-poison problem: unbound wins capability benches, base wins instruction termination.
  Our run11 constraint-rumination repair targets exactly this gap.
- LoopBridge canonical verdict FINAL: quality FAIL (−20pp strict / −36pp number) with a
  bitwise-verified correct implementation — full writeup in loopbridge-port/WRITEUP-DRAFT.md.
- GRPO rollout logprobs upstreamed: Niko1221/Strata PR #7750 (draft) — the serve-protocol
  feature our six Tinker RL rounds ran on.
- Wave-7 paper verdicts (Floodgates/TALA/MoLT): the community's KV/depth-redundancy firepower
  targets R≥4 deep-loop models; Inkling R=2's leverage axis is tokens-per-weight-read.
  Floodgates-style mask-row drafting belongs inside merged-verify forwards, not standalone
  training. Full analysis in research/wave7-floodgates-tala-molt.md.

## 6. What we're still measuring [PENDING]

- ctrlgate × mmlu canonical + ctrlgate-v2 (A800-trained) acceptance legs
- run10 format-discipline acceptance → run11 constraint-rumination launch
- effort-sweep ifeval (training-free effort 0.3/0.5/0.7 — recalibrates run11 expectations)
- bf16cap Kaggle kernel (draft-attribution fork point, fires at 12-05 quota reset)

## Artifacts

- ctrlgate-v1: adapter + model card + raw evidence JSONs (HF release pending)
- engine fork: github.com/sonder-albert/Strata branch inkling-metal-opt
- nvfp4 dense-SF4 Metal kernels: upstream PR Niko1221/Strata#7458 (open, CI green)

## 6. IFEval strict collapse is a termination pathology, not weak instruction following (2026-12-04)

Re-graded generations (n=79 recovered, official google checker): **34% never reach the
answer channel** — the thinking channel degenerates into constraint-rumination loops
("Need no commas in X etc." 10-gram ×19) or knowledge-rumination loops, hitting the
generation cap with zero answer produced. Rows that DO reach the answer pass individual
instructions at 67-100% (no_comma 5/5, json_format 5/5, lowercase 5/5). The model knows
HOW to follow constraints; it fails to STOP PLANNING and start writing. Notably the
community "unbound" RL checkpoint (anti-overthinking) scores the same 0.18 strict —
rewarding brevity does not fix this, because the failure is a plan-execute transition,
not verbosity. Our replication of the root cause in the training distribution: the
public RL recipes train on 100% mathematics — constraint-following tasks with machine-
checkable termination simply do not exist in the training mixture. Fix direction
(in progress, run11): programmatically-synthesized constraint tasks with the official
checker inverted as the reward function (no judge, no labels), plus repetition and
truncation penalties. Pre-registered gates in the fork docs.
