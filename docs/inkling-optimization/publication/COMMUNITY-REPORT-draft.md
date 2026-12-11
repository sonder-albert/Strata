# Optimizing a Looped MoE on Apple Silicon: A Measured-Evidence Report

**DRAFT v0.1 — numbers filled as canonical bench legs land. Intended for publication
as a HF blog/community post alongside the hybrid checkpoint release.**

Inkling-2-Mini is a 30B-total / 3.8B-active looped Mixture-of-Experts model:
24 physical trunk layers applied across 3 loop passes, 128 routed experts per layer,
swa-1024 + global attention, and a native parallel drafter (DSpark/DFlash2). Running
it well on a single Apple Silicon laptop is a distinct engineering regime from both
datacenter serving and dense-model local inference. This report collects what we
measured — including the dead ends, because several popular community claims did
not survive contact with canonical evaluation.

All numbers are greedy-decoded, measured end-to-end on an M1 Max (64GB) with the
strata engine, SQ10 weight packing (10.x GB total footprint), and the canonical
bench protocol (official chat template at effort 0.9, think-then-answer,
generation budget 4096, strict + number dual scoring). Where a number comes from
a different protocol it is labeled as such.

## 1. Where the time goes: dispatch anatomy, not FLOPs

A single M=1 decode step issues **1,412 kernel dispatches and 838 barriers** on
Metal. Dependency bubbles — not weight streaming — account for 8-13 ms of the
~28 ms step even though the model is 75-80% DRAM-bound in the asymptotic sense.
The practical consequence: for this architecture on this hardware, **dispatch-count
reduction is a first-order optimization axis**, ahead of both exotic quantization
and fused-attention trickery. We landed bit-exact batched attention-projection
fusion (-200 dispatches per verify step, 0-mismatch across 516,584 outputs) and
the QKVR mega-fusion: one dispatch per visit replacing the sconv-K + sconv-V +
qr_clip + kv_store chain (-144 dispatches / -96 barriers per 48-visit decode
step), kernel-level bitwise-verified 11/11 synthetic cases and behind an
opt-in env gate pending end-to-end byte-identity.

The wider lesson: ExactLoop (2611.05150) measured the same thing independently —
~5,689 small kernels per token in a naive loop implementation, with fusion only
paying when it is bitwise-exact (approximate fusion was neither faster nor
accurate in their hands either).

## 2. Canonical capability sweep (the protocol most quantized-model posts skip)

A full mainstream bench round on the RL-trained artifact (run10-format-step16,
SQ10 repack), every leg coverage 1.0, same protocol throughout (chat effort 0.9,
gen4096, temp 0.6, seed 42):

| benchmark | score | note |
|---|---|---|
| MMLU (n500) | **0.868** | strict+number dual scoring |
| MATH-500 | **0.944** | L5 85.8% |
| HumanEval | **0.866** | |
| BFCL v3 (n600) | **0.7917** | simple_python + multiple only |
| GPQA Diamond | 0.497 | honest — this is where the model is weak |
| LiveCodeBench | 0.24 | honest — long-form code generation is the weak axis |
| RULER-4K | 87.39 | n1300, the leg cost 6.6h wall — long-context eval on a 31 tok/s engine is expensive |
| MT-Bench | completed | |

Two honest readings: (a) the RL-repaired artifact is genuinely strong on
math/knowledge short-form — MATH-500 94.4% on a SQ10 pack running at ~31 tok/s
on one laptop is the point of this whole project; (b) GPQA 0.497 and LCB 0.24
say the capability ceiling is real and no amount of termination repair changes it —
that is a training-science problem, not a serving problem.

## 3. Decode-pass economics, measured (the number that redirected the roadmap)

Loop passes look like free depth, so the obvious inference optimization is to run
fewer of them at decode time. We measured the actual cost gradient (fixed protocol,
same prompts, passes forced 1/2/3):

| passes | ms/token |
|---|---|
| 1 | 101.55 |
| 2 | 111.71 |
| 3 | 120.4 |

Cutting two-thirds of the loop computation saves **15.7%** of decode time, not 67%.
The per-token cost is dominated by pass-invariant weight streaming — every pass
re-reads the same expert weights from DRAM, so the compute you skip was never the
expensive part. Decode-time pass reduction is dead as a speed lever on this
hardware/model combination (the quality cost is separately fatal: pass-1 logits
agree with pass-3 at chance level, 1.25%).

The inversion is the useful part: **prefill is the only remaining pass-economics
battleground**, because prefill cost is TTFT one-for-one. Pass-skip during prefill
(with endpoint always at full depth) is where the architecture adaptation effort
now points, with a replay-distance pre-screen (LoopDuet Appendix G protocol)
measuring the representational gap before any training money is spent.

## 4. Quantization: the cost shows up in termination, not accuracy

SQ10 quantization preserves benchmark accuracy remarkably well — GSM8K strict
67.3% vs stock 67.1% — but the failure mode moved somewhere most benchmark
suites don't look: **stop discipline**. On MMLU (n500, canonical protocol) the
quantized model fails to emit its answer marker and rambles to the generation
cap on **32.8% of questions**, concentrated in long-reasoning domains
(professional_law 73%, medicine, physics), while ARC-C — short factual reasoning —
shows only 6.1%. Conditional on actually terminating, accuracy is 86-88%,
competitive with the unquantized reference.

Implication for anyone evaluating quantized reasoning models: report
**termination rate** (cap-hit + parse-failure) alongside accuracy. Accuracy-only
comparisons systematically flatter the quantized artifact, and the community
literature (wave32 survey) confirms this failure family across pruned/quantized
MoEs generally.

Two independent repair directions are converging on this failure: (a) RL with
explicit length shaping (DAPO soft-overlong band + zero-variance prompt
filtering) — our run4 training curves converged cap-hit from ~40% into the
0.07-0.21 oscillation band with batch accuracy 0.77 at step 130, canonical
held-out verdict pending; (b) targeted attention-plane surgery (raspy135's
noloop: rank-8 LoRA merged into only the 120 BF16 attention matrices,
|ΔW|/|W| ≈ 0.5%, everything else byte-identical — we verified this claim
byte-for-byte across all 1,244 tensors). The two tensor sets are disjoint
(attention matrices vs expert/controller matrices), so the treatments should
stack. Both verdicts are pre-registered in our evidence file — results land
in the final version of this report.

## 5. Speculative decoding on looped models: what actually pays

- Fixed-depth drafting loses on prose (25.78 → 22.90 tok/s regression at k=7)
  because verify cost scales steeply (~8-10 ms per marginal row) while acceptance
  collapses on unpredictable content. **Per-slot acceptance-EMA adaptive depth
  (EMAK)** removes the regression entirely (26.15 prose / 28.61 code) — the first
  positive adaptive-verify measurement on Apple Silicon, replicating Bergach's
  independent result (2611.29092).
- Copy proposals (repetition-aware) are real but small in honest traffic:
  26% of requests carry ≥1 live proposal, covering 0.9% of decode steps, 44%
  on repetitive sequences. Worth having, not worth architecting around.
- The drafter itself is the deep problem: offline acceptance gains do not survive
  contact with live serving when the draft distribution is off-policy (our
  distill experiment measured +41% offline acceptance and a *halved* live
  acceptance). On-policy draft training (DMTP-style, or Floodgates-style shallow-loop
  drafting for looped models) is the evidence-backed direction; anything short of
  on-policy is measurement theater.

## 6. Dead ends worth not repeating

- **LoopCD** (contrastive decoding between loop passes): the method's own paper
  predicts the failure — generation strengths must stay in a narrow 0.2-0.3
  window, and Inkling's first pass is not a trained prediction exit (intermediate-pass
  logits agree with final at 1.25%, chance level). The widely-cited community
  numbers turned out to be tok/s figures misread as accuracy; the most-cited
  integration repository contains no LoopCD code at all. Full RCA available.
- **LoopSkim** (skipping passes): same root cause — the passes are not refinements
  of one computation. Loop-Count Schedule research (2611.29704) supplies the
  mechanism: fixed-R training makes every pass a full layer, not a polish step.
- **Persistent megakernels on Metal**: grid-wide barriers cost more (78 µs penalty)
  than they save (15 µs); cross-threadgroup spin-waiting is also how you wedge
  an Apple GPU for a day. Dispatch fusion yes, persistent grids no.
- **Fused MoE megakernel, current form**: 65/65 logits-hash mismatches and 2.2×
  slower. Numerics inside fused expert tile reduction are not yet bit-preserving.

## 7. Training-side: what RL can and cannot fix

We ran four GRPO iterations on the Tinker free tier (expert-only LoRA rank 32,
144/144 expert tensors trainable, Muon-unified preference not expressible on the
platform — hosted Adam instead). The failure family being treated is the same one
quantization exposes: **overlong thinking that rams the generation cap** (cap-hit),
which is structurally invisible to naive RL because a cap-hit rollout is always
incorrect and therefore indistinguishable from a wrong answer.

Key measured lessons:

- **Zero-variance prompt groups are silent compute sinks.** Across 90 steps,
  922/3798 pool problems (24%) never produced a GRPO contrast signal — either
  every rollout was correct (too easy) or every rollout hit the cap (too hard for
  the current policy). Filtering them roughly doubles effective signal coverage
  per unit sample cost, because cap-hit rollouts are the most expensive ones.
- **DAPO soft-overlong punishment gives the stop-discipline signal a gradient.**
  A linear penalty ramp in the 512 tokens before the thinking cap, applied to
  correct and incorrect rollouts alike, separates "finished early" from "hit cap"
  inside mixed groups. run4 (run3 recipe + DAPO band + zero-variance filtering)
  converged cap-hit from ~40% baseline into the 0.07–0.21 oscillation band with
  batch accuracy rising to 0.77 by step 130. The canonical held-out verdict is
  pending (see reproduction note) — treat these as training-curve numbers, not
  benchmark claims.
- **LazyDP right-gate blindness is real**: any reward scheme that scores only
  correctness cannot see cap-hit rollouts at all, because they are always wrong.
  Length shaping must be explicit, not emergent.
- **Expert-only LoRA is sufficient** for behavioral shaping on this architecture:
  no attention or trunk weights needed to move cap-hit and accuracy materially.
  This aligns with the community anti-loop result (raspy135), which edited only
  the 120 BF16 attention matrices with |ΔW|/|W| ≈ 0.5% — small targeted parameter
  deltas dominate full fine-tunes for termination behavior.

## 8. Open questions

- **DSA-style sparse attention** in place of the 1024-token sliding window: frees
  both attention cost and kernel-fusion headroom, but the portability evidence on
  looped MoE is thin.
- **YOCO-style prefill restructure** (deepseek-v4.1-flash direction): throughput
  gain plausible, no measurement yet on this architecture.
- **Engram grafts** for capability: cold-start weights exist, adaptation training
  is queued on cloud lanes; per-layer table size is ~31.6GB fp16 so the serving
  integration is non-trivial.
- **Vocabulary shortlist**: the unembed stream is the second-largest byte flow
  (~358 MB/token-step at vocab 200k). Measured on 572k real generated tokens,
  a 24k shortlist covers 99.68% of traffic — a potential ~310 MB/step DRAM
  saving, larger than the entire quantized trunk. It is deliberately lossy
  (tail tokens become ungeneratable), so it must pass the distribution-drift
  gate before adoption.
- **Termination-collapse training repair** should target long-reasoning domains
  (law/medicine/physics), not global length penalties — the canonical noparse
  distribution is strongly domain-skewed (see §2), so a global penalty trades away
  short-domain quality for long-domain compliance.

---

*Reproduction: all harnesses, queue scripts, and measured raw json are in the
optimization hub at github.com/sonder-albert/Strata (docs/inkling-optimization).
Exactness tiers: E0 bit-exact / E1 output-equivalent / E2 deliberate quality change;
speed evidence T0 end-to-end only.*
