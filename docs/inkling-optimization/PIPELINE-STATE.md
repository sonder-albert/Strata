# Inkling-2-Mini adaptation pipeline — state + ops runbook

Updated 2026-11-30 04:45. Standing order: arch mods+adaptation → prompt/trajectory
capture → infra/CB-server → draft alignment (LAST). Local = ai-infra only;
>20GB train → cloud (Kaggle now, rented platform pending); Muon everywhere.

## Current state (2026-11-30 04:45, wave27)

**dspark-distill v1: NOT PROMOTED (final)** — RCA complete (research/dspark-live-reversal-rca.md):
coverage 20.5% vs base 50.7%, offer rate 50.5% vs 90.1%, tok/s 23.7 vs 26.0. Root cause =
teacher-forced/off-policy training vs live self-chained + verify-repair states. offline
prefix_run demoted to sanity check forever. v2 on-policy redesign spec:
docs/inkling-optimization/dspark-v2-onpolicy-design.md (mixed self-rollout windows,
verify-repair injection, live-calibrated position weights, binding promotion gates).

**Cross-pass KV verdicts (final, probes fixed)**: cross-pass same-position K cosine ~0.008-0.019
(near-orthogonal) — GLM5.4-style KV SHARING is dead without training (it's a trained property);
pass-axis sv_top1 0.51-0.55 — LLA codec compression archived. Index-level reuse only
(global layers, adjacent passes, toleration distillation) — belongs to training design.

**wave27 survey integrated** (research/survey-wave27.md): LoopSkim shallow-logits probe ARMED
as queue26 (INK_TAPDUMP visits 5/23/41/48 x unembed, analyzer tools/shallow_logits_probe.py —
threshold: pass2 agree_with_final > 0.6 adopt, < 0.3 dead); LazyDP length-penalty recipe routed
to Tinker Prime replication; fp8 KV promotion now gated on safety regression suite (baseline
0.35 harmful-compliance, /tmp/safety_default.json); MacPaw counterevidence noted (spec decode
e2e gains on Apple Silicon are architecture-dependent).

**GPU lane**: q14 EE sweep running (single-instance gen768, ~20min/leg) → q15 NIAH → q16
MMLU+ARC-C → q18 IFEval → q19 prefill1-NIAH → q20 wire-probe → q21 MATH-500 canonical →
q22 LoopCD omega → q23 gsm8k canonical sq10 → q24 canonical hybrid+unbound →
q25 dspark live rerun (Poincare version, coverage+offer+verrow4) → q26 shallow-logits probe.
llama Prime gsm8k harvested: 75.2% (gguf harness, non-canonical reference).

**Sub agents active**: Confucius (A800 main line + V150S Iluvatar torch probe, timeboxed 1h),
Averroes (Tinker Prime replication, LazyDP reward), Mencius (modelscope CLI — BLOCKED on user's
MODELSCOPE_API_TOKEN), Avicenna (skill modules: shallow-logits/on-policy-tap/serving-exactness/
length-penalty). Closed: Noether/Cicero/Helmholtz/Poincare/Pauli (deliverables in research/,
attn-res-sm80-port/, survey-wave27.md).

**PR state**: nvfp4 PR #7458 all checks SUCCESS, awaiting maintainer review. CI-failure emails
in user inbox are stale SHAs — resolved. PR #7492 (cuda hostobjs) open.

**ModelScope lane (new)**: user has free 24GB instance (36h total, 4h per-session auto-stop).
Mencius built msclient.py + kernel_ms.py + CHANNEL.md in ~/dageno-modelbench/fpsolve/modelscope-run/;
/mnt/workspace is the ONLY persistent dir; kernel FPSOLVE_WORK must point there.
BLOCKED: needs user's modelscope access token (个人中心-访问令牌).

**Kaggle — 30h weekly quota EXHAUSTED (2026-11-29 23:50)**: loopgate kernel
cancelled mid-training (conversion done, training lost); ctrlgate still running
under same quota; engram/dsa-graft pushes rejected. Frozen until weekly reset —
watchdog kaggle legs will keep failing, do not intervene. **AI Studio is now the
only training platform**: plan in aistudio/A800-PLAN.md; hf-orig download +
auto bf16 conversion chained on free CPU box; venv-py311 ready; V150S is
Iluvatar (no CUDA for torch — useless, don't touch). gate-0 YELLOW: sglang main
natively supports loop arch incl variable passes; attn_res sm90 kernel needs
sm80 port (gate 0.5, Helmholtz porting). Official varloop research model
TML-d24-varloop-research exists — variable-pass experiments should use it as base.

**Colab**:全站 GPU 容量危机 (since 11-17, official acknowledgment); gpuacq
daemon (screen `gpuacq`) hunting T4, auto-bootstraps on acquisition —
check ~/dageno-modelbench/colab/gpu_acquire.done.

**Upstream PRs open (7)**: #7215 KV-page-width, #7225 hold-budget, #7233
shared-prefix, #7246 batch-EOS, #7247 DFlash2-MLX, #7458 NVFP4-SF4,
#7492 cuda-build-hostobjs. Pending: safetensors-widen (needs queue8
raw_repro_fixed evidence).

## Settled verdicts (do not reopen)
LoopCD shelved. LoomKV dead. LatentMoE conversion DEAD×2 (wave13h experiment +
wave23 weight-rank: flat spectra r90 47-65%, orthogonal expert subspaces —
redirect to dedup/merge; output-side final verdict pending GPU). megakernel dead.
SWA→DSA negative. unbound pack innocent. fp8 KV ADOPTED. fp16 fixed (68.7%).
HumanEval 57.3%. dspark distill verified (prefix_run 1.088). LoopSpec zero-training
early-exit DEAD (wave22). FlashLoop token-skip DEAD (wave23: diffuse+unstable Δh).
Draft temperature calibration DEAD (wave23: greedy verify is argmax-invariant —
only HSM/HSGD/NarrowSpec training moves acceptance). NVFP4 safetensors direct-load
dead-end confirmed (raw_repro still garbled post-fp16-fix; PR #7458 kernel path
is the only route). passcollapse mechanism pinned (passes2 = never-terminate
metacommentary / instant structural collapse). Muon true advantage 1.03× not 1.5×
(tuning gap; baselines must be tuned). NVFP4-PTQ: scale selection ≫ rotation.

## Wave 26 route corrections (2026-11-30 02:10, survey wave6 + protocol audit)
- CED/YOCO prefill compression = TRAIN-TIME-ONLY, zero-training grafting is
  structurally impossible (same error class as pass-reduction). Moved to far
  retrain tier with engram/MoR. Near-term prefill levers: RAMP (training-free)
  + chunked prefill only.
- Late Entry + Wake = first decode adaptation AFTER FP-Solve/variable-pass:
  two-stage SFT (H100 single-card scale), greedy-exact lossless 5.2-8.4x.
- Sparrow = true Muon drop-in (~30 lines from pseudocode; repo has NO LICENSE —
  reimplement). Use in engram/loop-control training.
- Community protocol: nokeep stock is the only public academic baseline.
  Canonical harness landed (--chat EFFORT + --boxed dual scoring, vendored
  Apache-2.0 mathcheck). queue21 MATH-500 + queue23/24 GSM8K canonical armed.
  gen768-era numbers are INTERNAL-ONLY (51-73% rows hit cap).
- Unbound bisect verdict: RL capability in experts (90.7 vs 60.7 vs 79.3 base);
  production candidate = x-base-trunk-unbound-exp hybrid pending canonical check.
- LoopCD community quality claims debunked (not in either repo); queue22 A/B
  is the first rigorous measurement on a low-bit checkpoint.

## Key wave-14..18 inputs
- GLM-5.4 = industrial loop flagship: per-pass gate is loopgate/ctrlgate's
  750B control group; damp-gate form x_r = x_{r-1} + β(h−x); ARLoop 2611.05234
  validates windowed attn-res + fixed passes; KV-not-growing-with-loops =
  industry consensus (5 independent sources).
- Prime/GRPO recipe: explicit loop penalty OFF; group contrast does the work;
  Tinker REJECTED by user → platform migration plan in
  research/prime-replication-platform-plan.md (route A: NeMo RL LoRA on
  rented A100; route B: handwritten GRPO; DPO fallback).
- FP-Solve: oneshot mode is the only feasible tier on T4 and is legitimate;
  layerwise-vs-oneshot is a paper-unreported ablation our kernel measures.
- Engram: 31.6GB/layer CONFIRMED byte-exact (16 tables × 96dim/head);
  mixture 60/30/10 fineweb/openr1/openmathinstruct staged in payload.

## Infra assets landed today
PassComposer cut1+cut3 (mock 39/39, 12-scenario byte-identical).
GRPO logprobs (f7cee8d22, mock 44/44): GEN logprobs=1 → 4-field T rows.
openai_adapter.py (lm-eval path). niah_eval.py. dspark_speedab.py (queue11
vacuous ref fixed). crosspass_kv_probes.py + queue13. gate_behavior_probe.py
(staged in kaggle payload, GLM division-of-labor measurement).
bench-coverage-plan.md. De-branded (independent OSS since today).

## Ops rules (unchanged iron rules)
No weight-loading process concurrency. screen -dmS for long tasks. No rm -f
(rename .invalid). zsh -n before queueing; `$PY /dev/stdin` never `$PY -`.
STRATA_METAL_KEEPALIVE_MS=0 for evals. Greedy byte-identical across paths.
A gate that can't fail isn't a gate. push: git -c http.proxy=http://127.0.0.1:7897 push.
Hub doc: this SKILL.md; personal skill: ~/.codex/skills/loop-model-inference-optimization/.
