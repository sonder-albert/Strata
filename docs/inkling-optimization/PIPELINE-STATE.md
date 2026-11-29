# Inkling-2-Mini adaptation pipeline — state + ops runbook

Updated 2026-11-30 00:30. Standing order: arch mods+adaptation → prompt/trajectory
capture → infra/CB-server → draft alignment (LAST). Local = ai-infra only;
>20GB train → cloud (Kaggle now, rented platform pending); Muon everywhere.

## Current state (this hour)

**GPU lane (M1 Max, post-reboot healthy)**: traj run2 DONE (125/200, cap 68%
salvaged) → traj run3 pilot RUNNING (logprobs QA, screen traj-run3) →
queue8fix (raw_repro/nvfp4 verdict + passcollapse + passes3-control +
passes2-fixed + passes1-conditional) → queue9 MATH-500 → queue10 unbound
bisect → queue11 dspark promotion A/B → queue12 llama Prime →
queue13 cross-pass KV 3-probe + VERROW near-tie → queue14 safety+fp8+EE →
queue15 NIAH fp16/fp8 → queue16 MMLU(n1500)+ARC-C(full) →
queue18 IFEval(full 541) → queue19 prefill1-NIAH deployment gate.
queue17 killed (shelved LoopCD dup). queue8 original legs were silently
skipped due to mid-run script edit (zsh byte-offset) — NEVER edit a running
queue script in place; kill+requeue or insert a new chained script instead.
Duplicate queue13 watcher + queue17 zombie cleaned 00:25.

**Kaggle (2 slots full)**: loopgate + ctrlgate running. Watchdog leg2 push
order: loopgate → ctrlgate → dsa-graft → latentmoe. fpsolve-repl has its own
watcher (fpsolve-push screen). engram re-push = watchdog leg5. NOTE: dsa-graft
is capability-motivated only (wave8 speed verdict NEGATIVE at 4K ctx) — NIAH
(queue15) is its deployment evidence; if Kaggle GPU hours tighten, drop
dsa-graft from the leg2 sequence before latentmoe.

**Colab**:全站 GPU 容量危机 (since 11-17, official acknowledgment); gpuacq
daemon (screen `gpuacq`) hunting T4, auto-bootstraps on acquisition —
check ~/dageno-modelbench/colab/gpu_acquire.done.

**Upstream PRs open (7)**: #7215 KV-page-width, #7225 hold-budget, #7233
shared-prefix, #7246 batch-EOS, #7247 DFlash2-MLX, #7458 NVFP4-SF4,
#7492 cuda-build-hostobjs. Pending: safetensors-widen (needs queue8
raw_repro_fixed evidence).

## Settled verdicts (do not reopen)
LoopCD shelved. LoomKV dead. LatentMoE conversion dead (train-only).
megakernel dead (slower+divergent). SWA→DSA negative. unbound pack innocent.
fp8 KV ADOPTED (65.3% vs 68.7% noise; memory halves). fp16 regression
root-caused+fixed (fp8-commit pointer arithmetic; fp16 control 68.7% confirms).
HumanEval 57.3% post-fix. dspark distill verified (prefix_run 0.77→1.088).
Variable-pass collapse directionally real, numbers pending passes*_fixed retest.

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
