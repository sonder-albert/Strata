# Inkling-2-Mini adaptation pipeline — state + ops runbook

Updated 2026-11-30 06:50. Standing order: arch mods+adaptation → prompt/trajectory
capture → infra/CB-server → draft alignment (LAST). Local = ai-infra only;
>20GB train → cloud (Kaggle now, rented platform pending); Muon everywhere.

## Current state (2026-11-30 06:30, wave28)

**wave28 verdicts (research/survey-wave28.md + verify-width-amortization.md)**:
- Citation chain corrected: LoopSpec=2609.17184 (SNU+KAIST), LoopSkim=2611.19896 (ZJU, 1.73x
  is RELATIVE to LoopSpec), Floodgates=2611.33896 (EPFL, LoRA-trained). No Apple+EPFL paper.
- MacPaw=2610.31479: cannot overturn our direction (no MoE/loop/merged-verify in matrix);
  spec decode battlefield is verify-kernel width amortization, NOT acceptance maximization.
- shallow-logits training-free DEATH is mechanistic: 85%+ agreement is an all-depth-supervision
  TRAINED property; Inkling fixed-3pass measures 1.9-2.4%. q27 probe demoted to terminal
  confirmation. Floodgates adapter route folds into dflash2 retrain line.
- VERIFY-WIDTH AMORTIZATION TERMINAL AUDIT: ink_moe_plan already implements ideal expert
  merging (impl/ideal ratio = 1.0). Width cost linearity root cause = routing entropy
  (M8 ~24 unique experts/visit ~3.2GB/step). 12ms/row marginal is 70%+ execution-side
  (expert phase only 28-40% DRAM bw). Action queue: C1 INK_MOE_FUSE A/B (q30 armed),
  C2-lite compile-time slot constants, C3 split-unit shutdown after counter diagnosis.

**GPU lane (chain as of 06:30)**: q16 MMLU n1500 RUNNING -> ARC-C; q15 NIAH fp8 done
11/12 (sole fail L512 D0.9, needs fp16 comparison); q15fix fp16 rerun armed; q18 IFEval ->
q19 prefill1-NIAH -> q20 wire-probe -> q21 MATH-500 canonical -> q22 LoopCD omega ->
q23/q24 gsm8k canonical -> q25 dspark live rerun -> q27 shallow-logits (terminal confirm) ->
q28 EE verdict -> q29 OPD-A smoke (draft-induced context collapse, pre-registered >30% gate)
-> q30 INK_MOE_FUSE A/B -> q31 canonical MC -> q32 trajectory collection (sharegpt/wildchat,
traj_collect.py in tree) -> q33 expert-traffic correlation measurement (XShare precondition).
Anti-vacuity: INK_LCD_W and INK_MOE_FUSE now emit one-shot witness lines; q22/q30 scripts
invalidate the leg if the witness is missing. NOTE: niah harness slot-key deadlock fixed (wave28b) — silence
without errors is a failure mode; long evals need progress heartbeats.

**Tinker Prime GRPO 30/30 DONE**; canonical compare DONE (deadlock fixed — nested semaphore
in rollout_one, 30 problems x 24 permits). Verdict data: gsm8k think 341→249 median (-27%),
strict 66.7→63.3%, number 96.7→96.7%; openr1 acc 70→60%, cap-hit 43→47% (worse). vs unbound
Prime reference (318→174, cap-hit 49.5→5.7%) step30 is far from production — Averroes owns
the continue-training verdict. prime-state-step30 checkpoint saved.

**Sub agents active (06:50)**: Confucius (A800 DFlash2 accept-len retest prep),
Averroes (Prime canonical verdict — compare data IN HAND: gsm8k think median 341→249,
strict 66.7→63.3%, openr1 acc 70→60% — leaning continue-training), Mencius (modelscope
FP-Solve, CLI token channel now working — user provided access token ms-f02…, paste-manual
superseded), Locke/Lagrange completed (nanoattention code review + wave29 survey, integrated).

**Manual user action pending**: NONE.

**ModelScope lane TERMINATED (06:50, Mencius evidence chain)**: cgroup 30GB RAM hard cap
vs 52.8GB bf16 source = physical dead end; even if loaded, 1.5GB GPU headroom for activations.
FP-Solve migrates to Confucius's A800 lane (bf16 native load, no NF4 — removes quantization
noise as a confound in the layerwise-vs-oneshot ablation). Handoff docs in
fpsolve/modelscope-run/{REPORT,CHANNEL}.md. Colab lane DEPRIORITIZED: tunnel dead, T4
dominated by A800/AI-Studio/Kaggle resources.

**Queue-chain audits (wave29c-e)**: INK_LCD_W/INK_MOE_FUSE witness lines added; gsm8k_eval/
moefuse_ab engine stderr teed to files; Dewey running full vacuity audit of pending q19-q34
scripts (report -> research/queue-vacuity-audit.md). Sparrow optimizer wired into loopgate/
engram cloud payloads for the next kaggle push cycle.

**PR state**: nvfp4 PR #7458 all checks SUCCESS, awaiting maintainer. PR #7492 cuda open.

**Kaggle**: ctrlgate still running. loopgate/engram/dsa-graft cancelled — weekly 30h quota
exhausted, watchdog auto-repushes at reset (push-error spam is expected, do not intervene).
dspark-distill v1 complete; watchdog leg4 fetches+sanity-evals automatically.

**ModelScope lane**: instance is V100-16G (not the advertised 24G; no bf16, NF4 tight).
4-6.5h hard kill per session; supervisor self-heals via checkpoint, re-paste needed on restart.




## Ops log 2026-11-30 12:10 (wave31 coordination)

**Chain order now**: q21 MATH-500 canonical RUNNING (since 11:23, engine healthy) ->
q22 loopcd omega -> q23/24 gsm8k canonical -> q25 dspark live rerun -> q27 shallow-logits
confirm -> q28 EE verdict -> q29 OPD-A smoke -> q30 INK_MOE_FUSE A/B -> q31 canonical MC ->
q32 sharegpt collect -> q33 expert trace (capture fixed wave29k) -> q34 wildchat collect ->
q35 humaneval canonical -> q36 IFEval repair -> q37 EMAK A/B (engine a922d3066 landed,
5-leg solo/merged split) -> q38 prefill-passes witness NIAH -> q40 pass-convergence probe
(THE loop-spec transfer gate; c9728db19) -> q39 run3 trajectory resume (--skip-done, 463/600).

**Landed since 11:15**:
- EMAK adaptive-k (a922d3066): INK_SPEC_EMAK=1, acceptance-EMA depth {2,3,5,7}, mock 49/49,
  witness+telemetry verified. Caveat: solo fused-tree path is fixed-length — EMAK leverage
  is merged/multi-slot; A/B legs split accordingly.
- pass-convergence probe facility (c9728db19): INK_QKV_TAP raw projection capture (pre-sconv,
  conservative lower bound) + INK_TOPK_DUMP per-visit expert ids + analyze with pre-registered
  verdicts (cos(p1,p2)>=0.90 RIPE / <0.70 NO-CONVERGENCE / middle=Floodgates-trained only).
  Zero new kernels, default path zero cost. GPU measurement armed as q40.
- fineweb 10BT shard 000 COMPLETE (1.86GB parquet verified, 1,048,581 rows) — engram mixture
  data leg ready for the next kaggle repush window.
- fp8kv compressed-domain audit: PASS (compressed bytes read direct from DRAM, dequant in
  registers/smem only, byte traffic halves) — research/fp8kv-implementation.md.
- wave31 survey integrated into personal skill: ELGO/ELPSD loop-aware GRPO (run4 candidate,
  relayed to Averroes), DLoop lossless drafting loop (orthogonal to EMAK), temp-scaling death
  clause precision (greedy-only), DuoMI expert Jaccard, GAAC Apple compressed-domain positive.
- trajectory collector: --skip-done/--timecap added; q20 ran 137/600 (7200s cap), q39 resumes.
- kaggle: weekly 30h quota wall hit ~09:00, ctrlgate+loopgate+engram+dsa-graft all
  cancelAcknowledged; watchdog repushes automatically when quota frees (rolling window).
- prime run3 (steps 60-90) nearly done: reward oscillating 0.4-0.62, cap_hit 0.21-0.44.

**q22 LoopCD verdict (13:05)**: TERMINAL-DEATH, see settled verdicts. Both legs
early-terminated by hand after cap-pinning confirmed — the kills corrupt per-leg
completeness but not the direction of evidence (medians at cap are completion-
independent). q23 gsm8k canonical now running with fixed harness (6a654a88a).
q21 math500 first-pass corrected: 127/142 finished = 89.4% (judge-fixed 92.1%
of 139), full-coverage rerun armed as q41.

**Sub-agent lanes**: Aristotle=A800 (normalSchedule free prep, parallel nvfp4->bf16 converter
written, kernel ws held); Averroes=prime verdict supervision; Dewey done (canonical-evidence.md
harvest + q38); Singer done (EMAK); Bohr done (passconv probe); Ptolemy done (wave31).

## Settled verdicts (do not reopen)
LoopCD TERMINAL-DEATH (q22, 2026-11-30): both omega 0.5 and 0.25 produce
generation-cap-pinned output (median ntok = gen cap exactly, EOS discipline broken)
at 4x the normal wall time. omega 0.5 measured acc 56.7% vs baseline 79.3% same
protocol — quality collapse not noise. omega 0.25 leg showed the same
cap-pinning + near-stall (1 row in 37min projected) before early termination.
Witness lines confirmed activation (not vacuous). Mechanism: hidden-space
extrapolation h'=h_R+w(h_R-h1) destroys the end-of-thinking basin Inkling relies
on — consistent with passcollapse forensics. LoopCD is dead for Inkling at ANY
strength as a serving-time method; only a training-time-integrated variant could
ever revisit this, not worth funding. LoomKV dead. LatentMoE conversion DEAD×2 (wave13h experiment +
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


## Cloud platform status (2026-11-30 19:15)
- Baidu AI Studio: PLATFORM-DEAD for PyTorch (kernel-level torch output
  substitution measured; torch 2.6 IS sm_70-compatible — platform policy).
  Instance stopped to conserve allowance. fp16 conversion artifacts lost
  (ephemeral disk). See aistudio/A800-PLAN.md PLATFORM-BLOCK.
- ModelScope free GPU (V100 24G, torch preinstalled in image): all read/exec
  endpoints headless-verified; start API un-reversible (15+ permutations 400).
  UNBLOCK = user clicks 启动 once in web console.
- Colab T4: VM dies every few hours by design; bootstrap_runtime.py rebuilds
  end-to-end; retry daemon on 8-min cadence running (screen colab-retry).
- Kaggle: weekly 30h quota wall, watchdog auto-retries every 15 min.
- Tinker: $10 credit unused; run4 decision waits on merged-prime canonical eval.

## Wave32 contract changes (2026-11-30 16:45)
- fp8-KV RECLASSIFIED LOSSY (Exact-on-Paper: 3.36% answer flips at unchanged
  accuracy). Acceptance gate = paired per-request flip-rate, not accuracy.
- termination-rate is now a MANDATORY acceptance metric for all compression
  work (termination-collapse confirmed in prune/quant literature).
- Draft-stage ranked candidates for the LAST phase: DMTP first-token
  anchoring (+17-24% e2e), CoPyro copy-in-mask (+2-5% accept, composes with
  INK_COPY_PROP).

## LoopCD sealed (2026-11-30 15:10, RCA complete)
Formulation audit: our INK_LCD_W IS the paper's LoopCD-Hidden verbatim
(nanoattention identical). Death is dose-response the paper itself predicts
(gen window 0.2-0.3; 0.5 = MC dose) compounded by Inkling's pass0 being a
non-trained exit (q27). linger/nanoattention quality claims confirmed
fabricated/misread. SEALED. Hazard noted: if INK_EE revives, lcd axpby must
skip EE-truncated h_R. Transferable lever: nanoattention fused dual-read /
merged-verify spec stack instead.

## Wave 32 harvest (2026-11-30 14:50, queue25-29 results)
- **LoopSkim DEAD** (q27, n=1200 positions x4 taps, endpoint sanity pass):
  mid-pass logits (visit 6/18/30) agree@final 1.25%, width2-chain 0.0% —
  no shallow-draft-via-intermediate-pass-logits scheme can work on Inkling.
- **Early-exit = dead code path** (q28): zero EE counters even at forced
  tau=0.5. Any EE measurement before engine wiring fix is vacuous.
- **OPD-B defunded** (q29, real-engine): induced-context pos1 acceptance
  drop 9.0% << preregistered 30% threshold across depths 1-3. Draft-induced
  context corruption is NOT the live-reversal cause. Reversal mystery narrows
  to measurement artifact or draft-distribution itself; q42 clean rerun will
  decide (first q25+q25prime execution was race-contaminated: two 25GiB
  weight sets resident, both legs wedged — invalid, requeued as q42 serial).
- Canonical harvest so far (fixed harness): GSM8K sq10 strict 67.3/number
  95.3 (=stock); hybrid x-base-trunk-unbound-exp strict 83.3/number 97.3
  (+16pp over stock — HF-release headline); unbound-v3-sq10 strict 85.3/
  number 98.0. MATH-500 sq10 finished-only 89.4-92.1% (q41 full n500 in
  queue; nokeep 92.6 uses math_verify lenient — not same scale).
- wave31 survey: ELGO/ELPSD loop-aware GRPO positive control (+1.88 avg);
  naive per-loop reward shaping DEAD in their ablation. DLoop confidence
  gating orthogonal to EMA-k. Temperature scaling dead only under greedy
  verify (alive for stochastic verify, ~zero cost).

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
