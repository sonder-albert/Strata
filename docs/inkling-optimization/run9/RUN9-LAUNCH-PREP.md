# run9 launch prep — evidence-calibrated (2026-12-03 09:30)

Status: READY-PENDING-VERDICTS. Launch gates: (1) dimuon-vs-adam verdict from the
run7/run8 eval packs (in evalorch queue after mmlu-base33, ETA hours), (2) this
config diff reviewed against the harness, (3) user balance awareness (tinker $10).

## What the math500-full evidence changed (cov 1.0, n=500, unbound base)

acc-by-genlen within EVERY level: <1500 tokens 95-100% correct, >=1500 tokens
15-33% correct. Failure at length is non-repetitive rambling (period coverage
0.158 vs 0.113 clean — loop detectors are blind to it). Long thinking past 1500
is not deliberation, it is the failure mode itself.

## run9 reward calibration delta vs run8

| knob | run8 value | run9 value | evidence |
|---|---|---|---|
| think_cap | 4096 | **1600** | p90 of correct gens ~1500; beyond 1500 acc 0.17 |
| overlong zone start | 3072 (0.75x4096) | **1500** (0.9375x1600) | band upper edge = evidence knee |
| underthink band | [400,1500] | [400,1500] unchanged | already correct-calibrated |
| sparse loop flag | -1.0 periodic | unchanged (secondary) | treats fold-loops only, not rambling |
| dense coverage | off arm1 | unchanged | wait arm1 signal |
| pass-count r_pass | not in run8 | -w1*(passes/max), w1=0.2 | run9_loop_rewards.py ready |

Resulting cost curve: two-sided tent peaking in [400,1500] — compression below
400 pays, expansion past 1500 pays. This is exactly what the acc-by-genlen curve
says the optimal policy shape is. Anti-collapse protection unchanged (correct-only
floor + underthink band floor at 400).

## think_cap=1600 consequences to verify in dry-run
1. **truncation budget**: rows whose thinking would exceed 1600 are scored
   think_cap_hit — the DAPO soft zone only covers [1500,1600], so most of the
   current-policy long tail (p90 1939) truncates HARD at first. First steps will
   show elevated cap_hit; the ACOER controller should adapt the budget within a
   few steps. This is intended pressure, not a bug — but do not panic-revert at
   step 2; judge at step 12 vs the run8 baseline curves.
2. **anchor/sentinel prompts** must themselves fit in the new budget or the
   sentinel trips spuriously: audit the longest anchor think length before launch.
3. **loop rows** (periodic repetition mix) are unaffected — loops are detected
   within 200-token windows, well below any cap.
4. ifeval evidence (mean gen 1501) says instruction-following rows need more
   tokens than math rows. run9 pool is gsm8k+loop mix; if ifeval-style rows are
   added later, per-category caps are the right extension, not a global raise.

## optimizer arm (pending eval verdict)
- dimuon wins => run9 single-arm dimuon + Scion comparison deferred to run10
- adam wins  => stay adam, test Sparrow (constrained-Muon, survey wave5) instead
- no confound: optimizer decision is LOCKED before run9 launches; run9 varies
  only reward calibration, one variable at a time

## launch mechanics (inherited from run8, proven)
- copy train_run8.py -> train_run9.py, thread run9_loop_rewards.loop_reward into
  the per-sample scoring alongside vendor/rewards.py terms (token-ID path —
  rollout already returns gen_ids for loop rows; verify for math rows too)
- screen -dmS per arm, never nohup; save cadence 4 steps, cap 28
- first-mile monitoring: cap_hit rate + think_tok mean trajectory per step —
  abort condition = think_tok mean collapses below 400 floor at ANY step
  (length-collapse hacking signature, run7 lesson)

## Post-launch data pipeline note (2026-12-03 11:05, wave53-informed)

run9 rollouts double as draft-training data — a free synergy the wave53 verdict
makes valuable: the true acceptance suspect is fineweb-vs-selfgenerated domain
mismatch, and run9 rollout trajectories ARE target self-generated text at exactly
the production distribution. When drafting P2 arrives, harvest run9 rollout
episodes (already logged per-step) instead of burning a separate collection pass.
Requirement: run9 rollout logging must retain full token ids per episode (it does —
the loop-reward path consumes think_ids; ensure the episode dump keeps the RAW
completion ids, not just lengths).
