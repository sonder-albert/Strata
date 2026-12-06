# Post-eval GPU chain runbook (2026-12-07)

Order (fully automatic once math500 finishes):
1. gapprof-d2premise (orchestrator, minutes)
2. orchestrator exits -> specexp chain: sampled_spec_ab (--repeats 2) -> spec_cost_table -> cp_ab_driver
3. loombench followup: loom_gather_microbench --run-full -> sq10-nvfp4 regen (if missing) + dense-SF4 speed A/B

Manual follow-ups after the chain lands (do NOT queue ahead — they depend on chain results):
- **beta sharpness calibration** (CE-rate 2612.04869): 10-20 representative prompts, only if
  sampled-spec A/B shows the sampled chain actually firing acceptance. Check INK_DSPARK_DRAFT_BETA=1.0
  vs calibrated values; do not assume T_draft == T_request is optimal.
- **mainstream bench suite**: fires automatically only if run15 verdict says "challenges release slot".
  The five new harnesses (ruler/gpqa/lcb/mtbench/bfcl) join the queue manually after that — their
  per-leg cap_min estimates are in each docstring; ifeval cap lesson applies (use measured x1.5).
- **nvfp4 PR**: needs the dense-SF4 speed A/B from chain tail + same-machine baseline table in
  the m1max report; the [Benchmark] report itself is now fully staged except live measurements.
- ruler data pregen running in screen `rulerpregen` (CPU-only, saves overnight-leg latency).
