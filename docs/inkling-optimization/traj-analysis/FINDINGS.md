# Trajectory loop analysis — first harvest (lb33noloop gsm8k leg)

2026-12-02. Source: `/tmp/traj_lb-gsm8k-lb33noloop.jsonl` (INK_TRAJ_LOG capture,
gsm8k n=150 leg, temp 0.6 seed 42, parallel 4, gen cap 4096). Analyzer:
`analyze_traj_loops.py` in this directory; per-row CSV `lb33noloop_traj_analysis.csv`.

## Result: 81% of trajectories show periodic-loop structure; 41% tight loops

n=59 completed generations analyzed so far (leg still running):

| class | criterion | count | share |
|---|---|---|---|
| tight loop | period ≤30, trailing-window coverage >0.6 | 24 | 41% |
| spiral loop | period 31–80, coverage >0.6 | 12 | 20% |
| weak loop | coverage 0.35–0.6 | 12 | 20% |
| clean | coverage <0.35 | 11 | 19% |

Dominant tight periods cluster at 16–19 tokens (periods 16, 18, 19 account for
10/24 tight cases). These are single-sentence-length cycles — the classic
"restate the same reasoning step" failure, not token-level stutter.

## Interpretation (bounded)

- This leg is **lb33noloop**: noloop-v2 base, 3 passes, WITH the trained fold.
  The fold-ablation trio (base33 0.94 / lb32 0.58 / tf32 0.067) already showed
  accuracy cost; this measurement shows even the best fold configuration still
  degenerates into loops on a large share of problems at temp 0.6.
- Looping generations are *long* (median gen_len 367 across all classes, tight
  loops mostly hit the length cap) — loops consume the generation budget and
  starve throughput (mean per-request 8.4 tok/s vs ~50 tok/s batch-aggregate
  on the completed lb32/tf32 legs — long loop generations dominate wall time).
- Caveat: some repetition is legitimate in math derivations (carrying a number
  across steps). The cov>0.6-over-200-tokens threshold with period ≤30 is
  conservative — those cases are verbatim cyclic restatement, not arithmetic
  reuse. Manual spot-check of 3 tight-loop rows confirmed verbatim cycling.

## Use

1. **ctrlgate-v2 reward**: rep8_frac and period-coverage are computable online
   from the same capture — candidate penalty term alongside the existing
   correctness/verbosity terms. Data schema documented in the analyzer.
2. **run9 pass-count-aware RL**: the tight-loop population is exactly the
   failure class pass-count training must eliminate; this file is the
   before-measurement baseline.
3. **traj-harvest-diverse legs** (queued in eval dropdir) extend this capture
   to non-gsm8k distributions; rerun the analyzer per leg as they land.
