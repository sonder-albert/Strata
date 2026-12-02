# run9 design draft — loop-aware rewards + fold-training data (wave49 informed)

Status: DRAFT for adjudication after run8 harvest lands. Do not launch yet —
run8 arms finish first, dimuon-vs-adam verdict feeds lr choice.

## Three axes run9 must decide (in priority order)

### 1. Loop-aware reward — the unoccupied lane (wave49 confirmation)
No published work applies anti-overthinking RL to looped models with pass-count
rather than token-count penalties. Inkling-2-Mini's cost unit is PASSES not tokens:
a 200-token answer at 3-pass costs what a 600-token answer costs at 1-pass-equivalent.
run8 already logs loop_any / cap_hit; run9 adds:
  r_passcount = -w1 * (passes_used / passes_max)   # per-token or per-episode?
  keyed experiment: does explicit pass pressure collapse think_tok (bad, run7 lesson)
  or shift the model's own early-stopping (good)?
Gate: think_tok must stay in [1500, 3500] band AND gsm8k strict within 2pp of arm start.
Anti-hacking: correct-only floor (underthink reward only when correct) inherited from run8.

### 2. Length-control recipes (L1 vs Prime contradiction — resolve empirically)
  - Prime evidence (shipped, measured): all explicit length penalties OFF works best
    (think median 344→184 but via loop/brevity shaping, not length penalty)
  - L1 (arXiv 2503.04697): explicit token-budget penalty = precise control
  - AdaptThink (arXiv 2505.13417): learn WHEN to think long vs answer directly
  Resolution experiment (2 arms max, free-tier constraint):
    arm L1-control: token-budget penalty at 2048 think tokens, shaping per L1
    arm adaptthink-style: binary think/no-think decision reward on easy slice
  Same prompts/optimizer/seed otherwise. Decision metric: accuracy-at-fixed-budget
  curve, not raw accuracy.

### 3. Fold-training data collection (LoopBridge repair — the arch-fit payoff)
wave48/49 evidence: training-free fold collapses (5%); adapter fold works on
short/mid chains (91% at 400-800tok) but collapses on 800+ (16%).
run9 rollouts should double as fold-training data:
  - log per-pass hidden deltas for a sample of rollout episodes (positions > 400)
  - long-chain distribution specifically (the missing coverage in the adapter's training)
  - mix in Ouro-style randomized loop-count episodes (B1): train robustness across
    pass counts, not just the 3→2 fold point
This is user priority #1 (arch adaptation + trajectory collection) — the same
rollout infra serves both RL and fold-data collection with zero extra compute.

## Optimizer
run8 dimuon verdict feeds the base choice. If dimuon-lo/mid both beat adam-control:
run9 tests Scion (spectral-constrained, wave49 B2) vs dimuon on ONE arm pair.
If dimuon loses: stay adam, test Sparrow instead. Never test two optimizer
variables in the same arm count as the main reward experiment — confound.

## Constraints inherited
- free tier = max 2 concurrent training clients: design experiments in pairs
- checkpoint golden window steps 12-28, best-2 merge+pack disk discipline (run8 rule)
- every arm logs the full reward component breakdown (run8 format) — no exceptions

## Addendum 2026-12-02 23:15 — fold-trio verdict upgrades axis 3 to axis 1-adjacent

The gsm8k ablation trio landed tonight (SKILL.md, decisive):
base33 0.94 / lb32 (2-pass + trained fold) 0.58 / tf32 (2-pass naked) 0.067.
Pass-skip is catastrophic without adaptation; even trained fold only rescues half
the damage, and the failures are degeneration loops, not wrong reasoning.

Consequence for run9: **pass-count-aware RL is no longer just an efficiency play —
it is the ONLY remaining path to pass reduction, since every inference-time shortcut
is now dead** (naked skip 6.7%, fold-adapted 58%, LoopCD halving dead for fixed-pass,
Yoco untransferable). The r_passcount reward should be paired with fold-data collection
as one unified objective: the model must LEARN pass-2 termination, not be patched into it.

Wake verification (wave51, arXiv 2611.24576) is the one remaining inference-side
mechanism with a sound exactness story (verify at tau=0); probe design in progress.
If the probe fails, run9's pass-count training becomes the sole path and its priority
increases again. If it succeeds, run9 still matters: wake saves pass 1 of decode only,
while trained pass-2 termination saves the whole pass structure end-to-end.

## Addendum 2026-12-03 00:50 — fold quartet closed + traj census: sharpening pass 2/3

### New evidence since last addendum
1. **lb33noloop = 0.14 acc / 22.7 tok/s**: the tf32-trained fold transplanted to
   noloop-v2 is worse than the naked base — fold adaptation does not transfer across
   checkpoints even within the same family. Axis-3 (fold-data collection) scope shrinks:
   there is no cross-checkpoint fold asset to build toward; fold-training must target
   THE checkpoint being RL-trained, in the same run. This actually *simplifies* run9:
   fold-data collection and pass-count RL collapse into one objective on one checkpoint.
2. **Speed is doubly bankrupt for the skip family**: lb33noloop 22.7 tok/s vs base 40 —
   degeneration loops lengthen generations (median 413, p90 1959 tokens) until they
   eat the entire pass-skip saving. Any run9 success metric MUST be quality-at-speed:
   tok/s at fixed accuracy, never accuracy alone. A reward that reduces loops both
   raises accuracy AND throughput — they are the same objective here.
3. **Traj census baseline (n=150, canonical gsm8k)**: 41% tight loops (period 16-25
   tokens, verbatim sentence cycling), 23% spiral, only 22% clean. Analyzer +
   per-row CSV committed at docs/inkling-optimization/traj-analysis/. This is the
   quantitative before-measurement: run9's loop-rate reduction is measurable against
   it with the identical analyzer on eval-capture trajectories.

### Reward shaping update (loop-aware, concretized)
The census gives a computable online signal: trailing-window period-coverage on the
trailing 200 tokens. Candidate reward terms for the pass-count objective:
  r_loop  = -w2 * 1[tight-loop detected in episode tail]   (sparse, terminal)
  r_cover = -w3 * max(0, coverage_200 - 0.35)              (dense, shaped)
Anti-hacking constraints (run7/8 lessons): correct-only floor, think_tok band
[1500, 3500], EOS micro-reward retained. The dense variant risks length-collapse
hacking — start sparse-only in arm 1, add dense only if loop rate barely moves.

### Wake-probe interaction — RESOLVED 2026-12-03 04:00: band suspended indefinitely
The HF-transformers probe lane is dead: three hand-load attempts all failed on
non-obvious semantics, and the final bit-verified dequant (meanrel 0.0 vs golden)
still produced a broken forward — the residual fault is runtime execution
semantics (loop/KV/conv/gate), not weights. Native transformers cannot load the
pre-quantized nvfp4 checkpoint at all. The wake hypothesis is neither confirmed
nor refuted; the only remaining viable probe is engine-side surgery in the SQ10
production stack, which changes the cost structure from "free cloud experiment"
to "local engine work" and does not gate run9.
Consequence: **run9 pass-count training is unconditionally the sole remaining
pass-reduction path.** No further inference-side shortcut exists.
