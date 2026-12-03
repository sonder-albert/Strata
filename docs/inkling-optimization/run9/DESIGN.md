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

## Addendum 2026-12-03 08:55 — math500-full canonical verdict + think-band RECALIBRATION

### The measurement (coverage 1.0, the first full canonical math500 on unbound base)
- acc **0.78** (390/500), 39.3 tok/s, 2.87h wall, gen-cap hits **0.0%** (max ntok 2006 —
  math500 at effort 0.9 never approaches 4096; the ifeval 15% cap-hit rate is an
  instruction-following-specific pathology, not a base trait)
- by_level: L1 41/43 (0.95), L2 84/90 (0.93), L3 91/105 (0.87), L4 96/128 (0.75), L5 78/134 (0.58)
- gen-token distribution: p10=156 p50=516 p90=1939 mean=814

### The decisive correlation — long thinking is the FAILURE MODE, not the price of accuracy
acc by genlen bucket: **[0,500): 0.99 (n=239) | [500,1500): 0.94 (n=141) | [1500,3000): 0.17 (n=120)**
correct mean gen 536 tok vs wrong mean 1799 tok. Nothing above 1500 tokens is careful
deliberation: at 94% accuracy in the 500-1500 band the model has already extracted
everything thinking buys; every token past ~1500 belongs to degeneration, not reasoning.
This is causal-looking enough to act on: a policy that terminates thought at 1500 tokens
loses at most ~3pp of the long-tail correct answers while deleting the 17%-accuracy swamp.

### Consequence: the [1500, 3500] think_tok anti-collapse band was miscalibrated
That band was eyeballed from the gsm8k traj census before per-length accuracy existed.
Recalibrated band: **[400, 1500]** with the correct-only floor unchanged.
- lower bound 400: correct-answer mean is 536; a floor much below it invites
  length-collapse hacking (run7 lesson) since p25 of ALL rows is already 267
- upper bound 1500: above it, accuracy is 0.17 — there is nothing to protect
- the dense r_cover penalty (coverage_200 > 0.35) stays secondary to the sparse
  terminal loop flag; dense shaping inside [400,1500] is safe because the band
  itself now encloses 83% of correct answers and only 9% of long degeneration
Consistency check vs ifeval evidence: ifeval mean gen 1501 with 15% cap-hits at 4096 —
ifeval prompts genuinely need more tokens than math500 (format constraints), so the
band is math-domain calibrated; if run9 trains mixed-domain, keep per-domain bands
rather than widening the global one.

### Speed note for the PR-quality bar
39.3 tok/s at math500 difficulty on unbound base (parallel 4) — consistent with the
~40 tok/s gsm8k figure; no regression from the hybrid checkpoint swap.

## Addendum 2026-12-03 09:25 — 长生成失败的机制修正:不是复读,奖励设计影响

对 math500-full 的 500 条 gen_ids 轨迹跑 census 同款 period-coverage 分析器:
- short<500 (n=239): mean coverage 0.113, loop(cov>0.5) = 0
- mid500-1500 (n=141): mean coverage 0.133, loop = 2
- long>=1500 (n=120): mean coverage 0.158, loop = 5

**长生成轨迹不是周期性复读**——acc 崩塌到 0.17 的那些轨迹 trailing-window
周期覆盖率仅 0.158,与干净短轨迹 (0.113) 几乎无差。失败模式是**非重复的推理漂移
(rambling/incoherence)**,不是 tight/spiral loop。

**难度混淆检验(决定性)**: 在每个 level 内部比较 acc-by-genlen——
L1: <1500 100% vs ≥1500 33%; L2: 100% vs 33%; L3: 98% vs 20%; L4: 95% vs 16%;
L5: 95% vs 15%。**长度-失败关联在每个难度级内独立成立**,不是"难题自然更长"
的混淆。模型一旦思考超过 ~1500 token,它就已经迷失,多写的每个 token 都在
挖更深的坑。

对 run9 奖励设计的三个修正:
1. **r_cover / loop-flag 奖励不覆盖主要失败模式**——它们治 fold 引入的周期性
   复读(census 41%/23%),但 math500 的长失败只有 4/120 是周期性的。sparse
   terminal loop flag 保留(成本近零),但不能再当主奖励
2. **主奖励应该是 think_tok band 边界本身**——超过 1500 token 每 token 负奖励
   (soft overlong,DAPO 式),因为 1500+ 区域的期望准确率只有 15-33%,任何
   在该区域终止的尝试都优于继续。correct-only floor 保留防 hacking
3. **轨迹质量在线指标需要新的检测器**——周期覆盖检测器对 rambling 失明。
   候选:语义自相似(n-gram 级而非 token 精确匹配)、coherence probe、
   或者干脆用长度+无 EOS 作为退化 proxy(简单且被数据支持:1500+ 无结论
   的轨迹 83-85% 最终是错的)
