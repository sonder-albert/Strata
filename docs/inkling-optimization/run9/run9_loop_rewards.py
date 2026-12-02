#!/usr/bin/env python3
"""run9 loop-aware reward terms — token-ID level, census-calibrated.

The canonical before-measurement (traj census, n=150 gsm8k) was computed with
analyze_traj_loops.py's periodic-coverage detector on gen_ids. For RL the same
quantity must be computable online per episode. This module is the single
implementation both paths share: the census analyzer measures it offline, the
rollout reward scores it online, and the numbers are directly comparable.

Reward terms (DESIGN.md addendum 2026-12-03):
  r_loop  = -w2 * 1[tight-or-spiral in episode tail]     (sparse, terminal)
  r_cover = -w3 * max(0, coverage_200 - 0.35)            (dense, shaped)
  r_pass  = -w1 * (passes_used / passes_max)             (pass-count pressure)
Gates (enforced by the caller, not here): correct-only floor,
think_tok in [1500, 3500], EOS micro-reward unchanged.

Anti-hacking notes:
  - sparse-only first (dense risks length-collapse hacking, run7 lesson);
    dense arm is opt-in via RewardKnobs.use_dense
  - coverage is measured on the TRAILING window only, so legitimate repetition
    early in a long derivation is not penalized
  - min episode length floor: very short generations cannot be loops and are
    never penalized (no incentive to truncate thinking)
"""
from __future__ import annotations
from dataclasses import dataclass

MIN_LEN = 40          # below this, no loop verdict is possible — never penalize
WINDOW = 200          # trailing window, matches analyze_traj_loops.py
MIN_P, MAX_P = 4, 80  # period scan range, matches census
TIGHT_COV = 0.6       # tight/spiral threshold, matches census classify()
WEAK_COV = 0.35       # dense shaping knee, matches census 'weak' boundary
SPIRAL_P = 30         # tight vs spiral split


def detect_loop_period(ids, window=WINDOW, min_p=MIN_P, max_p=MAX_P):
    """Trailing-window periodic self-coverage. Returns (period, coverage).
    Byte-identical semantics to analyze_traj_loops.detect_loop_period."""
    if len(ids) < MIN_LEN:
        return 0, 0.0
    tail = ids[-window:]
    best_p, best_cov = 0, 0.0
    for p in range(min_p, min(max_p, len(tail) // 2)):
        matches = sum(1 for i in range(p, len(tail)) if tail[i] == tail[i - p])
        cov = matches / (len(tail) - p)
        if cov > best_cov:
            best_cov, best_p = cov, p
    return best_p, best_cov


def classify(cov, p):
    """Same classes as the census analyzer."""
    if cov > TIGHT_COV and p <= SPIRAL_P:
        return 'tight'
    if cov > TIGHT_COV:
        return 'spiral'
    if cov > WEAK_COV:
        return 'weak'
    return 'clean'


@dataclass(frozen=True)
class RewardKnobs:
    w_sparse: float = 1.0     # weight of terminal tight/spiral penalty
    w_dense: float = 0.3      # weight of dense coverage shaping (opt-in)
    w_pass: float = 0.2       # weight of pass-count pressure
    use_dense: bool = False   # arm-2+ only; arm 1 is sparse-only
    passes_max: int = 3       # Inkling-2-Mini fixed-pass default


def loop_reward(gen_ids, passes_used=None, knobs=RewardKnobs()):
    """Compute the loop-aware reward terms for one episode.

    Returns (total, breakdown) where breakdown has every component for the
    mandatory reward-component logging (run8 format rule).
    """
    p, cov = detect_loop_period(gen_ids)
    cls = classify(cov, p)
    sparse = -knobs.w_sparse if cls in ('tight', 'spiral') else 0.0
    dense = -knobs.w_dense * max(0.0, cov - WEAK_COV) if knobs.use_dense else 0.0
    pass_term = 0.0
    if passes_used is not None and knobs.passes_max > 0:
        pass_term = -knobs.w_pass * (passes_used / knobs.passes_max)
    total = sparse + dense + pass_term
    return total, {
        'r_loop_sparse': sparse, 'r_cover_dense': dense, 'r_passcount': pass_term,
        'period': p, 'coverage': round(cov, 4), 'cls': cls,
    }


def _checks():
    # 1. short generation: never penalized, no verdict
    t, b = loop_reward(list(range(30)))
    assert b['cls'] == 'clean' and b['r_loop_sparse'] == 0.0, b
    # 2. clean text-like stream: no periodic structure
    import random
    rng = random.Random(0)
    clean = [rng.randrange(50000) for _ in range(300)]
    t, b = loop_reward(clean)
    assert b['cls'] == 'clean', b
    assert b['r_loop_sparse'] == 0.0
    # 3. verbatim tight loop: period 16 sentence cycling (census dominant band)
    unit = [rng.randrange(50000) for _ in range(16)]
    looped = (unit * 20)[:300]
    t, b = loop_reward(looped)
    assert b['cls'] == 'tight' and b['coverage'] > 0.9, b
    assert b['r_loop_sparse'] == -1.0
    # 4. spiral: long period
    unit = [rng.randrange(50000) for _ in range(40)]
    spiral = (unit * 8)[:300]
    t, b = loop_reward(spiral)
    assert b['cls'] == 'spiral', b
    # 5. weak coverage: sparse off, dense on only when enabled
    # construct stream with ~50% trailing periodic matches at period 20
    half = [rng.randrange(50000) for _ in range(200)]
    for i in range(20, 200, 2):
        half[i] = half[i - 20]
    t, b = loop_reward(half, knobs=RewardKnobs(use_dense=True))
    assert b['r_loop_sparse'] == 0.0, b  # below tight threshold
    assert b['r_cover_dense'] < 0.0 or b['coverage'] <= WEAK_COV, b
    # 6. pass-count pressure term
    t, b = loop_reward(clean, passes_used=3)
    assert abs(b['r_passcount'] - (-0.2)) < 1e-9, b
    t, b = loop_reward(clean, passes_used=1)
    assert abs(b['r_passcount'] - (-0.2 / 3)) < 1e-9, b
    # 7. dense OFF by default: same weak input, zero dense term
    t, b2 = loop_reward(half)
    assert b2['r_cover_dense'] == 0.0
    print('run9_loop_rewards: all checks pass')


if __name__ == '__main__':
    _checks()
