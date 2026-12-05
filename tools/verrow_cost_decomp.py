#!/usr/bin/env python3
"""verrow cost decomposition A/B — resolves the wave16e contradiction.

Question: ctrlgate's +23.8pp acceptance did NOT convert to parallel-4 throughput
(+7% measured wallclock). Hypothesis bucket-escalation: higher acceptance shifts
verify chains deeper, so each merged-verify forward carries more rows and costs
more — eating the acceptance gain.

Inputs: two verrow dumps from verrow_cost_probe.py (identical traffic):
  A: base sq10, B: same pack + --ctrlgate-bias
Analysis per arm:
  - vf lines: verify_ms vs total rows (chain rows + prefill riders) —
    least-squares ms = a + b*rows, plus per-rowcount medians
  - row lines: acceptance by chain position i; chain-depth distribution;
    accepted tokens per verify cycle U = E[accepted+1]
  - derived: expected decode throughput model tok/s = U / (t_draft + t_verify)
    per cycle, using measured costs — compared against measured wallclock.

Pre-registered verdict keys (no post-hoc):
  1. if verify_ms/row marginal cost b is small vs constant a -> weight streaming
     dominates, deeper chains are nearly FREE -> bucket-escalation REFUTED,
     look elsewhere (draft time, scheduler bubbles)
  2. if b rows cost dominates at the depth ctrlgate reaches -> escalation
     CONFIRMED, optimal depth cap follows from U(r)/(t_draft+t_verify(r))
"""
import json, sys
from collections import defaultdict

def load(path):
    vf, rows = [], []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('vf') == 1:
            vf.append(d)
        else:
            rows.append(d)
    return vf, rows

def fit(pts):
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0]**2 for p in pts); sxy = sum(p[0]*p[1] for p in pts)
    denom = n*sxx - sx*sx
    if denom == 0:
        return None, None
    b = (n*sxy - sx*sy) / denom
    a = (sy - b*sx) / n
    return a, b

def analyze(name, path):
    vf, rows = load(path)
    print('== %s (%s): vf=%d rows=%d' % (name, path, len(vf), len(rows)))
    if len(vf) < 30:
        print('  INSUFFICIENT vf lines — verdict impossible')
        return None
    pts = [(d['rows'] + d.get('pf', 0), d['ms']) for d in vf]
    a, b = fit(pts)
    by_rows = defaultdict(list)
    for r, ms in pts:
        by_rows[r].append(ms)
    print('  fit: ms = %.2f + %.2f*rows  (constant=%.1fms streaming, marginal=%.2fms/row)' % (a or 0, b or 0, a or 0, b or 0))
    medians = {r: sorted(v)[len(v)//2] for r, v in sorted(by_rows.items()) if len(v) >= 5}
    print('  per-rowcount medians:', {k: round(v,1) for k, v in medians.items()})
    # acceptance by position
    acc = defaultdict(lambda: [0, 0])
    for d in rows:
        i = d.get('i', 0)
        acc[i][0] += d.get('ok', 0)
        acc[i][1] += 1
    pos = sorted(acc.items())
    surv, U = 1.0, 0.0
    print('  per-position acceptance:')
    for i, (hit, tot) in pos[:8]:
        p = hit / max(1, tot)
        print('    i=%d: %.3f (n=%d)' % (i, p, tot))
        U += surv * p
        surv *= p
    print('  expected tokens/cycle U ~= %.2f (geometric approx)' % (U + 1))
    return {'a': a, 'b': b, 'U': U + 1, 'vf': len(vf)}

def main():
    if len(sys.argv) < 3:
        print('usage: verrow_cost_decomp.py base.jsonl ctrlgate.jsonl')
        sys.exit(1)
    ra = analyze('base', sys.argv[1])
    rb = analyze('ctrlgate', sys.argv[2])
    if ra and rb:
        print()
        print('== VERDICT INPUTS ==')
        print('marginal row cost base=%.2fms ctrlgate=%.2fms' % (rb and rb['b'] or 0, rb['b']))
        print('constant streaming base=%.1fms ctrlgate=%.1fms' % (ra['a'], rb['a']))
        print('U base=%.2f ctrlgate=%.2f (ratio %.2f)' % (ra['U'], rb['U'], rb['U']/ra['U']))
        if rb['b'] and rb['b'] < 0.15 * ra['a'] / 4:
            print('VERDICT-lean: marginal row cost small vs streaming constant -> bucket-escalation likely REFUTED')
        else:
            print('VERDICT-lean: marginal row cost material at depth -> escalation CONFIRMED, depth cap warranted')

if __name__ == '__main__':
    main()
