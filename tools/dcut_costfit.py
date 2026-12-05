#!/usr/bin/env python3
"""dcut_costfit.py — fit the MEASURED per-depth verify cost table from vf witness lines.

The D-cut pre-registration gate (dcut-port-spec.md, canonical-evidence q53) requires
a measured verify_ms[r] table, not the linear-estimate placeholder. ink_serve.h now
emits one vf JSON line per merged-verify forward into the INK_VERROW_DUMP file:

  {"vf":1,"ms":X,"rows":R,"pf":P,"nspec":N,"amax":A,"cand":C}

rows = chain rows only (anchor+nd per drafted slot); pf = prefill riders on the same
forward. The cost driver of one forward is total rows streamed (rows+pf): weight
streaming is the constant term, expert matvec is per-row.

Model: ms = a + b*(rows+pf)  — least squares over vf lines.
Output: verify_ms[r] = a + b*(r+1) for solo-chain depth r in {1..7}, plus the raw
fit quality and per-row-count medians as a non-parametric crosscheck.

Usage: python3 dcut_costfit.py verrow.jsonl [--min-samples 30]
Prints a comma-separated cost list suitable for dcut_calibrate.py --costs.
"""
import argparse
import json
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('verrow')
    ap.add_argument('--min-samples', type=int, default=30)
    ap.add_argument('--max-depth', type=int, default=7)
    args = ap.parse_args()

    pts = []  # (total_rows, ms)
    n_vf = 0
    with open(args.verrow) as f:
        for line in f:
            line = line.strip()
            if not line or '"vf"' not in line[:20]:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get('vf') != 1:
                continue
            n_vf += 1
            pts.append((d['rows'] + d.get('pf', 0), d['ms']))

    if len(pts) < args.min_samples:
        print(f'INSUFFICIENT vf samples: {len(pts)} < {args.min_samples}')
        return 1

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(pts)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in pts)
    var = sum((x - mx) ** 2 for x in xs)
    b = cov / var if var > 0 else 0.0
    a = my - b * mx
    # residual quality
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in pts)
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f'vf samples: {n_vf} | fit ms = {a:.2f} + {b:.2f}*rows | R2={r2:.3f}')
    # non-parametric crosscheck: median ms per total-row count
    by_rows = defaultdict(list)
    for x, y in pts:
        by_rows[x].append(y)
    print('per-row-count medians:')
    for x in sorted(by_rows):
        v = sorted(by_rows[x])
        med = v[len(v) // 2]
        print(f'  rows={x}: n={len(v)} median={med:.2f}ms')

    costs = [a + b * (r + 1) for r in range(1, args.max_depth + 1)]
    # monotone clamp: deeper never cheaper (same clamp direction as the runtime table)
    for i in range(1, len(costs)):
        costs[i] = max(costs[i], costs[i - 1] + 0.15)
    print('measured verify_ms[r] (solo-chain depth r, anchor+rows):')
    print('costs_csv=' + ','.join(f'{c:.1f}' for c in costs))
    return 0


if __name__ == '__main__':
    sys.exit(main())
