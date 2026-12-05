#!/usr/bin/env python3
"""dcut_calibrate.py — offline calibration for AngelSpec D-cut adaptive verify depth.

Consumes INK_VERROW_DUMP JSONL (per-verify-row records with chain position `i` and
acceptance `ok`), reconstructs draft chains, and answers the pre-registered question:

  How much verify-row work is wasted on positions whose acceptance probability is
  below the break-even point of the marginal-row cost model?

Outputs:
  - per-position acceptance rate p(i) and cumulative survival S(r) = prod p(0..r-1)
  - U(r) = sum_{k<=r} S(k)  (expected accepted tokens per cycle at depth r)
  - with measured per-depth verify cost t_verify(r) (--costs "r1_ms,r2_ms,..."),
    optimal depth r* = argmax U(r)/(t_draft + t_verify(r)) per cycle-type
  - the truncation waste estimate: rows verified beyond the first rejection,
    as a fraction of total verify rows (this is the upper bound D-cut can recover)

Usage:
  python3 dcut_calibrate.py verrow.jsonl [--costs 16.8,22,28,34,40,45.6] [--t-draft 8.0]
"""
import argparse
import json
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('verrow')
    ap.add_argument('--costs', default=None,
                    help='comma-separated per-depth verify cost ms, index 0 = depth 1')
    ap.add_argument('--t-draft', type=float, default=8.0)
    args = ap.parse_args()

    rows = []
    with open(args.verrow) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        print('no rows parsed')
        return 1

    # group rows into chains: same slot + overlapping pos ranges. the dump gives
    # per-row absolute pos and chain index i; a chain = maximal run of rows with
    # consecutive i starting at 0 for a given slot/pos-window.
    # vf cost-witness lines ({"vf":1,...}) share the file — they carry no chain
    # position and must not enter the acceptance statistics.
    rows = [r for r in rows if r.get('vf') != 1]
    chains = defaultdict(list)
    for r in rows:
        chains[(r['slot'], r['pos'] - r['i'])].append(r)

    pos_stats = defaultdict(lambda: [0, 0])   # chain position -> [accepted, total]
    waste_rows = 0
    total_rows = 0
    chain_lens = []
    for key, rs in chains.items():
        rs.sort(key=lambda r: r['i'])
        # chain rows cover draft positions i=0..nd-1 plus final bonus row (i == nd)
        first_rej = None
        for r in rs:
            if r['draft'] == -1:
                continue  # bonus row, not a draft position
            pos_stats[r['i']][1] += 1
            if r['ok']:
                pos_stats[r['i']][0] += 1
            elif first_rej is None:
                first_rej = r['i']
        if first_rej is not None:
            waste_rows += sum(1 for r in rs if r['draft'] != -1 and r['i'] > first_rej)
        total_rows += sum(1 for r in rs if r['draft'] != -1)
        chain_lens.append(len([r for r in rs if r['draft'] != -1]))

    maxpos = max(pos_stats) + 1 if pos_stats else 0
    print(f'chains: {len(chains)}, rows: {total_rows}, waste-beyond-first-reject: '
          f'{waste_rows} ({100.0 * waste_rows / max(1, total_rows):.1f}%)')
    print('\npos acceptance:')
    surv = 1.0
    survs = [1.0]
    for i in range(maxpos):
        acc, tot = pos_stats[i]
        p = acc / tot if tot else 0.0
        print(f'  i={i}: p={p:.3f} (n={tot})')
        surv *= p
        survs.append(surv)
    print('\nsurvival S(r) and utility U(r):')
    u = 0.0
    for r in range(1, len(survs) + 1):
        u = sum(survs[:r])
        print(f'  r={r}: S={survs[min(r, len(survs)-1)]:.4f} U={u:.3f}')

    if args.costs:
        costs = [float(x) for x in args.costs.split(',')]
        print('\noptimal depth with cost model (t_draft=%.1fms):' % args.t_draft)
        best = None
        for r in range(1, len(costs) + 1):
            ur = sum(survs[:r]) if r <= len(survs) else sum(survs)
            eff = ur / (args.t_draft + costs[r - 1])
            print(f'  r={r}: U={ur:.3f} cost={costs[r-1]:.1f}ms eff={eff:.4f} tok/ms')
            if best is None or eff > best[1]:
                best = (r, eff)
        print(f'\nr* = {best[0]} (eff {best[1]:.4f})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
