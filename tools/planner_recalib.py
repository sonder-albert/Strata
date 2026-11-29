#!/usr/bin/env python3
"""Offline planner recalibration analysis from INK_VERROW_DUMP JSONL.

Motivation (wave27/Poincare): the dynamic Bayes planner's verify-cost constants
(INK_TVER_BASE=25ms, INK_TVER_MARG=12ms/row, INK_TDRAFT=9ms) are annotated as
calibrated on an M6 24GB machine. On our M1 Max the bandwidth/latency regime
differs, so the planner may open systematically oversized trees. This tool does
zero-GPU offline analysis:

  1. Parse verrow rows (schema: slot,row,pos,i,draft,tok,ok,top1,top1v,top2,top2v).
  2. Reconstruct per-verify-window acceptance chains and draft-depth stats.
  3. Estimate the marginal value of each additional verify row: acceptance
     probability mass at depth i (P(reach depth i and accept)).
  4. Sweep (tver_base, tver_marg, tdraft) candidates and report which M maximizes
     simulated throughput for the OBSERVED acceptance distribution, vs what the
     shipped constants would choose.

Inputs: one or more .verrow.jsonl files (INK_VERROW_DUMP output, STRATA_INK_NO_AMAX=1).
Outputs: JSON summary + human-readable verdict table.

NOTE: verrow rows are per linear position (i) within the verify window; tree
branching is not fully recoverable. The simulation therefore models the planner
as choosing verify-window length m over a LINEAR chain whose per-depth
acceptance matches the observed marginal distribution. This is exact for the
common case where the planner picks a linear prefix (the code has a linear
fast-path) and conservative otherwise (trees cost more, so linear-optimal m is
an upper bound on useful depth).
"""
import argparse, json, math, sys
from collections import defaultdict


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line or not line.startswith('{'):
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def windows_from(rows):
    """Group rows into verify windows. A new window starts when i resets to 0
    for the same slot, or pos jumps backward."""
    wins = defaultdict(list)
    cur_key = None
    wid = 0
    for r in sorted(rows, key=lambda r: (r['slot'], r['pos'], r['i'])):
        key = (r['slot'], wid)
        if r['i'] == 0 and wins.get(key):
            wid += 1
            key = (r['slot'], wid)
        wins[key].append(r)
    return list(wins.values())


def depth_stats(wins):
    """Per-depth marginal acceptance: P(row i is a drafted row AND accepted),
    plus reach probability P(window had depth >= i)."""
    have = defaultdict(int)
    acc = defaultdict(int)
    total = 0
    wlen = []
    for w in wins:
        if len(w) < 2:
            continue
        total += 1
        wlen.append(len(w))
        for r in w:
            i = r['i']
            if r['draft'] >= 0:  # drafted row
                have[i] += 1
                if r['ok']:
                    acc[i] += 1
    maxd = max(have) if have else 0
    reach = [0.0] * (maxd + 2)
    pacc = [0.0] * (maxd + 2)
    for i in range(maxd + 1):
        if have[i]:
            reach[i] = have[i] / total
            pacc[i] = acc[i] / have[i]
    return {'windows': total, 'mean_window_len': sum(wlen) / max(len(wlen), 1),
            'reach': reach, 'p_acc': pacc, 'drafted_rows': dict(have)}


def simulate(stats, tver_base, tver_marg, tdraft, max_m=12):
    """Expected tokens per verify cycle of length m over the observed
    distribution: sum_{i<m} reach[i]*p_acc[i] + 1 (the guaranteed non-draft row).
    Cost = tdraft + tver_base + tver_marg*(m-1). Report best m and tokens/s ratio
    vs m=1 baseline (no spec)."""
    reach, pacc = stats['reach'], stats['p_acc']
    best = None
    table = []
    for m in range(1, max_m + 1):
        e_tok = 1.0
        for i in range(1, m):  # row 0 is never a drafted continuation
            if i < len(reach):
                e_tok += reach[i] * pacc[i]
        cost = (tdraft if m > 1 else 0.0) + tver_base + tver_marg * (m - 1)
        tps_rel = e_tok / cost
        table.append({'m': m, 'e_tokens': round(e_tok, 3), 'cost_ms': round(cost, 1),
                      'rel_tps': round(tps_rel, 4)})
    base_rel = table[0]['rel_tps']
    for row in table:
        row['speedup'] = round(row['rel_tps'] / base_rel, 3) if base_rel else 1.0
    best = max(table, key=lambda r: r['rel_tps'])
    return table, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('verrow', nargs='+')
    ap.add_argument('--out', default=None)
    ap.add_argument('--sweep', action='store_true', help='grid sweep over cost constants')
    args = ap.parse_args()

    rows = load_rows(args.verrow)
    if not rows:
        print('no verrow rows parsed', file=sys.stderr)
        sys.exit(2)
    wins = windows_from(rows)
    stats = depth_stats(wins)
    n_ok = sum(1 for r in rows if r.get('ok'))
    n_drafted = sum(1 for r in rows if r.get('draft', -1) >= 0)

    report = {'rows': len(rows), 'windows': stats['windows'],
              'mean_window_len': round(stats['mean_window_len'], 2),
              'drafted_rows': n_drafted, 'accepted_rows': n_ok,
              'raw_accept_rate': round(n_ok / max(n_drafted, 1), 4),
              'depth': {str(i): {'reach': round(stats['reach'][i], 3),
                                 'p_acc': round(stats['p_acc'][i], 3)}
                        for i in range(len(stats['reach']) - 1) if stats['reach'][i] > 0},
              'simulations': {}}

    configs = {
        'shipped_M6_calib': (25.0, 12.0, 9.0),
        'm1max_est_conservative': (35.0, 16.0, 12.0),
        'm1max_est_optimistic': (28.0, 13.0, 9.0),
    }
    for name, (b, mg, td) in configs.items():
        table, best = simulate(stats, b, mg, td)
        report['simulations'][name] = {
            'consts': {'tver_base': b, 'tver_marg': mg, 'tdraft': td},
            'best_m': best['m'], 'best_speedup': best['speedup'],
            'table': table}

    verdict = []
    sm = report['simulations']['shipped_M6_calib']
    cm = report['simulations']['m1max_est_conservative']
    verdict.append(f"shipped constants choose m={sm['best_m']} (simulated speedup x{sm['best_speedup']})")
    verdict.append(f"m1max-conservative chooses m={cm['best_m']} (x{cm['best_speedup']})")
    if cm['best_m'] < sm['best_m']:
        verdict.append("VERDICT: shipped constants likely OVERSIZE trees on M1 Max — "
                       "A/B with INK_TVER_BASE=35 INK_TVER_MARG=16 INK_TDRAFT=12 is warranted")
    else:
        verdict.append("VERDICT: no evidence of oversizing; cost constants not the bottleneck")
    report['verdict'] = verdict

    txt = json.dumps(report, indent=1)
    if args.out:
        open(args.out, 'w').write(txt)
    print(txt)
    print('\n'.join(verdict), file=sys.stderr)


if __name__ == '__main__':
    main()
