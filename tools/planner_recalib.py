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


def pos_stats(rows, n_buckets=8):
    """CurveK input (wave59): per absolute-position acceptance histogram over
    drafted rows, plus split-half dynamic-k potential. Answers whether
    acceptance decays along the generation, which is the premise of any
    position-aware k selection. Buckets are linear in absolute pos."""
    drafted = [r for r in rows if r.get('draft', -1) >= 0]
    if not drafted:
        return None
    posmax = max(r['pos'] for r in drafted) or 1
    width = max(posmax / n_buckets, 1)
    have = defaultdict(int)
    acc = defaultdict(int)
    for r in drafted:
        b = min(int(r['pos'] / width), n_buckets - 1)
        have[b] += 1
        if r['ok']:
            acc[b] += 1
    hist = []
    for b in range(n_buckets):
        if have[b]:
            hist.append({'bucket': b, 'pos_lo': int(b * width),
                         'n': have[b], 'p_acc': round(acc[b] / have[b], 4)})
    # split-half: does optimal-m differ between first and second half of positions?
    def half_stats(lo, hi):
        sub = [r for r in drafted if lo <= r['pos'] < hi]
        h = defaultdict(int)
        a = defaultdict(int)
        for r in sub:
            h[r['i']] += 1
            if r['ok']:
                a[r['i']] += 1
        if not h:
            return None
        maxd = max(h)
        return {i: round(a[i] / h[i], 3) for i in sorted(h) if h[i] >= 20}
    mid = posmax / 2
    return {'pos_max': posmax, 'histogram': hist,
            'p_acc_first_half_by_depth': half_stats(0, mid),
            'p_acc_second_half_by_depth': half_stats(mid, posmax + 1)}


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
    # mixed-schema files (costscan/dcut add vf witness lines) — keep only
    # verify-row schema rows.
    rows = [r for r in rows if all(k in r for k in ('slot', 'pos', 'i'))]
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
    ps = pos_stats(rows)
    if ps:
        report['pos_acceptance'] = ps
        # position-dependent acceptance is the CurveK premise: if the halves
        # disagree on useful depth, a position-aware k beats any fixed m.
        fh, sh = ps['p_acc_first_half_by_depth'], ps['p_acc_second_half_by_depth']
        if fh and sh:
            def useful_depth(d):
                return max((i for i, p in d.items() if p >= 0.30), default=0)
            report['pos_acceptance']['curvek_note'] = {
                'useful_depth_first_half': useful_depth(fh),
                'useful_depth_second_half': useful_depth(sh),
            }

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
