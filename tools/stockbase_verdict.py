"""stockbase_verdict - three-way canonical math500 base-selection control.

Decision context (SKILL.md 2026-12-07 10:20): the user's "use unbound from now
on" directive is gated on a same-protocol three-way comparison:
  stock SQ-10  vs  unbound-v3 (88.2%)  vs  run10-format-step16 (94.4%)
All three legs must be canonical protocol: gen4096 temp0.6 seed42 chat0.9
parallel4, coverage >= 0.95.

This script is an ADVISORY verdict computer, not an auto-migration trigger:
it reads the three result jsons, checks protocol consistency, and emits the
verdict plus reasoning. It does not change any config or default model.

Usage: stockbase_verdict.py [--stock PATH] [--write REPORT]
"""
import json, os, sys, argparse

RES = '/Users/sonder/dageno-modelbench/eval-results'
ANCHORS = {
    'unbound-v3': f'{RES}/math500_unbound-v3-sq10repack.json',
    'run10-step16': f'{RES}/math500_run10-format-step16-sq10repack.json',
}
CANON = {'gen': 4096, 'temp': 0.6, 'seed': 42, 'parallel': 4, 'chat_effort': 0.9}


def load(p):
    d = json.load(open(p))
    proto = d.get('protocol') or {}
    mism = {k: (proto.get(k), v) for k, v in CANON.items()
            if proto.get(k) is not None and proto.get(k) != v}
    return {
        'acc': d.get('acc'), 'n': d.get('n'), 'correct': d.get('correct'),
        'coverage': d.get('coverage'), 'tok_per_s': d.get('tok_per_s'),
        'time_s': d.get('time_s'), 'by_level': d.get('by_level') or {},
        'protocol_mismatch': mism,
    }


def level5(r):
    lv = r['by_level'].get('5') or {}
    if isinstance(lv, dict):
        return lv.get('acc', lv.get('rate'))
    return lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stock', default='/tmp/math500_stock-base.json')
    ap.add_argument('--write', default=f'{RES}/stockbase_verdict.json')
    args = ap.parse_args()

    if not os.path.exists(args.stock):
        print(f'BLOCKED: stock leg output missing: {args.stock}')
        sys.exit(2)

    rows = {'stock-sq10': load(args.stock)}
    for name, p in ANCHORS.items():
        rows[name] = load(p)

    problems = []
    for name, r in rows.items():
        if r['coverage'] is None or r['coverage'] < 0.95:
            problems.append(f"{name}: coverage {r['coverage']} < 0.95 - not verdict-grade")
        if r['protocol_mismatch']:
            problems.append(f"{name}: protocol mismatch {r['protocol_mismatch']}")

    print(f"{'model':<14} {'acc':>6} {'lvl5':>6} {'tok/s':>6} {'time_m':>7} {'cov':>5}")
    for name, r in rows.items():
        l5 = level5(r)
        print(f"{name:<14} {r['acc']*100:>5.1f}% {((l5 or 0)*100):>5.1f}% "
              f"{r['tok_per_s']:>6.1f} {r['time_s']/60:>7.1f} {r['coverage']:>5.2f}")

    s, u, m = rows['stock-sq10'], rows['unbound-v3'], rows['run10-step16']
    lines = []
    lines.append(f"stock vs unbound delta: {(u['acc']-s['acc'])*100:+.1f}pp "
                 f"(unbound - stock); negative means RL alignment cost math accuracy")
    lines.append(f"stock vs run10 delta: {(m['acc']-s['acc'])*100:+.1f}pp "
                 f"(run10 - stock); positive confirms local Muon fine-tune value")
    lines.append(f"challenger vs incumbent: unbound-run10 = {(u['acc']-m['acc'])*100:+.1f}pp")

    if problems:
        verdict = 'BLOCKED'
        lines.append('verdict blocked: ' + '; '.join(problems))
    elif u['acc'] >= m['acc'] - 0.02:
        verdict = 'CONSIDER-UNBOUND'
        lines.append('unbound within 2pp of incumbent on math500 - migration case is live; '
                     'check ifeval/gpqa/bfcl before deciding (math500 alone is not the base contract)')
    else:
        verdict = 'STAY-RUN10'
        lines.append(f"unbound trails incumbent by {(m['acc']-u['acc'])*100:.1f}pp on canonical math500 - "
                     'no migration case on capability grounds; keep run10-line as production base, '
                     'unbound lineage only relevant if uncensored/anti-loop behavior is the goal')

    report = {'verdict': verdict, 'models': rows, 'reasoning': lines, 'problems': problems}
    json.dump(report, open(args.write, 'w'), indent=1)
    print()
    for ln in lines:
        print(ln)
    print(f'\nverdict: {verdict}\nwrote {args.write}')


if __name__ == '__main__':
    main()
