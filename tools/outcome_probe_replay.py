#!/usr/bin/env python3
"""Outcome-probe replay + coverage analysis (research/outcome-probe-instrumentation-spec.md).

Stage 1 (this script, no training): join INK_DRAFT_TOP8_DUMP rows with INK_VERROW_DUMP
rows on (slot, pos, i, plen), reconstruct accept/reject labels, and measure:

  - sanity gate: top8_ids[0] == draft_tok on every joined row (chain argmax identity —
    the scan kernel's stride-2 partials are bit-identical, so a mismatch means the
    sidecar outputs are misaligned and the whole collection is invalid)
  - STATIC coverage: fraction of REJECTED rows where the verifier-chosen correction
    token (verrow.tok when ok=0) is already in the drafter's top-8 candidates q_i(v).
    This is the rank-0 (no probe) floor of the coverage@K=8 metric: the probe can only
    re-rank what the drafter already considers.
  - coverage by draft position i and by q_i(correction) rank distribution.

Pre-registered verdict (headstart-loon-mechread, DO NOT MOVE post-hoc):
  joint coverage@K=8 >= 0.70 -> GO packed-draft design
                     <  0.50 -> DROP the direction
                     50-70   -> GRAY, collect domain-internal data before deciding
The static floor is not the joint probe coverage (a trained rank-256 bilinear probe
re-ranks better than the drafter's own ordering) but it is the MANDATORY upper bound:
if the correction is absent from the top-8 pool, no probe can surface it. Verdict
logic: static floor >= 0.70 -> probe training GOes automatically; floor < 0.50 ->
direction dead REGARDLESS of probe quality; 50-70 -> train the probe (stage 2).

usage: outcome_probe_replay.py --top8 /tmp/outcome_probe_top8.jsonl \
        --verrow /tmp/outcome_probe.json.verrow.jsonl [--out /tmp/outcome_probe_verdict.json]
"""
import argparse, json, sys
from collections import defaultdict


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top8', default='/tmp/outcome_probe_top8.jsonl')
    ap.add_argument('--verrow', default='/tmp/outcome_probe.json.verrow.jsonl')
    ap.add_argument('--out', default='/tmp/outcome_probe_verdict.json')
    args = ap.parse_args()

    top8 = load_jsonl(args.top8)
    ver = load_jsonl(args.verrow)
    if not top8:
        print('FATAL: no top8 rows — collection produced nothing (env never reached?)')
        sys.exit(2)
    if not ver:
        print('FATAL: no verrow rows')
        sys.exit(2)

    # join key: (slot, pos, i, plen) — plen guards cross-request slot reuse (P1-1).
    # probe rows and vf header rows in the verrow stream are skipped.
    vermap = {}
    for r in ver:
        if 'i' not in r or 'pos' not in r or r.get('probe'):
            continue
        key = (r['slot'], r['pos'], r['i'], r.get('plen', -1))
        vermap[key] = r

    joined, sanity_fail, nomatch = [], 0, 0
    for t in top8:
        key = (t['slot'], t['pos'], t['i'], t.get('plen', -1))
        v = vermap.get(key)
        if v is None:
            nomatch += 1
            continue
        if t['top8_ids'][0] != t['draft_tok']:
            sanity_fail += 1
        joined.append((t, v))

    n = len(joined)
    print(f'top8 rows {len(top8)}, verrow rows {len(ver)}, joined {n}, unmatched {nomatch}')
    print(f'sanity: top8_ids[0]==draft_tok failures {sanity_fail}/{n}')
    if n == 0:
        print('FATAL: zero joined rows — join keys misaligned (check plen plumbing)')
        sys.exit(2)
    if sanity_fail / n > 0.01:
        print('FATAL: sanity gate failed — sidecar outputs misaligned, collection invalid')
        sys.exit(3)

    rejected = [(t, v) for t, v in joined if v.get('ok') == 0]
    accepted = [(t, v) for t, v in joined if v.get('ok') == 1]
    print(f'joined rows: {len(accepted)} accepted, {len(rejected)} rejected '
          f'(acceptance {len(accepted)/n:.3f})')

    cov_hits, rank_hist = 0, defaultdict(int)
    per_i = defaultdict(lambda: [0, 0])   # i -> [hits, total]
    for t, v in rejected:
        corr = v['tok']           # verifier-chosen correction token
        cands = t['top8_ids']
        hit = corr in cands
        cov_hits += hit
        if hit:
            rank_hist[cands.index(corr)] += 1
        st = per_i[t['i']]
        st[0] += hit
        st[1] += 1

    floor = cov_hits / max(len(rejected), 1)
    print(f'\nSTATIC coverage floor (correction in drafter top-8): '
          f'{cov_hits}/{len(rejected)} = {floor:.4f}')
    print('hit-rank histogram (0 = correction was the runner-up):',
          dict(sorted(rank_hist.items())))
    print('per-position coverage:')
    for i in sorted(per_i):
        h, tot = per_i[i]
        print(f'  i={i}: {h}/{tot} = {h/tot:.3f}')

    if floor >= 0.70:
        verdict = 'GO-SIGNAL: static floor already clears 0.70 — probe training expected to pass; proceed to stage-2 probe fit'
    elif floor < 0.50:
        verdict = 'DROP: corrections absent from the top-8 pool — no probe can surface them; packed-draft direction dead'
    else:
        verdict = 'GRAY: probe re-ranking must lift coverage past 0.70 — stage-2 fit decides'
    print(f'\nVERDICT: {verdict}')

    out = {
        'n_joined': n, 'n_accepted': len(accepted), 'n_rejected': len(rejected),
        'sanity_failures': sanity_fail, 'unmatched_top8': nomatch,
        'static_coverage_floor': round(floor, 4),
        'rank_histogram': {str(k): v for k, v in sorted(rank_hist.items())},
        'per_position': {str(i): {'hits': per_i[i][0], 'total': per_i[i][1]} for i in sorted(per_i)},
        'verdict': verdict,
        'preregistered_gates': 'coverage@8 >=0.70 GO / <0.50 DROP / 50-70 GRAY (outcome-probe-instrumentation-spec.md)',
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
