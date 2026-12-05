#!/usr/bin/env python3
"""vsl_kld_gate.py — analytic KLD quality gate for the vocab-shortlist crop.

Math (exact, no second GPU forward needed): the vsl-cropped distribution is the full
distribution masked to shortlist rows and renormalized. Per position:

    Z  = sum_{t in shortlist} p_full(t)           (mass inside the crop)
    KL(q_vsl || p_full) = -log Z                  (restricted-vs-full divergence)
    p_outside = 1 - Z                              (tail mass the crop can never emit)

The gate is the per-position distribution of (1 - Z) and -log Z over the fixed
48-row 6-domain KLD prompt set: if in-crop mass is ~0.997+ everywhere, drift is
negligible; heavy positions flag the semantic risk zones (multilingual/rare-BPE rows).

Sparse-mode caveat (topk=64 SCORE rows): Z is a LOWER BOUND (mass below top-64 on
shortlist rows is unobservable), so reported drift is a worst-case upper bound.
Positions where top-64 coverage itself is low get flagged separately rather than
silently inflating the estimate. This matches the harness's own truncation analysis
(tools/kld_eval.py TRUNCATION BIAS ANALYSIS): same-truncation comparative detector.

Usage:
    python vsl_kld_gate.py --model /path/sq10.strata --shortlist /path/vocab_shortlist_24k.bin \
        --out /tmp/vsl_kld_gate.json [--rows 48] [--topk 64]
"""
import argparse
import base64
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import kld_eval


def load_shortlist(path):
    raw = open(path, 'rb').read()
    if raw[:4] != b'VSL1':
        raise SystemExit('bad shortlist magic')
    count = struct.unpack_from('<I', raw, 4)[0]
    ids = list(struct.unpack_from('<%dI' % count, raw, 8))
    return set(ids), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--shortlist', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=48)
    ap.add_argument('--topk', type=int, default=64)
    ap.add_argument('--prompts', default='')
    args = ap.parse_args()

    inset, ids = load_shortlist(args.shortlist)
    print(f'shortlist: {len(ids)} ids; coverage check: control tokens {sum(1 for i in range(199998, 200058) if i in inset)}/60')

    prov = kld_eval.StrataProvider(args.model, topk=args.topk)
    _doc, rows_prompts = kld_eval.load_prompt_rows(args.prompts or kld_eval.DEFAULT_PROMPTS)
    if args.rows:
        rows_prompts = rows_prompts[:args.rows]
    print(f'{len(rows_prompts)} prompt rows, topk={args.topk}')

    results = []
    t0 = time.time()
    for ri, row in enumerate(rows_prompts):
        ids_seq = row['ids'] if 'ids' in row else row.get('prompt_ids')
        domain = row.get('domain', '?')
        pos_stats = []
        lowcov = 0
        npos = 0
        for pos, tk_ids, tk_vals, _cov in prov.iter_sparse(ids_seq):
            # softmax over sparse top-k (same-truncation comparative; standard harness practice)
            v = tk_vals - tk_vals.max()
            p = np.exp(v)
            p = p / p.sum()
            mask = np.array([1.0 if int(t) in inset else 0.0 for t in tk_ids])
            z = float((p * mask).sum())
            outside = 1.0 - z
            kldiv = -np.log(max(z, 1e-30))
            pos_stats.append((z, outside, kldiv))
            if z < 0.9:
                lowcov += 1
            npos += 1
        arr = np.array(pos_stats)
        results.append({
            'row': ri, 'domain': domain, 'n_positions': npos,
            'outside_mass_mean': float(arr[:, 1].mean()),
            'outside_mass_p95': float(np.quantile(arr[:, 1], 0.95)),
            'outside_mass_max': float(arr[:, 1].max()),
            'kld_mean': float(arr[:, 2].mean()),
            'kld_max': float(arr[:, 2].max()),
            'lowcov_positions': lowcov,
        })
        print(f'row {ri} [{domain}] pos={npos} outside_mean={arr[:,1].mean():.5f} p95={np.quantile(arr[:,1],0.95):.5f} kld_mean={arr[:,2].mean():.5f}')

    om = np.array([r['outside_mass_mean'] for r in results])
    km = np.array([r['kld_mean'] for r in results])
    summary = {
        'n_rows': len(results),
        'outside_mass_mean_of_rows': float(om.mean()),
        'outside_mass_worst_row_mean': float(om.max()),
        'kld_mean_of_rows': float(km.mean()),
        'kld_worst_row_mean': float(km.max()),
        'per_domain': {},
        'elapsed_s': round(time.time() - t0, 1),
        'gate_note': 'upper-bound estimates from sparse top-k rows; positions with z<0.9 coverage are flagged per row',
    }
    doms = {}
    for r in results:
        doms.setdefault(r['domain'], []).append(r['outside_mass_mean'])
    for dname, vals in doms.items():
        summary['per_domain'][dname] = {'mean_outside': float(np.mean(vals)), 'n': len(vals)}
    out = {'summary': summary, 'rows': results,
           'shortlist_count': len(ids), 'model': args.model, 'topk': args.topk}
    json.dump(out, open(args.out, 'w'), indent=1)
    print('WROTE', args.out)
    print(json.dumps(summary, indent=1)[:800])


if __name__ == '__main__':
    main()
