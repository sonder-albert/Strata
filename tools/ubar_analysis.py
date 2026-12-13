#!/usr/bin/env python3
"""ubar_analysis — post-analysis for the wave91 ubar/r capture (93-ubar-capture leg).

Inputs: /tmp/ubar_verrow.jsonl.nd{1,3,6} (vf cost lines) + /tmp/ubar_topk.bin.nd{1,3,6}
(per-step expert routing, INK_TRACE_EXPERTS capture format) + meta sidecars.

Phase 1 (cost): least-squares ms = a + b*rows over pooled vf lines, bootstrap 95% CI.
Phase 2 (overlap): sliding-window ubar(n) over the topk trace — per decode step the
trace holds per-visit top-8 expert ids; for window n we compute, per visit:
    ubar_v(n) = |union of experts over n consecutive steps| / (n * 8)
aggregated across visits and steps. NOTE the trace format caveat: INK_TOPK_DUMP is
M==1/single-slot only, so overlap statistics come from solo decode steps — the
combinatorial property is traffic-independent (wave91 spec section 2).
Phase 3 (verdict): compare ubar(n) against the engine band r in {0.32, 0.75}:
ubar < 0.32 -> DEDUP-BUILD, ubar > 0.75 -> REREAD-TUNE, between -> CONDITIONAL.
"""
import json, os, sys, struct
from collections import defaultdict

def load_vf():
    pts = []
    for nd in (1, 3, 6):
        path = f'/tmp/ubar_verrow.jsonl.nd{nd}'
        if not os.path.exists(path):
            continue
        for line in open(path):
            line = line.strip()
            if not line or '"vf"' not in line[:20]:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('vf') == 1:
                pts.append((d['rows'] + d.get('pf', 0), d['ms']))
    return pts

def fit(pts):
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0]**2 for p in pts); sxy = sum(p[0]*p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return None
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    # R2
    ym = sy / n
    ss_tot = sum((p[1] - ym)**2 for p in pts)
    ss_res = sum((p[1] - (a + b * p[0]))**2 for p in pts)
    r2 = 1 - ss_res / max(ss_tot, 1e-9)
    return a, b, r2

def bootstrap(pts, reps=500):
    import random
    random.seed(0)
    bs = []
    for _ in range(reps):
        sample = [pts[random.randrange(len(pts))] for _ in range(len(pts))]
        f = fit(sample)
        if f:
            bs.append(f[1])
    bs.sort()
    return bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]

def load_topk(path):
    """INK_TOPK_DUMP binary. Handles both TKD1 (v1, fixed-size records, M==1) and
    TKD2 (v2, 2026-12-13, hdr[7]=M rows per step; per-visit row m contiguous at
    visit_base + m*top_k). Analysis uses row 0 (the decode row) — verify rows are
    the EcoSpec label stream consumed by the phase1 join pipeline, not by ubar.
    TKD1: 8x int32 header then n_visits x top_k int32, fixed record size.
    Meta sidecar: <path>.meta.json"""
    meta_path = path + '.meta.json'
    if not os.path.exists(path) or not os.path.exists(meta_path):
        return None, None
    meta = json.load(open(meta_path))
    n_visits = meta.get('n_visits', 48)
    top_k = meta.get('top_k', 8)
    data = open(path, 'rb').read()
    steps = []
    fmt = meta.get('format', 1)
    if fmt == 1:
        rec = 32 + n_visits * top_k * 4
        nsteps = len(data) // rec
        for i in range(nsteps):
            hdr = struct.unpack('<8i', data[i*rec:i*rec+32])
            if hdr[0] != 0x544B4431:
                break  # misaligned record stream — stop rather than parse garbage
            arr = struct.unpack(f'<{n_visits*top_k}i', data[i*rec+32:(i+1)*rec])
            steps.append(arr)
    else:
        # TKD2/TKD3: variable-size records, walk the stream. v3 inserts M int32
        # pos deltas between header and expert rows (consumed here for framing,
        # row semantics unchanged — row0 analysis path unaffected).
        off = 0
        while off + 32 <= len(data):
            hdr = struct.unpack('<8i', data[off:off + 32])
            if hdr[0] not in (0x544B4432, 0x544B4433):
                break  # misaligned — stop rather than parse garbage
            M = hdr[7]
            if M < 1 or M > 16:
                break
            body = off + 32
            if hdr[0] == 0x544B4433:
                body += M * 4  # pos deltas (v3): framing only in this loader
            need = n_visits * M * top_k * 4
            if body + need > len(data):
                break  # truncated tail record
            row0 = []
            for v in range(n_visits):
                vb = body + v * M * top_k * 4
                row0.extend(struct.unpack(f'<{top_k}i', data[vb:vb + top_k * 4]))
            steps.append(row0)
            off = body + need
    return steps, (n_visits, top_k)

def ubar_stats(steps, shape, windows=(2, 3, 4, 5, 6, 7, 8, 9)):
    n_visits, top_k = shape
    out = {}
    for n in windows:
        ratios = []
        for i in range(len(steps) - n + 1):
            for v in range(n_visits):
                union = set()
                for j in range(n):
                    base = v * top_k
                    union.update(steps[i + j][base:base + top_k])
                union.discard(-1)
                if len(union) > 0:
                    ratios.append(len(union) / (n * top_k))
        if ratios:
            ratios.sort()
            out[n] = {'median': ratios[len(ratios)//2],
                      'p90': ratios[int(0.9*len(ratios))],
                      'mean': sum(ratios)/len(ratios),
                      'n_samples': len(ratios)}
    return out

def main():
    pts = load_vf()
    print(f'vf samples: {len(pts)}')
    report = {'vf_samples': len(pts)}
    if len(pts) >= 100:
        f = fit(pts)
        if f:
            a, b, r2 = f
            lo, hi = bootstrap(pts)
            print(f'cost fit: ms = {a:.2f} + {b:.2f}*rows  R2={r2:.3f}  b95=[{lo:.2f},{hi:.2f}]')
            report['cost'] = {'a': a, 'b': b, 'r2': r2, 'b95': [lo, hi]}
    else:
        print('INSUFFICIENT vf samples — measurement failed per anti-vacuity gate')
        report['cost'] = None

    overlap = {}
    for nd in (1, 3, 6):
        steps, shape = load_topk(f'/tmp/ubar_topk.bin.nd{nd}')
        if steps:
            print(f'nd{nd}: {len(steps)} steps captured')
            overlap[nd] = ubar_stats(steps, shape)
    # merge: use the largest capture for the verdict
    best = max(overlap, key=lambda k: len(str(overlap[k])), default=None)
    if best is not None and overlap[best]:
        stats = overlap[best]
        verdicts = {}
        for n, s in stats.items():
            m = s['median']
            verdicts[n] = ('DEDUP-BUILD' if m < 0.32 else
                           'REREAD-TUNE' if m > 0.75 else 'CONDITIONAL')
        print('ubar(n) median by window (nd=%d):' % best)
        for n in sorted(stats):
            print(f"  n={n}: median {stats[n]['median']:.3f} p90 {stats[n]['p90']:.3f} "
                  f"-> {verdicts[n]} (band 0.32-0.75)")
        report['ubar'] = {str(n): stats[n] for n in stats}
        report['verdicts'] = {str(n): verdicts[n] for n in verdicts}
    else:
        print('no topk capture — overlap phase failed')
        report['ubar'] = None
    json.dump(report, open('/tmp/ubar_analysis_report.json', 'w'), indent=1)
    print('wrote /tmp/ubar_analysis_report.json')

if __name__ == '__main__':
    main()
