#!/usr/bin/env python3
"""Trajectory loop analysis from INK_TRAJ_LOG jsonl capture.

Classifies each captured generation as tight-loop / spiral-loop / weak / clean
by measuring periodic self-coverage in the trailing window. Loop evidence here
feeds ctrlgate-v2 reward design and the run9 pass-count-aware training case.

Usage: python3 analyze_traj_loops.py /tmp/traj_<leg>.jsonl [--csv out.csv]
"""
import json, sys, csv
from collections import Counter

def detect_loop_period(ids, min_p=4, max_p=80):
    if len(ids) < 40: return 0, 0.0
    tail = ids[-200:]
    best_p, best_cov = 0, 0.0
    for p in range(min_p, min(max_p, len(tail)//2)):
        matches = sum(1 for i in range(p, len(tail)) if tail[i] == tail[i-p])
        cov = matches/(len(tail)-p)
        if cov > best_cov:
            best_cov, best_p = cov, p
    return best_p, best_cov

def ngram_rep_frac(ids, n=8, window=200):
    if len(ids) < n+4: return 0.0
    seen, rep, total = {}, 0, 0
    for i in range(n, len(ids)):
        ng = tuple(ids[i-n:i]); total += 1
        if ng in seen and i - seen[ng] < window: rep += 1
        seen.setdefault(ng, i)
    return rep/max(total,1)

def classify(cov, p):
    if cov > 0.6 and p <= 30: return 'tight'
    if cov > 0.6: return 'spiral'
    if cov > 0.35: return 'weak'
    return 'clean'

def main(path, csv_path=None):
    rows = []
    for line in open(path):
        try: r = json.loads(line)
        except: continue
        ids = r.get('gen_ids', [])
        if len(ids) < 40: continue
        p, cov = detect_loop_period(ids)
        rows.append({
            'req_id': r.get('req_id'), 'period': p, 'cov': round(cov,3),
            'rep8': round(ngram_rep_frac(ids),3), 'gen_len': len(ids),
            'cls': classify(cov, p),
        })
    n = len(rows)
    c = Counter(r['cls'] for r in rows)
    print(f"n={n}  tight {c['tight']} ({100*c['tight']/n:.0f}%)  spiral {c['spiral']} ({100*c['spiral']/n:.0f}%)  weak {c['weak']}  clean {c['clean']} ({100*c['clean']/n:.0f}%)")
    print("dominant periods:", Counter(r['period'] for r in rows if r['cls'] in ('tight','spiral')).most_common(8))
    if csv_path:
        with open(csv_path,'w',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None)
