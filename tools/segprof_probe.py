#!/usr/bin/env python3
"""segprof_probe.py — per-pipeline M-scaling attribution probe for the unowned
~10ms/row verify marginal cost (research/verify-kernel-utilization-probe.md §7).

INK_SEGPROF=1 makes the engine emit, every 64 verify steps, a stderr table of
mean segment ms keyed "M:pipeline". We drive short prompts through the pool
shim with drafting ON (verify rows occur naturally at various M), then compare
per-pipeline means across M values. Pipelines whose means scale linearly with M
own the marginal row cost.

Usage: segprof_probe.py --out /tmp/segprof_probe.json [--gen 192]
"""
import argparse, json, os, re, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
                     '/Users/sonder/dageno-modelbench/strata-fork/tools/ink_shim.py')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('SEGPROF_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Count from 1 to 100, one number per line.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Repeat the word 'hello' fifty times, separated by commas.",
]

HDR_RE = re.compile(r'\[ink SEGPROF\] per-step ms')
ROW_RE = re.compile(r'^\s+([\d.]+) ms  (\d+):(ink\S+)\s*$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', type=int, default=192)
    args = ap.parse_args()

    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_SEGPROF'] = '1'
    env.pop('INK_TIMELINE', None)

    cli = [EXE] if os.access(EXE, os.X_OK) else [sys.executable, EXE]
    stderr_path = args.out + '.stderr.txt'
    p = subprocess.Popen(cli + ['--serve', '--native', MODEL, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(stderr_path, 'w'), text=True, env=env)
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            break
        if time.time() - t0 > 600:
            raise RuntimeError('READY timeout')

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    rows = []
    for pr in PROMPTS:
        ids = tok.encode(pr)
        p.stdin.write('GEN %d temperature=0 seed=42 %s\n' % (args.gen, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died mid-run')
            if line.startswith('DONE '):
                parts = line.split()
                rows.append({'generated': int(parts[1]), 'dec_ms': float(parts[4]),
                             'reason': parts[5], 'accepted': int(parts[6]), 'offered': int(parts[7])})
                break
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()

    eng_stderr = stderr_path
    try:
        link = os.path.realpath('/tmp/inkengine_pool.stderr')
        if os.path.exists(link) and os.path.getsize(link) > 0:
            eng_stderr = link
    except Exception:
        pass

    # parse ALL segprof tables; rows are cumulative means keyed M:pipeline.
    # use the LAST table (most passes accumulated).
    segs = []
    cur = []
    in_table = False
    for line in open(eng_stderr, errors='replace'):
        if HDR_RE.search(line):
            if cur:
                segs = cur
            cur = []
            in_table = True
            continue
        m = ROW_RE.match(line)
        if m and in_table:
            cur.append({'ms': float(m.group(1)), 'M': int(m.group(2)), 'pipeline': m.group(3)})
        elif in_table and not line.startswith(' '):
            in_table = False
    if cur:
        segs = cur

    import collections
    bypipe = collections.defaultdict(dict)
    for s in segs:
        bypipe[s['pipeline']][s['M']] = s['ms']
    slopes = []
    for pipe, ms_by_m in bypipe.items():
        pts = sorted(ms_by_m.items())
        if len(pts) < 2:
            slopes.append({'pipeline': pipe, 'slope_ms_per_row': None, 'ms_by_m': {str(k): v for k, v in pts}})
            continue
        n = len(pts)
        sx = sum(x for x, _ in pts); sy = sum(y for _, y in pts)
        sxx = sum(x*x for x, _ in pts); sxy = sum(x*y for x, y in pts)
        den = n*sxx - sx*sx
        if den == 0:
            continue
        b = (n*sxy - sx*sy)/den
        a = (sy - b*sx)/n
        slopes.append({'pipeline': pipe, 'slope_ms_per_row': round(b, 3), 'intercept': round(a, 3),
                       'ms_by_m': {str(k): round(v, 3) for k, v in pts}})
    with_slope = [s for s in slopes if s['slope_ms_per_row'] is not None]
    with_slope.sort(key=lambda x: -x['slope_ms_per_row'])
    rest = [s for s in slopes if s['slope_ms_per_row'] is None]

    out = {
        'rows': rows,
        'n_segments': len(segs),
        'm_scaling': with_slope + rest,
        'note': 'slope = mean segment ms added per extra verify row. large positive slope owns marginal row cost. segments are per-barrier spans attributed to their FIRST pipeline; cross-check totals against 14ms/row before trusting small slopes.',
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print(f"done: {len(rows)}/{len(PROMPTS)} prompts, {len(segs)} segments, {len(with_slope)} pipelines with M-spread")
    for s in with_slope[:12]:
        print(f"  +{s['slope_ms_per_row']:6.2f}ms/row  {s['pipeline']}  {s['ms_by_m']}")


if __name__ == '__main__':
    main()
