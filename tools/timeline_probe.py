#!/usr/bin/env python3
"""INK_TIMELINE probe — capture per-pipeline verify-window segment timing.

Purpose: the T4 single-sync / concurrent-encoder design needs quantified
sync-bubble evidence BEFORE implementation. INK_TIMELINE=1 makes the engine
emit aggregated per-pipeline segment timings on tree verify passes
(M in 2..32, compute_logits) to stderr every 8 passes. This probe drives a
small mixed workload through the GEN serve protocol with drafting ON (so
verify rows actually occur), then parses the [ink TIMELINE] tables into JSON.

Usage: timeline_probe.py --out /tmp/timeline_probe.json [--gen 192]

The probe is cheap (~3-5min): 6 prompts x 192 tokens, parallel=1 for clean
attribution. It is NOT a speed benchmark; tok/s is recorded only as context.

Serve access goes through INK_EXE (the pool shim) when the orchestrator sets
it — NEVER spawn the raw engine directly: the pool may hold a resident engine
and two weight-loading processes are a machine-level hazard. Engine stderr
(where INK_TIMELINE tables are written) is read back through the pool's
per-engine stderr file (/tmp/inkengine_pool.stderr symlink).
"""
import argparse, json, os, re, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
                     '/Users/sonder/dageno-modelbench/strata-fork/tools/ink_shim.py')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('TIMELINE_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Count from 1 to 100, one number per line.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Repeat the word 'hello' fifty times, separated by commas.",
]

SEG_RE = re.compile(r'^\s+([\d.]+)\s+([TL]\d+:.+)\s+\(x([\d.]+)/pass\)\s*$')
HDR_RE = re.compile(r'\[ink TIMELINE\] tree pass segment ms \(total ~([\d.]+)ms, n=(\d+) passes\):')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', type=int, default=192)
    args = ap.parse_args()

    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_TIMELINE'] = '1'
    # shim path is a python script; raw binary would be executed directly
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

    # parse the last TIMELINE table from the ENGINE stderr (pool per-engine file),
    # falling back to the shim's own stderr capture.
    eng_stderr = stderr_path
    try:
        link = os.path.realpath('/tmp/inkengine_pool.stderr')
        if os.path.exists(link) and os.path.getsize(link) > 0:
            eng_stderr = link
    except Exception:
        pass
    tables = []
    cur = None
    for line in open(eng_stderr, errors='replace'):
        m = HDR_RE.search(line)
        if m:
            if cur:
                tables.append(cur)
            cur = {'total_ms': float(m.group(1)), 'n_passes': int(m.group(2)), 'segments': []}
            continue
        m = SEG_RE.match(line)
        if m and cur is not None:
            cur['segments'].append({'ms': float(m.group(1)), 'pipeline': m.group(2).strip(),
                                    'per_pass': float(m.group(3))})
    if cur:
        tables.append(cur)

    out = {
        'model': MODEL, 'gen': args.gen, 'rows': rows,
        'wall_s': round(time.time() - t0, 1),
        'timeline_tables': len(tables),
        'timeline_last': tables[-1] if tables else None,
        'stderr_path': stderr_path,
    }
    json.dump(out, open(args.out, 'w'), indent=1)
    if tables:
        top = tables[-1]['segments'][:5]
        print(json.dumps({'tables': len(tables), 'top5': top, 'total_ms': tables[-1]['total_ms']}, indent=1))
    else:
        print(json.dumps({'tables': 0, 'warning': 'no TIMELINE tables parsed — verify rows may not have occurred'}))


if __name__ == '__main__':
    main()
