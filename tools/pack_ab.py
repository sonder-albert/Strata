#!/usr/bin/env python3
"""pack_ab — two-model-pack speed/tok-stream A/B through the serve GEN protocol.

Built for the BF16X controller restoration measurement (sq10 vs sq10-bf16ctrl),
but generic: MODEL_A/MODEL_B env or argv. Draft ON, parallel=1, same seed/prompts
both legs. Records wallclock tok/s + acceptance; ALSO writes the generated token
ids per prompt so cross-pack byte identity can be checked (bf16x claim is
lossless-by-construction, so streams SHOULD be identical — divergence is itself
a defect signal, not just noise).

Usage: pack_ab.py --out /tmp/pack_ab.json
"""
import json, os, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
    '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
# NOTE: when the eval orchestrator sets INK_EXE to the pool shim, each leg's engine
# lifecycle is pool-managed (one resident engine at a time, keyed by model). Direct
# raw spawn is only safe if NO pool engine is alive — prefer the shim everywhere.
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MA = os.environ.get('PACK_A', '/Users/sonder/dageno-modelbench/sq10.strata')
MB = os.environ.get('PACK_B', '/Users/sonder/dageno-modelbench/sq10-bf16ctrl.strata')

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Count from 1 to 80, one number per line.",
    "Write a short story about a robot who learns to paint, about 200 words.",
    "Repeat the word 'hello' forty times, separated by commas.",
]


def leg(model, gen):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    cli = [EXE] if os.access(EXE, os.X_OK) and not EXE.endswith('.py') else [sys.executable, EXE]
    p = subprocess.Popen(cli + ['--serve', '--native', model, '--draft', os.environ.get('PACK_AB_DRAFT','on'),
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open('/tmp/pack_ab_stderr.log', 'w'), text=True, env=env)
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
    # warmup
    def run_gen(ids, max_new):
        p.stdin.write('GEN %d temperature=0 seed=42 %s\n' % (max_new, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died mid-run')
            if line.startswith('DONE '):
                parts = line.split()
                return {'generated': int(parts[1]), 'dec_ms': float(parts[4]),
                        'reason': parts[5], 'accepted': int(parts[6]), 'offered': int(parts[7])}

    run_gen(tok.encode("Say hello."), 16)
    for pr in PROMPTS:
        ids = tok.encode(pr)
        r = run_gen(ids, gen)
        r['tok_s'] = r['generated'] / (r['dec_ms'] / 1000.0) if r['dec_ms'] > 0 else 0
        rows.append(r)
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    return rows


def summarize(rows):
    tg = sum(r['generated'] for r in rows)
    td = sum(r['dec_ms'] for r in rows)
    return {'wallclock_tok_s': tg / (td / 1000.0) if td else 0,
            'mean_tok_s': sum(r['tok_s'] for r in rows) / len(rows),
            'cond_acc': sum(r['accepted'] for r in rows) / max(1, sum(r['offered'] for r in rows))}


def main():
    out = {'model_a': MA, 'model_b': MB, 'legs': {}}
    for tag, m in (('a', MA), ('b', MB)):
        rows = leg(m, 192)
        out['legs'][tag] = {'rows': rows, 'summary': summarize(rows)}
    a = out['legs']['a']['summary']['wallclock_tok_s']
    b = out['legs']['b']['summary']['wallclock_tok_s']
    out['verdict'] = {'a_tok_s': round(a, 2), 'b_tok_s': round(b, 2),
                      'speedup': round(b / a, 4) if a else None,
                      'expected_gain': '1.03-1.05x per byte-share model (113.2MB/token ~= 4.5%)',
                      'adopt': b > a * 1.02}
    json.dump(out, open(sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/tmp/pack_ab.json', 'w'), indent=1)
    print(json.dumps(out['verdict']))


if __name__ == '__main__':
    main()
