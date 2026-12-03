#!/usr/bin/env python3
"""INK_MOE_FUSE controlled speed A/B (wave28d action C1).

Design notes:
- spec decode ON (draft on, greedy): the gu/dn barrier cost matters most in
  verify windows (M>1). gsm8k_eval runs draft off so it can't see this.
- solo GEN protocol (parallel=1): clean decode_ms per request, 9-field DONE.
- one warmup request per leg before timing (metal JIT + weight cache warm).
- same seed/prompts both legs; fused path is numerically different at the
  margin so streams may diverge slightly — metric is decode tok/s and
  drafts acceptance ratio, not byte identity.

Usage: moefuse_ab.py --out /tmp/moefuse_ab.json [--gen 256]
"""
import argparse, json, os, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
    '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
# pool-shim safety (2026-12-04 dual-engine hazard audit): when the orchestrator sets
# INK_EXE, go through the shim so the pool owns engine lifetime. Raw spawn races the
# resident engine that survives up to 10min after the previous shim leg detached.
ENVKEY = os.environ.get('AB_ENV_KEY', 'INK_MOE_FUSE')  # env-var parameterization (mma-verify-ab reuse)
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('MOEFUSE_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')

NATURAL = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
]
REPETITIVE = [
    "Count from 1 to 100, one number per line.",
    "Repeat the word 'hello' fifty times, separated by commas.",
]


def serve_leg(model, prompts, gen, fuse_on):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    if fuse_on:
        env[ENVKEY] = '1'
    else:
        env.pop(ENVKEY, None)
    cli = [EXE] if os.access(EXE, os.X_OK) and not EXE.endswith('.py') else [sys.executable, EXE]
    p = subprocess.Popen(cli + ['--serve', '--native', model, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open('/tmp/inkengine_moefuse.stderr', 'w'), text=True, env=env)
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            break
        if time.time() - t0 > 600:
            raise RuntimeError('READY timeout')

    def run_gen(ids, max_new):
        p.stdin.write('GEN %d temperature=0 seed=42 %s\n' % (max_new, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died mid-run')
            if line.startswith('DONE '):
                parts = line.split()
                # DONE generated prompt_len prompt_ms dec_ms reason accepted offered reused
                return {'generated': int(parts[1]), 'prompt_ms': float(parts[3]),
                        'dec_ms': float(parts[4]), 'reason': parts[5],
                        'accepted': int(parts[6]), 'offered': int(parts[7])}

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    # warmup (not timed)
    warm_ids = tok.encode("Say hello.")
    run_gen(warm_ids, 16)

    rows = []
    for pr in prompts:
        ids = tok.encode(pr)
        r = run_gen(ids, gen)
        r['tok_s'] = r['generated'] / (r['dec_ms'] / 1000.0) if r['dec_ms'] > 0 else 0.0
        rows.append(r)
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    return rows


def summarize(rows):
    n = len(rows)
    agg = {
        'mean_tok_s': sum(r['tok_s'] for r in rows) / n,
        'total_generated': sum(r['generated'] for r in rows),
        'total_dec_ms': sum(r['dec_ms'] for r in rows),
        'accepted': sum(r['accepted'] for r in rows),
        'offered': sum(r['offered'] for r in rows),
    }
    agg['wallclock_tok_s'] = agg['total_generated'] / (agg['total_dec_ms'] / 1000.0)
    agg['cond_acc'] = agg['accepted'] / max(1, agg['offered'])
    agg['coverage'] = agg['accepted'] / max(1, agg['total_generated'])
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', type=int, default=256)
    args = ap.parse_args()

    prompts = NATURAL + REPETITIVE
    out = {'model': MODEL, 'gen': args.gen, 'legs': {}}
    for tag, fuse in (('fuseoff', False), ('fuseon', True)):
        rows = serve_leg(MODEL, prompts, args.gen, fuse)
        out['legs'][tag] = {'rows': rows, 'summary': summarize(rows)}

    a = out['legs']['fuseoff']['summary']['wallclock_tok_s']
    b = out['legs']['fuseon']['summary']['wallclock_tok_s']
    out['verdict'] = {
        'fuseoff_tok_s': round(a, 2), 'fuseon_tok_s': round(b, 2),
        'speedup': round(b / a, 4) if a else None,
        'adopt': b > a * 1.02,  # adopt only if >2% real gain
    }
    json.dump(out, open(args.out, 'w'), indent=1)
    print(json.dumps(out['verdict']))


if __name__ == '__main__':
    main()
