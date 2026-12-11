#!/usr/bin/env python3
"""Byte-divergence margin probe: noise-flip vs corruption discriminator.

Runs ONE prompt (the diverging 'essay' prompt from dspark_speedab) twice:
  leg ON  : draft on,  INK_VERROW_DUMP captures per-verify-row top1/top2 margins
  leg OFF : draft off
Then locates the first byte divergence position and reports the margin
distribution of verify rows near it. Interpretation:
  - reject rows in the divergence cycle with TINY margins (~<1.0 candval):
    numeric near-tie flip => spec decisions remain exact-greedy of the verify
    pass's own numerics; divergence vs the width-1 GEMV path is expected
    float reduction-order noise, not state corruption.
  - LARGE margins / missing rows near divergence: residual rollback defect.

Output: <out> json summary.
"""
import argparse, json, os, subprocess, sys, tempfile, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'


def serve_once(model, ids, gen, draft, verrow=None, timeout=600, parallel=1):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    errname = tempfile.mktemp(prefix='bmp_err_', suffix='.log')
    err = open(errname, 'w')
    if verrow:
        env['INK_VERROW_DUMP'] = verrow
        env['STRATA_INK_NO_AMAX'] = '1'
    p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', draft,
                          '--parallel', str(parallel), '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY: ' + open(errname).read()[-400:])
        if line.startswith('READY '):
            break
    p.stdin.write('GENERATE r0 %d temperature=0 seed=99 %s\n' % (gen, ','.join(map(str, ids))))
    p.stdin.flush()
    toks = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            break
        parts = line.split()
        if parts and parts[0] == 'T' and len(parts) >= 3:
            toks.append(int(parts[2]))
        elif parts and parts[0] == 'DONE':
            break
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()
    err.close()
    return toks, errname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/Users/sonder/dageno-modelbench/sq10.strata')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', type=int, default=400)
    ap.add_argument('--parallel', type=int, default=1)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    ids = tok.encode('Write a very detailed essay about the history of mathematics. ')

    verrow = args.out + '.verrow.jsonl'
    if os.path.exists(verrow):
        os.unlink(verrow)
    on_toks, _ = serve_once(args.model, ids, args.gen, 'on', verrow=verrow, parallel=args.parallel)
    off_toks, _ = serve_once(args.model, ids, args.gen, 'off', parallel=args.parallel)

    n = min(len(on_toks), len(off_toks))
    first_diff = next((i for i in range(n) if on_toks[i] != off_toks[i]), None)

    rows = []
    if os.path.exists(verrow):
        for line in open(verrow):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    vr = [r for r in rows if r.get('top1v') is not None and r.get('pos') is not None]

    near = []
    if first_diff is not None and vr:
        lo, hi = max(0, first_diff - 16), first_diff + 16
        near = sorted(({'pos': r['pos'], 'i': r.get('i'), 'ok': r.get('ok'),
                        'margin': round(float(r['top1v']) - float(r['top2v']), 4)}
                       for r in vr if lo <= r['pos'] <= hi), key=lambda x: x['pos'])
    margins_all = sorted(float(r['top1v']) - float(r['top2v']) for r in vr)
    out = {
        'first_diff': first_diff,
        'len_on': len(on_toks), 'len_off': len(off_toks),
        'verrow_rows': len(vr),
        'margin_p05': margins_all[len(margins_all)//20] if margins_all else None,
        'margin_p50': margins_all[len(margins_all)//2] if margins_all else None,
        'near_rows': near,
        'verdict_hint': ('tiny-margin flip (numeric noise, expected under width-dependent reduction)'
                         if any(abs(r['margin']) < 1.0 and r['ok'] is False for r in near)
                         else 'large-margin or missing rows near divergence — investigate residual corruption')
                        if first_diff is not None else 'no divergence in this run',
    }
    json.dump(out, open(args.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
