#!/usr/bin/env python3
"""fwdM anatomy probe: how does wall/gpu ratio evolve with forward batch M?

Drives single-slot prefill chunks of size M (contiguous positions, mimicking
a prompt prefill) through the GEN serve protocol and records the INK_TIMELINE
frames. The M=32/33 cliff measured in tl_collect (gpu/wall 98% -> 20%) decides
whether CB-server wide parallelism is viable; this probe pins the cliff shape
and — via the sub-ms enc time — tests the chunked-commit hypothesis.

Cheap: no generation, 8 chunk sizes x 3 repeats of a single forward each.
"""
import json, os, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
                     '/Users/sonder/dageno-modelbench/strata-fork/tools/ink_shim.py')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('FWD_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TL = os.environ.get('INK_TIMELINE', '/tmp/tl_fwdm.jsonl')

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    # fresh timeline file
    if os.path.exists(TL):
        os.unlink(TL)

    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_TIMELINE'] = TL
    cli = [EXE] if os.access(EXE, os.X_OK) else [sys.executable, EXE]
    stderr_path = args.out + '.stderr.txt'
    p = subprocess.Popen(cli + ['--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '8192'],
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
    base = tok.encode('The quick brown fox jumps over the lazy dog. ' * 300)

    # one GEN per chunk size: prompt length M+1 so the prefill chunk is exactly M
    # (the serve path chunks prefill; single-token gen appended to close the request)
    for rep in range(3):
        for M in (1, 8, 16, 32, 33, 48, 64, 128):
            ids = base[:M + 1]
            if len(ids) < M + 1:
                ids = (ids * ((M + 1) // len(ids) + 1))[:M + 1]
            p.stdin.write('GENERATE a%d_%d 1 temperature=0 seed=1 %s\n' % (rep, M, ','.join(map(str, ids))))
            p.stdin.flush()
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError('engine died mid-run')
                if line.startswith('DONE '):
                    break
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()

    frames = []
    if os.path.exists(TL):
        for line in open(TL):
            try:
                frames.append(json.loads(line))
            except Exception:
                pass
    by_m = {}
    for f in frames:
        if f.get('ev') != 'fwd':
            continue
        m = f.get('m', 0)
        by_m.setdefault(m, []).append(f)
    rows = []
    for m in sorted(by_m):
        fs = by_m[m]
        w = sum(f['wall_ms'] for f in fs) / len(fs)
        g = sum(f['gpu_ms'] for f in fs) / len(fs)
        e = sum(f.get('enc_ms', 0) for f in fs) / len(fs)
        rows.append({'m': m, 'n': len(fs), 'wall_ms': round(w, 2), 'gpu_ms': round(g, 2),
                     'enc_ms': round(e, 3), 'gpu_frac': round(g / max(w, 1e-9), 3)})
    verdict = 'CLIFF-CONFIRMED' if any(r['m'] >= 33 and r['gpu_frac'] < 0.6 for r in rows) and \
              all(r['gpu_frac'] > 0.8 for r in rows if r['m'] <= 32) else 'NO-CLEAN-CLIFF'
    out = {'rows': rows, 'verdict': verdict, 'frames': len(frames)}
    json.dump(out, open(args.out, 'w'), indent=1)
    print(json.dumps(out)[:300])

if __name__ == '__main__':
    main()
