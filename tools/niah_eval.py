#!/usr/bin/env python3
"""Needle-in-a-haystack long-context eval over the GEN protocol.

Tier-1 bench item (bench-coverage-plan): exercises the KV path at lengths the
short gsm8k/humaneval harnesses never touch — specifically the SWA/global
attention split, the fp8 KV cache error accumulation over distance, and the
ring-wrap boundary at swa_ring=1024.

Design: fixed needle "The magic number is <N>." planted at controlled depths
in a filler document of controlled length; query asks for the number. Greedy
decode, exact-match scoring. Matrix: length x depth, one seed per cell
(cheap mode) — the goal is regression detection, not leaderboard precision.

Usage:
  niah_eval.py [--model PATH] [--out /tmp/niah.json] [--lengths 512,1024,2048,4096]
               [--depths 0.1,0.5,0.9] [--parallel 4] [--kv fp8]
"""
import argparse, json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('NIAH_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')

FILLER = ('The archive contains records of ordinary events. Ships arrived and departed, '
          'ledgers were balanced, letters were copied into the register. ')

def build_case(tok, length, depth, magic):
    needle = 'The magic number is %d. ' % magic
    filler_ids = []
    while len(filler_ids) < length:
        filler_ids += tok.encode(FILLER)
    filler_ids = filler_ids[:length]
    needle_ids = tok.encode(needle)
    pos = int(depth * (length - len(needle_ids) - 32))
    pos = max(0, pos)
    ids = filler_ids[:pos] + needle_ids + filler_ids[pos:]
    query = tok.encode(' Question: What is the magic number? Answer with digits only. Answer:')
    return ids + query, str(magic)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--out', default='/tmp/niah.json')
    ap.add_argument('--lengths', default='512,1024,2048,4096')
    ap.add_argument('--depths', default='0.1,0.5,0.9')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--kv', default='')
    ap.add_argument('--max-context', type=int, default=8192)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    lengths = [int(x) for x in args.lengths.split(',')]
    depths = [float(x) for x in args.depths.split(',')]

    cases = []
    magic = 41850
    for L in lengths:
        for d in depths:
            magic += 137
            ids, ans = build_case(tok, L, d, magic)
            if len(ids) + 32 > args.max_context:
                print('skip len %d depth %.1f: prompt %d exceeds ctx' % (L, d, len(ids)))
                continue
            cases.append(('L%d_D%02d' % (L, int(d * 100)), ids, ans, L, d))

    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    cmd = [EXE, '--serve', '--native', args.model, '--draft', 'off',
           '--parallel', str(args.parallel), '--max-context', str(args.max_context)]
    if args.kv:
        cmd += ['--kv', args.kv]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time(); ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('READY '): ready = True; break
    if not ready:
        print('NO-READY'); sys.exit(1)

    outs, act, pend = {}, set(), list(cases)
    done = 0
    def submit(j):
        rid, ids, ans, L, d = j
        p.stdin.write('GENERATE n_%s 24 temperature=0 seed=1 %s\n' % (rid, ','.join(map(str, ids))))
        p.stdin.flush()
    while pend and len(act) < args.parallel:
        j = pend.pop(0); submit(j); act.add(j[0])
    tstart = time.time()
    while done < len(cases) and time.time() - tstart < 7200:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if parts and parts[0] == 'T' and parts[1].startswith('n_'):
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts and parts[0] == 'DONE' and len(parts) > 1 and parts[1].startswith('n_'):
            done += 1
            act.discard(parts[1][2:] if False else parts[1])
            # rid in stream includes the n_ prefix consistently
            while pend and len(act) < args.parallel:
                j = pend.pop(0); submit(j); act.add(j[0])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()

    cells = []
    npass = 0
    for rid, ids, ans, L, d in cases:
        key = 'n_' + rid
        toks = outs.get(key, [])
        text = tok.decode(toks)
        import re
        m = re.search(r'\d+', text)
        got = m.group(0) if m else ''
        ok = (got == ans)
        npass += 1 if ok else 0
        cells.append({'length': L, 'depth': d, 'expected': ans, 'got': got,
                      'pass': ok, 'raw': text[:80]})
    report = {'model': args.model, 'kv': args.kv or 'fp16', 'pass': npass, 'total': len(cells), 'cells': cells}
    json.dump(report, open(args.out, 'w'), indent=1)
    print('NIAH: %d/%d pass' % (npass, len(cells)))
    for c in cells:
        print('  L%d D%.1f: %s (exp %s got %s)' % (c['length'], c['depth'], 'PASS' if c['pass'] else 'FAIL', c['expected'], c['got']))

if __name__ == '__main__':
    main()
