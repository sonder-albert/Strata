#!/usr/bin/env python3
"""D-cut long-context verrow collection leg (refdistance-acceptance-audit action item).

Question: does draft acceptance decay with absolute position once generation extends
past the calibration window (pos <= 540)? "Far, Not Just Long" (2612.03576) predicts
decay driven by reference DISTANCE beyond the drafter's effective range, not length.
Our dcut calibration (r* = 2) is only valid inside the observed window.

Traffic: NIAH-style filler documents (1-2K tokens) with a query that forces
generation over long context — retrieval dependency at controlled distances is the
proximity-law probe. Greedy decode, merged verify on, INK_VERROW_DUMP captures
per-row acceptance with plen/ctxlen fields (schema upgraded in the same wave).

Output verdict file: acceptance of offered i=0 rows bucketed by ctxlen/pos,
plus i-depth curve — direct input to the D-cut long-context go/no-go.

Usage: dcut_longctx_collect.py --out /tmp/dcut_longctx.json [--lengths 1024,1536,2048] [--gen 256]
"""
import argparse, json, os, select, subprocess, sys, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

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
    q = tok.encode('\n\nQuestion: What is the magic number mentioned in the document? Answer with just the number.\n\nAnswer:')
    return ids + q, pos + len(needle_ids)  # (prompt ids, needle END position = reference point)


def serve_collect(cases, out_verrow, gen=256, parallel=4, timecap=2400):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_VERROW_DUMP'] = out_verrow
    err = open(out_verrow + '.stderr.log', 'w')
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'on',
           '--parallel', str(parallel), '--max-context', '4096']
    _gpu_lock_obj = gpu_lock.acquire()
    try:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, env=env, bufsize=0)
        t0 = time.time()
        # Harness standard mode (see fg_probe_run.py for the full postmortem):
        # raw-fd select reads with REAL deadlines — blocking readline made every
        # timeout dead code; GENERATE <rid> pipelined dispatch — solo GEN pins
        # slot 0 and serial dispatch keeps n_active == 1, so merged verify (the
        # verrow rows' ride) NEVER composes and the leg silently produces nothing.
        _rbuf = b''
        def read_line(deadline_s, what):
            nonlocal _rbuf
            t_end = time.time() + deadline_s
            while time.time() < t_end:
                if b'\n' in _rbuf:
                    line, _rbuf = _rbuf.split(b'\n', 1)
                    return line.decode(errors='replace') + '\n'
                if p.poll() is not None:
                    raise RuntimeError('%s: engine/shim exited rc=%s (see %s)'
                                       % (what, p.returncode, out_verrow + '.stderr.log'))
                r, _, _ = select.select([p.stdout.fileno()], [], [], min(5.0, max(0.5, t_end - time.time())))
                if r:
                    chunk = os.read(p.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError('%s: stdout EOF (shim/pool dropped the session)' % what)
                    _rbuf += chunk
            return None
        while True:
            line = read_line(600 - (time.time() - t0), 'READY wait')
            if line is None:
                raise RuntimeError('READY timeout after %.0fs — shim/pool handshake wedged' % (time.time() - t0))
            if line.startswith('READY '):
                break
        done = 0
        t_start = time.time()
        next_dispatch = 0
        inflight = 0
        noise_budget = 6
        while done < len(cases):
            while next_dispatch < len(cases) and inflight < parallel:
                ids = cases[next_dispatch][0]
                p.stdin.write(('GENERATE r%d %d temperature=0 %s\n' % (next_dispatch, gen, ','.join(map(str, ids)))).encode())
                p.stdin.flush()
                next_dispatch += 1
                inflight += 1
            line = read_line(300, 'pipelined DONE wait (done=%d inflight=%d)' % (done, inflight))
            if line is None:
                print('[dcut-longctx] STALL: no output in 300s with %d in flight — aborting' % inflight, flush=True)
                break
            if line.startswith('DONE '):
                done += 1
                inflight -= 1
            elif line.startswith(('ERR', 'err')):
                raise RuntimeError('engine rejected the request: %s' % line.strip())
            elif noise_budget > 0 and not line.startswith('T '):
                noise_budget -= 1
                print('[dcut-longctx] noise: %s' % line.strip()[:120], flush=True)
            if time.time() - t_start > timecap:
                print('[dcut-longctx] timecap hit at %d/%d DONE' % (done, len(cases)), flush=True)
                break
        p.stdin.write(b'QUIT\n')
        p.stdin.flush()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
    finally:
        gpu_lock.release(_gpu_lock_obj)
    return done


def analyze(verrow_path, needle_ends):
    rows = []
    for ln in open(verrow_path):
        ln = ln.strip()
        if ln:
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    i0 = [r for r in rows if 'i' in r and r.get('i') == 0 and 'pos' in r]
    buckets = [(0, 512), (512, 1024), (1024, 1536), (1536, 2048), (2048, 4096)]
    out = {'by_pos_bucket': [], 'n_vf': sum(1 for r in rows if 'vf' in r)}
    for a, b in buckets:
        sel = [r for r in i0 if a <= r['pos'] < b]
        if sel:
            out['by_pos_bucket'].append({
                'lo': a, 'hi': b, 'n': len(sel),
                'acc': round(sum(r['ok'] for r in sel) / len(sel), 4),
                'margin_mean': round(sum(r.get('top1v', 0) - r.get('top2v', 0) for r in sel) / len(sel), 2)})
    # depth curve (offered rows only)
    depth = {}
    for r in rows:
        if 'i' in r and 'probe' not in r and r.get('draft', -1) != -1:
            depth.setdefault(r['i'], []).append(r['ok'])
    out['depth_acc'] = {str(k): round(sum(v) / len(v), 4) for k, v in sorted(depth.items())}
    out['depth_n'] = {str(k): len(v) for k, v in sorted(depth.items())}
    # decay verdict: acceptance in the deepest bucket vs the <=512 calibration window
    if len(out['by_pos_bucket']) >= 2:
        base = out['by_pos_bucket'][0]['acc']
        deep = out['by_pos_bucket'][-1]['acc']
        out['window_acc'] = base
        out['deep_acc'] = deep
        out['decay'] = round(base - deep, 4)
        out['verdict'] = ('DECAY-CONFIRMED (r* calibration window-limited)' if deep < base - 0.10
                          else 'NO-DECAY (proximity law not binding inside 4K ctx)')
    else:
        out['verdict'] = 'INCONCLUSIVE (insufficient bucket coverage)'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--lengths', default='1024,1536,2048')
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--parallel', type=int, default=4)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    cases, needle_ends = [], []
    magic = 42371
    for li, L in enumerate([int(x) for x in args.lengths.split(',')]):
        for depth in (0.3, 0.7):
            ids, ne = build_case(tok, L, depth, magic + li * 100 + int(depth * 10))
            cases.append((ids, ne))
            needle_ends.append(ne)
    verrow = args.out + '.verrow.jsonl'
    print('[dcut-longctx] serving %d long-context cases (lengths %s)' % (len(cases), args.lengths), flush=True)
    done = serve_collect(cases, verrow, gen=args.gen, parallel=args.parallel)
    print('[dcut-longctx] witness: %d/%d cases DONE' % (done, len(cases)), flush=True)
    res = analyze(verrow, needle_ends) if os.path.exists(verrow) else {'verdict': 'INCONCLUSIVE (no verrow)'}
    res['cases_done'] = done
    res['cases_total'] = len(cases)
    res['verrow'] = verrow
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('[dcut-longctx] verdict:', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
