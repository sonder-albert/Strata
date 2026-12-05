#!/usr/bin/env python3
"""EMAK adaptive-k A/B: does acceptance-EMA chain-depth adaptation beat fixed
tiers and fixed k=7 on mixed prose/code traffic?

Design (wave30 Bergach 2611.29092 port validation):
- greedy spec decode is lossless => token streams MUST be byte-identical across
  all three legs (same model, same prompts, same seeds). Divergence = correctness
  bug in the EMAK path, blocks adoption regardless of speed.
- legs: (a) baseline tiered default, (b) fixed INK_SPEC_ND=7 (Bergach's regression
  control: expected fast on code, degraded on prose), (c) INK_SPEC_EMAK=1 adaptive.
- witness gate: leg (c) MUST emit the EMAK witness line on engine stderr or the
  leg is vacuous and the whole run is invalid (anti-vacuity rule).
- metrics: per-prompt-class decode tok/s (prose=essay+repeat, code=code+math),
  drafts_accepted/offered ratio, end-to-end wall time.

Usage: emak_speedab.py --model sq10-dsparkdistill.strata --out /tmp/emak_ab.json
"""
import argparse, json, os, subprocess, sys, time

import gpu_lock

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

def build_prompts(tok):
    out = []
    essay = 'Write a very detailed essay about the history of mathematics. '
    out.append(('essay', tok.encode(essay), 400, 'prose'))
    rep = 'The following is a repetitive pattern: abc abc ' + 'abc ' * 60
    out.append(('repeat', tok.encode(rep), 300, 'prose'))
    math_q = 'Solve step by step: A train travels 120 km in 1.5 hours, then 80 km in 45 minutes. What is its average speed for the whole journey? '
    out.append(('math', tok.encode(math_q), 500, 'code'))
    code = 'Write a Python implementation of binary search with detailed comments. '
    out.append(('code', tok.encode(code), 350, 'code'))
    return out

def run_leg(model, prompts, extra_env, parallel=4, max_ctx=4096):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env.update(extra_env)
    stderr_path = '/tmp/emak_engine_%s.stderr' % (extra_env.get('LEGNAME', 'x'))
    sf = open(stderr_path, 'w')
    p = gpu_lock.popen([EXE, '--serve', '--native', model, '--draft', 'on',
                        '--parallel', str(parallel), '--max-context', str(max_ctx)],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=sf, text=True, env=env)
    t0 = time.time(); ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('READY '): ready = True; break
    if not ready:
        try: p.kill()
        except Exception: pass
        sf.close()
        return None
    jobs = []
    for i in range(2):
        for name, ids, gen, cls in prompts:
            jobs.append(('r%d_%s' % (i, name), ids, gen, cls))
    outs, act, pend = {}, set(), list(jobs)
    meta = {}
    done = 0
    tstart = time.time()
    def submit(j):
        rid, ids, gen, _ = j
        p.stdin.write('GENERATE %s %d temperature=0 seed=99 %s\n' % (rid, gen, ','.join(map(str, ids))))
        p.stdin.flush()
    while pend and len(act) < parallel:
        j = pend.pop(0); submit(j); act.add(j[0])
    while done < len(jobs) and time.time() - tstart < 5400:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if not parts: continue
        if parts[0] == 'T' and len(parts) >= 3:
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == 'DONE' and len(parts) >= 9:
            rid = parts[1]
            try:
                meta[rid] = dict(gen=int(parts[2]), plen=int(parts[3]),
                                 pms=float(parts[4]), dms=float(parts[5]),
                                 dacc=int(parts[7]), doff=int(parts[8]))
            except Exception:
                pass
            done += 1
            act.discard(rid)
            while pend and len(act) < parallel:
                j = pend.pop(0); submit(j); act.add(j[0])
    wall = time.time() - tstart
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        try: p.kill()
        except Exception: pass
    sf.close()
    # per-class tok/s
    cls_tok, cls_ms = {}, {}
    for rid, m in meta.items():
        cls = next((c for _, _, _, c in [j for j in jobs if j[0] == rid]), None)
        if cls is None:
            base = rid.split('_', 1)[1] if '_' in rid else rid
            cls = dict(essay='prose', repeat='prose', math='code', code='code').get(base, 'prose')
        if m['dms'] > 0:
            cls_tok.setdefault(cls, 0)
            cls_ms.setdefault(cls, 0.0)
            cls_tok[cls] += m['gen']
            cls_ms[cls] += m['dms']
    speed = {c: (cls_tok[c] / (cls_ms[c] / 1000.0)) for c in cls_tok}
    dacc = sum(m['dacc'] for m in meta.values())
    doff = sum(m['doff'] for m in meta.values())
    return dict(tokens=outs, meta=meta, wall_s=wall, speed=speed,
                dacc=dacc, doff=doff, stderr_path=stderr_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='/tmp/emak_ab.json')
    args = ap.parse_args()
    sys.path.insert(0, TOKD)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    prompts = build_prompts(tok)

    legs = [
        # merged-path legs (parallel=4): EMAK's main leverage per Singer's caveat
        ('baseline', {'LEGNAME': 'baseline'}, 4),
        ('fixed7',   {'LEGNAME': 'fixed7', 'INK_SPEC_ND': '7'}, 4),
        ('emak',     {'LEGNAME': 'emak', 'INK_SPEC_EMAK': '1'}, 4),
        # solo-path legs (parallel=1): fixed-length fused tree step dominates;
        # EMAK expected near-zero leverage here — measured separately so the
        # merged benefit is not diluted
        ('emak_solo',  {'LEGNAME': 'emak_solo', 'INK_SPEC_EMAK': '1'}, 1),
        ('base_solo',  {'LEGNAME': 'base_solo'}, 1),
    ]
    results = {}
    for name, env, par in legs:
        print('leg %s start %s' % (name, time.strftime('%H:%M:%S')), flush=True)
        r = run_leg(args.model, prompts, env, parallel=par)
        if r is None:
            print('leg %s FAILED to start' % name)
            results[name] = None
            continue
        results[name] = r
        print('leg %s done wall=%.0fs speed=%s acc=%d/%d' % (name, r['wall_s'], r['speed'], r['dacc'], r['doff']), flush=True)

    # byte-identity gate
    ref = results.get('baseline')
    verdict = {'byte_identical': None, 'emak_witness': None}
    if ref and results.get('emak') and results.get('fixed7'):
        same = all(results[l]['tokens'].get(rid) == ref['tokens'].get(rid)
                   for l in ('emak', 'fixed7') for rid in ref['tokens'])
        verdict['byte_identical'] = bool(same)
        if results.get('emak_solo') and results.get('base_solo'):
            verdict['byte_identical_solo'] = all(
                results['emak_solo']['tokens'].get(rid) == results['base_solo']['tokens'].get(rid)
                for rid in results['base_solo']['tokens'])
        try:
            st = open(results['emak']['stderr_path']).read()
            verdict['emak_witness'] = 'EMAK' in st or 'emak' in st
        except Exception:
            verdict['emak_witness'] = False
    slim = {k: (None if v is None else dict(wall_s=v['wall_s'], speed=v['speed'],
            dacc=v['dacc'], doff=v['doff'], nreq=len(v['meta']))) for k, v in results.items()}
    out = dict(verdict=verdict, legs=slim, model=args.model, ts=time.time())
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('RESULT written', args.out)
    print(json.dumps(out, indent=1)[:1200])

if __name__ == '__main__':
    main()
