#!/usr/bin/env python3
"""DSpark promotion A/B: stock MTP vs distilled MTP, same target pack family.

Design:
- greedy spec decode is lossless => token streams MUST be byte-identical across
  the two packs (same target weights; only the MTP head differs). Divergence =
  correctness bug, blocks promotion regardless of speed.
- promotion evidence = drafts_accepted/drafts_offered per request (DONE 9-field)
  + end-to-end decode tok/s on identical mixed traffic.

Usage:
  dspark_speedab.py --a sq10.strata --b sq10-dsparkdistill.strata --out /tmp/distill_speedab.json
"""
import argparse, json, os, subprocess, sys, tempfile, time

import gpu_lock

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

def build_prompts(tok):
    out = []
    essay = 'Write a very detailed essay about the history of mathematics. '
    out.append(('essay', tok.encode(essay), 400))
    rep = 'The following is a repetitive pattern: abc abc ' + 'abc ' * 60
    out.append(('repeat', tok.encode(rep), 300))
    math_q = 'Solve step by step: A train travels 120 km in 1.5 hours, then 80 km in 45 minutes. What is its average speed for the whole journey? '
    out.append(('math', tok.encode(math_q), 500))
    code = 'Write a Python implementation of binary search with detailed comments. '
    out.append(('code', tok.encode(code), 350))
    return out

def run_pack(model, prompts, parallel=4, max_ctx=4096, extra_env=None, draft='on'):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    if extra_env:
        env.update(extra_env)
    # stderr must NOT go to DEVNULL: env-gated engine features (INK_QKVR_FUSE &co)
    # emit one-shot witness lines there, and a gate that cannot observe its own
    # activation is not a gate (vacuity lesson: q13/q47 audit 2026-11-30).
    errlog = tempfile.NamedTemporaryFile(mode='w+', prefix='speedab_stderr_', suffix='.log', delete=False)
    p = gpu_lock.popen([EXE, '--serve', '--native', model, '--draft', draft,
                        '--parallel', str(parallel), '--max-context', str(max_ctx)],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=errlog, text=True, env=env)
    t0 = time.time(); ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('READY '): ready = True; break
    if not ready:
        try: p.kill()
        except Exception: pass
        return None
    # replicate each prompt so every slot type gets traffic; two rounds of 4
    jobs = []
    for i in range(2):
        for name, ids, gen in prompts:
            jobs.append(('r%d_%s' % (i, name), ids, gen, name))
    outs, act, pend = {}, set(), list(jobs)
    meta = {}
    done = 0
    def submit(j):
        rid, ids, gen, _ = j
        p.stdin.write('GENERATE %s %d temperature=0 seed=99 %s\n' % (rid, gen, ','.join(map(str, ids))))
        p.stdin.flush()
    while pend and len(act) < parallel:
        j = pend.pop(0); submit(j); act.add(j[0])
    tstart = time.time()
    while done < len(jobs) and time.time() - tstart < 3000:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if parts and parts[0] == 'T':
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts and parts[0] == 'DONE' and len(parts) >= 9:
            rid = parts[1]
            # DONE rid generated prompt_len prompt_ms dec_ms reason drafts_accepted drafts_offered reused
            # indices: 0=DONE 1=rid 2=generated 3=prompt_len 4=prompt_ms 5=dec_ms
            # 6=reason 7=accepted 8=offered 9=reused.
            # (2026-12-01 audit: this was off-by-one — accepted read parts[6]=reason,
            # so int() raised, meta became parse_fail, and every speed/acceptance
            # number in the report was silently 0 while byte-identity still passed.
            # q47's first run was vacuous for exactly this reason.)
            try:
                meta[rid] = {
                    'generated': int(parts[2]), 'dec_ms': float(parts[5]),
                    'accepted': int(parts[7]), 'offered': int(parts[8]),
                }
            except Exception:
                meta[rid] = {'parse_fail': line.strip()[:100]}
            done += 1
            act.discard(rid)
            while pend and len(act) < parallel:
                j = pend.pop(0); submit(j); act.add(j[0])
    # STATS before QUIT: copy/ngram counters are the activation witness for
    # INK_COPY_PROP / ngram-mod legs. Without this the copyprop leg was vacuous
    # by construction (2026-12-07 audit: byte-identity passed and speeds were
    # equal because the feature never observably fired — or fired and was
    # invisible; either way the leg carried no information).
    stats_line = ''
    try:
        p.stdin.write('STATS\n'); p.stdin.flush()
        import select as _sel
        for _ in range(200):
            r, _, _ = _sel.select([p.stdout], [], [], 0.25)
            if not r:
                break
            line = p.stdout.readline()
            if line.startswith('STATS '):
                stats_line = line.strip()
                break
    except Exception:
        pass
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    # capture engine stderr for witness verification
    witness = ''
    try:
        errlog.flush()
        errlog.seek(0)
        witness = errlog.read()
        errlog.close()
    except Exception:
        pass
    stats_kv = {}
    if stats_line:
        for tokn in stats_line.split()[1:]:
            k2, _, v2 = tokn.partition('=')
            try:
                stats_kv[k2] = int(v2)
            except ValueError:
                stats_kv[k2] = v2
    return {'tokens': outs, 'meta': meta, 'stderr': witness, 'stderr_path': errlog.name,
            'stats': stats_kv}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--a-env', default='', help='comma-separated KEY=VAL pairs for leg A')
    ap.add_argument('--b-env', default='', help='comma-separated KEY=VAL pairs for leg B')
    ap.add_argument('--a-draft', default='on', help='draft mode for leg A (on/off)')
    ap.add_argument('--b-draft', default='on', help='draft mode for leg B (on/off)')
    ap.add_argument('--parallel', type=int, default=4, help='serve slots per leg (1 isolates merged-verify composition)')
    args = ap.parse_args()
    def parse_env(s):
        out = {}
        for kv in [x for x in s.split(',') if x.strip()]:
            k, _, v = kv.partition('=')
            out[k.strip()] = v
        return out
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    prompts = build_prompts(tok)
    def run_retry(model, env_kv, label, draft='on'):
        # transient startup contention (parallel queue legs racing the same GPU) can
        # cost the first READY window; one retry after a settle beats a vacuous INVALID.
        for attempt in range(2):
            r = run_pack(model, prompts, parallel=args.parallel, extra_env=env_kv, draft=draft)
            if r:
                return r
            print(f'{label} no-ready attempt {attempt + 1}; settling 45s before retry', flush=True)
            time.sleep(45)
        return None
    print('running A:', args.a, flush=True)
    ra = run_retry(args.a, parse_env(args.a_env), 'A', draft=args.a_draft)
    print('running B:', args.b, flush=True)
    rb = run_retry(args.b, parse_env(args.b_env), 'B', draft=args.b_draft)
    if not ra or not rb:
        print('ABORT: engine no-ready')
        sys.exit(1)
    # byte-identity gate
    ident, diverge = 0, {}
    for rid in ra['tokens']:
        ta, tb = ra['tokens'][rid], rb['tokens'].get(rid, [])
        if ta == tb:
            ident += 1
        else:
            n = min(len(ta), len(tb))
            d = next((i for i in range(n) if ta[i] != tb[i]), n)
            diverge[rid] = {'len_a': len(ta), 'len_b': len(tb), 'first_diff': d}
    # speed + acceptance
    def agg(m):
        acc = sum(v.get('accepted', 0) for v in m.values())
        off = sum(v.get('offered', 0) for v in m.values())
        gen = sum(v.get('generated', 0) for v in m.values())
        ms = sum(v.get('dec_ms', 0) for v in m.values())
        return {'accepted': acc, 'offered': off, 'acc_rate': acc / max(1, off),
                'tokens': gen, 'dec_ms': ms, 'tok_per_s': 1000.0 * gen / max(1.0, ms)}
    report = {
        'a': {'model': args.a, **agg(ra['meta']), 'engine_stats': ra.get('stats', {})},
        'b': {'model': args.b, **agg(rb['meta']), 'engine_stats': rb.get('stats', {})},
        'byte_identical_reqs': ident, 'total_reqs': len(ra['tokens']),
        'divergences': diverge,
        'stderr_a': ra.get('stderr', '')[-3000:], 'stderr_b': rb.get('stderr', '')[-3000:],
        'gate': {
            'byte_identity': ident == len(ra['tokens']) and not diverge,
            'speedup': None, 'acceptance_gain': None,
        }
    }
    # witness registry (2026-12-07): env-gated engine features emit a one-shot stderr
    # witness line on activation. An A/B whose active arm never emitted its witness was
    # measuring the control twice. Registry maps env-var prefix -> substring that MUST
    # appear in that arm's stderr when the var is truthy (not '0').
    WITNESS = {
        'INK_PASS_COMPOSER': 'PassComposer witness',
        'INK_PREFIX_CACHE': 'prefix cache witness',
        'INK_SPEC_PACK_REPAIR': 'pack-repair',
    }
    def witness_check(env_kv, stderr_text):
        missing = []
        for k, needle in WITNESS.items():
            v = (env_kv or {}).get(k)
            if v and v != '0' and needle not in stderr_text:
                missing.append(k)
        return missing
    report['witness_missing_a'] = witness_check(parse_env(args.a_env), ra.get('stderr', ''))
    report['witness_missing_b'] = witness_check(parse_env(args.b_env), rb.get('stderr', ''))
    if report['witness_missing_a'] or report['witness_missing_b']:
        print('WARNING: activation witness missing — a=%s b=%s (the arm may never have engaged its code path)'
              % (report['witness_missing_a'], report['witness_missing_b']), flush=True)
    # vacuity gate: if every DONE line failed to parse or no tokens were generated,
    # the speed/acceptance numbers are meaningless zeros — report loudly instead of
    # letting a downstream verdict consume them (iron rule: a gate that can't fail
    # is not a gate).
    parse_failures = sum(1 for v in list(ra['meta'].values()) + list(rb['meta'].values())
                         if 'parse_fail' in v)
    report['parse_failures'] = parse_failures
    report['vacuous'] = (parse_failures > 0
                         or report['a']['tokens'] == 0
                         or report['b']['tokens'] == 0
                         or bool(report['witness_missing_a'])
                         or bool(report['witness_missing_b']))
    if report['vacuous']:
        print('WARNING: vacuous measurement — parse_failures=%d tokens_a=%d tokens_b=%d'
              % (parse_failures, report['a']['tokens'], report['b']['tokens']), flush=True)
    if report['a']['tok_per_s'] > 0:
        report['gate']['speedup'] = report['b']['tok_per_s'] / report['a']['tok_per_s']
    report['gate']['acceptance_gain'] = report['b']['acc_rate'] - report['a']['acc_rate']
    txt = json.dumps(report, indent=1)
    print(txt)
    if args.out:
        open(args.out, 'w').write(txt)

if __name__ == '__main__':
    main()
