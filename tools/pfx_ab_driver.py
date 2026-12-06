#!/usr/bin/env python3
"""Prefix-cache activation A/B driver (CB-server v2 cut 4).

Why this exists (2026-12-07 audit): the 84-cb-activation prefixcache leg originally
used dspark_speedab, whose prompts are 10-80 tokens — far below the 512-token
cache-block boundary, so pfx_lookup can never fire and both arms measure the same
no-cache engine. A/B without firing evidence is vacuous (the q13/q47 lesson).
Additionally, speedab fires both identical rounds concurrently across 4 slots, so
even a long prompt would never hit: round-1 admissions run before round-0 completes
and exports. This driver is purpose-built:

  Phase A (prime): 3 requests sharing a ~600-token common prefix, fired SEQUENTIALLY
    on slot 0. Each completes prefill+decode and exports block-aligned state at
    boundary 512.
  Phase B (probe): 5 fresh requests with the SAME 600-token prefix but DISTINCT
    suffixes + distinct seeds, sequential. Cache ON arm: each admission imports the
    512-token boundary state (expect pfx_hits=5, prompt_ms collapses to the ~suffix
    prefill). OFF arm: full prefill every time.
  Phase C (byte-identity): token streams of the probe phase must be IDENTICAL
    across arms — cache reuse is a pure speed path. Divergence = correctness bug,
    blocks activation regardless of speed.

Gates reported:
  vacuous     — hits_on < n_probe (cache never fired even once) => measurement invalid
  byte_ident  — all probe token streams identical across arms
  speedup     — sum(prompt_ms_B) off / on, plus per-request medians

Usage:
  pfx_ab_driver.py --out /tmp/cbact_prefixcache.json [--model sq10.strata]
                   [--prefix-tokens 700] [--gen 48] [--exe PATH]
"""
import argparse, json, os, re, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lock

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'

# A fixed pseudo-random-but-deterministic token program. We avoid natural text here:
# the only thing the cache cares about is token id content, and a fully specified id
# stream removes the tokenizer as a confound (cp_ab_driver precedent). Values are
# clamped into the common BPE range; the exact ids are arbitrary but FIXED across arms.
def build_ids(prefix_tokens):
    ids = []
    x = 1234567
    while len(ids) < prefix_tokens:
        # xorshift32, mapped into [1000, 30000) — ordinary BPE tokens, no specials
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        ids.append(1000 + (x % 29000))
    return ids

def serve(model, pfx_on, extra_env=None, exe=EXE):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_PREFIX_CACHE'] = '1' if pfx_on else '0'
    if extra_env:
        env.update(extra_env)
    errlog = tempfile.NamedTemporaryFile(mode='w+', prefix='pfxab_stderr_', suffix='.log', delete=False)
    p = gpu_lock.popen([exe, '--serve', '--native', model, '--draft', 'off',
                        '--parallel', '1', '--max-context', '4096'],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=errlog, text=True, env=env)
    t0 = time.time()
    ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('READY '):
            ready = True
            break
    if not ready:
        try: p.kill()
        except Exception: pass
        raise RuntimeError('serve never became READY (pfx_on=%s)' % pfx_on)
    return p, errlog

def run_sequential(p, jobs):
    """jobs: list of (rid, ids, gen, seed). Fires strictly one-at-a-time (parallel=1 server)."""
    results = {}
    for rid, ids, gen, seed in jobs:
        p.stdin.write('GENERATE %s %d temperature=0 seed=%d %s\n' % (rid, gen, seed, ','.join(map(str, ids))))
        p.stdin.flush()
        toks = []
        meta = {}
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('serve stream ended mid-request %s' % rid)
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'T':
                toks.append(int(parts[-1]))
            elif parts[0] == 'DONE':
                # DONE rid generated prompt_len prompt_ms dec_ms reason drafts_accepted drafts_offered reused
                meta = {'generated': int(parts[2]), 'prompt_len': int(parts[3]),
                        'prompt_ms': float(parts[4]), 'dec_ms': float(parts[5]),
                        'reused': int(parts[9]) if len(parts) > 9 else -1}
                break
        results[rid] = {'tokens': toks, 'meta': meta}
    return results

def read_stats(p):
    p.stdin.write('STATS\n')
    p.stdin.flush()
    t0 = time.time()
    while time.time() - t0 < 10:
        line = p.stdout.readline()
        if line.startswith('STATS '):
            return line.strip()
    return ''

def quit_serve(p):
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush()
        p.wait(timeout=20)
    except Exception:
        p.kill()

def arm(model, pfx_on, prefix_ids, exe=EXE):
    p, errlog = serve(model, pfx_on, exe=exe)
    try:
        nprim, nprobe, gen = 3, 5, 48
        base_seed = 99
        prime_jobs = [('prime%d' % i, prefix_ids + [42, 42], gen, base_seed) for i in range(nprim)]
        probe_jobs = []
        for i in range(nprobe):
            # distinct suffix + distinct seed per probe: byte-identity is checked per-rid across arms,
            # not within an arm.
            suffix = [4200 + i, 7300 + i]
            probe_jobs.append(('probe%d' % i, prefix_ids + suffix, gen, base_seed))
        ra = run_sequential(p, prime_jobs)
        rb = run_sequential(p, probe_jobs)
        stats = read_stats(p)
    finally:
        quit_serve(p)
    witness = ''
    try:
        errlog.flush(); errlog.seek(0)
        witness = errlog.read()
        errlog.close()
    except Exception:
        pass
    m = dict(re.findall(r'(pfx_hits|pfx_misses|pfx_saves|pfx_tokens_saved|pfx_entries)=(\d+)', stats))
    counters = {k: int(v) for k, v in m.items()}
    return {'prime': ra, 'probe': rb, 'stats': stats, 'counters': counters,
            'witness': witness[:2000], 'stats_raw': stats[:4000]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--prefix-tokens', type=int, default=700,
                    help='common prefix length; MUST exceed 512 (pfx_block) for hits to be possible')
    ap.add_argument('--exe', default=EXE)
    args = ap.parse_args()

    if args.prefix_tokens < 600:
        print('REFUSING: prefix-tokens %d < 600 — hits require len > 512 boundary; '
              'a leg that cannot fire is vacuous by construction.' % args.prefix_tokens)
        sys.exit(2)

    prefix_ids = build_ids(args.prefix_tokens)
    print('prefix: %d tokens (first boundary hit at 512); priming 3, probing 5 sequential requests per arm' % len(prefix_ids))

    off = arm(args.model, False, prefix_ids, exe=args.exe)
    on = arm(args.model, True, prefix_ids, exe=args.exe)

    # byte-identity over probe phase
    ident, total, diverge = 0, 0, []
    for rid in on['probe']:
        total += 1
        a = off['probe'].get(rid, {}).get('tokens', [])
        b = on['probe'][rid]['tokens']
        if a == b:
            ident += 1
        else:
            fp = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            diverge.append({'rid': rid, 'first_diff': fp, 'len_a': len(a), 'len_b': len(b)})

    hits_on = on['counters'].get('pfx_hits', 0)
    hits_off = off['counters'].get('pfx_hits', 0)
    pm_off = [v['meta']['prompt_ms'] for v in off['probe'].values()]
    pm_on = [v['meta']['prompt_ms'] for v in on['probe'].values()]
    speedup = (sum(pm_off) / sum(pm_on)) if sum(pm_on) > 0 else 0.0
    reused_on = [v['meta']['reused'] for v in on['probe'].values()]

    report = {
        'bench': 'pfx_activation_ab',
        'model': args.model,
        'prefix_tokens': args.prefix_tokens,
        'byte_identical_probe_reqs': ident,
        'total_probe_reqs': total,
        'byte_identity': ident == total and not diverge,
        'divergences': diverge,
        'hits_on': hits_on, 'hits_off': hits_off,
        'counters_on': on['counters'], 'counters_off': off['counters'],
        'reused_tokens_on': reused_on,
        'prompt_ms_off': pm_off, 'prompt_ms_on': pm_on,
        'prompt_ms_sum_off': sum(pm_off), 'prompt_ms_sum_on': sum(pm_on),
        'prefill_speedup': speedup,
        'witness_on': on['witness'][:500],
        'vacuous': hits_on < 5,
    }
    print('RESULT pfx-ab: byte_identity=%s (%d/%d) hits_on=%d hits_off=%d reused_on=%s'
          % (report['byte_identity'], ident, total, hits_on, hits_off, reused_on))
    print('  prompt_ms off=%s on=%s speedup=%.2fx' % (['%.0f' % x for x in pm_off], ['%.0f' % x for x in pm_on], speedup))
    if report['vacuous']:
        print('VACUOUS: cache fired %d/5 probes — measurement invalid, do not gate on this run' % hits_on)
    if not report['byte_identity']:
        print('BYTE-DIVERGENCE: cache reuse changes outputs — activation BLOCKED regardless of speed')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=1)
        print('written:', args.out)
    sys.exit(0 if (report['byte_identity'] and not report['vacuous']) else 1)

if __name__ == '__main__':
    main()
