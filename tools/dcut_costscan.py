#!/usr/bin/env python3
"""dcut_costscan.py — solo-chain verify cost scan, the D-cut pre-registration gate's
missing measurement (dcut-port-spec.md §5, dcut-implementation.md "待 GPU 项 #1").

Question: verify_ms[r] for a SOLO chain (one slot, depth r = nd chain rows + 1 anchor),
r = 1..7. The q53 vf capture answered a different question: those vf lines are
merged-verify forwards with rows 8-10 (batched depth) whose least-squares fit
extrapolates to NEGATIVE cost at solo depth 1 — the cost-table shape is the one
number the offline replay gate cannot guess, and it decides whether D-cut wins or
loses (verdict matrix flips sign between the ratio and linear cost models).

Design (no engine changes — existing observability only):
  - one engine process per depth, INK_SPEC_ND=r flat-caps the solo chain
    (ink_serve.h:2245 — spec_nd_cap is the chain cap on the solo path)
  - --parallel 1 + serial submission: exactly one active request at a time, so
    every spec step takes the solo chain path (ink_serve.h:2090 n_active==1)
  - INK_PASSLOG=<file> (ink_metal_runner.h:4058): every forward_batch pass writes
    seq,M,is_tree,compute_logits,gpu_ms where gpu_ms is the whole-graph GPU time
    (run_graph returns cb.GPUEndTime-GPUStartTime, mtl_rt.mm:530). Verify forwards
    in a depth-r run carry exactly M = r+1 rows; the dspark draft forward does NOT
    go through forward_batch (own run_graph, ink_metal_runner.h:4550) so the log
    is verify-pure for the depths we filter on.
  - filter: M == r+1 AND compute_logits == 1. End-of-generation clamped cycles
    (fewer rows remaining) carry M < r+1 and are excluded — they cannot pollute
    other depths because each depth is a separate process.
  - prompts are ~30-90 tokens (gsm8k-style), well above the max M=8: the coalesced
    final prefill chunk carries M ~= plen > 8, so prefill can never land inside the
    verify filter window.
  - warmup: the first WARMUP filtered entries per depth run are dropped (first-use
    pipeline compilation) — the depth loop iterates processes so each depth pays
    its own warmup.
  - the chain path must actually be REACHED. Two production flavors, scanned separately:
      logits (default): temperature=0.6 — greedy() false, so the beam-tree / ngram /
        copy steps (all greedy-gated, ink_serve.h:2101/2144) never fire and every spec
        step falls through to the chain draft + batch verify. Verify cost = the full
        per-row logits path, which is what production gsm8k-eval traffic (temp 0.6)
        actually pays — the flavor the pre-registered A/B leg runs.
      amax (--flavor amax): temperature=0 + STRATA_INK_SPEC=block (the documented
        measurement switch, ink_serve.h:848 — greedy uses linear block drafting +
        batch verify instead of the beam tree) + INK_NGRAM_MOD=0 (default-on ngram
        preemption off, ink_serve.h:839). Verify cost = fused unembed+argmax rows.
  - INK_SPEC_DCUT explicitly '0': the scan measures the FIXED-depth counterfactual
    cost surface; D-cut off also keeps the Top-1 argmax kernel pair (production
    default) — the margins question is settled separately.

Output JSON: per depth mean/median/p10/p90/n of gpu_ms after warmup trim,
monotonicity check (deeper must not be cheaper — violations ANNOTATED, not
silently clamped, because a real inversion would be a measurement or scheduler
finding), plus the derived ratios table the replay can drop in.

GPU cost estimate: 7 depths x (1 warmup request + N_PROMPTS measurement requests)
x ~30-80 verify cycles x ~40-150ms = roughly 10-25 min total, serial in one leg.

Usage:
  python3 dcut_costscan.py --out /tmp/dcut_costscan.json       [--depths 1,2,3,4,5,6,7] [--prompts 8] [--gen 96] [--warmup-cycles 5]
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

# gsm8k-style short reasoning prompts (30-90 tokens each): long enough that the
# coalesced final prefill chunk carries M ~= plen >> 8 (never inside the verify
# M filter), short enough to keep prefill cost negligible.
PROMPTS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Think step by step.",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn? Think step by step.",
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take? Think step by step.",
    "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make? Think step by step.",
    "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week? Think step by step.",
    "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her chickens another 25 cups of feed. How many cups of feed does she give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens? Think step by step.",
    "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Think step by step.",
    "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep? Think step by step.",
    "Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How long does it take to download the file? Think step by step.",
    "John drives for 3 hours at a speed of 60 mph and then turns around because he realizes he forgot something very important at home. He tries to get home in 4 hours but spends the first 2 hours in standstill traffic. He spends the next half-hour driving at a speed of 30mph, before being able to drive the remaining time of the 4 hours at 80 mph. How far is he from home at the end of those 4 hours? Think step by step.",
]


def run_depth(depth, ids_list, passlog, gen, warmup_cycles, timecap, flavor):
    """One engine process at INK_SPEC_ND=depth; returns filtered verify gpu_ms list."""
    if os.path.exists(passlog):
        os.remove(passlog)
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_PASSLOG'] = passlog
    env['INK_SPEC_ND'] = str(depth)
    env['INK_SPEC_DCUT'] = '0'      # fixed-depth counterfactual surface; Top-1 kernel pair
    env.pop('INK_SPEC_DCUT_CONST', None)
    env.pop('INK_SPEC_EMAK', None)  # no adaptive depth source may interfere
    if flavor == 'amax':
        # greedy chain: measurement switch off the beam tree, ngram preemption off.
        env['STRATA_INK_SPEC'] = 'block'
        env['INK_NGRAM_MOD'] = '0'
        sample_kv = 'seed=42'
    else:
        # sampled production traffic: greedy() false -> tree/ngram/copy steps never
        # fire, every spec step is chain draft + full-logits batch verify.
        env.pop('STRATA_INK_SPEC', None)
        env.pop('INK_NGRAM_MOD', None)
        sample_kv = 'temperature=0.6 seed=42'
    err = open(passlog + '.stderr.log', 'w')
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'on',
           '--parallel', '1', '--max-context', '4096']
    rows_out = []
    try:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, env=env)
        t0 = time.time()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died before READY (depth %d)' % depth)
            if line.startswith('READY '):
                break
            if time.time() - t0 > 600:
                raise RuntimeError('READY timeout (depth %d)' % depth)
        t_start = time.time()
        done = 0
        for ids in ids_list:
            p.stdin.write('GEN %d %s %s\n' % (gen, sample_kv, ','.join(map(str, ids))))
            p.stdin.flush()
            tq = time.time()
            while True:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith('DONE '):
                    done += 1
                    break
                if time.time() - tq > 300 or time.time() - t_start > timecap:
                    break
            if time.time() - t_start > timecap:
                break
        try:
            p.stdin.write('QUIT\n')
            p.stdin.flush()
        except Exception:
            pass
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
    finally:
        err.close()
    # parse the passlog: seq,M,is_tree,compute_logits,gpu_ms
    entries = []
    if os.path.exists(passlog):
        for ln in open(passlog):
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split(',')
            if len(parts) != 5:
                continue
            try:
                seq, m, is_tree, cl, ms = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])
            except ValueError:
                continue
            entries.append(dict(seq=seq, M=m, tree=is_tree, cl=cl, ms=ms))
    want_m = depth + 1
    filt = [e for e in entries if e['M'] == want_m and e['cl'] == 1]
    # distribution of ALL M values for the pollution audit
    m_hist = {}
    for e in entries:
        if e['cl'] == 1:
            m_hist[e['M']] = m_hist.get(e['M'], 0) + 1
    vals = [e['ms'] for e in filt[warmup_cycles:]]
    return dict(depth=depth, reqs_done=done, passes_total=len(entries),
                passes_filtered=len(filt), vals=vals, m_hist=m_hist,
                dropped_warmup=min(warmup_cycles, len(filt)))


def pct(v, q):
    s = sorted(v)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--depths', default='1,2,3,4,5,6,7')
    ap.add_argument('--prompts', type=int, default=8)
    ap.add_argument('--gen', type=int, default=96)
    ap.add_argument('--warmup-cycles', type=int, default=5)
    ap.add_argument('--timecap', type=int, default=600, help='per-depth wallclock cap, seconds')
    ap.add_argument('--min-samples', type=int, default=30)
    ap.add_argument('--flavor', default='logits', choices=['logits', 'amax'],
                    help='verify cost flavor: logits = sampled production traffic '
                         '(temp 0.6, full-logits rows); amax = greedy chain '
                         '(STRATA_INK_SPEC=block, fused argmax rows)')
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    prompts = PROMPTS[:args.prompts]
    ids_list = [tok.encode(t) for t in prompts]
    plens = [len(x) for x in ids_list]
    print('[dcut-costscan] %d prompts, plens %s (must all exceed 8 for the prefill-exclusion argument)'
          % (len(ids_list), plens), flush=True)
    if min(plens) <= 8:
        print('[dcut-costscan] FATAL: a prompt is shorter than 9 tokens — prefill rows would pollute the verify filter', flush=True)
        sys.exit(2)

    depths = [int(x) for x in args.depths.split(',')]
    result = {'model': MODEL, 'exe': EXE, 'gen': args.gen, 'prompts': len(ids_list),
              'flavor': args.flavor,
              'warmup_cycles': args.warmup_cycles, 'depths': {}, 'monotone_violations': []}
    prev_med = None
    # the whole scan is one critical section: releasing between depths would let a
    # competing leg slip in and contaminate the cost surface being measured.
    _gpu_lock_obj = gpu_lock.acquire()
    scan_failed = None
    for d in depths:
        passlog = args.out + '.%s.d%d.passlog.csv' % (args.flavor, d)
        try:
            r = run_depth(d, ids_list, passlog, args.gen, args.warmup_cycles, args.timecap, args.flavor)
        except Exception as e:
            scan_failed = 'depth %d: %s' % (d, e)
            break
        v = r['vals']
        row = {
            'n': len(v),
            'mean': round(sum(v) / len(v), 3) if v else None,
            'median': round(pct(v, 0.5), 3) if v else None,
            'p10': round(pct(v, 0.1), 3) if v else None,
            'p90': round(pct(v, 0.9), 3) if v else None,
            'passes_total': r['passes_total'],
            'passes_filtered': r['passes_filtered'],
            'reqs_done': r['reqs_done'],
            'm_hist_cl1': {str(k): r['m_hist'][k] for k in sorted(r['m_hist'])},
            'passlog': passlog,
        }
        result['depths'][str(d)] = row
        med = row['median']
        flag = ''
        if med is None or row['n'] < args.min_samples:
            flag = 'INSUFFICIENT'
        elif prev_med is not None and med < prev_med - 0.15:
            result['monotone_violations'].append(
                {'depth': d, 'median': med, 'prev_median': prev_med,
                 'note': 'deeper chain measured CHEAPER than shallower — investigate before trusting; NOT clamped'})
            flag = 'MONOTONE-VIOLATION'
        if med is not None and row['n'] >= args.min_samples:
            prev_med = med
        print('[dcut-costscan] depth %d: n=%d median=%.2fms mean=%.2f p10=%.2f p90=%.2f %s'
              % (d, row['n'], med or -1, row['mean'] or -1, row['p10'] or -1, row['p90'] or -1, flag), flush=True)

    gpu_lock.release(_gpu_lock_obj)
    if scan_failed:
        print('[dcut-costscan] FATAL: ' + scan_failed, flush=True)
        result['verdict'] = 'COSTSCAN-DEGRADED (engine failure: %s)' % scan_failed
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)
        sys.exit(3)
    # cost table in replay-consumable form (median-based, unclamped) + the
    # production-ratio-shape comparison the report needs
    table = []
    ok = True
    for d in depths:
        row = result['depths'][str(d)]
        if row['median'] is None or row['n'] < args.min_samples:
            ok = False
            table.append(None)
        else:
            table.append(row['median'])
    result['verify_ms_by_depth'] = table
    result['t_draft_note'] = ('passlog does not cover the dspark draft forward '
                              '(own run_graph, ink_metal_runner.h:4550) — replay must sweep '
                              't_draft parametrically; cycle-total cost = t_draft + verify_ms[r]')
    result['verdict'] = ('COSTSCAN-OK' if ok and not result['monotone_violations']
                         else 'COSTSCAN-DEGRADED (%s)' % (
                             'monotone violations' if result['monotone_violations'] else 'insufficient samples'))
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print('[dcut-costscan] verdict: %s -> %s' % (result['verdict'], args.out), flush=True)
    print('[dcut-costscan] verify_ms[1..%d] = %s' % (max(depths), table), flush=True)
    sys.exit(0 if result['verdict'] == 'COSTSCAN-OK' else 3)


if __name__ == '__main__':
    main()
