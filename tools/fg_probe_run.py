#!/usr/bin/env python3
"""Floodgates untrained-mask-row probe runner + h1 verdict (INK_FG_PROBE=1).

Leg design per research/floodgates-maskrow-probe-design.md:
  - 100 requests (50 gsm8k-style math + 50 mixed code/prose), greedy, parallel 4
  - merged verify runs with INK_FG_PROBE=1: probe rows ride the verify forward
  - offline: probe argmax vs actual future tokens reconstructed from chain rows
    (stream order: the FIRST chain row with the same slot+pos AFTER the probe line)

Verdict gates (frozen in the design doc, do not move post-hoc):
  h1 < 0.36              -> CLOSED (Floodgates/LoopD family dead)
  0.36 <= h1 < 0.60      -> GRAY (layer-depth variant probe before deciding)
  h1 >= 0.60             -> ACTIVE (training evaluation, behind engram restart)
Reference: DFlash2-trained pos1 acceptance ~0.60 (60% death-line basis).

Usage: fg_probe_run.py --out /tmp/fg_probe.json [--n-math 50] [--n-mix 50] [--nd1]
       env: INK_EXE, GSM8K_MODEL
"""
import argparse, json, os, re, subprocess, sys, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/gsm8k_test.jsonl'

MATH_FMT = "Solve the following grade-school math problem step by step, then give the final numeric answer after '####'.\n\nProblem: {q}\n\nSolution:"
MIXED = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Describe the difference between TCP and UDP, and when you would choose each.",
]


def load_math(n):
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return [MATH_FMT.format(q=r['question']) for r in rows]


def serve_probe(prompts, out_verrow, nd1=False, gen=256, parallel=4, timecap=5400):
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_FG_PROBE'] = '1'
    env['INK_VERROW_DUMP'] = out_verrow
    if nd1:
        env['INK_SPEC_ND'] = '1'   # nd1 variant: shortest chains, cheapest probe (design-doc cost cut)
    err = open(out_verrow + '.stderr.log', 'w')
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'on',
           '--parallel', str(parallel), '--max-context', '4096']
    gpu_lock.acquire()
    try:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, env=env)
        t0 = time.time()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died before READY')
            if line.startswith('READY '):
                break
            if time.time() - t0 > 600:
                raise RuntimeError('READY timeout')
        done = 0
        stats = []
        t_start = time.time()
        for idx, prompt in enumerate(prompts):
            ids = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True)
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            p.stdin.write('GEN %d %s\n' % (gen, ','.join(map(str, ids))))
            p.stdin.flush()
            tq = time.time()
            while True:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith('DONE '):
                    parts = line.split()
                    stats.append({'idx': idx, 'done': line.strip()})
                    done += 1
                    break
                if time.time() - tq > 300:
                    stats.append({'idx': idx, 'timeout': True})
                    break
                if time.time() - t_start > timecap:
                    break
            if time.time() - t_start > timecap:
                break
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
    finally:
        gpu_lock.release()
    return stats


def analyze(verrow_path):
    """h1/h2: probe argmax vs actual token at the probed position, reconstructed by
    stream-order join: first subsequent chain row with same (slot, pos) gives tok."""
    probes, chains = [], []
    order = []
    for ln in open(verrow_path):
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        order.append(r)
    # stream-order join: for each probe, scan forward for chain row same slot+pos
    matched, unmatched = [], 0
    for pi, r in enumerate(order):
        if r.get('probe') != 1:
            continue
        want = (r['slot'], r['pos'])
        hit = None
        for q in order[pi + 1:]:
            if 'i' in q and 'probe' not in q and (q['slot'], q['pos']) == want:
                hit = q['tok']
                break
        if hit is None:
            unmatched += 1
        else:
            matched.append({'k': r['k'], 'ok': 1 if r['argmax'] == hit else 0,
                            'nd': r.get('nd'), 'pos': r['pos'], 'plen': r.get('plen')})
    by_k = {}
    for m in matched:
        by_k.setdefault(m['k'], []).append(m['ok'])
    res = {'matched': len(matched), 'unmatched': unmatched}
    for k, v in sorted(by_k.items()):
        res['h%d' % k] = round(sum(v) / len(v), 4)
        res['h%d_n' % k] = len(v)
    # reference: same-traffic dspark pos1 acceptance (chain rows i=1, offered only)
    off = [r for r in order if 'i' in r and 'probe' not in r and r.get('i') == 1 and r.get('draft', -1) != -1]
    if off:
        res['dspark_pos1_acc'] = round(sum(r['ok'] for r in off) / len(off), 4)
        res['dspark_pos1_n'] = len(off)
    # death-line verdict against 60% of dspark-pos1-basis 0.60 frozen threshold
    h1 = res.get('h1')
    if h1 is None:
        res['verdict'] = 'INCONCLUSIVE (no matched probes)'
    elif h1 < 0.36:
        res['verdict'] = 'CLOSED'
    elif h1 < 0.60:
        res['verdict'] = 'GRAY'
    else:
        res['verdict'] = 'ACTIVE'
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-math', type=int, default=50)
    ap.add_argument('--n-mix', type=int, default=50)
    ap.add_argument('--nd1', action='store_true')
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--parallel', type=int, default=4)
    args = ap.parse_args()

    prompts = load_math(args.n_math)
    mix = (MIXED * ((args.n_mix // len(MIXED)) + 1))[:args.n_mix]
    allp = prompts + mix
    verrow = args.out + '.verrow.jsonl'
    print('[fg-probe] serving %d prompts (math %d + mixed %d), nd1=%s' % (len(allp), len(prompts), len(mix), args.nd1), flush=True)
    stats = serve_probe(allp, verrow, nd1=args.nd1, gen=args.gen, parallel=args.parallel)
    print('[fg-probe] witness: %d/%d requests DONE' % (sum(1 for s in stats if 'done' in s), len(allp)), flush=True)
    res = analyze(verrow) if os.path.exists(verrow) else {'verdict': 'INCONCLUSIVE (no verrow file)'}
    res['requests_done'] = sum(1 for s in stats if 'done' in s)
    res['requests_total'] = len(allp)
    res['nd1'] = args.nd1
    res['verrow'] = verrow
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('[fg-probe] h1 verdict:', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
