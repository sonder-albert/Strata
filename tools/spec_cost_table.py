#!/usr/bin/env python3
"""spec_cost_table.py — TableTune-style measured cost surface for speculative serving.

Motivation (wave72, TableTune 2610.38968 adapted): CurveK/D-cut/parallel-spec
must not be tuned against a static cost guess. The controlling surface is the
MEASURED cost of merged verify forwards as a function of:
  - total verify rows (sum over slots of 1 anchor + nd draft rows),
  - number of concurrently drafted slots (nspec),
  - prefill riders (pf rows),
under a fixed chain depth INK_SPEC_ND.

This harness scans (parallel_slots x chain_depth) cells with mixed traffic,
captures INK_VERROW_DUMP vf witness lines, and writes both the raw cell stats
and a least-squares fit ms = a + b*rows + c*nspec + d*pf. It does not tune or
enable anything by itself; it produces the hardware prior for later CurveK /
D-cut / CB-server scheduling decisions.

Discipline:
  - Do not run while eval_orchestrator/serve_pool owns the GPU.
  - This harness uses greedy traffic so merged verify is open without the new
    sampled-spec path; sampled-spec cost must be measured separately after the
    sampled A/B harness establishes correctness/acceptance.
  - Keep prompts short but non-trivial; every cell uses the same traffic mix.

Usage:
  python3 tools/spec_cost_table.py \
    --model /Users/sonder/dageno-modelbench/sq10.strata \
    --tokenizer /Users/sonder/dageno-modelbench/hf-orig \
    --out /tmp/spec_cost_table.json
"""
import argparse, json, math, os, subprocess, sys, time

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')

PROMPTS = [
    # Repetitive/high-acceptance traffic: deep chains, many verify rows.
    "Count from 1 to 200, one number per line.",
    "Repeat the word hello one hundred times, separated by commas.",
    "Write the alphabet forwards and then backwards, twice.",
    # Natural traffic: lower acceptance, more varied chain survival.
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments.",
    "Explain how attention mechanisms work in transformer neural networks, including the key equations.",
    "Implement a simple LRU cache in C++ and explain the design choices.",
]


def wait_ready(p, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            return
    raise RuntimeError('READY timeout')


def run_cell(model, ids_list, parallel, depth, verrow_path, gen_tokens, max_context, timecap):
    if os.path.exists(verrow_path):
        os.remove(verrow_path)
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_VERROW_DUMP'] = verrow_path
    env['INK_SPEC_ND'] = str(depth)
    env['INK_SPEC_DCUT'] = '0'
    env.pop('INK_SPEC_DCUT_CONST', None)
    env.pop('INK_SPEC_EMAK', None)
    env.pop('INK_SPEC_SAMPLED', None)
    env.pop('INK_DSPARK_SAMPLED', None)
    # Greedy chain traffic: use the documented block measurement path and turn
    # ngram preemption off so depth is controlled by INK_SPEC_ND alone.
    env['STRATA_INK_SPEC'] = 'block'
    env['INK_NGRAM_MOD'] = '0'

    cli = [EXE, '--serve', '--native', model, '--draft', 'on',
           '--parallel', str(parallel), '--max-context', str(max_context)]
    stderr_path = verrow_path + '.stderr.log'
    with open(stderr_path, 'w') as err:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, env=env)
    try:
        wait_ready(p)
        t_start = time.time()
        # Saturate all slots immediately, refill on completion until timecap.
        queue = list(range(len(ids_list)))
        active = 0
        completed = 0
        submitted = 0

        def submit_one():
            nonlocal active, submitted
            if not queue:
                return
            k = queue.pop(0)
            ids = ids_list[k]
            # GENERATE <req_id> is the external multi-slot protocol; plain GEN is
            # the solo slot-0 path and would serialize the cell vacuously.
            p.stdin.write('GENERATE q%d %d seed=%d %s\n' % (submitted, gen_tokens, 1000 + submitted, ','.join(map(str, ids))))
            p.stdin.flush()
            active += 1
            submitted += 1

        while active < parallel and queue:
            submit_one()
        while completed < submitted or queue:
            if time.time() - t_start > timecap:
                break
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith('DONE q'):
                completed += 1
                active -= 1
                if queue and time.time() - t_start <= timecap:
                    submit_one()
        try:
            p.stdin.write('QUIT\n')
            p.stdin.flush()
        except Exception:
            pass
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
            p.wait(timeout=5)
    finally:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass

    vf = []
    rows = []
    if os.path.exists(verrow_path):
        for line in open(verrow_path):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('vf') == 1:
                vf.append(d)
            elif 'slot' in d and 'i' in d:
                rows.append(d)
    return {'parallel': parallel, 'depth': depth, 'vf': vf, 'n_rows': len(rows),
            'completed': completed, 'submitted': submitted,
            'verrow_path': verrow_path, 'stderr_path': stderr_path}


def pct(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    return vals[min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))]


def fit_linear(points):
    """Least squares ms = a + b*rows + c*nspec + d*pf. Small dense solve via normal equations."""
    # x columns: [1, rows, nspec, pf]
    X, Y = [], []
    for p in points:
        X.append([1.0, float(p['rows']), float(p.get('nspec', 0)), float(p.get('pf', 0))])
        Y.append(float(p['ms']))
    n = len(Y)
    if n < 8:
        return None
    # normal equations 4x4
    xtwx = [[0.0] * 4 for _ in range(4)]
    xtwy = [0.0] * 4
    for x, y in zip(X, Y):
        for i in range(4):
            xtwy[i] += x[i] * y
            for j in range(4):
                xtwx[i][j] += x[i] * x[j]
    # Gaussian elimination with partial pivot
    A = [row[:] + [xtwy[i]] for i, row in enumerate(xtwx)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            return None
        A[col], A[piv] = A[piv], A[col]
        div = A[col][col]
        for j in range(col, 5):
            A[col][j] /= div
        for r in range(4):
            if r == col:
                continue
            factor = A[r][col]
            for j in range(col, 5):
                A[r][j] -= factor * A[col][j]
    coef = [A[i][4] for i in range(4)]
    ss_res = 0.0
    mean_y = sum(Y) / n
    ss_tot = sum((y - mean_y) ** 2 for y in Y)
    for x, y in zip(X, Y):
        pred = sum(c * v for c, v in zip(coef, x))
        ss_res += (y - pred) ** 2
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {'intercept_ms': coef[0], 'per_row_ms': coef[1], 'per_nspec_ms': coef[2],
            'per_pf_ms': coef[3], 'r2': r2, 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/Users/sonder/dageno-modelbench/sq10.strata')
    ap.add_argument('--tokenizer', default='/Users/sonder/dageno-modelbench/hf-orig')
    ap.add_argument('--out', required=True)
    ap.add_argument('--parallels', default='2,4')
    ap.add_argument('--depths', default='2,4,7')
    ap.add_argument('--gen-tokens', type=int, default=160)
    ap.add_argument('--max-context', type=int, default=4096)
    ap.add_argument('--timecap', type=int, default=420, help='per-cell wallclock cap, seconds')
    ap.add_argument('--min-vf', type=int, default=25)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.13/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids_list = [tok.encode(t) for t in PROMPTS]

    parallels = [int(x) for x in args.parallels.split(',') if x]
    depths = [int(x) for x in args.depths.split(',') if x]
    result = {'exe': EXE, 'model': args.model, 'created_at': time.strftime('%F %T'),
              'cells': [], 'fit': None, 'warnings': []}
    all_points = []
    for parallel in parallels:
        for depth in depths:
            vp = args.out + '.p%d.d%d.verrow.jsonl' % (parallel, depth)
            print('[spec-cost] cell parallel=%d depth=%d' % (parallel, depth), flush=True)
            cell = run_cell(args.model, ids_list, parallel, depth, vp,
                            args.gen_tokens, args.max_context, args.timecap)
            vf = cell['vf']
            ms = [x['ms'] for x in vf]
            stat = {'parallel': parallel, 'depth': depth, 'n_vf': len(vf),
                    'n_rows_records': cell['n_rows'], 'completed': cell['completed'],
                    'submitted': cell['submitted'],
                    'ms_mean': round(sum(ms) / len(ms), 3) if ms else None,
                    'ms_median': round(pct(ms, 0.5), 3) if ms else None,
                    'ms_p10': round(pct(ms, 0.1), 3) if ms else None,
                    'ms_p90': round(pct(ms, 0.9), 3) if ms else None,
                    'rows_unique': sorted(set(x['rows'] for x in vf)),
                    'nspec_hist': {str(k): sum(1 for x in vf if x.get('nspec') == k)
                                   for k in sorted(set(x.get('nspec', 0) for x in vf))},
                    'pf_hist': {str(k): sum(1 for x in vf if x.get('pf') == k)
                                for k in sorted(set(x.get('pf', 0) for x in vf))},
                    'verrow_path': vp, 'stderr_path': cell['stderr_path']}
            if len(vf) < args.min_vf:
                stat['verdict'] = 'INSUFFICIENT-VF'
                result['warnings'].append('parallel=%d depth=%d has only %d vf lines' % (parallel, depth, len(vf)))
            elif len(stat['rows_unique']) <= 1:
                stat['verdict'] = 'DEGENERATE-ROWS'
                result['warnings'].append('parallel=%d depth=%d rows distribution degenerate: %s' % (parallel, depth, stat['rows_unique']))
            else:
                stat['verdict'] = 'OK'
            result['cells'].append(stat)
            all_points.extend(vf)
            print('[spec-cost] cell verdict=%s n_vf=%d median=%s rows=%s' %
                  (stat['verdict'], stat['n_vf'], stat['ms_median'], stat['rows_unique']), flush=True)

    result['fit'] = fit_linear(all_points)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print('[spec-cost] fit=%s' % (json.dumps(result['fit'], sort_keys=True) if result['fit'] else 'INSUFFICIENT'), flush=True)
    print('[spec-cost] wrote %s' % args.out, flush=True)


if __name__ == '__main__':
    main()
