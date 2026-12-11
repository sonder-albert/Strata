"""LCB RTE output-capture re-run: diagnose the 39% RTE class from the run10-step16 leg.

Re-runs a small deterministic sample of the most-recent-100 slice with the SAME
protocol as lcb_eval (greedy temp 0, seed 0, gen 2048, tests-per-problem 20) but
saves, per problem: raw completion text, extracted code, grading verdict, test
results vector, and the harness stderr tail. Purpose: split the RTE class into
  (a) extraction artifacts (trailing prose / fence residue executing as code),
  (b) genuine model runtime errors (index errors, recursion, etc.),
  (c) harness/grading artifacts.
GPU cost: N=12 problems x ~1400 tok median at ~30 tok/s ~= 15-20 min inference.

Run (piggyback leg — only when the GPU is otherwise idle or as chain tail):
  PY=/opt/anaconda3/envs/pytorch_venv/bin/python
  $PY lcb_rte_capture.py --n 12 --parallel 2 --out /tmp/lcb_rte_capture.jsonl --timecap 3600
Offline check of the analysis half (no GPU):
  $PY lcb_rte_capture.py --selftest
"""
import os, sys, json, time, argparse, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lcb_eval as L

def grade_with_results(code, io, per_test_timeout, wall_timeout, pybin=L.PYBIN):
    """Like lcb_eval.grade_problem but also returns the raw results vector and
    grader stderr tail for attribution."""
    import subprocess
    if not code.strip():
        return 0, len(io['inputs']), 'extract', [], ''
    sample = {'input_output': json.dumps(io)}
    payload = json.dumps({'sample': sample, 'code': code, 'timeout': per_test_timeout})
    worker = L.GRADER_WORKER.replace('{vendor}', L.VENDOR).replace('{pypath}', L.PYPATH)
    try:
        r = subprocess.run([pybin, '-c', worker], input=payload, capture_output=True,
                           text=True, timeout=wall_timeout)
    except subprocess.TimeoutExpired:
        return 0, len(io['inputs']), 'tle', [], 'wall-timeout'
    stderr_tail = '\n'.join((r.stderr or '').strip().splitlines()[-6:])
    if not r.stdout.strip():
        return 0, len(io['inputs']), 'grader_crash', [], stderr_tail
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return 0, len(io['inputs']), 'grader_crash:badjson', [], stderr_tail
    if 'error' in out:
        return 0, len(io['inputs']), 'grader_err', [], stderr_tail
    results = out.get('results') or [-4]
    npass = sum(1 for x in results if x is True)
    ntot = len(io['inputs'])
    if results and results[-1] is True and npass == len(results):
        return npass, ntot, 'pass', results, stderr_tail
    code_map = {-2: 'wa', -3: 'tle', -4: 'rte', -1: 'compile'}
    bad = next((x for x in results if x is not True), -4)
    return npass, ntot, code_map.get(bad, 'wa'), results, stderr_tail


def classify(text, code, verdict):
    """Heuristic attribution hints for an RTE/compile verdict."""
    hints = []
    stripped = text.strip()
    if '```' in code:
        hints.append('fence-residue-in-code')
    if code and not code.splitlines()[0].startswith(('import ', 'from ', 'def ', 'class ', '@', '#')):
        hints.append('prose-before-code')
    tail = code.strip().splitlines()[-1] if code.strip() else ''
    if tail and not tail.startswith(('print', 'return', 'main', ')', ']', '}', 'pass')) and len(tail) > 60:
        hints.append('trailing-prose-suspect')
    if verdict == 'compile':
        hints.append('syntax-level')
    return hints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12, help='problems to re-run (evenly spaced across the most-recent-100)')
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--gen', type=int, default=2048)
    ap.add_argument('--timecap', type=int, default=3600)
    ap.add_argument('--per-test-timeout', type=int, default=12)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--tests-per-problem', type=int, default=20)
    ap.add_argument('--out', default='/tmp/lcb_rte_capture.jsonl')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        # offline: grade a known-rte fake candidate through the real grader
        io = {'inputs': ['1\n'], 'outputs': ['1\n']}
        np_, nt, v, res, err = grade_with_results('import sys\nsys.stdin.read()\nraise IndexError("boom")', io, 6, 60)
        print('selftest rte fake:', v, 'results head:', res[:3], 'stderr len:', len(err))
        assert v in ('rte', 'wa'), v
        np2, nt2, v2, res2, _ = grade_with_results('import sys\nsys.stdout.write(sys.stdin.read())', io, 6, 60)
        print('selftest pass fake:', v2)
        assert v2 == 'pass'
        print('SELFTEST PASS')
        return

    from gsm8k_eval import serve_batch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(L.TOKD)
    rows = L.load_rows(L.DATA)
    rows = rows[-100:]  # exact same slice as the run10-step16 leg
    # evenly spaced sample across the slice for difficulty coverage
    idxs = sorted(set(round(i * (len(rows) - 1) / max(1, args.n - 1)) for i in range(args.n)))
    picked = [rows[i] for i in idxs]
    jobs, meta = [], {}
    for i, r in enumerate(picked):
        pub = json.loads(r['public_test_cases'])
        functional = pub and pub[0].get('testtype') == 'functional'
        if functional:
            body = L.PROMPT_FUNC.replace('{q}', r['question_content']).replace('{starter}', r.get('starter_code', '') or '')
        else:
            body = L.PROMPT_STDIN.replace('{q}', r['question_content'])
        ids = tok.encode(body)
        if len(ids) > 3072:
            continue
        rid = 'rte%d' % i
        jobs.append((rid, ids))
        meta[rid] = {'row': r, 'functional': functional}
    print('rte capture: %d problems, parallel=%d gen=%d' % (len(jobs), args.parallel, args.gen))
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, {}, '', model=L.MODEL,
                                 timecap=args.timecap)
    rng = random.Random(0)  # same seed as the original leg
    n_rte = n_total = 0
    with open(args.out, 'w') as f:
        for rid, m in meta.items():
            toks = outs.get(rid, [])
            text = tok.decode(toks)
            code = L.extract_code(text)
            io, _tt = L.build_sample(m['row'], args.tests_per_problem, random.Random(0))
            np_, nt, v, res, gerr = grade_with_results(code, io, args.per_test_timeout, args.timeout)
            n_total += 1
            n_rte += (v == 'rte')
            rec = {'rid': rid, 'qid': m['row'].get('question_id'), 'difficulty': m['row'].get('difficulty'),
                   'functional': m['functional'], 'verdict': v, 'tests_passed': np_, 'tests_total': nt,
                   'ntok': len(toks), 'results_head': res[:8], 'grader_stderr_tail': gerr,
                   'hints': classify(text, code, v), 'completion': text, 'extracted_code': code}
            f.write(json.dumps(rec) + '\n')
            print('%s qid=%s diff=%s verdict=%s %d/%d hints=%s' % (rid, rec['qid'], rec['difficulty'], v, np_, nt, ','.join(rec['hints']) or '-'))
    print('RESULT rte=%d/%d  -> %s' % (n_rte, n_total, args.out))
    print('NOTE: rte share here is a small-sample re-measurement, not the 39%% leg figure; use per-case records for attribution.')

if __name__ == '__main__':
    main()
