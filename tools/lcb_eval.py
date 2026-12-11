"""LiveCodeBench code-generation eval (release_v6 slice) through strata-inkling --serve.

LCB is the contamination-controlled code bench (post-cutoff contest problems from
atcoder/leetcode/codeforces). Dataset: HF `livecodebench/code_generation_lite` —
the loader's `release_v6` tag is the union of test.jsonl..test6.jsonl (~880 problems,
total ~3.7 GiB). This harness defaults to the test6.jsonl slice only: 175 most recent
problems (contest_date 2025-01-04..2025-04-06), 134 MiB — inside the recommended
n=100-200 budget. `private_test_cases` arrives as base64(zlib(pickle(str(json)))) —
decoded in load_rows; `public_test_cases` is plain JSON.

Data setup (hf-mirror):
  mkdir -p ~/dageno-modelbench/bench-data/lcb && cd ~/dageno-modelbench/bench-data/lcb
  curl -L -o lcb_v6.jsonl \
    "https://hf-mirror.com/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
  # grader (official, pinned):
  mkdir -p vendor && curl -L -o vendor/testing_util.py \
    "https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/main/lcb_runner/evaluation/testing_util.py"

Scoring: execution-based pass@1 using the vendored official grader
(testing_util.run_test / grade_stdio / grade_call_based), the same LCB runner
semantics as the community leaderboard. Each problem is graded in an isolated
Python subprocess (json payload on stdin): reliability_guard strips destructive
syscalls, per-problem wall timeout (--timeout, default 180 s) bounds degenerate
candidates; a subprocess timeout counts the row as failed=timeout. stdin-type
problems (112/175) run the raw stdin->stdout path; functional-type (63/175,
leetcode) run call-based on metadata.func_name inside class Solution. Test load:
all public tests + at most --tests-per-problem seeded-sampled private tests
(default 20 — a probed sizing cap so one problem can't eat the whole session
budget; raise it toward the official all-private protocol when the run allows it).

Run (n=175 default, ~30 tok/s decode, parallel 4, gen 2048, CoT+code ~500-1500 tok
=> roughly 3-7 h inference + minutes grading):
  PY=/opt/anaconda3/envs/pytorch_venv/bin/python
  $PY lcb_eval.py --n 175 --parallel 4 --gen 2048 --temp 0.0 \
      --out /tmp/lcb_sq10.json --timecap 21600
  # quick smoke slice (most-recent N, contest_date order):
  $PY lcb_eval.py --n 24 --parallel 4 --gen 2048 --timecap 3600 --out /tmp/lcb_smoke.json
  # offline harness check (no GPU, no engine — fake candidate code through the real grader):
  $PY lcb_eval.py --selftest

Usage: lcb_eval.py [--n N] [--parallel P] [--gen G] [--temp T] [--seed S]
                   [--tests-per-problem K] [--workers W] [--timeout SEC]
                   [--env K=V ...] [--out FILE] [--selftest]
"""
import os, sys, json, re, time, argparse, subprocess, base64, zlib, pickle, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = os.environ.get('LCB_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = os.environ.get('LCB_DATA', '/Users/sonder/dageno-modelbench/bench-data/lcb/lcb_v6.jsonl')
VENDOR = '/Users/sonder/dageno-modelbench/bench-data/lcb/vendor'
PYPATH = '/opt/anaconda3/envs/pytorch_venv/lib/python3.13/site-packages'
PYBIN = os.environ.get('LCB_PY', '/opt/anaconda3/envs/pytorch_venv/bin/python')

PROMPT_STDIN = (
    "Solve the following competitive programming problem. Write a complete Python 3 program "
    "that reads the input from stdin and writes the answer to stdout, matching the required "
    "output format exactly.\n\n{q}\n\n"
    "Return ONLY the Python code. No explanation, no markdown fences.")
PROMPT_FUNC = (
    "Solve the following competitive programming problem. Implement the required function "
    "in the `Solution` class; the starter code shows the signature. You may add imports "
    "and helper functions.\n\n{q}\n\nStarter code:\n{starter}\n\n"
    "Return ONLY the Python code. No explanation, no markdown fences.")

# Worker executed as `python -c` in a subprocess. Args: payload JSON on stdin.
# Returns one JSON line: {"results": [...], "metadata": {...}} or {"error": ...}.
GRADER_WORKER = r'''
import sys, json
sys.path.insert(0, r"{vendor}")
sys.path.insert(0, r"{pypath}")
import testing_util
payload = json.loads(sys.stdin.read())
sample = payload["sample"]
code = payload["code"]
timeout = payload.get("timeout", 6)
try:
    res = testing_util.run_test(sample, test=code, timeout=timeout)
    out = {"results": res[0] if res else [-4], "metadata": res[1] if res else {}}
except Exception as e:
    out = {"error": repr(e)}
sys.stdout.write(json.dumps(out, default=str) + "\n")
'''


def decode_private(blob):
    """private_test_cases = base64(zlib(pickle(str(json)))) -> parsed list."""
    return json.loads(pickle.loads(zlib.decompress(base64.b64decode(blob))))


def build_sample(row, tests_per_problem, rng):
    """Assemble the input_output structure run_test expects.
    stdin-type: raw strings. functional: JSON-arg strings + fn_name."""
    pub = json.loads(row['public_test_cases'])
    priv = decode_private(row['private_test_cases']) if str(row.get('private_test_cases', '')).strip() else []
    tests = list(pub)
    if len(priv) > tests_per_problem:
        tests += rng.sample(priv, tests_per_problem)
    else:
        tests += priv
    testtype = tests[0].get('testtype', 'stdin') if tests else 'stdin'
    inputs = [t['input'] for t in tests]
    outputs = [t['output'] for t in tests]
    io = {'inputs': inputs, 'outputs': outputs}
    if testtype == 'functional':
        io['fn_name'] = json.loads(row['metadata']).get('func_name') or row['metadata'].get('func_name')
    return io, testtype


def extract_code(text):
    """Code extraction reusing humaneval's canonical-order pipeline:
    strip think wrappers + special tokens -> fenced block -> first code line -> raw."""
    t = re.sub(r'<\|content_thinking\|>.*?<\|end_message\|>', '', text, flags=re.S)
    t = re.sub(r'<\|[^>]+\|>', '', t)
    m = re.search(r'```(?:python)?\s*\n(.*?)```', t, re.S)
    if m:
        return m.group(1)
    lines = t.splitlines()
    for i, ln in enumerate(lines):
        if re.match(r'^(def |import |from |class |@)', ln):
            return '\n'.join(lines[i:])
    return t


def grade_problem(code, io, per_test_timeout, wall_timeout, pybin=PYBIN):
    """Run the official grader in an isolated subprocess. Returns
    (n_passed, n_total, verdict) where verdict is pass|wa|rte|tle|compile|extract."""
    if not code.strip():
        return 0, len(io['inputs']), 'extract'
    sample = {'input_output': json.dumps(io)}
    payload = json.dumps({'sample': sample, 'code': code, 'timeout': per_test_timeout})
    worker = GRADER_WORKER.replace('{vendor}', VENDOR).replace('{pypath}', PYPATH)
    try:
        r = subprocess.run([pybin, '-c', worker], input=payload, capture_output=True,
                           text=True, timeout=wall_timeout)
    except subprocess.TimeoutExpired:
        return 0, len(io['inputs']), 'tle'
    if not r.stdout.strip():
        err = (r.stderr or '').strip().splitlines()
        return 0, len(io['inputs']), 'grader_crash:' + (err[-1][:80] if err else '?')
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return 0, len(io['inputs']), 'grader_crash:badjson'
    if 'error' in out:
        return 0, len(io['inputs']), 'grader_err'
    results = out.get('results') or [-4]
    npass = sum(1 for x in results if x is True)
    ntot = len(io['inputs'])
    if results and results[-1] is True and npass == len(results):
        return npass, ntot, 'pass'
    # map the first failing code to a verdict
    code_map = {-2: 'wa', -3: 'tle', -4: 'rte', -1: 'compile'}
    bad = next((x for x in results if x is not True), -4)
    verdict = code_map.get(bad, 'wa')
    return npass, ntot, verdict


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: r.get('contest_date', ''))
    return rows


def selftest():
    """Offline harness check: data load/decode, prompt construction, code extraction,
    and the real vendored grader on hard-coded fake candidates (correct/wrong/
    runtime-error/timeout). No engine, no GPU."""
    failures = []
    rng = random.Random(0)

    # 1. data load + private blob decode
    rows = load_rows(DATA)
    if not rows:
        failures.append('no rows loaded')
    n_stdin = n_func = 0
    for r in rows:
        pub = json.loads(r['public_test_cases'])
        decode_private(r['private_test_cases'])  # must not raise
        if pub[0].get('testtype') == 'functional':
            n_func += 1
        else:
            n_stdin += 1
    if not (n_stdin and n_func):
        failures.append('testtype split broken: stdin=%d func=%d' % (n_stdin, n_func))
    print('selftest data: %d rows (stdin=%d, functional=%d), contest %s..%s'
          % (len(rows), n_stdin, n_func, rows[0].get('contest_date','')[:10], rows[-1].get('contest_date','')[:10]))

    # 2. sample assembly: private decode + seeded sampling bound
    io, tt = build_sample(rows[0], 20, rng)
    if tt != 'stdin' or not io['inputs'] or 'fn_name' in io:
        failures.append('stdin sample assembly wrong: %s' % tt)
    frows = [r for r in rows if json.loads(r['public_test_cases'])[0].get('testtype') == 'functional']
    io2, tt2 = build_sample(frows[0], 20, rng)
    if tt2 != 'functional' or not io2.get('fn_name'):
        failures.append('functional sample missing fn_name')
    print('selftest sample: stdin %d tests / func %d tests (%s) assembled'
          % (len(io['inputs']), len(io2['inputs']), io2.get('fn_name')))

    # 3. extraction on hard-coded fake model outputs
    code_ok = 'import sys\n\ndef main():\n    data = sys.stdin.read().split()\n    print(data[0] if data else "")\nmain()'
    cases = [
        ('```python\nprint(1)\n```', 'print(1)'),
        ('Here is code:\nprint(2)', 'print(2)') ,
        ('<|content_thinking|>thinking<|end_message|>def f():\n    pass<|end_message|>', 'def f():\n    pass'),
    ]
    for text, want in cases:
        got = extract_code(text).strip()
        if want not in got:
            failures.append('extract_code(%r) -> %r' % (text[:30], got[:40]))
    print('selftest extract: %d/%d cases ok' % (len(cases) - len([f for f in failures if 'extract_code' in f]), len(cases)))

    # 4. real grader on fake candidates — the entire execution path
    echo = 'import sys\n\ndef main():\n    sys.stdout.write(sys.stdin.read())\n\nmain()'
    io_echo = {'inputs': ['hello\n'], 'outputs': ['hello\n']}
    n, tot, v = grade_problem(echo, io_echo, 6, 60)
    if v != 'pass' or n != 1:
        failures.append('grader stdin echo: %s %d/%d' % (v, n, tot))
    n, tot, v = grade_problem('print("wrong")', io_echo, 6, 60)
    if v != 'wa':
        failures.append('grader stdin WA expected, got %s' % v)
    io_f = {'inputs': ['[1, 2], 3'], 'outputs': ['3'], 'fn_name': 'addTwo'}
    code_f = 'class Solution:\n    def addTwo(self, nums, k):\n        return nums[0] + nums[1] + k - 3 + 3 - 3'
    # functional input is "line1\nline2" JSON-arg strings; build properly
    io_f = {'inputs': ['[1, 2]\n3'], 'outputs': ['6'], 'fn_name': 'addTwo'}
    code_f = 'class Solution:\n    def addTwo(self, nums, k):\n        return sum(nums) + k'
    n, tot, v = grade_problem(code_f, io_f, 6, 60)
    if v != 'pass' or n != 1:
        failures.append('grader functional pass expected, got %s %d/%d' % (v, n, tot))
    n, tot, v = grade_problem('while True: pass', io_echo, 6, 15)
    if v not in ('tle', 'grader_err'):
        failures.append('grader TLE expected, got %s' % v)
    n, tot, v = grade_problem('def broken(:', io_echo, 6, 60)
    if v not in ('compile', 'rte', 'grader_err', 'grader_crash:badjson'):
        failures.append('grader compile-fail expected, got %s' % v)
    print('selftest grader: stdin echo/WA/TLE/compile + functional pass exercised via real vendored testing_util')

    if failures:
        print('SELFTEST FAIL')
        for f in failures:
            print('  -', f)
        sys.exit(1)
    print('SELFTEST PASS')
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=175, help='most-recent N problems (contest_date order); 0/all = whole slice')
    ap.add_argument('--parallel', type=int, default=4, help='engine serve slots')
    ap.add_argument('--workers', type=int, default=4, help='grader subprocess concurrency')
    ap.add_argument('--gen', type=int, default=2048)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tests-per-problem', type=int, default=20,
                    help='max private tests sampled per problem (all public always included); '
                         'official protocol is all private tests — raise when budget allows')
    ap.add_argument('--timeout', type=int, default=180, help='per-problem grader wall budget (s)')
    ap.add_argument('--per-test-timeout', type=int, default=12, help='SIGALRM per test inside the grader (s)')
    ap.add_argument('--out', default='')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template with this effort (community protocol)')
    ap.add_argument('--timecap', type=int, default=3600)
    ap.add_argument('--selftest', action='store_true', help='offline harness check; no GPU')
    args = ap.parse_args()

    if args.selftest:
        selftest()

    from gsm8k_eval import serve_batch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows = load_rows(DATA)
    if 0 < args.n < len(rows):
        rows = rows[-args.n:]          # most-recent N (rows are contest_date-sorted)
    rng = random.Random(args.seed)
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
    jobs, meta = [], {}
    for i, r in enumerate(rows):
        pub = json.loads(r['public_test_cases'])
        functional = pub and pub[0].get('testtype') == 'functional'
        if functional:
            body = PROMPT_FUNC.replace('{q}', r['question_content']).replace('{starter}', r.get('starter_code', '') or '')
        else:
            body = PROMPT_STDIN.replace('{q}', r['question_content'])
        ids = tok.encode(chat_render(body) if chat_render else body)
        if len(ids) > 3072:
            continue
        rid = 'l%d' % i
        jobs.append((rid, ids))
        meta[rid] = {'row': r, 'functional': functional}
    print(f'lcb eval: {len(jobs)} problems (slice test6.jsonl, n={len(rows)} selected), parallel={args.parallel} gen={args.gen}')
    t0 = time.time()
    env_extra = {}
    for kv_pair in args.env:
        k, _, v = kv_pair.partition('=')
        if k:
            env_extra[k] = v
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed) if args.temp > 0 else ''
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk, model=MODEL,
                                 timecap=args.timecap)
    infer_dt = time.time() - t0

    # grade phase: per-problem subprocess, modest concurrency
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rid_order = list(meta.keys())
    verdicts = {}
    npass = {}
    def grade_one(rid):
        m = meta[rid]
        toks = outs.get(rid, [])
        if rid not in outs.done:
            return rid, 'not_run', 0, 0, len(toks)
        code = extract_code(tok.decode(toks))
        io, _tt = build_sample(m['row'], args.tests_per_problem, random.Random(args.seed))
        np_, nt, v = grade_problem(code, io, args.per_test_timeout, args.timeout)
        return rid, v, np_, nt, len(toks)
    g0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(grade_one, rid): rid for rid in rid_order}
        for fut in as_completed(futs):
            rid, v, np_, nt, ntok = fut.result()
            verdicts[rid] = (v, np_, nt, ntok)
    grade_dt = time.time() - g0

    passed = total = ntok = 0
    total_jobs = len(meta)
    by_diff = {}
    vcounts = {}
    detail = []
    for rid, m in meta.items():
        v, np_, nt, tk = verdicts[rid]
        ntok += tk
        ran = (v != 'not_run')
        ok = False
        if ran:
            total += 1
            ok = (v == 'pass')
            passed += ok
            vcounts[v] = vcounts.get(v, 0) + 1
            d = m['row'].get('difficulty', '?')
            a, b = by_diff.get(d, (0, 0))
            by_diff[d] = (a + ok, b + 1)
        detail.append({'rid': rid, 'status': 'finished' if ran else 'not_run',
                       'qid': m['row'].get('question_id'), 'title': m['row'].get('question_title'),
                       'platform': m['row'].get('platform'), 'difficulty': m['row'].get('difficulty'),
                       'functional': m['functional'], 'verdict': v, 'tests_passed': np_,
                       'tests_total': nt, 'ntok': tk})
    acc = passed / max(1, total)
    coverage = total / max(1, total_jobs)
    cov_note = f' coverage={total}/{total_jobs}={coverage:.3f}' if total < total_jobs else ''
    print(f'RESULT n={total} passed={passed} pass@1={acc:.4f}{cov_note} '
          f'infer={infer_dt:.0f}s grade={grade_dt:.0f}s tok_total={ntok} tok/s={ntok/max(1,infer_dt):.1f}')
    for d in sorted(by_diff):
        a, b = by_diff[d]
        print(f'  {d}: {a}/{b} = {a/max(1,b):.3f}')
    print('  verdicts: ' + ' '.join(f'{k}={v}' for k, v in sorted(vcounts.items())))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'bench': 'lcb_v6_slice', 'n': total, 'total_jobs': total_jobs,
                       'coverage': coverage, 'passed': passed, 'pass1': acc,
                       'infer_s': infer_dt, 'grade_s': grade_dt, 'tok_per_s': ntok / max(1, infer_dt),
                       'by_difficulty': {k: {'passed': v[0], 'n': v[1]} for k, v in by_diff.items()},
                       'verdicts': vcounts, 'env': env_extra, 'stderr_tail': err_tail,
                       'data_source': 'livecodebench/code_generation_lite test6.jsonl (release_v6 tail slice, 175 problems)',
                       'protocol': {'gen': args.gen, 'temp': args.temp, 'seed': args.seed,
                                    'parallel': args.parallel, 'timecap': args.timecap,
                                    'chat_effort': args.chat,
                                    'tests_per_problem': args.tests_per_problem,
                                    'per_test_timeout': args.per_test_timeout},
                       'detail': detail}, f)


if __name__ == '__main__':
    main()
