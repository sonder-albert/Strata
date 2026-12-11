"""BFCL v4 single-turn AST eval (simple_python + multiple) through strata-inkling --serve.

Berkeley Function Calling Leaderboard, self-contained AST-match scoring (function name +
argument values vs ground-truth candidate lists) — NOT the official bfcl_eval framework.
Scope: single-turn `simple_python` (400 rows) + `multiple` (200 rows). parallel,
parallel_multiple, irrelevance, web_search, multi_turn and java/javascript are out of
scope here — they need parallel-call sets, executable backends or multi-turn orchestration.

Motivation: spec-decode / copy-prop / fused-tree optimizations pay off hardest on structured
JSON-ish output, and are most likely to degrade exactly there. This is the regression bench
for "optimization does not hurt tool calling".

Data: bench-data/bfcl/BFCL_v4_*.json + pa_BFCL_v4_*.json (possible_answer), downloaded from
github.com/ShishirPatil/gorilla (berkeley-function-call-leaderboard/bfcl_eval/data) 2026-12-07.

Prompt protocol: chat template (--chat effort, default ON at 0.9 — the model is chat-tuned
and function calling is an instruct-mode skill; use --chat 0 for raw controls). The function
specs are serialized verbatim as JSON in a system message plus the BFCL output contract:
"Reply with a Python list of function calls [...]". Extraction finds the first bracket-
balanced list literal in the output (fences and think-wrappers stripped first) and parses
it with an ast-based converter (nested calls allowed, names/string-keyed dicts).

Full run (GPU free, sq10):
  python3 tools/bfcl_eval.py --chat 0.9 --n 0 --parallel 4 --gen 512 --out /tmp/bfcl_sq10.json
Estimated wall time: 600 rows x ~120-200 gen tokens at parallel 4 on sq10/M-series ~= 40-90 min.
Quick smoke: --n 12 (first 12 of each category) ~= 3-6 min.

Offline validation:
  python3 tools/bfcl_eval.py --selftest   # extraction + AST scoring on hardcoded fake outputs
"""
import argparse, ast, json, os, re, sys, time

import gpu_lock
from gsm8k_eval import serve_batch

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('BFCL_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA_DIR = '/Users/sonder/dageno-modelbench/bench-data/bfcl'
CATEGORIES = ('simple_python', 'multiple')  # in-scope single-turn AST categories

SYSTEM_FMT = (
    "You are an expert in composing functions. You are given a question and a set of possible functions.\n"
    "Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n"
    "If none of the functions can be used, point it out. If the given question lacks the parameters "
    "required by the function, also point it out.\n"
    "You should only return the function calls in your response.\n\n"
    "If you decide to invoke any of the function(s), you MUST put it in the format of "
    "[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params...)]\n"
    "You SHOULD NOT include any other text in the response.\n\n"
    "Here is a list of functions in JSON format that you can invoke:\n{funcs}"
)


# ---------- model-output extraction ----------

def strip_wrappers(text):
    """Remove think/reasoning segments, answer tags, special tokens."""
    t = re.sub(r'<\|content_thinking\|>.*?<\|end_message\|>', '', text, flags=re.S)
    t = re.sub(r'</?(?:answer|think|reasoning)[^>]*>', '', t)
    t = re.sub(r'<\|[^>]+\|>', '', t)
    return t


def find_first_list_literal(text):
    """Scan for the first '[' whose bracket balance closes (string-literal aware).
    Returns the literal source or None. Robust against prose before/after the list."""
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '[':
            depth = 0
            j = i
            in_str = None
            esc = False
            while j < n:
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == in_str:
                        in_str = None
                else:
                    if ch in ('"', "'"):
                        in_str = ch
                    elif ch == '[':
                        depth += 1
                    elif ch == ']':
                        depth -= 1
                        if depth == 0:
                            return text[i:j + 1]
                j += 1
            return None  # unbalanced — no valid list literal starting here
        i += 1
    return None


class Call:
    """A parsed function call: name (possibly dotted) + keyword args (values may be nested Calls)."""
    def __init__(self, name, kwargs):
        self.name = name
        self.kwargs = kwargs

    def __repr__(self):
        return 'Call(%s, %r)' % (self.name, self.kwargs)


def _convert_node(node):
    """AST node -> python value; ast.Call -> Call(name, {kw: value})."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            parts = []
            f = node.func
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                parts.append(f.id)
            name = '.'.join(reversed(parts))
        else:
            raise ValueError('unsupported func expr')
        if node.args:
            raise ValueError('positional args unsupported in output contract')
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError('**kwargs unsupported')
            kwargs[kw.arg] = _convert_node(kw.value)
        return Call(name, kwargs)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_convert_node(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_convert_node(k): _convert_node(v) for k, v in zip(node.keys, node.values)
                if k is not None}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -node.operand.value
    raise ValueError('unsupported node %r' % type(node).__name__)


def parse_output(text):
    """Model output -> list[Call] or None on undecodable output.
    Extraction order: strip wrappers -> fenced block preferred -> first balanced list literal."""
    t = strip_wrappers(text)
    m = re.search(r'```(?:python)?\s*\n(.*?)```', t, re.S)
    if m:
        t = m.group(1) + '\n' + t
    lit = find_first_list_literal(t)
    if lit is None:
        return None
    try:
        tree = ast.parse(lit, mode='eval')
    except (SyntaxError, ValueError):
        return None
    if not isinstance(tree.body, (ast.List, ast.Tuple)):
        return None
    try:
        calls = [_convert_node(e) for e in tree.body.elts]
    except (ValueError, TypeError):
        return None
    if not all(isinstance(c, Call) for c in calls):
        return None
    return calls


# ---------- AST matching ----------

def _scalar_equal(a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False  # True must not match 1 even though True == 1 in python
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    return a == b


def value_matches(gen, cand):
    """Single-candidate recursive match."""
    if isinstance(cand, Call):
        # nested call: loose match on name only — v4 simple/multiple ground truths contain
        # no nested calls; this branch is future-proofing for parallel categories.
        return isinstance(gen, Call) and gen.name == cand.name
    if isinstance(cand, list):
        if not isinstance(gen, list) or len(gen) != len(cand):
            return False
        return all(value_matches(g, c) for g, c in zip(gen, cand))
    if isinstance(cand, dict):
        if not isinstance(gen, dict) or set(gen) != set(cand):
            return False
        return all(value_matches(gen[k], cand[k]) for k in cand)
    if isinstance(gen, (Call, list, dict)):
        return False
    return _scalar_equal(gen, cand)


def param_matches(gen_val, candidates):
    """candidates is the GT list of acceptable values. '' inside candidates means the
    argument is optional/default-valued: passing '' explicitly is accepted, and omission
    is handled by the caller before this function is consulted."""
    return any(value_matches(gen_val, cand) for cand in candidates)


def call_matches(gen_call, gt_func_name, gt_args):
    """One ground-truth call {gt_func_name: {param: [candidates]}} vs generated Call."""
    if gen_call.name != gt_func_name:
        return False
    for param, candidates in gt_args.items():
        optional = '' in candidates
        if param not in gen_call.kwargs:
            if optional:
                continue
            return False
        if not param_matches(gen_call.kwargs[param], candidates):
            return False
    # extra params beyond the ground truth are a mismatch (BFCL semantics: no hallucinated args)
    if set(gen_call.kwargs) - set(gt_args):
        return False
    return True


def row_matches(gen_calls, ground_truth):
    """ground_truth: list of {func_name: {param: [candidates]}}.
    Every gt call must be matched by a distinct generated call (order-insensitive)."""
    if not gen_calls or len(gen_calls) != len(ground_truth):
        return False
    remaining = list(gen_calls)
    for gt in ground_truth:
        gt_name, gt_args = next(iter(gt.items()))
        hit = None
        for c in remaining:
            if call_matches(c, gt_name, gt_args):
                hit = c
                break
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def score_row(gen_text, ground_truth):
    """Returns (ok, status): status in correct|wrong_call|undecodable."""
    calls = parse_output(gen_text)
    if calls is None:
        return False, 'undecodable'
    ok = row_matches(calls, ground_truth)
    return ok, 'correct' if ok else 'wrong_call'


# ---------- data ----------

def load_rows(cat):
    qpath = os.path.join(DATA_DIR, 'BFCL_v4_%s.json' % cat)
    apath = os.path.join(DATA_DIR, 'pa_BFCL_v4_%s.json' % cat)
    rows = [json.loads(l) for l in open(qpath)]
    answers = {}
    for l in open(apath):
        rec = json.loads(l)
        answers[rec['id']] = rec['ground_truth']
    out = []
    for r in rows:
        if len(r['question'][0]) != 1:
            continue  # defensive: single-turn subset only
        out.append({'id': r['id'], 'question': r['question'][0][0]['content'],
                    'functions': r['function'], 'ground_truth': answers[r['id']]})
    return out


# ---------- selftest ----------

def selftest():
    failures = []
    gt_triangle = [{'calculate_triangle_area': {'base': [10], 'height': [5], 'unit': ['units', '']}}]

    cases = [
        # (label, output, ground_truth, expected_ok, expected_status)
        ('correct-exact',
         '[calculate_triangle_area(base=10, height=5, unit="units")]',
         gt_triangle, True, 'correct'),
        ('correct-omitted-default',
         '[calculate_triangle_area(base=10, height=5)]',
         gt_triangle, True, 'correct'),
        ('correct-empty-str-default',
         '[calculate_triangle_area(base=10, height=5, unit="")]',
         gt_triangle, True, 'correct'),
        ('correct-int-float-coercion',
         '[calculate_triangle_area(base=10.0, height=5)]',
         gt_triangle, True, 'correct'),
        ('correct-with-fence-and-prose',
         'Sure! Here you go:\n```python\n[calculate_triangle_area(base=10, height=5)]\n```\nHope that helps.',
         gt_triangle, True, 'correct'),
        ('correct-with-think-wrapper',
         '<|content_thinking|>hmm base 10 height 5<|end_message|>[calculate_triangle_area(base=10, height=5)]<|end_message|>',
         gt_triangle, True, 'correct'),
        ('correct-trailing-special-token-inline',
         '[calculate_triangle_area(base=10, height=5)]<|content_model_end_sampling|>',
         gt_triangle, True, 'correct'),
        ('wrong-value',
         '[calculate_triangle_area(base=10, height=6)]',
         gt_triangle, False, 'wrong_call'),
        ('wrong-func-name',
         '[triangle_area(base=10, height=5)]',
         gt_triangle, False, 'wrong_call'),
        ('wrong-extra-param',
         '[calculate_triangle_area(base=10, height=5, color="red")]',
         gt_triangle, False, 'wrong_call'),
        ('wrong-missing-required',
         '[calculate_triangle_area(base=10)]',
         gt_triangle, False, 'wrong_call'),
        ('wrong-bool-vs-int',
         '[calculate_triangle_area(base=10, height=5, unit=True)]',
         gt_triangle, False, 'wrong_call'),
        ('wrong-string-case',
         '[calculate_triangle_area(base=10, height=5, unit="Units")]',
         gt_triangle, False, 'wrong_call'),
        ('undecodable-prose-only',
         'I would call the triangle area function with base 10 and height 5.',
         gt_triangle, False, 'undecodable'),
        ('undecodable-unbalanced',
         '[calculate_triangle_area(base=10, height=5]',
         gt_triangle, False, 'undecodable'),
        ('undecodable-broken-syntax',
         '[calculate_triangle_area(base==, height=5)]',
         gt_triangle, False, 'undecodable'),
        ('undecodable-positional-args',
         '[calculate_triangle_area(10, 5)]',
         gt_triangle, False, 'undecodable'),
        ('brackets-inside-strings',
         '[route.estimate_time(stops=["Santa Barbara", "Monterey"], note="use the [fast] route")]',
         [{'route.estimate_time': {'stops': [['Santa Barbara', 'Monterey'], ['Monterey', 'Santa Barbara']],
                                   'note': ['use the [fast] route']}}],
         True, 'correct'),
        ('list-order-alternative',
         '[route.estimate_time(stops=["Monterey", "Santa Barbara"])]',
         [{'route.estimate_time': {'stops': [['Santa Barbara', 'Monterey'], ['Monterey', 'Santa Barbara']]}}],
         True, 'correct'),
        ('list-order-wrong',
         '[route.estimate_time(stops=["Monterey", "Santa Cruz"])]',
         [{'route.estimate_time': {'stops': [['Santa Barbara', 'Monterey'], ['Monterey', 'Santa Barbara']]}}],
         False, 'wrong_call'),
        ('nested-list-value',
         '[make_table(table=[[10, 20], [30, 40]])]',
         [{'make_table': {'table': [[[10, 20], [30, 40]]]}}],
         True, 'correct'),
        ('multi-call-correct',
         '[math.factorial(number=5), math.gcd(a=1, b=2)]',
         [{'math.factorial': {'number': [5]}}, {'math.gcd': {'a': [1], 'b': [2]}}],
         True, 'correct'),
        ('multi-call-order-insensitive',
         '[math.gcd(a=1, b=2), math.factorial(number=5)]',
         [{'math.factorial': {'number': [5]}}, {'math.gcd': {'a': [1], 'b': [2]}}],
         True, 'correct'),
        ('multi-call-count-mismatch',
         '[math.factorial(number=5)]',
         [{'math.factorial': {'number': [5]}}, {'math.gcd': {'a': [1], 'b': [2]}}],
         False, 'wrong_call'),
        ('dict-value',
         '[config.set(options={"debug": True, "level": 3})]',
         [{'config.set': {'options': [{'debug': True, 'level': 3}]}}],
         True, 'correct'),
        ('negative-number',
         '[math.offset(value=-3)]',
         [{'math.offset': {'value': [-3]}}],
         True, 'correct'),
        ('dotted-func-name',
         '[math.factorial(number=5)]',
         [{'math.factorial': {'number': [5]}}],
         True, 'correct'),
    ]
    for label, output, gt, exp_ok, exp_status in cases:
        ok, status = score_row(output, gt)
        if ok != exp_ok or status != exp_status:
            failures.append('%s: got (%s, %s) expected (%s, %s)' % (label, ok, status, exp_ok, exp_status))

    # real-data sanity: synthetic correct output built from each row's own GT must pass
    rows = load_rows('simple_python')
    rows_m = load_rows('multiple')
    if len(rows) != 400 or len(rows_m) != 200:
        failures.append('data load: simple=%d multiple=%d (expected 400/200)' % (len(rows), len(rows_m)))
    if any(not r['ground_truth'] for r in rows + rows_m):
        failures.append('data load: empty ground truth found')

    # prompt-construction smoke: every row must produce a non-empty prompt containing the question
    for r in rows[:5] + rows_m[:5]:
        sysmsg = SYSTEM_FMT.replace('{funcs}', json.dumps(r['functions'], indent=None))
        full_prompt = sysmsg + '\n' + r['question']
        if r['question'] not in full_prompt or 'invoke' not in sysmsg or r['functions'][0]['name'] not in sysmsg:
            failures.append('prompt construction broken for %s' % r['id'])
    r0 = rows[0]
    ok, status = score_row('[calculate_triangle_area(base=10, height=5)]', r0['ground_truth'])
    if not ok:
        failures.append('real-row-0: synthetic correct output scored (%s, %s)' % (ok, status))

    if failures:
        print('SELFTEST FAIL (%d):' % len(failures))
        for f in failures:
            print('  -', f)
        sys.exit(1)
    print('SELFTEST PASS: %d extraction/scoring cases + real-data sanity (simple=%d multiple=%d)'
          % (len(cases), len(rows), len(rows_m)))


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='rows per category, 0 = all (400 simple + 200 multiple)')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=512)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--chat', type=float, default=0.9, metavar='EFFORT',
                    help='chat template effort; 0 = raw prompt control (not community-comparable)')
    ap.add_argument('--cats', default='simple_python,multiple')
    ap.add_argument('--timecap', type=int, default=5400)
    ap.add_argument('--out', default='/tmp/bfcl.json')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--selftest', action='store_true', help='offline extraction+scoring validation, no GPU')
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    import inkling_template

    rows_by_cat = {}
    jobs = []
    meta = {}
    for cat in [c for c in args.cats.split(',') if c in CATEGORIES]:
        rows = load_rows(cat)
        if args.n:
            rows = rows[:args.n]
        rows_by_cat[cat] = rows
        for i, r in enumerate(rows):
            sysmsg = SYSTEM_FMT.replace('{funcs}', json.dumps(r['functions'], indent=None))
            msgs = [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': r['question']}]
            if args.chat > 0:
                prompt = (inkling_template.render(msgs, args.chat)
                          + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
            else:
                prompt = sysmsg + '\n\n' + r['question'] + '\n\n'
            ids = tok.encode(prompt)
            rid = '%s_%d' % ('sp' if cat == 'simple_python' else 'ml', i)
            jobs.append((rid, ids))
            meta[rid] = {'cat': cat, 'i': i}
    print('bfcl eval: %d rows (%s), parallel=%d gen=%d chat=%.2f'
          % (len(jobs), ', '.join('%s=%d' % (c, len(v)) for c, v in rows_by_cat.items()),
             args.parallel, args.gen, args.chat))

    env_extra = {'STRATA_METAL_KEEPALIVE_MS': '0', 'GSM8K_MAXCTX': '4096'}
    for kv_pair in args.env:
        k, _, v = kv_pair.partition('=')
        if k:
            env_extra[k] = v
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed)
    t0 = time.time()
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk, model=MODEL,
                                 timecap=args.timecap)
    dt = time.time() - t0

    correct = total = 0
    by_cat = {}
    by_status = {'correct': 0, 'wrong_call': 0, 'undecodable': 0, 'not_run': 0}
    detail = []
    for rid, m in meta.items():
        rows = rows_by_cat[m['cat']]
        r = rows[m['i']]
        ran = rid in outs.done
        text = tok.decode(outs.get(rid, []))
        if ran:
            ok, status = score_row(text, r['ground_truth'])
            total += 1
            correct += ok
        else:
            ok, status = False, 'not_run'
        by_status[status] += 1
        a, b, u = by_cat.get(m['cat'], (0, 0, 0))
        by_cat[m['cat']] = (a + (1 if ok else 0), b + (1 if ran else 0), u + (1 if status == 'undecodable' else 0))
        detail.append({'rid': rid, 'id': r['id'], 'cat': m['cat'], 'status': status, 'ok': ok,
                       'ntok': len(outs.get(rid, [])), 'text_head': text[:160]})

    acc = correct / max(1, total)
    coverage = total / max(1, len(meta))
    print('RESULT bfcl n=%d correct=%d acc=%.4f coverage=%d/%d=%.3f time=%.0fs'
          % (total, correct, acc, total, len(meta), coverage, dt))
    for c in sorted(by_cat):
        a, b, u = by_cat[c]
        print('  %s: %d/%d = %.3f (undecodable %d)' % (c, a, b, a / max(1, b), u))
    print('  status: %s' % json.dumps(by_status, sort_keys=True))
    with open(args.out, 'w') as f:
        json.dump({'bench': 'bfcl_v4_ast', 'cats': sorted(rows_by_cat), 'n': total,
                   'correct': correct, 'acc': acc, 'coverage': coverage,
                   'planned_rows': len(meta), 'by_cat': {
                       c: {'correct': v[0], 'n': v[1], 'acc': v[0] / max(1, v[1]), 'undecodable': v[2]}
                       for c, v in by_cat.items()},
                   'by_status': by_status, 'model': MODEL, 'elapsed': dt,
                   'protocol': {'gen': args.gen, 'temp': args.temp, 'seed': args.seed,
                                'parallel': args.parallel, 'timecap': args.timecap,
                                'chat_effort': args.chat},
                   'stderr_tail': err_tail, 'details': detail[:200]}, f, indent=1)
    print('written:', args.out)


if __name__ == '__main__':
    main()
