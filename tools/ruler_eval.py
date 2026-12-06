#!/usr/bin/env python3
"""RULER long-context eval (NVIDIA RULER, Hsieh et al. 2024) through strata-inkling --serve.

Tier-1 long-context bench — answers the retrieval / multi-hop / aggregation questions
the short harnesses cannot: 13 standard tasks (niah single x3 / multikey x3 / multivalue /
multiquery, vt, cwe, fwe, qa x2) at configurable context length.

Data is generated on first use with the OFFICIAL NVIDIA generation scripts, vendored
unmodified into ~/dageno-modelbench/bench-data/ruler/src/ (github.com/NVIDIA/RULER,
commit db43f92ff634, Apache-2.0). Corpora (Paul Graham essays, SQuAD dev-v2.0, HotpotQA
dev distractor) are downloaded lazily into the same tree. See README.ruler.md for the
full provenance chain. Nothing is pre-downloaded at install time; first run of a task
fetches only what that task needs.

Serving protocol: same GEN/GENERATE slot driver as gsm8k/math500, extended with a
per-job generation budget because RULER tasks differ by construction (niah 128,
vt 30, cwe 120, fwe 50, qa 32). Greedy decode, exact RULER scoring
(string_match_all for niah/vt/cwe/fwe, string_match_part for qa — ported verbatim
from NVIDIA's scripts/eval/synthetic/constants.py).

Usage:
  ruler_eval.py [--ctx 4096] [--tasks all|niah_single_1,vt,...] [--n 500] [--parallel P]
                [--temp T] [--seed S] [--out FILE] [--timecap S] [--dry-run]
  ruler_eval.py --selftest        # offline: generation + scoring logic only, no serve
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')

import gpu_lock
from gsm8k_eval import serve_batch as _serve_batch_fixed  # not used for serving; kept for ServeResult semantics
from gsm8k_eval import ServeResult

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('RULER_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
RULER_HOME = Path(os.environ.get('RULER_HOME', '/Users/sonder/dageno-modelbench/bench-data/ruler'))
SRC = RULER_HOME / 'src'
DEPS = RULER_HOME / 'deps'
PY = '/opt/anaconda3/envs/pytorch_venv/bin/python'
PINNED_COMMIT = 'db43f92ff634bbce1c33d1fb15858aec4bba509a'

ALL_TASKS = ['niah_single_1', 'niah_single_2', 'niah_single_3',
             'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3',
             'niah_multivalue', 'niah_multiquery',
             'vt', 'cwe', 'fwe', 'qa_1', 'qa_2']

TASK_BASE = {
    'niah': 'niah', 'variable_tracking': 'vt', 'common_words_extraction': 'cwe',
    'freq_words_extraction': 'fwe', 'qa': 'qa',
}
# RULER per-task generation budgets, verbatim from NVIDIA scripts/data/synthetic/constants.py.
TOKENS_TO_GENERATE = {'niah': 128, 'variable_tracking': 30, 'common_words_extraction': 120,
                      'freq_words_extraction': 50, 'qa': 32}

# ---------------------------------------------------------------------------
# scoring: verbatim port of NVIDIA scripts/eval/synthetic/constants.py
# ---------------------------------------------------------------------------

def string_match_part(preds, refs):
    score = sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def string_match_all(preds, refs):
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def row_score_part(pred, ref):
    return max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) if ref else 0.0


def row_score_all(pred, ref):
    return sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) if ref else 0.0


def task_family(task_name):
    """Map yaml task name to its base family by reading the vendored synthetic.yaml."""
    import yaml
    cfg = yaml.safe_load(open(SRC / 'scripts' / 'synthetic.yaml'))
    return cfg[task_name]['task']


def metric_fn_for(family):
    return row_score_part if family == 'qa' else row_score_all


# ---------------------------------------------------------------------------
# data preparation: drive the vendored NVIDIA pipeline
# ---------------------------------------------------------------------------

def ensure_ruler_src():
    if (SRC / 'scripts' / 'data' / 'prepare.py').exists():
        return
    RULER_HOME.mkdir(parents=True, exist_ok=True)
    tgz = RULER_HOME / 'ruler.tgz'
    if not tgz.exists():
        url = f'https://codeload.github.com/NVIDIA/RULER/tar.gz/{PINNED_COMMIT}'
        print(f'ruler: downloading NVIDIA/RULER@{PINNED_COMMIT[:12]} -> {tgz}')
        subprocess.run(['curl', '-sL', '--max-time', '120', '-o', str(tgz), url], check=True)
    subprocess.run(['tar', 'xzf', str(tgz), '-C', str(RULER_HOME)], check=True)
    extracted = RULER_HOME / f'RULER-{PINNED_COMMIT}'
    if SRC.exists():
        SRC.rename(RULER_HOME / 'src.bak')
    extracted.rename(SRC)


def ensure_deps():
    """wonderwords/tenacity/html2text are pip-installed into bench-data/ruler/deps
    (venv stays untouched). First run performs the install."""
    probe = os.pathsep.join([str(DEPS)] + sys.path)
    try:
        sys.path.insert(0, str(DEPS))
        import wonderwords, tenacity  # noqa
        return
    except ImportError:
        print('ruler: pip-installing generation deps into', DEPS)
        subprocess.run([PY, '-m', 'pip', 'install', '--quiet', '--target', str(DEPS),
                        'tenacity', 'wonderwords', 'html2text', 'beautifulsoup4'], check=True)
        sys.path.insert(0, str(DEPS))
        import wonderwords, tenacity  # noqa — fail loudly here if install was partial


ENGLISH_WORDS_LFS_SHA256 = 'affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca'
HOTPOT_URL = 'https://hf-mirror.com/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json'


def parallel_download(url, out_path, total=None, nchunks=16):
    """Range-parallel GET — single-stream mirrors on this network run at ~1MB/min,
    16 parallel ranges finish the 61MB hotpot file in seconds."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    req = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(req, timeout=30) as r:
        total = int(r.headers['content-length'])
    chunk = (total + nchunks - 1) // nchunks

    def get(i):
        a, b = i * chunk, min(total, (i + 1) * chunk) - 1
        rq = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(rq, timeout=120) as r:
                    return i, r.read()
            except Exception:
                if attempt == 3:
                    raise
    with ThreadPoolExecutor(max_workers=nchunks) as ex:
        parts = dict(ex.map(get, range(nchunks)))
    data = b''.join(parts[i] for i in range(nchunks))
    assert len(data) == total, (len(data), total)
    tmp = str(out_path) + '.part'
    open(tmp, 'wb').write(data)
    os.replace(tmp, out_path)


def fetch_pg_essays(jsondir):
    """Concurrent mirror of NVIDIA's download_paulgraham_essay.py — identical output
    artifact (PaulGrahamEssays.json, sorted repo txts then sorted html txts) but:
    16 concurrent fetches (the serial script takes ~20min), and github raw URLs are
    rewritten to the jsdelivr CDN (raw.githubusercontent is unreachable from this
    network; identical bytes either way since both serve the same git object)."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    import html2text
    from bs4 import BeautifulSoup
    import glob as _glob

    urls = [l.strip() for l in open(jsondir / 'PaulGrahamEssays_URLs.txt') if l.strip()]
    h = html2text.HTML2Text()
    h.ignore_images = True
    h.ignore_tables = True
    h.escape_all = True
    h.reference_links = False
    h.mark_code = False
    os.makedirs(jsondir / 'essay_repo', exist_ok=True)
    os.makedirs(jsondir / 'essay_html', exist_ok=True)

    def fetch(url):
        try:
            if '.html' in url:
                fn = url.split('/')[-1].replace('.html', '.txt')
                out = jsondir / 'essay_html' / fn
                if out.exists():
                    return ('skip', url)
                with urllib.request.urlopen(url, timeout=30) as w:
                    content = w.read().decode('unicode_escape', 'utf-8')
                soup = BeautifulSoup(content, 'html.parser')
                parsed = h.handle(str(soup.find('font')))
                open(out, 'w').write(parsed)
            else:
                fn = url.split('/')[-1]
                out = jsondir / 'essay_repo' / fn
                if out.exists():
                    return ('skip', url)
                u2 = url.replace('https://github.com/gkamradt/LLMTest_NeedleInAHaystack/raw/main/',
                                 'https://cdn.jsdelivr.net/gh/gkamradt/LLMTest_NeedleInAHaystack@main/')
                with urllib.request.urlopen(u2, timeout=30) as w:
                    content = w.read().decode('utf-8')
                open(out, 'w').write(content)
            return ('ok', url)
        except Exception as e:
            return ('fail', url, str(e))

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(fetch, urls))
    fails = [r for r in results if r[0] == 'fail']
    for f in fails:
        print('ruler: essay fetch failed:', f[1], f[2])

    files_repo = sorted(_glob.glob(str(jsondir / 'essay_repo' / '*.txt')))
    files_html = sorted(_glob.glob(str(jsondir / 'essay_html' / '*.txt')))
    text = ''
    for fp in files_repo + files_html:
        text += open(fp).read()
    json.dump({'text': text}, open(jsondir / 'PaulGrahamEssays.json', 'w'))
    print(f'ruler: PaulGrahamEssays.json written ({len(files_repo)}+{len(files_html)} files, '
          f'{len(fails)} failures tolerated — same as upstream)')


def ensure_corpora(task_names):
    """Download only the corpora the requested tasks need. english_words.json is
    git-LFS in the upstream repo: tarballs carry only the pointer, so the real object
    is fetched from media.githubusercontent.com and verified against the pinned sha256
    from the LFS pointer (integrity requirement, not a readback)."""
    import yaml
    cfg = yaml.safe_load(open(SRC / 'scripts' / 'synthetic.yaml'))
    jsondir = SRC / 'scripts' / 'data' / 'synthetic' / 'json'
    need_essay = any(cfg[t]['args'].get('type_haystack') == 'essay' for t in task_names)
    need_squad = any(cfg[t]['args'].get('dataset') == 'squad' for t in task_names)
    need_hotpot = any(cfg[t]['args'].get('dataset') == 'hotpotqa' for t in task_names)
    need_words = any(cfg[t]['task'] in ('common_words_extraction', 'freq_words_extraction') for t in task_names)

    if need_words:
        ew = jsondir / 'english_words.json'
        ok = False
        if ew.exists():
            import hashlib
            ok = hashlib.sha256(open(ew, 'rb').read()).hexdigest() == ENGLISH_WORDS_LFS_SHA256
        if not ok:
            print('ruler: fetching english_words.json git-LFS object (8.5MB, sha256-verified)')
            url = f'https://media.githubusercontent.com/media/NVIDIA/RULER/{PINNED_COMMIT}/scripts/data/synthetic/json/english_words.json'
            subprocess.run(['curl', '-sL', '--max-time', '300', '-o', str(ew), url], check=True)
            import hashlib
            if hashlib.sha256(open(ew, 'rb').read()).hexdigest() != ENGLISH_WORDS_LFS_SHA256:
                raise RuntimeError('english_words.json sha256 mismatch — refusing to generate with corrupt word list')
    if need_essay and not (jsondir / 'PaulGrahamEssays.json').exists():
        print('ruler: fetching Paul Graham essays (one-time, ~2min parallel)')
        sys.path.insert(0, str(DEPS))
        fetch_pg_essays(jsondir)
    if need_squad and not (jsondir / 'squad.json').exists():
        print('ruler: downloading SQuAD dev-v2.0 (~4MB)')
        subprocess.run(['curl', '-s', '--max-time', '300', '-o', str(jsondir / 'squad.json'),
                        'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json'], check=True)
    if need_hotpot and not (jsondir / 'hotpotqa.json').exists():
        # HF main is unreachable from this network; hf-mirror serves the identical revision
        # the upstream fallback script pins (same commit hash in download_qa_dataset.sh).
        print('ruler: downloading HotpotQA dev distractor (~61MB, parallel ranges)')
        parallel_download(HOTPOT_URL, jsondir / 'hotpotqa.json')


def gen_dir(ctx, n, seed):
    return RULER_HOME / 'generated' / f'ctx{ctx}_n{n}_s{seed}'


def prepare_task(task, ctx, n, seed):
    """Run the vendored NVIDIA prepare.py for one task; skip if already cached."""
    out_file = gen_dir(ctx, n, seed) / task / 'validation.jsonl'
    if out_file.exists():
        rows = sum(1 for _ in open(out_file))
        if rows == n:
            return out_file
    import yaml
    cfg = yaml.safe_load(open(SRC / 'scripts' / 'synthetic.yaml'))
    family = cfg[task]['task']
    print(f'ruler: generating {task} ctx={ctx} n={n} seed={seed}')
    env = dict(os.environ)
    env['PYTHONPATH'] = str(DEPS) + os.pathsep + env.get('PYTHONPATH', '')
    # prepare.py shells out to bare `python`; RULER_HOME/bin/python is a shim to the
    # bench venv so the subprocess sees wonderwords/tenacity/nltk exactly like the parent.
    env['PATH'] = str(RULER_HOME / 'bin') + os.pathsep + env.get('PATH', '')
    r = subprocess.run([PY, str(SRC / 'scripts' / 'data' / 'prepare.py'),
                        '--save_dir', str(gen_dir(ctx, n, seed)),
                        '--benchmark', 'synthetic',
                        '--task', task,
                        '--tokenizer_path', TOKD,
                        '--tokenizer_type', 'hf',
                        '--max_seq_length', str(ctx),
                        '--model_template_type', 'base',
                        '--num_samples', str(n),
                        '--random_seed', str(seed)],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0 or not out_file.exists():
        raise RuntimeError(f'prepare.py failed for {task}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    return out_file


def load_task_rows(task, ctx, n, seed):
    out_file = prepare_task(task, ctx, n, seed)
    rows = [json.loads(l) for l in open(out_file)]
    return rows[:n]


# ---------------------------------------------------------------------------
# serve driver: gsm8k slot protocol extended with per-job gen budget
# ---------------------------------------------------------------------------

def serve_batch_pergen(jobs, parallel, default_gen, gen_kwargs='', maxctx=None, timecap=3600):
    """jobs: list of (rid, ids, gen_len). Same READY/GENERATE/T/DONE/QUIT wire
    protocol as gsm8k_eval.serve_batch; each job carries its own generation budget
    because RULER tasks differ by construction. Coverage discipline identical:
    rows missing from .done are not_run, never wrong answers."""
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    maxctx = maxctx or os.environ.get('RULER_MAXCTX', '4096')
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'off',
           '--parallel', str(parallel), '--max-context', str(maxctx)]
    extra = os.environ.get('RULER_EXTRA_FLAGS', '')
    if extra:
        cli += extra.split()
    errf = open('/tmp/inkengine_ruler.stderr', 'w')
    p = gpu_lock.popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=errf, text=True, env=env)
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
        print('NO-READY')
        sys.exit(1)
    outs = ServeResult()
    active = set()
    pending = list(jobs)
    done_ct = 0
    target = len(jobs)
    done_rids = set()

    def submit(job):
        rid, ids, gen = job
        p.stdin.write('GENERATE %s %d %s' % (rid, gen, gen_kwargs) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()

    while pending and len(active) < parallel:
        j = pending.pop(0)
        submit(j)
        active.add(j[0])
    while done_ct < target and time.time() - t0 < timecap:
        line = p.stdout.readline()
        if not line:
            break
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'T' and len(parts) >= 3:
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == 'DONE' and len(parts) >= 2:
            rid = parts[1]
            done_ct += 1
            done_rids.add(rid)
            active.discard(rid)
            while pending and len(active) < parallel:
                j = pending.pop(0)
                submit(j)
                active.add(j[0])
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    try:
        p.wait(timeout=30)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    err_tail = ''
    try:
        errf.close()
        err_tail = '\n'.join(open('/tmp/inkengine_ruler.stderr').read().splitlines()[-8:])
    except Exception:
        pass
    outs.done = frozenset(done_rids)
    if done_ct < target:
        print(f'WARNING: server ended early, {done_ct}/{target} done. Unfinished rows are scored as not_run, never as wrong answers. stderr tail:\n{err_tail}')
    return outs, err_tail


# ---------------------------------------------------------------------------
# offline selftest: generation + scoring, never touches the GPU
# ---------------------------------------------------------------------------

def selftest():
    import tempfile
    # scoring correctness against hand-computed cases
    cases = [
        (row_score_all, 'The number is 1234567.', ['1234567'], 1.0),
        (row_score_all, 'the number is 1234567', ['1234567'], 1.0),          # case-insensitive
        (row_score_all, 'keys: 1111111 and 2222222', ['1111111', '2222222'], 1.0),
        (row_score_all, 'keys: 1111111', ['1111111', '2222222'], 0.5),        # partial credit
        (row_score_all, 'nothing here', ['1111111'], 0.0),
        (row_score_part, 'paris', ['Paris', 'the city of Paris'], 1.0),       # any-of match
        (row_score_part, 'london', ['Paris'], 0.0),
    ]
    for fn, pred, ref, want in cases:
        got = fn(pred, ref)
        assert abs(got - want) < 1e-9, f'{fn.__name__}({pred!r},{ref!r}) = {got}, want {want}'
    # exact equality with the upstream batch functions on a mixed batch
    preds = ['The special magic number is 7777777.', 'nope']
    refs = [['7777777'], ['1111111']]
    assert string_match_all(preds, refs) == 50.0
    assert string_match_part(preds, refs) == 50.0
    print('selftest scoring: PASS (7 row cases + upstream batch parity)')

    # generation smoke: two tiny tasks at small ctx, real NVIDIA pipeline
    n, ctx, seed = 2, 4096, 42
    ensure_ruler_src()
    ensure_deps()
    tasks = ['niah_single_1', 'vt']
    ensure_corpora(tasks)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    lens = []
    for t in tasks:
        rows = load_task_rows(t, ctx, n, seed)
        assert len(rows) == n, f'{t}: got {len(rows)} rows'
        for r in rows:
            assert r['input'] and r['outputs'], 'row missing input/outputs'
            ids = tok.encode(r['input'] + r.get('answer_prefix', ''))
            lens.append(len(ids))
            assert len(ids) <= ctx, f'{t} row {r["index"]}: prompt {len(ids)} tok exceeds ctx {ctx}'
            # verify the gold answer is actually present in the context (niah/vt are extractive)
            if t == 'niah_single_1':
                assert all(a in r['input'] for a in r['outputs']), f'{t}: answer not in context'
    print(f'selftest generation: PASS — {sum(len(load_task_rows(t, ctx, n, seed)) for t in tasks)} rows, '
          f'prompt len min/med/max = {min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)} tok (ctx {ctx})')
    print('SELFTEST PASS')


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', type=int, default=4096, help='context length tier: 4096/16384/65536')
    ap.add_argument('--tasks', default='all', help='comma list or "all" (13 standard tasks)')
    ap.add_argument('--n', type=int, default=500, help='samples per task (RULER standard: 500)')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=42, help='generation seed (RULER default 42)')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--out', default='')
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='wrap prompts in Inkling chat template (default off: RULER base protocol)')
    ap.add_argument('--timecap', type=int, default=14400,
                    help='wall-clock batch budget in seconds; unfinished rows are not_run, never wrong')
    ap.add_argument('--dry-run', action='store_true',
                    help='generate data + build jobs + score synthetic outputs, never starts serve')
    ap.add_argument('--selftest', action='store_true', help='offline selftest, then exit')
    ap.add_argument('--max-context', type=int, default=0, help='engine --max-context (default ctx)')
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    tasks = ALL_TASKS if args.tasks == 'all' else [t.strip() for t in args.tasks.split(',') if t.strip()]
    unknown = [t for t in tasks if t not in ALL_TASKS]
    if unknown:
        print(f'unknown tasks: {unknown}; valid: {ALL_TASKS}')
        sys.exit(2)

    ensure_ruler_src()
    ensure_deps()
    ensure_corpora(tasks)

    import yaml
    task_cfgs = yaml.safe_load(open(SRC / 'scripts' / 'synthetic.yaml'))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

    jobs, meta = [], {}
    skipped_long = 0
    t_load = time.time()
    for task in tasks:
        family = task_cfgs[task]['task']
        gen_len = TOKENS_TO_GENERATE[family]
        rows = load_task_rows(task, args.ctx, args.n, args.seed)
        for r in rows:
            rid = '%s_%d' % (task, r['index'])
            body = r['input'] + r.get('answer_prefix', '')
            prompt = chat_render(body) if chat_render else body
            ids = tok.encode(prompt)
            if len(ids) + gen_len > (args.max_context or args.ctx):
                skipped_long += 1
                continue
            jobs.append((rid, ids, gen_len))
            meta[rid] = {'task': task, 'family': family, 'outputs': r['outputs'],
                         'gen_len': gen_len, 'index': r['index'],
                         'prompt_tokens': len(ids)}
    print(f'ruler eval: {len(jobs)} rows over {len(tasks)} tasks, ctx={args.ctx} n={args.n} parallel={args.parallel}'
          + (f' ({skipped_long} rows skipped: prompt+gen > maxctx)' if skipped_long else ''))

    if args.dry_run:
        # Offline end-to-end: same scoring path as live, with a canned oracle output that
        # emits the first gold answer. Perfect oracle must score 100 on every task —
        # any lower number exposes a scoring/extraction bug without touching the GPU.
        outs = ServeResult()
        done = set()
        for rid, ids, gen in jobs:
            golds = meta[rid]['outputs']
            fake = tok.encode(' '.join(golds))
            outs[rid] = fake
            done.add(rid)
        outs.done = frozenset(done)
        err_tail = ''
        print(f'dry-run: oracle completions injected for {len(done)} rows (no serve started)')
    else:
        env_extra = {}
        for kv_pair in args.env:
            k, _, v = kv_pair.partition('=')
            if k:
                env_extra[k] = v
        for k, v in env_extra.items():
            os.environ[k] = v
        gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed) if args.temp > 0 else 'temperature=0 seed=%d ' % args.seed
        t0 = time.time()
        outs, err_tail = serve_batch_pergen(jobs, args.parallel, 0, gk,
                                            maxctx=args.max_context or args.ctx, timecap=args.timecap)

    correct = 0.0
    total = 0
    total_jobs = len(meta)
    ntok = 0
    detail = []
    per_task = {}
    for rid, m in meta.items():
        toks = outs.get(rid, [])
        ran = rid in outs.done
        ntok += len(toks)
        text = tok.decode(toks)
        fn = metric_fn_for(m['family'])
        sc = 0.0
        if ran:
            total += 1
            sc = fn(text, m['outputs'])
            correct += sc
            a, b, c = per_task.get(m['task'], (0.0, 0, 0))
            per_task[m['task']] = (a + sc, b + 1, c)
        else:
            a, b, c = per_task.get(m['task'], (0.0, 0, 0))
            per_task[m['task']] = (a, b, c + 1)
        detail.append({'rid': rid, 'task': m['task'], 'status': 'finished' if ran else 'not_run',
                       'score': sc, 'ntok': len(toks), 'prompt_tokens': m['prompt_tokens'],
                       'pred': text[:300], 'gold': m['outputs'][:8]})
    acc = correct / max(1, total)
    coverage = total / max(1, total_jobs)
    task_scores = {}
    for t in tasks:
        a, b, nr = per_task.get(t, (0.0, 0, 0))
        task_scores[t] = {'score': round(100.0 * a / max(1, b), 2) if b else None,
                          'n': b, 'not_run': nr, 'planned_n': len([r for r in meta.values() if r['task'] == t])}
    scored = [v['score'] for v in task_scores.values() if v['score'] is not None]
    overall = round(sum(scored) / max(1, len(scored)), 2)
    cov_note = f' coverage={total}/{total_jobs}={coverage:.3f}' if total < total_jobs else ''
    print(f'RESULT ctx={args.ctx} n_rows={total} score={overall}{cov_note} tok_total={ntok}')
    for t in tasks:
        v = task_scores[t]
        print(f'  {t}: {v["score"]} (n={v["n"]}' + (f', not_run={v["not_run"]}' if v['not_run'] else '') + ')')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'bench': 'ruler', 'ctx': args.ctx, 'n': total, 'total_jobs': total_jobs,
                       'coverage': coverage, 'score': overall,
                       'per_task': task_scores,
                       'time_s': time.time() - t_load, 'tok_total': ntok,
                       'env': dict(kv_pair.split('=', 1) for kv_pair in args.env if '=' in kv_pair),
                       'stderr_tail': err_tail,
                       'data_provenance': {
                           'generator': f'NVIDIA/RULER@{PINNED_COMMIT}',
                           'seed': args.seed, 'num_samples_per_task': args.n,
                           'max_seq_length': args.ctx},
                       'protocol': {'temp': args.temp, 'parallel': args.parallel,
                                    'timecap': args.timecap, 'chat_effort': args.chat,
                                    'per_task_gen': TOKENS_TO_GENERATE, 'model': MODEL},
                       'detail': detail}, f)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
