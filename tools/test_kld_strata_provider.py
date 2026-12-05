#!/usr/bin/env python3
"""End-to-end tests for the kld_eval strata provider — no GPU, no weights.

Embeds a deterministic fake serve binary (--fake-serve MODE, see bottom) that
speaks the exact SCORE wire protocol from ink_serve.h, then drives the real
kld_eval main() against it as a subprocess. Also unit-tests the sparse scoring
math (union + boundary imputation + coverage bound) and reruns the original
kld_eval --self-test.

Run:  python3 tools/test_kld_strata_provider.py
"""
import base64
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import kld_eval as ke

VOCAB = 200058


# --------------------------------------------------------------------------
# fake serve: deterministic SCORE protocol speaker
# --------------------------------------------------------------------------

def fake_row(c, pos, k, salt, flat):
    """Deterministic top-K row for the position that consumed token c.
    ids are a consecutive window into the vocab starting at c+1+salt; vals
    strictly decreasing with tiny deterministic jitter that never reorders.
    salt derives from the model name so two different 'models' genuinely
    diverge while identical ones are bit-identical."""
    j = np.arange(k, dtype=np.int64)
    ids = (int(c) + 1 + salt + j) % VOCAB
    if flat:
        vals = np.full(k, 1.0, dtype=np.float64)
    else:
        vals = 10.0 - 0.5 * j
        jitter = ((int(c) * 7919 + pos * 613 + j * 104729) % 977) / 977.0 * 0.01
        vals = vals + jitter
    return ids.astype('<i4'), vals.astype('<f4')


def b64(arr):
    return base64.b64encode(arr.tobytes()).decode('ascii')


def fake_serve_main(argv):
    """Protocol speaker. Modes:
      normal     — correct behavior
      shortrows  — SCORE_DONE reports len-1 rows (row-count mismatch)
      drop_tail  — silently drops the final SK row but reports full rows
      disorder   — emits SK pos 1 before pos 0
      score_err  — aborts mid-run with SCORE_ERR
      parseerr   — answers ERR to every SCORE
      flat       — flat logits, coverage collapses (warning path)
    """
    mode = 'normal'
    model = ''
    args = list(argv)
    if '--fake-serve' in args:
        i = args.index('--fake-serve')
        mode = args[i + 1]
    if '--native' in args:
        model = args[args.index('--native') + 1]
    salt = (sum(ord(ch) for ch in os.path.basename(model)) * 37) % 101
    sys.stdout.write('READY v1 fake-serve\n')
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        w = line.split()
        if w[0] == 'QUIT':
            return 0
        if w[0] != 'SCORE':
            sys.stdout.write('ERR unknown command\n')
            sys.stdout.flush()
            continue
        rid = w[1]
        topk = 64
        for tok in w[2:-1]:
            if tok.startswith('topk='):
                topk = int(tok.split('=', 1)[1])
        k = max(1, min(topk, 128))
        ids = [int(x) for x in w[-1].split(',') if x != '']
        L = len(ids)
        if mode == 'parseerr':
            sys.stdout.write('ERR simulated parse failure\n')
            sys.stdout.flush()
            continue
        sys.stdout.write('SCORE_BEGIN %s len=%d k=%d rows=%d cand=1\n' % (rid, L, k, L))
        sys.stdout.flush()
        n_emit = L
        if mode == 'drop_tail':
            n_emit = L - 1
        elif mode == 'score_err':
            n_emit = max(1, L // 2)
        order = list(range(n_emit))
        if mode == 'disorder' and n_emit >= 2:
            order[0], order[1] = order[1], order[0]
        for pos in order:
            rids, rvals = fake_row(ids[pos], pos, k, salt, mode == 'flat')
            sys.stdout.write('SK %s %d %d %s %s\n' % (rid, pos, k, b64(rids), b64(rvals)))
            sys.stdout.flush()
        if mode == 'score_err':
            sys.stdout.write('SCORE_ERR %s simulated_fault\n' % rid)
            sys.stdout.flush()
            continue
        done_rows = L - 1 if mode == 'shortrows' else L
        sys.stdout.write('SCORE_DONE %s %d 0.5\n' % (rid, done_rows))
        sys.stdout.flush()
    return 0


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def make_exe(tmpdir, mode):
    path = os.path.join(tmpdir, 'fake-serve-%s.sh' % mode)
    with open(path, 'w') as f:
        f.write('#!/bin/sh\nexec %s %s --fake-serve %s "$@"\n'
                % (sys.executable, os.path.abspath(__file__), mode))
    os.chmod(path, 0o755)
    return path


def make_prompts(tmpdir):
    rng = np.random.RandomState(7)
    rows = []
    for i in range(4):
        ids = rng.randint(0, 5000, size=40).tolist()
        rows.append({'domain': 'wiki' if i % 2 == 0 else 'code',
                     'row_id': 't%d' % i, 'ids_b64': ke.encode_ids(ids)})
    doc = {'format': 'kld_prompts.v1', 'domains': {'wiki': 2, 'code': 2}, 'rows': rows}
    path = os.path.join(tmpdir, 'prompts.json')
    with open(path, 'w') as f:
        json.dump(doc, f)
    return path


def run_eval(argv):
    return subprocess.run([sys.executable, os.path.join(TOOLS, 'kld_eval.py')] + argv,
                          capture_output=True, text=True, timeout=300)


# --------------------------------------------------------------------------
# unit tests: sparse math
# --------------------------------------------------------------------------

def test_sparse_math():
    rng = np.random.RandomState(0)

    # 1. identical rows -> exactly zero drift, full agreement
    ids = np.array([3, 1, 7], dtype=np.int64)
    vals = np.array([2.0, 1.0, 0.0])
    st = ke.sparse_pos_stats(ids, vals, None, ids.copy(), vals.copy(), None, VOCAB, target=99)
    assert st['kl'] == 0.0 and st['tv'] == 0.0, st
    assert st['top1_agree'] and st['top5_hit']
    assert st['nll_t'] == st['nll_s'] and st['corr_t'] == st['corr_s']

    # 2. closed-form union+imputation: teacher topK {5,9} logits [2,0],
    #    student topK {5} logit [1]. union={5,9}; student imputes token 9 at
    #    its boundary 1.0 -> student logits [1,1] -> probs [.5,.5].
    ti = np.array([5, 9], dtype=np.int64)
    tv = np.array([2.0, 0.0])
    si = np.array([5], dtype=np.int64)
    sv = np.array([1.0])
    st = ke.sparse_pos_stats(ti, tv, None, si, sv, None, VOCAB)
    e2 = math.exp(2.0)
    p5 = e2 / (e2 + 1.0)
    p9 = 1.0 / (e2 + 1.0)
    kl_expected = p5 * math.log(p5 / 0.5) + p9 * math.log(p9 / 0.5)
    assert abs(st['kl'] - kl_expected) < 1e-12, (st['kl'], kl_expected)
    assert st['imputed_mass'] > 0.0   # student mass on token 9 is imputed

    # 3. coverage lower bound: flat logits over k of vocab -> bound == k/V;
    #    realistic peaked logits (~0.5/rank decay) -> bound very close to 1.
    #    NOTE: the worst-case bound is the tightest possible given only the
    #    top-K; a slowly decaying head legitimately yields a loose bound — that
    #    is the honest signal, not a bug.
    k = 64
    flat_vals = np.zeros(k)
    flat_ids = np.arange(k, dtype=np.int64)
    st_flat = ke.sparse_pos_stats(flat_ids, flat_vals, None, flat_ids, flat_vals.copy(), None, VOCAB)
    assert abs(st_flat['cov_t'] - k / VOCAB) < 1e-9, st_flat['cov_t']
    peak_vals = 20.0 - 0.5 * np.arange(k, dtype=np.float64)
    st_peak = ke.sparse_pos_stats(flat_ids, peak_vals, None, flat_ids, peak_vals.copy(), None, VOCAB)
    assert st_peak['cov_t'] > 0.999999, st_peak['cov_t']

    # 4. exact coverage from the dense adapter beats the bound and is correct
    row = rng.randn(VOCAB).astype(np.float32) * 2.0
    ids_k, vals_k, cov = ke.dense_topk_row(row, k)
    assert len(ids_k) == k and len(np.unique(ids_k)) == k
    assert (np.diff(vals_k) <= 0).all(), 'vals must be non-increasing'
    m = row.astype(np.float64).max()
    brute = float(np.exp(row.astype(np.float64) - m).sum())
    exact = float(np.exp(vals_k - m).sum() / brute)
    assert abs(cov - exact) < 1e-12, (cov, exact)
    # top-k ids really are the k largest logits
    rest = np.setdiff1d(np.arange(VOCAB), ids_k)
    assert row[ids_k].min() >= row[rest].max()
    # tie order check: equal logits -> smaller id first
    tie_row = np.zeros(10, dtype=np.float32)
    tie_ids, tie_vals, _ = ke.dense_topk_row(tie_row, 4)
    assert list(tie_ids) == [0, 1, 2, 3], tie_ids

    # 5. agreement metrics are exact under truncation: teacher argmax inside
    #    student top-K even when sets differ
    ti = np.array([42, 7], dtype=np.int64)
    tv = np.array([5.0, 4.0])
    si = np.array([42, 9], dtype=np.int64)
    sv = np.array([5.0, 4.9])
    st = ke.sparse_pos_stats(ti, tv, None, si, sv, None, VOCAB)
    assert st['top1_agree'] and st['teacher_top1'] == 42 and st['student_top1'] == 42

    # 6. compare_row_sparse end-to-end on synthetic streams + guards
    def stream(rows):
        for pos, (i, v) in enumerate(rows):
            yield pos, i, v, None
    rngm = rng.randn(9, 16).astype(np.float64)
    rows = []
    for r in rngm:
        ids_k, vals_k, _ = ke.dense_topk_row(r, 8)
        rows.append((ids_k, vals_k))
    acc = ke.DomainAccum()
    ids_row = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    ke.compare_row_sparse(stream(rows), stream(rows), ids_row, acc, row_id='syn')
    rep = acc.report()
    assert rep['kld'] == 0.0 and rep['top1_agree'] == 1.0
    assert acc.n_tokens == 9
    assert 'coverage' in rep   # lower-bound coverage present for sparse sides
    # truncated stream must raise
    try:
        ke.compare_row_sparse(stream(rows[:5]), stream(rows), ids_row, ke.DomainAccum(), row_id='x')
        raise AssertionError('truncated sparse stream was not caught')
    except RuntimeError as e:
        assert 'ended early' in str(e), str(e)
    # extra rows must raise
    try:
        ke.compare_row_sparse(stream(rows + rows[:1]), stream(rows), ids_row, ke.DomainAccum(), row_id='x')
        raise AssertionError('extra sparse rows were not caught')
    except RuntimeError as e:
        assert 'extra row' in str(e), str(e)
    # non-finite must raise
    bad = [(rows[0][0], rows[0][1] * 0.0 + np.nan)] + rows[1:]
    try:
        ke.compare_row_sparse(stream(bad), stream(rows), ids_row, ke.DomainAccum(), row_id='x')
        raise AssertionError('non-finite sparse row was not caught')
    except RuntimeError as e:
        assert 'non-finite' in str(e), str(e)
    print('unit: sparse math, coverage bound, dense adapter, guards PASS')


# --------------------------------------------------------------------------
# end-to-end tests: real kld_eval main against the fake serve
# --------------------------------------------------------------------------

def test_end_to_end():
    tmp = tempfile.mkdtemp(prefix='kld_strata_test_')
    prompts = make_prompts(tmp)
    exe_ok = make_exe(tmp, 'normal')

    # 1. self-check: identical model, both sides strata -> zero drift, exit 0
    out_json = os.path.join(tmp, 'selfcheck.json')
    r = run_eval(['--provider', 'strata', '--teacher', 'fake.strata', '--self-check',
                  '--strata-exe', exe_ok, '--prompts', prompts, '--no-engine-lock',
                  '--out', out_json])
    assert r.returncode == 0, 'self-check failed:\n%s\n%s' % (r.stdout[-3000:], r.stderr[-3000:])
    assert 'SELF-CHECK PASS' in r.stdout
    assert 'RESULT kld=0.00000 top1=1.0000' in r.stdout, r.stdout[-2000:]
    rep = json.load(open(out_json))
    assert rep['truncation']['topk'] == 64
    cov = rep['overall']['coverage']
    assert cov['teacher_mean'] > 0.999, cov   # peaked fake rows: bound still high
    assert cov['imputed_mass_mean'] == 0.0    # identical unions: nothing imputed
    assert rep['strata_witness'], 'strata witness missing'
    assert '--draft off' in rep['strata_witness'][0]['launch']
    print('e2e: strata self-check zero-drift PASS (draft off pinned in witness)')

    # 2. nonzero drift: different model names -> different salted windows
    out2 = os.path.join(tmp, 'drift.json')
    r = run_eval(['--provider', 'strata', '--teacher', 'alpha.strata', '--student', 'beta.strata',
                  '--strata-exe', exe_ok, '--prompts', prompts, '--no-engine-lock', '--out', out2])
    assert r.returncode == 0, 'drift run failed:\n%s\n%s' % (r.stdout[-3000:], r.stderr[-3000:])
    rep2 = json.load(open(out2))
    ov = rep2['overall']
    assert ov['kld'] > 1e-6, 'expected genuine nonzero drift, got %r' % ov['kld']
    assert 0.0 <= ov['top1_agree'] < 1.0
    assert rep2['witness_rows'], 'witness rows missing'
    assert rep2['witness_rows'][0].get('truncated') is True
    print('e2e: nonzero drift detected kld=%.4f top1=%.3f PASS' % (ov['kld'], ov['top1_agree']))

    # 3. vacuity guards through the full pipeline
    for mode, needle in (('shortrows', 'rows='),
                         ('drop_tail', 'SK rows'),
                         ('disorder', 'out of order'),
                         ('score_err', 'simulated_fault'),
                         ('parseerr', 'simulated parse failure')):
        exe_bad = make_exe(tmp, mode)
        r = run_eval(['--provider', 'strata', '--teacher', 'fake.strata', '--self-check',
                      '--strata-exe', exe_bad, '--prompts', prompts, '--no-engine-lock'])
        assert r.returncode != 0, 'mode %s should have failed but exited 0:\n%s' % (mode, r.stdout[-2000:])
        blob = r.stderr + r.stdout
        assert needle in blob, 'mode %s: expected %r in output:\n%s' % (mode, needle, blob[-3000:])
    print('e2e: vacuity guards (row count, dropped tail, disorder, SCORE_ERR, ERR) all fire PASS')

    # 4. flat logits -> coverage collapse -> WARNING but not failure
    exe_flat = make_exe(tmp, 'flat')
    r = run_eval(['--provider', 'strata', '--teacher', 'fake.strata', '--self-check',
                  '--strata-exe', exe_flat, '--prompts', prompts, '--no-engine-lock'])
    assert r.returncode == 0, 'flat coverage should warn, not fail:\n%s' % r.stderr[-2000:]
    assert 'WARNING' in r.stdout and 'coverage' in r.stdout, r.stdout[-2000:]
    print('e2e: low coverage warns without failing PASS')

    # 5. dense-adapter mixed-mode math: identical synthetic dense rows through
    #    the mixed sparse path must give zero drift (the production teacher-cache
    #    + strata-student combination scores exactly this way)
    rng = np.random.RandomState(11)
    # scale 8: iid-Gaussian logits need a steep scale to be LM-like peaked;
    # scale 2 would genuinely sit at ~9% top-64 coverage (measured), which is
    # a property of Gaussian data, not of the adapter
    mat = rng.randn(25, VOCAB).astype(np.float32) * 8.0

    def dense_chunks():
        yield 0, mat[:12]
        yield 12, mat[12:]
    acc = ke.DomainAccum()
    ids_row = rng.randint(0, VOCAB, size=25).tolist()
    ke.compare_row_sparse(ke.adapt_dense_rows(dense_chunks(), 64),
                          ke.adapt_dense_rows(dense_chunks(), 64),
                          ids_row, acc, row_id='mixed')
    rep = acc.report()
    assert rep['kld'] == 0.0 and rep['top1_agree'] == 1.0
    assert rep['coverage']['teacher_mean'] > 0.9   # exact coverage, peaked rows
    print('e2e: mixed dense-adapter path zero-drift + exact coverage PASS')

    # 6. production combination: pre-populated fp16 teacher cache (cache hit,
    #    no weight load) + live strata student through the real CLI
    rng2 = np.random.RandomState(23)
    cache_dir = os.path.join(tmp, 'teachercache')
    os.makedirs(cache_dir)
    import base64 as b64mod
    with open(prompts) as f:
        pdoc = json.load(f)
    for row in pdoc['rows']:
        ids = ke.decode_ids(row['ids_b64'])
        L = len(ids)
        dense = rng2.randn(L, 2048).astype(np.float32) * 6.0   # small-vocab synthetic
        fpath = os.path.join(cache_dir, row['row_id'] + '.f16')
        dense.astype('<f2').tofile(fpath)
        with open(os.path.join(cache_dir, row['row_id'] + '.meta.json'), 'w') as f:
            json.dump({'row_id': row['row_id'], 'len': L, 'vocab': 2048, 'dtype': 'fp16',
                       'endianness': 'little', 'layout': 'row-major [len, vocab]'}, f)
    out3 = os.path.join(tmp, 'mixed.json')
    r = run_eval(['--teacher-provider', 'torch', '--teacher', 'nonexistent-hf-dir',
                  '--student-provider', 'strata', '--student', 'beta.strata',
                  '--strata-exe', exe_ok, '--prompts', prompts, '--no-engine-lock',
                  '--teacher-cache', cache_dir, '--out', out3])
    assert r.returncode == 0, 'mixed cache+strata run failed:\n%s\n%s' % (r.stdout[-3000:], r.stderr[-3000:])
    assert '[cache hit]' in r.stdout, r.stdout[-2000:]
    rep3 = json.load(open(out3))
    assert rep3['provider'] == {'teacher': 'torch', 'student': 'strata'}
    assert rep3['overall']['n_tokens'] > 0
    assert 'coverage' in rep3['overall']
    print('e2e: teacher-cache + strata student production combination PASS')

    # 7. original torch self-test must still pass unchanged
    r = subprocess.run([sys.executable, os.path.join(TOOLS, 'kld_eval.py'), '--self-test'],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and 'SELF-TEST PASS' in r.stdout, r.stderr[-2000:]
    print('e2e: original kld_eval --self-test still PASS')


if __name__ == '__main__':
    if '--fake-serve' in sys.argv:
        sys.exit(fake_serve_main(sys.argv[1:]))
    test_sparse_math()
    test_end_to_end()
    print('ALL STRATA PROVIDER TESTS PASS')
