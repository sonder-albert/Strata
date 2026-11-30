#!/usr/bin/env python3
"""Teacher-forced KLD / top-agreement distribution-drift eval (EXL3 protocol).

Measures how much a student's next-token distribution drifts from a teacher's
on a fixed 6-domain prompt set (tools/kld_prompts.json). Float64 accumulation
over the full 200,058-token unpadded vocabulary, following
vcruz305/Top-and-KLD / EXL3's score_shifted_f64.v1 contract:

  - Same-row metrics at every position: KL(P_teacher || Q_student) in nats
    (mean + p50/p95/p99), total variation distance, top-1 agreement,
    top-5 agreement (teacher argmax inside student top-5).
  - Shifted next-token metrics against ids[1:]: teacher/student NLL and
    perplexity, exact two-sided binomial McNemar test on correctness flips.
  - Aggregation token-weighted, per domain + overall.

PROVIDER STATUS (2026-11-30 investigation, do not re-derive):
  - torch  : implemented. HF checkpoint dir (bf16) via
             AutoModelForImageTextToText -> AutoModelForCausalLM fallback.
             CPU (default) or --device mps|cuda. NO GPU is touched unless the
             caller explicitly passes --device.
  - strata : provider stub NOT implemented yet, but the engine-side channel it
             needs NOW EXISTS (2026-11-30, engine/src/inkling2/ink_serve.h):
             the opt-in serve command
               SCORE <req_id> [topk=N] <ids>
             runs a synchronous teacher-forced forward over the ids in contiguous
             prefill chunks and streams per-position top-K logits:
               SCORE_BEGIN <req_id> len=<L> k=<keff> rows=<L> cand=<0|1>
               SK <req_id> <pos> <k> <ids_b64> <vals_b64>     one per position,
                     ascending; pos i is the distribution AFTER consuming ids[i],
                     i.e. it predicts ids[i+1] — exactly iter_logits' row contract.
                     ids_b64/vals_b64 are base64 of keff little-endian int32 /
                     float32, pair-aligned, ordered larger-logit-first then
                     smaller-id-first on equal logits (the forward_batch_cand
                     contract); val[j] is the raw logit (softcap already applied)
                     of token ids[j]. keff = min(topk, 128, vocab); default 64.
               SCORE_DONE <req_id> <rows> <ms>
               SCORE_ERR <req_id> <reason>  mid-run abort (rows already streamed
                     stay valid); parse/validation errors answer ERR <msg>;
                     a busy server answers QUEUED <req_id> <depth> first.
             Semantics the provider implementation must respect:
               * rows are exact forward values, not an approximation;
               * K is a TRUNCATION of the distribution — the full-vocab softmax
                 normalization this file performs is then approximate (tail mass
                 unseen). For a drift GATE comparing two checkpoints of the same
                 model family this is the accepted design; top-K mass coverage
                 should be reported alongside the metrics;
               * SCORE is text-only and synchronous inside the serve loop: run it
                 on a dedicated engine instance, never the production serve;
               * scoring borrows a slot and resets it; concurrent generation KV
                 is untouched but decode pauses for the duration.
             Provider implementation is the NEXT step (serve driver + base64
             reassembly into [T, K] arrays + tail-mass-aware scoring); until
             then --provider strata exits 3 instead of fabricating zeros.

  - Teacher logits can be cached to disk (--teacher-cache DIR) as fp16 memmap
    rows, so one teacher pass serves many student passes. The SELF-CHECK must
    therefore use the cache-free interleaved path (fp16 cache round-trip
    breaks bit-identity; see --self-check docs).

Usage:
  # identical-model sanity (must be exactly zero drift):
  kld_eval.py --self-check --teacher ~/dageno-modelbench/hf-bf16 --rows 2

  # real drift measurement, teacher pass cached for later students:
  kld_eval.py --teacher ~/dageno-modelbench/hf-bf16 \
              --student ~/dageno-modelbench/hf-noloop-bf16 \
              --teacher-cache /tmp/kld-teachercache \
              --out kld_result.json

  # math/driver unit test, no weights, no model load:
  kld_eval.py --self-test

Memory honesty: one bf16 Inkling-2-Mini load is ~26GB. The default
interleaved mode holds BOTH models -> heavy swapping on the 32GB M1 Max.
--teacher-cache halves peak residency (one model at a time) at the cost of
~0.8GB/row fp16 disk. Nothing in this file loads weights implicitly; both
modes print the plan before starting.
"""
import argparse
import base64
import json
import math
import os
import sys
import time

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROMPTS = os.path.join(TOOLS_DIR, 'kld_prompts.json')

# --------------------------------------------------------------------------
# prompt set IO
# --------------------------------------------------------------------------

def encode_ids(ids):
    arr = np.asarray(ids, dtype='<u4')
    return base64.b64encode(arr.tobytes()).decode('ascii')


def decode_ids(s):
    arr = np.frombuffer(base64.b64decode(s), dtype='<u4')
    return arr.astype(np.int64).tolist()


def load_prompt_rows(path):
    """kld_prompts.json: {format, domains: {name: n_rows}, rows: [{domain, text, ids_b64}]}."""
    with open(path) as f:
        doc = json.load(f)
    if doc.get('format') != 'kld_prompts.v1':
        raise ValueError('unknown prompt-file format: %r' % doc.get('format'))
    rows = []
    for r in doc['rows']:
        ids = decode_ids(r['ids_b64'])
        rows.append({'domain': r['domain'], 'ids': ids, 'row_id': r.get('row_id', '')})
    return doc, rows


# --------------------------------------------------------------------------
# scoring core — pure numpy, float64, unit-testable without any model
# --------------------------------------------------------------------------

def score_positions(teach, stud):
    """teach/stud: [T, V] float32/float64 logits of one chunk, aligned rows.

    Returns float64 partials. Memory-conscious: allocates two [T, V] float64
    copies for log-probs; callers pass chunks sized to keep that acceptable.
    """
    teach = np.asarray(teach, dtype=np.float64)
    stud = np.asarray(stud, dtype=np.float64)
    if teach.shape != stud.shape:
        raise ValueError('logits shape mismatch: %s vs %s' % (teach.shape, stud.shape))
    T, V = teach.shape
    lse_t = np.logaddexp.reduce(teach, axis=1)          # [T] logsumexp
    lse_s = np.logaddexp.reduce(stud, axis=1)
    lp_t = teach - lse_t[:, None]                       # [T, V] log-probs
    lp_s = stud - lse_s[:, None]
    p_t = np.exp(lp_t)
    kl = (p_t * (lp_t - lp_s)).sum(axis=1)              # [T]
    tv = np.abs(p_t - np.exp(lp_s)).sum(axis=1) * 0.5
    t_top1 = lp_t.argmax(axis=1)                        # [T]
    s_top1 = lp_s.argmax(axis=1)
    k5 = min(5, V)
    s_top5 = np.argpartition(lp_s, -k5, axis=1)[:, -k5:]
    in_top5 = (s_top5 == t_top1[:, None]).any(axis=1)
    top1_agree = (t_top1 == s_top1)
    return {
        'T': T,
        'kl': kl,
        'tv_sum': float(tv.sum(dtype=np.float64)),
        'top1_hits': int(top1_agree.sum()),
        'top5_hits': int(in_top5.sum()),
        'lp_t': lp_t,
        'lp_s': lp_s,
    }


def shifted_stats(lp_t, lp_s, ids, row_offset):
    """Next-token NLL for positions row_offset..row_offset+T-1 predicting
    ids[pos+1]. lp_* are [T, V] log-prob rows for those positions."""
    T, V = lp_t.shape
    nll_t = 0.0
    nll_s = 0.0
    corr_t = np.zeros(T, dtype=bool)
    corr_s = np.zeros(T, dtype=bool)
    t1 = lp_t.argmax(axis=1)
    s1 = lp_s.argmax(axis=1)
    for i in range(T):
        nxt = ids[row_offset + i + 1]
        nll_t -= lp_t[i, nxt]
        nll_s -= lp_s[i, nxt]
        corr_t[i] = (t1[i] == nxt)
        corr_s[i] = (s1[i] == nxt)
    return nll_t, nll_s, corr_t, corr_s


def mcnemar_exact_p(b, c):
    """Exact two-sided binomial McNemar p-value for discordant pairs
    b (teacher correct, student wrong) and c (student correct, teacher wrong)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    loghalf = -n * math.log(2.0)
    terms = []
    for x in range(k + 1):
        terms.append(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + loghalf)
    m = max(terms)
    s = sum(math.exp(t - m) for t in terms)
    tail = math.exp(m) * s
    return min(1.0, 2.0 * tail)


class DomainAccum:
    def __init__(self):
        self.n_tokens = 0
        self.kl_sum = 0.0
        self.kl_vals = []           # per-position, for percentiles
        self.tv_sum = 0.0
        self.top1_hits = 0
        self.top5_hits = 0
        self.nll_t_sum = 0.0
        self.nll_s_sum = 0.0
        self.n_shifted = 0
        self.mc_b = 0               # teacher right, student wrong
        self.mc_c = 0               # student right, teacher wrong

    def absorb(self, chunk_stats, nll_t, nll_s, corr_t, corr_s):
        self.n_tokens += chunk_stats['T']
        self.kl_sum += float(chunk_stats['kl'].sum(dtype=np.float64))
        self.kl_vals.append(chunk_stats['kl'].astype(np.float32))
        self.tv_sum += chunk_stats['tv_sum']
        self.top1_hits += chunk_stats['top1_hits']
        self.top5_hits += chunk_stats['top5_hits']
        self.nll_t_sum += nll_t
        self.nll_s_sum += nll_s
        self.n_shifted += len(corr_t)
        self.mc_b += int((corr_t & ~corr_s).sum())
        self.mc_c += int((corr_s & ~corr_t).sum())

    def merge(self, other):
        self.n_tokens += other.n_tokens
        self.kl_sum += other.kl_sum
        self.kl_vals.extend(other.kl_vals)
        self.tv_sum += other.tv_sum
        self.top1_hits += other.top1_hits
        self.top5_hits += other.top5_hits
        self.nll_t_sum += other.nll_t_sum
        self.nll_s_sum += other.nll_s_sum
        self.n_shifted += other.n_shifted
        self.mc_b += other.mc_b
        self.mc_c += other.mc_c

    def report(self):
        n = max(1, self.n_tokens)
        kl = np.concatenate(self.kl_vals) if self.kl_vals else np.zeros(1, dtype=np.float32)
        ns = max(1, self.n_shifted)
        return {
            'n_tokens': self.n_tokens,
            'kld': self.kl_sum / n,
            'kld_p50': float(np.percentile(kl, 50)),
            'kld_p95': float(np.percentile(kl, 95)),
            'kld_p99': float(np.percentile(kl, 99)),
            'tv': self.tv_sum / n,
            'top1_agree': self.top1_hits / n,
            'top5_agree': self.top5_hits / n,
            'teacher_nll': self.nll_t_sum / ns,
            'student_nll': self.nll_s_sum / ns,
            'teacher_ppl': math.exp(min(700.0, self.nll_t_sum / ns)),
            'student_ppl': math.exp(min(700.0, self.nll_s_sum / ns)),
            'mcnemar': {'b': self.mc_b, 'c': self.mc_c, 'p': mcnemar_exact_p(self.mc_b, self.mc_c)},
        }


# --------------------------------------------------------------------------
# torch provider
# --------------------------------------------------------------------------

class TorchProvider:
    """Per-position logits from an HF checkpoint. Yields chunks of float32
    logits [Tc, V] plus the position offset, so the scorer never holds a whole
    row's logits at once. Prefill chunks of `chunk` positions."""
    def __init__(self, ckpt, device='cpu', chunk=512):
        self.ckpt = ckpt
        self.device = device
        self.chunk = chunk
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from transformers import AutoModelForImageTextToText, AutoModelForCausalLM
        t0 = time.time()
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                self.ckpt, torch_dtype=torch.bfloat16)
        except Exception as e:
            print('  image-text-to-text load failed (%s); AutoModelForCausalLM fallback' % e, flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.ckpt, torch_dtype=torch.bfloat16)
        model.to(self.device)  # plain move: device_map='cpu' needs accelerate (engram lesson)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        print('  loaded %s on %s in %.0fs' % (self.ckpt, self.device, time.time() - t0), flush=True)
        self._model = model
        return model

    def iter_logits(self, ids):
        """Yields (pos_offset, logits_np float32 [Tc, V]) covering positions
        0..len(ids)-1. Position i's row is the distribution AFTER consuming
        ids[i], i.e. it predicts position i+1 (standard causal shift)."""
        import torch
        model = self._load()
        inp_all = torch.tensor([ids], device=self.device)
        pos = 0
        past = None
        L = len(ids)
        with torch.no_grad():
            while pos < L:
                end = min(L, pos + self.chunk)
                inp = inp_all[:, pos:end]
                out = model(input_ids=inp, use_cache=True, past_key_values=past)
                past = out.past_key_values
                lg = out.logits[0].float().cpu().numpy()   # [Tc, V]
                yield pos, lg
                del out, lg
                pos = end
        del past, inp_all
        if self.device == 'mps':
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


def open_strata_provider():
    sys.stderr.write(
        'FATAL: --provider strata is not executable yet — the harness-side\n'
        'driver is unwritten. The engine-side channel EXISTS: the SCORE serve\n'
        'command streams teacher-forced per-position top-K logits (see the\n'
        'module docstring PROVIDER STATUS section for the exact wire format).\n'
        'Needed next: a serve driver that issues SCORE and reassembles the\n'
        'base64 SK rows into the [T, K] arrays the scorer consumes.\n')
    sys.exit(3)


# --------------------------------------------------------------------------
# fp16 teacher cache
# --------------------------------------------------------------------------

def cache_path(cache_dir, row_id):
    safe = row_id.replace('/', '_')
    return os.path.join(cache_dir, safe + '.f16'), os.path.join(cache_dir, safe + '.meta.json')


def cache_write(cache_dir, row_id, ids_len, vocab, logits_iter):
    """Stream-write fp16 logits to disk as they arrive.
    Layout: raw little-endian fp16 array [len, vocab], row-major."""
    os.makedirs(cache_dir, exist_ok=True)
    fpath, mpath = cache_path(cache_dir, row_id)
    tmp = fpath + '.tmp'
    with open(tmp, 'wb') as f:
        for pos, lg in logits_iter:
            f.write(np.asarray(lg, dtype='<f2').tobytes())
    os.replace(tmp, fpath)
    with open(mpath, 'w') as f:
        json.dump({'row_id': row_id, 'len': ids_len, 'vocab': vocab, 'dtype': 'fp16',
                   'endianness': 'little', 'layout': 'row-major [len, vocab]'}, f)
    return fpath


def cache_read(cache_dir, row_id):
    fpath, mpath = cache_path(cache_dir, row_id)
    if not (os.path.exists(fpath) and os.path.exists(mpath)):
        return None
    with open(mpath) as f:
        meta = json.load(f)
    arr = np.memmap(fpath, dtype='<f2', mode='r', shape=(meta['len'], meta['vocab']))
    return arr


def iter_cached_chunks(arr, chunk):
    L = arr.shape[0]
    pos = 0
    while pos < L:
        end = min(L, pos + chunk)
        yield pos, np.asarray(arr[pos:end], dtype=np.float32)
        pos = end


# --------------------------------------------------------------------------
# comparison driver
# --------------------------------------------------------------------------

def compare_row(teacher_iter, student_iter, ids, accum,
                witness_rows=None, row_id=''):
    """Iterate teacher/student chunk streams in lockstep; absorb stats.
    Guards: shapes must cover len(ids) positions; logits must be finite;
    both streams must produce identical position coverage; extra chunks
    beyond the row are a provider bug and fatal."""
    t_iter = iter(teacher_iter)
    s_iter = iter(student_iter)
    covered = 0
    while covered < len(ids):
        try:
            tpos, tlg = next(t_iter)
        except StopIteration:
            raise RuntimeError('teacher logits stream ended early at pos %d (row %s)' % (covered, row_id))
        try:
            spos, slg = next(s_iter)
        except StopIteration:
            raise RuntimeError('student logits stream ended early at pos %d (row %s)' % (covered, row_id))
        if tpos != spos or tlg.shape[0] != slg.shape[0]:
            raise RuntimeError('chunk misalignment: teacher pos %d shape %s vs student pos %d shape %s'
                               % (tpos, tlg.shape, spos, slg.shape))
        if tlg.shape[1] != slg.shape[1]:
            raise RuntimeError('vocab mismatch: teacher %d vs student %d' % (tlg.shape[1], slg.shape[1]))
        if not np.isfinite(tlg).all() or not np.isfinite(slg).all():
            raise RuntimeError('non-finite logits at pos %d (row %s) — vacuity guard: refusing to score'
                               % (tpos, row_id))
        st = score_positions(tlg, slg)
        # shifted stats: position L-1 has no next token inside the row
        last_in_chunk = min(tlg.shape[0], len(ids) - 1 - tpos)
        if last_in_chunk > 0:
            nll_t, nll_s, corr_t, corr_s = shifted_stats(
                st['lp_t'][:last_in_chunk], st['lp_s'][:last_in_chunk], ids, tpos)
        else:
            nll_t = nll_s = 0.0
            corr_t = corr_s = np.zeros(0, dtype=bool)
        accum.absorb(st, nll_t, nll_s, corr_t, corr_s)
        if witness_rows is not None and len(witness_rows) < 3 and tpos == 0:
            lp_t, lp_s = st['lp_t'], st['lp_s']
            for w in range(min(3, lp_t.shape[0])):
                witness_rows.append({
                    'row_id': row_id, 'pos': int(tpos + w),
                    'teacher_top1': int(lp_t[w].argmax()),
                    'teacher_top1_logp': float(lp_t[w].max()),
                    'student_top1': int(lp_s[w].argmax()),
                    'student_top1_logp': float(lp_s[w].max()),
                    'target_next_id': int(ids[tpos + w + 1]) if tpos + w + 1 < len(ids) else -1,
                })
        covered += tlg.shape[0]
    for extra, name in ((t_iter, 'teacher'), (s_iter, 'student')):
        try:
            pos, lg = next(extra)
            raise RuntimeError('%s logits stream produced extra chunk at pos %d beyond row length (row %s)'
                               % (name, pos, row_id))
        except StopIteration:
            pass


# --------------------------------------------------------------------------
# self-test: synthetic distributions, no model, no weights
# --------------------------------------------------------------------------

def self_test():
    rng = np.random.RandomState(0)
    V, T = 1024, 64
    t = rng.randn(T, V).astype(np.float32) * 2.0

    # 1. identical distributions -> KL exactly 0, agreements exactly 1
    acc = DomainAccum()
    st = score_positions(t, t.copy())
    ids = rng.randint(0, V, size=T + 2).tolist()
    nll_t, nll_s, ct, cs = shifted_stats(st['lp_t'], st['lp_s'], ids, 0)
    acc.absorb(st, nll_t, nll_s, ct, cs)
    rep = acc.report()
    assert rep['kld'] == 0.0, rep['kld']
    assert rep['tv'] == 0.0
    assert rep['top1_agree'] == 1.0 and rep['top5_agree'] == 1.0
    assert rep['teacher_nll'] == rep['student_nll']
    assert rep['mcnemar']['p'] == 1.0  # b == c == 0

    # 2. closed-form check on 2 symbols: teacher [2,0], student [1,0]
    lt = np.array([[2.0, 0.0]] * 4, dtype=np.float32)
    ls = np.array([[1.0, 0.0]] * 4, dtype=np.float32)
    st2 = score_positions(lt, ls)
    e2 = math.exp(2.0)
    p0 = e2 / (e2 + 1)
    q0 = math.e / (math.e + 1)
    kl_expected = p0 * math.log(p0 / q0) + (1 - p0) * math.log((1 - p0) / (1 - q0))
    assert abs(st2['kl'][0] - kl_expected) < 1e-6, (st2['kl'][0], kl_expected)

    # 3. mild distortion -> positive KL everywhere
    s = t + rng.randn(T, V).astype(np.float32) * 0.05
    st3 = score_positions(t, s)
    assert st3['kl'].min() > -1e-7      # KL non-negative up to float noise
    assert st3['kl'].mean() > 0.0

    # 4. identical models -> identical correctness arrays
    assert (ct == cs).all()

    # 5. mcnemar sanity
    assert mcnemar_exact_p(20, 0) < 1e-3
    assert mcnemar_exact_p(10, 10) == 1.0

    # 6. prompt codec round-trip incl. big ids and zero
    ids = [1, 200001, 300000, 0, 199999]
    assert decode_ids(encode_ids(ids)) == ids

    # 7. compare_row end-to-end on synthetic streams, incl. witness + guards
    class FakeProv:
        def __init__(self, mat, chunk):
            self.mat = mat
            self.chunk = chunk
        def stream(self, L):
            pos = 0
            while pos < L:
                end = min(L, pos + self.chunk)
                yield pos, self.mat[pos:end]
                pos = end
    mat = rng.randn(T, V).astype(np.float32)
    fp = FakeProv(mat, 16)
    acc2 = DomainAccum()
    wit = []
    ids2 = rng.randint(0, V, size=T).tolist()
    compare_row(fp.stream(T), fp.stream(T), ids2, acc2, witness_rows=wit, row_id='synthetic')
    r2 = acc2.report()
    assert r2['kld'] == 0.0 and r2['top1_agree'] == 1.0
    assert acc2.n_tokens == T
    assert len(wit) == 3 and wit[0]['teacher_top1'] == wit[0]['student_top1']

    # 8. vacuity guards fire: truncated stream must raise
    try:
        compare_row(fp.stream(T - 1), fp.stream(T), ids2, DomainAccum(), row_id='x')
        raise AssertionError('truncated stream was not caught')
    except RuntimeError as e:
        assert ('ended early' in str(e)) or ('misalignment' in str(e))

    print('SELF-TEST PASS: scorer math, compare_row, witness, guards, codec all correct')
    return 0


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description='teacher-forced KLD / top-agreement drift eval (EXL3 protocol)')
    ap.add_argument('--teacher', default='', help='HF checkpoint dir of the teacher (reference) model')
    ap.add_argument('--student', default='', help='HF checkpoint dir of the student model; empty + --self-check = teacher')
    ap.add_argument('--provider', default='torch', choices=['torch', 'strata'],
                    help='logits backend; strata is not yet executable (see module docstring)')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'],
                    help='torch device. Default cpu. mps/cuda touch the GPU — the caller owns that decision')
    ap.add_argument('--prompts', default=DEFAULT_PROMPTS)
    ap.add_argument('--rows', type=int, default=0, help='cap total rows (0 = all); round-robin across domains')
    ap.add_argument('--rows-per-domain', type=int, default=0, help='cap rows per domain (0 = all)')
    ap.add_argument('--chunk', type=int, default=512, help='prefill chunk positions per forward')
    ap.add_argument('--teacher-cache', default='',
                    help='directory for fp16 teacher logits cache; reuses rows already present')
    ap.add_argument('--self-check', action='store_true',
                    help='student := teacher. Drift must be exactly zero; fails (exit 2) if '
                         'KLD > 1e-9, TV > 1e-9 or top1 != 1. Uses the interleaved bit-exact '
                         'path, never the fp16 cache.')
    ap.add_argument('--self-test', action='store_true', help='synthetic math test; no weights')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    if args.self_test:
        sys.exit(self_test())

    if args.provider == 'strata':
        open_strata_provider()

    doc, rows = load_prompt_rows(args.prompts)
    if args.rows_per_domain:
        seen = {}
        capped = []
        for r in rows:
            n = seen.get(r['domain'], 0)
            if n < args.rows_per_domain:
                capped.append(r)
                seen[r['domain']] = n + 1
        rows = capped
    if args.rows:
        by_dom = {}
        for r in rows:
            by_dom.setdefault(r['domain'], []).append(r)
        picked = []
        i = 0
        while len(picked) < args.rows:
            progressed = False
            for d in sorted(by_dom):
                if i < len(by_dom[d]):
                    picked.append(by_dom[d][i])
                    progressed = True
                    if len(picked) >= args.rows:
                        break
            if not progressed:
                break
            i += 1
        rows = picked
    if not rows:
        sys.stderr.write('FATAL: prompt file %s yields zero rows\n' % args.prompts)
        sys.exit(2)

    if not args.teacher:
        sys.stderr.write('FATAL: --teacher is required (HF checkpoint dir)\n')
        sys.exit(2)

    student_ckpt = args.student or (args.teacher if args.self_check else '')
    if not student_ckpt:
        sys.stderr.write('FATAL: --student is required unless --self-check\n')
        sys.exit(2)

    interleaved = args.self_check or not args.teacher_cache
    print('kld_eval: %d rows, domains=%s' % (len(rows), sorted(doc['domains'])), flush=True)
    print('  teacher=%s' % args.teacher, flush=True)
    print('  student=%s%s' % (student_ckpt, ' (self-check: must be bit-identical)' if args.self_check else ''), flush=True)
    print('  device=%s chunk=%d mode=%s' % (
        args.device, args.chunk,
        'interleaved' if interleaved else 'teacher-cache ' + args.teacher_cache), flush=True)
    if args.self_check and args.teacher_cache:
        print('  NOTE: self-check forces interleaved mode (fp16 cache is not bit-exact)', flush=True)

    teacher = TorchProvider(args.teacher, device=args.device, chunk=args.chunk)
    same_object = (os.path.abspath(student_ckpt) == os.path.abspath(args.teacher))
    student = teacher if same_object else TorchProvider(student_ckpt, device=args.device, chunk=args.chunk)
    if same_object and not args.self_check:
        print('  WARNING: teacher and student are the same checkpoint — expecting zero drift '
              '(this is only useful as a sanity run)', flush=True)

    domains = {}
    witness_rows = []
    t_start = time.time()

    for ri, row in enumerate(rows):
        ids = row['ids']
        dom = row['domain']
        acc = domains.setdefault(dom, DomainAccum())
        row_id = row['row_id'] or ('row%d' % ri)

        if interleaved:
            compare_row(teacher.iter_logits(ids), student.iter_logits(ids), ids, acc,
                        witness_rows=witness_rows, row_id=row_id)
        else:
            cached = cache_read(args.teacher_cache, row_id)
            if cached is None:
                print('  [cache miss] teacher forward row %s (%d pos)' % (row_id, len(ids)), flush=True)
                gen = teacher.iter_logits(ids)
                pos0, lg0 = next(gen)
                if pos0 != 0:
                    raise RuntimeError('teacher stream did not start at pos 0')
                vocab = lg0.shape[1]

                def chained():
                    yield pos0, lg0
                    for x in gen:
                        yield x
                cache_write(args.teacher_cache, row_id, len(ids), vocab, chained())
                cached = cache_read(args.teacher_cache, row_id)
            else:
                print('  [cache hit] teacher row %s' % row_id, flush=True)
            compare_row(iter_cached_chunks(cached, args.chunk), student.iter_logits(ids), ids, acc,
                        witness_rows=witness_rows, row_id=row_id)

        print('  row %d/%d %-12s %d pos (%.0fs elapsed)' % (ri + 1, len(rows), dom, len(ids), time.time() - t_start),
              flush=True)

    overall = DomainAccum()
    for d, acc in domains.items():
        if acc.n_tokens:
            overall.merge(acc)

    report = {
        'format': 'kld_eval.v1',
        'protocol': 'teacher-forced full-vocab float64, same-row KLD + shifted NLL (Top-and-KLD contract)',
        'teacher': args.teacher,
        'student': student_ckpt,
        'self_check': bool(args.self_check),
        'provider': 'torch',
        'device': args.device,
        'prompts': os.path.abspath(args.prompts),
        'n_rows': len(rows),
        'domains': {d: acc.report() for d, acc in sorted(domains.items()) if acc.n_tokens},
        'overall': overall.report(),
        'n_tokens': overall.n_tokens,
        'witness_rows': witness_rows,
        'elapsed_s': round(time.time() - t_start, 1),
    }

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=1)
        print('written: %s' % args.out, flush=True)

    ov = report['overall']
    print('RESULT kld=%.5f top1=%.4f top5=%.4f tv=%.4f teacher_ppl=%.3f student_ppl=%.3f '
          'n_tokens=%d mcnemar_p=%.3g' % (
              ov['kld'], ov['top1_agree'], ov['top5_agree'], ov['tv'],
              ov['teacher_ppl'], ov['student_ppl'], ov['n_tokens'], ov['mcnemar']['p']), flush=True)

    if args.self_check:
        ok = ov['kld'] <= 1e-9 and ov['top1_agree'] == 1.0 and ov['tv'] <= 1e-9
        if ok:
            print('SELF-CHECK PASS: identical model -> zero drift (harness cannot be vacuously green)')
            sys.exit(0)
        print('SELF-CHECK FAIL: identical model produced nonzero drift — the pipeline is broken, '
              'do not trust any measurement', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
