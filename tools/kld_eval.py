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
  - torch-stream : implemented (2026-12-02). PACKED NVFP4 checkpoint (hf-orig)
             with per-layer streamed expert dequant — the memory-safe replacement
             for the bf16 torch teacher, which needs ~50GB+ and memory-murdered
             this machine once (watchdog hard reboot 2026-12-01). CPU-only;
             same iter_logits chunk+KV contract as torch. See tools/stream_teacher.py
             and docs/inkling-optimization/nvfp4-torch/STREAM-TEACHER-VALIDATION.md.
  - strata : implemented (2026-11-30). Drives the serve binary's opt-in SCORE
             command (engine/src/inkling2/ink_serve.h, commit e14dde178):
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
TRUNCATED-SCORING SEMANTICS (sparse mode, active whenever either side is strata):
  SCORE streams top-K (default 64, hard cap 128) instead of full-vocab rows.
  Both sides — including a dense torch/cache teacher, which is first reduced
  to its own top-K — are scored under ONE uniform contract:
    * per position, take the UNION of both sides' observed top-K token ids;
    * a union token unobserved on a side is IMPUTED at that side's own minimum
      observed (boundary) logit — a strict upper bound on its true logit,
      since every unobserved token ranked below all observed ones. This is the
      generous-to-the-tail choice: it can only understate drift, never invent
      it, and unlike -inf imputation it never produces inf KL;
    * each side is renormalized to a proper distribution within the union
      (assuming softmax over post-softcap logits, per the engine contract);
    * KL / TV / NLL / perplexity are computed on those renormalized
      distributions. Top-1/top-5 agreement and McNemar correctness are EXACT
      (not approximations): both argmaxes are always inside the observed top-K.
    * shifted NLL evaluates the target token inside the same imputed frame
      (target added to the union if absent), so teacher and student NLL stay
      commensurable within one row comparison — but the target never enters
      the same-row KL/TV union, so an arbitrary target id cannot couple into
      the drift metric.
  Coverage reporting: per position and side, the softmax mass captured by that
  side's own top-K. For a dense teacher this is EXACT (full-vocab normalizer
  known at extraction time). For a strata side the tail is unobservable, so
  what is reported is the worst-case LOWER BOUND
      cov >= S / (S + (V - k) * exp(x_min))
  with S = sum(exp(topK logits)), x_min the boundary logit, V the assumed
  vocab (--vocab-size, default 200058): the bound pretends every one of the
  V-k unobserved tokens sits infinitesimally below the boundary, which cannot
  be exceeded in reality. Mean/min coverage travels with the per-domain and
  overall metrics; mean < 0.9 prints a WARNING (not a failure — the gate
  decision stays with the operator). The mean fraction of union mass that was
  imputed rather than observed is reported alongside as imputed_mass.

  - Teacher logits can be cached to disk (--teacher-cache DIR) as fp16 memmap
    rows, so one teacher pass serves many student passes. The SELF-CHECK must
    therefore use the cache-free interleaved path (fp16 cache round-trip
    breaks bit-identity; see --self-check docs).

TRUNCATION BIAS ANALYSIS (wave42 addition, derivation + throughput budget):

1. Exact decomposition. With U = union of both sides' top-K supports:
     KL(P||Q) = p(U) · KL_renorm_head + p(U) · ln(p(U)/q(U)) + P(ū) · ln(P(ū)/Q(ū))
   The engine's SCORE rows give us term 1 exactly (up to boundary imputation
   inside U). Term 2 is computable approximately (coverage as mass proxy).
   Term 3 is signed and unobservable: quantization noise concentrated in the
   tail can push it either way. Top-1/top-5/McNemar are EXACT regardless.
2. When is the bias dangerous? Teacher-forced next-token distributions are
   extremely peaked (top-1 often > 0.9). With k=128 the coverage is typically
   1 - 1e-6 or better, so terms 2-3 are ~1e-6 nats — negligible against
   EXL3-scale drift (0.04-0.19) or even SQ10-scale drift (~1e-3). BUT for
   same-family comparisons (SQ10 vs SQ10-variant, drift ~1e-5..1e-4) the
   truncation noise floor is the same order as the signal. Verdict: sparse
   k=128 is a sound COMPARATIVE detector (same truncation both sides, per-row
   coverage reported); absolute magnitude claims need the anchor mode.
3. Anchor mode throughput (topk=V=200058, both strata sides):
   transport (8 + V*4*4/3) B ≈ 1.07 MB/position → 2.2 GB per 2K-token row
   per side. ink_top_k_ids insertion selection is O(V·K) ≈ 4e10 ops/row at
   K=V — ~20-60 s per ROW of host CPU in the engine itself. A 48-row eval
   would take days. At topk=1024 (STRATA_INK_NO_CAND=1, engine does the
   selection host-side): selection ~0.2-1 s/position, transport 8.7 KB/pos
   → per 2K row ≈ 8-33 min per side. That is the feasible calibration tier:
   k=1024 on a few anchor rows, run rarely, to bound the sparse-mode floor.
   Full-vocab transport mode is implemented but documented as impractical;
   any real full-vocab need is an engine-side decision (raw-float streaming),
   NOT to be worked around in this harness.
4. fp16 teacher cache: the torch-teacher fp16 roundtrip is NOT bit-exact —
   fine for teacher reference (stable across students), never for self-check.

Usage:
  # identical-model sanity (must be exactly zero drift):
  kld_eval.py --self-check --teacher ~/dageno-modelbench/hf-bf16 --rows 2

  # real drift measurement, teacher pass cached for later students:
  kld_eval.py --teacher ~/dageno-modelbench/hf-bf16 \
              --student ~/dageno-modelbench/hf-noloop-bf16 \
              --teacher-cache /tmp/kld-teachercache \
              --out kld_result.json

  # .strata-vs-.strata gate through the serve SCORE channel (top-K truncated):
  kld_eval.py --provider strata \
              --teacher ~/dageno-modelbench/base.strata \
              --student ~/dageno-modelbench/sq10.strata \
              --out kld_strata.json

  # mixed: cached torch teacher logits vs strata student — one teacher pass
  # (fp16 dense cache) serves every later strata student:
  kld_eval.py --teacher-provider torch --teacher ~/dageno-modelbench/hf-bf16 \
              --student-provider strata --student ~/dageno-modelbench/sq10.strata \
              --teacher-cache /tmp/kld-teachercache \
              --out kld_mixed.json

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
    if doc.get('format') not in ('kld_prompts.v1', 'kld_prompts.v2'):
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
        self.kl_mc_sum = 0.0
        self.mass_corr_vals = []
        self.kl_vals = []           # per-position, for percentiles
        self.tv_sum = 0.0
        self.top1_hits = 0
        self.top5_hits = 0
        self.nll_t_sum = 0.0
        self.nll_s_sum = 0.0
        self.n_shifted = 0
        self.mc_b = 0               # teacher right, student wrong
        self.mc_c = 0               # student right, teacher wrong
        # sparse-mode coverage diagnostics (empty in the dense torch path)
        self.cov_t_vals = []
        self.cov_s_vals = []
        self.imputed_vals = []
        self.tgt_in_topk = 0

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

    def absorb_sparse(self, T, kl_arr, tv_sum, top1_hits, top5_hits,
                      nll_t, nll_s, corr_t, corr_s, cov_t, cov_s, imputed, tgt_in_topk=0,
                      kl_mc_arr=None, mass_corr_vals=None):
        self.n_tokens += T
        self.kl_sum += float(kl_arr.sum(dtype=np.float64))
        if kl_mc_arr is not None:
            self.kl_mc_sum += float(kl_mc_arr.sum(dtype=np.float64))
        if mass_corr_vals:
            self.mass_corr_vals.extend(mass_corr_vals)
        self.kl_vals.append(kl_arr.astype(np.float32))
        self.tv_sum += tv_sum
        self.top1_hits += top1_hits
        self.top5_hits += top5_hits
        self.nll_t_sum += nll_t
        self.nll_s_sum += nll_s
        self.n_shifted += len(corr_t)
        ct = np.asarray(corr_t, dtype=bool)
        cs = np.asarray(corr_s, dtype=bool)
        self.mc_b += int((ct & ~cs).sum())
        self.mc_c += int((cs & ~ct).sum())
        self.cov_t_vals.extend(cov_t)
        self.cov_s_vals.extend(cov_s)
        self.imputed_vals.extend(imputed)
        self.tgt_in_topk += tgt_in_topk

    def merge(self, other):
        self.n_tokens += other.n_tokens
        self.kl_sum += other.kl_sum
        self.kl_mc_sum += getattr(other, 'kl_mc_sum', 0.0)
        self.mass_corr_vals.extend(getattr(other, 'mass_corr_vals', []))
        self.kl_vals.extend(other.kl_vals)
        self.tv_sum += other.tv_sum
        self.top1_hits += other.top1_hits
        self.top5_hits += other.top5_hits
        self.nll_t_sum += other.nll_t_sum
        self.nll_s_sum += other.nll_s_sum
        self.n_shifted += other.n_shifted
        self.mc_b += other.mc_b
        self.mc_c += other.mc_c
        self.cov_t_vals.extend(other.cov_t_vals)
        self.cov_s_vals.extend(other.cov_s_vals)
        self.imputed_vals.extend(other.imputed_vals)
        self.tgt_in_topk += other.tgt_in_topk

    def report(self):
        n = max(1, self.n_tokens)
        kl = np.concatenate(self.kl_vals) if self.kl_vals else np.zeros(1, dtype=np.float32)
        ns = max(1, self.n_shifted)
        rep = {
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
        if self.cov_t_vals:
            ct = np.asarray(self.cov_t_vals)
            cs = np.asarray(self.cov_s_vals)
            im = np.asarray(self.imputed_vals)
            mc = np.asarray(self.mass_corr_vals) if self.mass_corr_vals else np.zeros(1)
            rep['coverage'] = {
                'teacher_mean': float(ct.mean()), 'teacher_min': float(ct.min()),
                'student_mean': float(cs.mean()), 'student_min': float(cs.min()),
                'imputed_mass_mean': float(im.mean()),
                'target_in_topk_frac': self.tgt_in_topk / max(1, self.n_shifted),
                'note': 'exact for dense sides; worst-case lower bound for strata sides',
            }
            rep['truncation'] = {
                'kld_head': rep['kld'],
                'kld_mass_corrected': self.kl_mc_sum / n,
                'mass_corr_mean': float(mc.mean()),
                'mass_corr_absmax': float(np.abs(mc).max()),
                'decomposition': ('exact KL = p(U)*KL_head + p(U)*ln(p(U)/q(U)) + tail; '
                                  'kld_mass_corrected adds the first correction using coverage '
                                  'as a lower-bound proxy for union mass; the tail term '
                                  'P(u-)ln(P(u-)/Q(u-)) is unobservable and signed — its floor '
                                  'is P(u-)ln P(u-) (negative). For quantization-drift magnitudes '
                                  'see docs: with coverage ~1-1e-6 the corrections are ~1e-6 nats, '
                                  'negligible vs EXL3-scale KL 0.04-0.19, but NOT negligible vs '
                                  'a same-family SQ10-vs-SQ10-variant drift of <1e-4 — calibrate '
                                  'absolute claims with the full-vocab anchor mode (topk>=vocab).'),
            }
        return rep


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


# --------------------------------------------------------------------------
# strata provider — serve SCORE driver, streaming per-position sparse rows
# --------------------------------------------------------------------------

# INK_EXE (the eval orchestrator's pool shim) takes precedence over the raw binary:
# a raw spawn while the pool holds a resident engine is the double-weights-in-memory
# hazard the shim exists to prevent (2026-12-04 ops correction; vsl_kld_gate reaches
# the engine through this module, so the fix belongs here, not in each harness).
STRATA_EXE = os.environ.get('INK_EXE',
    '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
KINK_CANDIDATES = 128
COVERAGE_WARN_THRESHOLD = 0.9


def decode_sk_ids(s, k, row_desc):
    raw = base64.b64decode(s)
    if len(raw) != 4 * k:
        raise RuntimeError('SK ids blob is %d bytes, expected %d for k=%d (%s)'
                           % (len(raw), 4 * k, k, row_desc))
    return np.frombuffer(raw, dtype='<i4').astype(np.int64)


def decode_sk_vals(s, k, row_desc):
    raw = base64.b64decode(s)
    if len(raw) != 4 * k:
        raise RuntimeError('SK vals blob is %d bytes, expected %d for k=%d (%s)'
                           % (len(raw), 4 * k, k, row_desc))
    return np.frombuffer(raw, dtype='<f4').astype(np.float64)


class StrataProvider:
    """Per-position top-K logits from a strata-inkling --serve instance via the
    SCORE command. Owns the engine subprocess (spawned lazily on first use,
    reused across rows). iter_sparse(ids) yields (pos, ids_topk int64 [k],
    vals float64 [k], cov_exact None) one position at a time in ascending
    order; cov is None because the tail is unobservable (the scorer computes
    the worst-case lower bound itself).

    draft off is forced at launch: teacher forcing must never interact with
    the draft/verify machinery (the SCORE path is structurally draft-free
    inside the engine, but the flag pins that contract at the CLI level and
    is asserted in the witness).

    engine_chunk: the serve prefill chunk drives the SCORE row batch size
    (ink_serve.h: rows_per_step = chunk in candidate mode). The Metal runner's
    candidate path computes unembed for at most 64 logits rows per forward
    (ink_metal_runner.h: n_lg = min(M, 64), b_logits capacity 64 rows) — with
    chunk > 64 the topk read-side walks b_logits rows that were never written
    (uninitialized/unified-memory garbage), yielding silently corrupted top-K
    rows and, where the garbage is non-finite, a mid-run SCORE_ERR nonfinite
    (q50, rid kld2027599564x1133 at pos 189/1133). 64 is therefore the hard
    ceiling and the default; 16 would engage the fused unembed+topk path but
    costs 4x the host syncs for no exactness benefit (the 17..64-row trunk-mm
    route is the SCORE contract anyway).
    """
    def __init__(self, model, exe=STRATA_EXE, topk=64, max_context=4096,
                 use_gpu_lock=True, stderr_path='/tmp/inkengine_kld.stderr',
                 engine_chunk=64):
        if engine_chunk > 64:
            raise ValueError('engine_chunk %d > 64 exceeds the runner candidate-logits capacity '
                             '(b_logits is 64 rows; larger SCORE batches read uninitialized rows '
                             '— see class docstring / q50 nonfinite verdict)' % engine_chunk)
        self.model = model
        self.exe = exe
        self.topk = topk
        self.max_context = max_context
        self.use_gpu_lock = use_gpu_lock
        self.stderr_path = stderr_path
        self.engine_chunk = engine_chunk
        self._p = None
        self._stderr_f = None

    def _ensure(self):
        if self._p is not None and self._p.poll() is None:
            return self._p
        import subprocess
        env = dict(os.environ)
        env['STRATA_METAL_KEEPALIVE_MS'] = '0'
        # topk > kInkCandidates(128) requires the full-row fallback path: cand mode
        # hard-clamps keff at 128. STRATA_INK_NO_CAND=1 switches the engine to the
        # full-row fallback (ink_serve.h:758), where keff can reach V — at the cost
        # of O(V*K) insertion selection per row in ink_top_k_ids (~200M ops at k=1024)
        # plus (8+V*4/3) bytes/position of base64 transport. Use only for anchor
        # calibration runs; see module docstring TRUNCATION BIAS ANALYSIS.
        if self.topk > KINK_CANDIDATES:
            env['STRATA_INK_NO_CAND'] = '1'
        # --draft off: teacher forcing, no speculative path may engage.
        cli = [self.exe, '--serve', '--native', self.model, '--draft', 'off',
               '--parallel', '1', '--max-context', str(self.max_context),
               '--chunk', str(self.engine_chunk)]
        self._stderr_f = open(self.stderr_path, 'w')
        if self.use_gpu_lock:
            import gpu_lock
            popen = gpu_lock.popen
        else:
            popen = subprocess.Popen
        p = popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                  stderr=self._stderr_f, text=True, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('strata serve exited before READY (model %s); see %s'
                                   % (self.model, self.stderr_path))
            if line.startswith('READY '):
                self._p = p
                return p
        raise RuntimeError('strata serve did not print READY within 900s (model %s)' % self.model)

    def iter_sparse(self, ids):
        """Yields (pos, ids_topk, vals, None) for pos 0..len(ids)-1 ascending.
        Raises RuntimeError on any protocol violation — partial/missing rows,
        out-of-order positions, wrong blob sizes, ERR/SCORE_ERR propagation."""
        p = self._ensure()
        L = len(ids)
        if L >= self.max_context:
            raise RuntimeError('row length %d >= engine max-context %d — pass a larger --max-context'
                               % (L, self.max_context))
        rid = 'kld%d' % int(time.time() * 1e6 % 2**31) + 'x%d' % L
        line = 'SCORE %s topk=%d %s\n' % (rid, self.topk, ','.join(map(str, ids)))
        p.stdin.write(line)
        p.stdin.flush()

        def fail(msg):
            raise RuntimeError('SCORE protocol violation (rid %s, model %s): %s' % (rid, self.model, msg))

        # wait for SCORE_BEGIN (first line must be the begin)
        while True:
            line = p.stdout.readline()
            if not line:
                fail('serve stdout EOF before SCORE_BEGIN (engine died? see %s)' % self.stderr_path)
            line = line.strip()
            if not line:
                continue
            w = line.split()
            if w[0] == 'SCORE_BEGIN':
                if len(w) < 2 or w[1] != rid:
                    fail('SCORE_BEGIN for unexpected rid %r' % (w[1] if len(w) > 1 else line))
                kv = dict(t.split('=', 1) for t in w[2:] if '=' in t)
                try:
                    blen, bk, brows = int(kv['len']), int(kv['k']), int(kv['rows'])
                except (KeyError, ValueError):
                    fail('malformed SCORE_BEGIN header: %r' % line)
                if blen != L or brows != L:
                    fail('SCORE_BEGIN len=%d rows=%d, expected %d' % (blen, brows, L))
                break
            if w[0] == 'ERR':
                fail('engine answered ERR: %s' % ' '.join(w[1:]))
            if w[0] == 'QUEUED':
                fail('unexpected QUEUED — parallel=1 SCORE submissions are strictly serialized')
            fail('expected SCORE_BEGIN, got %r' % line)

        pos = -1
        next_pos = 0
        while True:
            line = p.stdout.readline()
            if not line:
                fail('serve stdout EOF mid-stream after %d/%d rows' % (next_pos, L))
            line = line.strip()
            if not line:
                continue
            w = line.split()
            if w[0] == 'SK':
                if len(w) != 6 or w[1] != rid:
                    fail('malformed or foreign SK line: %r' % line[:120])
                try:
                    spos, sk = int(w[2]), int(w[3])
                except ValueError:
                    fail('non-numeric SK pos/k: %r' % line[:120])
                if spos != next_pos:
                    fail('SK rows out of order or missing: expected pos %d, got %d' % (next_pos, spos))
                ids_k = decode_sk_ids(w[4], sk, 'pos %d' % spos)
                vals_k = decode_sk_vals(w[5], sk, 'pos %d' % spos)
                if len(np.unique(ids_k)) != sk:
                    fail('duplicate token ids inside SK row at pos %d' % spos)
                if not np.isfinite(vals_k).all():
                    fail('non-finite logit inside SK row at pos %d' % spos)
                pos = spos
                next_pos += 1
                yield spos, ids_k, vals_k, None
            elif w[0] == 'SCORE_DONE':
                if len(w) < 4 or w[1] != rid:
                    fail('SCORE_DONE for unexpected rid: %r' % line)
                try:
                    done_rows = int(w[2])
                except ValueError:
                    fail('malformed SCORE_DONE: %r' % line)
                if done_rows != L:
                    fail('SCORE_DONE reports rows=%d, expected %d' % (done_rows, L))
                if next_pos != L:
                    fail('SCORE_DONE arrived after %d/%d SK rows' % (next_pos, L))
                return
            elif w[0] == 'SCORE_ERR':
                reason = ' '.join(w[2:]) if len(w) > 2 else '(no reason)'
                raise RuntimeError('SCORE_ERR mid-run after %d/%d rows (rid %s, model %s): %s'
                                   % (next_pos, L, rid, self.model, reason))
            elif w[0] == 'ERR':
                fail('engine answered ERR mid-run: %s' % ' '.join(w[1:]))
            else:
                fail('unexpected line mid-stream: %r' % line[:120])

    def close(self):
        p, self._p = self._p, None
        if p is None:
            return
        import subprocess
        try:
            p.stdin.write('QUIT\n')
            p.stdin.flush()
            p.wait(timeout=20)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        if self._stderr_f is not None:
            try:
                self._stderr_f.close()
            except Exception:
                pass
            self._stderr_f = None

    def witness(self):
        """SCORE witness outcome counts parsed from the engine stderr log."""
        out = {'launch': '%s --serve --native %s --draft off --parallel 1 --max-context %d'
                         % (self.exe, self.model, self.max_context),
               'engine_chunk': self.engine_chunk,
               'stderr_log': self.stderr_path, 'score_witness': {}}
        try:
            with open(self.stderr_path) as f:
                for ln in f:
                    if 'SCORE witness' in ln and 'outcome=' in ln:
                        oc = ln.rsplit('outcome=', 1)[1].strip().split()[0]
                        out['score_witness'][oc] = out['score_witness'].get(oc, 0) + 1
        except OSError:
            pass
        return out


# --------------------------------------------------------------------------
# sparse scoring — truncated top-K rows, union + boundary-imputation contract
# --------------------------------------------------------------------------

def dense_topk_row(row, k):
    """Extract (ids, vals, cov_exact) top-k from one dense float logit row.
    Order: larger logit first, smaller id first on ties (the engine contract).
    Boundary ties matter: softcap saturation can put many tokens at exactly the
    same logit, so the k-th rank tie members are resolved smallest-id-first."""
    row = np.asarray(row, dtype=np.float64)
    V = row.shape[0]
    k = int(min(k, V))
    part = np.argpartition(-row, k - 1)[:k].astype(np.int64)
    vals = row[part]
    bnd = float(vals.min())
    n_tie_sel = int(np.count_nonzero(vals == bnd))
    n_tie_total = int(np.count_nonzero(row == bnd))
    if n_tie_total != n_tie_sel:
        # the boundary tie spills outside the argpartition preselection:
        # membership at the boundary is smallest-id-first by contract
        tied = np.sort(np.nonzero(row == bnd)[0])
        need = k - int(np.count_nonzero(vals > bnd))
        ids = np.concatenate([part[vals > bnd], tied[:need]])
    else:
        ids = part
    v2 = row[ids]
    order = np.lexsort((ids, -v2))        # primary -logit, ties ascending id
    ids = ids[order].astype(np.int64)
    vals = v2[order]
    m = row.max()
    denom = np.exp(row - m).sum()
    cov_exact = float(np.exp(vals - m).sum() / denom)
    return ids, vals, cov_exact


def adapt_dense_rows(dense_iter, k):
    """Adapt a dense (pos, logits[Tc, V]) chunk stream into the per-position
    sparse stream (pos, ids[k], vals[k], cov_exact). Yields one position at a
    time so dense and strata sides lockstep trivially."""
    for pos0, lg in dense_iter:
        for r in range(lg.shape[0]):
            ids_k, vals_k, cov = dense_topk_row(lg[r], k)
            yield pos0 + r, ids_k, vals_k, cov


def sparse_pos_stats(t_ids, t_vals, t_cov, s_ids, s_vals, s_cov, vocab_size, target=None):
    """One position of truncated scoring under the union + boundary-imputation
    contract described in the module docstring. t_cov/s_cov are exact coverage
    when known (dense side), else None and the worst-case lower bound is used.
    target: next-token id for shifted NLL; None = metrics-only frame. The
    target never joins the same-row union — NLL renormalizes in its own frame.
    Returns dict with kl, tv, agreements, nlls, coverages, imputed mass."""
    uni = np.union1d(t_ids, s_ids)

    def aligned(ids, vals):
        boundary = float(vals.min())
        order = np.argsort(ids)          # SK rows arrive rank-ordered, not id-sorted
        sids = ids[order]
        svals = vals[order]
        pos_in = np.searchsorted(sids, uni)
        pos_in = np.clip(pos_in, 0, len(ids) - 1)
        hit = sids[pos_in] == uni
        x = np.where(hit, svals[pos_in], boundary)
        return x, hit

    tx, t_hit = aligned(t_ids, t_vals)
    sx, s_hit = aligned(s_ids, s_vals)
    # renormalize within the union (raw logits: any constant shift cancels)
    lp_t = tx - np.logaddexp.reduce(tx)
    lp_s = sx - np.logaddexp.reduce(sx)
    p_t = np.exp(lp_t)
    p_s = np.exp(lp_s)
    kl = float((p_t * (lp_t - lp_s)).sum(dtype=np.float64))
    tv = float(np.abs(p_t - p_s).sum(dtype=np.float64)) * 0.5
    t1 = int(uni[lp_t.argmax()])
    s1 = int(uni[lp_s.argmax()])
    k5 = min(5, len(uni))
    top5 = uni[np.argpartition(lp_s, -k5)[-k5:]]
    top1_agree = bool(t1 == s1)
    top5_hit = bool(np.isin(t1, top5))

    def coverage(ids, vals, cov_exact):
        x = vals.astype(np.float64)
        S = float(np.exp(x - x.max()).sum(dtype=np.float64))
        k = len(vals)
        if cov_exact is not None:
            return cov_exact, 'exact'
        if vocab_size <= k:
            return 1.0, 'exact'
        lower = S / (S + (vocab_size - k) * math.exp(float(x.min()) - float(x.max())))
        return float(lower), 'lower_bound'

    cov_t, cov_t_kind = coverage(t_ids, t_vals, t_cov)
    cov_s, cov_s_kind = coverage(s_ids, s_vals, s_cov)
    imputed = 0.5 * float((p_t[~t_hit].sum() + p_s[~s_hit].sum()))

    nll_t = nll_s = None
    corr_t = corr_s = None
    target_in_topk = None
    if target is not None:
        target_in_topk = bool(np.isin(target, t_ids) or np.isin(target, s_ids))
        # NLL frame: union + target, each side imputed at its own boundary.
        # Separate renormalization so the arbitrary target id never couples
        # into the same-row drift metrics.
        uni2 = uni if np.isin(target, uni) else np.insert(uni, np.searchsorted(uni, target), target)

        def aligned2(ids, vals):
            boundary = float(vals.min())
            order = np.argsort(ids)
            sids = ids[order]
            svals = vals[order]
            pos_in = np.clip(np.searchsorted(sids, uni2), 0, len(ids) - 1)
            hit = sids[pos_in] == uni2
            return np.where(hit, svals[pos_in], boundary)

        tx2 = aligned2(t_ids, t_vals)
        sx2 = aligned2(s_ids, s_vals)
        lp_t2 = tx2 - np.logaddexp.reduce(tx2)
        lp_s2 = sx2 - np.logaddexp.reduce(sx2)
        ti = int(np.searchsorted(uni2, target))
        nll_t = float(-lp_t2[ti])
        nll_s = float(-lp_s2[ti])
        corr_t = bool(t1 == target)
        corr_s = bool(s1 == target)
    # ---- exact-KL decomposition (wave42 protocol upgrade) ----
    # exact KL(P||Q) = p(U)·KL_head(renorm) + p(U)·ln(p(U)/q(U)) + P(ū)·ln(P(ū)/Q(ū))
    # where U is the union support, KL_head the renormalized-union KL computed above.
    # The first term is our reported 'kl'. The mass-ratio term uses coverage as a
    # proxy for p(U)/q(U) — own-top-K coverage is a LOWER bound on union mass
    # (union ⊇ own top-K), so cov underestimates M and the correction magnitude
    # is itself a lower-bound estimate in the typical case.
    # The tail term P(ū)·ln(P(ū)/Q(ū)) is unobservable; its worst case over
    # Q(ū) ∈ [0,1] is bounded below by P(ū)·ln P(ū) (achieved at Q(ū)=1) and
    # above by P(ū)·ln(P(ū)/(V-k)·min-mass) which is not computable without
    # the tail. We report the computable signed correction so operators can see
    # whether truncation plausibly moves the headline number.
    pU_t = min(1.0, max(1e-12, cov_t))
    pU_s = min(1.0, max(1e-12, cov_s))
    mass_corr = pU_t * math.log(pU_t / pU_s)
    kl_mass_corrected = pU_t * kl + mass_corr
    tail_worst_neg = (1.0 - pU_t) * math.log(max(1e-12, 1.0 - pU_t))  # P(ū)ln P(ū), negative floor
    return {
        'kl': kl, 'tv': tv, 'top1_agree': top1_agree, 'top5_hit': top5_hit,
        'kl_mass_corrected': kl_mass_corrected, 'mass_corr': mass_corr,
        'tail_floor': tail_worst_neg,
        'nll_t': nll_t, 'nll_s': nll_s, 'corr_t': corr_t, 'corr_s': corr_s,
        'target_in_topk': target_in_topk,
        'cov_t': cov_t, 'cov_s': cov_s, 'cov_exact': cov_t_kind == 'exact' and cov_s_kind == 'exact',
        'imputed_mass': imputed, 'union_size': int(len(uni)),
        'teacher_top1': t1, 'student_top1': s1,
        'teacher_top1_logp': float(lp_t.max()), 'student_top1_logp': float(lp_s.max()),
    }


def compare_row_sparse(teacher_rows, student_rows, ids, accum,
                       witness_rows=None, row_id='', vocab_size=200058):
    """Lockstep per-position sparse comparison. teacher_rows/student_rows yield
    (pos, ids[k], vals[k], cov_or_None). Guards mirror compare_row: exact
    position coverage, finiteness, no extra rows — violations are RuntimeError."""
    t_iter = iter(teacher_rows)
    s_iter = iter(student_rows)
    kl_arr = np.zeros(len(ids), dtype=np.float64)
    kl_mc_arr = np.zeros(len(ids), dtype=np.float64)
    mass_corr_vals = []
    tv_sum = 0.0
    top1_hits = 0
    top5_hits = 0
    nll_t_sum = 0.0
    nll_s_sum = 0.0
    n_shifted = 0
    corr_t_all = []
    corr_s_all = []
    tgt_in_topk = 0
    cov_t_vals = []
    cov_s_vals = []
    imp_vals = []
    for pos in range(len(ids)):
        try:
            tp, ti, tv_, tcov = next(t_iter)
        except StopIteration:
            raise RuntimeError('teacher sparse stream ended early at pos %d (row %s)' % (pos, row_id))
        try:
            sp, si, sv, scov = next(s_iter)
        except StopIteration:
            raise RuntimeError('student sparse stream ended early at pos %d (row %s)' % (pos, row_id))
        if tp != pos or sp != pos:
            raise RuntimeError('sparse stream misaligned at pos %d: teacher %d student %d (row %s)'
                               % (pos, tp, sp, row_id))
        if not np.isfinite(tv_).all() or not np.isfinite(sv).all():
            raise RuntimeError('non-finite logits at pos %d (row %s) — vacuity guard: refusing to score'
                               % (pos, row_id))
        has_target = pos + 1 < len(ids)
        st = sparse_pos_stats(ti, tv_, tcov, si, sv, scov, vocab_size,
                              target=ids[pos + 1] if has_target else None)
        kl_arr[pos] = st['kl']
        kl_mc_arr[pos] = st['kl_mass_corrected']
        mass_corr_vals.append(st['mass_corr'])
        tv_sum += st['tv']
        top1_hits += 1 if st['top1_agree'] else 0
        top5_hits += 1 if st['top5_hit'] else 0
        cov_t_vals.append(st['cov_t'])
        cov_s_vals.append(st['cov_s'])
        imp_vals.append(st['imputed_mass'])
        if has_target:
            nll_t_sum += st['nll_t']
            nll_s_sum += st['nll_s']
            corr_t_all.append(st['corr_t'])
            corr_s_all.append(st['corr_s'])
            n_shifted += 1
            tgt_in_topk += 1 if st['target_in_topk'] else 0
        if witness_rows is not None and len(witness_rows) < 3:
            witness_rows.append({
                'row_id': row_id, 'pos': pos,
                'teacher_top1': st['teacher_top1'],
                'teacher_top1_logp': st['teacher_top1_logp'],
                'student_top1': st['student_top1'],
                'student_top1_logp': st['student_top1_logp'],
                'target_next_id': int(ids[pos + 1]) if has_target else -1,
                'truncated': True,
            })
    for extra, name in ((t_iter, 'teacher'), (s_iter, 'student')):
        try:
            nxt = next(extra)
            raise RuntimeError('%s sparse stream produced extra row at pos %d beyond row length (row %s)'
                               % (name, nxt[0], row_id))
        except StopIteration:
            pass
    accum.absorb_sparse(len(ids), kl_arr, tv_sum, top1_hits, top5_hits,
                        nll_t_sum, nll_s_sum, corr_t_all, corr_s_all,
                        cov_t_vals, cov_s_vals, imp_vals, tgt_in_topk,
                        kl_mc_arr=kl_mc_arr, mass_corr_vals=mass_corr_vals)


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
                    help='default logits backend for BOTH sides; strata drives the serve SCORE channel')
    ap.add_argument('--teacher-provider', default='', choices=['', 'torch', 'torch-stream', 'strata'],
                    help='override backend for the teacher side only (mixed mode, e.g. torch-stream teacher + strata student). '
                         'torch-stream loads the PACKED NVFP4 checkpoint (hf-orig) and streams expert dequant '
                         'per layer — the memory-safe replacement for the bf16 torch teacher (see stream_teacher.py)')
    ap.add_argument('--student-provider', default='', choices=['', 'torch', 'torch-stream', 'strata'],
                    help='override backend for the student side only')
    ap.add_argument('--topk', type=int, default=64,
                    help='SCORE top-K per position (engine clamps to 128); also the dense-side extraction K in sparse mode')
    ap.add_argument('--vocab-size', type=int, default=200058,
                    help='assumed full vocab for the coverage lower bound')
    ap.add_argument('--strata-exe', default=STRATA_EXE, help='serve binary path (tests substitute a fake serve)')
    ap.add_argument('--max-context', type=int, default=4096, help='engine --max-context; rows must fit below it')
    ap.add_argument('--no-engine-lock', action='store_true',
                    help='do not take the GPU engine mutex — for fake-serve tests only, never for real models')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'],
                    help='torch device. Default cpu. mps/cuda touch the GPU — the caller owns that decision')
    ap.add_argument('--prompts', default=DEFAULT_PROMPTS)
    ap.add_argument('--rows', type=int, default=0, help='cap total rows (0 = all); round-robin across domains')
    ap.add_argument('--rows-per-domain', type=int, default=0, help='cap rows per domain (0 = all)')
    ap.add_argument('--chunk', type=int, default=512, help='prefill chunk positions per forward')
    ap.add_argument('--engine-chunk', type=int, default=64,
                    help='serve prefill chunk for the strata SCORE channel; MUST be <= 64 in cand mode '
                         '(the Metal runner candidate path materializes at most 64 logits rows per '
                         'forward — larger chunks read uninitialized b_logits rows, the q50 nonfinite '
                         'root cause; see StrataProvider docstring)')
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

    teacher_prov = args.teacher_provider or args.provider
    student_prov = args.student_provider or args.provider
    if args.self_check and not args.student_provider and args.teacher_provider:
        # self-check means student := teacher; it must use the same backend,
        # otherwise we compare two different provider implementations (and the
        # default torch provider cannot even load a packed NVFP4 checkpoint)
        student_prov = teacher_prov
    for label, prov, ckpt in (('teacher', teacher_prov, args.teacher), ('student', student_prov, student_ckpt)):
        if prov == 'strata' and os.path.isdir(ckpt):
            sys.stderr.write('FATAL: --%s-provider strata but %s (%s) is a directory — strata takes a .strata model file\n'
                             % (label, label, ckpt))
            sys.exit(2)
    sparse_mode = (teacher_prov == 'strata' or student_prov == 'strata')
    dense_extract_k = max(1, min(args.topk, KINK_CANDIDATES))

    interleaved = args.self_check or not args.teacher_cache
    print('kld_eval: %d rows, domains=%s' % (len(rows), sorted(doc['domains'])), flush=True)
    print('  teacher=%s' % args.teacher, flush=True)
    print('  student=%s%s' % (student_ckpt, ' (self-check: must be bit-identical)' if args.self_check else ''), flush=True)
    print('  providers: teacher=%s student=%s%s' % (
        teacher_prov, student_prov,
        ' topk=%d (truncated scoring: union + boundary imputation, see docstring)' % args.topk if sparse_mode else ''), flush=True)
    if sparse_mode:
        print('  NOTE: teacher forcing with draft off — speculative decode is structurally absent from the SCORE path '
              'and disabled at launch; asserted in the witness', flush=True)
    print('  device=%s chunk=%d mode=%s' % (
        args.device, args.chunk,
        'interleaved' if interleaved else 'teacher-cache ' + args.teacher_cache), flush=True)
    if args.self_check and args.teacher_cache:
        print('  NOTE: self-check forces interleaved mode (fp16 cache is not bit-exact)', flush=True)

    def make_provider(prov, ckpt):
        if prov == 'strata':
            return StrataProvider(ckpt, exe=args.strata_exe, topk=args.topk,
                                  max_context=args.max_context, use_gpu_lock=not args.no_engine_lock,
                                  engine_chunk=args.engine_chunk)
        if prov == 'torch-stream':
            import stream_teacher
            return stream_teacher.TorchStreamProvider(ckpt, chunk=args.chunk)
        return TorchProvider(ckpt, device=args.device, chunk=args.chunk)

    same_object = (os.path.abspath(student_ckpt) == os.path.abspath(args.teacher))
    same_provider = teacher_prov == student_prov
    teacher = make_provider(teacher_prov, args.teacher)
    student = teacher if (same_object and same_provider) else make_provider(student_prov, student_ckpt)
    if same_object and not args.self_check:
        print('  WARNING: teacher and student are the same checkpoint — expecting zero drift '
              '(this is only useful as a sanity run)', flush=True)

    def sparse_stream(provider, prov, dense_iter_or_none, ids):
        """Per-position sparse stream for either backend kind."""
        if prov == 'strata':
            return provider.iter_sparse(ids)
        return adapt_dense_rows(dense_iter_or_none, dense_extract_k)

    domains = {}
    witness_rows = []
    t_start = time.time()
    row_failures = []   # per-row scoring failures, recorded not fatal — see below

    def score_one_row(ids, dom, acc, row_id):
        if interleaved:
            if sparse_mode:
                t_dense = teacher.iter_logits(ids) if teacher_prov in ('torch', 'torch-stream') else None
                s_dense = student.iter_logits(ids) if student_prov in ('torch', 'torch-stream') else None
                t_sparse = sparse_stream(teacher, teacher_prov, t_dense, ids)
                if teacher is student and teacher_prov == 'strata':
                    # One serve instance is strictly serial: interleaving two live
                    # SCORE generators would cross the streams. Materialize the
                    # teacher rows first (they are small: k * 12 bytes/position).
                    t_sparse = iter(list(t_sparse))
                compare_row_sparse(t_sparse,
                                   sparse_stream(student, student_prov, s_dense, ids),
                                   ids, acc, witness_rows=witness_rows, row_id=row_id,
                                   vocab_size=args.vocab_size)
            else:
                compare_row(teacher.iter_logits(ids), student.iter_logits(ids), ids, acc,
                            witness_rows=witness_rows, row_id=row_id)
        else:
            cached = cache_read(args.teacher_cache, row_id)
            if cached is None:
                print('  [cache miss] teacher forward row %s (%d pos)' % (row_id, len(ids)), flush=True)
                if teacher_prov == 'strata':
                    sys.stderr.write('FATAL: --teacher-cache stores dense fp16 rows and requires a torch teacher; '
                                     'a strata teacher is already cheap top-K — rerun without --teacher-cache\n')
                    sys.exit(2)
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
            if sparse_mode:
                s_dense = student.iter_logits(ids) if student_prov in ('torch', 'torch-stream') else None
                compare_row_sparse(adapt_dense_rows(iter_cached_chunks(cached, args.chunk), dense_extract_k),
                                   sparse_stream(student, student_prov, s_dense, ids),
                                   ids, acc, witness_rows=witness_rows, row_id=row_id,
                                   vocab_size=args.vocab_size)
            else:
                compare_row(iter_cached_chunks(cached, args.chunk), student.iter_logits(ids), ids, acc,
                            witness_rows=witness_rows, row_id=row_id)

    for ri, row in enumerate(rows):
        ids = row['ids']
        dom = row['domain']
        acc = domains.setdefault(dom, DomainAccum())
        row_id = row['row_id'] or ('row%d' % ri)

        try:
            score_one_row(ids, dom, acc, row_id)
        except RuntimeError as e:
            # A SCORE_ERR/abort kills at most the engine's batch for THIS row
            # (the serve SCORE handler resets the slot before every request and
            # the loop continues accepting commands after the abort), so the
            # correct granularity is per-row: record and continue. --self-check
            # stays strict — a harness that cannot reproduce zero drift must
            # not limp to green.
            if args.self_check:
                raise
            row_failures.append({'row_index': ri, 'row_id': row_id, 'domain': dom,
                                 'len': len(ids), 'error': str(e)[:400]})
            print('  ROW-FAIL %d/%d %s (%d pos): %s — recorded, continuing remaining rows'
                  % (ri + 1, len(rows), row_id, len(ids), str(e)[:200]), flush=True)
            continue

        print('  row %d/%d %-12s %d pos (%.0fs elapsed)' % (ri + 1, len(rows), dom, len(ids), time.time() - t_start),
              flush=True)

    if row_failures:
        print('WARNING: %d/%d rows failed to score — aggregate metrics cover only the scored subset; '
              'see row_failures in the report' % (len(row_failures), len(rows)), flush=True)

    overall = DomainAccum()
    for d, acc in domains.items():
        if acc.n_tokens:
            overall.merge(acc)

    strata_witness = []
    for prov in {teacher, student}:
        if isinstance(prov, StrataProvider):
            prov.close()
            strata_witness.append(prov.witness())
    strata_witness = sorted(strata_witness, key=lambda w: w['launch'])

    def coverage_check(rep, label):
        cov = rep.get('coverage')
        if not cov:
            return
        for side in ('teacher', 'student'):
            if cov[side + '_mean'] < COVERAGE_WARN_THRESHOLD:
                print('WARNING: %s %s top-K mass coverage mean %.3f < %.2f — the tail carries real mass; '
                      'treat KLD/NLL as lower-fidelity approximations or raise --topk'
                      % (label, side, cov[side + '_mean'], COVERAGE_WARN_THRESHOLD), flush=True)

    report = {
        'format': 'kld_eval.v1',
        'protocol': ('teacher-forced top-K truncated float64 (union + boundary imputation), same-row KLD + shifted NLL'
                     if sparse_mode else
                     'teacher-forced full-vocab float64, same-row KLD + shifted NLL (Top-and-KLD contract)'),
        'truncation': ({
            'topk': args.topk, 'dense_extract_k': dense_extract_k, 'vocab_size': args.vocab_size,
            'semantics': 'union of both top-Ks; unobserved imputed at own boundary logit (upper bound); '
                         'renormalized within union; agreement/McNemar exact, KLD/TV/NLL approximate',
            'coverage_warn_threshold': COVERAGE_WARN_THRESHOLD,
        } if sparse_mode else None),
        'teacher': args.teacher,
        'student': student_ckpt,
        'self_check': bool(args.self_check),
        'provider': {'teacher': teacher_prov, 'student': student_prov},
        'device': args.device,
        'strata_witness': strata_witness,
        'prompts': os.path.abspath(args.prompts),
        'n_rows': len(rows),
        'n_rows_scored': len(rows) - len(row_failures),
        'rows_failed': len(row_failures),
        'row_failures': row_failures,
        'complete': not row_failures,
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
    coverage_check(ov, 'overall')
    for d, rep in report['domains'].items():
        coverage_check(rep, 'domain ' + d)
    print('RESULT kld=%.5f top1=%.4f top5=%.4f tv=%.4f teacher_ppl=%.3f student_ppl=%.3f '
          'n_tokens=%d mcnemar_p=%.3g' % (
              ov['kld'], ov['top1_agree'], ov['top5_agree'], ov['tv'],
              ov['teacher_ppl'], ov['student_ppl'], ov['n_tokens'], ov['mcnemar']['p']), flush=True)
    if 'coverage' in ov:
        cov = ov['coverage']
        print('COVERAGE teacher mean=%.4f min=%.4f | student mean=%.4f min=%.4f | imputed_mass mean=%.5f' % (
            cov['teacher_mean'], cov['teacher_min'], cov['student_mean'], cov['student_min'],
            cov['imputed_mass_mean']), flush=True)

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
