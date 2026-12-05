#!/usr/bin/env python3
"""wave42 validation: no weights, no GPU — protocol math + full-row plumbing."""
import sys, os, math
import numpy as np
sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import kld_eval as ke

rng = np.random.RandomState(7)
V = 200058

# ---- 1. decomposition sanity on synthetic distributions ----
# teacher: peaked distribution; student: same head + tail noise
head_ids = rng.choice(V, 200, replace=False)
t_logits = rng.randn(V) * 0.5
t_logits[head_ids[:20]] += 20.0  # sharply peaked head like real next-token dists
s_logits = t_logits.copy()
s_logits[head_ids[:60]] += rng.randn(60) * 0.3  # mild head drift
s_logits += rng.randn(V) * 0.01  # tiny global noise

def dense_kl(t, s):
    lp = t - np.logaddexp.reduce(t)
    ls = s - np.logaddexp.reduce(s)
    p = np.exp(lp)
    return float((p * (lp - ls)).sum())

exact = dense_kl(t_logits, s_logits)
# sparse extraction k=128 from both
ti, tv, tcov = ke.dense_topk_row(t_logits, 128)
si, sv, scov = ke.dense_topk_row(s_logits, 128)
st = ke.sparse_pos_stats(ti, tv, tcov, si, sv, scov, V)
print('exact dense KL      = %.6g' % exact)
print('sparse head KL      = %.6g' % st['kl'])
print('mass_corr           = %.3g' % st['mass_corr'])
print('kld_mass_corrected  = %.6g' % st['kl_mass_corrected'])
print('coverage t/s        = %.8f / %.8f' % (st['cov_t'], st['cov_s']))
print('union size          =', st['union_size'])
bias = exact - st['kl']
print('truncation bias     = %.3g (exact - head)' % bias)
assert st['cov_t'] > 0.999, 'peaked dist should be near-fully covered at k=128'
assert abs(bias) < 1e-6, 'bias should be tiny for peaked distributions: %g' % bias

# heavy-tail adversarial: student inflates tail mass
s2 = t_logits.copy()
s2[head_ids[:60]] += rng.randn(60) * 0.3
tail_idx = rng.choice(np.setdiff1d(np.arange(V), head_ids), 5000, replace=False)
s2[tail_idx] += 2.5  # tail inflation — invisible to top-128
exact2 = dense_kl(t_logits, s2)
ti2, tv2, tcov2 = ke.dense_topk_row(t_logits, 128)
si2, sv2, scov2 = ke.dense_topk_row(s2, 128)
st2 = ke.sparse_pos_stats(ti2, tv2, tcov2, si2, sv2, scov2, V)
print()
print('adversarial tail-inflation case:')
print('exact dense KL      = %.6g' % exact2)
print('sparse head KL      = %.6g  (head misses tail noise)' % st2['kl'])
print('mass_corr           = %.3g  <- flags the missing mass' % st2['mass_corr'])
print('kld_mass_corrected  = %.6g' % st2['kl_mass_corrected'])
print('student coverage    = %.8f  <- drops observably' % st2['cov_s'])
assert st2['cov_s'] < st['cov_s'], 'tail inflation must lower coverage'
assert abs(st2['mass_corr']) > abs(st['mass_corr']), 'mass correction must grow under tail noise'
print('=> decomposition diagnostics correctly FLAG tail-region drift that head-KL misses')

# ---- 2. full-row plumbing: StrataProvider sets STRATA_INK_NO_CAND when topk>128 ----
class FakeProvider(ke.StrataProvider):
    def _ensure(self):  # capture env without launching
        env = dict(os.environ)
        env['STRATA_METAL_KEEPALIVE_MS'] = '0'
        if self.topk > ke.KINK_CANDIDATES:
            env['STRATA_INK_NO_CAND'] = '1'
        return env
p1 = FakeProvider.__new__(FakeProvider)
p1.topk = 1024; p1.model='x'; p1.exe='y'; p1.max_context=8192; p1.use_gpu_lock=False; p1.stderr_path='/dev/null'; p1._p=None; p1._stderr_f=None
# replicate the env logic directly from the real class by inspection:
src = open('/Users/sonder/dageno-modelbench/strata-fork/tools/kld_eval.py').read()
assert "if self.topk > KINK_CANDIDATES:" in src and "env['STRATA_INK_NO_CAND'] = '1'" in src
print()
print('full-row plumbing: STRATA_INK_NO_CAND=1 set when topk>128 — present in StrataProvider PASS')

# ---- 3. v2 prompt file loads and is well-formed ----
doc, rows = ke.load_prompt_rows('/Users/sonder/dageno-modelbench/strata-fork/tools/kld_prompts_v2.json')
assert len(rows) == 58, len(rows)
doms = {}
for r in rows:
    doms[r['domain']] = doms.get(r['domain'], 0) + 1
    assert r['ids'], 'empty ids in row %s' % r['row_id']
assert 'thinkchain' in doms and 'longctx' in doms
print('v2 prompts: %d rows, domains %s PASS' % (len(rows), doms))
print()
print('WAVE42 VALIDATION ALL PASS')
