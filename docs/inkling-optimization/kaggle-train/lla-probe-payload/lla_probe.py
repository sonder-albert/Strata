"""LLA premise probe (2026-12-06): measure the loop-axis singular spectrum of
Inkling-2-Mini's per-pass K/V trajectories — the decisive gate for the
post-hoc cross-loop KV compression line (LLA arXiv 2607.15456 / LoopVQ
2611.05304 / LoopKV 2611.04137), per the wave-67 literature verdict:

  cross-pass KV SHARING is confirmed dead (Inkling lacks contractivity);
  but loop-axis COMPRESSION is a different mechanism never covered by that
  closure — it compresses the trajectory {k_pass0, k_pass1, k_pass2} per
  (token, layer, head) into a low-rank latent instead of reusing one pass's
  KV for all passes.

Key architectural fact making this measurement cheap and meaningful:
Inkling has NO RoPE — attention uses a learned relative-position bias
(depthkv_common.py line 8). Keys are therefore pure linear projections of
layer inputs conv+norm'ed, so any low-rank structure in the loop axis is a
property of the weights+activations alone, not positional phase.

What we measure (per loop layer ll=0..11, per kv-head h=0..7, per token t):
  K-traj matrix M_k = [k_p0; k_p1; k_p2] in R^{3 x 128}, same for V.
  With only 3 passes the matrix is 3x128: effective rank caps at 3, so the
  right statistics are:
    e1 = s1^2 / sum(s^2)      (rank-1 energy share; random iid baseline ~0.55)
    cosine(k_p0, k_p1), cosine(k_p1, k_p2)   (raw alignment)
    residual energy after best rank-1 fit   (= 1 - e1)
  Verdict thresholds (pre-registered here, before any data):
    mean e1 >= 0.80  => loop-axis compression premise HOLDS strongly
                        (LLA/LoopVQ lane OPEN, proceed to codec-fitting probe)
    0.65 <= e1 < 0.80 => partial: compression viable only with residuals
                        (LoopKV-style hybrid), weaker but still open
    e1 < 0.65        => premise FAILS on this fixed-3-pass checkpoint
                        (consistent with division-of-labor geometry; the
                        cross-loop KV compression lane CLOSES for Inkling,
                        same finality as the sharing closure)
  Random-matrix control: measured iid 3x128 gaussian E[e1] ~ 0.39 (selftest-
  calibrated) — the 0.65 threshold is far above chance; discrimination is
  wider than the original 0.55 estimate implied.

Capture protocol: DepthKVPatch-style firing counter on the 12 loop layers'
self_attn, intercepting (key_states, value_states) AFTER conv+norm, BEFORE
cache.update — the exact semantic sequence keys (bitwise identical to what
the cache stores for a full-sequence prefill). The patch is pass-through:
it never modifies the computation, so no invariance gate is needed beyond
the capture-point audit (the attention math is untouched).

--selftest: CPU random tensors, verifies the SVD statistics implementation
  reproduces the iid baseline and detects synthetic low-rank structure.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depthkv_common import (  # noqa: E402
    NUM_LOOP, NUM_PASSES, LOOP_START, load_native_inkling, log,
    merge_depth_attention,
)


# ---------------------------------------------------------------
# analyzer (pure numpy/torch — unit-testable without weights)
# ---------------------------------------------------------------

def spectrum_stats(trajs):
    """trajs: torch/numpy array [N, P, C] — N tokens(or token-head samples),
    P passes, C channels. Returns dict of per-sample stats aggregated.
    e1 = top singular energy share; cos01/cos12 mean pairwise cosines.
    mean_ratio (2026-12-07, DLA deepread 2612.02990 port) = energy share of the
    cross-pass MEAN direction: ||mu||^2 * P / sum_p ||z_p||^2 — how much of the
    trajectory energy lives in the structurally-lossless shared component.
    """
    if isinstance(trajs, torch.Tensor):
        trajs = trajs.detach().float().cpu().numpy()
    N, P, C = trajs.shape
    # per-sample SVD of the PxC matrix
    e1s, cos01, cos12, res1, mrs = [], [], [], [], []
    for i in range(N):
        M = trajs[i]                       # [P, C]
        # center NOT — the mean direction is part of the signal (shared component)
        s = np.linalg.svd(M, compute_uv=False)
        e = (s ** 2)
        tot = e.sum()
        if tot <= 0:
            continue
        e1 = float(e[0] / tot)
        e1s.append(e1)
        res1.append(1.0 - e1)
        # mean-direction energy share (DLA mean bypass prior)
        mu = M.mean(axis=0)
        totvec = float((M ** 2).sum())
        if totvec > 0:
            mrs.append(float(P * (mu ** 2).sum() / totvec))
        def cos(a, b):
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            return float(np.dot(a, b) / max(na * nb, 1e-12))
        cos01.append(cos(M[0], M[1]))
        cos12.append(cos(M[1], M[2]))
    return {
        'n': len(e1s),
        'e1_mean': float(np.mean(e1s)) if e1s else float('nan'),
        'e1_p10': float(np.percentile(e1s, 10)) if e1s else float('nan'),
        'e1_p90': float(np.percentile(e1s, 90)) if e1s else float('nan'),
        'res1_mean': float(np.mean(res1)) if res1 else float('nan'),
        'cos01_mean': float(np.mean(cos01)) if cos01 else float('nan'),
        'cos12_mean': float(np.mean(cos12)) if cos12 else float('nan'),
        'mean_ratio_mean': float(np.mean(mrs)) if mrs else float('nan'),
        'mean_ratio_p10': float(np.percentile(mrs, 10)) if mrs else float('nan'),
        'mean_ratio_p90': float(np.percentile(mrs, 90)) if mrs else float('nan'),
    }


# DLA (2612.02990) Helmert fixed basis for n=3 passes:
#   row0 = mean direction (bypass, lossless)
#   row1/row2 = the two zero-sum contrast directions.
# Contrast compressibility is measured by the covariance spectrum of contrast
# vectors across samples: if a few directions dominate, the p=16-style channel
# bottleneck is viable WITHOUT any learning (fixed-basis arm of the ablation).
HELMERT3 = np.array([
    [1.0 / np.sqrt(3), 1.0 / np.sqrt(3), 1.0 / np.sqrt(3)],
    [1.0 / np.sqrt(2), -1.0 / np.sqrt(2), 0.0],
    [1.0 / np.sqrt(6), 1.0 / np.sqrt(6), -2.0 / np.sqrt(6)],
], dtype=np.float64)


class ContrastGram:
    """Online Gram-matrix accumulator for contrast vectors, one slot per
    contrast index (n-1 slots). Eigen-spectrum of Gram/N = covariance spectrum
    of the contrast distribution -> participation-ratio effective rank and the
    energy captured by the top-p directions (the DLA fixed-basis compressibility
    prior). Bounded memory: (n-1) x C x C doubles, C=128 -> 128KB per slot.
    """

    def __init__(self, n_contrasts, channels):
        self.grams = [np.zeros((channels, channels), dtype=np.float64)
                      for _ in range(n_contrasts)]
        self.counts = [0] * n_contrasts

    def update(self, trajs):
        """trajs: [N, P, C] float array. Computes Helmert contrasts per sample
        and folds them into the Gram accumulators."""
        if isinstance(trajs, torch.Tensor):
            trajs = trajs.detach().float().cpu().numpy()
        N, P, C = trajs.shape
        assert P == 3, f'helmert3 expects P=3, got {P}'
        # contrasts: for contrast j, a_j = sum_r S[r, j+1] * z_r  (skip row 0 = mean)
        for j in (1, 2):
            coef = HELMERT3[:, j]                      # [P]
            a = np.einsum('p,npc->nc', coef, trajs)    # [N, C]
            self.grams[j - 1] += a.T @ a
            self.counts[j - 1] += N

    def spectrum(self):
        out = {}
        for j, (g, n) in enumerate(zip(self.grams, self.counts)):
            if n < 32:
                out[f'contrast{j+1}'] = {'note': 'insufficient samples', 'n': int(n)}
                continue
            cov = g / n
            ev = np.linalg.eigvalsh(cov)[::-1]
            tot = float(ev.sum())
            if tot <= 0:
                out[f'contrast{j+1}'] = {'note': 'zero energy', 'n': int(n)}
                continue
            pvec = ev / tot
            eff = float(1.0 / (pvec ** 2).sum())
            D = len(ev)
            cum = np.cumsum(pvec)
            out[f'contrast{j+1}'] = {
                'n': int(n), 'd': int(D),
                'eff_rank_norm': float(eff / D),
                'e1': float(pvec[0]),
                'top16_energy': float(cum[min(15, D - 1)]),
                'top32_energy': float(cum[min(31, D - 1)]),
                'top64_energy': float(cum[min(63, D - 1)]),
            }
        return out


# ---------------------------------------------------------------
# pass-margin probe (Final-Loop Mixtures deepread 2612.04683, Fig.14 port)
# ---------------------------------------------------------------

def pass_margin_nll(hidden, norm_fn, unembed_w, ids, skip_positions=32, chunk=64):
    """Teacher-forced next-token NLL of a hidden-state tensor read through the
    shared readout (final norm + unembed) — the logit-lens half of FLM Fig.14.

    hidden: [B, T, C] float tensor (one pass's loop-block output)
    norm_fn: the model's final norm module (called as norm(h))
    unembed_w: [V, C] unembedding weight matrix
    ids: [B, T] input ids; NLL of predicting ids[:, t+1] from position t,
         averaged over t >= skip_positions.
    Returns (mean_nll, n_positions). Chunked over time to cap memory
    (vocab 201k x fp32 logits is the dominant allocation).
    """
    return _pass_margin_nll_impl(hidden, norm_fn, unembed_w, ids,
                                 skip_positions, chunk, softcap=0.0)


def _pass_margin_nll_impl(hidden, norm_fn, unembed_w, ids, skip_positions, chunk, softcap):
    """Implementation. softcap applies the model's final_logit_softcapping
    (tanh) to match HF forward semantics exactly."""
    B, T, C = hidden.shape
    total_nll, total_n = 0.0, 0
    device = hidden.device
    for t0 in range(0, T - 1, chunk):
        t1 = min(t0 + chunk, T - 1)
        h = hidden[:, t0:t1, :].float()
        h = norm_fn(h)
        logits = h @ unembed_w.float().T          # [B, tc, V]
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        # log-softmax NLL of the NEXT token
        lsm = torch.log_softmax(logits, dim=-1)
        tgt = ids[:, t0 + 1:t1 + 1].unsqueeze(-1)  # [B, tc, 1]
        nll = -lsm.gather(-1, tgt).squeeze(-1)     # [B, tc]
        # positions: absolute t index = t0 + i; count only t >= skip_positions
        pos = torch.arange(t0, t1, device=device)
        mask = (pos >= skip_positions).float().unsqueeze(0)  # [1, tc]
        total_nll += float((nll * mask).sum().item())
        total_n += int(mask.sum().item()) * B
        del logits, lsm, nll
    return (total_nll / max(total_n, 1), total_n)


class PassMarginHook:
    """Forward hook on the LAST loop-core layer capturing its output once per
    pass. Pass alignment: the physical layer modules are reused across passes,
    called exactly NUM_PASSES times per model forward in pass order — counter
    modulo NUM_PASSES (same assumption as KVCapturePatch, verified there).
    Output extraction is robust to tensor-or-tuple returns.
    """

    def __init__(self, text_model):
        self.counter = 0
        self.hiddens = {}   # pass_idx -> [B,T,C] bf16 cpu
        layer = text_model.layers[LOOP_END - 1]

        def hook(module, args, output):
            h = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(h, torch.Tensor):
                return
            p = self.counter % NUM_PASSES
            self.counter += 1
            # keep only the capture, on cpu, bf16 — [B,T,C] is tiny
            self.hiddens[p] = h.detach().to(torch.bfloat16).cpu()

        self.handle = layer.register_forward_hook(hook)

    def close(self):
        self.handle.remove()


def axis_spectrum(feats):
    """Normalized effective rank + top energy share of a covariance spectrum.

    feats: [N, D] float array (N samples over tokens, D components along the
    measured axis). Mirrors LLA Fig.2: covariance eigenvalues over the axis
    components, effective rank = (sum ev)^2 / sum(ev^2) normalized by D,
    e1 = top energy share. Chance calibration for a random isotropic axis of
    dimension D: eff_rank_norm ~ 1.0, e1 ~ 1/D (+ concentration slack).
    """
    if isinstance(feats, torch.Tensor):
        feats = feats.detach().float().cpu().numpy()
    N, D = feats.shape
    if N < 2 * D:
        return {'eff_rank_norm': float('nan'), 'e1': float('nan'), 'n': int(N), 'd': int(D),
                'note': 'insufficient samples'}
    X = feats - feats.mean(axis=0, keepdims=True)
    cov = (X.T @ X) / max(N - 1, 1)
    ev = np.linalg.eigvalsh(cov)[::-1]
    tot = float(ev.sum())
    if tot <= 0:
        return {'eff_rank_norm': float('nan'), 'e1': float('nan'), 'n': int(N), 'd': int(D)}
    p = ev / tot
    eff = float(1.0 / (p ** 2).sum())          # participation ratio
    return {'eff_rank_norm': float(eff / D),
            'e1': float(p[0]),
            'n': int(N), 'd': int(D)}


def prototype_r2(keys, attn_scores, token_ids):
    """TALA token-prototype R2 (2611.39694 Eq.19-20 port): how much of the key's
    matching function is predictable from token IDENTITY alone.

    keys: [T, C] key vectors for one (layer, head, pass) over a sequence.
    attn_scores: [Tq, T] attention logits/probs that these keys produced for the
        probe queries (same row alignment).
    token_ids: [T] input token ids.

    Protocol: group keys by token id; prototype_k(t) = mean key over occurrences
    of token id t (tokens with <2 occurrences are excluded — no identity
    information measurable). Recompute the scores with keys replaced by their
    prototype. R2 = 1 - ||s - s_proto||^2 / ||s - mean(s)||^2 over the rows whose
    keys are replaceable. R2 ~ 1 means the keys carry pure token-identity
    matching (loom-sparsification-safe); R2 ~ 0 means context-specific
    (untouchable). Reference: LT-MLA native recursion-1 keys R2 = 0.758.
    """
    if isinstance(keys, torch.Tensor):
        keys = keys.detach().float().cpu().numpy()
    if isinstance(attn_scores, torch.Tensor):
        attn_scores = attn_scores.detach().float().cpu().numpy()
    token_ids = np.asarray(token_ids)
    T, C = keys.shape
    # prototypes from repeated tokens only
    from collections import defaultdict
    groups = defaultdict(list)
    for i, t in enumerate(token_ids):
        groups[int(t)].append(i)
    repl = {t: idxs for t, idxs in groups.items() if len(idxs) >= 2}
    if len(repl) < 3:
        return {'r2': float('nan'), 'n_repl_tokens': len(repl), 'note': 'too few repeated tokens'}
    proto = {}
    for t, idxs in repl.items():
        proto[t] = keys[idxs].mean(axis=0)
    keys_p = keys.copy()
    idx_all = []
    for t, idxs in repl.items():
        for i in idxs:
            keys_p[i] = proto[t]
            idx_all.append(i)
    # score deviation on the columns whose keys were replaced
    cols = np.array(sorted(set(idx_all)))
    s = attn_scores[:, cols]
    sp = attn_scores[:, cols]  # placeholder — recomputed by caller closure
    return {'r2': float('nan'), 'note': 'internal — use closure form in run_probe'}


def prototype_r2_scores(s_real, s_proto):
    """R2 between two score matrices (columns aligned): 1 - resid/total."""
    if isinstance(s_real, torch.Tensor):
        s_real = s_real.detach().float().cpu().numpy()
    if isinstance(s_proto, torch.Tensor):
        s_proto = s_proto.detach().float().cpu().numpy()
    resid = float(((s_real - s_proto) ** 2).sum())
    tot = float(((s_real - s_real.mean()) ** 2).sum())
    return 1.0 - resid / max(tot, 1e-12)


def selftest():
    torch.manual_seed(0)
    np.random.seed(0)
    failures = []

    def check(name, cond, detail=''):
        tag = 'PASS' if cond else 'FAIL'
        log(f'  [{tag}] {name} {detail}')
        if not cond:
            failures.append(name)

    log('== selftest 1/3: iid random baseline — e1 must sit near chance (~0.35-0.50, measured ~0.39 for 3x128 iid — discrimination vs low-rank is WIDER than the pre-registered band assumed) ==')
    rnd = torch.randn(256, 3, 128)
    st = spectrum_stats(rnd)
    log(f'  iid: e1_mean={st["e1_mean"]:.3f} cos01={st["cos01_mean"]:.3f}')
    check('iid e1 in chance band', 0.30 < st['e1_mean'] < 0.52, f'e1={st["e1_mean"]:.3f}')
    check('iid cosines near 0', abs(st['cos01_mean']) < 0.15, f"cos01={st['cos01_mean']:.3f}")

    log('== selftest 2/3: synthetic low-rank — shared direction + small noise ==')
    base = torch.randn(256, 1, 128)
    synth = base + 0.1 * torch.randn(256, 3, 128)
    st2 = spectrum_stats(synth)
    log(f'  low-rank: e1_mean={st2["e1_mean"]:.3f} cos01={st2["cos01_mean"]:.3f}')
    check('low-rank e1 high', st2['e1_mean'] > 0.85, f'e1={st2["e1_mean"]:.3f}')
    check('low-rank cos high', st2['cos01_mean'] > 0.9, f"cos01={st2['cos01_mean']:.3f}")

    log('== selftest 3/3: orthogonal-pass structure (division-of-labor extreme) ==')
    ortho = torch.zeros(256, 3, 128)
    for i in range(256):
        q, _ = torch.linalg.qr(torch.randn(128, 3))
        ortho[i] = q.T * 3.0
    st3 = spectrum_stats(ortho)
    log(f'  orthogonal: e1_mean={st3["e1_mean"]:.3f}')
    check('orthogonal e1 low-ish', st3['e1_mean'] < st2['e1_mean'] - 0.2,
          f"ortho={st3['e1_mean']:.3f} vs lowrank={st2['e1_mean']:.3f}")

    log('== selftest 4/4: axis_spectrum — low-rank axis vs isotropic axis ==')
    lr = torch.randn(2048, 1) @ torch.randn(1, 8) * 3.0 + 0.05 * torch.randn(2048, 8)
    iso = torch.randn(2048, 8)
    sl = axis_spectrum(lr)
    si = axis_spectrum(iso)
    log(f'  lowrank axis: eff_rank_norm={sl["eff_rank_norm"]:.3f} e1={sl["e1"]:.3f} | iso: eff_rank_norm={si["eff_rank_norm"]:.3f} e1={si["e1"]:.3f}')
    check('lowrank axis concentrated', sl['eff_rank_norm'] < 0.3, f'ern={sl["eff_rank_norm"]:.3f}')
    check('iso axis near full rank', si['eff_rank_norm'] > 0.7, f'ern={si["eff_rank_norm"]:.3f}')

    log('== selftest 5/6: mean_ratio — shared-dominant vs orthogonal trajectories ==')
    base5 = torch.randn(256, 1, 128) * 3.0
    shared = base5 + 0.1 * torch.randn(256, 3, 128)
    st5 = spectrum_stats(shared)
    log(f'  shared-dominant: mean_ratio={st5["mean_ratio_mean"]:.3f}')
    check('shared mean_ratio high', st5['mean_ratio_mean'] > 0.9, f'mr={st5["mean_ratio_mean"]:.3f}')
    # mean-cancelling structure: z2 = -z0 + noise -> mean direction ~empty.
    # (orthogonal passes have mean_ratio exactly 1/P — the zero-information
    # floor — so discrimination must be vs a genuinely cancelling construction)
    cancel = torch.zeros(256, 3, 128)
    z0 = torch.randn(256, 128) * 2.0
    cancel[:, 0, :] = z0
    cancel[:, 1, :] = 0.05 * torch.randn(256, 128)
    cancel[:, 2, :] = -z0 + 0.05 * torch.randn(256, 128)
    st6 = spectrum_stats(cancel)
    log(f'  mean-cancelling: mean_ratio={st6["mean_ratio_mean"]:.3f}')
    check('cancelling mean_ratio low', st6['mean_ratio_mean'] < 0.15, f'mr={st6["mean_ratio_mean"]:.3f}')

    log('== selftest 6/6: ContrastGram — low-dim contrast subspace must compress, isotropic must not ==')
    dirA = torch.randn(128, 4)
    coefs = torch.randn(512, 4) * 2.0
    z1 = coefs @ dirA.T  # [512, 128] low-rank base component
    trajs_lr = torch.zeros(512, 3, 128)
    trajs_lr[:, 0, :] = z1 + 0.01 * torch.randn(512, 128)
    trajs_lr[:, 1, :] = z1 + (coefs[:, :1] @ dirA[:, :1].T) + 0.01 * torch.randn(512, 128)
    trajs_lr[:, 2, :] = z1 - (coefs[:, 1:2] @ dirA[:, 1:2].T) + 0.01 * torch.randn(512, 128)
    cg = ContrastGram(2, 128)
    cg.update(trajs_lr.numpy())
    spec = cg.spectrum()
    t16 = spec['contrast1']['top16_energy']
    log(f'  low-rank contrasts: top16_energy={t16:.3f} eff_rank_norm={spec["contrast1"]["eff_rank_norm"]:.3f}')
    check('low-rank contrast compressible', t16 > 0.9, f'top16={t16:.3f}')
    cg2 = ContrastGram(2, 128)
    cg2.update(torch.randn(512, 3, 128).numpy())
    spec2 = cg2.spectrum()
    t16i = spec2['contrast1']['top16_energy']
    log(f'  isotropic contrasts: top16_energy={t16i:.3f}')
    check('isotropic contrast not compressible at 16', t16i < 0.45, f'top16={t16i:.3f}')

    log('== selftest 7/7: pass_margin_nll — hidden aligned with targets must beat random hidden ==')
    V, C7, T7 = 500, 32, 96
    torch.manual_seed(1)
    emb = torch.randn(V, C7)
    ids7 = torch.randint(0, V, (1, T7))

    def ident_norm(h):
        return h
    # hidden that perfectly predicts the next token: position t carries emb[ids[t+1]]
    good = torch.zeros(1, T7, C7)
    good[0, :-1, :] = emb[ids7[0, 1:]]
    nll_good, ng = _pass_margin_nll_impl(good, ident_norm, emb, ids7, skip_positions=8, chunk=32, softcap=0.0)
    nll_rand, nr = _pass_margin_nll_impl(torch.randn(1, T7, C7), ident_norm, emb, ids7,
                                         skip_positions=8, chunk=32, softcap=0.0)
    log(f'  aligned nll={nll_good:.3f} vs random nll={nll_rand:.3f} (n={ng})')
    check('aligned hidden low nll', nll_good < 1.0, f'nll={nll_good:.3f}')
    check('random hidden high nll', nll_rand > nll_good + 3.0, f'rand={nll_rand:.3f}')
    # skip_positions: positions before skip must not be counted
    nll_skip, n_skip = _pass_margin_nll_impl(good, ident_norm, emb, ids7, skip_positions=T7 - 5, chunk=32, softcap=0.0)
    check('skip_positions shrinks count', n_skip < ng // 2, f'n={n_skip} vs {ng}')

    log('selftest ' + ('FAIL' if failures else 'PASS'))
    return 1 if failures else 0


# ---------------------------------------------------------------
# capture patch — pass-through, capture-only
# ---------------------------------------------------------------

class KVCapturePatch:
    """Wrap loop core layers' self_attn.forward — FULL REIMPLEMENTATION
    (DepthKVPatch protocol), NOT a capture-then-call-orig wrapper.

    Why: Inkling2LoopShortConvolution mutates conv state INSIDE k_proj
    (cache.update_conv_state in the conv forward, verified in transformers
    modeling_inkling2_loop.py). A capture-then-call-original design would run
    the conv twice and corrupt state — the attention math would no longer be
    the model's real math. Instead we compute q/k/v once, capture pre-cache
    (k,v), run cache.update once, and evaluate attention via
    merge_depth_attention with an EMPTY depth set — proven bitwise identical
    to HF eager_attention_forward by depthkv_probe selftest 1/5. The forward
    therefore IS the model's real forward; capture is a pure side channel.
    """

    def __init__(self, text_model):
        self.store = {}     # (pass, ll) -> (k[B,KV,T,C] bf16 cpu, v same)
        self.wrapped = []
        layers = text_model.layers
        for ll in range(NUM_LOOP):
            attn = layers[LOOP_START + ll].self_attn
            orig = attn.forward
            counter = {'k': 0}

            def make(orig=orig, counter=counter, ll=ll, attn=attn):
                patch = self

                def fwd(hidden_states, attention_mask=None, relative_distance=None,
                        conv_mask=None, cache=None, key_hidden_states=None,
                        value_hidden_states=None, cache_offset=0, **kwargs):
                    pass_idx = counter['k'] % NUM_PASSES
                    counter['k'] += 1
                    khs = hidden_states if key_hidden_states is None else key_hidden_states
                    vhs = hidden_states if value_hidden_states is None else value_hidden_states
                    query_states = attn.q_proj(hidden_states, kwargs['position_ids'])
                    key_states = attn.k_proj(khs, cache=cache, conv_mask=conv_mask,
                                             cache_offset=cache_offset, **kwargs)
                    value_states = attn.v_proj(vhs, cache=cache, conv_mask=conv_mask,
                                               cache_offset=cache_offset, **kwargs)
                    patch.store[(pass_idx, ll)] = (
                        key_states.detach().to(torch.bfloat16).cpu(),
                        value_states.detach().to(torch.bfloat16).cpu(),
                        query_states.detach().to(torch.bfloat16).cpu())
                    if cache is not None:
                        key_states, value_states = cache.update(
                            key_states, value_states, attn.layer_idx + cache_offset, kwargs=kwargs)
                    position_bias = attn.relative_position_bias(
                        hidden_states, relative_distance, kwargs['position_ids'])
                    sinks = attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
                    attn_out, _stats = merge_depth_attention(
                        query_states, key_states, value_states,
                        attention_mask, attn.scaling, position_bias, sinks,
                        [], torch.zeros(attn.num_heads, dtype=torch.float32,
                                        device=query_states.device),
                        attn.num_key_value_groups)
                    input_shape = hidden_states.shape[:-1]
                    attn_out = attn_out.reshape(*input_shape, -1).contiguous()
                    attn_out = attn.o_proj(attn_out, hidden_states)
                    return attn_out, None
                return fwd

            attn.forward = make()
            self.wrapped.append((attn, orig))

    def reset(self):
        self.store = {}
        for attn, _orig in self.wrapped:
            pass  # counters are per-closure; fresh capture per forward is fine
            # because reset() is called between independent sequences and each
            # closure counter restarts modulo NUM_PASSES alignment per forward.

    def close(self):
        for attn, orig in self.wrapped:
            attn.forward = orig
        self.wrapped = []


def run_probe(args):
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_file = None
    for c in ('model-00001-of-00001.safetensors', 'model.safetensors'):
        p = os.path.join(args.checkpoint, c)
        if os.path.exists(p):
            ckpt_file = p
            break
    assert ckpt_file, f'no safetensors in {args.checkpoint}'
    model, missing, unexpected, expert_bytes = load_native_inkling(
        ckpt_file, args.checkpoint, device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner

    # probe texts: fixed slice of the train-texts stream (same distribution
    # the depthkv/loom kernels use — comparable across experiments)
    texts = []
    with open(args.data) as f:
        for i, line in enumerate(f):
            if i >= args.n_texts * 4:
                break
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                pass
    texts = texts[:args.n_texts]
    log(f'probe texts: {len(texts)} x seq{args.seq_len}')

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    from transformers import DynamicCache
    patch = KVCapturePatch(text_model)
    # 2026-12-07 pass-margin probe (FLM 2612.04683 Fig.14 port): capture the
    # loop-block output once per pass; after each text's forward, read each
    # pass's hidden through the shared readout (final norm + unembed + softcap)
    # and measure teacher-forced NLL. This is the width-vs-depth question's
    # Inkling measurement: thin pass2->pass3 margin opens FLM-style width
    # allocation as a literature-backed alternative; thick margin closes it.
    # Bias note (declared in the report): logit-lens underestimates early-pass
    # information because it skips the unshared output layers (18-23) — margins
    # are a LOWER bound on the true stop-early counterfactual, but the pass
    # ORDERING is the decision-relevant quantity and is unbiased by monotone
    # readout mismatch.
    pm_hook = PassMarginHook(text_model)
    # resolve readout: text_model.norm + top-level lm_head (renamed from
    # model.llm.unembed by the loader)
    norm_mod = getattr(text_model, 'norm', None)
    lm_head = getattr(model, 'lm_head', None) or getattr(inner, 'lm_head', None)
    if lm_head is None and hasattr(model, 'get_output_embeddings'):
        lm_head = model.get_output_embeddings()
    softcap = float(getattr(getattr(model, 'config', None), 'final_logit_softcapping', 0.0) or
                    getattr(getattr(getattr(model, 'config', None), 'text_config', None), 'final_logit_softcapping', 0.0) or 0.0)
    pass_margin_rows = []   # per-text dicts
    if norm_mod is None or lm_head is None:
        log('WARN pass-margin: norm or lm_head unresolved — probe arm disabled')
        pm_hook.close()
        pm_hook = None
    else:
        log(f'pass-margin armed: softcap={softcap}')
    per_layer = {}   # ll -> list of per-text stat dicts
    # 2026-12-07 three-axis extension (LLA deepread §4 replication): accumulate
    # subsampled raw K captures for head-axis and layer-axis spectra. Memory cap:
    # KV(8) x T/8(60) x C(128) x 2 bytes x 12 layers x 2 passes-sampled x n_texts
    # ~ 30MB per text at seq 512 — bounded, n_texts small.
    axis_store = {'k': {}, 'v': {}}   # name -> ll -> list of [pass, KV, n_tok, C] tensors
    proto_r2 = {}   # ll -> pass -> kvhead -> [r2 per text]  (TALA prototype protocol)
    # 2026-12-07 DLA zero-cost ablation arm: contrast-direction compressibility
    # (fixed Helmert basis, no learning) accumulated online per (ll, name).
    contrast_grams = {}   # (ll, name) -> ContrastGram
    import random as _rnd
    _rnd.seed(0)
    with torch.no_grad():
        for ti, text in enumerate(texts):
            ids = tok(text, return_tensors='pt').input_ids[:, :args.seq_len].to(device)
            if ids.shape[1] < 64:
                continue
            patch.store = {}
            cache = DynamicCache(config=model.config)
            text_model(input_ids=ids, cache=cache, use_cache=True)
            # analyze: per (pass, ll) we have [B,KV,T,C]; build trajectories per token/head
            for ll in range(NUM_LOOP):
                try:
                    k0, v0, q0 = patch.store[(0, ll)]
                    k1, v1, q1 = patch.store[(1, ll)]
                    k2, v2, q2 = patch.store[(2, ll)]
                    vv0, vv1, vv2 = v0, v1, v2
                except KeyError:
                    log(f'WARN: missing capture at ll={ll} — counter desync?')
                    continue
                # [B,KV,T,C] -> per (batch,kvhead,token) trajectory [P,C]
                for name, mats in (('k', (k0, k1, k2)), ('v', (vv0, vv1, vv2))):
                    B, KV, T, C = mats[0].shape
                    # subsample tokens for speed: every 8th position past 32
                    idx = torch.arange(32, T, 8)
                    trajs = []
                    for b in range(B):
                        for h in range(KV):
                            seqs = [mats[p][b, h].float() for p in range(NUM_PASSES)]  # [T,C] each
                            tr = torch.stack([s[idx] for s in seqs], dim=1)  # [n_tok, P, C]
                            trajs.append(tr)
                    trajs = torch.cat(trajs, dim=0)  # [B*KV*n_tok, P, C]
                    st = spectrum_stats(trajs)
                    per_layer.setdefault(ll, {}).setdefault(name, []).append(st)
                    cg = contrast_grams.get((ll, name))
                    if cg is None:
                        cg = ContrastGram(NUM_PASSES - 1, C)
                        contrast_grams[(ll, name)] = cg
                    cg.update(trajs.numpy() if isinstance(trajs, torch.Tensor) else trajs)
            for ll in range(NUM_LOOP):
                for name in ('k', 'v'):
                    mats = [patch.store[(p, ll)][0 if name == 'k' else 1] for p in range(NUM_PASSES)]
                    B, KV, T, C = mats[0].shape
                    idx = torch.arange(32, T, 8)
                    for p in (0, NUM_PASSES - 1):
                        sub = mats[p][:, :, idx, :].float().cpu()   # [B,KV,n_tok,C]
                        axis_store[name].setdefault(ll, {}).setdefault(p, []).append(sub)
            # ---- TALA token-prototype R2 (loom head-safety ruler) ----
            # per (ll, pass, kv-head): replace repeated-token keys with their
            # identity prototype, recompute q.k scores, R2 of score preservation.
            # GQA note: Inkling keys are per-KV-head (8) but queries per-Q-head
            # (24, groups of 3); scores computed per KV head using its group's
            # first query head — the matching-function semantics is unchanged.
            ids_row = ids[0].tolist()
            T_len = ids.shape[1]
            for ll in range(NUM_LOOP):
                for p in range(NUM_PASSES):
                    kmat, vmat, qmat = patch.store[(p, ll)]
                    B, KV, T, C = kmat.shape
                    if T != T_len:
                        continue
                    for h in range(KV):
                        keys = kmat[0, h].float()          # [T, C]
                        # query head group: GQA groups contiguous q heads
                        g = model.config.num_key_value_groups if hasattr(model.config, 'num_key_value_groups') else 3
                        qh = qmat[0, h * g].float()         # [T, C] first q head of the group
                        # causal-masked raw scores s[tq, tk] = qh[tq].keys[tk] / sqrt(C), tk <= tq
                        scores = (qh @ keys.T) / (C ** 0.5)
                        # build prototype-replaced keys
                        from collections import defaultdict as _dd
                        groups = _dd(list)
                        for posi, tid in enumerate(ids_row):
                            groups[int(tid)].append(posi)
                        repl = {t: ix for t, ix in groups.items() if len(ix) >= 2}
                        if len(repl) < 3:
                            continue
                        keys_p = keys.clone()
                        cols = []
                        for t, ix in repl.items():
                            proto = keys[ix].mean(dim=0)
                            for posi in ix:
                                keys_p[posi] = proto
                                cols.append(posi)
                        scores_p = (qh @ keys_p.T) / (C ** 0.5)
                        cols = sorted(set(cols))
                        # causal-valid entries only: rows past the column position
                        rr = []
                        for c in cols:
                            lo = c + 1
                            if lo >= T:
                                continue
                            rr.append((scores[lo:, c] - scores_p[lo:, c]).pow(2).sum().item())
                            # accumulate total variance lazily below
                        s_real = torch.cat([scores[c + 1:, c] for c in cols if c + 1 < T])
                        s_prot = torch.cat([scores_p[c + 1:, c] for c in cols if c + 1 < T])
                        if s_real.numel() < 64:
                            continue
                        r2 = prototype_r2_scores(s_real, s_prot)
                        proto_r2.setdefault(ll, {}).setdefault(p, {}).setdefault(h, []).append(r2)
            log(f'text {ti}: captured {len(patch.store)} (pass,ll) pairs')
            # ---- pass-margin evaluation (zero extra forward passes) ----
            if pm_hook is not None and len(pm_hook.hiddens) == NUM_PASSES:
                row = {'text': ti}
                uw = lm_head.weight
                for p in range(NUM_PASSES):
                    h = pm_hook.hiddens[p].float().to(device)
                    nll, npos = _pass_margin_nll_impl(
                        h, norm_mod, uw, ids, skip_positions=32, chunk=64,
                        softcap=softcap)
                    row[f'p{p}_nll'] = nll
                    row['n_positions'] = npos
                    del h
                row['margin_12'] = row['p1_nll'] - row['p0_nll'] if 'p1_nll' in row else float('nan')
                row['margin_23'] = row['p2_nll'] - row['p1_nll'] if 'p2_nll' in row else float('nan')
                pass_margin_rows.append(row)
                if ti == 0:
                    log('pass-margin text0: p0=%.3f p1=%.3f p2=%.3f | margin12=%.3f margin23=%.3f' % (
                        row['p0_nll'], row['p1_nll'], row['p2_nll'],
                        row['margin_12'], row['margin_23']))
                pm_hook.hiddens = {}
                pm_hook.counter = 0
            del cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    patch.close()

    # aggregate per layer
    report = {'per_layer': {}, 'aggregate': {}}
    allk, allv = [], []
    for ll in sorted(per_layer):
        row = {}
        for name in ('k', 'v'):
            sts = per_layer[ll].get(name, [])
            if not sts:
                continue
            agg = {
                'e1_mean': float(np.mean([s['e1_mean'] for s in sts])),
                'cos01_mean': float(np.mean([s['cos01_mean'] for s in sts])),
                'cos12_mean': float(np.mean([s['cos12_mean'] for s in sts])),
                'res1_mean': float(np.mean([s['res1_mean'] for s in sts])),
                'mean_ratio_mean': float(np.mean([s['mean_ratio_mean'] for s in sts])),
                'n_samples': sum(s['n'] for s in sts),
            }
            row[name] = agg
            (allk if name == 'k' else allv).append(agg['e1_mean'])
        report['per_layer'][str(ll)] = row
        log(f"ll{ll}: K e1={row.get('k', {}).get('e1_mean', float('nan')):.3f} "
            f"V e1={row.get('v', {}).get('e1_mean', float('nan')):.3f} "
            f"cos01(K)={row.get('k', {}).get('cos01_mean', float('nan')):.3f}")

    e1k = float(np.mean(allk)) if allk else float('nan')
    e1v = float(np.mean(allv)) if allv else float('nan')
    e1 = float(np.nanmean([e1k, e1v]))
    if e1 >= 0.80:
        verdict = 'PREMISE HOLDS — loop-axis compression lane OPEN (proceed to codec-fitting probe: LLA/LoopVQ)'
    elif e1 >= 0.65:
        verdict = 'PARTIAL — compression viable only with residual/hybrid coding (LoopKV-style); weaker lane, measure codec rate-distortion before investing'
    else:
        verdict = 'PREMISE FAILS on fixed-3-pass Inkling — cross-loop KV compression lane CLOSES (division-of-labor geometry confirmed at KV level)'
    report['aggregate'] = {'e1_k': e1k, 'e1_v': e1v, 'e1_mean': e1,
                           'verdict': verdict,
                           'chance_band': 'iid 3x128 random e1 ~ 0.39 (selftest-calibrated)'}
    # ---- DLA decomposition arms (2612.02990 zero-cost port) ----
    # mean_ratio: share of trajectory energy in the cross-pass mean direction.
    #   High (>~0.7) -> explicit mean bypass is a cheap guaranteed win in ANY
    #   codec design; low -> DLA-style decomposition shape does not fit Inkling.
    # contrast spectra: fixed-Helmert-basis contrast covariance. top16/top32
    #   energy = the compressibility ceiling of a LEARNING-FREE fixed-basis
    #   codec; compare against the joint-lowrank (LLA-style) arm on the same
    #   captures to split "fixed basis suffices" vs "learned basis needed".
    mr_k, mr_v = [], []
    for ll in sorted(per_layer):
        for name, acc in (('k', mr_k), ('v', mr_v)):
            sts = per_layer[ll].get(name, [])
            if sts:
                acc.append(float(np.mean([s['mean_ratio_mean'] for s in sts])))
    contrast_report = {}
    for (ll, name), cg in sorted(contrast_grams.items()):
        contrast_report[f'll{ll}/{name}'] = cg.spectrum()
    # compressibility digest across layers: mean top16 energy per contrast
    digest = {}
    for ckey in ('contrast1', 'contrast2'):
        for name in ('k', 'v'):
            vals = [v[ckey]['top16_energy'] for (ll, nm), v in contrast_report.items()
                    if nm == name and ckey in v and 'top16_energy' in v[ckey]]
            if vals:
                digest[f'{ckey}_{name}_top16_mean'] = float(np.mean(vals))
    report['dla_decomp'] = {
        'mean_ratio_k_mean': float(np.mean(mr_k)) if mr_k else float('nan'),
        'mean_ratio_v_mean': float(np.mean(mr_v)) if mr_v else float('nan'),
        'contrast_spectra': contrast_report,
        'digest_top16': digest,
        'reference': ('DLA 2612.02990: mean bypass structurally lossless; p=16 '
                      'bottleneck per contrast. mean-sharing baseline beat FullKV '
                      'on Ouro/QASPER (41.74 vs 39.79) — shared component dominance '
                      'is the cross-family invariant. Fixed-basis arm is the '
                      'learning-free ablation of the codec design space.'),
    }
    if mr_k:
        log('DLA decomp: mean_ratio K=%.3f V=%.3f | contrast top16 digest: %s' % (
            float(np.mean(mr_k)), float(np.mean(mr_v)) if mr_v else float('nan'),
            {k: round(v, 3) for k, v in digest.items()}))
    # ---- three-axis spectra (LLA Fig.2 replication) ----
    # loop axis: the e1 trajectory stats above ARE the loop-axis measurement.
    # head axis: per (ll, pass, token) stack the KV heads' vectors -> samples over
    #   tokens, components over the KV-head axis (grouped as [KV, C] flattened is
    #   wrong — the axis components are heads, so treat each head's full vector
    #   as a point in C dims? No: mirroring LLA Fig.2, the head-axis spectrum is
    #   the covariance over the HEAD index: samples = tokens x channels? The
    #   paper's operationalization: effective rank of the matrix whose rows are
    #   indexed by head. Implementable form: X[tok, head*C] reshape per layer,
    #   covariance over the full head*C dims would measure channel structure
    #   instead. Correct mirror: for each (tok), the matrix [KV, C]; spectrum of
    #   the KV-dim covariance aggregated across tokens — i.e. project each token's
    #   head-vectors onto head-mixing space. Simplest faithful form: concatenate
    #   per-head mean vectors over tokens -> samples [n_tok, KV*C] would again be
    #   channel-dominated. We follow the LLA appendix operationalization:
    #   axis spectrum = eigvalsh of covariance computed AFTER flattening the
    #   axis into feature dims, samples over tokens: for head axis, features are
    #   (head, channel) pairs BUT normalized per-head first so channel energy
    #   can't dominate; the participation-ratio signal then reflects head mixing.
    axes_report = {}
    for name in ('k', 'v'):
        per_ll_head, per_ll_layer = {}, {}
        # head axis per layer: use pass 0
        for ll in sorted(axis_store[name]):
            tens = axis_store[name][ll].get(0, [])
            if not tens:
                continue
            X = torch.cat(tens, dim=0)      # [Btot, KV, n_tok, C]
            Bt, KV, nt, C = X.shape
            # per-head unit-normalize then flatten head axis into features
            Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            feats = Xn.permute(0, 2, 1, 3).reshape(-1, KV * C)   # [Btot*nt, KV*C]
            per_ll_head[ll] = axis_spectrum(feats)
        # layer axis: per (pass, token-position-index) stack across layers —
        #   aligned by token index: use per-layer [KV, n_tok, C] means over batch,
        #   then covariance across layers.
        for p in (0, NUM_PASSES - 1):
            layer_feats = []
            for ll in sorted(axis_store[name]):
                tens = axis_store[name][ll].get(p, [])
                if not tens:
                    continue
                X = torch.cat(tens, dim=0)         # [Btot,KV,nt,C]
                layer_feats.append(X.mean(dim=(0, 1)))  # [nt, C]
            if len(layer_feats) == NUM_LOOP:
                L = torch.stack(layer_feats, dim=0)    # [NUM_LOOP, nt, C]
                Ln = L / L.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                feats = Ln.permute(1, 0, 2).reshape(Ln.shape[1], -1)  # [nt, NUM_LOOP*C]
                per_ll_layer[p] = axis_spectrum(feats)
        axes_report[name] = {'head_axis_per_layer': {str(k): v for k, v in per_ll_head.items()},
                             'layer_axis_per_pass': {str(k): v for k, v in per_ll_layer.items()}}
    report['three_axis'] = axes_report
    try:
        h0 = axes_report['k']['head_axis_per_layer']
        if h0:
            ern = [v['eff_rank_norm'] for v in h0.values() if v['eff_rank_norm'] == v['eff_rank_norm']]
            if ern:
                log('head-axis eff_rank_norm (K, pass0): mean=%.3f min=%.3f max=%.3f — LLA reference: loop-axis 0.61-0.63 steep, head/layer near full-rank' % (
                    float(np.mean(ern)), float(np.min(ern)), float(np.max(ern))))
    except Exception as e:
        log(f'three-axis summary warn: {str(e)[:80]}')
    # ---- prototype R2 aggregation: the loom head-safety ruler ----
    proto_report = {}
    all_r2 = []
    for ll in sorted(proto_r2):
        for p in sorted(proto_r2[ll]):
            for h in sorted(proto_r2[ll][p]):
                vals = proto_r2[ll][p][h]
                if vals:
                    m = float(np.mean(vals))
                    proto_report[f'll{ll}/p{p}/h{h}'] = {'r2_mean': m, 'n': len(vals)}
                    all_r2.append((ll, p, h, m))
    if all_r2:
        arr = np.array([x[3] for x in all_r2])
        report['prototype_r2'] = {
            'per_head': proto_report,
            'mean': float(arr.mean()),
            'p10': float(np.percentile(arr, 10)),
            'p90': float(np.percentile(arr, 90)),
            'reference': 'LT-MLA native recursion-1 R2=0.758; high-R2 heads are loom-sparsification-safe, low-R2 untouchable',
            'safest_heads': sorted(all_r2, key=lambda x: -x[3])[:8],
            'least_safe': sorted(all_r2, key=lambda x: x[3])[:8],
        }
        log('prototype R2: mean=%.3f p10=%.3f p90=%.3f (LT-MLA r1 reference 0.758)' % (
            float(arr.mean()), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))))
    # ---- pass-margin aggregation (FLM Fig.14 Inkling measurement) ----
    if pass_margin_rows:
        p_nlls = {p: [r[f'p{p}_nll'] for r in pass_margin_rows if f'p{p}_nll' in r]
                  for p in range(NUM_PASSES)}
        m12 = [r['margin_12'] for r in pass_margin_rows]
        m23 = [r['margin_23'] for r in pass_margin_rows]
        pm_report = {
            'per_pass_nll_mean': {f'p{p}': float(np.mean(v)) for p, v in p_nlls.items() if v},
            'margin12_mean': float(np.mean(m12)),
            'margin23_mean': float(np.mean(m23)),
            'margin23_p10': float(np.percentile(m23, 10)),
            'margin23_p90': float(np.percentile(m23, 90)),
            'n_texts': len(pass_margin_rows),
            'protocol': ('logit-lens: loop-block output per pass -> final norm + unembed '
                         '+ softcap; teacher-forced next-token NLL, positions>=32. Bias: '
                         'skips unshared output layers 18-23, so margins UNDERESTIMATE the '
                         'stop-early counterfactual; pass ordering is decision-relevant.'),
            'decision_rule': ('margin23/p2_nll thin (<~2-3% relative) => pass-3 serial depth '
                              'questionable, FLM-style width allocation literature-backed; '
                              'thick margin => fixed-3-pass not in diminishing-return zone, '
                              'FLM lane closes for Inkling. FLM reference: 500M 4-loop plain '
                              'final loop changed only 0.28% of predictions.'),
        }
        report['pass_margin'] = pm_report
        rel = pm_report['margin23_mean'] / max(pm_report['per_pass_nll_mean'].get('p2', 1.0), 1e-9)
        log('pass-margin AGGREGATE: margin12=%.3f margin23=%.3f (relative %.1f%% of p2 NLL)' % (
            pm_report['margin12_mean'], pm_report['margin23_mean'], rel * 100))
    report['wall_min'] = round((time.time() - t0) / 60, 1)
    log('AGGREGATE: e1(K)=%.3f e1(V)=%.3f -> %s' % (e1k, e1v, verdict))
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f'saved {args.out}')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--checkpoint', default='/kaggle/input/inkling2-mini-hf')
    ap.add_argument('--data', default='/kaggle/input/inkling-train-texts/train_texts.jsonl')
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--n-texts', type=int, default=6)
    ap.add_argument('--out', default='/kaggle/working/lla_spectrum_probe.json')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    sys.exit(run_probe(args))


if __name__ == '__main__':
    main()
