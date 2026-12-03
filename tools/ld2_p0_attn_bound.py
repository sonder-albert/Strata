#!/usr/bin/env python3
"""P0 gate: attention-output perturbation bound for LD2/TQ4 KV compression.

Simulates causal attention over real Inkling KV cache dumps (L11, visits 17/29/41
= pass0/1/2, 100 positions, 8 kv heads) with exact fp64 vs compressed-reconstructed
rows. Answers: does softmax attention amplify or attenuate the codec error?
Gate: output relative error < 1% (20dB SNR) -> proceed to P1 Metal kernel.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.expanduser('~/dageno-modelbench/strata-fork/tools'))
import importlib.util
spec = importlib.util.spec_from_file_location("codec", os.path.expanduser("~/dageno-modelbench/strata-fork/tools/ld2_codec_test.py"))
# don't execute the __main__ prints; copy the primitives instead
exec(open(os.path.expanduser("~/dageno-modelbench/strata-fork/tools/ld2_codec_test.py")).read().split("man, data = load")[0])

man = json.load(open('/tmp/kvdump_xpass/manifest.json'))
def load_visit(v):
    out = {}
    for kv in ('k','v'):
        p = f'/tmp/kvdump_xpass/kv_v{v:02d}_{kv}.bin'
        n = man['npos']*man['n_kv']*man['head_dim']
        arr = np.fromfile(p, dtype=np.uint16)[:n].view(np.float16)
        out[kv] = arr.reshape(man['npos'], man['n_kv'], man['head_dim']).astype(np.float64)
    return out

P0, P1, P2 = 17, 29, 41
d0, d1, d2 = load_visit(P0), load_visit(P1), load_visit(P2)
npos, nh, dim = d0['k'].shape
print(f"positions={npos} heads={nh} dim={dim}")

def compress_rows(x0, x1, x2, mode):
    """x0/x1/x2: [npos, dim] rotated-space rows for passes 0/1/2.
    Returns reconstructed (uncompressed-space) rows per pass.
    mode: 'K' uses anchor-TQ4 + LD2 deltas; 'V-TQ4' independent TQ4 per pass;
    'V-LD2' same chain as K."""
    r0 = rotate(x0); r1 = rotate(x1); r2 = rotate(x2)
    a0, _ = tq4_roundtrip(r0)
    if mode == 'K' or mode == 'V-LD2':
        e1, _, _ = ld2_roundtrip(r1, a0)
        e2, _, _ = ld2_roundtrip(r2, a0)
    else:  # V-TQ4 independent
        e1, _ = tq4_roundtrip(r1)
        e2, _ = tq4_roundtrip(r2)
    # inverse rotation is orthogonal; fwht is involutory up to normalization:
    # rotate() applies H*D then /sqrt(n) inside fwht; inverse = fwht(y)*signs *? 
    # Since we measure relative error and the transform is orthogonal, we can stay
    # in rotated space for K inner products AND for V outputs (orthonormal).
    return a0, e1, e2

def attn_out(q, K, V):
    """q [dim], K/V [T, dim] -> output [dim], no scaling (scale cancels in error ratio)."""
    s = K @ q / np.sqrt(dim)
    s = s - s.max()
    w = np.exp(s); w /= w.sum()
    return w @ V

rng = np.random.default_rng(0)
results = {}
for vmode in ('V-TQ4', 'V-LD2'):
    rel_errs, snrs = [], []
    for h in range(nh):
        # build compressed caches per pass
        caches = {}
        for pass_idx, dd in enumerate((d0, d1, d2)):
            Kc = np.zeros((npos, dim)); Vc = np.zeros((npos, dim))
            for pos in range(npos):
                k0, k1, k2 = compress_rows(d0['k'][pos,h], d1['k'][pos,h], d2['k'][pos,h], 'K')
                v0, v1, v2 = compress_rows(d0['v'][pos,h], d1['v'][pos,h], d2['v'][pos,h], vmode)
                Kc[pos] = (k0, k1, k2)[pass_idx]
                Vc[pos] = (v0, v1, v2)[pass_idx]
            caches[pass_idx] = (Kc, Vc)
        # exact rotated-space cache for comparison (rotation is orthonormal -> same geometry)
        exact = {}
        for pass_idx, dd in enumerate((d0, d1, d2)):
            Ke = np.zeros((npos, dim)); Ve = np.zeros((npos, dim))
            for pos in range(npos):
                Ke[pos] = rotate(dd['k'][pos,h]); Ve[pos] = rotate(dd['v'][pos,h])
            exact[pass_idx] = (Ke, Ve)
        # probe: query = exact K rows (proxy for Q distribution) at late positions
        for pass_idx in (0, 1, 2):
            for qi in (50, 75, 99):
                q = exact[pass_idx][0][qi]
                for T in (qi+1,):  # causal window
                    oe = attn_out(q, exact[pass_idx][0][:T], exact[pass_idx][1][:T])
                    oc = attn_out(q, caches[pass_idx][0][:T], caches[pass_idx][1][:T])
                    err = ((oe-oc)**2).sum(); sig = (oe**2).sum()
                    rel = np.sqrt(err/max(sig,1e-30))
                    rel_errs.append(rel)
                    snrs.append(10*np.log10(sig/max(err,1e-30)))
    results[vmode] = (rel_errs, snrs)
    print(f"{vmode}: output rel-err mean={np.mean(rel_errs)*100:.2f}% max={np.max(rel_errs)*100:.2f}%  SNR mean={np.mean(snrs):.1f}dB min={np.min(snrs):.1f}dB  (n={len(rel_errs)})")

# reference: input-row SNR for comparison (attenuation check)
print("\ninput-row reference: K-LD2 ~20.4dB / V-TQ4 ~20dB / V-LD2 p2 ~13.3dB (codec test)")
print("gate: mean rel-err < 1% (SNR > 40dB ideal, >20dB = parity with input) -> P1 GO")
