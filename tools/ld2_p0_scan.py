#!/usr/bin/env python3
"""P0 scan: K-LD{2,3,4} x V-TQ{3,4} attention-output error vs fp8 baseline.
Goal: find a config that reaches fp8-level attention error (mean rel-err ~2.7%)
at meaningfully better compression. fp8 = 4096 B/token global KV (8 visits x 512B),
compressed chain = anchor 2*528 + delta rows per bit-width.
"""
import os, json
import numpy as np
exec(open(os.path.expanduser("~/dageno-modelbench/strata-fork/tools/ld2_codec_test.py")).read().split("man, data = load")[0])

def lloydmax_gauss(bits, iters=200):
    M = 1 << bits
    xs = np.linspace(0, 6, 200001)
    pdf = np.exp(-xs**2/2)
    # init positive centroids uniformly
    cents = np.linspace(0.15, 2.5, M//2)
    for _ in range(iters):
        bounds = (cents[:-1] + cents[1:]) / 2
        bounds = np.concatenate([[0], bounds, [np.inf]])
        newc = np.zeros_like(cents)
        for i in range(M//2):
            m = (xs >= bounds[i]) & (xs < bounds[i+1])
            w = pdf[m]
            newc[i] = (xs[m]*w).sum()/w.sum()
        if np.abs(newc-cents).max() < 1e-10: break
        cents = newc
    return cents, np.concatenate([[0], (cents[:-1]+cents[1:])/2])

def make_quant(bits):
    M = 1 << bits
    cents_pos, bounds_pos = lloydmax_gauss(bits)
    C = np.concatenate([cents_pos, -cents_pos])
    B = bounds_pos  # positive magnitude boundaries len M/2
    def q(z):
        az = np.abs(z)
        mag = np.zeros_like(az, dtype=int)
        for b in B[1:]: mag += (az >= b).astype(int)
        mag = np.clip(mag, 0, M//2-1)
        return np.where(z < 0, M//2+mag, mag)
    def dq(codes):
        return C[codes]
    return q, dq

Q = {b: make_quant(b) for b in (2,3,4)}
# patch 4-bit to use the exact sphere-derived C4/B4 tables from the codec test
def q4exact(z):
    az = np.abs(z)
    mag = np.zeros_like(az, dtype=int)
    for b in B4: mag += (az >= b).astype(int)
    mag = np.clip(mag, 0, 7)
    return np.where(z < 0, 8+mag, mag)
Q[4] = (q4exact, dequant4)

def tqn_roundtrip(vec, bits):
    q, dq = Q[bits]
    s = np.sqrt((vec**2).mean())
    if s <= 0: return vec*0
    return dq(q(vec/s)) * s

def ldn_roundtrip(vec, anchor_hat, bits):
    q, dq = Q[bits]
    na = (anchor_hat**2).sum()
    alpha = np.clip((vec*anchor_hat).sum() / max(na, 1e-12), -4, 4)
    r = vec - alpha*anchor_hat
    sc = np.sqrt((r**2).mean())
    if sc <= 0: return alpha*anchor_hat
    return alpha*anchor_hat + sc*dq(q(r/sc))

man = json.load(open('/tmp/kvdump_xpass/manifest.json'))
def load_visit(v):
    out = {}
    for kv in ('k','v'):
        p = f'/tmp/kvdump_xpass/kv_v{v:02d}_{kv}.bin'
        n = man['npos']*man['n_kv']*man['head_dim']
        arr = np.fromfile(p, dtype=np.uint16)[:n].view(np.float16)
        out[kv] = arr.reshape(man['npos'], man['n_kv'], man['head_dim']).astype(np.float64)
    return out
d0, d1, d2 = load_visit(17), load_visit(29), load_visit(41)
npos, nh, dim = d0['k'].shape

def attn_out(q, K, V):
    s = K @ q / np.sqrt(dim); s = s - s.max()
    w = np.exp(s); w /= w.sum()
    return w @ V

# precompute exact rotated caches once
exact = {}
for pass_idx, dd in enumerate((d0,d1,d2)):
    exact[pass_idx] = {}
    for h in range(nh):
        Ke = np.stack([rotate(dd['k'][pos,h]) for pos in range(npos)])
        Ve = np.stack([rotate(dd['v'][pos,h]) for pos in range(npos)])
        exact[pass_idx][h] = (Ke, Ve)

def eval_config(kbits, vbits, vdelta):
    """vdelta: True=V uses LD delta chain at vbits; False=independent TQ."""
    rel = []
    for h in range(nh):
        for pass_idx in (0,1,2):
            Kc = np.zeros((npos,dim)); Vc = np.zeros((npos,dim))
            for pos in range(npos):
                r0k = exact[0][h][0][pos]; r1k = exact[1][h][0][pos]; r2k = exact[2][h][0][pos]
                r0v = exact[0][h][1][pos]; r1v = exact[1][h][1][pos]; r2v = exact[2][h][1][pos]
                a0k = tqn_roundtrip(r0k, 4)   # K anchor always TQ4
                krows = (a0k, ldn_roundtrip(r1k, a0k, kbits), ldn_roundtrip(r2k, a0k, kbits))
                if vdelta:
                    a0v = tqn_roundtrip(r0v, 4)
                    vrows = (a0v, ldn_roundtrip(r1v, a0v, vbits), ldn_roundtrip(r2v, a0v, vbits))
                else:
                    vrows = tuple(tqn_roundtrip(rv, vbits) for rv in (r0v,r1v,r2v))
                Kc[pos] = krows[pass_idx]; Vc[pos] = vrows[pass_idx]
            Ke, Ve = exact[pass_idx][h]
            for qi in (75, 99):
                q = Ke[qi]; T = qi+1
                oe = attn_out(q, Ke[:T], Ve[:T])
                oc = attn_out(q, Kc[:T], Vc[:T])
                err=((oe-oc)**2).sum(); sig=(oe**2).sum()
                rel.append(np.sqrt(err/max(sig,1e-30)))
    return np.mean(rel)*100, np.max(rel)*100

print("config scan (anchor=pass0-TQ4 both K,V; fp8 attention baseline = 2.71% mean / 3.25% max):")
print(f"{'cfg':<28} {'mean%':>6} {'max%':>6}")
for kbits, vbits, vdelta, lbl in [
    (2,4,False,'K-LD2 V-TQ4indep'),
    (3,4,False,'K-LD3 V-TQ4indep'),
    (4,4,False,'K-TQ4ind V-TQ4indep'),
    (2,3,False,'K-LD2 V-TQ3indep'),
    (3,3,False,'K-LD3 V-TQ3indep'),
]:
    m, x = eval_config(kbits, vbits, vdelta)
    print(f"{lbl:<28} {m:6.2f} {x:6.2f}")
