#!/usr/bin/env python3
"""Offline LD2/TQ4 codec emulation on real Inkling KV dumps.

Validates the LoopDelta-TQ compression chain on real activations (L11 passes) before
committing to a Metal kernel. Compares: bf16(floor) / TQ4-per-visit / LD2 delta chain.
"""
import sys, os, json
import numpy as np

C4 = np.array([0.1277366, 0.3859967, 0.6530482, 0.9364059, 1.2470153, 1.6035745, 2.0451937, 2.6882259,
               -0.1277366, -0.3859967, -0.6530482, -0.9364059, -1.2470153, -1.6035745, -2.0451937, -2.6882259])
B4 = np.array([0.2568666, 0.5195224, 0.7947270, 1.0917106, 1.4252949, 1.8243841, 2.3667098])
SIGN_MASK = [0x9e3779b9, 0x7f4a7c15, 0xbf58476d, 0x1ce4e5b9]
signs = np.array([1.0 if ((SIGN_MASK[d >> 5] >> (d & 31)) & 1) == 0 else -1.0 for d in range(128)])

def fwht(x):
    # normalized Walsh-Hadamard 128, iterative
    h = x.copy().astype(np.float64)
    n = h.shape[-1]
    step = 1
    while step < n:
        h = h.reshape(h.shape[:-1] + (n // (2*step), 2, step))
        a, b = h[..., 0, :].copy(), h[..., 1, :].copy()
        h[..., 0, :] = a + b
        h[..., 1, :] = a - b
        h = h.reshape(x.shape)
        step *= 2
    return h / np.sqrt(n)

def rotate(x):  # R = H * D
    return fwht(x * signs)

def quant4_code(z):
    az = np.abs(z)
    mag = np.zeros_like(az, dtype=int)
    for b in B4: mag += (az >= b).astype(int)
    mag = np.clip(mag, 0, 7)
    return np.where(z < 0, 8 + mag, mag)

def dequant4(codes):
    return C4[codes]

def tq4_roundtrip(vec):
    """vec: [dim] -> (reconstructed in rotated space, scale). Stored rotated."""
    s = np.sqrt((vec**2).mean())  # rms scale
    if s <= 0: return vec*0, 0.0
    z = vec / s  # normalized coords ~ unit sphere scale sqrt(128)*y_i logic: z coord
    codes = quant4_code(z)
    return dequant4(codes) * s, s

def ld2_roundtrip(vec, anchor_hat, alpha=None):
    """vec: rotated current-pass vector; anchor_hat: already-quantized rotated anchor."""
    na = (anchor_hat**2).sum()
    if alpha is None:
        alpha = np.clip((vec*anchor_hat).sum() / max(na, 1e-12), -4, 4)
    r = vec - alpha * anchor_hat
    sc = np.sqrt((r**2).mean())
    if sc <= 0: return alpha*anchor_hat, alpha, 0.0
    z = r / sc
    az = np.abs(z)
    hi = (az >= 0.9787959).astype(int)
    neg = (z < 0).astype(int)
    code = neg*2 + hi
    cent = np.where(hi.astype(bool), 1.5051565, 0.4524353) * np.where(neg.astype(bool), -1.0, 1.0)
    return alpha*anchor_hat + sc*cent, alpha, sc

def load(d):
    man = json.load(open(os.path.join(d, 'manifest.json')))
    out = {}
    for v in man['visits']:
        rec = {}
        for kv in ('k','v'):
            p = os.path.join(d, 'kv_v%02d_%s.bin' % (v['visit'], kv))
            if os.path.exists(p):
                n = man['npos']*man['n_kv']*man['head_dim']
                arr = np.fromfile(p, dtype=np.uint16)[:n].view(np.float16)
                rec[kv] = arr.reshape(man['npos'], man['n_kv'], man['head_dim']).astype(np.float64)
        out[v['visit']] = rec
    return man, out

man, data = load('/tmp/kvdump_xpass')
def snr(ref, est):
    err = ((ref-est)**2).sum(); sig = (ref**2).sum()
    return 10*np.log10(sig/max(err,1e-30))

for kv in ('k','v'):
    for (p0,p1,p2,lbl) in [(17,29,41,'L11')]:
        res = {'tq4':[], 'ld2_p1':[], 'ld2_p2':[], 'fp16':[]}
        alpha1s, alpha2s = [], []
        n = data[p0][kv].shape[0]
        for pos in range(n):
            for h in range(8):
                x0 = rotate(data[p0][kv][pos,h]); x1 = rotate(data[p1][kv][pos,h]); x2 = rotate(data[p2][kv][pos,h])
                # fp16 floor
                res['fp16'].append(snr(x1, x1.astype(np.float16).astype(np.float64)))
                # TQ4 baseline: quantize each pass independently
                h1, _ = tq4_roundtrip(x1)
                res['tq4'].append(snr(x1, h1))
                # LD2 chain: anchor = quantized p0
                a0, _ = tq4_roundtrip(x0)
                e1, a1, s1 = ld2_roundtrip(x1, a0)
                e2, a2, s2 = ld2_roundtrip(x2, a0)
                alpha1s.append(a1); alpha2s.append(a2)
                res['ld2_p1'].append(snr(x1, e1))
                res['ld2_p2'].append(snr(x2, e2))
        print(f"{lbl} {kv.upper()}: fp16={np.mean(res['fp16']):.1f}dB  TQ4={np.mean(res['tq4']):.1f}dB  "
              f"LD2 p1={np.mean(res['ld2_p1']):.1f}dB p2={np.mean(res['ld2_p2']):.1f}dB  "
              f"alpha1={np.mean(alpha1s):.3f}±{np.std(alpha1s):.3f} alpha2={np.mean(alpha2s):.3f}±{np.std(alpha2s):.3f}")
