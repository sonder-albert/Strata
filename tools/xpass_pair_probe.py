#!/usr/bin/env python3
"""Correctly-paired cross-pass KV cosine probe for Inkling-2-Mini (3-pass, core 6-17).

Fixes the wave-12 probe bug: strata's INK_KV_DUMP 'visits' field is the VISIT INDEX
in the 48-visit schedule. Squidling layers: full-attention at layers 5,11,17,23.
Loop core = layers 6-17, 3 passes. Correct same-layer pairs:
  L11: visits 17 (p0), 29 (p1), 41 (p2)   <- Squidling's LoopDelta-TQ anchor target
  SWA L6 (control): visits 6 (p0), 18 (p1), 30 (p2)
"""
import sys, os, json
import numpy as np

def load(d):
    man = json.load(open(os.path.join(d, 'manifest.json')))
    out = {}
    for v in man['visits']:
        rec = dict(v)
        for kv in ('k', 'v'):
            p = os.path.join(d, 'kv_v%02d_%s.bin' % (v['visit'], kv))
            if os.path.exists(p):
                n = man['npos'] * man['n_kv'] * man['head_dim']
                arr = np.fromfile(p, dtype=np.uint16)[:n].view(np.float16)
                rec[kv] = arr.reshape(man['npos'], man['n_kv'], man['head_dim']).astype(np.float32)
        out[v['visit']] = rec
    return man, out

def cos_pair(a, b):
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    eps = 1e-8
    na = a / (np.linalg.norm(a, axis=-1, keepdims=True) + eps)
    nb = b / (np.linalg.norm(b, axis=-1, keepdims=True) + eps)
    return (na * nb).sum(-1)  # [pos, head]

def alpha_resid(a, b):
    # least-squares scalar alpha per (pos,head): b ~ alpha * a ; residual variance ratio
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    dot = (a * b).sum(-1); na = (a * a).sum(-1); nb = (b * b).sum(-1)
    al = dot / (na + 1e-12)
    res = np.maximum(nb - al * dot, 0) / (nb + 1e-12)
    return al, res

d = sys.argv[1] if len(sys.argv) > 1 else '/tmp/kvdump_xpass'
man, data = load(d)
print('visits in dump:', sorted(data.keys()))
pairs = [
    ('L11-full p0->p1', 17, 29), ('L11-full p1->p2', 29, 41), ('L11-full p0->p2', 17, 41),
    ('L6-swa  p0->p1', 6, 18),  ('L6-swa  p1->p2', 18, 30),
    # invalid control: different layers same pass should be ~0 if probe is sane
    ('CTRL L11p0 vs L6p0 (diff layer)', 17, 6),
]
report = []
for label, va, vb in pairs:
    if va not in data or vb not in data or 'k' not in data[va] or 'k' not in data[vb]:
        print(f'{label}: MISSING DATA'); continue
    row = {'label': label, 'pair': [va, vb]}
    for kv in ('k', 'v'):
        c = cos_pair(data[va][kv], data[vb][kv])
        al, res = alpha_resid(data[va][kv], data[vb][kv])
        row[kv] = {
            'cos_mean': float(c.mean()), 'cos_std': float(c.std()),
            'cos_pos_early': float(c[:len(c)//4].mean()), 'cos_pos_late': float(c[3*len(c)//4:].mean()),
            'cos_head_min': float(c.mean(0).min()), 'cos_head_max': float(c.mean(0).max()),
            'alpha_mean': float(al.mean()), 'resid_var_ratio_mean': float(res.mean()),
            'gain_db': float(-10 * np.log10(max(res.mean(), 1e-12))),
        }
    report.append(row)
    k, v = row['k'], row['v']
    print(f"{label}: K cos={k['cos_mean']:+.4f} (heads {k['cos_head_min']:+.3f}..{k['cos_head_max']:+.3f}) "
          f"alpha={k['alpha_mean']:+.3f} resid={k['resid_var_ratio_mean']:.4f} gain={k['gain_db']:+.2f}dB | "
          f"V cos={v['cos_mean']:+.4f} gain={v['gain_db']:+.2f}dB")
json.dump(report, open('/tmp/xpass_probe_report.json', 'w'), indent=1)
print('report: /tmp/xpass_probe_report.json')
