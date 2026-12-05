#!/usr/bin/env python3
"""K-only vs V-only ablation: which component drives the attention output error?"""
import os, json
import numpy as np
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
d0, d1, d2 = load_visit(17), load_visit(29), load_visit(41)
npos, nh, dim = d0['k'].shape

def attn_out(q, K, V):
    s = K @ q / np.sqrt(dim); s = s - s.max()
    w = np.exp(s); w /= w.sum()
    return w @ V

exact = {}
for pass_idx, dd in enumerate((d0,d1,d2)):
    exact[pass_idx] = {}
    for h in range(nh):
        exact[pass_idx][h] = (np.stack([rotate(dd['k'][pos,h]) for pos in range(npos)]),
                              np.stack([rotate(dd['v'][pos,h]) for pos in range(npos)]))

def compress_rows(rows0, rows1, rows2):
    a0, _ = tq4_roundtrip(rows0)
    e1, _, _ = ld2_roundtrip(rows1, a0)
    e2, _, _ = ld2_roundtrip(rows2, a0)
    return a0, e1, e2

for mode, lbl in [('k-only','K-LD2 compressed, V exact'), ('v-only','K exact, V-LD2 compressed')]:
    rel = []
    for h in range(nh):
        for pass_idx in (0,1,2):
            Kc = np.zeros((npos,dim)); Vc = np.zeros((npos,dim))
            for pos in range(npos):
                kc = compress_rows(exact[0][h][0][pos], exact[1][h][0][pos], exact[2][h][0][pos])
                vc = compress_rows(exact[0][h][1][pos], exact[1][h][1][pos], exact[2][h][1][pos])
                Kc[pos] = kc[pass_idx] if mode in ('k-only','both') else exact[pass_idx][h][0][pos]
                Vc[pos] = vc[pass_idx] if mode in ('v-only','both') else exact[pass_idx][h][1][pos]
            Ke, Ve = exact[pass_idx][h]
            for qi in (75, 99):
                q = Ke[qi]; T = qi+1
                oe = attn_out(q, Ke[:T], Ve[:T])
                oc = attn_out(q, Kc[:T], Vc[:T])
                err=((oe-oc)**2).sum(); sig=(oe**2).sum()
                rel.append(np.sqrt(err/max(sig,1e-30)))
    print(f"{lbl:<38} mean={np.mean(rel)*100:.2f}% max={np.max(rel)*100:.2f}%")
