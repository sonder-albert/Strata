#!/usr/bin/env python3
"""Delta extraction + GRPO interference analysis. fp32, one tensor at a time."""
import struct, json, time, re
import numpy as np

BASE = '/Users/sonder/dageno-modelbench'
pU = BASE + '/hf-unbound/model-00001-of-00001.safetensors'
pN = BASE + '/hf-noloop/model-00001-of-00001.safetensors'
pR = BASE + '/tinker-run5/merged_run5_noloop/model-00001-of-00001.safetensors'
scan = json.load(open(BASE + '/research/diff-extract/byte_scan.json'))['tensors']

def hdr(path):
    with open(path,'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return 8+n, json.loads(f.read(n))

data_start, h = hdr(pN)
fU = open(pU,'rb'); fN = open(pN,'rb'); fR = open(pR,'rb')

def load(fp, key):
    b,e = h[key]['data_offsets']
    fp.seek(data_start + b)
    raw = fp.read(e - b)
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32).reshape(h[key]['shape'])

def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (r.astype(np.uint32) << 16).view(np.float32)

def fam(k):
    m = re.search(r'layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud|wr_du|gate_attn|attn_sink_proj)', k)
    if m: return int(m.group(1)), m.group(2)
    return -1, k

attn_keys = sorted(k for k in scan if '.attn.' in k and ('diff_UN' in scan[k]))
# analyze: all attention tensors in 7 families (192 union rows)
targets = sorted(k for k in scan if re.search(r'layers\.\d+\.attn\.(wq_du|wk_dv|wv_dv|wo_ud|wr_du|gate_attn|attn_sink_proj)\.weight', k))
print(f'analyzing {len(targets)} attention tensors')

rows = []
deltas = {}
t0=time.time()
for i,k in enumerate(targets):
    WU = load(fU, k); WN = load(fN, k); WR = load(fR, k)
    E = WN - WU      # noloop v1 edit (zero for wr_du/attn_sink)
    G = WR - WN      # GRPO delta on top of noloop
    resid = WR - WU  # net displacement of run5 vs original unbound
    nW=float(np.linalg.norm(WU)); nE=float(np.linalg.norm(E)); nG=float(np.linalg.norm(G)); nR=float(np.linalg.norm(resid))
    cos_EG = float((E*G).sum()/(nE*nG)) if nE>1e-12 and nG>1e-12 else 0.0
    proj = float((E*G).sum()/(nE*nE)) if nE>1e-12 else 0.0
    ret  = float((resid*E).sum()/(nE*nE)) if nE>1e-12 else float('nan')
    # cancellation fraction: how much of E did G undo (projection), clipping explanation in report
    L,f = fam(k)
    rows.append(dict(tensor=k, layer=L, family=f,
        diff_UN=bool(scan[k]['diff_UN']), diff_NR=bool(scan[k]['diff_NR']),
        nW=nW, nE=nE, nG=nG, nresid=nR, relE=nE/nW, relG=nG/nW,
        cos_EG=cos_EG, proj_G_on_E=proj, retention=ret))
    if scan[k]['diff_UN']:
        # exactness: can WU + bf16(E) reproduce WN bitwise after bf16 rounding?
        rec = bf16(bf16(WU) + bf16(E))  # emulate merge arithmetic (W fp32 but bf16 values already)
        # actually WU/WN are bf16-representable already; emulate bf16 addition result
        same_frac = float((bf16(WU.astype(np.float32)+E.astype(np.float32)) == WN).mean())
        rows[-1]['bf16_delta_roundtrip_frac'] = same_frac
        deltas[k] = E.astype(np.float32)
    del WU,WN,WR,E,G,resid
    if (i+1)%24==0: print(f'[{time.time()-t0:.0f}s] {i+1}/{len(targets)}', flush=True)

json.dump(rows, open(BASE+'/research/diff-extract/interference_rows.json','w'), indent=1)

# save edit deltas (the portable artifact) fp32 compressed
np.savez_compressed(BASE+'/research/diff-extract/edit_deltas_fp32.npz', **deltas)
import os
sz = os.path.getsize(BASE+'/research/diff-extract/edit_deltas_fp32.npz')/1e9
print(f'wrote edit_deltas_fp32.npz: {len(deltas)} tensors, {sz:.2f} GB')

# also save GRPO deltas on the 120 edited tensors (for potential re-application analysis)
gdeltas = {}
for k in [kk for kk in targets if scan[kk]['diff_UN']]:
    WN = load(fN,k); WR = load(fR,k)
    gdeltas[k] = (WR-WN).astype(np.float32)
    del WN,WR
np.savez_compressed(BASE+'/research/diff-extract/grpo_deltas_on_edit_fp32.npz', **gdeltas)
sz2 = os.path.getsize(BASE+'/research/diff-extract/grpo_deltas_on_edit_fp32.npz')/1e9
print(f'wrote grpo_deltas_on_edit_fp32.npz: {len(gdeltas)} tensors, {sz2:.2f} GB')

# family x layer summary
print('\nlayer,family,relE,relG,cos(E,G),retention')
for r in rows[:0]: pass
from collections import defaultdict
aggf = defaultdict(list)
for r in rows: aggf[r['family']].append(r)
print('\n=== per-family means (n=24 layers each) ===')
print(f"{'family':16s} {'relE':>9s} {'relG':>9s} {'cos(E,G)':>9s} {'reten':>7s} {'nE>0':>5s}")
for f in ['wq_du','wk_dv','wv_dv','wo_ud','gate_attn','wr_du','attn_sink_proj']:
    rs = aggf.get(f,[])
    if not rs: continue
    reten = [r['retention'] for r in rs if r['retention']==r['retention']]
    print(f"{f:16s} {np.mean([r['relE'] for r in rs]):9.5f} {np.mean([r['relG'] for r in rs]):9.5f} {np.mean([r['cos_EG'] for r in rs]):+9.3f} {np.mean(reten) if reten else float('nan'):7.3f} {sum(1 for r in rs if r['nE']>1e-12):5d}")
