#!/usr/bin/env python3
"""quant_hessian_acc.py — accumulate per-layer activation Hessians H = sum x x^T
from INK_HTAP collection bins (quant_hessian_collect.py output).

x = reconstructed approximate post-norm attention input: rmsnorm(b_cur row)
(row / sqrt(mean(row^2) + 1e-5)). The true layer input is attn_res_mix(b_cur,
blocks, queries) — not capturable post-hoc; approximation recorded in
nvfp4-trunk-quant-phase1-results.md. GPTQ error analysis with a diagonal-consistent
Hessian still captures per-column activation energy correctly, which dominates the
compensation benefit at these activation magnitudes.

Output: /tmp/quant_hessian_p{0,2}.npz with H[layer_idx] float32 [2304,2304] per
core layer (physical 6..17), keyed 'H6'..'H17', plus 'n6'.. sample counts.

Run after both collect rounds:
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/quant_hessian_acc.py [--merge]
  default: accumulate each pass bin separately; --merge: sum pass0+pass2 Hessians
  into quant_hessian_merged.npz (the insurance blend, phase-1 caveat #1).
"""
import argparse, json, os, struct, sys
import numpy as np

D = 2304
REC = 3 * 4 + D * 4
EPS = 1e-5


def load_bin(path):
    data = open(path, 'rb').read()
    n = len(data) // REC
    hdr = np.zeros((n, 3), dtype=np.int32)
    arr = np.zeros((n, D), dtype=np.float32)
    for i in range(n):
        hdr[i] = struct.unpack_from('iii', data, i * REC)
        arr[i] = np.frombuffer(data, dtype=np.float32, count=D, offset=i * REC + 12)
    return hdr, arr


def accumulate(bin_path, meta_path):
    meta = json.load(open(meta_path))
    slot2visit = {m['slot']: m['visit'] for m in meta['map']}
    hdr, arr = load_bin(bin_path)
    tags = hdr[:, 2]
    out = {}
    counts = {}
    for slot, visit in slot2visit.items():
        # core layer of this visit: pass0 6..17 -> layer 6..17; pass2 30..41 -> layer + (visit-30)+6
        if 6 <= visit <= 17:
            layer = visit
        elif 30 <= visit <= 41:
            layer = visit - 30 + 6
        elif 18 <= visit <= 29:
            layer = visit - 18 + 6
        else:
            continue
        sel = tags == slot
        X = arr[sel].astype(np.float64)
        # rms-norm reconstruction per row
        ms = (X ** 2).mean(axis=1, keepdims=True)
        Xn = X / np.sqrt(ms + EPS)
        H = Xn.T @ Xn
        key = 'H%d' % layer
        if key in out:
            out[key] += H
            counts[key] += int(sel.sum())
        else:
            out[key] = H
            counts[key] = int(sel.sum())
        print('visit %d layer %d: %d rows accumulated' % (visit, layer, sel.sum()), flush=True)
    return out, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--merge', action='store_true')
    args = ap.parse_args()
    if not args.merge:
        for pi in (0, 2):
            bp = '/tmp/quant_hessian_p%d.bin' % pi
            mp = bp + '.sweepmeta.json'
            if not os.path.exists(bp):
                print('skip pass%d (no bin)' % pi)
                continue
            H, cnt = accumulate(bp, mp)
            save = {k: v.astype(np.float32) for k, v in H.items()}
            save.update({('n' + k[1:]): np.int64(v) for k, v in cnt.items()})
            np.savez('/tmp/quant_hessian_p%d.npz' % pi, **save)
            print('saved /tmp/quant_hessian_p%d.npz' % pi)
    else:
        merged = {}
        mcnt = {}
        for pi in (0, 2):
            z = np.load('/tmp/quant_hessian_p%d.npz' % pi)
            for k in z.files:
                if k.startswith('H'):
                    merged[k] = merged.get(k, 0) + z[k].astype(np.float64)
                elif k.startswith('n'):
                    mcnt[k] = mcnt.get(k, 0) + int(z[k])
        save = {k: v.astype(np.float32) for k, v in merged.items()}
        save.update({k: np.int64(v) for k, v in mcnt.items()})
        np.savez('/tmp/quant_hessian_merged.npz', **save)
        print('saved /tmp/quant_hessian_merged.npz:', sorted(merged.keys()))


if __name__ == '__main__':
    main()
