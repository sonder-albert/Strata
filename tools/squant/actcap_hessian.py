#!/usr/bin/env python3
"""INK_ACTCAP binary -> per-tensor Hessian accumulator (GPTQ calibration input).

Reads the engine-side ACTC stream (ink_metal_runner.h INK_ACTCAP, format v1):
  per step: hdr[8] int32 ('ACTC', ver, pos, tok, n_visits, visit_stride, 0, 0)
  then n_visits * visit_stride fp32 rows; visit_stride = 3 * D (slots q/k/v).
  meta sidecar json maps visit -> (pass, phys_layer, is_swa).

Slot convention (engine writeup): slot0 = q input (wq/wr/sink/gate_attn),
slot1 = k input (wk, k_sconv), slot2 = v input (wv, v_sconv). SWA !has_msgs
layers duplicate slot0 into slots 1/2 — dedup by is_swa flag in meta.

Output: npz keyed by tensor-class Hessian:
  Hq[phys_layer] = sum x x^T over slot0 rows  (for wq_du/wr_du/gate_attn/attn_sink_proj)
  Hk[phys_layer] = slot1 rows                 (for wk_dv)
  Hv[phys_layer] = slot2 rows                 (for wv_dv)
each [D, D] fp64, plus row counts. Hessians are accumulated per physical layer
(pass dimension collapsed: GPTQ calibrates the weight's input distribution,
and the same weight serves all passes — the union distribution is the correct one).

Usage: python actcap_hessian.py ACTCAP_BIN --out hessians.npz [--max-steps N]
"""
import argparse, json, sys
import numpy as np


def iter_steps(path, meta):
    n_visits_meta = len(meta['visits'])
    D = meta['dims']['D']
    stride = meta['dims']['visit_stride']
    assert stride == 3 * D
    rec_floats = n_visits_meta * stride
    rec_bytes = rec_floats * 4
    with open(path, 'rb') as f:
        while True:
            hdr = np.fromfile(f, dtype=np.int32, count=8)
            if hdr.shape[0] < 8:
                return
            magic, ver, pos, tok, nv, vs = hdr[:6]
            assert magic == 0x41435443, f'bad magic {hex(magic)} — stream misaligned'
            body = np.fromfile(f, dtype=np.float32, count=nv * vs)
            if body.shape[0] < nv * vs:
                return
            yield pos, tok, body.reshape(nv, 3, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('actcap')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-steps', type=int, default=0)
    args = ap.parse_args()

    meta = json.load(open(args.actcap + '.meta.json'))
    visits = meta['visits']
    D = meta['dims']['D']

    Hq, Hk, Hv = {}, {}, {}
    nq, nk, nv_ = {}, {}, {}
    nsteps = 0
    for pos, tok, rows in iter_steps(args.actcap, meta):
        nsteps += 1
        if args.max_steps and nsteps > args.max_steps:
            break
        for vinfo in visits:
            v = vinfo['visit']
            ip = vinfo['phys_layer']
            x = rows[v].astype(np.float64)  # [3, D]
            swa = vinfo['is_swa']
            for slot, H, nn in ((0, Hq, nq), (1, Hk, nk), (2, Hv, nv_)):
                if swa and slot > 0:
                    continue  # duplicates of slot0, documented in meta
                r = x[slot]
                if not np.any(r):
                    continue  # visit not executed this step
                key = ip
                if key not in H:
                    H[key] = np.zeros((D, D), dtype=np.float64)
                    nn[key] = 0
                H[key] += np.outer(r, r)
                nn[key] += 1
        if nsteps % 200 == 0:
            print(f'{nsteps} steps accumulated', flush=True)

    out = {}
    for name, H, nn in (('Hq', Hq, nq), ('Hk', Hk, nk), ('Hv', Hv, nv_)):
        for ip, mat in H.items():
            out[f'{name}_layer{ip}'] = mat
            out[f'{name}_layer{ip}_rows'] = np.array([nn[ip]])
    np.savez(args.out, **out)
    print(f'saved {args.out}: {len(out)//2} hessians, {nsteps} steps', flush=True)


if __name__ == '__main__':
    main()
