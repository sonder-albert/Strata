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
    # Batched GEMM accumulation: per-row np.outer is memory-bandwidth suicide
    # (42MB temporary per row x ~283k rows, measured >30min cpu). Instead collect
    # rows per (phys_layer, slot) over a batch of steps, then one X^T X GEMM per
    # key per batch — level-3 BLAS, seconds-scale total.
    BATCH = 150  # steps per batch: 150*48*3*2304*4B = ~500MB fp32 slab
    batch_rows = {}   # (ip, slot) -> list of row arrays for this batch
    keymeta = {}      # (ip, slot) -> which dict
    slotmap = {0: (Hq, nq), 1: (Hk, nk), 2: (Hv, nv_)}

    def flush_batch():
        for (ip, slot), rows_list in batch_rows.items():
            if not rows_list:
                continue
            X = np.stack(rows_list).astype(np.float32)  # [n, D]
            H, nn = slotmap[slot]
            if ip not in H:
                H[ip] = np.zeros((D, D), dtype=np.float64)
                nn[ip] = 0
            H[ip] += (X.T @ X).astype(np.float64)
            nn[ip] += X.shape[0]
        batch_rows.clear()

    nsteps = 0
    nbatch = 0
    for pos, tok, rows in iter_steps(args.actcap, meta):
        nsteps += 1
        if args.max_steps and nsteps > args.max_steps:
            break
        nbatch += 1
        for vinfo in visits:
            v = vinfo['visit']
            ip = vinfo['phys_layer']
            swa = vinfo['is_swa']
            x = rows[v]
            for slot in (0, 1, 2):
                if swa and slot > 0:
                    continue  # duplicates of slot0, documented in meta
                r = x[slot]
                if not np.any(r):
                    continue  # visit not executed this step
                batch_rows.setdefault((ip, slot), []).append(r)
        if nbatch >= BATCH:
            flush_batch()
            nbatch = 0
            print(f'{nsteps} steps accumulated', flush=True)
    flush_batch()

    out = {}
    for name, H, nn in (('Hq', Hq, nq), ('Hk', Hk, nk), ('Hv', Hv, nv_)):
        for ip, mat in H.items():
            out[f'{name}_layer{ip}'] = mat
            out[f'{name}_layer{ip}_rows'] = np.array([nn[ip]])
    np.savez(args.out, **out)
    print(f'saved {args.out}: {len(out)//2} hessians, {nsteps} steps', flush=True)


if __name__ == '__main__':
    main()
