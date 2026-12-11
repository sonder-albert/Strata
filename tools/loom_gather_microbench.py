#!/usr/bin/env python3
"""loom headattn top-N entity-gather microbenchmark harness (M1 Max / MLX, batch-1 decode focus).

Measures the deployment tax of sparse entity attention for Inkling-2-Mini's loom headattn:
each query-head scans an entity registry (E entities, each a head-dim vector slice) and then
gathers entity values weighted by attention. Three shapes:

  (a) dense  : score all E keys, softmax over E, weighted sum over all E values. baseline.
  (b) sparse : score all E keys (scan is unavoidable), hard top-K via argpartition,
               discontiguous gather of the K key/value rows, softmax over K, weighted sum.
               This is the realistic implementation path (selection + gather).
  (c) floor  : lower bound of (b): scan still dense over E, but the top-K keys/values are
               assumed ALREADY CONTIGUOUS (no argpartition, no gather). Models the best case
               of a registry-layout-aware kernel or a compaction pass.

Reading for the "is sparse free" adjudication:
  if sparse median >= dense median, sparsity is a net deployment tax at batch-1 decode on
  this hardware, and any win must come from elsewhere (e.g. bandwidth of the value fetch is
  not the bottleneck at these sizes).

FULL RUN (do NOT run while the GPU is busy with evals; median of >=200 timed iters per cell):
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/loom_gather_microbench.py --run-full \
      --out ~/dageno-modelbench/strata-fork/tools/bench/loom_gather_microbench.json
  quick smoke variant:  --run-full --iters 50 --entities 864 --tq 1
  prefill-shape contrast is included by default via --tq 1,32,128

SAFE quick modes (GPU cost in milliseconds, fine even with evals running):
  --selftest   correctness only, tiny sizes, numpy float64 reference cross-check
  --dry-run    validate CLI + one eval per shape at decode sizes, no timing statistics
"""
import argparse
import json
import sys
import time

import mlx.core as mx
import numpy as np


# Layout: heads x query-tokens folded into batch rows.
#   Q: [R, D] with R = heads*Tq,  Kreg/Vreg: [E, D]  (shared registry),  scores: [R, E]

def shape_dense(q, kreg, vreg, scale):
    """(a) dense: full scan + full softmax + full weighted sum."""
    s = (q @ kreg.T) * scale                     # [R, E]
    p = mx.softmax(s, axis=-1)
    return p @ vreg                              # [R, D]


def shape_sparse(q, kreg, vreg, scale, k):
    """(b) sparse: dense scan, argpartition top-K, discontiguous gather, small softmax+reduce."""
    E = kreg.shape[0]
    D = q.shape[1]
    R = q.shape[0]
    s = (q @ kreg.T) * scale                     # [R, E]   scan is unavoidable
    part = mx.argpartition(s, kth=E - k, axis=-1)          # [R, E] uint32
    idx = part[:, E - k:]                                  # [R, K] unordered top-K entity ids
    flat = idx.reshape(-1)                                 # [R*K]  registry shared across rows
    gk = kreg[flat]                                        # [R*K, D] discontiguous gather
    gv = vreg[flat]                                        # [R*K, D]
    st = mx.take_along_axis(s, idx, axis=-1)               # [R, K] selected scores
    p = mx.softmax(st, axis=-1)                            # [R, K]
    out = (p.reshape(R, k, 1) * gv.reshape(R, k, D)).sum(axis=1)   # [R, D]
    return out


def shape_floor(q, kreg, vreg, scale, k, vcontig):
    """(c) lower bound: dense scan + contiguous small attention; no selection/gather ops.
    vcontig is a pre-materialized [R, K, D] contiguous tile."""
    s = (q @ kreg.T) * scale                     # [R, E] scan still dense
    st = s[:, :k]                                # [R, K] contiguous slice = zero-cost 'selection'
    p = mx.softmax(st, axis=-1)
    R, K, D = vcontig.shape
    out = (p.reshape(R, K, 1) * vcontig).sum(axis=1)
    return out


def time_op(fn, iters, warmup):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        r = fn()
        mx.eval(r)
        ts.append((time.perf_counter() - t0) * 1e6)   # microseconds
    ts.sort()
    n = len(ts)
    return {"median_us": round(ts[n // 2], 3), "p10_us": round(ts[n // 10], 3),
            "p90_us": round(ts[n * 9 // 10], 3), "min_us": round(ts[0], 3), "iters": iters}


def run_cell(H, D, E, Tq, k, iters, warmup, dtype):
    R = H * Tq
    scale = 1.0 / np.sqrt(D)
    rng = np.random.RandomState(0)
    q = mx.array((rng.randn(R, D) * 0.1).astype(np.float32)).astype(dtype)
    kreg = mx.array((rng.randn(E, D) * 0.1).astype(np.float32)).astype(dtype)
    vreg = mx.array((rng.randn(E, D) * 0.1).astype(np.float32)).astype(dtype)
    vcontig = mx.array((rng.randn(R, k, D) * 0.1).astype(np.float32)).astype(dtype)
    mx.eval(q, kreg, vreg, vcontig)
    res = {
        "dense": time_op(lambda: shape_dense(q, kreg, vreg, scale), iters, warmup),
        "sparse": time_op(lambda: shape_sparse(q, kreg, vreg, scale, k), iters, warmup),
        "floor": time_op(lambda: shape_floor(q, kreg, vreg, scale, k, vcontig), iters, warmup),
    }
    d, sp, fl = res["dense"]["median_us"], res["sparse"]["median_us"], res["floor"]["median_us"]
    res["verdict"] = {
        "sparse_minus_dense_us": round(sp - d, 3),
        "floor_minus_dense_us": round(fl - d, 3),
        "sparse_overhead_vs_floor_us": round(sp - fl, 3),
    }
    return res


# Correctness: sparse output must match the dense computation masked to the same top-K subset.

def numpy_dense_masked(q, kreg, vreg, scale, k):
    """float64 reference: dense scores, keep top-K per row, softmax over top-K, weighted sum."""
    s = (q @ kreg.T) * scale
    idx = np.argsort(-s, axis=-1)[:, :k]
    out = np.zeros((q.shape[0], q.shape[1]))
    for r in range(q.shape[0]):
        sel = s[r, idx[r]]
        e = np.exp(sel - sel.max())
        p = e / e.sum()
        out[r] = (p[:, None] * vreg[idx[r]]).sum(0)
    return out, idx


def selftest():
    H, D, E, Tq, k = 4, 32, 100, 2, 16
    R = H * Tq
    scale = 1.0 / np.sqrt(D)
    rng = np.random.RandomState(1)
    qn = (rng.randn(R, D) * 0.5).astype(np.float32)
    kn = (rng.randn(E, D) * 0.5).astype(np.float32)
    vn = (rng.randn(E, D) * 0.5).astype(np.float32)
    out = shape_sparse(mx.array(qn), mx.array(kn), mx.array(vn), scale, k)
    mx.eval(out)
    out_np = np.array(out, dtype=np.float64)
    ref, ref_idx = numpy_dense_masked(qn.astype(np.float64), kn.astype(np.float64),
                                      vn.astype(np.float64), scale, k)
    max_abs = float(np.abs(out_np - ref).max())
    ref_scale = float(np.abs(ref).max())
    val_ok = max_abs < 1e-4 * max(1.0, ref_scale)
    # selection indices must match the reference top-K as sets
    s = (mx.array(qn) @ mx.array(kn).T) * scale
    part = mx.argpartition(s, kth=E - k, axis=-1)
    mlx_idx = np.array(part[:, E - k:])
    idx_ok = all(set(mlx_idx[r].tolist()) == set(ref_idx[r].tolist()) for r in range(R))
    status = "PASS" if (val_ok and idx_ok) else "FAIL"
    print(f"selftest: top-{k} sparse vs dense-masked float64 reference")
    print(f"  max|diff| = {max_abs:.3e}  (tol 1e-4 x refmax {ref_scale:.3f})  -> {'OK' if val_ok else 'MISMATCH'}")
    print(f"  selected-index sets identical across {R} rows -> {'OK' if idx_ok else 'MISMATCH'}")
    print(f"  result: {status}")
    return 0 if status == "PASS" else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="correctness selftest (tiny, ms-scale)")
    ap.add_argument("--dry-run", action="store_true", help="one eval per shape, validates pipeline, no stats")
    ap.add_argument("--run-full", action="store_true", help="full timing benchmark (GPU-heavy, queue it)")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--entities", type=str, default="216,432,864")
    ap.add_argument("--tq", type=str, default="1,32,128", help="query-token counts (1=decode)")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    dtype = getattr(mx, args.dtype)
    entities = [int(x) for x in args.entities.split(",")]
    tqs = [int(x) for x in args.tq.split(",")]

    if args.dry_run:
        R = args.heads
        E = entities[-1]
        D = args.head_dim
        scale = 1.0 / np.sqrt(D)
        rng = np.random.RandomState(0)
        q = mx.array(rng.randn(R, D).astype(np.float32)).astype(dtype)
        kreg = mx.array(rng.randn(E, D).astype(np.float32)).astype(dtype)
        vreg = mx.array(rng.randn(E, D).astype(np.float32)).astype(dtype)
        vc = mx.array(rng.randn(R, args.topk, D).astype(np.float32)).astype(dtype)
        a = shape_dense(q, kreg, vreg, scale)
        b = shape_sparse(q, kreg, vreg, scale, args.topk)
        c = shape_floor(q, kreg, vreg, scale, args.topk, vc)
        mx.eval(a, b, c)
        print(f"dry-run OK: dense{list(a.shape)} sparse{list(b.shape)} floor{list(c.shape)} "
              f"(heads={args.heads} D={D} E={E} topk={args.topk} dtype={args.dtype})")
        sys.exit(0)

    if not args.run_full:
        ap.print_help()
        print("\nerror: choose --selftest, --dry-run, or --run-full", file=sys.stderr)
        sys.exit(2)

    report = {"config": {"heads": args.heads, "head_dim": args.head_dim, "topk": args.topk,
                         "dtype": args.dtype, "iters": args.iters, "warmup": args.warmup,
                         "timing": "median of per-call mx.eval wall time, microseconds, batch=1"},
              "cells": {}}
    for Tq in tqs:
        for E in entities:
            key = f"Tq{Tq}_E{E}"
            print(f"running {key} ...", flush=True)
            cell = run_cell(args.heads, args.head_dim, E, Tq, args.topk,
                            args.iters, args.warmup, dtype)
            report["cells"][key] = cell
            v = cell["verdict"]
            print(f"  dense {cell['dense']['median_us']:.1f}us "
                  f"sparse {cell['sparse']['median_us']:.1f}us "
                  f"floor {cell['floor']['median_us']:.1f}us "
                  f"| sparse-dense {v['sparse_minus_dense_us']:+.1f}us "
                  f"overhead-vs-floor {v['sparse_overhead_vs_floor_us']:+.1f}us", flush=True)
    txt = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt)
        print(f"wrote {args.out}")
    print(txt)


if __name__ == "__main__":
    main()
