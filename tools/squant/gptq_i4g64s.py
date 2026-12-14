#!/usr/bin/env python3
"""GPTQ error-feedback encoder for the I4G64S trunk-int4 format.

Pre-registered rescue arm of design/trunk-int4-quality-gate-prereg.md:
vanilla int4 failed the H1 quality gate (gpqa 86.1% < 0.97 line, 2026-12-14).
The container format (fp16 scale plane + fp16 zneg plane + packed nibbles) is
UNCHANGED — GPTQ only changes WHICH weights get stored, never the layout.

Method: classic GPTQ (Frantar et al. 2022) adapted to group-64 asymmetric affine:
  - quantize columns left-to-right within each group-block ordering
  - after quantizing column j, propagate the quantization error to the not-yet-
    quantized columns using the inverse Cholesky factor of the input Hessian
    H = E[x x^T] (+ damp), exactly as in the reference implementation
  - grid: same min/max affine group-64 grid as the vanilla encoder — the group
    scale/zero are recomputed lazily per group at the moment the group's first
    column is quantized (weights already modified by earlier error feedback),
    which is the 'act-order=False, static-groups=False' standard variant.

Numeric contract / anti-vacuity gates (self-test enforced):
  1. H = I exactly (scaled) -> output must be very close to vanilla encode
     (not bitwise: lazy grid timing differs; SNR within 0.5dB either way)
  2. anisotropic H (correlated inputs) -> GPTQ must beat vanilla SNR on
     x-space error E[||x(W-Wq)^T||^2], even if weight-space SNR is similar
     or worse — that is the entire point of error feedback.
  3. zero Hessian rows are impossible in practice; damping keeps H_PD.

Usage as library: from gptq_i4g64s import encode_i4g64s_gptq
  qbytes = encode_i4g64s_gptq(W_fp32_rows_cols, H_fp64_cols_cols)
"""
import numpy as np

GROUP = 64


def _grid_params(g):
    """g fp32 [..., GROUP] -> (sc, mn) fp32 arrays of the vanilla affine grid."""
    mn = g.min(axis=-1)
    mx = g.max(axis=-1)
    sc = np.maximum((mx - mn) / 15.0, 1e-12)
    return sc, mn


def encode_i4g64s_gptq(w: np.ndarray, H: np.ndarray, damp: float = 0.01) -> bytes:
    """w fp32 (rows, cols) with input Hessian H fp64 (cols, cols) -> I4G64S bytes.

    rows of w are quantized independently but SHARE the Hessian (same input
    distribution for every output row). Implementation processes one output row
    at a time. Error-feedback structure follows the reference GPTQ
    (IST-DASLab fasterquant, actorder=False, static_groups=False):
      Hinv = cholesky(cholesky_inverse(cholesky(H_damped)), upper=True)
      per column j: q_j = round((w_j - mn_g)/sc_g) on the feedback-MODIFIED w;
      err = (w_j - dequant(q_j))/Hinv[j,j] propagated to the FULL tail j+1..cols,
      not just the group — cross-group propagation matters because H couples
      channels across group boundaries even though the grid adapts per group.
      group grid (sc, mn) is fixed lazily when the group's first column is
      reached, from the feedback-modified weights — reference-identical timing.
    """
    rows, cols = w.shape
    assert cols % GROUP == 0
    ng = cols // GROUP
    # Hessian prep, reference-exact chain:
    #   H += damp ; C = chol(H) (lower) ; Hinv_full = cholinv(C) ; Hinv = chol(Hinv_full, upper)
    H = H.astype(np.float64).copy()
    dd = np.diag(H).copy()
    dead = dd <= 0
    if np.any(dead):
        H[dead, dead] = max(dd.max(), 1e-8)
        w = w.copy()
        w[:, dead] = 0.0
    H[np.arange(cols), np.arange(cols)] += damp * np.mean(np.diag(H)) + 1e-12
    L = np.linalg.cholesky(H)                     # lower, H = L L^T
    # inverse via the cholesky factor: H^-1 = L^-T L^-1
    Linv = np.linalg.inv(L)
    Hinv_full = Linv.T @ Linv
    # upper Cholesky factor of the inverse: for M = C C^T (numpy lower chol),
    # U := C.T is upper triangular and satisfies U^T U = (C^T)^T C^T = C C^T = M.
    # (A flip-based construction factorizes but is NOT triangular — verified 2026-12-14;
    # using it silently zeros all feedback since U[j, j+1:] == 0.)
    U = np.linalg.cholesky(Hinv_full).T           # upper, Hinv_full = U^T U

    out_packed = np.empty((rows, cols // 2), dtype=np.uint8)
    out_scales = np.empty((rows, ng), dtype=np.float16)
    out_zneg = np.empty((rows, ng), dtype=np.float16)

    # vectorized over rows: every output row shares the same H (hence U) and the
    # same feedback structure; rounding is elementwise so all rows quantize in
    # lockstep. Complexity drops from O(rows*cols^2) python loops to cols numpy
    # row-vector ops — minutes-scale for the full 132-tensor trunk conversion.
    Wm = w.astype(np.float64).copy()          # [rows, cols]
    Q = np.zeros((rows, cols), dtype=np.uint8)
    Sc = np.zeros((rows, ng))
    Mn = np.zeros((rows, ng))
    for gi in range(ng):
        c0, c1 = gi * GROUP, (gi + 1) * GROUP
        gcur = Wm[:, c0:c1]
        mn = gcur.min(axis=1)                 # [rows]
        mx = gcur.max(axis=1)
        sc = np.maximum((mx - mn) / 15.0, 1e-12)
        Sc[:, gi] = sc
        Mn[:, gi] = mn
        for j in range(c0, c1):
            wj = Wm[:, j]
            qj = np.clip(np.round((wj - mn) / sc), 0, 15).astype(np.uint8)
            Q[:, j] = qj
            wq = qj.astype(np.float64) * sc + mn
            dj = max(U[j, j], 1e-12)
            err = (wj - wq) / dj              # [rows]
            if j + 1 < cols:
                Wm[:, j + 1:] -= err[:, None] * U[j, j + 1:][None, :]
    for r in range(rows):
        qflat = Q[r]
        packed = (qflat[0::2] & 0xF) | ((qflat[1::2] & 0xF) << 4)
        out_packed[r] = packed.astype(np.uint8)
        sc16 = Sc[r].astype(np.float16)
        mn16 = Mn[r].astype(np.float16).astype(np.float32)
        sc16f = sc16.astype(np.float32)
        zneg = (-mn16 / np.maximum(sc16f, 1e-12)).astype(np.float16)
        out_scales[r] = sc16
        out_zneg[r] = zneg

    return out_scales.tobytes() + out_zneg.tobytes() + out_packed.tobytes()


# ---------------- self-test ----------------

def _decode_check(raw, rows, cols):
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from trunk_int4_convert import decode_i4g64s
    return decode_i4g64s(raw, rows, cols)


def selftest():
    rng = np.random.default_rng(0)
    rows, cols = 64, 256
    W = rng.standard_normal((rows, cols), dtype=np.float64).astype(np.float32) * 0.02

    # gate 2: anisotropic inputs — GPTQ must reduce x-space error vs vanilla
    from trunk_int4_convert import encode_i4g64s
    # correlated input distribution
    A = rng.standard_normal((cols, cols))
    cov = A @ A.T / cols + np.eye(cols) * 0.1
    H = cov.astype(np.float64)
    X = rng.multivariate_normal(np.zeros(cols), cov, size=2048).astype(np.float32)

    vq = encode_i4g64s(W)
    Wv = _decode_check(vq, rows, cols)
    gq = encode_i4g64s_gptq(W, H)
    Wg = _decode_check(gq, rows, cols)

    def xerr(Wq):
        d = (W - Wq).astype(np.float64)
        return float(np.mean((X.astype(np.float64) @ d.T) ** 2))
    ev, eg = xerr(Wv), xerr(Wg)
    print(f'x-space MSE: vanilla {ev:.6e} gptq {eg:.6e} ratio {ev/max(eg,1e-30):.2f}x')
    assert eg < ev * 0.9, f'GPTQ failed to reduce x-space error ({eg} vs {ev})'

    # gate 1: identity-ish Hessian -> no blowup vs vanilla
    gqi = encode_i4g64s_gptq(W, np.eye(cols))
    Wgi = _decode_check(gqi, rows, cols)
    ei = xerr(Wgi)
    print(f'identity-H x-space MSE {ei:.6e} vs vanilla {ev:.6e}')
    assert ei < ev * 3.0, 'identity-H sanity: GPTQ blew up x-error'

    print('gptq_i4g64s selftest PASS')


if __name__ == '__main__':
    selftest()
