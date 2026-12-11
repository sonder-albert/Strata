#!/usr/bin/env python3
"""inkling_sf4_gptq_repack.py — activation-aware GPTQ (LDLQ) requantization of
Inkling-2-Mini trunk attention projections Q8_ROW -> SF4, arm A1 of
research/nvfp4-trunk-quant-preregistration.md §4.

vs the naive inkling_sf4_repack.py (arm A0, gsm8k strict -26pp):
  * per-column quantization order with GPTQ error feedback: quantizing input
    column j pushes its error into still-unquantized columns via the inverse
    Hessian, so later columns absorb the damage (the whole point of GPTQ).
  * Hessians H_l = sum x x^T come from quant_hessian_acc.py over the 200-prompt
    calibration mix (collect: quant_hessian_collect.py). Input-side matrices
    (wq_du/wk_dv/wv_dv/wr_du/gate_attn, all K=2304) share the layer Hessian.
  * wo_ud (K=3072, input = attention output) has NO captured Hessian: falls back
    to naive SF4 with a recorded caveat — it is 6.76MB of 24.28MB per layer,
    so worst case it contributes the same error as arm A0 for 28% of bytes.
  * SF4 grid encoding is byte-identical to the naive repack (same canonical
    body format); only the weight VALUES placed on the grid differ.

Usage:
  python3 inkling_sf4_gptq_repack.py --in sq10.strata --out sq10-sf4gptq.strata \
      --hessian /tmp/quant_hessian_merged.npz [--damp 0.01] [--layer 6] (smoke)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import time

import numpy as np
import zstandard as zstd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE / "squant"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "terminal" / "tools"))
from strata_format import MAGIC, PAGE_SIZE, StrataWriter, PROFILE_TIERED  # noqa: E402
from inkling_sf4_repack import (q8row_dequant, e4m3_pos_encode, e4m3_pos_decode,  # noqa: E402
                                E2M1_VALS, E2M1_BOUNDS)

Q8_ROW = "Q8_ROW"
# input-side attn projections whose input is the layer norm/mix output (K=2304):
INPUT_SIDE = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn")


def quant_group_gptq(Wg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Naive-style per-row SF4 quantization of a [N, 16] group, returning
    (nibs uint8 [N,16], scales uint8 [N], dequantized fp64 [N,16], outer).
    outer is per-tensor and handled by the caller; here we quantize with the
    caller-supplied scale factored OUT: values must already be w/outer."""
    raise NotImplementedError  # inlined below; kept for readability


def chol_upper_inverse(H: np.ndarray) -> np.ndarray:
    """Upper-triangular U with inv(H) = U^T U, for GPTQ compensation rows."""
    Hinv = np.linalg.inv(H)
    L = np.linalg.cholesky(Hinv)
    return L.T.copy()


def sf4_quant_tensor_gptq(W: np.ndarray, H: np.ndarray | None) -> tuple:
    """GPTQ-quantize W [N, K] (fp64, unscaled) onto the SF4 grid.

    H: damped input Hessian (X^T X / n) for this matrix's input columns, or None
    for naive per-block quantization (arm A0 semantics, used for wo_ud whose
    input distribution is not captured).

    Correctness notes (reference: GPTQ frantar et al. LDLQ form):
      * compensation err is in WEIGHT units (not grid units);
      * the inverse-Cholesky factor must be recomputed at every group boundary
        over the not-yet-quantized columns only — using one global factor across
        group boundaries gives wrong compensation directions for columns after
        the first group. K=2304, groups of 16 -> 144 small Cholesky per tensor,
        trivial cost next to the GEMMs.
      * within a group, later columns are quantized AFTER absorbing compensation,
        so group scales are established from pre-quantization block values and
        clamping handles any overflow (matches reference static-group behavior).
    Returns (codes, scales, outer, rms_err).
    """
    N, K = W.shape
    assert K % 16 == 0
    outer = float(np.abs(W).max() / 6.0)
    if outer <= 0.0:
        outer = 1.0
    Worig = W.copy()
    W = W / outer
    Wq = np.zeros_like(W)
    nibs = np.zeros((N, K), dtype=np.uint8)
    scs = np.zeros((N, K // 16), dtype=np.uint8)
    G = 16

    if H is not None:
        Hd = H.copy()
        # damping already applied by caller
        for b in range(K // G):
            j0 = b * G
            cols = K - j0
            Hsub = Hd[j0:, j0:]
            U = chol_upper_inverse(Hsub)
            # establish this block's scale from current (compensated) values
            blk = W[:, j0:j0 + G]
            am = np.abs(blk).max(axis=1)
            scs[:, b] = e4m3_pos_encode(am / 6.0)
            sc = e4m3_pos_decode(scs[:, b])
            inv = np.where(sc > 0, 1.0 / sc, 0.0)
            Werr = np.zeros((N, G))
            for jj in range(G):
                j = j0 + jj
                w = W[:, j].copy()
                qv = w * inv
                mag = np.searchsorted(E2M1_BOUNDS, np.abs(qv), side="right")
                nib = (mag & 7).astype(np.uint8) | np.where(qv < 0, 8, 0).astype(np.uint8)
                val = E2M1_VALS[nib & 7] * np.where((nib & 8) != 0, -1.0, 1.0)
                dq = val * sc
                nibs[:, j] = nib
                Wq[:, j] = dq
                err = w - dq
                Werr[:, jj] = err
                # compensate within the group using local factor rows
                if jj + 1 < G:
                    d = U[jj, jj + 1:G] / max(U[jj, jj], 1e-30)
                    W[:, j + 1:j0 + G] -= err[:, None] * d[None, :]
            # propagate the group's total error to all LATER columns using the
            # rows of the same factor (indices G.. of U are the cross entries)
            if j0 + G < K:
                D = U[:G, G:] / U[np.arange(G), np.arange(G)][:, None].clip(1e-30)
                W[:, j0 + G:] -= Werr @ D
    else:
        for b in range(K // G):
            blk = W[:, b * G:(b + 1) * G]
            am = np.abs(blk).max(axis=1)
            scs[:, b] = e4m3_pos_encode(am / 6.0)
            sc = e4m3_pos_decode(scs[:, b])
            inv = np.where(sc > 0, 1.0 / sc, 0.0)[:, None]
            qv = blk * inv
            mag = np.searchsorted(E2M1_BOUNDS, np.abs(qv), side="right")
            nib = (mag & 7).astype(np.uint8) | np.where(qv < 0, 8, 0).astype(np.uint8)
            val = E2M1_VALS[nib & 7] * np.where((nib & 8) != 0, -1.0, 1.0)
            Wq[:, b * G:(b + 1) * G] = val * sc[:, None]
            nibs[:, b * G:(b + 1) * G] = nib

    packed = (nibs[:, 0::2] | (nibs[:, 1::2] << 4)).astype(np.uint8)
    deq = Wq * outer
    err = float(np.linalg.norm(deq - Worig) / max(np.linalg.norm(Worig), 1e-30))
    return packed.tobytes(), scs.astype(np.uint8).tobytes(), outer, err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--hessian", required=True)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--layer", type=int, default=None, help="smoke: only this physical layer")
    ap.add_argument("--skip-wo", action="store_true",
                    help="leave wo_ud in Q8 (discriminator: isolates output-projection damage)")
    ap.add_argument("--build-tag", default="SF4GPTQ-A1")
    args = ap.parse_args()

    z = np.load(args.hessian)
    hessians = {}
    for li in range(6, 18):
        k = 'H%d' % li
        if k in z.files:
            H = z[k].astype(np.float64)
            n = int(z['n%d' % li]) if ('n%d' % li) in z.files else 1
            H = H / max(n, 1)
            d = float(args.damp) * np.trace(H) / H.shape[0]
            H[np.diag_indices_from(H)] += d
            hessians[li] = H
    print('hessians loaded for layers:', sorted(hessians.keys()))

    src = pathlib.Path(args.src)
    with open(src, "rb") as f:
        frame = f.read(PAGE_SIZE)
    assert frame[:8] == MAGIC
    secs = []
    for i in range(6):
        e = struct.unpack_from("<QQ32sIIQ", frame[0x10 + i * 64:0x10 + (i + 1) * 64])
        secs.append(dict(off=e[0], len=e[1], flags=e[4]))
    with open(src, "rb") as f:
        f.seek(secs[0]["off"])
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]["len"]),
                                                          max_output_size=256 * 1024 * 1024))
    trunk = man["trunk_tensors"]

    def layer_of(name):
        for li in range(24):
            if '.layers.%d.' % li in name:
                return li
        return -1

    def want(t):
        if t["format"] != Q8_ROW or len(t["shape"]) != 2:
            return False
        n = t["name"]
        if "embed" in n or "unembed" in n:
            return False
        li = layer_of(n)
        if args.layer is not None and li != args.layer:
            return False
        # scope: loop-core shared layers 6..17 only (pre-registration §1). Prelude/coda
        # layers stay Q8: they run 1x per token (not 3x), contribute minority bytes, and
        # there is no captured Hessian for them — quantizing them naive would import
        # arm-A0-grade error into every token for marginal traffic savings.
        if args.layer is None and not (6 <= li <= 17):
            return False
        if args.skip_wo and ".attn.wo_ud." in n:
            return False
        return (".attn.wq_du." in n or ".attn.wk_dv." in n or ".attn.wv_dv." in n or
                ".attn.wr_du." in n or ".attn.wo_ud." in n or ".attn.gate_attn." in n)

    report = []
    with open(src, "rb") as f:
        writer = StrataWriter(str(args.dst), profile=PROFILE_TIERED,
                              engram_shard_sha256=frame[0x190:0x1B0])
        s1 = writer.begin_streaming_section(1)
        new_meta = []
        n_conv = n_gptq = 0
        saved = 0
        for t in trunk:
            rem = s1.length % 64
            if rem:
                s1.write(b"\x00" * (64 - rem))
            off = s1.length
            f.seek(secs[1]["off"] + t["offset"])
            raw = f.read(t["bytes"])
            fmt = t["format"]
            if want(t):
                N, K = int(t["shape"][0]), int(t["shape"][1])
                w = q8row_dequant(raw, N, K)
                li = layer_of(t["name"])
                useH = (K == 2304 and li in hessians and
                        any(s in t["name"] for s in INPUT_SIDE))
                t0 = time.time()
                codes, scales, outer, err = sf4_quant_tensor_gptq(
                    w, hessians[li] if useH else None)
                hdr = struct.pack("<4f", outer, 1.0, 0.0, 0.0)
                raw = hdr + codes + scales
                fmt = "SF4"
                saved += (t["bytes"] - len(raw))
                n_conv += 1
                n_gptq += 1 if useH else 0
                report.append({"name": t["name"], "rms_err": err, "gptq": bool(useH)})
                print(f"  [{'GPTQ' if useH else 'naive'}] {t['name']} [{N}x{K}] "
                      f"rms_err={err:.4%} ({time.time() - t0:.1f}s)", flush=True)
            s1.write(raw)
            new_meta.append({"name": t["name"], "format": fmt, "shape": t["shape"],
                             "offset": off, "bytes": len(raw)})
        s1.pad_4k()
        s1e = s1.finish()
        for sid in (3, 4, 5):
            sec = secs[sid]
            if sec["len"] == 0:
                continue
            f.seek(sec["off"])
            data = f.read(sec["len"])
            writer.write_section_bytes(sid, data, flags=sec["flags"])
        man["trunk_tensors"] = new_meta
        man["build"] = f'{man.get("build", "?")}+{args.build_tag}'
        man["section1_bytes"] = s1e.byte_length
        man["repack_note"] = ("GPTQ activation-aware Q8_ROW->SF4 of attn projections "
                              "(input-side only; wo_ud naive fallback — no captured Hessian). "
                              "hessian=%s damp=%g" % (args.hessian, args.damp))
        writer.write_manifest(man)
        writer.finalize()
    rms = [r["rms_err"] for r in report if r["gptq"]]
    rmsn = [r["rms_err"] for r in report if not r["gptq"]]
    print(f"[DONE] {n_conv} tensors ({n_gptq} GPTQ), saved {saved / 1048576:.1f} MB/token; "
          f"gptq mean rms_err {np.mean(rms) if rms else 0:.4%}, naive {np.mean(rmsn) if rmsn else 0:.4%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
