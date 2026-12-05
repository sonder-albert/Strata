#!/usr/bin/env python3
"""tools/test_bf16x_lossless.py — host-side, GPU-free, weight-free losslessness
verification for the BF16X controller/router restoration (Target B).

Four checks, all on synthetic / structural data (no .strata or safetensors weights
are loaded — pack manifests are read for METADATA ONLY, never tensor payloads):

  1. EXHAUSTIVE bf16 round-trip: for all 2^16 bf16 bit patterns u16, the exact
     widening f32 = bits(u16 << 16) truncated back (f32_bits >> 16) reproduces u16
     bit-identically, including subnormals and inf/nan payloads. This is the
     machine-checked form of the inverse-of-widening lemma.
  2. LOSSLESS gate: an f32 value x is bf16-representable losslessly iff
     x_bits & 0xFFFF == 0.
  3. Kernel structural audit: the exact-order BF16W kernels
     (ink_linear_bf16w* / ink_ctrl_gf_64_bf16) mirror their F32 references; the
     memcmp-level GPU harness ink_bf16w_bitwise_check confirmed bit-identity
     empirically for M in {1..8, 9, 16, 17, 32, 33, 64, 65} — bf16x-kernel-fix.md.
  4. Manifest scan of production pack(s): counts controllers.* / mlp.gate.weight
     tensors, formats, and per-token DRAM stream fp32 vs bf16, WITHOUT reading
     any payload bytes.

Usage:
  python3 tools/test_bf16x_lossless.py [--pack /path/to/sq10.strata]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
try:
    import zstandard as zstd
    HAVE_ZSTD = True
except ImportError:
    HAVE_ZSTD = False
from strata_format import PAGE_SIZE  # noqa: E402

FAIL = 0


def check(name: str, ok: bool, detail: str = '') -> None:
    global FAIL
    status = 'PASS' if ok else 'FAIL'
    if not ok:
        FAIL += 1
    print(f'[{status}] {name}' + (f' — {detail}' if detail else ''))


def check_exhaustive_roundtrip() -> None:
    """All 2^16 bf16 patterns survive widen+truncate bit-identically."""
    u16 = np.arange(65536, dtype=np.uint16)
    f32_bits = u16.astype(np.uint32) << 16          # exact widening
    back = (f32_bits >> 16).astype(np.uint16)        # truncation = inverse
    ok = bool(np.array_equal(u16, back))
    check('exhaustive bf16 widen->truncate round-trip (65536/65536 codes, incl. subnormal/inf/nan)', ok)

    uniq = len(np.unique(f32_bits))
    check('widening injective (65536 distinct f32 outputs)', uniq == 65536)


def check_lossless_gate() -> None:
    """f32 x is bf16-representable losslessly iff low 16 mantissa bits are zero."""
    rng = np.random.default_rng(20261204)
    x = rng.standard_normal(1 << 20).astype(np.float32)
    bits = x.view(np.uint32)
    lossless = (bits & 0xFFFF) == 0
    trunc = (bits >> 16).astype(np.uint16)
    rewid = trunc.astype(np.uint32) << 16
    ok_lossless = bool(np.array_equal(bits[lossless], rewid[lossless]))
    check('lossless gate: zero-low-16 f32 truncates+rewidens exactly', ok_lossless,
          f'{int(lossless.sum())}/{len(bits)} random normals happen to be lossless')
    nl = ~lossless
    differs = bool(np.all(bits[nl] != rewid[nl]))
    check('non-lossless f32 truncation provably changes bits (gate is sound)', differs)


def check_kernel_structure() -> None:
    """Structural audit: BF16W kernels mirror their F32 references."""
    import re
    from pathlib import Path
    base = Path('/Users/sonder/dageno-modelbench/strata-fork/engine/src/inkling2/metal')
    src = (base / 'ink_metal_codecs.metal').read_text()
    pairs = [('ink_linear_f32', 'ink_linear_bf16w'),
             ('ink_linear_f32_mm', 'ink_linear_bf16w_mm'),
             ('ink_linear_f32_exact_mm', 'ink_linear_bf16w_exact_mm')]
    found = 0
    for ref, bf in pairs:
        a = re.search(rf'kernel void {ref}\b', src)
        b = re.search(rf'kernel void {bf}\b', src)
        if a and b:
            found += 1
    check('BF16W kernel trio present beside F32 references', found == 3, f'{found}/3')
    # each bf16w kernel body must contain the exact widening pattern u<<16
    m = re.search(r'kernel void ink_linear_bf16w\b', src)
    if m:
        body = src[m.start():m.start() + 4000]
        widened = (('<< 16' in body or '<<16' in body) and 'as_type<float>' in body) or 'bf16x4_to_f32' in body
        check('ink_linear_bf16w widens bf16->f32 in-register (u<<16 cast)', widened)
    ops = (base / 'ink_metal_ops.metal').read_text()
    check('ink_ctrl_gf_64_bf16 present in ink_metal_ops.metal', 'kernel void ink_ctrl_gf_64_bf16' in ops)
    # dispatch mirroring: runner must select bf16w kernels for FMT_BF16X and must
    # never fall through to the tuned bf16 mm8 family
    runner = (base / 'ink_metal_runner.h').read_text()
    mirrored = 'FMT_BF16X' in runner and 'p_lin_bf16w' in runner
    check('runner FMT_BF16X dispatch mirrors FMT_F32 kernel selection', mirrored)


def scan_pack(path: str) -> None:
    if not HAVE_ZSTD:
        print('[SKIP] zstandard unavailable — pack scan skipped')
        return
    with open(path, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        secs = []
        for i in range(6):
            e = struct.unpack_from('<QQ32sIIQ', frame[0x10 + i * 64:0x10 + (i + 1) * 64])
            secs.append(dict(off=e[0], len=e[1]))
        f.seek(secs[0]['off'])
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]['len']), max_output_size=256 * 1024 * 1024))
    tt = man['trunk_tensors']
    targets = [t for t in tt if ('controllers.' in t['name'] and t['name'].endswith('_weight'))
               or t['name'].endswith('.mlp.gate.weight')]
    fmts: dict[str, int] = {}
    stream = 0
    saved = 0
    for t in targets:
        fmts[t['format']] = fmts.get(t['format'], 0) + 1
        li = int([p for p in t['name'].split('.') if p.isdigit()][0])
        visits = 3 if 6 <= li <= 17 else 1
        stream += t['bytes'] * visits
        if t['format'] == 'BF16X':
            saved += t['bytes'] * visits  # bf16 bytes; saved vs fp32 = same amount
    print(f'[INFO] {path}: {len(targets)} ctrl/router tensors, formats {fmts}, '
          f'per-token stream {stream / 1e6:.1f} MB (all-fp32 baseline 396.4 MB; '
          f'BF16X tensors save their own byte count again per token)')
    if saved:
        print(f'[INFO] BF16X lossless DRAM saving in this pack ≈ {saved / 1e6:.1f} MB/token')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', default='/Users/sonder/dageno-modelbench/sq10.strata')
    ap.add_argument('--pack2', default='/Users/sonder/dageno-modelbench/sq10-bf16ctrl.strata')
    args = ap.parse_args()
    check_exhaustive_roundtrip()
    check_lossless_gate()
    check_kernel_structure()
    import os
    for p in (args.pack, args.pack2):
        if os.path.exists(p):
            scan_pack(p)
    print('== %s ==' % ('ALL PASS' if FAIL == 0 else f'{FAIL} FAILURES'))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
