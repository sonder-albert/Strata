"""tools/inkling_bf16x_repack.py - repack an Inkling-2-Mini .strata, restoring native BF16
storage for the SQ10 controller + router trunk tensors (Target B).

    python3 tools/inkling_bf16x_repack.py --in sq10.strata --out sq10-bf16ctrl.strata

Background: the original checkpoint stores controllers.* (144 tensors: down_weight
[64,4608], gain/forget_weight [2304,64]) and mlp.gate.weight (24 tensors, [128,2304])
in BF16. The SQ10 transcode widened them to F32, doubling their per-token DRAM stream.
bf16 -> f32 widening is exact, so F32 payloads that ARE widenings (zero low 16 bits)
can be truncated back LOSSLESSLY -> the exact-order BF16W kernels are bit-identical
to the F32 reference by construction.

MEASURED DATA FACT (2026-11-30): sq10.strata is NOT uniform here.
  * 72/168 target tensors (all down_weight + all mlp.gate.weight) are exact widenings.
  * 96/168 (gain/forget_weight) carry deliberate per-tensor scale calibration:
    sq[i] ~= fl32(scale * widened_bf16[i]) with scale != 1.0 (e.g. 0.999675, 1.002590);
    only some are exactly reconstructible that way, the rest differ by +-1 f32 ulp.
    These tensors are NOT losslessly BF16-representable. In sq10-prime-step90.strata
    all 168 targets ARE exact widenings (lossless conversion of the full set).
This tool therefore converts per-tensor ONLY when lossless, keeping everything else
verbatim as F32. Pass --lossy-requantize to additionally BF16-requantize the scaled
gain/forget tensors (approx. half-ulp bf16 rel error ~2e-3 per weight; that variant
is NOT bit-identical and needs a quality + spec-check A/B before adoption).

What it does:
  * Copies Sections 3/4/5 verbatim (expert dir, expert bodies, self-check).
  * Rewrites Section 1: F32 target tensors with zero low 16 mantissa bits are truncated
    f32 -> bf16 (high 16 bits) and tagged format "BF16X".

BF16X is consumed by the Metal engine's exact-order BF16W kernels
(ink_linear_bf16w*, ink_ctrl_gf_64_bf16), which replicate the F32 kernels' lane
assignment and reduction order instruction-for-instruction. It must NEVER be read
by the tuned ink_linear_bf16_mv1/mm8/mm family (different accumulation order).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

import numpy as np
import zstandard as zstd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "squant"))
from strata_format import (  # noqa: E402
    MAGIC, PAGE_SIZE, StrataWriter, PROFILE_TIERED,
)


def is_target(name: str) -> bool:
    return "controllers." in name or name.endswith(".mlp.gate.weight")


def f32_low16_nonzero(raw: bytes) -> int:
    bits = np.frombuffer(raw, dtype="<f4").view("<u4")
    return int(np.count_nonzero(bits & 0xFFFF))


def f32_to_bf16_truncate(raw: bytes) -> bytes:
    """Truncation == exact for lossless inputs; for --lossy-requantize inputs this is
    round-toward-zero bf16 (half-ulp biased); documented as the lossy variant."""
    bits = np.frombuffer(raw, dtype="<f4").view("<u4")
    return (bits >> 16).astype("<u2").tobytes()


def f32_to_bf16_rne(raw: bytes) -> bytes:
    bits = np.frombuffer(raw, dtype="<f4").view("<u4")
    rne = ((bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return rne.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--build-tag", default="BF16X-CTRL")
    ap.add_argument("--lossy-requantize", action="store_true",
                    help="also BF16-requantize non-lossless (scaled) controllers tensors; "
                         "NOT bit-identical to the F32 reference, needs quality A/B")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    with open(src, "rb") as f:
        frame = f.read(PAGE_SIZE)
    assert frame[:8] == MAGIC, "not a .strata file"
    secs = []
    for i in range(6):
        e = struct.unpack_from("<QQ32sIIQ", frame[0x10 + i * 64:0x10 + (i + 1) * 64])
        secs.append(dict(off=e[0], len=e[1], flags=e[4]))
    with open(src, "rb") as f:
        f.seek(secs[0]["off"])
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]["len"]),
                                                            max_output_size=256 * 1024 * 1024))
    trunk = man["trunk_tensors"]
    dspark = man.get("dspark_tensors", [])

    with open(src, "rb") as f:
        writer = StrataWriter(str(args.dst), profile=PROFILE_TIERED,
                              engram_shard_sha256=frame[0x190:0x1B0])
        s1 = writer.begin_streaming_section(1)
        new_meta = []
        n_conv = 0
        n_skip_fmt = 0
        n_skip_lossy = 0
        n_lossy = 0
        saved = 0
        for t in trunk:
            rem = s1.length % 64
            if rem:
                s1.write(b"\x00" * (64 - rem))
            off = s1.length
            f.seek(secs[1]["off"] + t["offset"])
            raw = f.read(t["bytes"])
            fmt = t["format"]
            if is_target(t["name"]):
                if fmt != "F32":
                    print(f"  [SKIP] {t['name']} already {fmt} (not F32); keeping verbatim")
                    n_skip_fmt += 1
                else:
                    nz16 = f32_low16_nonzero(raw)
                    if nz16 == 0:
                        raw = f32_to_bf16_truncate(raw)
                        fmt = "BF16X"
                        saved += (t["bytes"] - len(raw))
                        n_conv += 1
                        if n_conv <= 3 or n_conv % 48 == 0:
                            print(f"  [BF16X] {t['name']} {t['shape']} {t['bytes'] / 1048576:.2f}->{len(raw) / 1048576:.2f} MB", flush=True)
                    elif args.lossy_requantize:
                        raw = f32_to_bf16_rne(raw)
                        fmt = "BF16X"
                        saved += (t["bytes"] - len(raw))
                        n_lossy += 1
                        if n_lossy <= 3:
                            print(f"  [BF16X-LOSSY] {t['name']} {t['shape']} requantized ({nz16} non-bf16 values)", flush=True)
                    else:
                        n_skip_lossy += 1
                        if n_skip_lossy <= 4:
                            print(f"  [KEEP-F32] {t['name']}: {nz16} values carry scale-calibration bits "
                                  "(not a bf16 widening); kept verbatim for bit-exactness", flush=True)
            s1.write(raw)
            new_meta.append({"name": t["name"], "format": fmt, "shape": t["shape"],
                             "offset": off, "bytes": len(raw)})
        # CRITICAL FIX (2026-12-02, bf16x-kernel-fix audit): dspark tensors live in
        # Section 1 AFTER the trunk tensors. The pre-fix tool rewrote only the trunk
        # payloads while copying the dspark manifest entries verbatim -- the converted
        # pack's Section 1 ended right after the (shrunken) trunk, so every dspark
        # tensor read hit bytes outside the section (garbage/NaN draft weights;
        # measured: 28 NaNs in input_layernorm.weight, absmax 2.5e31 in fuse_weight).
        # The resulting draft head proposed garbage tokens and the end-to-end A/B
        # diverged -- misdiagnosed as a BF16W kernel bug. Copy them here at their
        # NEW offsets (bitwise-identical payloads, repacked positions).
        new_dspark_meta = []
        for t in dspark:
            rem = s1.length % 64
            if rem:
                s1.write(b"\x00" * (64 - rem))
            off = s1.length
            f.seek(secs[1]["off"] + t["offset"])
            raw = f.read(t["bytes"])
            s1.write(raw)
            new_dspark_meta.append({"name": t["name"], "format": t["format"], "shape": t["shape"],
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
        if new_dspark_meta:
            man["dspark_tensors"] = new_dspark_meta
        man["build"] = f'{man.get("build", "?")}+{args.build_tag}'
        man["section1_bytes"] = s1e.byte_length
        man["repack_note"] = ("controllers.* + mlp.gate.weight restored to native BF16 (lossless "
                              "truncation of exact bf16->f32 widenings); FMT_BF16X requires the "
                              "exact-order BF16W Metal kernels (ink_linear_bf16w*/ink_ctrl_gf_64_bf16)")
        writer.write_manifest(man)
        writer.finalize()
    print(f"[DONE] converted {n_conv} lossless + {n_lossy} lossy tensors to BF16X "
          f"(kept {n_skip_lossy} non-lossless F32, skipped {n_skip_fmt} non-F32), "
          f"saved {saved / 1048576:.1f} MB of trunk DRAM traffic per token")
    if n_skip_lossy:
        print(f"[NOTE] {n_skip_lossy} gain/forget tensors kept F32: they carry per-tensor scale "
              f"calibration (~+-1 f32 ulp from bf16*scale). Use --lossy-requantize for the full "
              f"byte win ONLY behind a quality + --spec-check A/B (not bit-identical).")
    # Post-repack integrity validation (added 2026-12-02 after the dropped-dspark corruption):
    # re-read the OUTPUT pack and prove, byte-for-byte, that (1) every non-BF16X tensor is
    # bitwise-identical to the source, (2) every BF16X tensor widens exactly to the source
    # F32 payload, and (3) every tensor payload fits inside Section 1. A repack that fails
    # this gate must never reach the GPU queue: the 2026-11-30 pack passed none of it and
    # cost a full "kernel bug" investigation cycle.
    n_ok = 0
    n_bad = 0
    with open(args.dst, "rb") as fout, open(src, "rb") as fin:
        oframe = fout.read(PAGE_SIZE)
        osecs = []
        for i in range(6):
            e = struct.unpack_from("<QQ32sIIQ", oframe[0x10 + i * 64:0x10 + (i + 1) * 64])
            osecs.append(dict(off=e[0], len=e[1]))
        sec1_end = osecs[1]["len"]
        fin.seek(secs[1]["off"])
        sec1_src = fin.read(secs[1]["len"])
        fout.seek(osecs[1]["off"])
        sec1_dst = fout.read(osecs[1]["len"])
        all_new = list(new_meta) + list(new_dspark_meta)
        src_meta = {t["name"]: t for t in list(trunk) + list(dspark)}
        for t in all_new:
            s = src_meta[t["name"]]
            if t["offset"] + t["bytes"] > sec1_end:
                print(f"  [INTEGRITY-FAIL] {t['name']}: payload end {t['offset'] + t['bytes']} "
                      f"exceeds Section 1 length {sec1_end}", flush=True)
                n_bad += 1
                continue
            dst_raw = sec1_dst[t["offset"]:t["offset"] + t["bytes"]]
            src_raw = sec1_src[s["offset"]:s["offset"] + s["bytes"]]
            if t["format"] == "BF16X" and s["format"] == "F32":
                widened = (np.frombuffer(dst_raw, dtype="<u2").astype(np.uint32) << 16).tobytes()
                ok = (widened == src_raw)
            else:
                ok = (dst_raw == src_raw)
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                if n_bad <= 4:
                    print(f"  [INTEGRITY-FAIL] {t['name']}: payload differs from source", flush=True)
    if n_bad:
        print(f"[INTEGRITY] FAILED: {n_bad}/{n_ok + n_bad} tensors corrupt -- pack is NOT usable; "
              f"do not queue it", flush=True)
        return 1
    print(f"[INTEGRITY] PASS: {n_ok}/{n_ok} tensors verified byte-exact against source "
          f"(non-BF16X bitwise-identical, BF16X widen-exact, all in-section)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
