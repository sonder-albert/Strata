"""tools/vocab_shortlist_pack.py — repack a .strata, cropping the S6_K unembed matrix to a
vocab shortlist (rows reordered into shortlist order, stored contiguously).

    python3 tools/vocab_shortlist_pack.py \
        --in sq10.strata --shortlist vocab_shortlist_24k.bin --out sq10-vsl24k.strata

What it does:
  * Rewrites Section 1: every tensor is copied byte-for-byte EXCEPT
    `model.llm.unembed.weight` (S6_K), whose rows are permuted/cropped to the shortlist.
  * Copies Sections 3 (expert dir), 4 (expert bodies) and 5 (self-check) verbatim.
  * Embeds the shortlist itself into the manifest as `vocab_shortlist` (u32 list) plus
    provenance metadata — see "why manifest, not a tensor" below.

S6_K layout facts that make this possible WITHOUT re-encoding (see squant/codecs.py):
  * S6_K encodes weights in independent superblocks of 256 weights, 198 bytes each:
    6 B header (fp16 D + 4x uint8 sub-group scales) + 192 B packed 6-bit codes.
  * Scales live INSIDE each superblock header — there is no cross-row scale array for
    trunk tensors (unlike expert bodies, which have a leading sq_xd fp16 array).
  * unembed is [N=201024, K=2304] row-major, K/256 = 9 superblocks per row =>
    each row is 9*198 = 1782 contiguous bytes, fully self-contained.
  * Verified on sq10.strata: unembed bytes == 201024 * 1782 exactly, no per-tensor header.
  => Row permutation is a pure byte permutation of 1782-byte rows. Bit-exact, zero requant.

Why the shortlist is embedded in the MANIFEST and not as a trunk tensor:
  the engine's trunk loader iterates `trunk_tensors` by name/format; an unknown-format
  tensor risks tripping a strict loader. Manifest keys are additive and ignored by
  loaders that don't know them, so embedding there carries zero load risk for the
  unmodified engine. This deviates from the design doc's "sidecar only, never in weights"
  by deliberate task requirement — the variant artifact is bound to its shortlist, while
  the engine may still accept an external sidecar override later.

Note: this is a LOSSY behavior change by design (off-list tokens become ungeneratable).
This tool only produces the weight artifact; engine-side logits/draft alignment is a
separate task (see docs/inkling-optimization/vocab-shortlist-design.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import pathlib
import struct
import sys

import numpy as np
import zstandard as zstd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "squant"))
from strata_format import (  # noqa: E402
    MAGIC, PAGE_SIZE, StrataWriter, PROFILE_TIERED, verify_strata_file,
)

S6K_SB_BYTES = 198        # one 256-weight superblock
QK_S = 256
SHORTLIST_MAGIC = b"VSL1"


def load_shortlist(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw[:4] != SHORTLIST_MAGIC:
        raise ValueError(f"bad shortlist magic: {raw[:4]!r} (expected VSL1)")
    count = struct.unpack_from("<I", raw, 4)[0]
    payload = raw[8:]
    if len(payload) != count * 4:
        raise ValueError(f"shortlist payload {len(payload)} != count*4 = {count*4}")
    arr = np.frombuffer(payload, dtype=np.uint32).copy()
    if len(np.unique(arr)) != len(arr):
        raise ValueError("shortlist contains duplicate token ids")
    if not np.all(arr[:-1] <= arr[1:]):
        print("[warn] shortlist is not sorted ascending — row order follows file order", flush=True)
    return arr


def read_manifest(src: pathlib.Path):
    with open(src, "rb") as f:
        frame = f.read(PAGE_SIZE)
    if frame[:8] != MAGIC:
        raise ValueError("not a .strata file")
    secs = []
    for i in range(6):
        e = struct.unpack_from("<QQ32sIIQ", frame[0x10 + i * 64:0x10 + (i + 1) * 64])
        secs.append(dict(off=e[0], len=e[1], flags=e[4], sha=frame[0x10 + i * 64 + 16:0x10 + i * 64 + 48]))
    with open(src, "rb") as f:
        f.seek(secs[0]["off"])
        man = json.loads(zstd.ZstdDecompressor().decompress(
            f.read(secs[0]["len"]), max_output_size=512 * 1024 * 1024))
    return frame, secs, man


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--shortlist", dest="shortlist", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--unembed-name", default="model.llm.unembed.weight")
    ap.add_argument("--build-tag", default="VSL24K")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    shortlist = load_shortlist(pathlib.Path(args.shortlist))
    n_rows_out = len(shortlist)
    print(f"[shortlist] {n_rows_out} rows, range [{shortlist.min()}, {shortlist.max()}]", flush=True)

    frame, secs, man = read_manifest(src)
    trunk = man["trunk_tensors"]
    dspark = man.get("dspark_tensors") or []

    ub = next((t for t in trunk if t["name"] == args.unembed_name), None)
    if ub is None:
        raise ValueError(f"{args.unembed_name} not found in trunk tensors")
    if ub["format"] != "S6_K":
        raise ValueError(f"unembed format is {ub['format']}, expected S6_K — aborting "
                         f"(row-independence proof only covers S6_K superblock layout)")
    N, K = (int(d) for d in ub["shape"])
    if K % QK_S != 0:
        raise ValueError(f"unembed K={K} not a multiple of {QK_S} — rows not superblock-aligned")
    row_bytes = (K // QK_S) * S6K_SB_BYTES
    if ub["bytes"] != N * row_bytes:
        raise ValueError(f"unembed bytes {ub['bytes']} != N*row_bytes {N*row_bytes} — "
                         f"unexpected per-tensor header/footer, aborting")
    if int(shortlist.max()) >= N:
        raise ValueError(f"shortlist max id {shortlist.max()} >= vocab rows {N}")
    print(f"[unembed] [{N}x{K}] S6_K row_bytes={row_bytes} "
          f"({ub['bytes']/1048576:.1f} MB -> {n_rows_out*row_bytes/1048576:.1f} MB)", flush=True)

    # merged tensor stream, in file order (trunk then dspark are contiguous ranges)
    entries = []
    for t in trunk:
        entries.append((t, "trunk"))
    for t in dspark:
        entries.append((t, "dspark"))
    entries.sort(key=lambda x: x[0]["offset"])

    src_f = open(src, "rb")
    mm = mmap.mmap(src_f.fileno(), 0, access=mmap.ACCESS_READ)
    base1 = secs[1]["off"]

    writer = StrataWriter(str(args.dst), profile=PROFILE_TIERED,
                          engram_shard_sha256=frame[0x190:0x1B0])
    s1 = writer.begin_streaming_section(1)
    new_trunk, new_dspark = [], []
    copy_bytes = crop_bytes = 0
    src_hashes = {}   # name -> sha256 of source bytes (for verbatim-copy verification)

    for t, group in entries:
        rem = s1.length % 64
        if rem:
            s1.write(b"\x00" * (64 - rem))
        off = s1.length
        if t["name"] == args.unembed_name:
            # write rows in shortlist order; shortlist is sorted ascending so source
            # reads are mostly-forward sequential (page-cache friendly)
            ub_file_off = base1 + t["offset"]
            h = hashlib.sha256()
            written = 0
            for row in shortlist:
                chunk = mm[ub_file_off + int(row) * row_bytes: ub_file_off + (int(row) + 1) * row_bytes]
                h.update(chunk)
                s1.write(chunk)
                written += len(chunk)
            assert written == n_rows_out * row_bytes
            fmt = t["format"]
            shape = [n_rows_out, K]
            nbytes = written
            crop_bytes += t["bytes"] - written
            print(f"  [VSL] {t['name']} [{N}x{K}] -> [{n_rows_out}x{K}] "
                  f"{t['bytes']/1048576:.1f} -> {written/1048576:.1f} MB "
                  f"(rows as byte permutation, zero requant)", flush=True)
        else:
            chunk = mm[base1 + t["offset"]: base1 + t["offset"] + t["bytes"]]
            src_hashes[t["name"]] = hashlib.sha256(chunk).hexdigest()
            s1.write(chunk)
            copy_bytes += t["bytes"]
            fmt, shape, nbytes = t["format"], t["shape"], t["bytes"]
        meta = {"name": t["name"], "format": fmt, "shape": shape, "offset": off, "bytes": nbytes}
        (new_trunk if group == "trunk" else new_dspark).append(meta)

    # NOTE: do NOT call s1.pad_4k() here. _StreamingSection.pad_4k() appends zero
    # padding INTO the section payload — it inflates byte_length (and the sha256),
    # corrupting fixed-grid sections. Inter-section 4 KiB alignment is already
    # guaranteed by StrataWriter._pad_4k() at the start of each section, which pads
    # the FILE position outside the previous section's byte_length.
    s1e = s1.finish()

    # copy sections 3/4/5 verbatim, hashing while copying so we can compare with source header
    sec_copy_sha = {}
    for sid in (3, 4, 5):
        sec = secs[sid]
        if sec["len"] == 0:
            continue
        h = hashlib.sha256()
        # stream in 64 MiB chunks (section 4 is ~8.6 GB)
        data_off = sec["off"]
        remaining = sec["len"]
        # NOTE: StrataWriter.write_section_bytes needs a single bytes object; section 4
        # is ~8.6 GB, so we stream it through a streaming section instead.
        ss = writer.begin_streaming_section(sid, flags=sec["flags"])
        while remaining > 0:
            n = min(remaining, 64 * 1024 * 1024)
            piece = mm[data_off: data_off + n]
            h.update(piece)
            ss.write(piece)
            data_off += n
            remaining -= n
        ent = ss.finish()
        sec_copy_sha[sid] = (h.hexdigest(), ent)

    # manifest: tensor metadata + embedded shortlist + provenance
    man["trunk_tensors"] = new_trunk
    if dspark:
        man["dspark_tensors"] = new_dspark
    man["build"] = f'{man.get("build", "?")}+{args.build_tag}'
    man["section1_bytes"] = s1e.byte_length
    man["vocab_shortlist"] = [int(v) for v in shortlist]
    man["vocab_shortlist_meta"] = {
        "format": "VSL1",
        "count": n_rows_out,
        "source_file": pathlib.Path(args.shortlist).name,
        "sha256": hashlib.sha256(pathlib.Path(args.shortlist).read_bytes()).hexdigest(),
        "unembed_tensor": args.unembed_name,
        "note": ("LOSSY decode-time vocab crop. unembed rows permuted to shortlist order; "
                 "logits index i corresponds to original token id vocab_shortlist[i]. "
                 "embed/input side untouched. Engine support required before use."),
    }
    man["repack_note"] = (man.get("repack_note", "") +
                          " | vocab-shortlist repack: unembed row permutation is bit-exact "
                          "(S6_K superblocks are row-local); all other tensors byte-identical").strip(" |")
    writer.write_manifest(man)
    writer.finalize()
    src_size = src.stat().st_size
    dst_size = pathlib.Path(args.dst).stat().st_size
    print(f"[DONE] wrote {args.dst}: {src_size/1e9:.3f} GB -> {dst_size/1e9:.3f} GB "
          f"(saved {(src_size-dst_size)/1048576:.1f} MB, unembed crop {crop_bytes/1048576:.1f} MB)",
          flush=True)

    if args.skip_verify:
        return 0

    # ---- verification ----
    print("[verify] structural verification of output file...", flush=True)
    info = verify_strata_file(str(args.dst), verify_hashes=True)
    print("[verify] output sha256/alignment OK", flush=True)

    # verbatim-copy tensors: compare source-hash (captured during copy) with fresh output read
    print("[verify] comparing non-unembed tensors byte-for-byte...", flush=True)
    dst_f = open(args.dst, "rb")
    dmm = mmap.mmap(dst_f.fileno(), 0, access=mmap.ACCESS_READ)
    dsecs = {s["id"]: s for s in info["sections"]}
    bad = []
    checked = 0
    for meta in new_trunk + new_dspark:
        if meta["name"] == args.unembed_name:
            continue
        want = src_hashes[meta["name"]]
        got = hashlib.sha256(dmm[dsecs[1]["offset"] + meta["offset"]:
                                 dsecs[1]["offset"] + meta["offset"] + meta["bytes"]]).hexdigest()
        checked += 1
        if got != want:
            bad.append(meta["name"])
    print(f"[verify] non-unembed tensors byte-identical: {checked - len(bad)}/{checked}", flush=True)
    if bad:
        print(f"[FAIL] mismatching tensors: {bad[:10]}", flush=True)
        return 1

    # verbatim sections 3/4/5: source header sha vs copied-data sha
    for sid in (3, 4, 5):
        if secs[sid]["len"] == 0:
            continue
        src_sha = secs[sid]["sha"].hex()
        if sec_copy_sha[sid][0] != src_sha:
            print(f"[FAIL] section {sid} content differs from source", flush=True)
            return 1
        # the OUTPUT header sha must match too — guards against in-section padding
        # corrupting byte_length (the padded payload hashes differently from the
        # source payload even when the copied bytes themselves were correct)
        out_len = sec_copy_sha[sid][1].byte_length
        if sec_copy_sha[sid][1].sha256.hex() != src_sha or out_len != secs[sid]["len"]:
            print(f"[FAIL] section {sid} output header mismatch: len {out_len} vs src {secs[sid]['len']}", flush=True)
            return 1
    print("[verify] sections 3/4/5 byte-identical to source", flush=True)

    # unembed rows: FULL permutation check (all rows), plus the required random-100 report
    print("[verify] unembed row permutation check (full, byte-for-byte)...", flush=True)
    ub_file_off_src = base1 + ub["offset"]
    ub_out = next(t for t in new_trunk if t["name"] == args.unembed_name)
    ub_file_off_dst = dsecs[1]["offset"] + ub_out["offset"]
    n_mismatch = 0
    for i, row in enumerate(shortlist):
        a = mm[ub_file_off_src + int(row) * row_bytes: ub_file_off_src + (int(row) + 1) * row_bytes]
        b = dmm[ub_file_off_dst + i * row_bytes: ub_file_off_dst + (i + 1) * row_bytes]
        if a != b:
            n_mismatch += 1
            if n_mismatch <= 5:
                print(f"  mismatch at out-row {i} (token {row})", flush=True)
    if n_mismatch:
        print(f"[FAIL] {n_mismatch}/{n_rows_out} rows mismatch", flush=True)
        return 1
    print(f"[verify] ALL {n_rows_out}/{n_rows_out} rows byte-identical to source rows "
          f"(method: raw S6_K byte comparison — stronger than dequant equality)", flush=True)

    # control tokens present (60/60 expected)
    ctrl = [t for t in range(199998, 200058)]
    inset = set(int(v) for v in shortlist)
    present = sum(1 for t in ctrl if t in inset)
    print(f"[verify] control tokens in shortlist: {present}/60", flush=True)
    if present != 60:
        print("[FAIL] missing control tokens", flush=True)
        return 1

    print("[verify] ALL CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
