#!/usr/bin/env python3
"""vocab_shortlist_repack.py — produce a cropped-unembed .strata pack for INK_VOCAB_SHORTLIST=1.

Lossy-by-design decode optimization (docs/inkling-optimization/vocab-shortlist-design.md):
the unembed [201024, 2304] S6_K matrix is the second-largest per-token byte stream
(~358MB/token); cropping to the 24K-row traffic-frequency shortlist cuts ~310MB/step.

S6_K layout fact (verified against sq10.strata, 2026-12-04):
  rows = 2304 elems = exactly 9 x 256-elem superblocks; encoding is purely per-superblock
  (no cross-row structure), so row cropping = a permutation copy of contiguous 1782-byte
  row payloads (9 sb x 198 B/sb). Bit-identical rows, zero requantization error.

Transform:
  - section 1 trunk arena: copy all tensors verbatim EXCEPT unembed, whose rows are
    cropped to the shortlist order; all subsequent tensor offsets shift (recomputed).
  - manifest: update trunk tensor offsets/bytes + add vocab_shortlist (the original ids
    in cropped row order) + shrink section1_bytes.
  - sections 3/4/5: copied verbatim (expert arena untouched).
  - env-off files with an embedded shortlist HARD-ERROR at load (ink_vsl.h contract),
    so the produced pack is opt-in only: default production stays on the full pack.

Usage:
  python vocab_shortlist_repack.py IN.strata OUT.strata vocab_shortlist_24k.bin [--expect-rows 201024]
"""
import argparse
import hashlib
import json
import struct
import sys
import time

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
import zstandard as zstd
from strata_format import (PAGE_SIZE, NUM_SECTIONS, MAGIC, align4k,
                           parse_header_frame, build_header_frame, StrataSectionEntry)

QK_S = 256
S6_SB_BYTES = 198
HIDDEN = 2304
ROW_SB = HIDDEN // QK_S          # 9 superblocks per row
ROW_BYTES = ROW_SB * S6_SB_BYTES # 1782


def read_pack(path):
    with open(path, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        flags, profile, secs, esha = parse_header_frame(frame)
        secs = {s.section_id: s for s in secs}
        f.seek(secs[0].file_offset)
        man = json.loads(zstd.ZstdDecompressor().decompress(
            f.read(secs[0].byte_length), max_output_size=256 * 1024 * 1024))
    return flags, profile, secs, esha, man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('shortlist')
    ap.add_argument('--expect-rows', type=int, default=201024)
    args = ap.parse_args()

    raw = open(args.shortlist, 'rb').read()
    if raw[:4] != b'VSL1':
        raise SystemExit('shortlist file must start with VSL1 magic')
    count = struct.unpack_from('<I', raw, 4)[0]
    ids = list(struct.unpack_from('<%dI' % count, raw, 8))
    if len(ids) != count:
        raise SystemExit(f'shortlist truncated: header count {count} vs {len(ids)} ids')
    if len(set(ids)) != count:
        raise SystemExit('shortlist has duplicate ids')
    print(f'shortlist: {count} rows, id range {min(ids)}..{max(ids)}')

    flags, profile, secs, esha, man = read_pack(args.inp)
    tt = man['trunk_tensors']
    un = next((t for t in tt if t['name'] == 'model.llm.unembed.weight'), None)
    if un is None:
        raise SystemExit('no model.llm.unembed.weight in manifest')
    if un['format'] != 'S6_K':
        raise SystemExit(f"unembed format {un['format']} not S6_K — row-crop math unverified")
    rows, cols = un['shape']
    if rows != args.expect_rows or cols != HIDDEN:
        raise SystemExit(f'unembed shape {un["shape"]} != [{args.expect_rows},{HIDDEN}]')
    if un['bytes'] != rows * ROW_BYTES:
        raise SystemExit(f"unembed bytes {un['bytes']} != rows*ROW_BYTES {rows*ROW_BYTES}")
    if max(ids) >= rows:
        raise SystemExit(f'shortlist id {max(ids)} >= unembed rows {rows}')
    print(f'unembed: {rows}x{cols} S6_K, row payload {ROW_BYTES} B, cropping to {count} rows')

    fin = open(args.inp, 'rb')
    fout = open(args.out, 'wb')
    fout.write(b'\x00' * PAGE_SIZE)  # reserve header frame

    out_secs = {}
    def pad4k():
        pos = fout.tell()
        rem = pos % PAGE_SIZE
        if rem:
            fout.write(b'\x00' * (PAGE_SIZE - rem))
        return fout.tell()

    # Section 1: streaming per-tensor rebuild (constant RAM regardless of arena size)
    pad4k()
    sec1_start = fout.tell()
    h1 = hashlib.sha256()
    h1_len = 0
    CHUNK = 64 * 1024 * 1024

    def emit(buf):
        nonlocal h1_len
        fout.write(buf)
        h1.update(buf)
        h1_len += len(buf)

    new_tt = []
    copied = 0
    for t in tt:
        off, nb = t['offset'], t['bytes']
        new_off = h1_len
        if t['name'] == 'model.llm.unembed.weight':
            t0 = time.time()
            total = 0
            for rid in ids:
                fin.seek(secs[1].file_offset + off + rid * ROW_BYTES)
                buf = fin.read(ROW_BYTES)
                emit(buf)
                total += len(buf)
            print(f'unembed crop: {nb/1e6:.0f} -> {total/1e6:.0f} MB in {time.time()-t0:.1f}s')
            nb = total
        else:
            fin.seek(secs[1].file_offset + off)
            remaining = nb
            while remaining > 0:
                buf = fin.read(min(CHUNK, remaining))
                emit(buf)
                remaining -= len(buf)
        t2 = dict(t)
        t2['offset'] = new_off
        t2['bytes'] = nb
        if t['name'] == 'model.llm.unembed.weight':
            t2['shape'] = [count, HIDDEN]
        new_tt.append(t2)
        copied += 1
    out_secs[1] = StrataSectionEntry(sec1_start, h1_len, h1.digest(), 1, 0, 0)
    print(f'copied {copied} trunk tensors, arena {h1_len/1e9:.2f} GB')

    def write_raw(data, sid):
        pad4k()
        pos = fout.tell()
        fout.write(data)
        out_secs[sid] = StrataSectionEntry(pos, len(data), hashlib.sha256(data).digest(), sid, 0, 0)
        return pos

    # Section 2 (may be empty)
    if secs[2].byte_length:
        fin.seek(secs[2].file_offset)
        write_raw(fin.read(secs[2].byte_length), 2)
    else:
        out_secs[2] = StrataSectionEntry(0, 0, b'\x00' * 32, 2, 0, 0)

    # Sections 3 and 4 verbatim (expert directory + bodies)
    for sid in (3, 4):
        fin.seek(secs[sid].file_offset)
        t0 = time.time()
        # stream copy in 256MB chunks for the big arena
        chunks = []
        remaining = secs[sid].byte_length
        pos = fout.tell()
        rem = pos % PAGE_SIZE
        if rem:
            fout.write(b'\x00' * (PAGE_SIZE - rem))
            pos = fout.tell()
        sec_start = fout.tell()
        h = hashlib.sha256()
        total = 0
        while remaining > 0:
            n = min(256 * 1024 * 1024, remaining)
            buf = fin.read(n)
            fout.write(buf)
            h.update(buf)
            total += len(buf)
            remaining -= len(buf)
        out_secs[sid] = StrataSectionEntry(sec_start, total, h.digest(), sid, 0, 0)
        print(f'section{sid} copied verbatim: {total/1e9:.2f} GB in {time.time()-t0:.1f}s')

    # Section 5 selfcheck verbatim
    if secs[5].byte_length:
        fin.seek(secs[5].file_offset)
        write_raw(fin.read(secs[5].byte_length), 5)
    else:
        out_secs[5] = StrataSectionEntry(0, 0, b'\x00' * 32, 5, 0, 0)

    # manifest: update trunk tensors + vocab_shortlist + section1_bytes
    man2 = dict(man)
    man2['trunk_tensors'] = new_tt
    man2['vocab_shortlist'] = ids
    if 'section1_bytes' in man2:
        man2['section1_bytes'] = out_secs[1].byte_length
    man2['vocab_shortlist_note'] = ('lossy-by-design decode crop (docs/inkling-optimization/'
                                     'vocab-shortlist-design.md); INK_VOCAB_SHORTLIST=1 only')
    mj = json.dumps(man2, separators=(',', ':')).encode()
    mc = zstd.ZstdCompressor(level=3).compress(mj)
    write_raw(mc, 0)

    # header frame last
    ordered = [out_secs.get(i, StrataSectionEntry(0, 0, b'\x00' * 32, i, 0, 0)) for i in range(NUM_SECTIONS)]
    frame = build_header_frame(profile, ordered, esha, flags)
    fout.seek(0)
    fout.write(frame)
    fout.close()
    fin.close()
    print(f'WROTE {args.out}: unembed {rows}->{count} rows, saving ~{(rows-count)*ROW_BYTES/1e6:.0f} MB/token of unembed stream')
    print('NOTE: this pack HARD-ERRORS at load unless INK_VOCAB_SHORTLIST=1 (ink_vsl.h contract).')

if __name__ == '__main__':
    main()
