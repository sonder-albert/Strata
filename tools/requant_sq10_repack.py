#!/usr/bin/env python3
"""Repack an unbound training .strata pack (verbatim nvfp4/mxfp8 experts, ~15.7 GB section4)
into sq10-footprint form (~8.6 GB section4) by transcoding expert bodies:
file -> file, no merged HF dir needed.

Layout facts (verified against sq10.strata + engine/src/inkling2 + engine/src/quant, 2026-12-03):
  S_K expert body = [sq_xd_dn FP16[1152]][w13 encode_sk rows, plain row-major][pad to 4KiB]
                    dn_offset = 2304 + 2304*9*sb(gu)          (no padding before dn!)
                    body_bytes = align4096(dn_offset + 1152*9*sb(dn))
    exact matches for sq10 observed sizes: S3+S3 (3178496,2117376), S3+S2 (2846720,2117376),
    S2+S2 (2183168,1453824).
  w2 paired-2-row layout = plain row-major concat, because row width 1152 % 256 == 0, so every
    super-block and every 64-weight sub-group lies entirely inside one row (verified against
    dequant_paired2_sk_rows / gemv_paired2_sk_q8_1 in engine/src/quant/sk_codecs.cpp).
  w13 rows are interleaved gate/up in the HF checkpoint already (pack_unbound copies them
    verbatim and those packs run), so rows are transcoded in stored order.
  sq_xd_dn: MACaQ down-proj smoothing scale. We write uniform 1.0 (no calibration data
    available). A uniform scale is numerically lossless here: encode_sk per-super-block scales
    are scale-invariant and the q8_1 activation quantizer normalizes per block, so cancelling
    scalar s exactly reproduces the no-scale math. Caveat recorded in REPORT.md.
  Codec assignment: copied verbatim from sq10.strata's Section 3 (per-layer usage-rank
    permutation + per-expert gu/dn code). sq10's 15 SF4+SF4 experts all sit in physical layers
    1,2,8,10,11,15,16,17 which are nvfp4 in every training pack, so those bodies are copied
    verbatim (lossless) and the output Section 3 is byte-identical to sq10's.
    Caveat: usage ranks come from the base model; LoRA may have shifted hotness, but the
    total bytes per layer are fixed regardless of permutation, so the memory budget is exact.
"""
import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
import zstandard as zstd
from strata_format import PAGE_SIZE, StrataWriter, PROFILE_TIERED, parse_header_frame
import importlib.util
spec = importlib.util.spec_from_file_location(
    'sq_codecs', '/Users/sonder/dageno-modelbench/strata-fork/tools/squant/codecs.py')
sqc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sqc)

SUPERBLOCK_BYTES = sqc.SUPERBLOCK_BYTES
ID_TO_NAME = dict(sqc.ID_TO_NAME)
ID_TO_NAME[15] = 'SF4'
ID_TO_NAME[16] = 'MX8'
HIDDEN, INTER, N_EXP, N_PHYS = 2304, 1152, 128, 24

_E4M3_LUT = None


def e4m3_table():
    global _E4M3_LUT
    if _E4M3_LUT is None:
        lut = np.zeros(256, dtype=np.float32)
        for i in range(256):
            sign = -1.0 if (i & 0x80) else 1.0
            exp = (i >> 3) & 0xF
            mant = i & 0x7
            if exp == 0:
                val = mant / 8.0 * 2.0 ** (-6)
            elif exp == 0xF and mant == 7:
                val = 448.0
            else:
                val = (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
            lut[i] = sign * val
        _E4M3_LUT = lut
    return _E4M3_LUT


def nvfp4_dequant_rows(codes, scales_u8, outer, rows, kc, ks):
    """Inverse of the SF4 expert layout: -> fp32 [rows, kc*2]."""
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    e4 = e4m3_table()
    cm = np.frombuffer(codes, dtype=np.uint8).reshape(rows, kc)
    lo = lut[(cm & 0xF).astype(np.intp)]
    hi = lut[(cm >> 4).astype(np.intp)]
    w = np.empty((rows, kc * 2), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sm = e4[np.frombuffer(scales_u8, dtype=np.uint8).reshape(rows, ks).astype(np.intp)]
    return (w.reshape(rows, ks, 16) * sm[:, :, None] * outer).reshape(rows, kc * 2)


def mx8_dequant_rows(wbytes, sbytes, rows, ncols):
    """Inverse of the MX8 expert layout: -> fp32 [rows, ncols]."""
    e4 = e4m3_table()
    w = e4[np.frombuffer(wbytes, dtype=np.uint8).reshape(rows, ncols).astype(np.intp)]
    s = np.frombuffer(sbytes, dtype=np.uint8).reshape(rows, ncols // 32).astype(np.float32)
    sc = np.power(2.0, s - 127.0)
    return (w.reshape(rows, ncols // 32, 32) * sc[:, :, None]).reshape(rows, ncols)


def sk_body_sizes(gu_name, dn_name):
    gu_payload = 2 * INTER * (HIDDEN // sqc.QK_S) * SUPERBLOCK_BYTES[gu_name]  # 2304*9*sb
    dn_off = 2 * INTER + gu_payload
    dn_payload = (HIDDEN // 2) * ((2 * INTER) // sqc.QK_S) * SUPERBLOCK_BYTES[dn_name]  # 1152 pairs*9*sb
    body = ((dn_off + dn_payload + 4095) // 4096) * 4096
    return body, dn_off


def read_sq10_plan(sq10_path):
    """Read sq10.strata -> (sec3_bytes, entries[N_PHYS*N_EXP], manifest)."""
    with open(sq10_path, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        _, _, secs, _ = parse_header_frame(frame)
        secs = {s.section_id: s for s in secs}
        f.seek(secs[0].file_offset)
        man = json.loads(zstd.ZstdDecompressor().decompress(
            f.read(secs[0].byte_length), max_output_size=256 * 1024 * 1024))
        f.seek(secs[3].file_offset)
        sec3 = f.read(secs[3].byte_length)
    n = N_PHYS * N_EXP
    entries = [struct.unpack_from('<HBBHHQIIII', sec3[i * 32:(i + 1) * 32]) for i in range(n)]
    return sec3, entries, man


def read_pack_index(src_path):
    """Read source pack header + section3 -> (sections, entries by (layer, expert_id), manifest)."""
    with open(src_path, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        _, _, secs, _ = parse_header_frame(frame)
        secs = {s.section_id: s for s in secs}
        f.seek(secs[0].file_offset)
        man = json.loads(zstd.ZstdDecompressor().decompress(
            f.read(secs[0].byte_length), max_output_size=256 * 1024 * 1024))
        f.seek(secs[3].file_offset)
        sec3 = f.read(N_PHYS * N_EXP * 32)
    ents = {}
    for i in range(N_PHYS * N_EXP):
        e = struct.unpack_from('<HBBHHQIIII', sec3[i * 32:(i + 1) * 32])
        ents[(i // N_EXP, e[0])] = dict(gu=e[1], dn=e[2], body_offset=e[5],
                                       body_bytes=e[6], dn_offset=e[7])
    return secs, ents, man


def dequant_src_expert(blob, code):
    """Dequantize one verbatim SF4 or MX8 expert body -> (w13 fp32 [2304,2304], w2 fp32 [2304,1152])."""
    if code == 15:  # SF4: [16B hdr][w13 codes][w13 scales][w2 codes][w2 scales]
        a13, d13, a2, d2 = struct.unpack('<4f', blob[:16])
        w13b = (2 * INTER) * (HIDDEN // 2)
        s13b = (2 * INTER) * (HIDDEN // 16)
        w2b = HIDDEN * (INTER // 2)
        s2b = HIDDEN * (INTER // 16)
        w13f = nvfp4_dequant_rows(blob[16:16 + w13b], blob[16 + w13b:16 + w13b + s13b],
                                  a13 / d13, 2 * INTER, HIDDEN // 2, HIDDEN // 16)
        o2 = 16 + w13b + s13b
        w2f = nvfp4_dequant_rows(blob[o2:o2 + w2b], blob[o2 + w2b:o2 + w2b + s2b],
                                 a2 / d2, HIDDEN, INTER // 2, INTER // 16)
    elif code == 16:  # MX8: [w13 fp8][w13 ue8m0][w2 fp8][w2 ue8m0]
        w13b = (2 * INTER) * HIDDEN
        s13b = (2 * INTER) * (HIDDEN // 32)
        w2b = HIDDEN * INTER
        s2b = HIDDEN * (INTER // 32)
        w13f = mx8_dequant_rows(blob[:w13b], blob[w13b:w13b + s13b], 2 * INTER, HIDDEN)
        o2 = w13b + s13b
        w2f = mx8_dequant_rows(blob[o2:o2 + w2b], blob[o2 + w2b:o2 + w2b + s2b], HIDDEN, INTER)
    else:
        raise ValueError(f'unexpected source codec {code}')
    return w13f, w2f


def _encode_one_expert(task):
    """Worker: read one expert body from src pack, dequant fp32, re-encode as S_K body.
    Returns (slot_index, body_bytes, stats)."""
    (slot, src_path, sec4_off, src_ent, gu_name, dn_name, check) = task
    body_target, dn_off_target = sk_body_sizes(gu_name, dn_name)
    with open(src_path, 'rb') as f:
        f.seek(sec4_off + src_ent['body_offset'])
        blob = f.read(src_ent['body_bytes'])
    w13f, w2f = dequant_src_expert(blob, src_ent['gu'])
    gu_enc = sqc.encode_sk(w13f, gu_name)
    dn_enc = sqc.encode_sk(w2f, dn_name)
    stats = {}
    if check:
        for nm, wf, enc in ((gu_name, w13f, gu_enc), (dn_name, w2f, dn_enc)):
            dec = sqc.decode_sk(enc, nm).reshape(wf.shape)
            stats[nm] = sqc.sqnr_db(wf, dec)
    body = bytearray()
    body += np.ones(INTER, dtype=np.float16).tobytes()  # sq_xd_dn = 1.0 (see module docstring)
    body += gu_enc
    assert len(body) == dn_off_target, (len(body), dn_off_target)
    body += dn_enc
    if len(body) < body_target:
        body += b'\x00' * (body_target - len(body))
    assert len(body) == body_target, (len(body), body_target)
    return slot, bytes(body), stats


def _copy_sf4_expert(task):
    """Worker: verbatim-copy an SF4 expert body, padding to sq10's 4481024-byte size."""
    slot, src_path, sec4_off, src_ent = task
    with open(src_path, 'rb') as f:
        f.seek(sec4_off + src_ent['body_offset'])
        blob = f.read(src_ent['body_bytes'])
    target = 4481024
    assert src_ent['dn_offset'] == 2986000 and len(blob) <= target
    if len(blob) < target:
        blob = blob + b'\x00' * (target - len(blob))
    return slot, blob, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source training .strata (verbatim nvfp4/mxfp8 experts)')
    ap.add_argument('--sq10', default=os.path.expanduser('~/dageno-modelbench/sq10.strata'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--build-tag', default=None)
    ap.add_argument('--check-snr', action='store_true',
                    help='decode-check every re-encoded tensor and report worst/mean SQNR (slow, ~2x time)')
    ap.add_argument('--selftest', action='store_true',
                    help='codec round-trip test on one real expert per codec class; writes no pack')
    args = ap.parse_args()

    print('reading sq10 plan + source index...', flush=True)
    sec3_sq10, sq10ents, sq10man = read_sq10_plan(args.sq10)
    secs, srcents, srcman = read_pack_index(args.src)
    sec4_off = secs[4].file_offset

    # Validate: sq10 plan sizes must match our formulas exactly for every non-SF4 expert
    for i, e in enumerate(sq10ents):
        if e[1] == 15:
            assert (e[6], e[7]) == (4481024, 2986000), (i, e[6], e[7])
            continue
        bb, dno = sk_body_sizes(ID_TO_NAME[e[1]], ID_TO_NAME[e[2]])
        assert (bb, dno) == (e[6], e[7]), (i, ID_TO_NAME[e[1]], ID_TO_NAME[e[2]], bb, dno, e[6], e[7])
    print('sq10 body-size formulas verified on all 3072 entries', flush=True)

    # Source layer codec map: all experts in a layer share one codec
    layer_src_codec = {}
    for li in range(N_PHYS):
        codes = {(srcents[(li, e)]['gu'], srcents[(li, e)]['dn']) for e in range(N_EXP)}
        assert len(codes) == 1, (li, codes)
        layer_src_codec[li] = next(iter(codes))[0]
    print('source layer codecs:', {li: ID_TO_NAME[c] for li, c in sorted(layer_src_codec.items())}, flush=True)

    # Build task list in sq10 slot order
    tasks = []
    copy_tasks = []
    for i, e in enumerate(sq10ents):
        li = i // N_EXP
        eid = e[0]
        src_ent = srcents[(li, eid)]
        if e[1] == 15:
            assert layer_src_codec[li] == 15, f'SF4 target but layer {li} is not nvfp4 in source'
            copy_tasks.append((i, args.src, sec4_off, src_ent))
        else:
            tasks.append((i, args.src, sec4_off, src_ent,
                          ID_TO_NAME[e[1]], ID_TO_NAME[e[2]], args.check_snr))
    print(f'{len(tasks)} experts to re-encode, {len(copy_tasks)} SF4 verbatim copies', flush=True)

    if args.selftest:
        print('SELFTEST: round-trip on first expert per codec class...', flush=True)
        t0 = time.time()
        seen = set()
        sel = []
        for t in tasks:
            key = (t[4], t[5], layer_src_codec[t[0] // N_EXP])
            if key not in seen:
                seen.add(key)
                sel.append(t)
        for t in sel:
            slot, body, stats = _encode_one_expert(t)
            li = slot // N_EXP
            print(f'  slot{slot} (layer {li}, src={ID_TO_NAME[layer_src_codec[li]]}): '
                  + ' '.join(f'{k}={v:.2f}dB' for k, v in sorted(stats.items())), flush=True)
        print(f'selftest done in {time.time()-t0:.1f}s', flush=True)
        return

    # Timing probe: encode 1 expert first to estimate total time
    t0 = time.time()
    _encode_one_expert(tasks[0])
    dt = time.time() - t0
    print(f'encode cost ~{dt:.1f}s/expert -> ETA {dt*len(tasks)/max(1,args.workers)/60:.1f} min '
          f'at {args.workers} workers', flush=True)

    assert not os.path.exists(args.out), f'{args.out} exists; refusing to overwrite (disk is tight)'
    writer = StrataWriter(args.out, profile=PROFILE_TIERED)

    print('copying section 1 (trunk) verbatim...', flush=True)
    s1out = writer.begin_streaming_section(1)
    with open(args.src, 'rb') as f:
        f.seek(secs[1].file_offset)
        remaining = secs[1].byte_length
        while remaining:
            chunk = f.read(min(64 * 1024 * 1024, remaining))
            if not chunk:
                break
            s1out.write(chunk)
            remaining -= len(chunk)
    s1out.finish()

    print('transcoding section 4 (experts)...', flush=True)
    s4 = writer.begin_streaming_section(4)
    t0 = time.time()
    snr_stats = []
    # tasks and copy_tasks are both in slot order; pool.map preserves order, so we can
    # stream bodies straight to disk with only a few in flight (constant RAM).
    copy_iter = iter(copy_tasks)
    next_copy = next(copy_iter, None)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(_encode_one_expert, tasks, chunksize=4)
        done = 0
        for i, e in enumerate(sq10ents):
            if next_copy is not None and next_copy[0] == i:
                slot, body, _ = _copy_sf4_expert(next_copy)
                next_copy = next(copy_iter, None)
            else:
                slot, body, stats = next(results)
                assert slot == i, (slot, i)
                if stats:
                    snr_stats.append(stats)
                done += 1
                if done % 512 == 0:
                    print(f'  {done}/{len(tasks)} experts ({(time.time()-t0)/60:.1f} min)', flush=True)
            assert len(body) == e[6], (i, len(body), e[6])
            s4.write(body)
    assert next_copy is None
    s4.finish()
    print(f'section 4 done in {(time.time()-t0)/60:.1f} min', flush=True)

    writer.write_section_bytes(3, sec3_sq10, flags=1)

    print('copying section 5 verbatim...', flush=True)
    with open(args.src, 'rb') as f:
        f.seek(secs[5].file_offset)
        sec5 = f.read(secs[5].byte_length)
    writer.write_section_bytes(5, sec5)

    sec4_len = sum(e[6] for e in sq10ents)
    man2 = dict(srcman)
    man2['build'] = args.build_tag or (srcman.get('build', 'UNBOUND') + '-SQ10REPACK')
    man2['section4_bytes'] = str(sec4_len)
    man2['code_counts'] = sq10man.get('code_counts')
    man2['requant'] = {
        'mode': 'sq10style-v1',
        'src': os.path.basename(args.src),
        'codec_assignment': 'sq10.strata section3 verbatim (per-layer usage-rank perm + codes)',
        'sq_xd_dn': 'uniform 1.0 fp16 (no calibration data; scale-invariant, see module docstring)',
        'sf4_experts': 'verbatim copies (all 15 sit in nvfp4 source layers)',
    }
    writer.write_manifest(man2)
    writer.finalize()

    if snr_stats:
        worst = {}
        mean = {}
        cnt = {}
        for st in snr_stats:
            for k, v in st.items():
                worst[k] = min(worst.get(k, 1e9), v)
                mean[k] = mean.get(k, 0.0) + v
                cnt[k] = cnt.get(k, 0) + 1
        for k in sorted(worst):
            print(f'SQNR {k}: worst {worst[k]:.2f} dB, mean {mean[k]/max(1,cnt[k]):.2f} dB (n={cnt[k]})', flush=True)
    print('DONE', args.out, f'{os.path.getsize(args.out)/1e9:.2f} GB', flush=True)


if __name__ == '__main__':
    main()
