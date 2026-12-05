#!/usr/bin/env python3
"""Pack Inkling-2-Mini-Unbound (HF nvfp4/mxfp8 checkpoint) into a .strata v1.1 production pack.

Layout derived empirically from sq10.strata + engine sources (verified 2026-11-29):
  Section 0 (EOF): zstd-compressed JSON manifest (no 4KiB inner frame)
  Section 1: trunk tensors, name-sorted, 64B-aligned. Formats:
      attn projections (wq_du/wk_dv/wv_dv/wr_du/wo_ud/gate_attn) + embed.weight -> Q8_ROW
      unembed.weight -> S6_K
      everything else -> F32 (bf16 sources widened)
      then dspark_tensors from mtp.safetensors (S5_K matmuls, Q8_ROW q/k/v-ish? copied verbatim from sq10 when bytes match, else encoded)
  Section 3: 3072 x 32B StrataExpertEntry (layer-major) + 3072 x u16 vram_load_order (3x loop-weighted), flags=1
  Section 4: contiguous expert bodies:
      nvfp4 layers: [16B hdr: a13,d13,a2,d2][w13 U8][s13 F8][w2 U8][s2 F8] - verbatim copies, zero requant
      mxfp8 layers: [w13 F8][s13 U8][w2 F8][s2 U8] - verbatim, MX8 codec
  Section 5: copied verbatim from sq10.strata (golden codec selfcheck)

NOTE: trunk attention Q8_ROW encode is the SQ-10-equivalent lossy step (q8 44dB SNR).
"""
import argparse
import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
import zstandard as zstd
from strata_format import PAGE_SIZE, StrataWriter, PROFILE_TIERED, align4k
import importlib.util
spec = importlib.util.spec_from_file_location(
    'sq_codecs', '/Users/sonder/dageno-modelbench/strata-fork/tools/squant/codecs.py')
sqc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sqc)

E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def read_st_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != '__metadata__'}, 8 + n


def bf16_to_f32(buf):
    u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def q8row_encode(w2d):
    """w2d float32 [N, K] -> [N f32 scales][N*K int8]"""
    N, K = w2d.shape
    amax = np.abs(w2d).max(axis=1)
    scales = (amax / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    inv = 1.0 / scales
    q = np.clip(np.rint(w2d * inv[:, None]), -127, 127).astype(np.int8)
    return scales.tobytes() + q.tobytes()


def load_tensor_f32(path, base, meta):
    begin, end = meta['data_offsets']
    raw = np.memmap(path, dtype=np.uint8, mode='r', offset=base + begin, shape=(end - begin,))
    dt = meta['dtype']
    shape = meta['shape']
    if dt == 'BF16':
        return bf16_to_f32(raw).reshape(shape).astype(np.float32)
    if dt == 'F32':
        return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(shape)
    if dt == 'F16':
        return np.frombuffer(raw.tobytes(), dtype=np.float16).reshape(shape).astype(np.float32)
    raise ValueError(f'cannot widen dtype {dt} for {meta}')


def raw_bytes(path, base, meta):
    begin, end = meta['data_offsets']
    with open(path, 'rb') as f:
        f.seek(base + begin)
        return f.read(end - begin)


_E4M3_MAG = None

def _e4m3_table():
    global _E4M3_MAG
    if _E4M3_MAG is not None:
        return _E4M3_MAG
    lut = np.zeros(256, dtype=np.float32)
    for i in range(256):
        sign = -1.0 if (i & 0x80) else 1.0
        exp = (i >> 3) & 0xF
        mant = i & 0x7
        if exp == 0:
            val = mant / 8.0 * 2.0 ** (-6)
        elif exp == 0xF and mant == 7:
            val = 448.0  # treat nan-code as max for encode clamp purposes
        else:
            val = (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        lut[i] = sign * val
    _E4M3_MAG = lut
    return lut


def nvfp4_dequant_rows(codes, scales_u8, outer, rows, kc, ks):
    """codes: bytes for all rows of one expert; returns fp32 [rows, kc*2]."""
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    e4 = _e4m3_table()
    # vectorized over all rows: unpack nibbles for every row at once
    cm = np.frombuffer(codes, dtype=np.uint8).reshape(rows, kc)
    lo = lut[(cm & 0xF).astype(np.intp)]            # [rows, kc]
    hi = lut[(cm >> 4).astype(np.intp)]             # [rows, kc]
    w = np.empty((rows, kc * 2), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sm = e4[np.frombuffer(scales_u8, dtype=np.uint8).reshape(rows, ks).astype(np.intp)]
    out = (w.reshape(rows, ks, 16) * sm[:, :, None] * outer).reshape(rows, kc * 2)
    return out


def mx8_encode_rows(w):
    """w fp32 [rows, K] (K%32==0) -> (w_bytes uint8, scale_bytes uint8).
    e8m0 scale per 32-block: 2^(e-127) with e = ceil(log2(maxabs/448)) + 127,
    clamped to [0, 254]; elements nearest fp8-e4m3, clamped to +-448."""
    e4 = _e4m3_table()
    rows, K = w.shape
    nb = K // 32
    wb = w.reshape(rows, nb, 32)
    maxabs = np.abs(wb).max(axis=2)
    with np.errstate(divide='ignore'):
        e = np.ceil(np.log2(np.maximum(maxabs, 1e-30) / 448.0)) + 127.0
    e = np.clip(e, 0.0, 254.0)
    sc = np.power(2.0, e - 127.0)
    x = wb / sc[:, :, None]
    # nearest fp8 e4m3 per element (searchsorted on positive magnitudes)
    pos = e4[:128].copy()  # byte values 0x00-0x7F are the non-negative magnitudes, monotonic
    idx = np.searchsorted(pos, np.abs(x))
    idx_hi = np.clip(idx, 0, len(pos) - 1)
    idx_lo = np.clip(idx - 1, 0, len(pos) - 1)
    choose_hi = (pos[idx_hi] - np.abs(x)) < (np.abs(x) - pos[idx_lo])
    mag = np.where(choose_hi, idx_hi, idx_lo)
    signbit = (x < 0).astype(np.uint8) << 7
    # encode magnitude index back into e4m3 byte: positive entries in pos are
    # exactly the first 128 entries of the table (sign=+).
    enc = (signbit | mag.astype(np.uint8)).astype(np.uint8)
    return enc.reshape(rows, K).tobytes(), e.astype(np.uint8).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf', default=os.path.expanduser('~/dageno-modelbench/hf-unbound'))
    ap.add_argument('--sq10', default=os.path.expanduser('~/dageno-modelbench/sq10.strata'))
    ap.add_argument('--out', default=os.path.expanduser('~/dageno-modelbench/unbound-v3-sq10.strata'))
    ap.add_argument('--trunk', default='q8', choices=['q8', 'bf16'])
    ap.add_argument('--expert-src', default=None,
                    help='HF dir for expert weights (default: same as --hf). '
                         'Enables cross packs: --hf hf-unbound --expert-src hf-orig etc.')
    ap.add_argument('--mtp-src', default=None,
                    help='dir containing mtp.safetensors to use instead of <hf>/mtp.safetensors '
                         '(e.g. kaggle-out/inkling-dspark-distill for the distilled dspark). '
                         'When given, dspark tensors are re-encoded from BF16 into the sq10 pack '
                         'formats instead of copying verbatim blobs.')
    ap.add_argument('--build-tag', default='UNBOUND-V3-NVFP4')
    ap.add_argument('--requant-mx8', action='store_true',
                    help='dequantize nvfp4 expert layers and re-encode them as MX8 (8-bit fp8, '
                         'near-lossless). Tests the nvfp4-noise hypothesis and yields a '
                         'production-viable fallback pack if nvfp4 noise is the regression cause.')
    args = ap.parse_args()

    src = os.path.join(args.hf, 'model-00001-of-00001.safetensors')
    mtp = os.path.join(args.mtp_src or args.hf, 'mtp.safetensors')
    print('reading headers...', flush=True)
    real, base = read_st_header(src)
    mtp_real, mtp_base = read_st_header(mtp)
    # expert source may differ from the trunk source (cross packs)
    xsrc_dir = args.expert_src or args.hf
    xsrc = os.path.join(xsrc_dir, 'model-00001-of-00001.safetensors')
    xreal, xbase = read_st_header(xsrc)
    print(f'expert source: {xsrc}', flush=True)

    # sq10 manifest + sections 5 bytes + dspark blobs
    with open(args.sq10, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        secs = []
        for i in range(6):
            e = struct.unpack_from('<QQ32sIIQ', frame[0x10 + i * 64:0x10 + (i + 1) * 64])
            secs.append(dict(off=e[0], len=e[1], sid=e[3], flags=e[4]))
        f.seek(secs[0]['off'])
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]['len']), max_output_size=256 * 1024 * 1024))
        f.seek(secs[5]['off'])
        sec5 = f.read(secs[5]['len'])
        sec1_off = secs[1]['off']
        trunk_old = man['trunk_tensors']
        dsp_old = man['dspark_tensors']
        # preload dspark raw blobs (they are bit-identical mtp weights, encoded)
        dsp_blobs = {}
        for d in dsp_old:
            f.seek(sec1_off + d['offset'])
            dsp_blobs[d['name']] = (f.read(d['bytes']), d['format'])

    print('building section 1 (trunk)...', flush=True)
    # collect LLM trunk tensor names = non-visual, non-expert
    names = sorted(
        k for k in real
        if not k.startswith('model.visual.') and '.mlp.experts.' not in k)
    Q8_SUBSTR = ('.attn.wq_du.', '.attn.wk_dv.', '.attn.wv_dv.', '.attn.wr_du.',
                 '.attn.wo_ud.', '.attn.gate_attn.')

    def is_bf16x_target(k):
        # controllers.* (48 down_weight + 96 gain/forget_weight across the 12 core
        # layers) and the per-layer router mlp.gate.weight. In every Inkling HF
        # checkpoint these are native BF16; the SQ10 transcode widened them to F32,
        # doubling their per-token DRAM stream (~113 MB/token lossless subset).
        # BF16X == the raw bf16 payload (verbatim copy = exact inverse of widening),
        # consumed by the engine's exact-order BF16W kernels (commit 0d627c978),
        # bit-identical to reading the widened F32 by construction.
        return ('controllers.' in k and k.endswith('_weight')) or \
               (k.startswith('model.llm.layers.') and k.endswith('.mlp.gate.weight'))

    trunk_entries = []
    blobs = []
    offset = 0

    def push_blob(name, fmt, shape, blob):
        nonlocal offset
        pad = (64 - offset % 64) % 64
        if pad:
            blobs.append(b'\x00' * pad)
            offset += pad
        blobs.append(blob)
        trunk_entries.append({'name': name, 'format': fmt, 'shape': shape,
                              'offset': offset, 'bytes': len(blob)})
        offset += len(blob)

    for i, k in enumerate(names):
        meta = real[k]
        shape = meta['shape']
        if i % 100 == 0:
            print(f'  trunk {i}/{len(names)} {k}', flush=True)
        if args.trunk == 'q8' and (any(s in k for s in Q8_SUBSTR) or k == 'model.llm.embed.weight'):
            w = load_tensor_f32(src, base, meta)
            assert len(shape) == 2, k
            blob = q8row_encode(w.reshape(shape[0], -1))
            push_blob(k, 'Q8_ROW', shape, blob)
            del w
        elif k == 'model.llm.unembed.weight':
            w = load_tensor_f32(src, base, meta)
            blob = sqc.encode_sk(w.reshape(shape[0], -1).astype(np.float32), 'S6_K')
            push_blob(k, 'S6_K', shape, blob)
            del w
        elif is_bf16x_target(k) and meta['dtype'] == 'BF16':
            # Raw bf16 payload, verbatim bytes. Widening it back yields exactly the
            # F32 the legacy path would have stored -> lossless restoration of the
            # native format. F32-sourced targets (already-scale-calibrated trunks)
            # deliberately fall through to verbatim F32: no lossy narrowing by default.
            push_blob(k, 'BF16X', shape, raw_bytes(src, base, meta))
        else:
            if meta['dtype'] == 'F32':
                blob = raw_bytes(src, base, meta)
            else:
                w = load_tensor_f32(src, base, meta)
                blob = w.astype(np.float32).tobytes()
            push_blob(k, 'F32', shape, blob)

    # dspark: copy verbatim blobs from sq10 (mtp.safetensors sha256-identical),
    # or re-encode from the (possibly distilled) BF16 mtp source when --mtp-src is given.
    dsp_entries = []
    reencode_dspark = args.mtp_src is not None
    print(('re-encoding' if reencode_dspark else 'copying') + ' dspark section...', flush=True)
    for d in dsp_old:
        if reencode_dspark:
            short = d['name'][len('dspark.'):]
            meta = mtp_real[short]
            assert meta['shape'] == d['shape'], (d['name'], meta['shape'], d['shape'])
            w = load_tensor_f32(mtp, mtp_base, meta)
            fmt = dsp_blobs[d['name']][1]
            if fmt == 'F32':
                blob = w.astype(np.float32).tobytes()
            elif fmt == 'Q8_ROW':
                blob = q8row_encode(w.reshape(d['shape'][0], -1))
            elif fmt == 'S5_K':
                blob = sqc.encode_sk(w.reshape(d['shape'][0], -1).astype(np.float32), 'S5_K')
            else:
                raise ValueError(f'unhandled dspark format {fmt} for {d["name"]}')
            del w
        else:
            blob, fmt = dsp_blobs[d['name']]
        pad = (64 - offset % 64) % 64
        if pad:
            blobs.append(b'\x00' * pad)
            offset += pad
        blobs.append(blob)
        dsp_entries.append({'name': d['name'], 'format': fmt, 'shape': d['shape'],
                            'offset': offset, 'bytes': len(blob)})
        offset += len(blob)

    sec1_len = offset
    print(f'section1 bytes: {sec1_len}', flush=True)

    print('building expert directory + bodies...', flush=True)
    n_phys, n_exp = 24, 128
    core_start, core_end = 6, 18
    entries = []
    vram = []
    body_chunks = []
    body_off = 0

    def expert_meta(li, proj):
        return xreal[f'model.llm.layers.{li}.mlp.experts.{proj}_weight'], \
               xreal[f'model.llm.layers.{li}.mlp.experts.{proj}_weight_scale']

    per_layer = {}
    for li in range(n_phys):
        w13, s13 = expert_meta(li, 'w13')
        w2, s2 = expert_meta(li, 'w2')
        is_nvfp4 = f'model.llm.layers.{li}.mlp.experts.w13_weight_amax' in xreal
        w13b = (w13['data_offsets'][1] - w13['data_offsets'][0]) // n_exp
        s13b = (s13['data_offsets'][1] - s13['data_offsets'][0]) // n_exp
        w2b = (w2['data_offsets'][1] - w2['data_offsets'][0]) // n_exp
        s2b = (s2['data_offsets'][1] - s2['data_offsets'][0]) // n_exp
        if is_nvfp4 and args.requant_mx8:
            # requantized to MX8 layout: [w13 1B/elem][s13][w2][s2], no 16B header
            w13b_mx = 2304 * 2304
            s13b_mx = 2304 * 72
            w2b_mx = 2304 * 1152
            s2b_mx = 2304 * 36
            dn_off = w13b_mx + s13b_mx
            body_bytes = dn_off + w2b_mx + s2b_mx
            code = 16
            # requant must dequantize first, so the nvfp4 outer scales ARE needed
            a13 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w13_weight_amax'])
            d13 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w13_weight_outer_scale_denominator'])
            a2 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w2_weight_amax'])
            d2 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w2_weight_outer_scale_denominator'])
            a13f = np.frombuffer(a13, dtype=np.float32)
            d13f = float(np.frombuffer(d13, dtype=np.float32)[0])
            a2f = np.frombuffer(a2, dtype=np.float32)
            d2f = float(np.frombuffer(d2, dtype=np.float32)[0])
            per_layer[li] = dict(is_nvfp4=is_nvfp4, dn_off=dn_off, body_bytes=body_bytes,
                                 w13b=w13b, s13b=s13b, w2b=w2b, s2b=s2b,
                                 a13f=a13f, d13f=d13f, a2f=a2f, d2f=d2f, code=code,
                                 w13=w13, s13=s13, w2=w2, s2=s2)
            continue
        if is_nvfp4:
            dn_off = 16 + w13b + s13b
            body_bytes = dn_off + w2b + s2b
            a13 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w13_weight_amax'])
            d13 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w13_weight_outer_scale_denominator'])
            a2 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w2_weight_amax'])
            d2 = raw_bytes(xsrc, xbase, xreal[f'model.llm.layers.{li}.mlp.experts.w2_weight_outer_scale_denominator'])
            a13f = np.frombuffer(a13, dtype=np.float32)
            d13f = float(np.frombuffer(d13, dtype=np.float32)[0])
            a2f = np.frombuffer(a2, dtype=np.float32)
            d2f = float(np.frombuffer(d2, dtype=np.float32)[0])
            code = 15  # SF4
        else:
            dn_off = w13b + s13b
            body_bytes = dn_off + w2b + s2b
            a13f = d13f = a2f = d2f = None
            code = 16  # MX8
        per_layer[li] = dict(is_nvfp4=is_nvfp4, dn_off=dn_off, body_bytes=body_bytes,
                             w13b=w13b, s13b=s13b, w2b=w2b, s2b=s2b,
                             a13f=a13f, d13f=d13f, a2f=a2f, d2f=d2f, code=code,
                             w13=w13, s13=s13, w2=w2, s2=s2)

    fsrc = open(xsrc, 'rb')
    for li in range(n_phys):
        pl = per_layer[li]
        for e in range(n_exp):
            entries.append(struct.pack('<HBBHHQIIII',
                                       e, pl['code'], pl['code'], 0, 0,
                                       body_off, pl['body_bytes'], pl['dn_off'], 0, 0))
            body_off += pl['body_bytes']
    sec4_len = body_off
    print(f'section4 bytes: {sec4_len} ({sec4_len/1e9:.2f} GB)', flush=True)

    # vram order: 3x loop weighted, core first
    for il in list(range(core_start, core_end)) + list(range(0, core_start)) + list(range(core_end, n_phys)):
        for e in range(n_exp):
            vram.append(struct.pack('<H', il * n_exp + e))
    assert len(entries) == n_phys * n_exp and len(vram) == n_phys * n_exp

    # write everything with StrataWriter
    print('writing .strata...', flush=True)
    writer = StrataWriter(args.out, profile=PROFILE_TIERED)
    s1 = writer.begin_streaming_section(1)
    for b in blobs:
        s1.write(b)
    s1.finish()

    # section 3: entries + vram order, flags=1
    sec3 = b''.join(entries) + b''.join(vram)
    writer.write_section_bytes(3, sec3, flags=1)

    # section 4: stream expert bodies layer by layer
    s4 = writer.begin_streaming_section(4)
    for li in range(n_phys):
        pl = per_layer[li]
        # precompute file offsets
        w13_beg = xbase + pl['w13']['data_offsets'][0]
        s13_beg = xbase + pl['s13']['data_offsets'][0]
        w2_beg = xbase + pl['w2']['data_offsets'][0]
        s2_beg = xbase + pl['s2']['data_offsets'][0]
        for e in range(n_exp):
            parts = []
            if pl['is_nvfp4'] and args.requant_mx8:
                # dequantize nvfp4 -> fp32 -> re-encode as MX8 (near-lossless)
                a13 = float(pl['a13f'][e]); d13 = pl['d13f']
                a2 = float(pl['a2f'][e]); d2 = pl['d2f']
                fsrc.seek(w13_beg + e * pl['w13b']); w13c = np.frombuffer(fsrc.read(pl['w13b']), dtype=np.uint8)
                fsrc.seek(s13_beg + e * pl['s13b']); s13c = np.frombuffer(fsrc.read(pl['s13b']), dtype=np.uint8)
                w13f = nvfp4_dequant_rows(w13c, s13c, a13 / d13, 2304, 1152, 144)
                ew13, es13 = mx8_encode_rows(w13f)
                parts.append(ew13); parts.append(es13)
                fsrc.seek(w2_beg + e * pl['w2b']); w2c = np.frombuffer(fsrc.read(pl['w2b']), dtype=np.uint8)
                fsrc.seek(s2_beg + e * pl['s2b']); s2c = np.frombuffer(fsrc.read(pl['s2b']), dtype=np.uint8)
                w2f = nvfp4_dequant_rows(w2c, s2c, a2 / d2, 2304, 576, 72)
                ew2, es2 = mx8_encode_rows(w2f)
                parts.append(ew2); parts.append(es2)
            else:
                if pl['is_nvfp4']:
                    parts.append(struct.pack('<4f', float(pl['a13f'][e]), pl['d13f'],
                                             float(pl['a2f'][e]), pl['d2f']))
                for beg, sz in ((w13_beg, pl['w13b']), (s13_beg, pl['s13b']),
                                (w2_beg, pl['w2b']), (s2_beg, pl['s2b'])):
                    fsrc.seek(beg + e * sz)
                    parts.append(fsrc.read(sz))
            s4.write(b''.join(parts))
        print(f'  experts layer {li} done ({pl["code"]})', flush=True)
    s4.finish()

    writer.write_section_bytes(5, sec5)

    # manifest
    man2 = dict(man)
    man2['build'] = args.build_tag
    man2['trunk_tensors'] = trunk_entries
    man2['dspark_tensors'] = dsp_entries
    man2['section1_bytes'] = str(sec1_len)
    man2['section4_bytes'] = str(sec4_len)
    cc = {}
    for li in range(n_phys):
        c = per_layer[li]['code']
        nm = 'SF4+SF4' if c == 15 else 'MX8+MX8'
        cc[nm] = cc.get(nm, 0) + n_exp
    man2['code_counts'] = cc
    writer.write_manifest(man2)
    writer.finalize()
    print('DONE', args.out, flush=True)


if __name__ == '__main__':
    main()
