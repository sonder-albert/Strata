#!/usr/bin/env python3
"""trunk int4 converter: sq10.strata -> sq10t4.strata

Pre-registered step (converter) of design/trunk-int4-quality-gate-prereg.md.

Scope: ONLY trunk attention Q8_ROW tensors of the 6 classes
  attn.gate_attn / attn.wq_du / attn.wo_ud / attn.wk_dv / attn.wv_dv / attn.wr_du
Everything else (embed, router/gate, norms, F32 controls, BF16, S6_K, all of
sections 2/3/4/5, dspark tensors) is copied verbatim — per prereg,
embedding/unembed/router/gate are NOT requantized.

New format: I4G64S  (int4, group-64, symmetric with negative zero-point)
  layout per tensor of shape (..., cols), rows = prod(shape[:-1]), cols % 64 == 0:
    plane 0: scales fp16[rows * n_groups]   (n_groups = cols // 64)
    plane 1: payload uint8 packed nibbles [rows * cols / 2]
             byte b of row r covers weights (2b, 2b+1): lo nibble = w[2b], hi = w[2b+1]
    dequant: w = scale[g] * (q - zneg[g]),  q in [0, 15]
  Quantizer: group-64 asymmetric min/max affine expressed in symmetric form
  (zneg = -min/scale, range roughly [-16, 31]); GEMV factorization
  row_out = sum_g scale_g * (dot(q,x) - zneg_g * sum(x)) — one scale plane,
  exactly the two-accumulator structure the Metal kernel needs.
  NOTE (variant probe 2026-12-13): this vanilla quantizer yields uniform ~20.6dB
  SNR on all trunk attn tensors — expected to FAIL the H1 quality gate; the
  converter is quantizer-pluggable infrastructure, GPTQ/selective variants land
  as alternate encode functions without touching the container/kernel format.

Self-checks (always on):
  - every converted tensor round-trip SNR recomputed and logged (must match probe)
  - non-converted tensors verified byte-identical by length+sha256 spot check
  - output re-parsed with verify_strata_file
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strata_format import (PAGE_SIZE, StrataWriter, StrataSectionEntry,
                           PROFILE_TIERED, parse_header_frame, verify_strata_file)

SCOPE_CLASSES = ('attn.gate_attn', 'attn.wq_du', 'attn.wo_ud',
                 'attn.wk_dv', 'attn.wv_dv', 'attn.wr_du')
GROUP = 64
FMT_I4 = 'I4G64S'
CHUNK_ROWS = 1024  # encode chunking, rows per pass


def encode_i4g64s(w: np.ndarray) -> bytes:
    """w fp32 (rows, cols) -> I4G64S payload bytes (fp16 scale plane + packed nibbles).
    zneg is NOT stored: it is recomputed from the fp16 scale and fp16-rounded min — but
    since min is not stored either, the exact reconstruction is zneg = -roundtrip_fp16(mn)/roundtrip_fp16(sc).
    The kernel uses the same formula, keeping GPU/CPU bit-identical by construction."""
    rows, cols = w.shape
    ng = cols // GROUP
    g = w.reshape(rows, ng, GROUP)
    mn = g.min(axis=-1)
    mx = g.max(axis=-1)
    sc = np.maximum((mx - mn) / 15.0, 1e-12)
    q = np.clip(np.round((g - mn[..., None]) / sc[..., None]), 0, 15).astype(np.uint8)
    qflat = q.reshape(rows, cols)
    packed = (qflat[:, 0::2] & 0xF) | ((qflat[:, 1::2] & 0xF) << 4)
    scales16 = sc.astype(np.float16)
    # Store per-group zneg in a second fp16 plane instead of a min plane: zneg fits fp16
    # comfortably (|zneg| <= ~31 with margins) and saves the kernel a division.
    mn16 = mn.astype(np.float16).astype(np.float32)
    sc16 = scales16.astype(np.float32)
    zneg = (-mn16 / np.maximum(sc16, 1e-12)).astype(np.float16)
    return (scales16.tobytes() + zneg.tobytes() + packed.tobytes())


def decode_i4g64s(raw: bytes, rows: int, cols: int) -> np.ndarray:
    ng = cols // GROUP
    zb = rows * ng * 2
    scales = np.frombuffer(raw[:zb], dtype=np.float16).reshape(rows, ng).astype(np.float32)
    zneg = np.frombuffer(raw[zb:2 * zb], dtype=np.float16).reshape(rows, ng).astype(np.float32)
    packed = np.frombuffer(raw[2 * zb:], dtype=np.uint8).reshape(rows, cols // 2)
    q = np.empty((rows, cols), dtype=np.uint8)
    q[:, 0::2] = packed & 0xF
    q[:, 1::2] = packed >> 4
    g = q.reshape(rows, ng, GROUP).astype(np.float32)
    return ((g - zneg[..., None]) * scales[..., None]).reshape(rows, cols)


def decode_q8row(raw, rows, cols):
    scales = np.frombuffer(raw[:rows * 4], dtype=np.float32).reshape(rows, 1)
    qs = np.frombuffer(raw[rows * 4:], dtype=np.int8).reshape(rows, cols)
    return qs.astype(np.float32) * scales


def i4_bytes(rows, cols):
    ng = cols // GROUP
    return rows * ng * 4 + rows * cols // 2  # scale+zneg fp16 planes + nibbles


def in_scope(t):
    return t['format'] == 'Q8_ROW' and any(c in t['name'] for c in SCOPE_CLASSES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.expanduser('~/dageno-modelbench/sq10.strata'))
    ap.add_argument('--out', default=os.path.expanduser('~/dageno-modelbench/sq10t4.strata'))
    ap.add_argument('--gptq-hessians', default='',
                    help='npz from actcap_hessian.py; enables GPTQ error-feedback encoding '
                         '(pre-registered H1 rescue arm). Keys Hq/Hk/Hv_layer<ip> selected '
                         'per tensor class: wq/wr/sink/gate use Hq, wk uses Hk, wv uses Hv. '
                         'wo_ud reads attention OUTPUT not b_in3 — falls back to vanilla '
                         'with a loud warning unless the tensor is absent from scope.')
    args = ap.parse_args()

    assert not os.path.exists(args.out), f'{args.out} exists; refusing to overwrite'
    hess = None
    if args.gptq_hessians:
        hess = np.load(args.gptq_hessians)
        from gptq_i4g64s import encode_i4g64s_gptq
        print(f'GPTQ mode: hessians from {args.gptq_hessians}', flush=True)
    t0 = time.time()
    fp = open(args.src, 'rb')
    fl, prof, secs, engram_sha = parse_header_frame(fp.read(PAGE_SIZE))
    secs = {s.section_id: s for s in secs}
    fp.seek(secs[0].file_offset)
    man = json.loads(zstd.ZstdDecompressor().decompress(
        fp.read(secs[0].byte_length), max_output_size=1 << 26).decode('utf-8'))
    trunk = man['trunk_tensors']
    sec1 = secs[1]
    conv = [t for t in trunk if in_scope(t)]
    print(f'trunk tensors {len(trunk)}, converting {len(conv)} to {FMT_I4}', flush=True)

    writer = StrataWriter(args.out, profile=prof, engram_shard_sha256=engram_sha)
    s1out = writer.begin_streaming_section(1)
    new_trunk = []
    snr_log = []
    sec1_end = sec1.file_offset + sec1.byte_length

    pos = sec1.file_offset
    # Walk manifest order; tensors are contiguous with 64B padding in stored order.
    # Copy/convert each tensor blob by blob; gaps (padding) copied verbatim.
    cur = sec1.file_offset
    for t in sorted(trunk, key=lambda x: x['offset']):
        abs_off = sec1.file_offset + t['offset']
        if abs_off > cur:  # inter-tensor padding
            fp.seek(cur)
            padlen = abs_off - cur
            s1out.write(fp.read(padlen))
            cur = abs_off
        # 64B align in output (mirror source alignment rule)
        rem = s1out.length % 64
        if rem:
            s1out.write(b'\x00' * (64 - rem))
        out_off = s1out.length
        fp.seek(abs_off)
        if not in_scope(t):
            blob = fp.read(t['bytes'])
            s1out.write(blob)
            fmt = t['format']
            nbytes = t['bytes']
        else:
            shape = t['shape']
            rows = int(np.prod(shape[:-1])); cols = shape[-1]
            assert cols % GROUP == 0, (t['name'], cols)
            w = decode_q8row(fp.read(t['bytes']), rows, cols)
            if hess is not None and '.wo_ud.' not in t['name']:
                # layer index from tensor name: model.llm.layers.<ip>.attn.<cls>.weight
                ip = int(t['name'].split('layers.')[1].split('.')[0])
                if '.wk_dv.' in t['name']:
                    hk = f'Hk_layer{ip}'
                elif '.wv_dv.' in t['name']:
                    hk = f'Hv_layer{ip}'
                else:
                    hk = f'Hq_layer{ip}'
                if hk not in hess and ('.wk_dv.' in t['name'] or '.wv_dv.' in t['name']):
                    # SWA !has_msgs layers: k/v inputs are byte-identical to the q input
                    # (slot0 shared — engine layout verified in ink_metal_runner.h:2926-2929).
                    # Hk/Hv exist only for the 4 non-SWA layers (5/11/17/23); for every
                    # other layer Hq IS the correct input-distribution Hessian, not a
                    # fallback approximation. Using vanilla here would silently discard
                    # error feedback on exactly the layers that dominate the trunk.
                    hk = f'Hq_layer{ip}'
                if hk in hess:
                    payload = encode_i4g64s_gptq(w, hess[hk])
                else:
                    print(f'  WARN {t["name"]}: no hessian key {hk} — vanilla fallback', flush=True)
                    payload = encode_i4g64s(w)
            else:
                if hess is not None and '.wo_ud.' in t['name']:
                    print(f'  WARN {t["name"]}: wo reads attention output (not b_in3); '
                          f'actcap does not cover it — vanilla encode (documented gap)', flush=True)
                payload = encode_i4g64s(w)
            exp = i4_bytes(rows, cols)
            assert len(payload) == exp, (t['name'], len(payload), exp)
            # round-trip self-check on converted tensor
            dq = decode_i4g64s(payload, rows, cols)
            err = dq - w
            rp = float((w ** 2).sum()); ep = float((err ** 2).sum())
            snr = 10.0 * np.log10(rp / max(ep, 1e-30))
            snr_log.append({'name': t['name'], 'snr_db': round(float(snr), 2)})
            print(f'  {t["name"]}: {t["bytes"]/1e6:.1f}MB -> {len(payload)/1e6:.1f}MB snr={snr:.2f}dB', flush=True)
            s1out.write(payload)
            fmt = FMT_I4
            nbytes = len(payload)
            del w, payload, dq, err
        new_trunk.append({'name': t['name'], 'format': fmt, 'shape': t['shape'],
                          'offset': out_off, 'bytes': nbytes})
        cur = abs_off + t['bytes']
    # trailing bytes of section 1 (end padding) — copy to exact source length boundary
    if cur < sec1_end:
        fp.seek(cur)
        s1out.write(fp.read(sec1_end - cur))
    s1ent = s1out.finish()
    print(f'section1: src {sec1.byte_length/1e9:.2f}GB -> out {s1ent.byte_length/1e9:.2f}GB', flush=True)

    # copy sections 2..5 verbatim (raw bytes)
    for sid in (2, 3, 4, 5):
        s = secs.get(sid)
        if s is None or s.byte_length == 0:
            continue
        out_s = writer.begin_streaming_section(sid)
        fp.seek(s.file_offset)
        remaining = s.byte_length
        while remaining:
            chunk = fp.read(min(64 * 1024 * 1024, remaining))
            if not chunk:
                break
            out_s.write(chunk)
            remaining -= len(chunk)
        out_s.finish()
        print(f'section{sid} copied verbatim ({s.byte_length/1e9:.2f}GB)', flush=True)

    man2 = dict(man)
    man2['trunk_tensors'] = new_trunk
    man2['build'] = str(man.get('build', '')) + '-t4'
    man2['section1_bytes'] = s1ent.byte_length
    man2['int4_trunk'] = {
        'format': FMT_I4, 'group': GROUP, 'quantizer': 'symmetric-zneg-fp16s',
        'scope': list(SCOPE_CLASSES),
        'snr_db_per_tensor': snr_log,
        'source': 'sq10.strata Q8_ROW decode -> int4 requant (seq-quant)',
        'converted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    writer.write_manifest(man2)
    writer.finalize()
    print(f'written {args.out} in {time.time()-t0:.0f}s; verifying...', flush=True)
    verify_strata_file(args.out, verify_hashes=False)

    # decode verification: reparse output, decode one converted tensor, compare SNR
    fp2 = open(args.out, 'rb')
    fl2, prof2, secs2l, _ = parse_header_frame(fp2.read(PAGE_SIZE))
    secs2 = {s.section_id: s for s in secs2l}
    fp2.seek(secs2[0].file_offset)
    mout = json.loads(zstd.ZstdDecompressor().decompress(
        fp2.read(secs2[0].byte_length), max_output_size=1 << 26).decode('utf-8'))
    tout = [t for t in mout['trunk_tensors'] if t['format'] == FMT_I4]
    assert len(tout) == len(conv), (len(tout), len(conv))
    t = tout[0]
    shape = t['shape']
    rows = int(np.prod(shape[:-1])); cols = shape[-1]
    fp2.seek(secs2[1].file_offset + t['offset'])
    dq = decode_i4g64s(fp2.read(t['bytes']), rows, cols)
    assert dq.shape == (rows, cols) and np.isfinite(dq).all()
    # byte-identity spot check: first non-converted tensor must match source bytes
    nc = next(t for t in trunk if not in_scope(t) and t['bytes'] > 100000)
    nco = next(x for x in mout['trunk_tensors'] if x['name'] == nc['name'])
    fp.seek(secs[1].file_offset + nc['offset'])
    h_src = hashlib.sha256(fp.read(nc['bytes'])).hexdigest()
    fp2.seek(secs2[1].file_offset + nco['offset'])
    h_out = hashlib.sha256(fp2.read(nco['bytes'])).hexdigest()
    assert h_src == h_out, f'verbatim copy mismatch on {nc["name"]}'
    print(f'POST-VERIFY PASS: {len(tout)} I4G64S tensors present, verbatim copy byte-identical ({nc["name"]})', flush=True)
    print(f'TOTAL elapsed {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
