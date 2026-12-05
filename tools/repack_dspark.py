#!/usr/bin/env python3
"""Repack an existing .strata pack with a different dspark (MTP) weight set.

Copies every section verbatim from the source pack EXCEPT section 1, which is
rebuilt with the trunk tensors copied verbatim and the dspark tensors re-encoded
from a BF16 mtp.safetensors into the pack's original formats
(S5_K matmuls, Q8_ROW markov/rnn, F32 norms/fuse).

Cheap: no expert dequant/requant, section 4 (25 GB) is a streaming copy.
Use for dspark-distill activation: --src sq10.strata --mtp-src kaggle-out/inkling-dspark-distill
"""
import argparse, json, os, struct, sys
import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
import zstandard as zstd
from strata_format import StrataWriter, PROFILE_TIERED, PAGE_SIZE
import importlib.util
spec = importlib.util.spec_from_file_location(
    'sq_codecs', '/Users/sonder/dageno-modelbench/strata-fork/tools/squant/codecs.py')
sqc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sqc)


def read_st_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != '__metadata__'}, 8 + n


def bf16_to_f32(buf):
    u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def load_tensor_f32(path, base, meta):
    begin, end = meta['data_offsets']
    raw = np.memmap(path, dtype=np.uint8, mode='r', offset=base + begin, shape=(end - begin,))
    dt = meta['dtype']
    shape = meta['shape']
    if dt == 'BF16':
        return bf16_to_f32(raw).reshape(shape).astype(np.float32)
    if dt == 'F32':
        return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(shape)
    raise ValueError(f'cannot widen dtype {dt}')


def q8row_encode(w2d):
    N, K = w2d.shape
    amax = np.abs(w2d).max(axis=1)
    scales = (amax / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    inv = 1.0 / scales
    q = np.clip(np.rint(w2d * inv[:, None]), -127, 127).astype(np.int8)
    return scales.tobytes() + q.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.expanduser('~/dageno-modelbench/sq10.strata'))
    ap.add_argument('--mtp', default=os.path.expanduser('~/dageno-modelbench/kaggle-out/inkling-dspark-distill/mtp_ft.safetensors'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--build-tag', default=None)
    args = ap.parse_args()

    # --- read source pack structure
    with open(args.src, 'rb') as f:
        frame = f.read(PAGE_SIZE)
        secs = []
        for i in range(6):
            e = struct.unpack_from('<QQ32sIIQ', frame[0x10 + i * 64:0x10 + (i + 1) * 64])
            secs.append(dict(off=e[0], len=e[1], sid=e[3], flags=e[4]))
        f.seek(secs[0]['off'])
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]['len']), max_output_size=256 * 1024 * 1024))
        sec1_off = secs[1]['off']

    trunk_old = man['trunk_tensors']
    dsp_old = man['dspark_tensors']
    mtp_real, mtp_base = read_st_header(args.mtp)

    # --- build new section 1 in memory (trunk blobs verbatim + re-encoded dspark)
    print('rebuilding section 1...', flush=True)
    blobs = []
    offset = 0
    trunk_entries = []
    dsp_entries = []

    def push(entries, name, fmt, shape, blob):
        nonlocal offset
        pad = (64 - offset % 64) % 64
        if pad:
            blobs.append(b'\x00' * pad)
            offset += pad
        blobs.append(blob)
        entries.append({'name': name, 'format': fmt, 'shape': shape,
                        'offset': offset, 'bytes': len(blob)})
        offset += len(blob)

    with open(args.src, 'rb') as f:
        for d in trunk_old:
            f.seek(sec1_off + d['offset'])
            push(trunk_entries, d['name'], d['format'], d['shape'], f.read(d['bytes']))
        for d in dsp_old:
            short = d['name'][len('dspark.'):]
            meta = mtp_real[short]
            assert meta['shape'] == d['shape'], (d['name'], meta['shape'], d['shape'])
            w = load_tensor_f32(args.mtp, mtp_base, meta)
            fmt = d['format']
            if fmt == 'F32':
                blob = w.astype(np.float32).tobytes()
            elif fmt == 'Q8_ROW':
                blob = q8row_encode(w.reshape(d['shape'][0], -1))
            elif fmt == 'S5_K':
                blob = sqc.encode_sk(w.reshape(d['shape'][0], -1).astype(np.float32), 'S5_K')
            else:
                raise ValueError(f'unhandled dspark format {fmt} for {d["name"]}')
            del w
            push(dsp_entries, d['name'], fmt, d['shape'], blob)

    sec1_len = offset
    sec1 = b''.join(blobs)
    print(f'section1 bytes: {sec1_len}', flush=True)

    # --- write output pack: new sec1, verbatim streaming copy of sec3/4/5
    writer = StrataWriter(args.out, profile=PROFILE_TIERED)
    writer.write_section_bytes(1, sec1)

    with open(args.src, 'rb') as f:
        for sid in (3, 4, 5):
            s = next(x for x in secs if x['sid'] == sid)
            print(f'copying section {sid} ({s["len"]/1e9:.2f} GB)...', flush=True)
            stream = writer.begin_streaming_section(sid, flags=s['flags'])
            f.seek(s['off'])
            remaining = s['len']
            while remaining > 0:
                chunk = f.read(min(64 * 1024 * 1024, remaining))
                if not chunk:
                    raise IOError(f'short read in section {sid}')
                stream.write(chunk)
                remaining -= len(chunk)
            stream.finish()

    man2 = dict(man)
    man2['trunk_tensors'] = trunk_entries
    man2['dspark_tensors'] = dsp_entries
    man2['section1_bytes'] = str(sec1_len)
    if args.build_tag:
        man2['build'] = args.build_tag
    writer.write_manifest(man2)
    writer.finalize()
    print('done:', args.out, flush=True)


if __name__ == '__main__':
    main()
