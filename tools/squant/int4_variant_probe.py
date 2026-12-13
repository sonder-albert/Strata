#!/usr/bin/env python3
"""int4 quantizer-variant comparison probe: same tensors as int4_roundtrip_probe,
multiple quantization schemes per tensor in ONE memory pass.

Variants:
  a_asym_minmax_g64  : group-64 asymmetric min/max affine (baseline, == roundtrip probe)
  b_sym_max_g64      : group-64 symmetric, scale=max|w|/7, q in [-8,7]
  c_asym_clip999_g64 : asymmetric affine but clip to per-group 0.1%/99.9% quantile range
  d_asym_minmax_g32  : group-32 asymmetric min/max affine
  e_asym_minmax_g16  : group-16 asymmetric min/max affine (byte cost ref: 4bit+g16 fp16 scale+zero ~ +12.5%)
Question: is uniform ~20dB a naive-quantizer artifact or intrinsic int4 limit?
"""
import json, sys, time, mmap
import numpy as np
import zstandard as zstd

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
from strata_format import parse_header_frame, PAGE_SIZE

SQ10 = '/Users/sonder/dageno-modelbench/sq10.strata'
OUT_JSON = '/Users/sonder/dageno-modelbench/eval-results/int4_variant_probe.json'
OUT_MD = '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/research/int4-variant-probe.md'
SCOPE_CLASSES = ('attn.gate_attn', 'attn.wq_du', 'attn.wo_ud', 'attn.wk_dv', 'attn.wv_dv', 'attn.wr_du')


def dq_asym_minmax(w, G):
    rows, cols = w.shape
    g = w.reshape(rows, cols // G, G)
    mn = g.min(-1); mx = g.max(-1)
    sc = np.maximum((mx - mn) / 15.0, 1e-12)
    q = np.clip(np.round((g - mn[..., None]) / sc[..., None]), 0, 15)
    return (q * sc[..., None] + mn[..., None]).reshape(rows, cols)


def dq_sym_max(w, G):
    rows, cols = w.shape
    g = w.reshape(rows, cols // G, G)
    am = np.abs(g).max(-1)
    sc = np.maximum(am / 7.0, 1e-12)
    q = np.clip(np.round(g / sc[..., None]), -8, 7)
    return (q * sc[..., None]).reshape(rows, cols)


def dq_asym_clip(w, G, lo_q=0.001, hi_q=0.999):
    rows, cols = w.shape
    g = w.reshape(rows, cols // G, G).copy()
    # per-group quantile clip then minmax affine over clipped range
    mn = np.quantile(g, lo_q, axis=-1)
    mx = np.quantile(g, hi_q, axis=-1)
    gc = np.clip(g, mn[..., None], mx[..., None])
    sc = np.maximum((mx - mn) / 15.0, 1e-12)
    q = np.clip(np.round((gc - mn[..., None]) / sc[..., None]), 0, 15)
    return (q * sc[..., None] + mn[..., None]).reshape(rows, cols)


VARIANTS = {
    'a_asym_minmax_g64': lambda w: dq_asym_minmax(w, 64),
    'b_sym_max_g64': lambda w: dq_sym_max(w, 64),
    'c_asym_clip999_g64': lambda w: dq_asym_clip(w, 64),
    'd_asym_minmax_g32': lambda w: dq_asym_minmax(w, 32),
    'e_asym_minmax_g16': lambda w: dq_asym_minmax(w, 16),
}


def snr_of(w, dq):
    err = dq - w
    rp = float((w ** 2).sum()); ep = float((err ** 2).sum())
    return 10.0 * np.log10(rp / max(ep, 1e-30)), float(np.sqrt(ep / max(rp, 1e-30)))


def main():
    t0 = time.time()
    fp = open(SQ10, 'rb')
    ver, minor, sections, pad = parse_header_frame(fp.read(PAGE_SIZE))
    s0 = sections[0]
    fp.seek(s0.file_offset)
    man = json.loads(zstd.ZstdDecompressor().decompress(
        fp.read(s0.byte_length), max_output_size=1 << 24).decode('utf-8'))
    sec1_off = sections[1].file_offset
    tensors = [t for t in man['trunk_tensors']
               if t['format'] == 'Q8_ROW' and any(c in t['name'] for c in SCOPE_CLASSES)]
    print(f'{len(tensors)} tensors in scope', flush=True)
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)

    # per-variant aggregate
    agg = {k: [] for k in VARIANTS}
    per_tensor = []
    for i, t in enumerate(tensors):
        shape = t['shape']
        n_rows = int(np.prod(shape[:-1])); cols = shape[-1]
        if cols % 64 != 0:
            print(f'{t["name"]} skipped cols%64', flush=True); continue
        off = sec1_off + t['offset']
        raw = mm[off: off + t['bytes']]
        scales = np.frombuffer(raw[: n_rows * 4], dtype=np.float32).reshape(n_rows, 1)
        qs = np.frombuffer(raw[n_rows * 4:], dtype=np.int8).reshape(n_rows, cols)
        w = qs.astype(np.float32) * scales
        rec = {'name': t['name']}
        for k, fn in VARIANTS.items():
            dq = fn(w)
            s, rl = snr_of(w, dq)
            agg[k].append(s)
            rec[k] = round(float(s), 2)
        per_tensor.append(rec)
        if (i + 1) % 20 == 0:
            print(f'[{i+1}/{len(tensors)}] elapsed {time.time()-t0:.0f}s', flush=True)

    summ = {}
    for k, v in agg.items():
        a = sorted(v)
        summ[k] = {'min': round(a[0], 2), 'p10': round(a[len(a)//10], 2),
                   'median': round(a[len(a)//2], 2), 'max': round(a[-1], 2)}
    payload = {'summary': summ, 'per_tensor': per_tensor,
               'note': 'SNR dB round-trip vs production Q8_ROW decode; higher=better',
               'elapsed_s': round(time.time() - t0, 1)}
    with open(OUT_JSON, 'w') as f:
        json.dump(payload, f, indent=1)

    lines = ['# int4 quantizer-variant comparison (trunk Q8_ROW attention)', '',
             'SNR dB round-trip vs production Q8_ROW decode (higher = better).', '',
             '| variant | min | p10 | median | max |', '|---|---|---|---|---|']
    for k, s in summ.items():
        lines.append(f"| {k} | {s['min']} | {s['p10']} | {s['median']} | {s['max']} |")
    lines += ['', '## per-tensor (sorted by baseline a)', '',
              '| tensor | ' + ' | '.join(VARIANTS) + ' |', '|---' * (len(VARIANTS) + 1) + '|']
    for r in sorted(per_tensor, key=lambda x: x.get('a_asym_minmax_g64', 99)):
        lines.append('| ' + r['name'] + ' | ' + ' | '.join(str(r.get(k, '-')) for k in VARIANTS) + ' |')
    with open(OUT_MD, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('SUMMARY', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
