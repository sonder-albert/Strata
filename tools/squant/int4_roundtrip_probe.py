#!/usr/bin/env python3
"""int4 round-trip quantization error probe for sq10 trunk Q8_ROW tensors.

Pre-registered step 1 of design/trunk-int4-quality-gate-prereg.md (GPU-free).
Reference = current production weights (Q8_ROW decode). Candidate = int4
group-64 asymmetric per-group affine (scale+zero, 4-bit payload), the layout
planned for the Metal dequant GEMV kernel.

Metrics per tensor: SNR(dB), cosine, rel L2, max|err|/amax, outlier frac
(|err| > 3*rmse scale-normalized). Aggregate per class x layer; flag tensors
whose SNR < 20 dB or cosine < 0.999 as selective-quantization candidates
(H1 early warning).
"""
import json, sys, time
import numpy as np
import zstandard as zstd

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
from strata_format import parse_header_frame, PAGE_SIZE

SQ10 = '/Users/sonder/dageno-modelbench/sq10.strata'
OUT_JSON = '/Users/sonder/dageno-modelbench/eval-results/int4_roundtrip_probe.json'
OUT_MD = '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/research/int4-roundtrip-probe.md'

# conversion scope per prereg: trunk attention Q8_ROW classes only
SCOPE_CLASSES = ('attn.gate_attn', 'attn.wq_du', 'attn.wo_ud', 'attn.wk_dv', 'attn.wv_dv', 'attn.wr_du')
GROUP = 64


def in_scope(name):
    return any(c in name for c in SCOPE_CLASSES)


def quantize_int4_g64(w: np.ndarray):
    """w: float32 (rows, cols). cols must be % GROUP. Returns dequant float32."""
    rows, cols = w.shape
    g = w.reshape(rows, cols // GROUP, GROUP)
    mn = g.min(axis=-1)
    mx = g.max(axis=-1)
    scale = (mx - mn) / 15.0
    scale = np.maximum(scale, 1e-12)
    q = np.round((g - mn[..., None]) / scale[..., None])
    q = np.clip(q, 0, 15)
    dq = q * scale[..., None] + mn[..., None]
    return dq.reshape(rows, cols)


def analyze_tensor(name, fmt, shape, raw):
    n_rows = int(np.prod(shape[:-1]))
    cols = shape[-1]
    scales = np.frombuffer(raw[: n_rows * 4], dtype=np.float32).reshape(n_rows, 1)
    qs = np.frombuffer(raw[n_rows * 4:], dtype=np.int8).reshape(n_rows, cols)
    w = qs.astype(np.float32) * scales
    del qs, scales
    if cols % GROUP != 0:
        return {'name': name, 'shape': shape, 'skipped': f'cols {cols} not % {GROUP}'}
    dq = quantize_int4_g64(w)
    err = dq - w
    ref_pow = float((w ** 2).sum())
    err_pow = float((err ** 2).sum())
    snr = 10.0 * np.log10(ref_pow / max(err_pow, 1e-30))
    wf = w.ravel(); ef = err.ravel()
    cos = float(np.dot(wf, dq.ravel()) / (np.linalg.norm(wf) * np.linalg.norm(dq.ravel()) + 1e-30))
    rel_l2 = float(np.sqrt(err_pow / max(ref_pow, 1e-30)))
    amax = float(np.abs(wf).max()) or 1e-30
    maxerr = float(np.abs(ef).max())
    rmse = float(np.sqrt(err_pow / err.size))
    out_frac = float((np.abs(ef) > 3.0 * rmse).mean())
    return {
        'name': name, 'shape': list(shape), 'rows': n_rows, 'cols': cols,
        'snr_db': round(float(snr), 2), 'cosine': round(cos, 6),
        'rel_l2': round(rel_l2, 5), 'maxerr_over_amax': round(maxerr / amax, 4),
        'rmse': rmse, 'outlier_frac': round(out_frac, 5),
        'weight_amax': amax,
    }


def main():
    t0 = time.time()
    fp = open(SQ10, 'rb')
    ver, minor, sections, pad = parse_header_frame(fp.read(PAGE_SIZE))
    s0 = sections[0]
    fp.seek(s0.file_offset)
    man = json.loads(zstd.ZstdDecompressor().decompress(
        fp.read(s0.byte_length), max_output_size=1 << 24).decode('utf-8'))
    sec1_off = sections[1].file_offset
    tensors = man['trunk_tensors']
    q8 = [t for t in tensors if t['format'] == 'Q8_ROW']
    scoped = [t for t in q8 if in_scope(t['name'])]
    embed = [t for t in q8 if not in_scope(t['name'])]
    print(f"Q8_ROW total {len(q8)}, in-scope {len(scoped)}, out-of-scope {len(embed)}", flush=True)

    results = []
    import mmap
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    for i, t in enumerate(scoped):
        off = sec1_off + t['offset']
        raw = mm[off: off + t['bytes']]
        r = analyze_tensor(t['name'], t['format'], t['shape'], raw)
        results.append(r)
        if 'skipped' not in r:
            flag = ''
            if r['snr_db'] < 20 or r['cosine'] < 0.999:
                flag = '  <-- FLAG'
            print(f"[{i+1}/{len(scoped)}] {t['name']} snr={r['snr_db']} cos={r['cosine']} relL2={r['rel_l2']}{flag}", flush=True)
        else:
            print(f"[{i+1}/{len(scoped)}] {t['name']} SKIPPED {r['skipped']}", flush=True)

    done = [r for r in results if 'skipped' not in r]
    flagged = [r for r in done if r['snr_db'] < 20 or r['cosine'] < 0.999]
    snrs = sorted(r['snr_db'] for r in done)
    summ = {
        'n_analyzed': len(done), 'n_skipped': len(results) - len(done),
        'n_flagged': len(flagged),
        'snr_min': snrs[0] if snrs else None,
        'snr_p10': snrs[len(snrs)//10] if snrs else None,
        'snr_median': snrs[len(snrs)//2] if snrs else None,
        'snr_max': snrs[-1] if snrs else None,
        'elapsed_s': round(time.time() - t0, 1),
    }
    payload = {'summary': summ, 'tensors': results,
               'method': 'int4 group-64 asymmetric affine round-trip vs Q8_ROW decode (production reference)'}
    with open(OUT_JSON, 'w') as f:
        json.dump(payload, f, indent=1)

    lines = ['# int4 round-trip probe (trunk Q8_ROW attention tensors)', '',
             f"method: {payload['method']}", '',
             f"- analyzed {summ['n_analyzed']}, skipped {summ['n_skipped']}, flagged {summ['n_flagged']}",
             f"- SNR dB min/p10/median/max = {summ['snr_min']}/{summ['snr_p10']}/{summ['snr_median']}/{summ['snr_max']}",
             f"- elapsed {summ['elapsed_s']}s", '',
             '| tensor | shape | snr_db | cosine | rel_l2 | maxerr/amax | outlier_frac |', '|---|---|---|---|---|---|---|']
    for r in sorted(done, key=lambda x: x['snr_db']):
        lines.append(f"| {r['name']} | {r['shape']} | {r['snr_db']} | {r['cosine']} | {r['rel_l2']} | {r['maxerr_over_amax']} | {r['outlier_frac']} |")
    with open(OUT_MD, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('SUMMARY', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
