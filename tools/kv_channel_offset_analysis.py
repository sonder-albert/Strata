#!/usr/bin/env python3
"""KV channel-offset diagnostic (arXiv 2612.03029, wave61) for INK_KV_DUMP output.

Premise: 4-bit KV quantization collapse is dominated by persistent per-channel
offsets that consume the shared quantization range. If a channel's values are
all clustered around a nonzero mean, the quantizer wastes most of its few bits
representing the offset instead of the signal. Fix is trivial (subtract the
channel bias before quantization, add it back after) — but only worth doing if
the offset structure actually exists in Inkling's KV.

This tool answers, per visit (layer x pass):
  1. channel-mean energy ratio: ||mean_c||^2 / E||x_c||^2 per (head) — how much
     of each channel's energy is a constant offset rather than signal.
  2. range waste: for per-token-group quantization (group of 16/32 along dim),
     what fraction of the quantization range is consumed by the shared offset.
  3. fp8/int4 clipping simulation: quantize per-channel with and without
     mean subtraction, compare reconstruction error ratio.

Usage: python kv_channel_offset_analysis.py <dump_dir> [--visits 6,7,8,17,18,29]
Input: INK_KV_DUMP directory (manifest.json + kv_vXX_{k,v}.bin, fp16-bits,
row-major [pos][head][dim]). NOTE: run the dump with fp8 KV OFF, otherwise the
dump carries quantization noise already.
"""
import argparse, json, sys
import numpy as np
from pathlib import Path


def load_visit(d, visit, kv):
    man = json.loads((d / 'manifest.json').read_text())
    vinfo = next(v for v in man['visits'] if v['visit'] == visit)
    n_kv, hd = man['n_kv'], man['head_dim']
    path = d / f"kv_v{visit:02d}_{kv}.bin"
    # uint16 bits representing fp16, row-major [pos][head][dim]
    bits = np.fromfile(path, dtype=np.uint16)
    npos = bits.size // (n_kv * hd)
    bits = bits[:npos * n_kv * hd].reshape(npos, n_kv, hd)
    vals = bits.view(np.float16).astype(np.float32)
    return vals, vinfo


def analyze(vals):
    """vals: [npos, n_kv, head_dim]. Returns per-head offset stats."""
    npos, n_kv, hd = vals.shape
    out = []
    for h in range(n_kv):
        xh = vals[:, h, :]  # [npos, hd]
        mean_c = xh.mean(0)  # [hd] persistent per-channel offset
        sig_energy = (xh ** 2).mean()
        off_energy = (mean_c ** 2).mean()
        ratio = float(off_energy / max(sig_energy, 1e-12))
        # range waste: how much of per-channel dynamic range is the shared offset
        rng = xh.max(0) - xh.min(0)
        waste = float((np.abs(mean_c) / np.maximum(rng, 1e-9)).mean())
        # reconstruction error simulation: symmetric int4 per-channel,
        # with/without mean subtraction
        def quant_err(arr, subtract_mean):
            a = arr - arr.mean(0, keepdims=True) if subtract_mean else arr
            amax = np.abs(a).max(0, keepdims=True)
            scale = np.maximum(amax / 7.0, 1e-9)
            q = np.clip(np.round(a / scale), -7, 7) * scale
            if subtract_mean:
                q = q + arr.mean(0, keepdims=True)
            return float(((q - arr) ** 2).mean() / max((arr ** 2).mean(), 1e-12))
        e_plain = quant_err(xh, False)
        e_fixed = quant_err(xh, True)
        out.append({'head': h, 'offset_energy_ratio': round(ratio, 4),
                    'range_waste_mean': round(waste, 4),
                    'int4_err_plain': round(e_plain, 5),
                    'int4_err_demeaned': round(e_fixed, 5),
                    'err_reduction': round(e_plain / max(e_fixed, 1e-9), 2)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump_dir')
    ap.add_argument('--visits', default=None, help='comma list; default all in manifest')
    args = ap.parse_args()
    d = Path(args.dump_dir)
    man = json.loads((d / 'manifest.json').read_text())
    if man.get('fp8_cache'):
        print('WARNING: dump captured with fp8 KV cache on — statistics carry quantization noise; rerun with fp8 off for clean diagnosis', file=sys.stderr)
    visits = [int(x) for x in args.visits.split(',')] if args.visits else [v['visit'] for v in man['visits']]
    report = {'dump': str(d), 'npos': man['npos'], 'visits': {}}
    for v in visits:
        try:
            kv_report = {}
            for kv in ('k', 'v'):
                vals, vinfo = load_visit(d, v, kv)
                heads = analyze(vals)
                agg = {
                    'offset_energy_ratio_mean': round(float(np.mean([h['offset_energy_ratio'] for h in heads])), 4),
                    'offset_energy_ratio_max': round(float(max(h['offset_energy_ratio'] for h in heads)), 4),
                    'err_reduction_mean': round(float(np.mean([h['err_reduction'] for h in heads])), 2),
                    'err_reduction_max': round(float(max(h['err_reduction'] for h in heads)), 2),
                    'worst_head': max(heads, key=lambda h: h['offset_energy_ratio']),
                }
                kv_report[kv] = agg
            report['visits'][str(v)] = kv_report
            print(f"visit {v} (phys {vinfo['phys']}, swa {vinfo['swa']}): "
                  f"K offE={kv_report['k']['offset_energy_ratio_mean']:.3f} errRed={kv_report['k']['err_reduction_mean']:.1f}x | "
                  f"V offE={kv_report['v']['offset_energy_ratio_mean']:.3f} errRed={kv_report['v']['err_reduction_mean']:.1f}x")
        except Exception as e:
            print(f'visit {v}: ERROR {e}', file=sys.stderr)
    # verdict
    allred = [vv[kv]['err_reduction_mean'] for vv in report['visits'].values() for kv in ('k', 'v')]
    if allred:
        m = float(np.mean(allred))
        verdict = ('CHANNEL-OFFSET CONFIRMED: mean-subtraction before quantization is mandatory, '
                   'implement channel-bias correction in KV quant path') if m > 1.5 else \
                  ('offset structure weak — plain per-channel scales likely sufficient; '
                   'skip the bias-correction complexity') if m < 1.15 else \
                  'marginal benefit — check worst heads before deciding'
        report['verdict'] = verdict
        print('\nVERDICT:', verdict, f'(mean err reduction {m:.2f}x)')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
