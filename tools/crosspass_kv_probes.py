#!/usr/bin/env python3
"""Cross-pass KV three-probe analysis (survey wave 12 action item).

Consumes an INK_KV_DUMP directory (kv_v<NN>_{k,v}.bin + manifest.json, fp16 bits,
row-major [pos][head][dim]) and answers three questions:

Probe 1 — loop-axis singular spectrum: for the SAME physical layer across passes
  (visits sharing phys), reshape K as [pos*heads*?] trajectories and measure how
  low-rank the pass-axis evolution is. Decides: post-training codec compressible?
  collapsible to a single shared state? (Looped Latent Attention 2607.15456 says
  compressible yes, collapsible no — we measure OUR model.)

Probe 2 — cross-pass substitution viability: per-position cosine similarity of
  K (and V) between pass p and pass p+1 at the same physical layer. If pass-3's
  KV can serve pass-1/2 queries (GLM-5.4-style sharing), same-position cosine
  must be high AND the attention-weighted error small. We report the cosine
  profile over positions (early/mid/late) and over heads.

Probe 3 — top-k attention index overlap across passes (needs attn tap bins,
  optional): fraction of pass p+1's top-k attended positions already in pass p's
  top-k. GLM-5.4/DFly2 claim ~90% coverage. Skipped with a note if no tap data.

Usage: python3 crosspass_kv_probes.py <dump_dir> [<dump_dir2> ...] [--out report.json]
"""
import sys, os, json, glob
import numpy as np

def load_dir(d):
    man = json.load(open(os.path.join(d, 'manifest.json')))
    out = {}
    for v in man['visits']:
        rec = {'phys': v['phys'], 'swa': v['swa'], 'visit': v['visit']}
        for kv in ('k', 'v'):
            p = os.path.join(d, 'kv_v%02d_%s.bin' % (v['visit'], kv))
            if not os.path.exists(p): continue
            raw = np.fromfile(p, dtype=np.uint16)
            n = man['npos'] * man['n_kv'] * man['head_dim']
            raw = raw[:n]
            arr = raw.view(np.float16).reshape(man['npos'], man['n_kv'], man['head_dim']).astype(np.float32)
            rec[kv] = arr
        out[v['visit']] = rec
    return man, out

def cosine(a, b, axis=-1, eps=1e-8):
    na = a / (np.linalg.norm(a, axis=axis, keepdims=True) + eps)
    nb = b / (np.linalg.norm(b, axis=axis, keepdims=True) + eps)
    return (na * nb).sum(axis=axis)

def probes(dump):
    man, data = dump
    # group visits by physical layer. NOTE (wave27 fix): the dump's phys index is
    # counted continuously per layer-TYPE across passes (12 swa + 12 global per pass
    # on Inkling-2-Mini): pass-2's first SWA layer is phys12, not phys0. Cross-pass
    # pairing must normalize phys modulo the per-pass type count. We infer the count
    # as (number of distinct phys values of the same type within the smallest pass
    # span); with only 4 probe visits the robust rule is: if max phys >= 12, mod 12.
    type_counts = {}
    for rec in data.values():
        type_counts[rec['swa']] = max(type_counts.get(rec['swa'], 0), rec['phys'] + 1)
    nphys = {swa: (12 if c > 12 else c) for swa, c in type_counts.items()}
    by_phys = {}
    for vi, rec in data.items():
        mod = nphys[rec['swa']]
        by_phys.setdefault((rec['phys'] % mod, rec['swa']), []).append(vi)
    report = {'dir': man.get('slot'), 'layers': []}
    for (phys, swa), visits in sorted(by_phys.items()):
        visits = sorted(visits)
        if len(visits) < 2:
            continue
        layer = {'phys': phys, 'swa': bool(swa), 'visits': visits}
        # Probe 1: pass-axis singular spectrum per head-dim slice.
        # Build tensor K[pass][pos][head][dim] -> for each head,dim pair a [pass, pos] matrix,
        # then average singular value concentration. Cheaper proxy: flatten pos*dim, matrix [pass, pos*dim] per head.
        spec_ratios = []
        for kv in ('k', 'v'):
            if kv not in data[visits[0]]: continue
            mats = []
            n_pass = len(visits)
            for h in range(data[visits[0]][kv].shape[1]):
                M = np.stack([data[v][kv][:, h, :].reshape(data[v][kv].shape[0], -1) for v in visits])  # [pass, pos, dim]
                passaxis = M.reshape(n_pass, -1)  # [pass, pos*dim]
                passaxis = passaxis - passaxis.mean(axis=1, keepdims=True)
                sv = np.linalg.svd(passaxis, compute_uv=False)
                if sv.sum() > 0:
                    r1 = sv[0] / sv.sum()
                    spec_ratios.append((kv, float(r1), [float(x / sv.sum()) for x in sv]))
        if spec_ratios:
            r1s = [r[1] for r in spec_ratios]
            layer['sv_top1_share_mean'] = float(np.mean(r1s))
            layer['sv_top1_share_max'] = float(np.max(r1s))
            # interpretation: share ~1.0 => collapsible to single state; <<1 => genuinely multi-pass
        # Probe 2: same-position cross-pass cosine, consecutive passes
        cos_report = {}
        for kv in ('k', 'v'):
            if kv not in data[visits[0]]: continue
            cmeans = []
            for i in range(len(visits) - 1):
                a, b = data[visits[i]][kv], data[visits[i + 1]][kv]
                n = min(a.shape[0], b.shape[0])
                c = cosine(a[:n], b[:n], axis=-1)  # [pos, head]
                cmeans.append({
                    'pair': [visits[i], visits[i + 1]],
                    'mean': float(c.mean()),
                    'pos_early': float(c[: max(1, n // 4)].mean()),
                    'pos_late': float(c[3 * n // 4:].mean()),
                    'head_min': float(c.mean(axis=0).min()),
                    'head_max': float(c.mean(axis=0).max()),
                })
            cos_report[kv] = cmeans
        layer['crosspass_cosine'] = cos_report
        report['layers'].append(layer)
    return report

def main():
    args, out = [], None
    i = 1
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == '--out':
            out = sys.argv[i + 1]
            i += 2
        elif a.startswith('--'):
            i += 1
        else:
            args.append(a)
            i += 1
    reports = []
    for d in args:
        reports.append(probes(load_dir(d)))
    txt = json.dumps(reports, indent=1)
    if out:
        open(out, 'w').write(txt)
    print(txt[:4000])
    # verdicts
    for rep in reports:
        for layer in rep['layers']:
            share = layer.get('sv_top1_share_mean')
            cosk = layer['crosspass_cosine'].get('k') or []
            mean_cos = float(np.mean([c['mean'] for c in cosk])) if cosk else 0.0
            tag = 'global' if not layer['swa'] else 'swa'
            print(f"phys{layer['phys']}({tag}): sv_top1_share={share:.3f} k-cosine={mean_cos:.3f}", file=sys.stderr)
    print("VERDICT KEY: sv_top1_share>0.9 => collapsible (reject LoopedLatentAttn); 0.5-0.9 => codec-compressible; <0.5 => truly multipass. k-cosine>0.9 same-position => GLM5.4-style sharing viable.", file=sys.stderr)

if __name__ == '__main__':
    main()
