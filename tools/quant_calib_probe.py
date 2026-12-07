#!/usr/bin/env python3
"""quant_calib_probe.py — phase-1 activation statistics for nvfp4 trunk quantization
(research/nvfp4-trunk-quant-preregistration.md §3).

Captures hidden states (b_cur = pre-norm residual-stream hidden, the input distribution
every per-layer norm shapes before attn/mlp projections) at representative loop-core
visits across all three passes, using the existing INK_HTAP sweep facility:
  INK_TAP_VISITS=v18,v30,v42 style raw-visit sweep taps b_cur at visit starts.
Pass starts in the 48-visit layout: pass0 core starts at visit 6, pass1 at 18, pass2 at 30
(12 core layers x 3 passes = visits 6..41, coda 42+). We tap layer-relative positions
L6/L11/L17 equivalents at each pass: visits {6,11,17, 18,23,29, 30,35,41}.

Subcommands:
  collect   serve drive (pool shim), 8 mixed prompts x gen48, parallel=1, draft off.
  analyze   per (layer, pass): activation magnitude spectrum (abs-max, p99.9, mean-square
            per channel), cross-pass cosine of per-channel RMS, dynamic-range verdict
            for nvfp4 E2M1 grids. Verdict gates per pre-registration §3:
            cosine >0.9 => single-pass calibration sufficient; <0.7 => joint calibration;
            pass3 abs-max/scale ratio blowout => nvfp4 structurally infeasible gate.
"""
import argparse, json, os, struct, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
                     '/Users/sonder/dageno-modelbench/strata-fork/tools/ink_shim.py')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('CALIB_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
D = 2304
TAPS = [6, 11, 17, 18, 23, 29, 30, 35, 41]

PROMPTS = [
    "Solve step by step: what is 17 * 23 + 456?",
    "Write a Python function computing fibonacci with memoization.",
    "Explain the difference between TCP and UDP in one paragraph.",
    "Write a short poem about the ocean.",
    "What is the capital of France and why is it historically significant?",
    "Implement binary search in C++ with comments.",
    "Summarize the causes of World War 1 in three sentences.",
    "Count from 1 to 30 separated by commas.",
]


def collect(out_prefix):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_HTAP'] = out_prefix + '.bin'
    env['INK_TAP_VISITS'] = ','.join('v%d' % v for v in TAPS)
    cli = [EXE] if os.access(EXE, os.X_OK) else [sys.executable, EXE]
    stderr_path = out_prefix + '.stderr.txt'
    p = subprocess.Popen(cli + ['--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(stderr_path, 'w'), text=True, env=env)
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            break
        if time.time() - t0 > 600:
            raise RuntimeError('READY timeout')
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows = []
    for pr in PROMPTS:
        ids = tok.encode(pr)
        p.stdin.write('GEN %d temperature=0 seed=42 %s\n' % (48, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died mid-run')
            if line.startswith('DONE '):
                rows.append(line.strip())
                break
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    print('collect done:', len(rows), 'prompts')
    return rows


def analyze(out_prefix):
    import numpy as np
    # record layout: [pos:i32 tok:i32 tag:i32 hidden fp32[D]] per row, appended per batch row per tap
    rec = 3 * 4 + D * 4
    data = open(out_prefix + '.bin', 'rb').read()
    n = len(data) // rec
    print('records:', n)
    arr = np.zeros((n, D), dtype=np.float32)
    tags = np.zeros(n, dtype=np.int32)
    positions = np.zeros(n, dtype=np.int32)
    for i in range(n):
        pos, tk, tag = struct.unpack_from('iii', data, i * rec)
        arr[i] = np.frombuffer(data, dtype=np.float32, count=D, offset=i * rec + 12)
        tags[i] = tag
        positions[i] = pos
    # tag = tap slot index in capture order? examine meta sidecar
    meta_path = out_prefix + '.bin.sweepmeta.json'
    meta = {}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    uniq = sorted(set(tags.tolist()))
    print('tags present:', uniq, 'meta:', json.dumps(meta)[:300])
    # map tag(=slot) -> visit via the sweepmeta sidecar. DO NOT use sorted-uniq
    # ordering: sweep slots skip 4..7 (pass-exit rows occupy tags 4..6) so any
    # position-based mapping is wrong for every slot >= 8. Pass-entry taps
    # (v6/v18/v30) are bit-identical BY CONSTRUCTION — b_cur is reset to the
    # prelude output at every pass boundary by the bank mechanism (see
    # ink_metal_runner.h pass loop) — so L6 cross-pass pairs carry no calibration
    # information and are excluded from the verdict below.
    slot2visit = {m['slot']: m['visit'] for m in meta.get('map', [])}
    stats = {}
    for slot, visit in sorted(slot2visit.items(), key=lambda kv: kv[1]):
        sel = tags == slot
        if not sel.any():
            continue
        X = arr[sel]
        rms = np.sqrt((X ** 2).mean(axis=0))          # per-channel RMS
        absmax = np.abs(X).max(axis=0)                # per-channel abs max
        stats[visit] = {
            'n': int(sel.sum()),
            'rms': rms,
            'absmax': absmax,
            'global_absmax': float(np.abs(X).max()),
            'global_p999': float(np.quantile(np.abs(X), 0.999)),
            'mean_sq': float((X ** 2).mean()),
        }
    # cross-pass cosine of per-channel RMS for same layer-position.
    # (6,18,30) excluded: pass-entry taps are bit-identical by construction
    # (b_cur bank reset) and would inflate the verdict cosines.
    layers = [(11, 23, 35), (17, 29, 41)]
    report = {'visits': {}, 'cross_pass': [], 'verdicts': {}}
    for v, st in stats.items():
        report['visits'][str(v)] = {k: (v2 if not hasattr(v2, 'tolist') else None) for k, v2 in st.items() if k in ('n','global_absmax','global_p999','mean_sq')}
    for l0, l1, l2 in layers:
        if not all(v in stats for v in (l0, l1, l2)):
            continue
        def cos(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        entry = {
            'layer_repr': l0,
            'cos_p0_p1': cos(stats[l0]['rms'], stats[l1]['rms']),
            'cos_p0_p2': cos(stats[l0]['rms'], stats[l2]['rms']),
            'cos_p1_p2': cos(stats[l1]['rms'], stats[l2]['rms']),
            'absmax_p0': stats[l0]['global_absmax'],
            'absmax_p1': stats[l1]['global_absmax'],
            'absmax_p2': stats[l2]['global_absmax'],
            'p999_p0': stats[l0]['global_p999'],
            'p999_p1': stats[l1]['global_p999'],
            'p999_p2': stats[l2]['global_p999'],
        }
        report['cross_pass'].append(entry)
    # verdict gates
    cosines = [e['cos_p0_p2'] for e in report['cross_pass']] + [e['cos_p1_p2'] for e in report['cross_pass']]
    if cosines:
        mc = sum(cosines) / len(cosines)
        report['verdicts']['mean_cross_pass_cos'] = mc
        report['verdicts']['calibration'] = ('single-pass sufficient' if mc > 0.9
                                             else 'JOINT calibration required' if mc < 0.7
                                             else 'borderline — joint recommended')
    dyn = [e['absmax_p2'] / max(e['p999_p2'], 1e-9) for e in report['cross_pass']]
    if dyn:
        report['verdicts']['pass2_absmax_over_p999'] = dyn
        report['verdicts']['dynamic_range_gate'] = ('nvfp4 groupwise OK' if max(dyn) < 50
                                                    else 'outlier-heavy: need fp8-scale hybrid or int5+')
    with open(out_prefix + '.report.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report['verdicts'], indent=1))
    print('cross_pass:', json.dumps(report['cross_pass'], indent=1)[:1200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['collect', 'analyze'])
    ap.add_argument('--out', default='/tmp/quant_calib')
    args = ap.parse_args()
    if args.cmd == 'collect':
        collect(args.out)
    else:
        analyze(args.out)


if __name__ == '__main__':
    main()
