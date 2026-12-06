#!/usr/bin/env python3
"""gapprof_probe.py — INK_GAPPROF measurement leg for the d2_gate premise verdict.

Drives the serve binary on M=1 no-spec decode (the exact regime d2_gate targets),
collects [ink GAPPROF] lines from stderr, and writes the verdict-relevant numbers
into the result JSON body (wave-lesson: stderr dumps alone do not count as evidence).

Verdict thresholds (pre-registered in cb-server-v2-design.md queue item 2 spirit):
  idle-frac >= 3%  => d2_gate pre-encode pipeline has real budget -> port evaluation GO
  idle-frac < 1.5% => serialization bubble negligible at M=1 -> d2_gate CLOSED for batch-1
  1.5-3%           => gray: only worth it for CB small-batch verify steps, defer

Usage: python3 gapprof_probe.py <out.json> [--gen N] [--model PATH]
"""
import json, os, re, subprocess, sys

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'

def main():
    out_path = sys.argv[1]
    gen = 192
    model = MODEL
    args = sys.argv[2:]
    for i, a in enumerate(args):
        if a == '--gen':
            gen = int(args[i + 1])
        if a == '--model':
            model = args[i + 1]
    env = dict(os.environ)
    env['INK_GAPPROF'] = '1'
    env['STRATA_SPEC'] = 'off'
    stderr_path = '/tmp/gapprof_stderr.txt'
    with open(stderr_path, 'w') as se:
        p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', 'off',
                              '--parallel', '1', '--max-context', '2048'],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=se, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith('READY ') or not line:
                break
        ids = [1, 2, 3, 4, 5, 10, 11, 12]
        p.stdin.write(f'GEN {gen} ' + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith('DONE '):
                break
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()

    txt = open(stderr_path).read()
    lines = re.findall(r'\[ink GAPPROF\] n=(\d+) mean idle-gap ([0-9.]+)ms gpu ([0-9.]+)ms idle-frac ([0-9.]+)%', txt)
    result = {'n_samples': len(lines), 'raw_lines': len(lines)}
    if lines:
        n, gap, gpu, frac = lines[-1]
        result.update({'final_n': int(n), 'idle_gap_ms': float(gap), 'gpu_ms': float(gpu),
                       'idle_frac_pct': float(frac)})
        f = float(frac)
        if f >= 3.0:
            verdict = 'GO — idle fraction justifies d2_gate port evaluation'
        elif f < 1.5:
            verdict = 'CLOSED — serialization bubble negligible at M=1 batch-1 decode'
        else:
            verdict = 'GRAY — only worth it for CB small-batch verify; defer'
        result['verdict'] = verdict
    else:
        result['verdict'] = 'NO DATA — probe produced no GAPPROF lines (check stderr capture)'
        result['stderr_tail'] = txt[-400:]
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result))

if __name__ == '__main__':
    main()
