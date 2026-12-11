"""Time raw trunk decode ms/token at INK_PASSES=1/2/3 (draft off).

Calibrates the 1-pass draft cost model in draft-alignment-plan.md:
theory says 1 pass ~= 1/3 of the 3-pass weight stream (~10.7ms/tok).
Quality is irrelevant here — INK_PASSES=1 is a timing probe only.
"""
import json
import os
import subprocess
import sys
import time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/run10-format-step16-sq10repack.strata'
if not os.path.exists(MODEL):
    MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
IDS = [1, 2, 3, 4, 5, 10, 11, 12, 13, 14]
GEN_TOKENS = 48


def run(passes):
    env = dict(os.environ)
    env['INK_PASSES'] = str(passes)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY '):
            break
    t0 = time.monotonic()
    p.stdin.write('GEN %d ' % GEN_TOKENS + ','.join(map(str, IDS)) + '\n')
    p.stdin.flush()
    n = 0
    while True:
        line = p.stdout.readline()
        if not line or line.startswith('DONE '):
            break
        if line.startswith('T '):
            n += 1
    dt = time.monotonic() - t0
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
    except Exception:
        pass
    p.wait(timeout=20)
    ms_per_tok = (dt / max(n, 1)) * 1000.0
    return {'passes': passes, 'tokens': n, 'elapsed_s': round(dt, 2),
            'ms_per_tok': round(ms_per_tok, 2)}


if __name__ == '__main__':
    out = {}
    for k in (1, 2, 3):
        out[str(k)] = run(k)
    p1 = out['1']['ms_per_tok']
    p3 = out['3']['ms_per_tok']
    out['summary'] = {
        'pass1_ms': p1,
        'pass3_ms': p3,
        'ratio_p1_over_p3': round(p1 / max(p3, 1e-9), 3),
        'theory_ratio': 0.333,
        'draft_cost_threshold_ms': 8.0,
        'verdict': ('BELOW-THRESHOLD: 1-pass draft worth pursuing' if p1 <= 8.0
                    else 'ABOVE-THRESHOLD: 1-pass LoRA self-spec never breaks even on M1 Max'),
    }
    print(json.dumps(out))
