#!/usr/bin/env python3
"""run15 math500 verdict analyzer — pre-registered H1/H2/H2b/H2c/H3 gates (2026-12-06).

Gates (docs/inkling-optimization/research/run15-preregistration.md):
  H1  math500 acc >= 0.92        (noise-band guard vs run14 94.4%)
  H2  math500 ntok median <= 200 (vs run14 274)
  H2b math500 WRONG-ntok median <= 600   (vs run14 1152 — grinding-behavior target)
  H2c math500 CORRECT-ntok median >= 200 (vs run14 252 — anti-run12 reverse guard:
      correct-side compression means the shaping leaked onto thinking, FAIL regardless)
  H3  math500 L5 acc >= 0.78     (vs run14 85.8%)
  H4  ifeval strict >= 30%  — separate leg, merged manually
  H5  gsm8k strict >= 93%   — separate leg
  H6  loopstress 0/24       — separate leg

Verdict tree (pre-registered):
  H1+H2+H2c all pass  -> termination route complete; run15 challenges run10-step16 release slot
  H2 pass, H2c broken -> shaping leak; epsilon halving retry ONCE (same experiment, lr-type adjust)
  H2 fail             -> wrong-long is deep-distribution behavior; training-side termination CLOSED
  H1/H3 broken        -> shaping cost too high; revert to run14 as termination endpoint
"""
import json, statistics, sys

RUN15 = '/tmp/math500_run15-wronglong-step16.json'
RUN14 = '/tmp/math500_run14-hardpool-step16.json'
RUN10 = '/tmp/math500_run10-format-step16-sq10repack.json'

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def med(xs):
    return statistics.median(xs) if xs else float('nan')

def stats(d):
    fin = [r for r in d['detail'] if r['status'] == 'finished']
    nts = [r['ntok'] for r in fin]
    wrong = [r['ntok'] for r in fin if not r['ok']]
    corr = [r['ntok'] for r in fin if r['ok']]
    lv = d['by_level']
    return {
        'acc': d['acc'], 'cov': d['coverage'],
        'ntok_med': med(nts),
        'wrong_ntok_med': med(wrong), 'n_wrong': len(wrong),
        'corr_ntok_med': med(corr), 'n_corr': len(corr),
        'l5': lv.get('5', {}).get('correct', 0) / max(1, lv.get('5', {}).get('n', 1)),
        'by_level': {k: round(v['correct'] / v['n'], 3) for k, v in lv.items()},
    }

r15, r14, r10 = load(RUN15), load(RUN14), load(RUN10)
if r15 is None:
    print('run15 math500 not landed yet'); sys.exit(2)
s15, s14 = stats(r15), stats(r14)
s10 = stats(r10) if r10 else None

print('== run15-wronglong-step16 math500 verdict (pre-registered gates) ==')
h1 = s15['acc'] >= 0.92
h2 = s15['ntok_med'] <= 200
h2b = s15['wrong_ntok_med'] <= 600
h2c = s15['corr_ntok_med'] >= 200
h3 = s15['l5'] >= 0.78
print(f"H1 acc           : {s15['acc']:.3f}  (run14 {s14['acc']:.3f}, gate >= 0.92)  -> {'PASS' if h1 else 'FAIL'}")
print(f"H2 ntok med      : {s15['ntok_med']:.0f}  (run14 {s14['ntok_med']:.0f}, gate <= 200)  -> {'PASS' if h2 else 'FAIL'}")
print(f"H2b wrong-ntok   : {s15['wrong_ntok_med']:.0f}  (run14 {s14['wrong_ntok_med']:.0f}, gate <= 600, n={s15['n_wrong']})  -> {'PASS' if h2b else 'FAIL'}")
print(f"H2c corr-ntok    : {s15['corr_ntok_med']:.0f}  (run14 {s14['corr_ntok_med']:.0f}, gate >= 200 REVERSE GUARD)  -> {'PASS' if h2c else 'FAIL'}")
print(f"H3 L5 acc        : {s15['l5']:.3f}  (run14 {s14['l5']:.3f}, gate >= 0.78)  -> {'PASS' if h3 else 'FAIL'}")
print(f"coverage         : {s15['cov']:.3f}")
print('by_level         :', s15['by_level'], 'vs run14', s14['by_level'])
if s10:
    print(f"run10-step16 ref : acc {s10['acc']:.3f} ntok_med {s10['ntok_med']:.0f} l5 {s10['l5']:.3f}")

print()
if h1 and h2 and h2c:
    print('VERDICT TREE: H1+H2+H2c ALL PASS -> termination route COMPLETE;')
    print('  run15 challenges run10-step16 release slot (equal acc, fewer tokens = inference cost down).')
    print('  Remaining gates before release decision: H4 ifeval, H5 gsm8k, H6 loopstress.')
elif h2 and not h2c:
    print('VERDICT TREE: H2 pass but H2c BROKEN -> shaping leaked onto correct side (anti-run12 guard).')
    print('  Action: epsilon halving retry ONCE (same experiment, lr-type adjust, no new preregistration).')
elif not h2:
    print('VERDICT TREE: H2 FAIL -> wrong-long grinding is deep-distribution behavior;')
    print('  training-side termination direction CLOSED. Termination problem moves to inference-time engineering.')
elif not h1 or not h3:
    print('VERDICT TREE: H1/H3 broken -> shaping cost too high; revert run14 as termination endpoint, shaping CLOSED.')
print('(H2b is mechanistic evidence, not a gate: wrong-ntok halving without correct-side compression')
print(' would confirm the grinding-target mechanism even if medians are noisy.)')
