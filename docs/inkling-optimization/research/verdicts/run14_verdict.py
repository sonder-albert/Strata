#!/usr/bin/env python3
"""run14 math500 verdict analyzer — pre-registered H1/H2/H3 gates + comparison table.

Gates (research/run14-preregistration.md):
  H1 math500 acc >= 0.90   (vs run11-step16 base 79.6%)
  H2 math500 ntok median <= 200  (vs run10-step16 217)
  H3 math500 L5 acc >= 0.75  (vs run13 67.9%)
  H4 ifeval strict >= 30% (separate leg, merged manually)
  H5 gsm8k strict >= 93% — ALREADY MEASURED: 95.3% PASS
  H6 loopstress 0/24 — ALREADY MEASURED: 0/24 PASS (but think_tok median 502 verbosity flag)
"""
import json, statistics, sys

RUN14 = '/tmp/math500_run14-hardpool-step16.json'
RUN13 = '/tmp/math500_run13-stall-step16.json'
RUN10 = '/tmp/math500_run10-format-step16-sq10repack.json'

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def stats(d):
    nts = [r['ntok'] for r in d['detail'] if r['status'] == 'finished']
    lv = d['by_level']
    return {
        'acc': d['acc'], 'cov': d['coverage'],
        'ntok_med': statistics.median(nts),
        'l5': lv.get('5', {}).get('correct', 0) / max(1, lv.get('5', {}).get('n', 1)),
        'by_level': {k: round(v['correct'] / v['n'], 3) for k, v in lv.items()},
    }

r14, r13, r10 = load(RUN14), load(RUN13), load(RUN10)
if r14 is None:
    print('run14 math500 not landed yet'); sys.exit(2)
s14, s13 = stats(r14), stats(r13)
s10 = stats(r10) if r10 else None

print('== run14-hardpool-step16 math500 verdict ==')
print(f"acc      : {s14['acc']:.3f}  (run13 {s13['acc']:.3f}, H1 gate >= 0.90)  -> {'PASS' if s14['acc'] >= 0.90 else 'FAIL'}")
print(f"ntok med : {s14['ntok_med']:.0f}  (run13 {s13['ntok_med']:.0f}, H2 gate <= 200)  -> {'PASS' if s14['ntok_med'] <= 200 else 'FAIL'}")
print(f"L5 acc   : {s14['l5']:.3f}  (run13 {s13['l5']:.3f}, H3 gate >= 0.75)  -> {'PASS' if s14['l5'] >= 0.75 else 'FAIL'}")
print(f"coverage : {s14['cov']:.3f}")
print('by_level :', s14['by_level'], 'vs run13', s13['by_level'])
if s10:
    print(f"run10-step16 reference: acc {s10['acc']:.3f} ntok_med {s10['ntok_med']:.0f} l5 {s10['l5']:.3f}")

print()
h1 = s14['acc'] >= 0.90
h2 = s14['ntok_med'] <= 200
h3 = s14['l5'] >= 0.75
if h1 and h3:
    print('VERDICT TREE: H1+H3 both pass -> termination repair CONFIRMED; challenger vs run10-step16 (94.4%)')
elif h1 and not h2:
    print('VERDICT TREE: H1 pass, H2 fail -> effective but verbose; run15 candidate = ntok-aware advantage shaping')
elif not h1:
    print('VERDICT TREE: H1 FAIL -> GRPO implicit preference insufficient; training-side termination direction CLOSED, shift to inference-time engineering')
print('(H4 ifeval needs the resume leg — check /tmp/ifeval_run14-hardpool-step16.json when it lands)')
print('H5 gsm8k 95.3% PASS (pre-measured), H6 loopstress 0/24 PASS but think_tok median 502 (verbosity inflation)')
