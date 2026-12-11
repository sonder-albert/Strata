#!/usr/bin/env python3
"""zsloom probe verdict — pre-registered readout (loom-zeroshot-probe-design.md).

Reads the four variant outputs (identity / scalar-a01 / scalar-a04 / rmsnorm-a02)
against the EXISTING baselines (same protocol, same model run10-step16):
  gsm8k strict baseline: eval-results/gsm8k_run10-format-step16.json (strict_acc)
  loopstress baseline:   eval-results/loopstress_run10-format-step16.json (loop_rate, think_tok_median)

Verdict rules (pre-registered, do not tune post-hoc):
  - any variant strict_acc >= base + 0.02 AND loopstress loop_rate <= base (no regression)
      => zero-shot vertical information flow EXISTS; discount v6 trained-router attribution
  - all variants within ±0.02 of base => PARITY: router learning is the value; v6 win
      would accrue fully to learned routing; v6 parity => double negative evidence
  - all variants < base - 0.02 => even damped manual injection is perturbation;
      zero-shot lane CLOSES; stage-2 must include warmup
  - noise discipline: n=100 gsm8k has ±3-4pp noise band; treat 2-4pp diffs as
    suggestive-only; ntok median is the behavior-drift indicator.
Usage: python3 zsloom_verdict.py  (run after all 8 legs land)
"""
import json, os, sys

HOME = '/Users/sonder/dageno-modelbench'
base_g = json.load(open(f'{HOME}/eval-results/gsm8k_run10-format-step16.json'))
base_l = json.load(open(f'{HOME}/eval-results/loopstress_run10-format-step16.json'))
base_strict = base_g.get('strict_acc', base_g.get('acc'))
detail = base_g.get('detail') or base_g.get('rows') or []
base100 = None
if detail and len(detail) >= 100:
    sub = detail[:100]
    ncorrect = sum(1 for r in sub if r.get('strict_ok', r.get('correct_strict', r.get('correct'))))
    base100 = ncorrect / len(sub)
base_loop = base_l['summary']['loop_rate']
base_ntok = base_l['summary']['think_tok_median']

variants = ['identity', 'scalar-a01', 'scalar-a04', 'rmsnorm-a02']
rows = []
missing = []
for v in variants:
    gp = f'/tmp/gsm8k_zsloom-{v}.json'
    lp = f'/tmp/loopstress_zsloom-{v}.json'
    if not (os.path.exists(gp) and os.path.exists(lp)):
        missing.append(v)
        continue
    g = json.load(open(gp))
    l = json.load(open(lp))
    rows.append({
        'variant': v,
        'strict': g.get('strict_acc', g.get('acc')),
        'cov': g.get('coverage'),
        'loop_rate': l['summary']['loop_rate'],
        'ntok_med': l['summary']['think_tok_median'],
    })

print(f'baseline: strict(n150)={base_strict:.3f} strict(first100)={base100 if base100 else "n/a"} '
      f'loop_rate={base_loop} ntok_med={base_ntok}')
ref = base100 if base100 is not None else base_strict
print(f'(reference for +/- = first-100 subset: {ref})')
wins, pars, losses = [], [], []
for r in rows:
    d = r['strict'] - ref
    tag = 'WIN' if (d >= 0.02 and r['loop_rate'] <= base_loop) else ('LOSS' if d < -0.02 else 'parity')
    print(f"{r['variant']:14s} strict={r['strict']:.3f} (d={d:+.3f}) cov={r['cov']} loop={r['loop_rate']} ntok={r['ntok_med']} -> {tag}")
    (wins if tag == 'WIN' else losses if tag == 'LOSS' else pars).append(r['variant'])

if missing:
    print(f'\nINCOMPLETE: missing variants {missing} — verdict deferred')
    sys.exit(2)
print()
if wins:
    print('VERDICT: zero-shot vertical flow EXISTS for', wins, '— discount v6 trained-router attribution; '
          'stage-2 prioritizes calibration structure over router capacity; write zero-shot as strong baseline')
elif len(losses) == len(rows):
    print('VERDICT: all-negative — even damped manual injection is perturbation. Zero-shot lane CLOSES; '
          'stage-2 must include warmup schedule')
else:
    print('VERDICT: PARITY — routing value requires learned extraction. v6 win (if any) accrues fully to '
          'learned routing; v6 parity doubles the negative evidence')
