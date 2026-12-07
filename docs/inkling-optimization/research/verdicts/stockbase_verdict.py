#!/usr/bin/env python3
"""Three-way base-selection verdict — pre-registered readout for leg 91.

Anchors (canonical math500 protocol: n=500, gen 4096, temp 0.6, seed 42, chat 0.9):
  run10-step16-sq10repack  acc 0.944 (472/500, coverage 1.0)
  unbound-v3-sq10repack    acc 0.882 (441/500, coverage 1.0)
Leg 91 measures: stock SQ-10 at identical protocol.

Pre-registered verdict logic (SKILL.md 2026-12-07 09:30 block):
  - this is NOT a same-base comparison (unbound=RL-aligned stock, run10=Muon-finetuned stock);
    the verdict selects the WORKING BASE for architecture grafting/distillation, not the
    training method winner.
  - noise band: ±1.5% at n=500 (95% CI ~±2.8% binomial; tighter because same-prompt paired)
Usage: python3 stockbase_verdict.py
"""
import json, os, sys

ANCHORS = {'run10-step16': 0.944, 'unbound-v3': 0.882}
P = '/tmp/math500_stock-base.json'

if not os.path.exists(P):
    print('MISSING — leg 91 has not landed'); sys.exit(2)
d = json.load(open(P))
cov = d.get('coverage', 0)
acc = d.get('acc')
if cov < 0.95:
    print(f'INSUFFICIENT — coverage {cov:.2f} < 0.95; not verdict-grade'); sys.exit(2)

stock = acc
print(f'stock SQ-10 math500: {stock:.3f} ({d.get("correct")}/{d.get("n")}, coverage {cov})')
print(f'anchors: run10-step16 {ANCHORS["run10-step16"]}, unbound-v3 {ANCHORS["unbound-v3"]}')
print()
gap_u = ANCHORS['unbound-v3'] - stock
gap_r = ANCHORS['run10-step16'] - stock
print(f'unbound-v3 - stock = {gap_u:+.3f}')
print(f'run10-step16 - stock = {gap_r:+.3f}')
print()
if gap_r >= 0.03 and gap_u >= 0.03:
    print('VERDICT: both post-trains beat stock clearly. Stock base is strictly dominated for '
          'math-reasoning workloads — migration verdict turns to run10-vs-unbound selection '
          '(secondary criteria: think-tok cost, loop rate, uncensored scope).')
elif gap_r >= 0.03 > gap_u:
    print('VERDICT: run10 beats stock but unbound does not — unbound value proposition is '
          'cost/loop-rate, not capability. Working base stays run10-step16 line.')
elif gap_u >= 0.03 > gap_r:
    print('VERDICT: unbound beats stock but run10 does not — unexpected; audit unbound '
          'lineage before migration.')
else:
    print('VERDICT: stock within noise of post-trains — capability gains from both post-trains '
          'are marginal on math500; migration decision defers to cost/behavior criteria '
          '(think-tok compression, loop rate), not capability.')
