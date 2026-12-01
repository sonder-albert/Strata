#!/usr/bin/env python3
"""Floodgates gate-B readout: agreement overall + position buckets + pre-registered verdict key."""
import json, glob, sys
rows = []
for fp in sorted(glob.glob('/Users/sonder/dageno-modelbench/research/floodgates/gateb_leg*.jsonl')):
    rows += [json.loads(l) for l in open(fp)]
if not rows:
    print("no rows")
    sys.exit(1)
n = len(rows)
a1 = sum(r['agree1'] for r in rows) / n
ar = sum(r['agreeR'] for r in rows) / n
print(f"n={n} r1_agree={a1:.4f} rR_agree={ar:.4f} delta={ar - a1:+.4f}")
base = min(r['pos'] for r in rows)
for lo, hi, tag in [(0, 64, 'early'), (64, 128, 'mid'), (128, 10**9, 'late')]:
    sub = [r for r in rows if lo <= r['pos'] - base < hi]
    if sub:
        m = len(sub)
        print(f"  {tag}: r1={sum(r['agree1'] for r in sub) / m:.4f} rR={sum(r['agreeR'] for r in sub) / m:.4f} n={m}")
print()
print("VERDICT KEY (pre-registered):")
print("  rR >= 0.6: deep-cache drafting predictive WITHOUT training -> LoRA buys refinement, cheap win")
print("  rR < 0.4 and r1 >= 0.6: Ouro-syndrome confirmed (deep cache hostile untrained) -> training mandatory, cost-benefit against engram")
print("  both < 0.4: shallow loop fundamentally uninformative on Inkling -> REJECT Floodgates, reallocate A800")
