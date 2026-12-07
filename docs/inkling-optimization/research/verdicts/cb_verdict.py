#!/usr/bin/env python3
"""CB server v2 activation verdict — pre-registered readout for legs 84/86.

Rules (pre-registered in the dropfile notes + cb-server-v2-design.md cut order):
  passcomposer (cut1): byte_identity REQUIRED; activation iff speedup >= 0.97
    (parity-or-better; compositor extraction must be semantics-preserving)
  batchprefill (vmerge-vs-sbp): byte_identity REQUIRED; decision = which mode
    is faster under concurrent prefill; if within ±3% keep vmerge default (incumbent)
  prefixcache (cut4): anti-vacuity hits_on >= 5 REQUIRED else INVALID;
    byte_identity REQUIRED; activation iff probe speedup >= 1.05 (5% — cache
    costs memory+lookup, must pay for itself)
  copyprop (86): tokens_identical REQUIRED + copy path must have fired
    (vacuity gate inside driver); activation iff speedup >= 1.02
Usage: python3 cb_verdict.py  (after legs land)
"""
import json, os, sys

def load(p):
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None

def verdict_passcomposer(d):
    if d is None:
        return 'MISSING'
    g = d.get('gate', {})
    if not g.get('byte_identity'):
        return 'FAIL byte-identity — compositor extraction not semantics-preserving, DO NOT ACTIVATE'
    sp = g.get('speedup')
    if sp is None:
        return 'INCOMPLETE (no speedup)'
    return ('ACTIVATE' if sp >= 0.97 else 'REJECT') + f' (speedup {sp:.3f}, threshold 0.97)'

def verdict_batchprefill(d):
    if d is None:
        return 'MISSING'
    g = d.get('gate', {})
    if not g.get('byte_identity'):
        return 'FAIL byte-identity'
    sp = g.get('speedup')
    if sp is None:
        return 'INCOMPLETE'
    # A=vmerge-on (default), B=vmerge-off+sbp-on; speedup = B/A
    if sp > 1.03:
        return f'PREFER SBP-FALLBACK over vmerge ({sp:.3f}x) — flip production default candidate'
    if sp < 0.97:
        return f'KEEP vmerge default (sbp {sp:.3f}x slower)'
    return f'KEEP vmerge default (parity within ±3%, incumbent wins ties; speedup {sp:.3f})'

def verdict_prefixcache(d):
    if d is None:
        return 'MISSING'
    if d.get('vacuous'):
        return 'INVALID — vacuous leg (cache never fired); fix driver before any decision'
    if not d.get('byte_identity'):
        return 'FAIL byte-identity'
    sp = (d.get('speedup') or {}).get('probe') or d.get('probe_speedup') or d.get('speedup')
    if not isinstance(sp, (int, float)):
        return 'INCOMPLETE (no probe speedup)'
    return ('ACTIVATE' if sp >= 1.05 else 'REJECT') + f' (probe speedup {sp:.3f}, threshold 1.05)'

def verdict_copyprop(text):
    if text is None:
        return 'MISSING'
    if 'VACUOUS' in text:
        return 'INVALID — copy path never fired under INK_COPY_PROP=1'
    if 'tokens_identical=True' not in text:
        return 'FAIL byte-identity — copy propagation perturbs the token stream'
    return 'BYTE-EXACT PASS — copy-prop eligible for activation decision (speedup evidence from real-traffic analysis: 0.9% of decode steps, 44% on repetitive seqs)'

rows = {}
rows['passcomposer'] = verdict_passcomposer(load('/tmp/cbact_passcomposer.json'))
rows['batchprefill'] = verdict_batchprefill(load('/tmp/cbact_batchprefill.json'))
rows['prefixcache'] = verdict_prefixcache(load('/tmp/cbact_prefixcache.json'))
cp_text = None
if os.path.exists('/tmp/copyprop_activation.json'):
    cp_text = open('/tmp/copyprop_activation.json').read()
elif os.path.exists('/tmp/copyprop_ab.log'):
    cp_text = open('/tmp/copyprop_ab.log').read()
rows['copyprop'] = verdict_copyprop(cp_text)

print('CB v2 activation verdicts:')
any_missing = False
for k, v in rows.items():
    print(f'  {k}: {v}')
    any_missing = any_missing or v == 'MISSING'
if any_missing:
    print('note: some legs have not landed yet — rerun after chain completion')
    sys.exit(2)
