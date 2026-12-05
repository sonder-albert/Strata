#!/usr/bin/env python3
"""vsl_ab.py — speed A/B for the vocab-shortlist repack (lossy-by-design, pre-registered gate).

Legs:
  full  = sq10.strata (or PACK_FULL) with INK_VOCAB_SHORTLIST explicitly unset
  vsl   = sq10-vsl24k.strata (or PACK_VSL) with INK_VOCAB_SHORTLIST=1

Expected gain per byte-share model: unembed stream 358MB -> 44MB/token is ~310MB/token
of DRAM traffic on a ~2.5GB/token total — naive ceiling +12-15%; measured adoption gate
is +10% (design doc pre-registration). Quality gates (KLD drift + multilingual bench +
termination-rate) run separately; this tool measures speed and verifies the crop rows
are actually being consumed (unembed_rows == shortlist count must hold or the engine
hard-errors at load, per ink_vsl.h).

Usage: python vsl_ab.py --out /tmp/vsl_speedab.json
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import pack_ab

FULL = os.environ.get('PACK_FULL', '/Users/sonder/dageno-modelbench/sq10.strata')
VSL = os.environ.get('PACK_VSL', '/Users/sonder/dageno-modelbench/sq10-vsl24k.strata')


def leg_with_env(model, gen, extra_env, strip_env):
    saved = {}
    for k in strip_env:
        if k in os.environ:
            saved[k] = os.environ.pop(k)
    for k, v in extra_env.items():
        if k in os.environ:
            saved[k] = os.environ[k]
        os.environ[k] = v
    try:
        return pack_ab.leg(model, gen)
    finally:
        for k in extra_env:
            os.environ.pop(k, None)
        os.environ.update(saved)


def main():
    if not os.path.exists(VSL):
        raise SystemExit(f'vsl pack missing: {VSL}')
    out = {'model_full': FULL, 'model_vsl': VSL, 'legs': {}}
    rows = leg_with_env(FULL, 192, {}, {'INK_VOCAB_SHORTLIST'})
    out['legs']['full'] = {'rows': rows, 'summary': pack_ab.summarize(rows)}
    rows = leg_with_env(VSL, 192, {'INK_VOCAB_SHORTLIST': '1'}, set())
    out['legs']['vsl'] = {'rows': rows, 'summary': pack_ab.summarize(rows)}
    a = out['legs']['full']['summary']['wallclock_tok_s']
    b = out['legs']['vsl']['summary']['wallclock_tok_s']
    out['verdict'] = {
        'full_tok_s': round(a, 2), 'vsl_tok_s': round(b, 2),
        'speedup': round(b / a, 4) if a else None,
        'expected_gain': 'up to +12-15% by byte-share (314MB/token unembed crop of ~2.5GB total)',
        'adopt_gate': 'speedup >= 1.10 AND separate quality gates (KLD/multilingual/termination) pass',
        'speed_pass': b >= a * 1.10 if a else False,
        'note': 'lossy-by-design: adopt requires the quality gates regardless of speed_pass',
    }
    path = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/tmp/vsl_speedab.json'
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out['verdict']))


if __name__ == '__main__':
    main()
