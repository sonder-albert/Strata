#!/bin/zsh
# GPU queue 52: vocab-shortlist (INK_VOCAB_SHORTLIST=1) end-to-end GPU validation.
# Owner evidence: docs/inkling-optimization/vocab-shortlist-engine-report.md (Volta,
# commit 7c0d8734a). Mock 67/67 passed; this leg is the missing GPU proof.
# What it proves:
#   1. byte-identity: sq10.strata (full vocab) vs sq10-vsl24k.strata (INK_VOCAB_SHORTLIST=1)
#      on identical greedy traffic — if crop/remap/penalty/copy-prop are all correct,
#      the token streams must be byte-identical (the strongest possible correctness gate).
#   2. witness: INK_VOCAB_SHORTLIST=1 actually activated in leg B (stderr carries the
#      vocab_shortlist line) — a vacuous leg is invalid, not a pass.
#   3. spec acceptance does not collapse: leg-B accepted/offered within tolerance of leg-A
#      (in-graph remap timing risk lives here, not in correctness).
#   4. speed: end-to-end decode tok/s delta — expected +15-25% from unembed traffic cut
#      (358MB -> 44MB per step at SQ10).
# chains after queue51.
#   screen -dmS gpu-queue52 zsh /Users/sonder/dageno-modelbench/tools/gpu_queue52.sh
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue51_done ] || [ -f /tmp/gpu_queue51_done.invalid ]; do sleep 60; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue52.log
echo "queue52 start $(date)" > $LOG

VSL=/Users/sonder/dageno-modelbench/sq10-vsl24k.strata
if [ ! -f "$VSL" ]; then
  echo "vsl pack missing - leg INVALID" >> $LOG
  echo done > /tmp/gpu_queue52_done.invalid
  exit 0
fi

echo "--- vsl byte-identity + speed ab $(date)" >> $LOG
$PY /Users/sonder/dageno-modelbench/strata-fork/tools/dspark_speedab.py \
  --a /Users/sonder/dageno-modelbench/sq10.strata \
  --b "$VSL" \
  --b-env INK_VOCAB_SHORTLIST=1 \
  --out /Users/sonder/dageno-modelbench/research/vsl24k-gpu-ab.json >> $LOG 2>&1
echo "ab rc=$? $(date)" >> $LOG

# validity gates, all three must hold:
#   a) witness present in leg-B stderr (env actually reached the resolver)
#   b) byte-identity: zero diverged requests in the ab json
#   c) leg-B acceptance ratio >= 85% of leg-A (remap timing must not collapse spec)
"$PY" /dev/stdin <<'PYEOF' >> $LOG 2>&1
import json, sys
p = '/Users/sonder/dageno-modelbench/research/vsl24k-gpu-ab.json'
try:
    d = json.load(open(p))
except Exception as e:
    print('INVALID: ab json unreadable:', e); sys.exit(2)
ok = True
# witness: INK_VOCAB_SHORTLIST must have activated in leg B — engine resolver emits
# 'vocab_shortlist' on stderr when active (ink_vsl.h / metal runner load path)
sb = (d.get('stderr_b') or '').lower()
if 'vocab_shortlist' not in sb and 'vsl' not in sb:
    print('INVALID: no vsl witness in leg-B stderr — env var never reached the resolver (vacuous leg)')
    ok = False
# byte-identity: the harness gate itself
if not (d.get('gate') or {}).get('byte_identity'):
    div = d.get('divergences') or {}
    print('FAIL-CORRECTNESS: byte divergence in', len(div), 'requests:', list(div)[:5])
    ok = False
# acceptance: crop-space remap timing must not collapse spec acceptance
ma = (d.get('a') or {}).get('acc_rate') or 0
mb = (d.get('b') or {}).get('acc_rate') or 0
if ma and mb and mb < 0.85 * ma:
    print('FAIL-ACCEPTANCE: leg-B accept %.3f < 85%% of leg-A %.3f' % (mb, ma)); ok = False
sa = (d.get('a') or {}).get('tok_per_s') or 0
sb2 = (d.get('b') or {}).get('tok_per_s') or 0
print('gate ok =', ok, '| accept a/b = %.3f/%.3f' % (ma, mb),
      '| tok/s a/b = %.2f/%.2f speedup=%.3f' % (sa, sb2, sb2 / max(sa, 1e-9)))
sys.exit(0 if ok else 1)
PYEOF

if [ $? -eq 0 ] && [ -s /Users/sonder/dageno-modelbench/research/vsl24k-gpu-ab.json ]; then
  echo "vsl gpu validation PASSED" >> $LOG
  touch /tmp/gpu_queue52_done
else
  echo "vsl gpu validation gate FAILED or json missing - invalid" >> $LOG
  touch /tmp/gpu_queue52_done.invalid
fi
echo "queue52 end $(date)" >> $LOG
echo "GPU QUEUE52 ALL DONE"
