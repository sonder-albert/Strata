#!/bin/zsh
# GPU queue 64: INK_SPEC_DEFER_REPAIR real-machine A/B (after q63).
# Verdict keys pre-registered in tools/defer_repair_ab.py docstring.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue63_done ] || ls /tmp/gpu_queue63_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue64.log
echo "queue64 start $(date)" > $LOG

$PY /Users/sonder/dageno-modelbench/strata-fork/tools/defer_repair_ab.py \
  --model /Users/sonder/dageno-modelbench/x-base-trunk-unbound-exp.strata \
  --out /Users/sonder/dageno-modelbench/research/defer_repair_ab.json >> $LOG 2>&1
rc=$?
echo "ab rc=$rc $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

# validity: byte-identical must be decidable (streams nonempty) and non-vacuous
"$PY" /dev/stdin << 'PYEOF' >> $LOG 2>&1
import json, sys
try:
    d = json.load(open('/Users/sonder/dageno-modelbench/research/defer_repair_ab.json'))
    ok = (not d.get('vacuity_flag', True)) and d['baseline']['total_tokens'] > 500
    print('valid' if ok else 'INVALID vacuous-or-empty')
    sys.exit(0 if ok else 1)
except Exception as e:
    print('INVALID parse', e); sys.exit(1)
PYEOF
if [ $? -eq 0 ] && [ -s /Users/sonder/dageno-modelbench/research/defer_repair_ab.json ]; then
  echo done > /tmp/gpu_queue64_done
else
  echo done > /tmp/gpu_queue64_done.invalid
fi
echo "GPU QUEUE64 ALL DONE"
