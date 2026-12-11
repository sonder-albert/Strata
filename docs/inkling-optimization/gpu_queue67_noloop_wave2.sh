#!/bin/zsh
# GPU queue 67: noloop canonical completion wave 2 (renumbered from 66 — collision with KLD queue66) — HumanEval + MATH-500.
# Publication gate (user directive): full canonical bench sweep before HF/upstream.
# q44=MMLU/GSM8K done, q65=ARC-C armed; this leg covers code + competition math.
# Chains after queue66 (KLD leg, Zeno).
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue66_done ] || ls /tmp/gpu_queue66_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue67.log
echo "queue67 start $(date)" > $LOG

echo "--- humaneval canonical NOLOOP $(date)" >> $LOG
HUMANEVAL_MODEL=/Users/sonder/dageno-modelbench/noloop-sq10.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/humaneval_eval.py \
  --out /tmp/humaneval_canonical_noloop.json >> $LOG 2>&1
echo "humaneval rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done
sleep 3

echo "--- math500 canonical NOLOOP $(date)" >> $LOG
MATH_MODEL=/Users/sonder/dageno-modelbench/noloop-sq10.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/math500_eval.py \
  --out /tmp/math500_canonical_noloop.json >> $LOG 2>&1
echo "math500 rc=$? $(date)" >> $LOG

n_he=$(python3 -c "import json;d=json.load(open('/tmp/humaneval_canonical_noloop.json'));print(d.get('n',0))" 2>/dev/null || echo 0)
n_math=$(python3 -c "import json;d=json.load(open('/tmp/math500_canonical_noloop.json'));print(d.get('n',0))" 2>/dev/null || echo 0)
echo "validity: he n=$n_he math n=$n_math" >> $LOG
if [ "${n_he:-0}" -ge 100 ] && [ "${n_math:-0}" -ge 400 ]; then
  echo done > /tmp/gpu_queue67_done
else
  echo done > /tmp/gpu_queue67_done.invalid
fi
echo "GPU QUEUE67 ALL DONE"
