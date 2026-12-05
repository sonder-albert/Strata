#!/bin/zsh
# GPU queue 69: humaneval canonical CLEAN RERUN v3 — after the compile-contamination fix.
# q49 verdict INVALID: raw generations were correct implementations, but pass@1 scored 0/164
# because (a) answer-terminator special tokens riding the final code line survived extraction
# (compile-time invalid syntax in every candidate) and (b) restated-signature answers used
# standalone lacked the harness prompt's typing imports (NameError). Both fixed in
# humaneval_eval.py, verified PASS 3/3 on the forensic raw outputs.
# chains after queue66 (KLD occupies GPU/CPU for hours; humaneval needs only ~15min GPU).
# Actually chains after queue50 — the immediate KLD leg — to not starve the chain.
#   screen -dmS gpu-queue69 zsh /Users/sonder/dageno-modelbench/tools/gpu_queue69.sh
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue50_done ] || ls /tmp/gpu_queue50_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue69.log
echo "queue69 start $(date)" > $LOG

echo "--- humaneval canonical v3 n164 $(date)" >> $LOG
HUMANEVAL_MODEL=/Users/sonder/dageno-modelbench/sq10.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/humaneval_eval.py \
  --n 164 --parallel 4 --gen 1024 --chat 0.9 --temp 0.6 --seed 42 \
  --out /tmp/humaneval_canonical_v3.json >> $LOG 2>&1
echo "humaneval rc=$? $(date)" >> $LOG

if [ -s /tmp/humaneval_canonical_v3.json ] && python3 -c "
import json,sys
d=json.load(open('/tmp/humaneval_canonical_v3.json'))
det=d.get('detail') or []
nz=sum(1 for r in det if r.get('ntok',0)>0)
# vacuity gate: nonzero-token rows must exist AND pass rate must be consistent with
# the forensic evidence (raw impls were correct): pass1=0 again means STILL-broken harness
sys.exit(0 if (d.get('n',0) >= 150 and nz > 100 and d.get('pass1',0) > 0.0) else 1)" 2>/dev/null; then
  echo done > /tmp/gpu_queue69_done
else
  echo "q69 invalid or still-zero - marking invalid" >> $LOG
  echo done > /tmp/gpu_queue69_done.invalid
fi
echo "GPU QUEUE69 ALL DONE"
