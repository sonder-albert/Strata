#!/bin/zsh
# GPU queue 63: INK_EF_PROF encode-vs-GPU-time measurement (early-flush precondition).
# nanoattention anatomy (cb-server-v2 update8) says early flush recovers the GPU-idle
# bubble during host encoding — but only if host encode time is a real fraction of step
# time on OUR workload. This leg measures it on real decode traffic before surgery.
# Verdict keys (pre-registered):
#   enc/gpu >= 15% at M=1 -> early flush ADOPT-candidate, implement split commits.
#   enc/gpu < 5% -> REJECT: encode is not the bottleneck, deprioritize.
#   between -> gray: implement only if trivial (split_runs primitive already exists).
# chains after queue62.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue62_done ] || ls /tmp/gpu_queue62_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
export INK_EF_PROF=1
LOG=/tmp/gpu_queue63.log
echo "queue63 start $(date)" > $LOG
rm -f /tmp/inkengine_mc.stderr.prev 2>/dev/null
[ -f /tmp/inkengine_mc.stderr ] && mv /tmp/inkengine_mc.stderr /tmp/inkengine_mc.stderr.prev

# M=1 no-spec decode traffic (draft off in mc_eval's serve line): the 48-visit trunk
# step is exactly the encode-bound workload early flush would target.
MC_MODEL=/Users/sonder/dageno-modelbench/x-base-trunk-unbound-exp.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/mc_eval.py \
  --bench mmlu --n 12 --parallel 1 --chat 0.9 --reasoning \
  --out /tmp/efprof_traffic.json >> $LOG 2>&1
echo "traffic rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

grep "EFPROF" /tmp/inkengine_mc.stderr | tail -5 >> $LOG 2>/dev/null
NL=$(grep -c "EFPROF" /tmp/inkengine_mc.stderr 2>/dev/null)
echo "efprof lines: $NL" >> $LOG
if [ "$NL" -ge 1 ]; then
  echo done > /tmp/gpu_queue63_done
else
  echo done > /tmp/gpu_queue63_done.invalid.no-witness
fi
echo "GPU QUEUE63 ALL DONE"
