#!/bin/zsh
# q75: noloop-v2-upgrade pack + canonical verdict.
# Waits for CPU-side v2-upgrade pipeline (driver.sh) then:
#   1. pack merged_run5_noloopv2 -> noloopv2-run5-sq10.strata (same recipe as q44)
#   2. MMLU canonical n500 (termination discipline)
#   3. GSM8K canonical n150 (capability non-regression)
# chains after q74 (absolute tail).
#   screen -dmS gpu-q75 zsh /Users/sonder/dageno-modelbench/tools/gpu_queue75.sh
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue74_done ] && [ ! -f /tmp/gpu_queue74_done.invalid ]; do sleep 180; done
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue75.log
echo "queue75 start $(date)" > $LOG

# wait for the CPU pipeline (up to 14h — download is ~2h + extract/apply ~1h)
echo "--- waiting for v2-upgrade cpu pipeline $(date)" >> $LOG
for i in $(seq 1 280); do
  [ -f /tmp/v2upgrade_cpu_done ] && break
  ls /tmp/v2upgrade_cpu_done.invalid* >/dev/null 2>&1 && break
  sleep 180
done
if [ ! -f /tmp/v2upgrade_cpu_done ]; then
  echo "v2-upgrade cpu pipeline failed or timed out" >> $LOG
  echo done > /tmp/gpu_queue75_done.invalid.cpu-pipeline
  exit 1
fi

SRC=/Users/sonder/dageno-modelbench/tinker-run5/merged_run5_noloopv2
OUT=/Users/sonder/dageno-modelbench/noloopv2-run5-sq10.strata

# leg 0: pack
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 20; done
sleep 5
if [ ! -f "$OUT" ]; then
  echo "--- pack noloopv2-run5-sq10 $(date)" >> $LOG
  $PY /Users/sonder/dageno-modelbench/tools/pack_unbound_strata.py \
    --hf "$SRC" \
    --out "$OUT" \
    --build-tag NOLOOPV2-RUN5 >> $LOG 2>&1
  echo "pack rc=$? $(date)" >> $LOG
fi
[ -f "$OUT" ] || { echo "PACK FAILED - abort" >> $LOG; echo done > /tmp/gpu_queue75_done.invalid.pack; exit 1; }

echo "--- mmlu canonical n500 v2+run5 $(date)" >> $LOG
MC_MODEL=$OUT $PY /Users/sonder/dageno-modelbench/strata-fork/tools/mc_eval.py \
  --bench mmlu --n 500 --parallel 4 --chat 0.9 --reasoning \
  --out /Users/sonder/dageno-modelbench/research/v2-upgrade/mmlu_canonical_v2run5.json >> $LOG 2>&1
echo "mmlu rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done
sleep 3

echo "--- gsm8k canonical n150 v2+run5 $(date)" >> $LOG
GSM8K_MODEL=$OUT GSM8K_MAXCTX=8192 $PY /Users/sonder/dageno-modelbench/strata-fork/tools/gsm8k_eval.py \
  --n 150 --temp 0.6 --seed 42 --parallel 4 --gen 4096 --timecap 10800 \
  --chat 0.9 --boxed \
  --env STRATA_METAL_KEEPALIVE_MS=0 \
  --out /Users/sonder/dageno-modelbench/research/v2-upgrade/gsm8k_canonical_v2run5.json >> $LOG 2>&1
echo "gsm8k rc=$? $(date)" >> $LOG

# leg 3: ctrlgate-merged variant (q54 verdict: quality-positive, production-merge candidate).
# sidecar is runtime-loaded via --ctrlgate-bias; same pack, eval-only difference.
BIAS=/Users/sonder/dageno-modelbench/research/ctrlgate/ctrlgate_bias.safetensors
if [ -f "$BIAS" ]; then
  echo "--- mmlu canonical n500 v2+run5+ctrlgate $(date)" >> $LOG
  while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done
  sleep 3
  MC_MODEL=$OUT MC_EXTRA_FLAGS="--ctrlgate-bias $BIAS" $PY /Users/sonder/dageno-modelbench/strata-fork/tools/mc_eval.py \
    --bench mmlu --n 500 --parallel 4 --chat 0.9 --reasoning \
    --out /Users/sonder/dageno-modelbench/research/v2-upgrade/mmlu_canonical_v2run5_ctrlgate.json >> $LOG 2>&1
  echo "mmlu ctrlgate rc=$? $(date)" >> $LOG
  while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done
  sleep 3
  echo "--- gsm8k canonical n150 v2+run5+ctrlgate $(date)" >> $LOG
  GSM8K_MODEL=$OUT GSM8K_MAXCTX=8192 GSM8K_EXTRA_FLAGS="--ctrlgate-bias $BIAS" $PY /Users/sonder/dageno-modelbench/strata-fork/tools/gsm8k_eval.py \
    --n 150 --temp 0.6 --seed 42 --parallel 4 --gen 4096 --timecap 10800 \
    --chat 0.9 --boxed \
    --env STRATA_METAL_KEEPALIVE_MS=0 \
    --out /Users/sonder/dageno-modelbench/research/v2-upgrade/gsm8k_canonical_v2run5_ctrlgate.json >> $LOG 2>&1
  echo "gsm8k ctrlgate rc=$? $(date)" >> $LOG
fi

ok=1
for f in /Users/sonder/dageno-modelbench/research/v2-upgrade/mmlu_canonical_v2run5.json /Users/sonder/dageno-modelbench/research/v2-upgrade/gsm8k_canonical_v2run5.json; do
  [ -s $f ] || ok=0
done
n_mmlu=$(python3 -c "import json;print(json.load(open('/Users/sonder/dageno-modelbench/research/v2-upgrade/mmlu_canonical_v2run5.json')).get('n',0))" 2>/dev/null || echo 0)
n_gsm=$(python3 -c "import json;print(json.load(open('/Users/sonder/dageno-modelbench/research/v2-upgrade/gsm8k_canonical_v2run5.json')).get('n',0))" 2>/dev/null || echo 0)
echo "validity: mmlu n=$n_mmlu gsm8k n=$n_gsm" >> $LOG
[ "${n_mmlu:-0}" -ge 400 ] 2>/dev/null || ok=0
[ "${n_gsm:-0}" -ge 100 ] 2>/dev/null || ok=0
if [ $ok -eq 1 ]; then
  echo done > /tmp/gpu_queue75_done
else
  echo "q75 INCOMPLETE - invalid" >> $LOG
  echo done > /tmp/gpu_queue75_done.invalid
fi
echo "GPU QUEUE75 ALL DONE $(date)" >> $LOG
