#!/bin/bash
# adam-control harvest completion chain — CPU-only (merge_adapter runs on CPU;
# GPU gate in harvest_run8.sh was a false dependency burning wall-clock).
# RAM gate replaces it: skip if wired is already high (eval engine resident).
set -u
cd /Users/sonder/dageno-modelbench/tinker-run8
PY=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
LOG=logs/adam_pack_chain.log
echo "adam pack chain start $(date)" > $LOG
export TINKER_API_KEY=$(cat ~/.tinker/api_key)
MERGE=/Users/sonder/dageno-modelbench/refs/inkling-2-mini-unbound/scripts/v3stack/merge_adapter.py
PACK=/Users/sonder/dageno-modelbench/strata-fork/tools/pack_unbound_strata.py
BASE=/Users/sonder/dageno-modelbench/hf-noloop-v2

# 1) downloads (sequential, resumable)
for STEP in 28 24; do
  OUT=adapter_run8-adam-control_step$STEP
  mkdir -p $OUT
  if ls $OUT/*.safetensors >/dev/null 2>&1; then echo "step$STEP already complete" >> $LOG; continue; fi
  SPATH="tinker://2cbf6458-a102-5cd4-a594-77574c135232:train:0/weights/run8-adam-control-r2-step$STEP"
  echo "--- download step$STEP $(date)" >> $LOG
  for try in 1 2 3 4 5; do
    $PY /Users/sonder/dageno-modelbench/tinker-prime/download_adapter.py --state "$SPATH" --out $OUT >> $LOG 2>&1 && break
    echo "download try$try failed $(date)" >> $LOG
    sleep 60
  done
  ls $OUT/*.safetensors >/dev/null 2>&1 || { echo "step$STEP download FAILED after retries — aborting chain" >> $LOG; echo failed > /tmp/adam_pack_done; exit 1; }
done

# 2) merge+pack, RAM-gated instead of GPU-gated (CPU-only pipeline)
ram_busy() {
  vm_stat | awk '/wired down/ {gsub(/\./,"",$3); print $3*16384/1048576}' | \
    awk '{exit !($1+0 > 30000)}'
}
for STEP in 24 28; do
  PACKOUT=/Users/sonder/dageno-modelbench/run8-adam-control-step${STEP}-sq10.strata
  [ -f "$PACKOUT" ] && { echo "step$STEP pack exists skip" >> $LOG; continue; }
  OUT=adapter_run8-adam-control_step$STEP
  MERGED=merged_run8-adam-control_step$STEP
  while ram_busy; do echo "ram gate: wired high, waiting $(date)" >> $LOG; sleep 120; done
  echo "--- merge step$STEP $(date)" >> $LOG
  $PY $MERGE --base $BASE --adapter $OUT --out $MERGED \
    --parts attn_experts --rounding stochastic --seed 0 \
    --report /Users/sonder/dageno-modelbench/tinker-run8/${MERGED}.merge_report.json >> $LOG 2>&1 \
    || { echo "step$STEP merge FAILED — abort" >> $LOG; echo failed > /tmp/adam_pack_done; exit 1; }
  echo "--- pack step$STEP $(date)" >> $LOG
  $PY $PACK --hf $MERGED --out $PACKOUT --build-tag "run8-adam-control-STEP${STEP}" >> $LOG 2>&1 \
    || { echo "step$STEP PACK FAILED" >> $LOG; echo failed > /tmp/adam_pack_done; exit 1; }
  /bin/rm -rf -- "$MERGED"
  echo "step$STEP pack ok $(date)" >> $LOG
done
echo "ADAM-PACK-DONE $(date)" >> $LOG
echo done > /tmp/adam_pack_done
