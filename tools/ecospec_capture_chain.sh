#!/bin/bash
# EcoSpec Phase-1 capture chain (2026-12-13): three gpurun-guarded rounds,
# batch-1 parallel-1 + STRATA_INK_SPEC=block aligned-key protocol.
# screen -dmS ecospeccap bash ~/dageno-modelbench/strata-fork/tools/ecospec_capture_chain.sh
GPURUN=/opt/anaconda3/envs/pytorch_venv/bin/python
GU=/Users/sonder/dageno-modelbench/strata-fork/tools/gpurun.py
DRV=/Users/sonder/dageno-modelbench/strata-fork/tools/ecospec_capture.py
LOG=/tmp/ecospec_capture_chain.log
echo "$(date '+%F %T') chain start" >> "$LOG"
for nd in 1 3 6; do
  echo "$(date '+%F %T') round nd$nd launch" >> "$LOG"
  ECOSPEC_ONLY_ND=$nd ECOSPEC_ROUND_CAP_MIN=11 $GPURUN "$GU" --name ecospec-cap-nd$nd \
    --cap-minutes 14 --cooldown-s 90 -- \
    /opt/anaconda3/envs/pytorch_venv/bin/python "$DRV" >> "$LOG" 2>&1
  rc=$?
  echo "$(date '+%F %T') round nd$nd rc=$rc" >> "$LOG"
done
echo "$(date '+%F %T') chain CAPTURE-COMPLETE" >> "$LOG"
for f in /tmp/ecospec_capture_report.json; do
  [ -f "$f" ] && cp "$f" /Users/sonder/dageno-modelbench/eval-results/ 2>/dev/null
done
