#!/bin/bash
# ubar expansion capture chain (2026-12-13): three gpurun-guarded rounds,
# parallel-1 batch-1-native protocol per wave91 spec correction.
# screen -dmS ubarexpand bash ~/dageno-modelbench/strata-fork/tools/ubar_expand_chain.sh
GPURUN=/opt/anaconda3/envs/pytorch_venv/bin/python
GU=/Users/sonder/dageno-modelbench/strata-fork/tools/gpurun.py
DRV=/Users/sonder/dageno-modelbench/strata-fork/tools/ubar_capture_expand.py
LOG=/tmp/ubar_expand_chain.log
echo "$(date '+%F %T') chain start" >> "$LOG"
for nd in 1 3 6; do
  echo "$(date '+%F %T') round nd$nd launch" >> "$LOG"
  UBAR_ONLY_ND=$nd UBAR_ROUND_CAP_MIN=20 $GPURUN "$GU" --name ubar-expand-nd$nd \
    --cap-minutes 28 --cooldown-s 120 -- \
    /opt/anaconda3/envs/pytorch_venv/bin/python "$DRV" >> "$LOG" 2>&1
  rc=$?
  echo "$(date '+%F %T') round nd$nd rc=$rc" >> "$LOG"
done
# analysis re-run after expansion (append-safe: loaders concatenate per-nd files)
echo "$(date '+%F %T') analysis rerun" >> "$LOG"
/opt/anaconda3/envs/pytorch_venv/bin/python /Users/sonder/dageno-modelbench/strata-fork/tools/ubar_analysis.py > /tmp/ubar_analysis_stdout2.log 2>&1
echo "$(date '+%F %T') ubar_analysis rc=$?" >> "$LOG"
/opt/anaconda3/envs/pytorch_venv/bin/python /Users/sonder/dageno-modelbench/strata-fork/tools/ecospec_phase0_analysis.py > /tmp/ecospec_phase0_stdout2.log 2>&1
echo "$(date '+%F %T') ecospec rc=$?" >> "$LOG"
for f in /tmp/ubar_analysis_report.json /tmp/ecospec_phase0_report.json /tmp/ubar_expand_report.json; do
  [ -f "$f" ] && cp "$f" /Users/sonder/dageno-modelbench/eval-results/ 2>/dev/null
done
echo "$(date '+%F %T') chain COMPLETE" >> "$LOG"
