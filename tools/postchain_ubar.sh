#!/bin/bash
# chain-ubar: post-analysis for the 93-ubar-capture eval leg (wave91 spec).
# The capture report file is written exactly once, at the end of the driver's
# main() — existence == capture complete. Fires ubar_analysis.py (dedup fork
# verdict) + ecospec_phase0_analysis.py (EcoSpec sizing) and mirrors both
# reports into ~/dageno-modelbench/eval-results/ so evalrestorer/PIPELINE-STATE
# consumers pick them up through the standard channel.
# screen -dmS uchain bash ~/dageno-modelbench/strata-fork/tools/postchain_ubar.sh
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
SF=/Users/sonder/dageno-modelbench/strata-fork
MARK=/tmp/ubar_analysis_done.marker
while true; do
  if [ -f "$MARK" ]; then exit 0; fi
  if [ -f /tmp/ubar_capture_report.json ]; then
    sleep 10  # let the driver finish flushing its prints
    echo "$(date '+%F %T') ubar capture detected — running analyses" >> /tmp/cb_activation_chain.log
    $PY "$SF/tools/ubar_analysis.py" > /tmp/ubar_analysis_stdout.log 2>&1
    echo "$(date '+%F %T') ubar_analysis rc=$?" >> /tmp/cb_activation_chain.log
    $PY "$SF/tools/ecospec_phase0_analysis.py" > /tmp/ecospec_phase0_stdout.log 2>&1
    echo "$(date '+%F %T') ecospec_phase0 rc=$?" >> /tmp/cb_activation_chain.log
    for f in /tmp/ubar_analysis_report.json /tmp/ecospec_phase0_report.json; do
      [ -f "$f" ] && cp "$f" /Users/sonder/dageno-modelbench/eval-results/
    done
    cp /tmp/ubar_capture_report.json /Users/sonder/dageno-modelbench/eval-results/ 2>/dev/null
    touch "$MARK"
    echo "$(date '+%F %T') uchain complete" >> /tmp/cb_activation_chain.log
    exit 0
  fi
  sleep 300
done
