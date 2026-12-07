#!/bin/bash
# chain-stockbase: fire the three-way base-selection verdict the moment the
# stock-base-math500-canonical leg (91) writes its result json. The eval script
# writes the json exactly once at completion (math500_eval.py:175-186), so a
# parseable file == complete leg. Advisory verdict only — no config changes.
# screen -dmS sbchain bash ~/dageno-modelbench/strata-fork/tools/postchain_stockbase.sh
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
SF=/Users/sonder/dageno-modelbench/strata-fork
MARK=/tmp/stockbase_verdict_done.marker
while true; do
  if [ -f "$MARK" ]; then exit 0; fi
  if [ -f /tmp/math500_stock-base.json ]; then
    if $PY -c "import json;json.load(open('/tmp/math500_stock-base.json'))" 2>/dev/null; then
      sleep 5
      echo "$(date '+%F %T') stock math500 landed — running three-way verdict" >> /tmp/cb_activation_chain.log
      $PY "$SF/tools/stockbase_verdict.py" > /tmp/stockbase_verdict_stdout.log 2>&1
      echo "$(date '+%F %T') stockbase_verdict rc=$?" >> /tmp/cb_activation_chain.log
      touch "$MARK"
      exit 0
    fi
  fi
  sleep 180
done
