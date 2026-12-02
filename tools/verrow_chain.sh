#!/bin/zsh
set -u
LOG=/tmp/verrow_chain.log
echo "verrow chain armed $(date)" > $LOG
while [ ! -f /tmp/sf4_chain_done ]; do sleep 300; done
echo "sf4 done, running verrow cost probe $(date)" >> $LOG
cd /Users/sonder/dageno-modelbench
/opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/gpurun.py --name verrow-cost \
  --cap-minutes 30 --cooldown-s 60 --no-lock -- \
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/verrow_cost_probe.py >> $LOG 2>&1
rc=$?
echo "probe rc=$rc $(date)" >> $LOG
if [ $rc -eq 0 ]; then
  /opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/dcut_costfit.py /tmp/verrow_cost.jsonl >> $LOG 2>&1
  echo "costfit rc=$? $(date)" >> $LOG
fi
echo done > /tmp/verrow_chain_done
echo "VERROW-CHAIN-DONE $(date)" >> $LOG
