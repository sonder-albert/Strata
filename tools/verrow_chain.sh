#!/bin/zsh
set -u
LOG=/tmp/verrow_chain.log
echo "verrow chain armed $(date) v2(two-arm)" >> $LOG
while [ ! -f /tmp/sf4_chain_done ]; do sleep 300; done
echo "sf4 done, running verrow cost probes $(date)" >> $LOG
cd /Users/sonder/dageno-modelbench
BIAS=/Users/sonder/dageno-modelbench/release/ctrlgate-v1/ctrlgate_bias.safetensors

echo "== arm A: base sq10 ==" >> $LOG
PROBE_VERROW=/tmp/verrow_base.jsonl /opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/gpurun.py --name verrow-base \
  --cap-minutes 30 --cooldown-s 60 --no-lock -- \
  env PROBE_VERROW=/tmp/verrow_base.jsonl /opt/anaconda3/envs/pytorch_venv/bin/python tools/verrow_cost_probe.py >> $LOG 2>&1
echo "armA rc=$? $(date)" >> $LOG

echo "== arm B: sq10 + ctrlgate bias ==" >> $LOG
PROBE_VERROW=/tmp/verrow_ctrlgate.jsonl PROBE_EXTRA_FLAGS="--ctrlgate-bias $BIAS" /opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/gpurun.py --name verrow-ctrlgate \
  --cap-minutes 30 --cooldown-s 60 --no-lock -- \
  env PROBE_VERROW=/tmp/verrow_ctrlgate.jsonl PROBE_EXTRA_FLAGS="--ctrlgate-bias $BIAS" /opt/anaconda3/envs/pytorch_venv/bin/python tools/verrow_cost_probe.py >> $LOG 2>&1
echo "armB rc=$? $(date)" >> $LOG

echo "== decomposition analysis ==" >> $LOG
/opt/anaconda3/envs/pytorch_venv/bin/python tools/verrow_cost_decomp.py /tmp/verrow_base.jsonl /tmp/verrow_ctrlgate.jsonl >> $LOG 2>&1
echo "decomp rc=$? $(date)" >> $LOG
/opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/dcut_costfit.py /tmp/verrow_base.jsonl >> $LOG 2>&1
echo done > /tmp/verrow_chain_done
echo "VERROW-CHAIN-DONE $(date)" >> $LOG
