#!/bin/zsh
# sf4-canonical evidence chain for PR #7458 (nvfp4 dense-SF4).
# The PR body's quality evidence is currently P3 short-prompt only — the exact
# "short-context-only" gap the user banned for upstream submissions.
# Waits for run5eval chain completion (GPU serial ordering), then:
#   s1: mmlu n500 on sq10-sf4trunk (same protocol as lb32/base33 legs -> direct A/B)
#   s2: niah long-context grid on sq10-sf4trunk (KV-path unaffected by dense SF4,
#       but this is the long-context evidence the PR lacks)
# NOTE: base sq10 controls already exist — mmlu lb32 leg (/tmp/mmlu_lb32_n500.json)
# uses the identical mc_eval protocol; the compare is valid.
set -u
cd /Users/sonder/dageno-modelbench
LOG=/tmp/sf4_chain.log
echo "sf4 chain armed $(date)" > $LOG
while [ ! -f /tmp/run5_eval_done ]; do sleep 300; done
echo "run5eval done, starting sf4 legs $(date)" >> $LOG

echo "== s1: mmlu sf4trunk n500 ==" >> $LOG
cd /Users/sonder/dageno-modelbench
env MC_MODEL=/Users/sonder/dageno-modelbench/sq10-sf4trunk.strata \
  /opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/gpurun.py --name mmlu-sf4 \
  --cap-minutes 90 --cooldown-s 60 --no-lock -- \
  env MC_MODEL=/Users/sonder/dageno-modelbench/sq10-sf4trunk.strata \
  /opt/anaconda3/envs/pytorch_venv/bin/python strata-fork/tools/mc_eval.py \
  --bench mmlu --n 500 --parallel 4 --chat 0.9 --reasoning --gen 768 \
  --out /tmp/mmlu_sf4trunk_n500.json >> $LOG 2>&1
echo "s1 rc=$? $(date)" >> $LOG

echo "== s2: niah sf4trunk ==" >> $LOG
cd /Users/sonder/dageno-modelbench/strata-fork
env NIAH_MODEL=/Users/sonder/dageno-modelbench/sq10-sf4trunk.strata \
  /opt/anaconda3/envs/pytorch_venv/bin/python /Users/sonder/dageno-modelbench/strata-fork/tools/gpurun.py --name niah-sf4 \
  --cap-minutes 60 --cooldown-s 60 --no-lock -- \
  env NIAH_MODEL=/Users/sonder/dageno-modelbench/sq10-sf4trunk.strata \
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/niah_eval.py \
  --model /Users/sonder/dageno-modelbench/sq10-sf4trunk.strata \
  --out /tmp/niah_sf4trunk.json >> $LOG 2>&1
echo "s2 rc=$? $(date)" >> $LOG
echo done > /tmp/sf4_chain_done
echo "SF4-CHAIN-DONE $(date)" >> $LOG
