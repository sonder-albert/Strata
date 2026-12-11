#!/bin/bash
cd ~/dageno-modelbench/engram-data
LOG=/tmp/engrammix_chain.log
echo "[$(date +%H:%M:%S)] direct restart (mirror-forced)" >> $LOG
/opt/anaconda3/envs/pytorch_venv/bin/python build_mixture.py --force >> $LOG 2>&1
echo "[$(date +%H:%M:%S)] mixture build rc=$?" >> $LOG
if [ -f engram_mix_train.jsonl ]; then
  /opt/anaconda3/envs/pytorch_venv/bin/python coverage_report.py --jsonl engram_mix_train.jsonl --max-rows 3000 --out engram_mix_coverage.json >> $LOG 2>&1
  echo "[$(date +%H:%M:%S)] coverage rc=$?" >> $LOG
fi
echo "[$(date +%H:%M:%S)] CHAIN-DONE" >> $LOG
