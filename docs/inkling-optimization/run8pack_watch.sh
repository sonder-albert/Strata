#!/bin/bash
# run8pack_watch: when harvest produces run8-*-sq10.strata packs, enqueue their
# canonical eval legs (gsm8k n150 + loopstress, same protocol as run5 candidates)
# into the orchestrator dropdir. One group file per pack, idempotent.
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
DROP=/tmp/eval_dropdir
SEEN=/tmp/run8pack_enqueued
: > ${SEEN}.init 2>/dev/null
touch "$SEEN" 2>/dev/null
while true; do
  for M in /Users/sonder/dageno-modelbench/run8-*-sq10.strata; do
    [ -f "$M" ] || continue
    tag=$(basename "$M" -sq10.strata)
    grep -q "^$tag\$" "$SEEN" 2>/dev/null && continue
    # wait for the pack to stop growing (pack writes are not atomic)
    sz1=$(stat -f%z "$M" 2>/dev/null || echo 0); sleep 20
    sz2=$(stat -f%z "$M" 2>/dev/null || echo 0)
    [ "$sz1" != "$sz2" ] && continue
    [ "$sz2" -lt 1000000000 ] && continue   # incomplete pack, never enqueue
    /opt/anaconda3/envs/pytorch_venv/bin/python3 - "$M" "$tag" "$DROP" << 'PYEOF'
import json, sys, os
M, tag, drop = sys.argv[1], sys.argv[2], sys.argv[3]
PY = '/opt/anaconda3/envs/pytorch_venv/bin/python'
grp = {'group': tag, 'legs': [
    {'name': f'{tag}-gsm8k',
     'cmd': f"{PY} strata-fork/tools/gsm8k_eval.py --n 150 --temp 0.6 --seed 42 --parallel 4 --gen 4096 --timecap 9600 --boxed --chat 0.9 --out /tmp/gsm8k_{tag}.json",
     'env': {'GSM8K_MODEL': M}, 'out': f'/tmp/gsm8k_{tag}.json', 'planned_n': 150,
     'cap_min': 120, 'kind': 'bench', 'cov_need': 0.95, 'retry_scale': 1.5},
    {'name': f'{tag}-loopstress',
     'cmd': f"{PY} strata-fork/tools/loopstress_eval.py --model {M} --parallel 4 --gen 4096 --temp 0.6 --seed 42 --chat 0.9 --out /tmp/loopstress_{tag}.json",
     'env': {'LOOPSTRESS_MODEL': M}, 'out': f'/tmp/loopstress_{tag}.json', 'planned_n': 1,
     'cap_min': 90, 'kind': 'bench', 'cov_need': 0},
]}
json.dump(grp, open(os.path.join(drop, f'{tag}.json'), 'w'), indent=1)
print(f'enqueued {tag}')
PYEOF
    echo "$tag" >> "$SEEN"
    echo "$(date '+%F %T') enqueued eval group for $tag" >> /tmp/run8pack_watch.log
  done
  sleep 120
done
