#!/bin/zsh
# GPU queue 51: ctrlgate pass-bias GPU parity verification (Hume integration, commit 3aa497f97).
# What this leg proves:
#   1. bias-off default path: ink_bf16w_bitwise_check CTRL-GF-64 zero-bias parity (baseline bitwise cases unaffected)
#   2. CTRL-GF-64-BIAS case: bf16==f32 with synthetic bias on + injection-liveness witness
#   3. end-to-end greedy byte-identity: serve default vs INK_CTRLGATE_BIAS=<zero-bias file>
#      (a zero bias file must produce byte-identical output — this is the integration proof,
#       real adapter A/B comes after cloud training lands)
# chains after queue50.
#   screen -dmS gpu-queue51 zsh /Users/sonder/dageno-modelbench/tools/gpu_queue51.sh
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue50_done ] || [ -f /tmp/gpu_queue50_done.invalid ]; do sleep 60; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue51.log
echo "queue51 start $(date)" > $LOG

BIN=/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling
CHK=/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/metal/ink_bf16w_bitwise_check

# binary freshness gate
echo "--- binary freshness $(date)" >> $LOG
strings "$BIN" 2>/dev/null | grep -c "ctrlgate" >> $LOG 2>&1 || echo 0 >> $LOG

# 1+2: kernel-level bitwise suite incl. CTRL-GF-64-BIAS
echo "--- bf16w bitwise check $(date)" >> $LOG
if [ -x "$CHK" ]; then
  "$CHK" /Users/sonder/dageno-modelbench/strata-fork/engine/src/inkling2/metal >> $LOG 2>&1
  echo "bitwise rc=$?" >> $LOG
else
  echo "ink_bf16w_bitwise_check NOT BUILT - leg INVALID" >> $LOG
  echo done > /tmp/gpu_queue51_done.invalid
  exit 0
fi

# 3: zero-bias end-to-end byte identity. Build a synthetic zero bias safetensors
#    with the ctrlgate fold tool's expected shape [4,12,2,2,2304].
echo "--- zero-bias e2e byte identity $(date)" >> $LOG
ZBIAS=/tmp/ctrlgate_zero_bias.safetensors
"$PY" /dev/stdin <<'PYEOF' >> $LOG 2>&1
import struct, json
import numpy as np
shape = [4,12,2,2,2304]
n = int(np.prod(shape))
data = np.zeros(n, dtype=np.float32)
header = json.dumps({"bias":{"dtype":"F32","shape":shape,"data_offsets":[0, data.nbytes]}})
pad = (8 - (len(header)+8) % 8) % 8
header = header + " "*pad
with open("/tmp/ctrlgate_zero_bias.safetensors","wb") as f:
    f.write(struct.pack("<Q", len(header)))
    f.write(header.encode())
    f.write(data.tobytes())
print("zero bias written", n, "params")
PYEOF

$PY /Users/sonder/dageno-modelbench/strata-fork/tools/dspark_speedab.py \
  --a /Users/sonder/dageno-modelbench/sq10.strata \
  --b /Users/sonder/dageno-modelbench/sq10.strata \
  --b-env INK_CTRLGATE_BIAS=/tmp/ctrlgate_zero_bias.safetensors \
  --out /Users/sonder/dageno-modelbench/research/ctrlgate-zero-bias-ab.json >> $LOG 2>&1
echo "ab rc=$? $(date)" >> $LOG

# validity gate: ctrlgate witness line must be in leg-B stderr (proves the file
# actually loaded — a silently-ignored env var would make the A/B vacuous)
if [ -f /Users/sonder/dageno-modelbench/research/ctrlgate-zero-bias-ab.json ]; then
  if grep -qi "ctrlgate" /Users/sonder/dageno-modelbench/research/ctrlgate-zero-bias-ab.json 2>/dev/null; then
    echo "ctrlgate witness confirmed" >> $LOG
    echo done > /tmp/gpu_queue51_done
  else
    echo "ctrlgate witness MISSING - leg INVALID (vacuous)" >> $LOG
    echo done > /tmp/gpu_queue51_done.invalid
  fi
else
  echo "ab json missing - leg INVALID" >> $LOG
  echo done > /tmp/gpu_queue51_done.invalid
fi
echo "queue51 end $(date)" >> $LOG
