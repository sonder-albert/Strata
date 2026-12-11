#!/bin/zsh
# GPU queue 65: noloop canonical completion — ARC-C + think-length analysis.
# Publication gate (user directive): canonical benches run full before HF/upstream.
# q44 covered MMLU+GSM8K; ARC-C is the remaining tier-2 canonical for the
# termination-discipline verdict (72/1172 sq10 noparse baseline comparison).
# mc_eval now records gen_tokens, so the pre-registered think-length distribution
# comparison (raspy "-45.6% mean thinking" claim replication) becomes computable.
# Chains after queue64.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue64_done ] || ls /tmp/gpu_queue64_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue65.log
echo "queue65 start $(date)" > $LOG

echo "--- arc-c canonical n500 NOLOOP $(date)" >> $LOG
MC_MODEL=/Users/sonder/dageno-modelbench/noloop-sq10.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/mc_eval.py \
  --bench arc-c --n 500 --parallel 4 --chat 0.9 --reasoning \
  --out /tmp/arcc_canonical_noloop.json >> $LOG 2>&1
echo "arcc rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done
sleep 3

# think-length distribution analysis across canonical runs that have gen_tokens
echo "--- think-length analysis $(date)" >> $LOG
"$PY" /dev/stdin <<'PYEOF' >> $LOG 2>&1
import json, os, statistics as st
def tlen(path):
    if not os.path.exists(path): return None
    d = json.load(open(path))
    rows = d.get('details') or []
    lens = [r['gen_tokens'] for r in rows if 'gen_tokens' in r]
    if not lens: return None
    return {'n': len(lens), 'mean': round(st.mean(lens),1), 'median': st.median(lens),
            'p90': sorted(lens)[int(0.9*len(lens))]}
out = {}
for path, label in [('/tmp/arcc_canonical_noloop.json','arcc_noloop'),
                    ('/tmp/mmlu_canonical_noloop.json','mmlu_noloop'),
                    ('/tmp/mmlu_canonical_hybrid.json','mmlu_hybrid')]:
    r = tlen(path)
    out[label] = r or 'gen_tokens missing (pre-instrumentation run)'
    print(label, out[label])
json.dump(out, open('/Users/sonder/dageno-modelbench/research/thinklen_canonical.json','w'), indent=1)
PYEOF

# validity
if [ -f /tmp/arcc_canonical_noloop.json ]; then
  echo done > /tmp/gpu_queue65_done
else
  echo done > /tmp/gpu_queue65_done.invalid
fi
echo "GPU QUEUE65 ALL DONE"
