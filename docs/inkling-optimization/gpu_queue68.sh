#!/bin/zsh
# GPU queue 68: TML-d24-varloop per-pass NLL monotonicity probe (wave43 first action).
# Verdict keys pre-registered:
#   NLL(count1) > NLL(count2) > NLL(count3) strict-monotone and step1->2 clearly above noise
#     -> LoopCD weak-to-strong premise ALIVE on the variable-trained sibling; LoopCD research unblocked
#   any non-monotonicity -> premise DEAD even on varloop-trained model; LoopCD sealed permanently
# Secondary readout: the count2-final vs count3-final gap approximates the weak-strong delta
# that LoopCD extrapolation omega would amplify — determines whether there is anything to amplify.
# Engine: llama.cpp perplexity (teacher-forced sliding-window NLL), pass count via
#   --override-kv inkling2_loop.loop.count=int:N (PR #32694+).
# NOTE: IQ4_NL imatrix calibrated at 3-pass; quantization error distribution at 1-2 passes
# may skew slightly — part of the measurement, noted in interpretation.
# chains after queue67. Requires /tmp/dl-varloop.done.
#   screen -dmS gpu-queue68 zsh /Users/sonder/dageno-modelbench/tools/gpu_queue68.sh
set -u
cd /Users/sonder/dageno-modelbench
while [ ! -f /tmp/gpu_queue67_done ] || ls /tmp/gpu_queue67_done.invalid* >/dev/null 2>&1; do sleep 120; done
while [ ! -f /tmp/dl-varloop.done ]; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1 || pgrep -f "llama-perplexity" > /dev/null 2>&1; do sleep 20; done
sleep 5
LOG=/tmp/gpu_queue68.log
echo "queue68 start $(date)" > $LOG
BIN=/Users/sonder/llama-build/llama.cpp/build/bin
MODEL=/Users/sonder/dageno-modelbench/gguf/TML-d24-varloop-research-IQ4_NL.gguf
TXT=/Users/sonder/dageno-modelbench/gguf/wiki2test.txt
RES=/Users/sonder/dageno-modelbench/research/varloop-nll
mkdir -p $RES

# smoke: 32-token generation to verify IQ4_NL metal kernels exist (not silent CPU fallback)
echo "--- smoke $(date)" >> $LOG
timeout 300 $BIN/llama-cli -m $MODEL \
  --override-kv inkling2_loop.loop.count=int:3 \
  -p "The capital of France is" -n 32 -ngl 99 --no-mmproj -no-cnv >> $LOG 2>&1
echo "smoke rc=$? $(date)" >> $LOG

for N in 1 2 3; do
  echo "--- ppl count=$N $(date)" >> $LOG
  $BIN/llama-perplexity -m $MODEL \
    --override-kv inkling2_loop.loop.count=int:$N \
    -f $TXT -c 512 --chunks 16 -ngl 99 -fa auto --no-mmproj \
    > $RES/ppl-count$N.log 2>&1
  echo "ppl$N rc=$? $(date)" >> $LOG
  grep -E "Final estimate|PPL" $RES/ppl-count$N.log | tail -2 >> $LOG
done

python3 - << 'PYEOF' >> $LOG 2>&1
import re, sys, json
res = {}
ok = True
for n in (1, 2, 3):
    try:
        txt = open(f'/Users/sonder/dageno-modelbench/research/varloop-nll/ppl-count{n}.log').read()
        m = re.search(r'Final estimate: PPL = ([\d.]+)', txt)
        if not m:
            m = re.search(r'perplexity[:\s]+([\d.]+)', txt, re.I)
        res[n] = float(m.group(1)) if m else None
        if res[n] is None: ok = False
    except Exception:
        res[n] = None; ok = False
print('ppl:', res)
if ok:
    mono = res[1] > res[2] > res[3]
    verdict = 'PREMISE-ALIVE' if mono else 'PREMISE-DEAD'
    print('monotone:', mono, 'verdict:', verdict)
    json.dump({'ppl': res, 'monotone': mono, 'verdict': verdict},
              open('/Users/sonder/dageno-modelbench/research/varloop-nll/verdict.json', 'w'), indent=2)
    sys.exit(0)
print('INVALID: missing ppl values')
sys.exit(1)
PYEOF
if [ $? -eq 0 ]; then
  echo done > /tmp/gpu_queue68_done
else
  echo done > /tmp/gpu_queue68_done.invalid
fi
echo "GPU QUEUE68 ALL DONE"
