#!/bin/zsh
# GPU queue 11: dspark-distill activation A/B.
# Question: does sq10-dsparkdistill.strata (distilled MTP, +41% offline prefix acceptance)
# translate into real tok/s gain on the Metal engine, without quality regression?
# Chains after queue10 (bisect matrix). Fixed protocol: gen 768 where eval, same prompts.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue10_done ] || [ -f /tmp/gpu_queue10_done.invalid ]; do sleep 60; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue11.log
echo "queue11 start $(date)" > $LOG
EXE=/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling

# leg 1: smoke — the repacked pack must load and produce coherent greedy text
echo "--- distill smoke $(date)" >> $LOG
$PY - > /tmp/distill_smoke.log 2>&1 << 'PYEOF'
import subprocess, os, sys, time
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
env = dict(os.environ); env['STRATA_METAL_KEEPALIVE_MS'] = '0'
p = subprocess.Popen([EXE, '--serve', '--native', '/Users/sonder/dageno-modelbench/sq10-dsparkdistill.strata',
                      '--draft', 'on', '--parallel', '1', '--max-context', '2048'],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
ready = False
t0 = time.time()
lines = []
while time.time() - t0 < 600:
    line = p.stdout.readline()
    if not line: break
    lines.append(line)
    if line.startswith('READY '): ready = True; break
print('READY' if ready else 'NO-READY', flush=True)
if ready:
    # GEN protocol: greedy 80 tokens on a simple math prompt
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    prompt = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?"
    ids = tok.apply_chat_template([{'role':'user','content':prompt}], add_generation_prompt=True)
    p.stdin.write('GEN ' + ','.join(map(str, ids)) + ' 80 0.0\n')
    p.stdin.flush()
    t0 = time.time()
    while time.time() - t0 < 120:
        line = p.stdout.readline()
        if not line: break
        lines.append(line)
        if line.startswith('DONE ') or line.startswith('TOKENS '):
            print(line.strip(), flush=True)
            if line.startswith('TOKENS '):
                out_ids = [int(x) for x in line.split()[1].split(',')]
                print('TEXT:', tok.decode(out_ids)[:400], flush=True)
                break
    p.stdin.write('QUIT\n'); p.stdin.flush()
    time.sleep(2)
try: p.kill()
except Exception: pass
print('--- engine output tail ---')
print(''.join(lines[-15:]))
PYEOF
grep -q "^READY" /tmp/distill_smoke.log && echo "smoke READY" >> $LOG || { echo "SMOKE FAILED — aborting queue11" >> $LOG; echo done > /tmp/gpu_queue11_done; exit 1; }
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done

# leg 2: gsm8k quality control — distilled pack must not regress vs sq10 baseline
# (n150 gen768 same protocol as the redo chain; compare against the queue8 passes3 control)
echo "--- gsm8k sq10-dsparkdistill $(date)" >> $LOG
GSM8K_MODEL=/Users/sonder/dageno-modelbench/sq10-dsparkdistill.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/gsm8k_eval.py \
  --n 150 --temp 0.6 --seed 42 --parallel 4 --gen 768 \
  --env STRATA_METAL_KEEPALIVE_MS=0 \
  --out /tmp/gsm8k_sq10distill.json >> $LOG 2>&1
echo done-gsm8k-distill >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 15; done

# leg 3: speed A/B — same-length generation on both packs, spec on, compare tok/s + accept counters
echo "--- speed AB $(date)" >> $LOG
$PY /Users/sonder/dageno-modelbench/strata-fork/tools/dspark_speed_ab.py \
  --a /Users/sonder/dageno-modelbench/sq10.strata \
  --b /Users/sonder/dageno-modelbench/sq10-dsparkdistill.strata \
  --out /tmp/distill_speedab.json >> $LOG 2>&1 
echo done-speedab >> $LOG

echo done > /tmp/gpu_queue11_done
echo "GPU QUEUE11 ALL DONE"
