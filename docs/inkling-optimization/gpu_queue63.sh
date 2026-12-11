#!/bin/zsh
# GPU queue 63: early-flush probe + A/B (INK_EF_PROF measurement + INK_EARLY_FLUSH).
# nanoattention anatomy (cb-server-v2 update8): early flush recovers the GPU-idle
# bubble during host encoding. q63 measures encode/gpu ratio AND runs the byte-identity
# + speed A/B for INK_EARLY_FLUSH=100 (nanoattention's first threshold).
# Verdict keys (pre-registered):
#   enc/gpu >= 15% at M=1 -> early flush worth it iff A/B shows byte-identical + speedup.
#   enc/gpu < 5% -> REJECT both: encode is not the bottleneck.
#   A/B byte-mismatch -> queue-ordering claim FALSE on M1 Max: kill the experiment,
#     nanoattention's hardware assumption doesn't transfer; document.
# chains after queue62.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue62_done ] || ls /tmp/gpu_queue62_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
export INK_EF_PROF=1
LOG=/tmp/gpu_queue63.log
echo "queue63 start $(date)" > $LOG
[ -f /tmp/inkengine_mc.stderr ] && mv /tmp/inkengine_mc.stderr /tmp/inkengine_mc.stderr.prev

# leg 1: encode/gpu ratio on M=1 no-spec decode traffic
MC_MODEL=/Users/sonder/dageno-modelbench/x-base-trunk-unbound-exp.strata $PY /Users/sonder/dageno-modelbench/strata-fork/tools/mc_eval.py \
  --bench mmlu --n 12 --parallel 1 --chat 0.9 --reasoning \
  --out /tmp/efprof_traffic.json >> $LOG 2>&1
echo "probe leg rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done
grep "EFPROF" /tmp/inkengine_mc.stderr | tail -4 >> $LOG 2>/dev/null
NL=$(grep -c "EFPROF" /tmp/inkengine_mc.stderr 2>/dev/null)
echo "efprof lines: $NL" >> $LOG

# leg 2: early-flush A/B — greedy byte-identity + tok/s, spec ON traffic.
unset INK_EF_PROF
$PY /dev/stdin >> $LOG 2>&1 << 'PYEOF'
import subprocess, os, sys, time, json
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Implement a simple LRU cache in C++ with O(1) get and put. Explain your design choices.",
]
def run(ef):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    if ef: env['INK_EARLY_FLUSH'] = '100'
    p = subprocess.Popen([EXE, '--serve', '--native',
                          '/Users/sonder/dageno-modelbench/x-base-trunk-unbound-exp.strata',
                          '--draft', 'on', '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line: raise RuntimeError('died pre-READY')
        if line.startswith('READY '): break
    rows = []
    for text in PROMPTS:
        ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True)
        p.stdin.write('GEN 256 %s\n' % ','.join(map(str, ids))); p.stdin.flush()
        t0 = time.time(); toks = []
        while time.time() - t0 < 300:
            line = p.stdout.readline()
            if not line: break
            if line.startswith('T '):
                try: toks.append(int(line.split()[1]))
                except Exception: pass
            if line.startswith('DONE '): break
        rows.append((toks, time.time() - t0))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try: p.wait(timeout=20)
    except Exception: p.kill()
    return rows

base = run(False)
efl = run(True)
bt = sum(len(r[0]) for r in base); bs = sum(r[1] for r in base)
et = sum(len(r[0]) for r in efl); es = sum(r[1] for r in efl)
ident = all(a[0] == b[0] for a, b in zip(base, efl))
out = dict(byte_identical=ident,
           base_toks=bt, base_tps=bt/max(1e-9,bs),
           efl_toks=et, efl_tps=et/max(1e-9,es),
           speedup=(et/max(1e-9,es))/(bt/max(1e-9,bs)))
json.dump(out, open('/tmp/earlyflush_ab.json', 'w'), indent=2)
print('earlyflush ab:', json.dumps(out))
PYEOF
rc=$?
echo "ab leg rc=$rc $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

ok=1
[ "$NL" -ge 1 ] || ok=0
[ -s /tmp/earlyflush_ab.json ] || ok=0
if [ $ok -eq 1 ]; then
  echo done > /tmp/gpu_queue63_done
else
  echo done > /tmp/gpu_queue63_done.invalid
fi
echo "GPU QUEUE63 ALL DONE"
