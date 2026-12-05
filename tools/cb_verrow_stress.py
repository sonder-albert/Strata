"""Stress merged verify: 4 slots x 128 tokens, INK_VERROW_DUMP capture.
Analyzes top1-top2 margin distribution to size the near-tie exposure."""
import os, subprocess, time, json, collections

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'
DUMP = '/tmp/verrow.jsonl'
if os.path.exists(DUMP): os.unlink(DUMP)

def run(batch_prompts, gen=128):
    env = dict(os.environ)
    env['INK_SPEC_BATCH'] = '1'
    env['STRATA_INK_NO_AMAX'] = '1'
    env['INK_VERROW_DUMP'] = DUMP
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', str(len(batch_prompts)), '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    for k, ids in enumerate(batch_prompts):
        p.stdin.write('GENERATE r%d %d ' % (k, gen) + ','.join(map(str, ids)) + '\n')
    p.stdin.flush()
    done = set()
    t0 = time.time()
    while len(done) < len(batch_prompts) and time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('DONE r'):
            done.add(int(line.split()[1][1:]))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=30)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(TOK)
texts = [
    "Write a long python implementation of an LRU cache with type hints and docstrings.",
    "Write a detailed technical explanation of how transformer attention works, with formulas.",
    "Write a story about a dragon learning to write code in a cave.",
    "List and explain twenty common python pitfalls for beginners.",
]
prompts = [tok.encode(t) for t in texts]
run(prompts)
rows = []
with open(DUMP) as f:
    for line in f:
        try: rows.append(json.loads(line))
        except: pass
print(f'verrow rows: {len(rows)}')
margins = []
for r in rows:
    if 'top1v' in r and 'top2v' in r:
        margins.append(r['top1v'] - r['top2v'])
if margins:
    import statistics
    near = sum(1 for m in margins if m < 0.05)
    tiny = sum(1 for m in margins if m < 0.01)
    print(f'cand rows: {len(margins)} | margin<0.05: {near} ({100*near/len(margins):.1f}%) | margin<0.01: {tiny}')
    print(f'margin p10={sorted(margins)[len(margins)//10]:.4f} median={statistics.median(margins):.4f}')
else:
    print('no cand rows in dump (use_cand path not hit?)')
