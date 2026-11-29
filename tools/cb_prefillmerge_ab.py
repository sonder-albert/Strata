"""Staggered admission: slot 1+2 arrive while slot 0 is still prefilling/decoding.
A/B: INK_SPEC_BATCH_PREFILL unset vs 1. Gate: identical tokens."""
import os, subprocess, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'

def run(prompts, gen, prefill_flag):
    env = dict(os.environ)
    if prefill_flag:
        env['INK_SPEC_BATCH_PREFILL'] = '1'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', str(len(prompts)), '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    # stagger: submit slot0 (long prompt), then after 2s the others
    p.stdin.write('GENERATE r0 %d ' % gen + ','.join(map(str, prompts[0])) + '\n')
    p.stdin.flush()
    time.sleep(2)
    for k in range(1, len(prompts)):
        p.stdin.write('GENERATE r%d %d ' % (k, gen) + ','.join(map(str, prompts[k])) + '\n')
    p.stdin.flush()
    outs = {k: [] for k in range(len(prompts))}
    done = set()
    t0 = time.time()
    while len(done) < len(prompts) and time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('T r'):
            parts = line.split()
            outs[int(parts[1][1:])].append(int(parts[2]))
        elif line.startswith('DONE r'):
            done.add(int(line.split()[1][1:]))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=30)
    return outs

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(TOK)
long_text = "Write a very detailed chapter-by-chapter outline of a textbook on operating systems. " * 8
prompts = [
    tok.encode(long_text),
    tok.encode("Write a python function for binary search."),
    tok.encode("Explain recursion in two sentences."),
]
a = run(prompts, 96, prefill_flag=False)
b = run(prompts, 96, prefill_flag=True)
for k in range(len(prompts)):
    ta, tb = a[k], b[k]
    same = ta == tb
    nd = sum(1 for x, y in zip(ta, tb) if x != y)
    print(f'slot{k}: n={len(ta)}/{len(tb)} identical={same} ndiff={nd}')
    if not same:
        for i, (x, y) in enumerate(zip(ta, tb)):
            if x != y:
                print(f'  first diff @{i}: base={x}({tok.decode([x])!r}) merged={y}({tok.decode([y])!r})')
                break
