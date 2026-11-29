"""CB-server spec_batch A/B: multi-slot traffic, tokens INK_SPEC_BATCH on vs off.
Gate: same greedy stream. Measures the near-tie flip rate in real conditions."""
import os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'

def run(batch_prompts, spec_batch, gen=64, draft='auto'):
    env = dict(os.environ)
    env['INK_SPEC_BATCH'] = str(spec_batch)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', draft,
                          '--parallel', str(len(batch_prompts)), '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    # submit all prompts as external GEN requests with distinct ids
    for k, ids in enumerate(batch_prompts):
        p.stdin.write('GENERATE r%d %d ' % (k, gen) + ','.join(map(str, ids)) + '\n')
    p.stdin.flush()
    outs = {k: [] for k in range(len(batch_prompts))}
    done = set()
    t0 = time.time()
    while len(done) < len(batch_prompts):
        line = p.stdout.readline()
        if not line: break
        if line.startswith('T r'):
            parts = line.split()
            rid = parts[1]
            k = int(rid[1:])
            outs[k].append(int(parts[2]))
        elif line.startswith('DONE r'):
            parts = line.split()
            done.add(int(parts[1][1:]))
        elif time.time() - t0 > 180:
            break
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=30)
    return outs

if __name__ == '__main__':
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    texts = [
        "Write a python function to reverse a linked list.",
        "Explain the difference between TCP and UDP in two sentences.",
        "What is 128 times 64? Compute step by step.",
    ]
    prompts = [tok.encode(t) for t in texts]
    print('submitting', len(prompts), 'concurrent requests')
    a = run(prompts, 0)
    b = run(prompts, 1)
    for k in range(len(prompts)):
        ta, tb = a[k], b[k]
        same = ta == tb
        ndiff = sum(1 for x, y in zip(ta, tb) if x != y)
        print(f'slot{k}: n={len(ta)}/{len(tb)} identical={same} ndiff={ndiff}')
        if not same:
            for i, (x, y) in enumerate(zip(ta, tb)):
                if x != y:
                    print(f'  first diff @{i}: off={x}({tok.decode([x])!r}) on={y}({tok.decode([y])!r})')
                    break
