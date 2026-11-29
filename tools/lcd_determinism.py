import os, subprocess, sys
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'

def run(ids, lcd_w, gen=48):
    env = dict(os.environ)
    env['INK_LCD_W'] = str(lcd_w)
    env['INK_LOGITS_HASH'] = '1'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    p.stdin.write('GEN %d ' % gen + ','.join(map(str, ids)) + '\n'); p.stdin.flush()
    toks = []
    while True:
        line = p.stdout.readline()
        if not line or line.startswith('DONE '): break
        if line.startswith('T '): toks.append(int(line.split()[1]))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    _, err = p.communicate(timeout=30)
    hashes = [l.split()[-1] for l in err.splitlines() if 'logits-hash' in l]
    return toks, hashes

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(TOK)
ids = tok.encode("Explain what a priority queue is in one paragraph.")
t1, h1 = run(ids, 0.5)
t2, h2 = run(ids, 0.5)
print('lcd=0.5 determinism: tokens identical:', t1 == t2, '| hashes identical:', h1 == h2, f'({len(h1)} steps)')
t3, h3 = run(ids, 0.0)
print('lcd on/off differ (expected):', t1 != t3)
