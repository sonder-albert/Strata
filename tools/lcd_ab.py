"""LoopCD quality+speed A/B: hard math + timing."""
import os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'

def run(ids, lcd_w, gen=192):
    env = dict(os.environ)
    env['INK_LCD_W'] = str(lcd_w)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    t_start = time.time()
    p.stdin.write('GEN %d ' % gen + ','.join(map(str, ids)) + '\n')
    p.stdin.flush()
    toks = []
    while True:
        line = p.stdout.readline()
        if not line or line.startswith('DONE '):
            break
        if line.startswith('T '):
            toks.append(int(line.split()[1]))
    dt = time.time() - t_start
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=30)
    return toks, dt

if __name__ == '__main__':
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    prompt = sys.argv[1]
    w = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    ids = tok.encode(prompt)
    res = {}
    for lw in [0.0, w]:
        t, dt = run(ids, lw)
        res[lw] = (t, dt, tok.decode(t))
    for lw in [0.0, w]:
        t, dt, txt = res[lw]
        print(f'=== lcd={lw}: {len(t)} tok in {dt:.1f}s = {len(t)/dt:.1f} tok/s ===')
        print(txt[:1000])
        print()
