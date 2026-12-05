"""Drive strata-inkling --serve to A/B INK_COPY_PROP on a repeat-suffix prompt."""
import os, subprocess, sys

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
# prompt with a >=5-token suffix repeat so copy_proposals fires
IDS = [1,2,3,4,5, 10,11,12,13,14, 1,2,3,4,5]

def run(copy):
    env = dict(os.environ)
    env['INK_COPY_PROP'] = str(copy)
    env['INK_LOGITS_HASH'] = '1'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', '1', '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    toks = []
    while True:
        line = p.stdout.readline()
        if line.startswith('READY '):
            break
    p.stdin.write('GEN 32 ' + ','.join(map(str, IDS)) + '\n')
    p.stdin.flush()
    drafts = None
    while True:
        line = p.stdout.readline()
        if not line or line.startswith('DONE '):
            break
        if line.startswith('T '):
            toks.append(int(line.split()[1]))
        if 'drafts' in line:
            parts = line.split()
            if len(parts) >= 8:
                drafts = (int(parts[6]), int(parts[7]))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=20)
    return toks, drafts

if __name__ == '__main__':
    tag = sys.argv[1]
    t_off, d_off = run(0)
    t_on, d_on = run(1)
    same = (t_off == t_on)
    print(f'{tag}: tokens_identical={same} off={d_off} on={d_on} n={len(t_on)}')
    if not same:
        for i, (a, b) in enumerate(zip(t_off, t_on)):
            if a != b:
                print(f'  first diff at {i}: off={a} on={b}')
                break
        sys.exit(1)
