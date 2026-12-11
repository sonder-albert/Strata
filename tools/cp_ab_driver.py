"""Drive strata-inkling --serve to A/B INK_COPY_PROP on a repeat-suffix prompt."""
import os, subprocess, sys
import re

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
    # anti-vacuity: query STATS for copy/ngram firing counters before quitting.
    # Without this, tokens_identical=True is compatible with the copy path never
    # having fired at all (the vacuous-leg failure mode this driver exists to kill).
    stats = ''
    try:
        p.stdin.write('STATS\n'); p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith('STATS '):
                stats = line.strip()
                break
    except Exception:
        pass
    m = re.search(r'copy_paths=(\d+) copy_offered=(\d+) copy_accepted=(\d+) ng_paths=(\d+) ng_offered=(\d+) ng_accepted=(\d+)', stats)
    firing = tuple(int(x) for x in m.groups()) if m else None
    p.stdin.write('QUIT\n'); p.stdin.flush()
    p.wait(timeout=20)
    return toks, drafts, firing

if __name__ == '__main__':
    tag = sys.argv[1]
    t_off, d_off, f_off = run(0)
    t_on, d_on, f_on = run(1)
    same = (t_off == t_on)
    print(f'{tag}: tokens_identical={same} off={d_off} on={d_on} n={len(t_on)} firing_off={f_off} firing_on={f_on}')
    if f_on and f_on[0] == 0:
        print(f'{tag}: VACUOUS — copy path never fired under INK_COPY_PROP=1 (prompt/tokenizer mismatch?)')
        sys.exit(2)
    if not same:
        for i, (a, b) in enumerate(zip(t_off, t_on)):
            if a != b:
                print(f'  first diff at {i}: off={a} on={b}')
                break
        sys.exit(1)
