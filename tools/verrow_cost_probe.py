#!/usr/bin/env python3
"""verrow cost-witness probe — fills the measured per-bucket verify cost table.

Why: wave16e contradiction (ctrlgate +23.8pp acceptance -> only +7% wallclock,
contradicting TPROF decomposition) needs measured verify_ms vs rows buckets.
vf witness lines ({"vf":1,"ms","rows","pf","nspec"}) are emitted ONLY on the
merged-verify path, which requires >=2 concurrent drafted slots — solo traffic
never reaches them (verified vacuous in smoke probe 2026-12-02: DONE showed
54/54 drafts accepted yet dump empty).

Design: parallel-4 serve, mixed traffic with staggered submission so slots
overlap heavily. Repetitive prompts (high acceptance, long chains -> deep
verify rows) + natural prompts (varied acceptance). Greedy + NO_AMAX so the
cand path carries top1v/top2v margins too. Output lands in the verrow jsonl;
post-analysis is dcut_costfit.py.

Gate note: this probe is judged by vf line COUNT and rows-distribution spread,
not tok/s — a probe that yields <30 vf lines or a degenerate single-row-cost
cluster is a failed measurement, report it as such.
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-inkling'
if not os.path.exists(EXE):
    EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = os.environ.get('PROBE_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
VP = os.environ.get('PROBE_VERROW', '/tmp/verrow_cost.jsonl')

REP = "Count from 1 to 200, one number per line."
REP2 = "Repeat the word 'hello' one hundred times, separated by commas."
NAT = "Write a Python function that finds the longest palindromic substring in a string, with detailed comments."
NAT2 = "Explain how the attention mechanism works in transformer neural networks, include the key equations."

def main():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    if os.path.exists(VP):
        os.remove(VP)
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['STRATA_INK_NO_AMAX'] = '1'
    env['INK_VERROW_DUMP'] = VP
    env['INK_TIMELINE'] = '1'  # per-kernel segment attribution — verify rows are M=2-8, inside the measurable window (M=1 returns phantom timestamps)
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'on',
           '--parallel', '4', '--max-context', '4096']
    extra = os.environ.get('PROBE_EXTRA_FLAGS', '')
    if extra:
        cli += extra.split()
    p = subprocess.Popen(cli,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(VP + '.stderr.log', 'w'), text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line:
            print('DIED before READY'); sys.exit(1)
        if line.startswith('READY '):
            break
    print('ready')
    prompts = [REP, NAT, REP2, NAT2, REP, NAT, REP2, NAT]
    tstart = time.time()
    inflight = {}
    # submit first 4 (fill all slots), then stagger refill
    qi = 0
    n_done = 0
    MAXGEN = 200
    pending = list(range(len(prompts)))
    active = set()
    def submit(k):
        ids = tok.encode(prompts[k])
        p.stdin.write('GEN %d %s\n' % (MAXGEN, ','.join(map(str, ids))))
        p.stdin.flush()
    while len(active) < 4 and pending:
        k = pending.pop(0); submit(k); active.add(k)
    while n_done < len(prompts) and time.time() - tstart < 1200:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('DONE '):
            n_done += 1
            if pending:
                k = pending.pop(0); submit(k)
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()
    time.sleep(1)
    # verdict
    if not os.path.exists(VP):
        print('PROBE-FAIL: no dump file'); sys.exit(2)
    vf, rows, rowdepths = 0, 0, []
    for line in open(VP):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('vf') == 1:
            vf += 1
            rowdepths.append(d['rows'] + d.get('pf', 0))
        else:
            rows += 1
    print('PROBE-RESULT vf=%d rows=%d done=%d rowcounts=%s' % (
        vf, rows, n_done, sorted(set(rowdepths))))
    if vf < 30:
        print('PROBE-FAIL: insufficient vf witness lines'); sys.exit(3)
    print('PROBE-OK')

if __name__ == '__main__':
    main()
