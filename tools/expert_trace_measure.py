"""expert_trace_measure.py — drive serve with INK_TRACE_EXPERTS and capture engine stderr.

The gsm8k harness pipes engine stderr but drops it; this driver tees stderr straight
to a file so TRACE/TRACE-B/TRACE-C aggregate lines survive.
Usage: expert_trace_measure.py --n 40 --parallel 8 --gen 256 --tag verifyheavy
"""
import os, sys, json, subprocess, time, argparse

import gpu_lock

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = os.environ.get('TRACE_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/gsm8k_test.jsonl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--parallel', type=int, default=8)
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--draft', default='off', choices=['off', 'on', 'auto'],
                    help='verify windows only exist with drafting on; the verifyheavy leg needs it')
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n:
                break
    jobs = []
    for i, r in enumerate(rows):
        ids = tok.encode("Solve step by step, final answer after ####.\n\n" + r['question'])
        if len(ids) < 1024:
            jobs.append(('r%d' % i, ids))

    env = dict(os.environ)
    env['INK_TRACE_EXPERTS'] = '1'
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    errpath = '/tmp/experttrace_%s.engine.stderr' % args.tag
    errf = open(errpath, 'w')
    p = gpu_lock.popen([EXE, '--serve', '--native', MODEL, '--draft', args.draft,
                        '--parallel', str(args.parallel), '--max-context', '2048'],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=errf, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    outs, active, pending, done_ct = {}, set(), list(jobs), 0
    t0 = time.time()

    def submit(job):
        rid, ids = job
        p.stdin.write('GENERATE %s %d ' % (rid, args.gen) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()

    while pending and len(active) < args.parallel:
        j = pending.pop(0)
        submit(j)
        active.add(j[0])
    while done_ct < len(jobs) and time.time() - t0 < 3600:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('T r'):
            parts = line.split()
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif line.startswith('DONE r'):
            rid = line.split()[1]
            done_ct += 1
            active.discard(rid)
            while pending and len(active) < args.parallel:
                j = pending.pop(0)
                submit(j)
                active.add(j[0])
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        p.wait(timeout=30)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    errf.close()
    elapsed = time.time() - t0
    ntok = sum(len(v) for v in outs.values())
    print(f'{args.tag}: {done_ct}/{len(jobs)} done, {ntok} tokens in {elapsed:.0f}s '
          f'({ntok/max(elapsed,1):.1f} tok/s); engine stderr -> {errpath}')
    # surface the aggregate TRACE lines
    try:
        traces = [l for l in open(errpath) if 'TRACE' in l]
        for l in traces[-6:]:
            print(' ', l.strip()[:160])
    except Exception as e:
        print('trace read fail:', e)


if __name__ == '__main__':
    main()
