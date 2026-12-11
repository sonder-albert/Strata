"""cut-3 throughput A/B: INK_VERIFY_MERGE_PREFILL off(explicit) vs on(default) wall-time.

Scaled-up traffic realism vs the byte-exactness probe (cb_verifymerge_ab.py):
6 slots, mixed long/short prompts, 128-token generations, staggered admission so
prefill overlaps decode. Metric: makespan wall-time of the whole batch plus per-slot
completion wall. Byte-exactness already proven by the probe; this leg quantifies the
throughput win for the upstream PR evidence pack. 2 iterations per arm, median.
"""
import json, os, subprocess, sys, time, statistics

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'


def run(prompts, gen, flags, tag):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    for k, v in flags.items():
        env[k] = v
    err = open(f'/tmp/cbvm_tp_err_{tag}.log', 'w')
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', str(len(prompts)), '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    if not line:
        raise RuntimeError('engine died pre-READY')
    t_start = time.time()
    p.stdin.write('GENERATE r0 %d ' % gen + ','.join(map(str, prompts[0])) + '\n')
    p.stdin.flush()
    time.sleep(1.5)
    for k in range(1, len(prompts)):
        p.stdin.write('GENERATE r%d %d ' % (k, gen) + ','.join(map(str, prompts[k])) + '\n')
    p.stdin.flush()
    done = set()
    done_at = {}
    while len(done) < len(prompts) and time.time() - t_start < 900:
        line = p.stdout.readline()
        if not line:
            print(f'WARN: engine stdout EOF with {len(done)}/{len(prompts)} done at t={time.time()-t_start:.0f}s', flush=True)
            break
        if line.startswith('DONE r'):
            k = int(line.split()[1][1:])
            done.add(k)
            done_at[k] = time.time() - t_start
    makespan = time.time() - t_start
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        p.wait(timeout=30)
    except Exception:
        p.kill()
    err.close()
    return makespan, done_at


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/cb_verifymerge_throughput.json'
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    long_text = "Write a very detailed chapter-by-chapter outline of a textbook on operating systems. " * 16
    prompts = [
        tok.encode(long_text),  # r0 long prefill overlapping decode
        tok.encode("Write a python function for binary search."),
        tok.encode("Explain recursion in two sentences."),
        tok.encode("Summarize the CAP theorem in three bullet points."),
        tok.encode("Write a python function that merges two sorted lists."),
        tok.encode("What is a monad? Answer in one paragraph."),
    ]
    gen = 128
    results = {'off': [], 'on': []}
    for it in range(2):
        for arm, flags in [('off', {'INK_SPEC_BATCH_PREFILL': '1', 'INK_VERIFY_MERGE_PREFILL': '0'}),
                           ('on', {'INK_SPEC_BATCH_PREFILL': '1'})]:  # on = default since 2026-12-06
            ms, per = run(prompts, gen, flags, f'{arm}{it}')
            results[arm].append({'makespan': ms, 'per_slot': per, 'iter': it})
            print(f'iter{it} {arm}: makespan {ms:.1f}s', flush=True)
    off_ms = statistics.median(r['makespan'] for r in results['off'])
    on_ms = statistics.median(r['makespan'] for r in results['on'])
    report = {'results': results, 'makespan_off_med': off_ms, 'makespan_on_med': on_ms,
              'speedup': off_ms / max(1e-9, on_ms),
              'note': 'positive speedup = ON faster (lower makespan)'}
    json.dump(report, open(out_path, 'w'), indent=1)
    print(f"VERDICT makespan off {off_ms:.1f}s on {on_ms:.1f}s speedup {report['speedup']:.3f}x")


if __name__ == '__main__':
    main()
