"""cut-3 A/B: INK_VERIFY_MERGE_PREFILL on/off — verify rows + prefill rows in ONE forward_batch.

Staggered admission: slot0 arrives with a long prompt and keeps prefilling while
slots 1-2 decode drafted chains. On the ON leg the verify forward carries the
prefill rows (one weight streaming); the OFF leg is the separate-forward control
(INK_SPEC_BATCH_PREFILL=1 alone, the alternation control). Gate per design doc cut 3: byte-exact
greedy tokens per slot AND drafts offered/accepted counters comparable.
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOK = '/Users/sonder/dageno-modelbench/hf-orig'


def run(prompts, gen, flags, tag):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    for k, v in flags.items():
        env[k] = v
    err = open(f'/tmp/cbvm_err_{tag}.log', 'w')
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
    # stagger: long-prompt slot0 first, then the decoding slots mid-prefill
    p.stdin.write('GENERATE r0 %d ' % gen + ','.join(map(str, prompts[0])) + '\n')
    p.stdin.flush()
    time.sleep(2.0)
    for k in range(1, len(prompts)):
        p.stdin.write('GENERATE r%d %d ' % (k, gen) + ','.join(map(str, prompts[k])) + '\n')
    p.stdin.flush()
    outs = {k: [] for k in range(len(prompts))}
    dones = {}
    done = set()
    t0 = time.time()
    while len(done) < len(prompts) and time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('T r'):
            parts = line.split()
            outs[int(parts[1][1:])].append(int(parts[2]))
        elif line.startswith('DONE r'):
            parts = line.split()
            k = int(parts[1][1:])
            done.add(k)
            # DONE r<k> gen plen pms dms reason offered accepted reused
            dones[k] = line.strip()
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        p.wait(timeout=30)
    except Exception:
        p.kill()
    err.close()
    return outs, dones


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/cb_verifymerge_ab.json'
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    long_text = "Write a very detailed chapter-by-chapter outline of a textbook on operating systems. " * 8
    prompts = [
        tok.encode(long_text),
        tok.encode("Write a python function for binary search."),
        tok.encode("Explain recursion in two sentences."),
    ]
    gen = 96
    off, dones_off = run(prompts, gen, {'INK_SPEC_BATCH_PREFILL': '1'}, 'off')
    on, dones_on = run(prompts, gen, {'INK_SPEC_BATCH_PREFILL': '1', 'INK_VERIFY_MERGE_PREFILL': '1'}, 'on')
    report = {'slots': {}, 'verdict': None}
    all_same = True
    for k in range(len(prompts)):
        ta, tb = off[k], on[k]
        same = ta == tb
        all_same = all_same and same
        first_diff = None
        if not same:
            for i, (x, y) in enumerate(zip(ta, tb)):
                if x != y:
                    first_diff = {'i': i, 'off': x, 'on': y}
                    break
            if first_diff is None and len(ta) != len(tb):
                first_diff = {'i': min(len(ta), len(tb)), 'len_off': len(ta), 'len_on': len(tb)}
        report['slots'][k] = {
            'n_off': len(ta), 'n_on': len(tb), 'identical': same,
            'first_diff': first_diff,
            'done_off': dones_off.get(k), 'done_on': dones_on.get(k),
        }
    report['verdict'] = 'byte-exact PASS' if all_same else 'DIVERGENCE — investigate numerics'
    json.dump(report, open(out_path, 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
