"""batchprefill byte-identity regression diagnosis (cbact_batchprefill RED, 2026-12-07).

Three-arm isolation of the merged-prefill+verify divergence:
  A) INK_VERIFY_MERGE_PREFILL=0 INK_SPEC_BATCH_PREFILL=0   (both off — the pre-12-06 conservative gate)
  B) INK_VERIFY_MERGE_PREFILL=1 (default) + INK_SPEC_BATCH_PREFILL unset
  C) INK_VERIFY_MERGE_PREFILL=0 INK_SPEC_BATCH_PREFILL=1   (separate-forward alternation only)

Questions:
  q1: does B diverge from A? (reproduces the RED)
  q2: does C diverge from A? (isolates: is the rot/alternation path itself impure,
      or is it specifically the same-forward_batch row mixing?)
  q3: divergence signature — length-diff-only (EOS/termination shift, behavioral)
      vs mid-stream token flips (numeric path difference). first_diff positions
      relative to each request's own prefill boundary tell which.

Protocol identical to the activation bench (same prompts/gen/parallel=4/ctx4096),
plus INK_VERROW_DUMP capture per arm for the first-divergence row analysis.
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
OUT = '/tmp/bpdiag'

ARMS = {
    'A_both_off':   {'INK_VERIFY_MERGE_PREFILL': '0', 'INK_SPEC_BATCH_PREFILL': '0'},
    'B_vmerge_on':  {'INK_VERIFY_MERGE_PREFILL': '1'},
    'C_sbp_only':   {'INK_VERIFY_MERGE_PREFILL': '0', 'INK_SPEC_BATCH_PREFILL': '1'},
}

# seven diverse requests mirroring the activation bench shape: essay/code/math x2 batches
# 2026-12-07 REDESIGN after vacuity audit: original 7 short prompts (~15-40 tokens)
# prefilled entirely inside the admission gap — verrow shows ZERO prefill rows in
# verify passes for ALL arms (2862 identical lines, 362 passes, pf=0), so the diag
# never exercised the vmerge composition it was meant to attribute. The activation
# bench RED exists because two staggered rounds keep new prompts arriving while old
# ones decode. Reproduced here honestly: long prompts (800+ tokens via repetition
# padding) guarantee multi-second prefill overlap with in-flight decode.
PAD = ("Background reading: the quick brown fox jumps over the lazy dog. " * 30)
PROMPTS = {
    'r0_essay': "Write a detailed essay about the history of operating systems, covering at least five major milestones. " + PAD,
    'r0_code':  "Write a Python implementation of a red-black tree with insert, delete, and search operations. " + PAD,
    'r0_math':  "Solve step by step: If f(x) = 3x^2 - 2x + 1, find the area under the curve from x=0 to x=4. " + PAD,
    'r1_math':  "A tank is filled by pipe A in 6 hours and pipe B in 4 hours. Pipe C empties it in 8 hours. How long to fill with all three open? " + PAD,
    'r1_essay': "Compare and contrast renewable and non-renewable energy sources in terms of environmental impact. " + PAD,
    'r1_code':  "Implement a LRU cache in Python with O(1) get and put operations. " + PAD,
    'r1_short': "What is the capital of France? " + PAD,
}
GEN = 500

def run_arm(name, env_over, tokenizer):
    env = dict(os.environ)
    env.update(env_over)
    env['INK_VERROW_DUMP'] = f'{OUT}_{name}.verrow.jsonl'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', '4', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    # two staggered batches: r0 group, then r1 group 3s later (forces prefill overlap)
    groups = {0: ['r0_essay', 'r0_code', 'r0_math'], 1: ['r1_math', 'r1_essay', 'r1_code', 'r1_short']}
    for g in (0, 1):
        for rk in groups[g]:
            ids = tokenizer.encode(PROMPTS[rk])
            p.stdin.write(f'GENERATE {rk} {GEN} ' + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()
        time.sleep(3)
    outs = {rk: [] for rk in PROMPTS}
    done = set()
    t0 = time.time()
    while len(done) < len(PROMPTS) and time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('T r'):
            parts = line.split()
            outs[parts[1]].append(int(parts[2]))
        elif line.startswith('DONE r'):
            done.add(line.split()[1])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush()
        p.wait(timeout=30)
    except Exception:
        p.kill()
    return outs

def compare(x, y):
    res = {}
    for k in x:
        ta, tb = x[k], y[k]
        first = None
        for i, (a, b) in enumerate(zip(ta, tb)):
            if a != b:
                first = i
                break
        res[k] = {'len_x': len(ta), 'len_y': len(tb), 'identical': ta == tb,
                  'first_diff': first if first is not None else (min(len(ta), len(tb)) if len(ta) != len(tb) else None)}
    return res

def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    results = {}
    for name, env in ARMS.items():
        print(f'[diag] arm {name} starting', flush=True)
        t0 = time.time()
        results[name] = run_arm(name, env, tok)
        print(f'[diag] arm {name} done in {time.time()-t0:.0f}s', flush=True)
    report = {
        'B_vs_A': compare(results['A_both_off'], results['B_vmerge_on']),
        'C_vs_A': compare(results['A_both_off'], results['C_sbp_only']),
        'C_vs_B': compare(results['B_vmerge_on'], results['C_sbp_only']),
    }
    # anti-vacuity: vmerge can only diverge where prefill rows actually ride verify
    # passes. Count them per arm; a diag run with pf_in_verify==0 in EVERY arm is
    # vacuous regardless of what the comparisons say.
    pf_counts = {}
    for arm in ARMS:
        pf = 0; passes = 0
        try:
            for line in open(f'{OUT}_{arm}.verrow.jsonl'):
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if 'vf' in d:
                    passes += 1
                    pf += d.get('pf', 0)
        except Exception:
            pass
        pf_counts[arm] = {'verify_passes': passes, 'pf_rows_in_verify': pf}
    vacuous = all(c['pf_rows_in_verify'] == 0 for c in pf_counts.values())
    json.dump({'report': report,
               'lengths': {arm: {k: len(v) for k, v in r.items()} for arm, r in results.items()},
               'pf_in_verify': pf_counts,
               'vacuous': vacuous},
              open(f'{OUT}_report.json', 'w'), indent=1)
    if vacuous:
        print('VACUOUS: no prefill row ever rode a verify pass in any arm — '
              'composition untested, do not interpret comparisons', flush=True)
    for cmp_name, rows in report.items():
        nbad = sum(1 for r in rows.values() if not r['identical'])
        print(f'{cmp_name}: {len(rows)-nbad}/{len(rows)} identical')
        for k, r in rows.items():
            if not r['identical']:
                print(f'  {k}: len {r["len_x"]}/{r["len_y"]} first_diff@{r["first_diff"]}')
    print(f'wrote {OUT}_report.json')

if __name__ == '__main__':
    main()
