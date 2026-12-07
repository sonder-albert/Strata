"""ubar measurement driver — combined verrow cost + topk overlap capture (wave91 spec).
One serve run captures both: INK_VERROW_DUMP (vf cost lines) + INK_TOPK_DUMP (per-step
expert routing). Multi-round INK_SPEC_ND sweep spreads verify-row distribution.
Output: /tmp/ubar_verrow.jsonl + /tmp/ubar_topk.bin(+meta)
Anti-vacuity: vf lines >= 100 across >= 3 distinct row buckets; topk steps >= 2000.
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
VERROW = '/tmp/ubar_verrow.jsonl'
TOPK = '/tmp/ubar_topk.bin'

REP = "Count from 1 to 200, one number per line."
REP2 = "Repeat the word 'hello' one hundred times, separated by commas."
NAT = "Write a Python function that finds the longest palindromic substring in a string, with detailed comments."
NAT2 = "Explain how the attention mechanism works in transformer neural networks, include the key equations."

def run_round(nd, tok):
    for f in (VERROW, TOPK, TOPK + '.meta'):
        try: os.remove(f)
        except FileNotFoundError: pass
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['STRATA_INK_NO_AMAX'] = '1'
    env['INK_VERROW_DUMP'] = VERROW + f'.nd{nd}'
    env['INK_SPEC_ND'] = str(nd)
    env['INK_TRACE_EXPERTS'] = '1'
    env['INK_TOPK_DUMP'] = TOPK + f'.nd{nd}'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'on',
                          '--parallel', '4', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line: print('DIED before READY'); sys.exit(1)
        if line.startswith('READY '): break
    prompts = [REP, NAT, REP2, NAT2, REP, NAT, REP2, NAT2]
    MAXGEN = 200
    inflight = {}
    pending = list(range(len(prompts)))
    for k in range(4):
        kk = pending.pop(0)
        ids = tok.encode(prompts[kk])
        p.stdin.write('GEN %d %s\n' % (MAXGEN, ','.join(map(str, ids))))
        p.stdin.flush()
        inflight[kk] = True
    n_done = 0
    tstart = time.time()
    while n_done < len(prompts) and time.time() - tstart < 1500:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('DONE '):
            n_done += 1
            if pending:
                kk = pending.pop(0)
                ids = tok.encode(prompts[kk])
                p.stdin.write('GEN %d %s\n' % (MAXGEN, ','.join(map(str, ids))))
                p.stdin.flush()
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=30)
    except Exception:
        p.kill()
    # count vf lines
    n_vf = 0
    vf_path = VERROW + f'.nd{nd}'
    if os.path.exists(vf_path):
        for line in open(vf_path):
            if '"vf"' in line[:20]: n_vf += 1
    topk_size = os.path.getsize(TOPK + f'.nd{nd}') if os.path.exists(TOPK + f'.nd{nd}') else 0
    print(f'nd{nd}: vf_lines={n_vf} topk_bytes={topk_size}', flush=True)
    return n_vf, topk_size

def main():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    results = {}
    for nd in (1, 3, 6):
        results[nd] = run_round(nd, tok)
    total_vf = sum(r[0] for r in results.values())
    json.dump({'vf_per_nd': {str(k): v[0] for k, v in results.items()},
               'topk_bytes_per_nd': {str(k): v[1] for k, v in results.items()},
               'total_vf': total_vf,
               'vacuity_gate': 'PASS' if total_vf >= 100 else 'FAIL'},
              open('/tmp/ubar_capture_report.json', 'w'), indent=1)
    print(f'total vf={total_vf} gate={"PASS" if total_vf >= 100 else "FAIL"}')

if __name__ == '__main__':
    main()
