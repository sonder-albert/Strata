"""EcoSpec Phase-1 three-stream aligned capture (2026-12-13).

Derived from ubar_capture_expand.py with the chain-drafting protocol fix:
STRATA_INK_SPEC=block is the ONLY route where TKD2 verify labels, DLD1 chain
latents, and top8 candidates share exact (slot, apos, i, plen) join keys —
production beam-tree rows are nonlinear and would poison joins (see
PIPELINE-STATE 18:35 entry). Streams per round nd:
  ecospec_topk.bin.ndN     TKD2 per-row verify labels
  ecospec_latent.bin.ndN   DLD1 chain latents (path=0)
  ecospec_top8.jsonl.ndN   top-8 candidate stream
  ecospec_verrow.jsonl.ndN vf cost rows
Anti-vacuity gates live in the join pipeline (M>1 in histogram, latent nonzero
dims, cross-step distance, top8 join coverage).
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
VERROW = '/tmp/ecospec_verrow.jsonl'
TOPK = '/tmp/ecospec_topk.bin'
MARKER = '/tmp/ecospec_capture_progress.json'

NAT  = "Write a Python function that finds the longest palindromic substring in a string, with detailed comments."
NAT2 = "Explain how the attention mechanism works in transformer neural networks, include the key equations."
NAT3 = "A train leaves city A at 80 km/h while another leaves city B at 60 km/h toward each other. They are 420 km apart. When and where do they meet? Show your reasoning step by step."
NAT4 = "Write a short story about a lighthouse keeper who discovers something unusual in the fog, about 300 words."
NAT5 = "Translate the following paragraph into French, then explain the three hardest translation choices: 'The semiconductor industry has reshaped global trade, intertwining national security with supply chains in ways few predicted two decades ago.'"
NAT6 = "Output a JSON object describing a recipe for chocolate chip cookies, with nested objects for ingredients (name, amount, unit) and numbered steps."
NAT7 = "Write a SQL query that finds the top 5 customers by total order value in the last quarter, assuming tables orders(id, customer_id, amount, created_at) and customers(id, name). Then explain the indexing strategy."
NAT8 = "Describe the difference between TCP and UDP protocols, and give three scenarios where UDP is the better choice despite its lack of reliability guarantees."
PROMPTS = [NAT, NAT3, NAT2, NAT4, NAT5, NAT6, NAT7, NAT8] * 3   # 24 diverse rows


def progress(**kw):
    st = {}
    if os.path.exists(MARKER):
        try: st = json.load(open(MARKER))
        except Exception: pass
    st.update(kw); st['time'] = time.time()
    tmp = MARKER + '.tmp'
    json.dump(st, open(tmp, 'w'))
    os.replace(tmp, MARKER)


def run_round(nd, tok, cap_minutes):
    progress(phase=f'nd{nd}-start')
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['STRATA_INK_NO_AMAX'] = '1'
    env['STRATA_INK_SPEC'] = 'block'   # chain drafting: the only path where TKD2/DLD1/top8 share exact join keys
    env['INK_VERROW_DUMP'] = VERROW + f'.nd{nd}'
    env['INK_SPEC_ND'] = str(nd)
    env['INK_TRACE_EXPERTS'] = '1'
    env['INK_TOPK_DUMP'] = TOPK + f'.nd{nd}'
    env['INK_DRAFT_LATENT_DUMP'] = '/tmp/ecospec_latent.bin' + f'.nd{nd}'
    env['INK_DRAFT_TOP8_DUMP'] = '/tmp/ecospec_top8.jsonl' + f'.nd{nd}'
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            print('DIED before READY'); sys.exit(1)
        if line.startswith('READY '):
            break
    MAXGEN = 256
    pending = list(range(len(PROMPTS)))
    n_done = 0

    def submit(kk):
        ids = tok.encode(PROMPTS[kk])
        p.stdin.write('GENERATE r%d %d temperature=0 seed=99 %s\n' % (kk, MAXGEN, ','.join(map(str, ids))))
        p.stdin.flush()

    submit(pending.pop(0))
    tstart = time.time()
    cap_s = cap_minutes * 60
    while pending and time.time() - tstart < cap_s:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('DONE '):
            n_done += 1
            if pending:
                submit(pending.pop(0))
    # drain the in-flight one (bounded)
    tend = time.time()
    while time.time() - tend < 120 and n_done <= len(PROMPTS):
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('DONE '):
            n_done += 1
            break
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=30)
    except Exception:
        p.kill()
    sizes = {}
    for name, path in (
            ('topk', TOPK + f'.nd{nd}'),
            ('latent', '/tmp/ecospec_latent.bin' + f'.nd{nd}'),
            ('top8', '/tmp/ecospec_top8.jsonl' + f'.nd{nd}'),
            ('verrow', VERROW + f'.nd{nd}')):
        sizes[name] = os.path.getsize(path) if os.path.exists(path) else 0
    print(f'nd{nd}: completed={n_done} sizes={sizes}', flush=True)
    progress(phase=f'nd{nd}-done', **{f'nd{nd}': {'done': n_done, **sizes}})
    return sizes


def main():
    cap = float(os.environ.get('ECOSPEC_ROUND_CAP_MIN', '12'))
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    only_nd = os.environ.get('ECOSPEC_ONLY_ND')
    nds = [int(only_nd)] if only_nd else [1, 3, 6]
    results = {}
    for nd in nds:
        results[nd] = run_round(nd, tok, cap)
    json.dump({'ecospec_capture': True, 'sizes_per_nd': {str(k): v for k, v in results.items()}},
              open('/tmp/ecospec_capture_report.json', 'w'), indent=1)
    progress(phase='ALL-DONE')
    print('ecospec three-stream capture complete', flush=True)


if __name__ == '__main__':
    main()
