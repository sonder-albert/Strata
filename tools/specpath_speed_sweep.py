"""Spec-path speed sweep (2026-12-13): end-to-end tok/s across drafting configs.

Motivation: the EcoSpec marginal-cost analysis showed verify-window expert
diversity grows weakly with depth (nd6 window ~816 distinct pairs vs nd3 ~609),
so deeper windows cost less than linear estimates — but acceptance yield drops
(3.66 tok/window at nd6 vs 3.08 at nd3 capped 4). The REAL question is end-to-end
speed, which only measurement can answer (no extrapolation discipline).

Arms (greedy temperature=0, byte-identical outputs by construction — the verify
is exact greedy regardless of draft provenance):
  plain          INK_SPEC off via --draft off? — no: baseline is draft on beam tree
  beam-default   production default (beam tree, no env overrides)
  block-nd2/4/6  STRATA_INK_SPEC=block, INK_SPEC_ND=N chain drafting
  nodraft        --draft off: plain M=1 decode reference

Load: 8 diverse prompts x MAXGEN 256, chained batch-1 (same traffic shape as the
capture protocol — measured speed, not extrapolated). tok/s from DONE decode_ms.
Report: /tmp/specpath_speed_report.json
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MARKER = '/tmp/specpath_speed_progress.json'

NAT  = "Write a Python function that finds the longest palindromic substring in a string, with detailed comments."
NAT2 = "Explain how the attention mechanism works in transformer neural networks, include the key equations."
NAT3 = "A train leaves city A at 80 km/h while another leaves city B at 60 km/h toward each other. They are 420 km apart. When and where do they meet? Show your reasoning step by step."
NAT4 = "Write a short story about a lighthouse keeper who discovers something unusual in the fog, about 300 words."
NAT5 = "Translate the following paragraph into French, then explain the three hardest translation choices: 'The semiconductor industry has reshaped global trade, intertwining national security with supply chains in ways few predicted two decades ago.'"
NAT6 = "Output a JSON object describing a recipe for chocolate chip cookies, with nested objects for ingredients (name, amount, unit) and numbered steps."
NAT7 = "Write a SQL query that finds the top 5 customers by total order value in the last quarter, assuming tables orders(id, customer_id, amount, created_at) and customers(id, name). Then explain the indexing strategy."
NAT8 = "Describe the difference between TCP and UDP protocols, and give three scenarios where UDP is the better choice despite its lack of reliability guarantees."
PROMPTS = [NAT, NAT3, NAT2, NAT4, NAT5, NAT6, NAT7, NAT8]

def progress(**kw):
    st = {}
    if os.path.exists(MARKER):
        try: st = json.load(open(MARKER))
        except Exception: pass
    st.update(kw); st['time'] = time.time()
    tmp = MARKER + '.tmp'
    json.dump(st, open(tmp, 'w'))
    os.replace(tmp, MARKER)


def parse_done(line):
    """DONE formats (ink_serve.h finish_req):
      ext_gen:  DONE <rid> gen plen prompt_ms decode_ms reason accepted offered reused
      solo:     DONE gen plen prompt_ms decode_ms reason accepted offered reused
    GENERATE submissions carry req ids, so ext_gen is the shape here. Parse both."""
    parts = line.split()
    try:
        if parts[1].startswith('r') and not parts[1][1:].isdigit():
            return None
        base = 2 if not parts[1].lstrip('-').isdigit() else 1
        gen = int(parts[base])
        dec_ms = float(parts[base + 3])
        acc = int(parts[base + 5]) if len(parts) > base + 5 else 0
        off = int(parts[base + 6]) if len(parts) > base + 6 else 0
        return {'gen': gen, 'decode_ms': dec_ms, 'accepted': acc, 'offered': off}
    except Exception:
        return None

def run_arm(name, extra_env, draft_flag, tok):
    progress(phase=f'{name}-start')
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['STRATA_INK_NO_AMAX'] = '1'
    env.update(extra_env)
    args = [EXE, '--serve', '--native', MODEL, '--draft', draft_flag,
            '--parallel', '1', '--max-context', '4096']
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            print(f'{name}: DIED before READY'); return None
        if line.startswith('READY '):
            break
    MAXGEN = 256
    rows = []
    pending = list(range(len(PROMPTS)))

    def submit(kk):
        ids = tok.encode(PROMPTS[kk])
        p.stdin.write('GENERATE r%d %d temperature=0 seed=99 %s\n' % (kk, MAXGEN, ','.join(map(str, ids))))
        p.stdin.flush()

    submit(pending.pop(0))
    tstart = time.time()
    cap_s = 8 * 60
    while pending and time.time() - tstart < cap_s:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('DONE '):
            row = parse_done(line)
            if row:
                rows.append(row)
            if pending:
                submit(pending.pop(0))
    # drain last
    tend = time.time()
    while time.time() - tend < 90 and len(rows) < len(PROMPTS):
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('DONE '):
            row = parse_done(line)
            if row:
                rows.append(row)
            break
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=30)
    except Exception:
        p.kill()
    if not rows:
        return None
    tot_tok = sum(r['gen'] for r in rows)
    tot_ms = sum(r['decode_ms'] for r in rows)
    acc = sum(r['accepted'] for r in rows)
    off = sum(r['offered'] for r in rows)
    res = {
        'arm': name, 'requests': len(rows), 'tokens': tot_tok,
        'tok_per_s': round(tot_tok / max(tot_ms, 1) * 1000, 2),
        'accept_rate': round(acc / max(off, 1), 3) if off else None,
        'offered': off, 'accepted': acc,
    }
    print(f'{name}: {res["tok_per_s"]} tok/s acc={res["accept_rate"]} ({len(rows)} reqs)', flush=True)
    progress(phase=f'{name}-done', **{name: res})
    return res

def main():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    only = os.environ.get('SPEEP_ONLY_ARM')
    arms = [
        ('beam-default', {}, 'on'),
        ('block-nd2', {'STRATA_INK_SPEC': 'block', 'INK_SPEC_ND': '2'}, 'on'),
        ('block-nd4', {'STRATA_INK_SPEC': 'block', 'INK_SPEC_ND': '4'}, 'on'),
        ('block-nd6', {'STRATA_INK_SPEC': 'block', 'INK_SPEC_ND': '6'}, 'on'),
        ('nodraft', {}, 'off'),
    ]
    if only:
        arms = [a for a in arms if a[0] == only]
    rep = {}
    for name, env, flag in arms:
        r = run_arm(name, env, flag, tok)
        if r:
            rep[name] = r
    json.dump(rep, open('/tmp/specpath_speed_report.json', 'w'), indent=1)
    progress(phase='ALL-DONE')
    print('sweep complete', flush=True)

if __name__ == '__main__':
    main()
