#!/usr/bin/env python3
"""copyheavy_ab.py — copy-traffic cell for merged-verify tuning (wave38 canonical gap).

Canonical benches are uniform-traffic and make copy-path gains invisible; this cell
drives file-edit/rewrite-style prompts that induce long verbatim repeats, then A/Bs
INK_COPY_PROP parameter sets for (a) output byte-identity across all configs — the
lossless gate — and (b) accepted-draft throughput contribution.

Configs compared (env-tunable since 2026-12-01):
  off      INK_COPY_PROP=0
  cur      INK_COPY_PROP=1  (match=5 cap=8, megakernel-zoo era)
  w38      INK_COPY_PROP=1 INK_COPY_MATCH=10 INK_COPY_CAP=16 (oMLX/MTPLX production-informed;
           32-cap clamped to 16 by the props buffer width — see ink_serve.h)

Usage: copyheavy_ab.py --out result.json [--gen 256]
"""
import argparse, json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'

sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')

# Copy-inducing prompts: explicit verbatim block repetition (deterministic copy traffic,
# the agentic file-edit pattern) plus an open-ended rewrite task (natural copies).
REPEAT_BLOCK = "alpha beta gamma delta epsilon zeta eta theta"
PROMPTS = [
    # deterministic verbatim repeats embedded in the prompt itself: the continuation of
    # such text statistically copies earlier spans — exactly the copy-proposal target.
    "Repeat the following block exactly five times, then write END: " + REPEAT_BLOCK,
    "Here is a file. Line 1: import os\nLine 2: import sys\nLine 3: import os\nRewrite the file removing the duplicate import, showing the complete file.",
    "Write the word sequence 'red blue green yellow' ten times separated by spaces, then count total words.",
    "Copy this stanza twice verbatim, then add a final line of your own: The quick brown fox jumps over the lazy dog.",
]

def run_config(env_extra, gen, tok):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env.update(env_extra)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'auto',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line or line.startswith('READY '):
            break
    all_toks = []
    stats = {'offered': 0, 'accepted': 0, 'copy_offered': 0, 'copy_accepted': 0}
    tgen0 = time.time()
    for pr in PROMPTS:
        ids = tok.apply_chat_template([{'role': 'user', 'content': pr}], add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = ids['input_ids']
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        p.stdin.write(f'GEN {gen} ' + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()
        toks = []
        while True:
            line = p.stdout.readline()
            if not line or line.startswith('DONE '):
                # DONE rows carry drafts counters in serve protocol: parse best-effort
                parts = line.split()
                for i, w in enumerate(parts):
                    if w == 'drafts' and i + 2 < len(parts):
                        try:
                            stats['offered'] += int(parts[i + 1]); stats['accepted'] += int(parts[i + 2])
                        except ValueError:
                            pass
                    if w == 'copydrafts' and i + 2 < len(parts):
                        try:
                            stats['copy_offered'] += int(parts[i + 1]); stats['copy_accepted'] += int(parts[i + 2])
                        except ValueError:
                            pass
                break
            if line.startswith('T '):
                try:
                    toks.append(int(line.split()[1]))
                except (ValueError, IndexError):
                    pass
        all_toks.append(toks)
    wall = time.time() - tgen0
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    ntok = sum(len(t) for t in all_toks)
    return {'tokens': all_toks, 'ntok': ntok, 'wall_s': wall,
            'tok_per_s': ntok / wall if wall > 0 else 0, **stats}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', type=int, default=256)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')

    configs = {
        'off': {'INK_COPY_PROP': '0'},
        'cur': {'INK_COPY_PROP': '1'},
        'w38': {'INK_COPY_PROP': '1', 'INK_COPY_MATCH': '10', 'INK_COPY_CAP': '16'},
    }
    res = {}
    for name, envx in configs.items():
        print(f'--- config {name}', flush=True)
        res[name] = run_config(envx, args.gen, tok)
        print(f"    tok/s {res[name]['tok_per_s']:.2f} offered {res[name]['offered']} accepted {res[name]['accepted']}", flush=True)

    # lossless gate: all configs must produce byte-identical token streams per prompt
    base = res['off']['tokens']
    gate = {}
    for name in ('cur', 'w38'):
        same = res[name]['tokens'] == base
        gate[name] = same
        if not same:
            for pi, (a, b) in enumerate(zip(base, res[name]['tokens'])):
                if a != b:
                    print(f'GATE-FAIL {name} prompt{pi}: first diff at {next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))}', flush=True)
                    break

    out = {'results': {k: {kk: vv for kk, vv in v.items() if kk != 'tokens'} for k, v in res.items()},
           'byte_identical': gate, 'gen': args.gen, 'prompts': len(PROMPTS)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print('byte-identical gate:', gate, flush=True)
    print('saved', args.out, flush=True)
    sys.exit(0 if all(gate.values()) else 1)

if __name__ == '__main__':
    main()
