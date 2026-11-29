#!/usr/bin/env python3
"""Speed A/B for two .strata packs differing only in dspark weights.

Protocol: same chat prompts, greedy, GEN solo requests, spec decode ON (--draft on).
Measures end-to-end generation wall time per token and drafts acceptance counters
from the 9-field DONE line. Verdict data for dspark-distill activation.

Usage: python3 dspark_speed_ab.py --a sq10.strata --b sq10-dsparkdistill.strata --out /tmp/distill_speedab.json
"""
import argparse, json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "A store sells apples for $2 each. If you buy more than 10 apples, you get a 20% discount on the total. How much do 25 apples cost? Show your reasoning step by step.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
]
GEN_TOKENS = 256


def serve_run(model, ids_list):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            break
        if time.time() - t0 > 600:
            raise RuntimeError('READY timeout')
    out = []
    for ids in ids_list:
        line_in = 'GEN %d %s\n' % (GEN_TOKENS, ','.join(map(str, ids)))
        p.stdin.write(line_in)
        p.stdin.flush()
        t0 = time.time()
        ntok = 0
        done = None
        while time.time() - t0 < 300:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith('T '):
                ntok += 1
            if line.startswith('DONE '):
                parts = line.split()
                # DONE <id?> <ntok> <ms> ... <drafts_acc> <drafts_off> <reused>
                done = dict(raw=line.strip(), fields=parts)
                break
        dt = time.time() - t0
        out.append(dict(ntok=ntok, seconds=dt, done=done['raw'] if done else None))
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-prompts', type=int, default=len(PROMPTS))
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    ids_list = []
    for pr in PROMPTS[:args.n_prompts]:
        ids = tok.apply_chat_template([{'role': 'user', 'content': pr}], add_generation_prompt=True)
        if not isinstance(ids, list):  # transformers v5 returns BatchEncoding
            ids = ids['input_ids']
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids_list.append(ids)

    res = {}
    for tag, model in (('a', args.a), ('b', args.b)):
        print(f'--- serving {tag}: {os.path.basename(model)}', flush=True)
        rows = serve_run(model, ids_list)
        tot_tok = sum(r['ntok'] for r in rows)
        tot_sec = sum(r['seconds'] for r in rows)
        res[tag] = dict(model=model, rows=rows, tokens=tot_tok, seconds=tot_sec,
                        tok_per_s=tot_tok / tot_sec if tot_sec else 0)
        print(f'{tag}: {tot_tok} tok in {tot_sec:.1f}s = {res[tag]["tok_per_s"]:.2f} tok/s', flush=True)
        for r in rows:
            print('   ', r['done'], flush=True)
    res['speedup_b_over_a'] = res['b']['tok_per_s'] / res['a']['tok_per_s'] if res['a']['tok_per_s'] else None
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"speedup b/a: {res['speedup_b_over_a']:.3f}", flush=True)


if __name__ == '__main__':
    main()
