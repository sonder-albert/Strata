#!/usr/bin/env python3
"""INK_SPEC_DEFER_REPAIR real-machine A/B (q64).

Question (pre-registered): does deferring the dsp_ctx repair forward into the next
cycle's anchor row (a) preserve byte-identical greedy emission, (b) speed up spec
decode by removing one standalone M=1 trunk weight pass per partial accept, and
(c) cost draft acceptance (the drafter reads one poisoned tap position pre-repair)?

Legs: same model, same prompts, greedy, spec ON. Leg BASELINE = default repair;
leg DEFER = INK_SPEC_DEFER_REPAIR=1. Compare: token streams (byte-identical gate),
tok/s, drafts_accepted/drafts_offered from DONE lines, witness presence.

Verdict keys:
  ADOPT: byte-identical AND tok/s gain >= 3% AND acceptance drop < 2pp.
  REJECT: byte-mismatch (losslessness broken — engine bug, revert) OR acceptance
    drop >= 5pp with no speed win.
  MIXED: otherwise — report tradeoff curve for the design doc.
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


def serve_run(model, ids_list, defer):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    if defer:
        env['INK_SPEC_DEFER_REPAIR'] = '1'
    p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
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
        p.stdin.write('GEN %d %s\n' % (GEN_TOKENS, ','.join(map(str, ids))))
        p.stdin.flush()
        t0 = time.time()
        toks = []
        done = None
        while time.time() - t0 < 300:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith('T '):
                try: toks.append(int(line.split()[1]))
                except Exception: pass
            if line.startswith('DONE '):
                done = line.strip()
                break
        dt = time.time() - t0
        out.append(dict(tokens=toks, seconds=dt, done=done))
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        _, serr = p.communicate(timeout=20)
    except Exception:
        p.kill()
        _, serr = p.communicate()
    witness = '[defer-repair]' in (serr or '')
    return out, witness


def parse_done(done):
    # solo GEN DONE layout (ink_serve.h finish_req, is_solo):
    #   DONE generated prompt_len prompt_ms dec_ms reason drafts_acc drafts_off reused
    # indices:  0      1         2          3         4      5      6          7           8
    # (2026-12-01 audit: the trailing-int scan read (generated, accepted) — the
    # acceptance verdict key would have been meaningless.)
    if not done:
        return None, None
    parts = done.split()
    if len(parts) >= 9 and parts[0] == 'DONE':
        try:
            return int(parts[6]), int(parts[7])
        except ValueError:
            return None, None
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    ids_list = []
    for text in PROMPTS:
        ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True)
        ids_list.append(ids)

    res = {}
    for leg, defer in [('baseline', False), ('defer', True)]:
        rows, witness = serve_run(args.model, ids_list, defer)
        tot_tok = sum(len(r['tokens']) for r in rows)
        tot_sec = sum(r['seconds'] for r in rows)
        acc_sum = off_sum = 0
        for r in rows:
            a, o = parse_done(r['done'])
            if a is not None: acc_sum += a
            if o is not None: off_sum += o
        res[leg] = dict(
            tok_per_s=tot_tok / max(1e-9, tot_sec),
            total_tokens=tot_tok, total_seconds=tot_sec,
            drafts_accepted=acc_sum, drafts_offered=off_sum,
            acc_rate=(acc_sum / off_sum if off_sum else None),
            witness=witness, rows=[dict(ntok=len(r['tokens']), sec=r['seconds'], done=r['done']) for r in rows],
        )
        res[leg]['streams'] = [r['tokens'] for r in rows]

    # byte-identity gate
    ident = all(a == b for a, b in zip(res['baseline']['streams'], res['defer']['streams']))
    res['byte_identical'] = ident
    b, d = res['baseline'], res['defer']
    res['speedup'] = d['tok_per_s'] / max(1e-9, b['tok_per_s'])
    if b['acc_rate'] is not None and d['acc_rate'] is not None:
        res['acc_delta_pp'] = 100.0 * (d['acc_rate'] - b['acc_rate'])
    # witness gates: defer leg must show witness IF any partial accept occurred;
    # absence of partial accepts means the A/B is vacuous — flag it.
    res['vacuity_flag'] = (b['drafts_offered'] or 0) == (b['drafts_accepted'] or 0)

    with open(args.out, 'w') as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'streams'} if isinstance(v, dict) else v
                   for k, v in res.items()}, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'baseline' and k != 'defer'}, indent=2))
    print(f"baseline {b['tok_per_s']:.2f} tok/s acc {b['acc_rate']}; defer {d['tok_per_s']:.2f} tok/s acc {d['acc_rate']}; identical={ident}")


if __name__ == '__main__':
    main()
