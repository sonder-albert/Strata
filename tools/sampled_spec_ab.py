#!/usr/bin/env python3
"""Real-device A/B harness for INK_SPEC_SAMPLED / INK_DSPARK_SAMPLED.

Purpose (wave72 action item): measure whether exact full-Leviathan sampled
speculation is a speed win at production sampling temperatures, and calibrate
the sharpness knob beta. This script only prepares and runs the measurement;
it does not decide production enablement.

Grid (default): T in {0.6,0.75,0.9} x mode in {off,greedy,sampled}.
Outputs per cell: tokens, wall seconds, tok/s, draft acceptance counters when
the DONE line exposes them, reproducibility across repeated runs, and the raw
DONE lines. The primary metric is cost per committed token, not acceptance alone.

Usage:
  python3 tools/sampled_spec_ab.py \
    --model /Users/sonder/dageno-modelbench/sq10.strata \
    --tokenizer /Users/sonder/dageno-modelbench/hf-orig \
    --out /tmp/sampled_spec_ab.json

Important discipline:
  - Do NOT run while eval_orchestrator/serve_pool owns the GPU.
  - Do NOT combine sampled mode with D-cut envs; margins semantics are unresolved.
  - Sampled streams are reproducible for a fixed seed, not token-identical to off/greedy.
"""
import argparse, json, os, re, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "A store sells apples for $2 each. If you buy more than 10 apples, you get a 20% discount on the total. How much do 25 apples cost? Show your reasoning step by step.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
]

DRAFTS_RE = re.compile(r'drafts=(\d+):(\d+)')


def wait_ready(p, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY')
        if line.startswith('READY '):
            return
    raise RuntimeError('READY timeout')


def run_engine(model, ids_list, mode, temp, beta, seed_base, gen_tokens, max_context, draft_flag):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    # Clean all interacting knobs explicitly. The harness must not inherit a
    # D-cut or top8 dump environment from an interactive shell.
    for k in list(env):
        if k.startswith('INK_SPEC_DCUT') or k.startswith('INK_DRAFT_TOP8'):
            env.pop(k, None)
    env.pop('INK_SPEC_SAMPLED', None)
    env.pop('INK_DSPARK_SAMPLED', None)
    env.pop('INK_DSPARK_DRAFT_BETA', None)
    env.pop('INK_DSPARK_DRAFT_TEMP', None)
    env.pop('INK_DSPARK_SAMPLED_SEED', None)
    if mode == 'sampled':
        env['INK_SPEC_SAMPLED'] = '1'
        env['INK_DSPARK_SAMPLED'] = '1'
        env['INK_DSPARK_DRAFT_BETA'] = str(beta)
        env['INK_DSPARK_SAMPLED_SEED'] = str(seed_base)
    elif mode == 'greedy':
        # Legacy argmax chain. INK_SPEC_SAMPLED remains off so non-greedy merged
        # speculation is closed; solo chain still verifies exact one-hot q.
        pass
    elif mode == 'off':
        draft_flag = 'off'
    else:
        raise ValueError(mode)

    cli = [EXE, '--serve', '--native', model, '--draft', draft_flag,
           '--parallel', '1', '--max-context', str(max_context)]
    p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    try:
        wait_ready(p)
        rows = []
        for pi, ids in enumerate(ids_list):
            seed = seed_base + pi
            opts = f'temperature={temp} seed={seed}'
            cmd = f'GEN {gen_tokens} {opts} ' + ','.join(map(str, ids)) + '\n'
            p.stdin.write(cmd)
            p.stdin.flush()
            t0 = time.time()
            toks, done_raw = [], None
            while time.time() - t0 < 360:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith('T '):
                    try:
                        toks.append(int(line.split()[1]))
                    except Exception:
                        pass
                elif line.startswith('DONE '):
                    done_raw = line.strip()
                    break
            dt = time.time() - t0
            drafts = None
            if done_raw:
                m = DRAFTS_RE.search(done_raw)
                if m:
                    drafts = {'accepted': int(m.group(1)), 'offered': int(m.group(2))}
                else:
                    # legacy positional DONE parsing fallback: last numeric pair before reused
                    nums = re.findall(r'\b(\d+)\b', done_raw)
                    if len(nums) >= 4:
                        drafts = {'accepted': int(nums[-3]), 'offered': int(nums[-2]), 'fallback positional': True}
            rows.append({'prompt_index': pi, 'seed': seed, 'ntok': len(toks), 'seconds': dt,
                         'tok_per_s': len(toks) / dt if dt > 0 else 0.0,
                         'tokens': toks, 'done': done_raw, 'drafts': drafts})
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
            p.wait(timeout=5)
        return rows
    finally:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


def summarize(rows):
    total_tok = sum(r['ntok'] for r in rows)
    total_s = sum(r['seconds'] for r in rows)
    acc = sum((r.get('drafts') or {}).get('accepted', 0) for r in rows)
    off = sum((r.get('drafts') or {}).get('offered', 0) for r in rows)
    return {'tokens': total_tok, 'seconds': total_s,
            'tok_per_s': total_tok / total_s if total_s else 0.0,
            'drafts_accepted': acc, 'drafts_offered': off,
            'accept_rate': acc / off if off else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/Users/sonder/dageno-modelbench/sq10.strata')
    ap.add_argument('--tokenizer', default='/Users/sonder/dageno-modelbench/hf-orig')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen-tokens', type=int, default=192)
    ap.add_argument('--max-context', type=int, default=4096)
    ap.add_argument('--n-prompts', type=int, default=len(PROMPTS))
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--temps', default='0.6,0.75,0.9')
    ap.add_argument('--modes', default='off,greedy,sampled')
    ap.add_argument('--betas', default='1.0')
    ap.add_argument('--seed-base', type=int, default=20261207)
    ap.add_argument('--draft', default='on', choices=['auto', 'on'])
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids_list = []
    for pr in PROMPTS[:args.n_prompts]:
        ids = tok.apply_chat_template([{'role': 'user', 'content': pr}], add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = ids['input_ids']
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids_list.append(ids)

    temps = [float(x) for x in args.temps.split(',') if x]
    modes = [x for x in args.modes.split(',') if x]
    betas = [float(x) for x in args.betas.split(',') if x]
    result = {'exe': EXE, 'model': args.model, 'gen_tokens': args.gen_tokens,
              'created_at': time.strftime('%F %T'), 'cells': []}

    for temp in temps:
        for mode in modes:
            mode_betas = betas if mode == 'sampled' else [1.0]
            for beta in mode_betas:
                runs = []
                for rep in range(args.repeats):
                    rows = run_engine(args.model, ids_list, mode, temp, beta,
                                      args.seed_base + rep * 1000, args.gen_tokens,
                                      args.max_context, args.draft)
                    runs.append({'repeat': rep, 'rows': rows, 'summary': summarize(rows)})
                # reproducibility within a fixed cell: rows are seeded per prompt,
                # repeated runs should emit identical token streams.
                reproducible = None
                if len(runs) > 1:
                    # Compare token streams only; wall-clock fields vary by construction.
                    reproducible = all([row['tokens'] for row in r['rows']] == [row['tokens'] for row in runs[0]['rows']]
                                       for r in runs[1:])
                cell = {'temperature': temp, 'mode': mode, 'beta': beta,
                        'runs': runs, 'reproducible': reproducible,
                        'summary': summarize([row for run in runs for row in run['rows']])}
                result['cells'].append(cell)
                print('cell T=%.2f mode=%s beta=%s tok/s=%.2f acc=%s/%s repro=%s' %
                      (temp, mode, beta, cell['summary']['tok_per_s'],
                       cell['summary']['drafts_accepted'], cell['summary']['drafts_offered'], reproducible), flush=True)

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
