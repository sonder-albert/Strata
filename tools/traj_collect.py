"""traj_collect.py — collect real-traffic prompt trajectories through strata-inkling --serve.

Purpose: arch-魔改/适配前的 prompt+轨迹数据采集(user priority #1).
Sources: ShareGPT / WildChat user turns (real traffic) or any jsonl with a text field.
Output: jsonl rows {id, source, prompt_text, prompt_ids, completion_ids, completion_text,
        n_prompt, n_completion, effort, temperature, model, engine_git, elapsed_s}
The completion_ids are what dspark/draft alignment training consumes later.

Usage:
  traj_collect.py --source sharegpt --n 500 --parallel 4 --gen 1024 \
      --out ~/dageno-modelbench/traj-data/sharegpt_traj.jsonl
"""
import os, sys, json, time, argparse, random, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = os.environ.get('TRAJ_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
TRAJD = os.path.expanduser('~/dageno-modelbench/traj-data')


def git_rev(path):
    try:
        return subprocess.check_output(['git', '-C', path, 'rev-parse', '--short', 'HEAD'],
                                       text=True).strip()
    except Exception:
        return 'unknown'


def serve_batch(jobs, parallel, gen, gen_kwargs='', maxctx=4096, model=MODEL, extra_env=None, on_done=None, timecap=7200):
    """Copied protocol from gsm8k_eval.serve_batch (proven). Returns {rid: tokens}, elapsed, err.
    on_done(rid, tokens) is invoked the moment each request completes, enabling
    incremental persistence by the caller (crash durability for multi-hour runs)."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cli = [EXE, '--serve', '--native', model, '--draft', 'off',
           '--parallel', str(parallel), '--max-context', str(maxctx)]
    p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    outs, active, pending, done_ct = {}, set(), list(jobs), 0
    t0 = time.time()

    def submit(job):
        rid, ids = job
        p.stdin.write('GENERATE %s %d %s' % (rid, gen, gen_kwargs) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()

    while pending and len(active) < parallel:
        j = pending.pop(0)
        submit(j)
        active.add(j[0])
    while done_ct < len(jobs) and time.time() - t0 < timecap:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('T r'):
            parts = line.split()
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif line.startswith('DONE r'):
            rid = line.split()[1]
            done_ct += 1
            active.discard(rid)
            if on_done is not None:
                try:
                    on_done(rid, list(outs.get(rid, [])))
                except Exception:
                    pass
            while pending and len(active) < parallel:
                j = pending.pop(0)
                submit(j)
                active.add(j[0])
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    try:
        p.wait(timeout=30)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    err = ''
    try:
        err = '\n'.join((p.stderr.read() if p.stderr else '').splitlines()[-8:])
    except Exception:
        pass
    return outs, time.time() - t0, err, done_ct


def load_sharegpt(n, seed, min_len=8, max_chars=4000):
    """First user turn of each conversation, English+Chinese mixed as-is."""
    src = os.path.join(TRAJD, 'sharegpt', 'ShareGPT_V3_unfiltered_cleaned_split.json')
    rows = json.load(open(src))
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for conv in rows:
        msgs = conv.get('conversations', [])
        if msgs and msgs[0].get('from') == 'human':
            text = msgs[0].get('value', '').strip()
            if min_len <= len(text) <= max_chars and '<image>' not in text:
                out.append({'id': conv.get('id', f'sg{len(out)}'), 'text': text})
        if len(out) >= n:
            break
    return out


def load_wildchat(n, seed, min_len=8, max_chars=4000):
    """First user turn of WildChat-1M conversations (parquet shard)."""
    import glob
    import pandas as pd
    shards = sorted(glob.glob(os.path.join(TRAJD, 'wildchat', 'data', 'train-*.parquet')))
    if not shards:
        raise SystemExit('no wildchat parquet shards in %s/wildchat/data' % TRAJD)
    df = pd.read_parquet(shards[0], columns=['conversation_hash', 'conversation', 'language'])
    rng = random.Random(seed)
    idx = list(range(len(df)))
    rng.shuffle(idx)
    out = []
    for i in idx:
        conv = df.iloc[i]['conversation']
        if conv is not None and len(conv) and conv[0].get('role') == 'user':
            text = (conv[0].get('content') or '').strip()
            if min_len <= len(text) <= max_chars:
                out.append({'id': 'wc-' + str(df.iloc[i]['conversation_hash'])[:16], 'text': text})
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='sharegpt')
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=1024)
    ap.add_argument('--effort', type=float, default=0.9)
    ap.add_argument('--temp', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--maxctx', type=int, default=4096)
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--out', required=True)
    ap.add_argument('--timecap', type=int, default=7200,
                    help='wall-clock collection budget in seconds; partial rows are kept (incremental flush)')
    ap.add_argument('--skip-done', action='store_true',
                    help='skip ids already present in the out file (resumable)')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    import inkling_template
    tok = AutoTokenizer.from_pretrained(TOKD)

    if args.source == 'sharegpt':
        rows = load_sharegpt(args.n * 3, args.seed)  # oversample; some prompts get dropped by length
    elif args.source == 'wildchat':
        rows = load_wildchat(args.n * 3, args.seed)
    else:
        raise SystemExit(f'unknown source {args.source}')

    done_ids = set()
    if args.skip_done and os.path.exists(args.out):
        for line in open(args.out):
            try:
                done_ids.add(json.loads(line)['id'])
            except Exception:
                pass
        print(f'resume: {len(done_ids)} rows already collected')

    jobs, meta = [], {}
    for r in rows:
        if r['id'] in done_ids:
            continue
        if len(jobs) >= args.n:
            break
        text = r['text']
        prompt = (inkling_template.render([{'role': 'user', 'content': text}], args.effort)
                  + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
        ids = tok.encode(prompt)
        if len(ids) > args.maxctx - args.gen - 16:
            continue
        rid = 'r%d' % len(jobs)
        jobs.append((rid, ids))
        meta[rid] = {'id': r['id'], 'text': text, 'prompt_ids': ids}

    print(f'traj_collect: {len(jobs)} prompts, parallel={args.parallel}, gen={args.gen}, temp={args.temp}')
    gk = ''
    if args.temp > 0:
        gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed)
    env_extra = {'STRATA_METAL_KEEPALIVE_MS': '0'}
    t0 = time.time()
    rev = git_rev('/Users/sonder/dageno-modelbench/strata-fork')
    written = 0
    mode = 'a' if args.skip_done else 'w'
    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)

    outf = open(os.path.expanduser(args.out), mode)
    written_ids = set()

    def write_row(rid, toks):
        nonlocal written
        m = meta.get(rid)
        if m is None or rid in written_ids or not toks:
            return
        row = {
            'id': m['id'], 'source': args.source,
            'prompt_text': m['text'], 'prompt_ids': m['prompt_ids'],
            'completion_ids': toks, 'completion_text': tok.decode(toks),
            'n_prompt': len(m['prompt_ids']), 'n_completion': len(toks),
            'effort': args.effort, 'temperature': args.temp, 'seed': args.seed,
            'model': os.path.basename(args.model), 'engine_git': rev,
            'collected_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        outf.write(json.dumps(row, ensure_ascii=False) + '\n')
        outf.flush()
        written_ids.add(rid)
        written += 1

    outs, elapsed, err, done_ct = serve_batch(jobs, args.parallel, args.gen, gk,
                                              args.maxctx, args.model, env_extra,
                                              on_done=write_row, timecap=args.timecap)
    # mop up any rows the streaming callback missed (defensive; normally zero)
    with outf as f:
        for rid, m in meta.items():
            toks = outs.get(rid)
            write_row(rid, toks or [])
    print(f'written {written}/{len(jobs)} rows to {args.out} in {time.time()-t0:.0f}s '
          f'(server elapsed {elapsed:.0f}s, done {done_ct})')
    if done_ct < len(jobs):
        print(f'WARNING incomplete. stderr tail:\n{err}')


if __name__ == '__main__':
    main()
