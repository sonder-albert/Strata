#!/usr/bin/env python3
"""Engram adaptation mixture builder (research/engram-training-data.md recipe).

Builds train/heldout jsonl from:
  - fineweb sample-10BT (streaming, ~60% share target)
  - OpenR1-Math-220k default split (~30%)
  - existing local 7000 web texts as seed coverage bonus (folded into fineweb share)
  - optional OpenMathInstruct-2 train_1M streaming (~10%)  [default ON, small quota]

Output: engram_mix_train.jsonl / engram_mix_heldout.jsonl + mixture_manifest.json
Heldout = stratified 2% per source, disjoint from train. Idempotent: skips if
manifest matches target sizes (rebuild with --force).

Design constraints (engram-training-data.md):
  - hit/miss balance: natural text dominates; math is trace-formatted think-style
  - coverage matters more than volume per source: prefer breadth over repetition
"""
import argparse, hashlib, json, os, random, sys, time

OUT = os.path.expanduser('~/dageno-modelbench/engram-data')
PY = sys.executable

def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)

def norm_text(t):
    t = (t or '').strip()
    return t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-fineweb', type=int, default=18000)
    ap.add_argument('--n-openr1', type=int, default=9000)
    ap.add_argument('--n-omi', type=int, default=3000)
    ap.add_argument('--heldout-frac', type=float, default=0.02)
    ap.add_argument('--seq-cap-chars', type=int, default=24000, help='truncate overlong docs (think traces can be huge)')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    man_path = f'{OUT}/mixture_manifest.json'
    target = {'n_fineweb': args.n_fineweb, 'n_openr1': args.n_openr1, 'n_omi': args.n_omi,
              'heldout_frac': args.heldout_frac, 'seq_cap_chars': args.seq_cap_chars}
    if os.path.exists(man_path) and not args.force:
        old = json.load(open(man_path))
        if old.get('target') == target and old.get('status') == 'complete':
            log('manifest matches target, nothing to do (use --force to rebuild)')
            return

    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
    # hf-mirror is the proven channel in this network; direct hf.co 401s on unauth range
    # measured 2026-12-07: the proxy kills large xet/parquet transfers mid-body
    # (~30-38MB in, peer close); hf-mirror direct streams fast and complete.
    for pv in ('https_proxy', 'HTTPS_PROXY', 'http_proxy', 'HTTP_PROXY'):
        os.environ.pop(pv, None)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    from datasets import load_dataset

    rng = random.Random(42)
    rows = []  # (source, text)

    # ---- fineweb (streamed) ----
    extd = os.path.join(OUT, 'ext-parquet')
    fw_pq = sorted(os.path.join(extd, f) for f in os.listdir(extd)
                   if f.startswith('fineweb__') and f.endswith('.parquet')) if os.path.isdir(extd) else []
    if fw_pq:
        log(f'loading fineweb from {len(fw_pq)} local parquet shards, target {args.n_fineweb}...')
        fw = load_dataset('parquet', data_files=fw_pq, split='train', streaming=True)
    else:
        log(f'streaming fineweb sample-10BT, target {args.n_fineweb}...')
        fw = load_dataset('HuggingFaceFW/fineweb', 'sample-10BT', split='train', streaming=True)
    got = 0
    for ex in fw:
        t = norm_text(ex.get('text'))
        if len(t) < 400:   # skip stubs; hit coverage needs real n-gram context
            continue
        rows.append(('fineweb', t[:args.seq_cap_chars]))
        got += 1
        if got % 4000 == 0:
            log(f'  fineweb {got}/{args.n_fineweb}')
        if got >= args.n_fineweb:
            break
    log(f'fineweb done: {got}')

    # ---- OpenR1-Math-220k ----
    # local parquet shards (aria2 multi-connection download — hub single-stream is
    # throttled to <100KB/s in this network, aria2 x8 does full shards in ~1min).
    # fall back to hub load only when the local dir is missing/incomplete.
    pqdir = os.path.join(OUT, 'openr1-parquet')
    pq = sorted(f for f in os.listdir(pqdir) if f.endswith('.parquet')) if os.path.isdir(pqdir) else []
    if pq:
        log(f'loading OpenR1-Math-220k from {len(pq)} local parquet shards, target {args.n_openr1}...')
        r1 = load_dataset('parquet', data_files=[os.path.join(pqdir, f) for f in pq], split='train')
    else:
        log(f'loading OpenR1-Math-220k default split from hub (slow path), target {args.n_openr1}...')
        r1 = load_dataset('open-r1/OpenR1-Math-220k', 'default', split='train')
    idx = list(range(len(r1)))
    rng.shuffle(idx)
    got = 0
    for i in idx:
        ex = r1[i]
        # think-format trace: problem + solution; keep the natural reasoning text.
        # parquet shards carry solution/generations depending on schema vintage.
        parts = []
        if ex.get('problem'): parts.append('Problem: ' + ex['problem'].strip())
        sol = ex.get('solution') or ''
        if not sol and ex.get('generations'):
            gens = ex['generations']
            sol = gens[0] if isinstance(gens, (list, tuple)) and gens else str(gens)
        if sol: parts.append(sol.strip())
        t = norm_text('\n\n'.join(parts))
        if len(t) < 200:
            continue
        rows.append(('openr1_math', t[:args.seq_cap_chars]))
        got += 1
        if got >= args.n_openr1:
            break
    log(f'openr1 done: {got}')

    # ---- OpenMathInstruct-2 (streamed, small quota) ----
    if args.n_omi > 0:
        log(f'streaming OpenMathInstruct-2 train_1M, target {args.n_omi}...')
        try:
            omi_pq = sorted(os.path.join(extd, f) for f in os.listdir(extd)
                            if f.startswith('omi2__') and f.endswith('.parquet')) if os.path.isdir(extd) else []
            if omi_pq:
                omi = load_dataset('parquet', data_files=omi_pq, split='train', streaming=True)
            else:
                omi = load_dataset('nvidia/OpenMathInstruct-2', split='train_1M', streaming=True)
            got = 0
            for ex in omi:
                parts = []
                if ex.get('problem'): parts.append('Problem: ' + ex['problem'].strip())
                sol = ex.get('generated_solution') or ''
                if sol: parts.append(sol.strip())
                t = norm_text('\n\n'.join(parts))
                if len(t) < 200:
                    continue
                rows.append(('omi2', t[:args.seq_cap_chars]))
                got += 1
                if got >= args.n_omi:
                    break
            log(f'omi2 done: {got}')
        except Exception as e:
            log(f'omi2 skipped (stream error): {str(e)[:120]}')

    # ---- fold in the existing local 7000 web-text seed as fineweb-share bonus ----
    seed_n = 0
    for seed_path in (os.path.expanduser('~/dageno-modelbench/modelscope-boot/train_texts.jsonl'),
                      os.path.expanduser('~/dageno-modelbench/colab/engram_train_texts.jsonl')):
        if os.path.exists(seed_path):
            for line in open(seed_path):
                try:
                    t = norm_text(json.loads(line).get('text'))
                except Exception:
                    continue
                if len(t) >= 400:
                    rows.append(('fineweb_seed', t[:args.seq_cap_chars]))
                    seed_n += 1
    log(f'local seed folded: {seed_n}')

    # ---- stratified split ----
    by_src = {}
    for s, t in rows:
        by_src.setdefault(s, []).append(t)
    train, heldout, stats = [], [], {}
    for s, ts in sorted(by_src.items()):
        rng.shuffle(ts)
        n_ho = max(5, int(len(ts) * args.heldout_frac))
        heldout += [(s, t) for t in ts[:n_ho]]
        train += [(s, t) for t in ts[n_ho:]]
        stats[s] = {'total': len(ts), 'heldout': n_ho,
                    'train': len(ts) - n_ho,
                    'mean_chars': sum(len(t) for t in ts) // len(ts)}
    rng.shuffle(train)
    rng.shuffle(heldout)

    def dump(path, rows_):
        with open(path, 'w') as f:
            for s, t in rows_:
                f.write(json.dumps({'text': t, 'source': s}, ensure_ascii=False) + '\n')

    train_path = f'{OUT}/engram_mix_train.jsonl'
    ho_path = f'{OUT}/engram_mix_heldout.jsonl'
    dump(train_path, train)
    dump(ho_path, heldout)

    man = {'target': target, 'status': 'complete', 'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
           'stats': stats, 'train_rows': len(train), 'heldout_rows': len(heldout),
           'train_path': train_path, 'heldout_path': ho_path}
    json.dump(man, open(man_path, 'w'), indent=1)
    log(f"WROTE train={len(train)} heldout={len(heldout)} -> {OUT}")
    for s, st in stats.items():
        log(f"  {s}: total={st['total']} mean_chars={st['mean_chars']}")

if __name__ == '__main__':
    main()
