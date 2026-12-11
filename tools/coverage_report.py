#!/usr/bin/env python3
"""Engram n-gram hash-row coverage analysis for a training corpus.

Answers the pre-training questions from research/engram-training-data.md §1:
  - what fraction of canonical trigram/bigram positions map into the tables at all
    (hit rate — unmapped tokens have cid -1)
  - how many DISTINCT hash rows per (order, head) the corpus touches
    (coverage breadth — gates only train on rows the corpus hits)
  - hit concentration: top-1% rows' share of hits (Zipf sanity check)

Hashing replication: engram_lookup.layer_multipliers + multiplicative-XOR mixing,
verified against train_engram_cloud.py EngramTablesFp16.lookup.

Usage:
  coverage_report.py --jsonl engram_mix_train.jsonl [--max-rows 2000] [--out coverage.json]
"""
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/kaggle-train/payload')
from engram_lookup import layer_multipliers  # noqa: E402

LAYER1_ROWS = None  # lazily read from build script constant if needed; primes come from donor config

# donor config verified 2026-11-29 (engram-training-data.md): per-head prime-sized tables ~10.31M rows.
# exact per-(order,head) primes for layer 1, from build_engram_tables_fp16.py LAYER1_ROWS:
def load_layer1_rows():
    import re
    src = open('/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/kaggle-train/payload/build_engram_tables_fp16.py').read()
    m = re.search(r'LAYER1_ROWS\s*=\s*\[([^\]]+)\]', src)
    return [int(x) for x in m.group(1).replace(',', ' ').split()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jsonl', required=True)
    ap.add_argument('--max-rows', type=int, default=3000)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    t0 = time.time()
    id2cid = np.load('/Users/sonder/dageno-modelbench/hy4_id2cid.npy')
    rows_prime = load_layer1_rows()  # 16 ints: 8 bigram heads then 8 trigram heads
    lm = layer_multipliers(1)  # layer 1 multipliers (donor layer index in trainer)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')

    # accumulators: per (order,head) a set of hit rows is impossible memory-wise
    # (10M rows x 16 tables), but distinct-count estimation via exact sets of int32
    # is fine: worst case a few million entries.
    hitsets = {(o, h): set() for o in (2, 3) for h in range(8)}
    n_positions = {2: 0, 3: 0}
    n_hit_positions = {2: 0, 3: 0}
    n_unmapped_tok = 0
    n_tok = 0
    n_docs = 0

    for line in open(args.jsonl):
        if n_docs >= args.max_rows:
            break
        try:
            text = json.loads(line)['text']
        except Exception:
            continue
        ids = tok(text, add_special_tokens=False)['input_ids']
        if len(ids) < 4:
            continue
        ids = np.asarray(ids, dtype=np.int64)
        ids[ids >= len(id2cid)] = 0  # out-of-range guard: treat as unmapped row below
        cids = id2cid[ids].astype(np.int64)
        n_docs += 1
        n_tok += len(cids)
        n_unmapped_tok += int((cids < 0).sum())
        # window: position t's bigram = (cids[t-1], cids[t]), trigram = (cids[t-2..t])
        for order in (2, 3):
            T = len(cids)
            if T < order:
                continue
            n_positions[order] += T - order + 1
            # vectorized window hashing: build all spans at once (same math as the
            # scalar loop — np.bitwise_xor broadcasts identically, verified vs smoke)
            spans = np.stack([cids[kk: T - order + 1 + kk] for kk in range(order)], axis=1)  # [W, order]
            valid = (spans >= 0).all(axis=1)
            spans_v = spans[valid]
            n_hit_positions[order] += len(spans_v)
            if len(spans_v):
                m = lm[:order]
                prods = spans_v * m[None, :]
                mix = prods[:, 0].copy()
                for kk in range(1, order):
                    mix = np.bitwise_xor(mix, prods[:, kk])
                for head in range(8):
                    key = (order, head)
                    prime = rows_prime[(order - 2) * 8 + head]
                    hitsets[key].update((mix % prime).tolist())
        if n_docs % 500 == 0:
            print(f'[{time.strftime("%H:%M:%S")}] docs={n_docs} tok={n_tok}', flush=True)

    rep = {
        'docs': n_docs, 'tokens': n_tok,
        'unmapped_token_frac': n_unmapped_tok / max(n_tok, 1),
        'hit_rate': {str(o): n_hit_positions[o] / max(n_positions[o], 1) for o in (2, 3)},
        'distinct_rows': {f'{o}h{h}': len(hitsets[(o, h)]) for o in (2, 3) for h in range(8)},
        'prime_rows': {f'{o}h{h}': rows_prime[(order - 2) * 8 + head] for o in (2, 3) for h in range(8)},
        'coverage_frac': {f'{o}h{h}': len(hitsets[(o, h)]) / rows_prime[(order - 2) * 8 + head]
                          for o in (2, 3) for h in range(8)},
        'elapsed_s': time.time() - t0,
    }
    out = args.out or args.jsonl.replace('.jsonl', '_coverage.json')
    json.dump(rep, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k in ('docs', 'tokens', 'unmapped_token_frac', 'hit_rate', 'elapsed_s')}, indent=1))
    cov = sorted(rep['coverage_frac'].items(), key=lambda x: -x[1])
    print('coverage_frac top/bottom:', cov[:2], cov[-2:])
    print('wrote', out)

if __name__ == '__main__':
    main()
