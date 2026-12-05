"""Build training text jsonl on the cloud instance: engram memory-graft mixture.
Engram hit distribution is fixed by token-id hashing, so coverage and hit/miss balance
drive the mixture. Research-backed target (research/engram-training-data.md):
  ~60% fineweb natural text (n-gram coverage, the memory table's native habitat)
  ~30% OpenR1-Math-220k reasoning traces (the downstream capability we care about)
  ~10% OpenMathInstruct-2 solutions (dense math n-grams)
Kaggle 9h affords only ~20-30M tokens anyway, so 2400/1200/400 texts is a probe-scale mix."""
import json
out = 'train_texts.jsonl'
try:
    with open(out) as f:
        n = sum(1 for _ in f)
    if n >= 2000:
        print(f'{out} already has {n} lines')
        raise SystemExit
except FileNotFoundError:
    pass

def harvest(stream_iter, field, limit, fh, minlen=200, maxlen=2000, tag=''):
    n = 0
    for row in stream_iter:
        t = (row.get(field) or '').strip()
        if len(t) > minlen:
            fh.write(json.dumps({'text': t[:maxlen]}) + '\n')
            n += 1
            if n >= limit:
                break
    print(f'wrote {n} {tag} texts')
    return n

from datasets import load_dataset
total = 0
with open(out, 'w') as fh:
    # 60% fineweb natural text
    try:
        ds = load_dataset('HuggingFaceFW/fineweb', 'sample-10BT', split='train', streaming=True)
    except Exception:
        ds = load_dataset('swift/fineweb', split='train', streaming=True)
    total += harvest(ds, 'text', 2400, fh, tag='fineweb')
    # 30% OpenR1-Math-220k: reasoning traces (use the problem+solution concatenation)
    try:
        ds = load_dataset('open-r1/OpenR1-Math-220k', 'default', split='train', streaming=True)
        rows = ({'text': (r.get('problem', '') + '\n' + (r.get('solution') or ''))} for r in ds)
        total += harvest(rows, 'text', 1200, fh, tag='openr1-math')
    except Exception as e:
        print('openr1 failed:', e)
    # 10% OpenMathInstruct-2 solutions
    try:
        ds = load_dataset('nvidia/OpenMathInstruct-2', split='train_1M', streaming=True)
        rows = ({'text': (r.get('problem', '') + '\n' + (r.get('generated_solution') or ''))} for r in ds)
        total += harvest(rows, 'text', 400, fh, tag='openmathinstruct')
    except Exception as e:
        print('openmathinstruct failed:', e)
    # fallback filler if the math corpora are unreachable
    if total < 2400:
        ds = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train', streaming=True)
        total += harvest(ds, 'text', 2400 - total, fh, tag='wikitext-fallback')
print(f'total {total} training texts')
