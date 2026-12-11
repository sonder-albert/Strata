#!/usr/bin/env python3
"""Build tools/kld_prompts_v2.json — kld_prompts.v1 rows + two wave42 domains.

Why v2 exists: EXL3's own data showed quantization damage amplifying with
context length (KLD 0.0591 standard -> 0.1877 agentic-long 16K/32K) while
short-domain evals hid it. wave42 flagged this as OUR evaluation blind spot:
the v1 6-domain split caps at 2048 tokens. v2 adds:

  thinkchain  on-policy math reasoning completions (openr1_run3_full
              trajectories, finish=stop rows): dense step-by-step LaTeX-ish
              reasoning — the distribution family Inkling actually emits when
              thinking. Quantization drift HERE predicts thinking-quality
              degradation better than sharegpt chat rows.
  longctx     fineweb documents truncated to 6144 tokens. Not 16K/32K (the
              engine max-context used everywhere in our harness is 4096..8192
              and SCORE teacher-forcing cost scales with length), but long
              enough for context-length-dependent drift to start showing;
              documented honestly as a mid-length proxy, not a replication of
              EXL3's 32K domain.

Tokenization: hf-orig tokenizer, same as v1 (raw ids stored as b64 uint32-le,
no template, no drift). Selection seeded, deterministic.

Run:  /opt/anaconda3/envs/pytorch_venv/bin/python build_kld_prompts_v2.py
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')

ROOT = os.path.expanduser('~/dageno-modelbench')
TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import kld_eval as ke

SEED = 20261201
OUT = os.path.join(TOOLS, 'kld_prompts_v2.json')
N_THINK, N_LONG = 6, 4
LONG_LEN = 6144

rng = random.Random(SEED)

# ---- base rows from v1 (already tokenized; carried verbatim) ----
v1 = json.load(open(os.path.join(TOOLS, 'kld_prompts.json')))
rows = list(v1['rows'])

# ---- thinkchain: on-policy openr1 completions, finished rows ----
think_rows = []
traj_path = os.path.join(ROOT, 'trajectories/openr1_run3_full.jsonl')
cands = []
for line in open(traj_path):
    r = json.loads(line)
    if r.get('finish') != 'stop':
        continue
    ids = r.get('token_ids') or []
    if not (700 <= len(ids) <= 3072):
        continue
    cands.append((r['rid'], ids, len(ids)))
cands.sort(key=lambda x: x[0])
picked = rng.sample(cands, min(N_THINK, len(cands)))
for rid, ids, n in picked:
    rows.append({
        'domain': 'thinkchain',
        'row_id': 'thinkchain-openr1-%s' % rid,
        'source': 'openr1_run3_full:%s' % rid,
        'n_tokens': n,
        'ids_b64': ke.encode_ids(ids),
    })

# ---- longctx: fineweb documents truncated to LONG_LEN tokens ----
import pyarrow.parquet as pq
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'hf-orig'))
pf = pq.ParquetFile(os.path.join(ROOT, 'train-data/fineweb/sample/10BT/000_00000.parquet'))
long_rows = []
# scan batches deterministically until enough long docs found (fineweb rows
# are mostly short; long docs are ~1-3% of rows)
scan0 = rng.randrange(0, 20)
batches = list(pf.iter_batches(batch_size=200, columns=['text']))
candidates = []
for hop in range(min(8, len(batches))):
    batch = batches[(scan0 + hop) % len(batches)].to_pandas()
    for i, text in enumerate(batch['text']):
        cl = len(text)
        if cl < 20000:  # ~5k+ tokens at ~4 chars/token; truncation fills the rest
            continue
        ids = tok(text)['input_ids'][:LONG_LEN]
        if len(ids) >= 3000:  # accept 3k-6.1k rows; documented as mid-length proxy
            candidates.append(((scan0 + hop) * 1000 + i, ids, len(ids)))
    if len(candidates) >= N_LONG:
        break
for rid, ids, n in candidates[:N_LONG]:
    rows.append({
        'domain': 'longctx',
        'row_id': 'longctx-fw-%d' % rid,
        'source': 'fineweb:000_00000:batch%d' % (scan0 + (rid // 1000) - scan0),
        'n_tokens': n,
        'ids_b64': ke.encode_ids(ids),
    })

domains = {}
for r in rows:
    domains[r['domain']] = domains.get(r['domain'], 0) + 1

doc = {
    'format': 'kld_prompts.v2',
    'built': '2026-12-01',
    'seed': SEED,
    'recipe': ('v1 EXL3 standard 6-domain rows verbatim + thinkchain '
               '(on-policy openr1 completions, finish=stop) x%d + longctx '
               '(fineweb docs truncated to %d tokens — mid-length proxy for '
               'EXL3 16K/32K agentic-long, NOT a replication; see wave42)') % (N_THINK, LONG_LEN),
    'tokenizer': 'hf-orig (Inkling-2-Mini official)',
    'domains': domains,
    'rows': rows,
}
json.dump(doc, open(OUT, 'w'))
print('written', OUT)
print('domains:', domains)
print('total rows:', len(rows), 'total tokens:', sum(r['n_tokens'] for r in rows))
