#!/usr/bin/env python3
"""Build tools/kld_prompts.json — the fixed 6-domain teacher-forced eval set.

Row budget mirrors the EXL3 standard 6-domain split (chat 12, code 12, wiki 9,
multilingual 6, tools 6, self 3 = 48 rows). Rows are stored as raw token-id
arrays (base64 uint32-le) so evaluation never depends on tokenizer/template
drift — both teacher and student see bit-identical input streams.

Sources (all local, no downloads):
  chat          sharegpt_traj.jsonl: prompt_ids + completion_ids concatenated
                (on-policy model output inside real user traffic)
  code          sharegpt rows whose completion has >= 2 code fences
  wiki          fineweb sample 10BT parquet, long English documents
  multilingual  wildchat rows with CJK or Cyrillic-heavy prompts
  tools         sharegpt rows with JSON-structured content (proxy for
                tool/function-call traffic — EXL3's own 'tools' corpus is not
                public; the domain label is honest about being a proxy)
  self          pure on-policy completions (completion_ids alone) — the
                self-generated domain that maximizes top-1 agreement signal

Selection is seeded (20261130) and deterministic. Rows are truncated at 2048
tokens (EXL3 row length) and must be at least 384 tokens after truncation.
Note: chat/code/tools rows are ~1.05K tokens on average because our
collections cap completions at 1024 — the protocol headline stays
token-weighted mean KLD, which is length-independent; compare absolute
n_tokens when cross-referencing EXL3's 98,304-token split.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')

ROOT = os.path.expanduser('~/dageno-modelbench')
TRAJ = os.path.join(ROOT, 'traj-data')
FINEWEB = os.path.join(ROOT, 'train-data/fineweb/sample/10BT/000_00000.parquet')
TOKD = os.path.join(ROOT, 'hf-orig')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kld_prompts.json')

SEED = 20261130
MAXLEN = 2048
MINLEN = 384

import importlib.util
spec = importlib.util.spec_from_file_location('kld_eval', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kld_eval.py'))
kld_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kld_eval)
encode_ids = kld_eval.encode_ids


def cjk_ratio(s):
    if not s:
        return 0.0
    cjk = sum(1 for ch in s if '一' <= ch <= '鿿')
    return cjk / len(s)


def cyr_ratio(s):
    if not s:
        return 0.0
    cyr = sum(1 for ch in s if 'Ѐ' <= ch <= 'ӿ')
    return cyr / len(s)


def load_traj(name):
    rows = []
    for line in open(os.path.join(TRAJ, name)):
        rows.append(json.loads(line))
    return rows


def clip(ids):
    if len(ids) < MINLEN:
        return None
    return ids[:MAXLEN]


def main():
    rng = random.Random(SEED)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    sharegpt = load_traj('sharegpt_traj.jsonl')
    wildchat = load_traj('wildchat_traj.jsonl')
    print('sharegpt %d rows, wildchat %d rows' % (len(sharegpt), len(wildchat)))

    out_rows = []

    def add(domain, ids, src, row_tag):
        ids = clip(ids)
        if ids is None:
            return False
        out_rows.append({
            'domain': domain,
            'row_id': '%s-%02d-%s' % (domain, len([r for r in out_rows if r['domain'] == domain]), row_tag),
            'source': src,
            'n_tokens': len(ids),
            'ids_b64': encode_ids(ids),
        })
        return True

    # ---- chat: prompt+completion concatenated ----
    pool = [r for r in sharegpt if len(r['prompt_ids']) + len(r['completion_ids']) >= MINLEN]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        if n >= 12:
            break
        if add('chat', r['prompt_ids'] + r['completion_ids'], 'sharegpt:' + r['id'], r['id']):
            n += 1
    print('chat: %d' % n)

    # ---- code: completions with >= 2 fenced blocks ----
    pool = [r for r in sharegpt if r.get('completion_text', '').count('```') >= 4
            and len(r['prompt_ids']) + len(r['completion_ids']) >= MINLEN]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        if n >= 12:
            break
        if add('code', r['prompt_ids'] + r['completion_ids'], 'sharegpt:' + r['id'], r['id']):
            n += 1
    print('code: %d' % n)

    # ---- wiki: fineweb long English docs, tokenized and truncated ----
    import pandas as pd
    df = pd.read_parquet(FINEWEB, columns=['text', 'id', 'language', 'language_score', 'token_count'])
    df = df[(df['language'] == 'en') & (df['token_count'] >= MAXLEN)]
    idx = list(range(len(df)))
    rng.shuffle(idx)
    n = 0
    for i in idx:
        if n >= 9:
            break
        ids = tok.encode(df['text'].iloc[i])[:MAXLEN]
        if add('wiki', ids, 'fineweb:' + str(df['id'].iloc[i]), str(i)):
            n += 1
    print('wiki: %d' % n)

    # ---- multilingual: wildchat CJK/Cyrillic-heavy ----
    pool = [r for r in wildchat
            if max(cjk_ratio(r['prompt_text']), cyr_ratio(r['prompt_text'])) > 0.25
            and len(r['prompt_ids']) + len(r['completion_ids']) >= MINLEN]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        if n >= 6:
            break
        if add('multilingual', r['prompt_ids'] + r['completion_ids'], 'wildchat:' + r['id'], r['id']):
            n += 1
    if n < 6:  # wildchat ran thin — sharegpt completions also carry multilingual content
        pool2 = [r for r in sharegpt
                 if max(cjk_ratio(r['prompt_text']), cyr_ratio(r['prompt_text'])) > 0.25
                 and len(r['prompt_ids']) + len(r['completion_ids']) >= MINLEN]
        rng.shuffle(pool2)
        for r in pool2:
            if n >= 6:
                break
            if add('multilingual', r['prompt_ids'] + r['completion_ids'], 'sharegpt:' + r['id'], r['id']):
                n += 1
    print('multilingual: %d' % n)

    # ---- tools: JSON-structured completions (proxy; see module docstring) ----
    def jsonish(r):
        ct = r.get('completion_text', '')
        return ('```json' in ct) or (ct.count('{') >= 2 and ct.count('":') >= 2) \
            or ('{' in ct and '[' in ct and '":' in ct)
    pool = [r for r in sharegpt if jsonish(r)
            and len(r['prompt_ids']) + len(r['completion_ids']) >= MINLEN]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        if n >= 6:
            break
        if add('tools', r['prompt_ids'] + r['completion_ids'], 'sharegpt:' + r['id'], r['id']):
            n += 1
    print('tools: %d (proxy domain)' % n)

    # ---- self: pure on-policy completions ----
    pool = [r for r in sharegpt if len(r['completion_ids']) >= MINLEN]
    rng.shuffle(pool)
    n = 0
    for r in pool:
        if n >= 3:
            break
        if add('self', r['completion_ids'], 'sharegpt:' + r['id'], r['id']):
            n += 1
    print('self: %d' % n)

    domains = {}
    for r in out_rows:
        domains.setdefault(r['domain'], 0)
        domains[r['domain']] += 1

    doc = {
        'format': 'kld_prompts.v1',
        'built': '2026-11-30',
        'seed': SEED,
        'max_len': MAXLEN,
        'min_len': MINLEN,
        'recipe': 'EXL3 standard 6-domain split (chat12 code12 wiki9 multi6 tools6 self3); '
                  'tools is a JSON-content proxy, rows concatenated prompt+completion',
        'tokenizer': 'hf-orig (Inkling-2-Mini official)',
        'domains': domains,
        'rows': out_rows,
    }
    with open(OUT, 'w') as f:
        json.dump(doc, f)
    total = sum(r['n_tokens'] for r in out_rows)
    print('written %s: %d rows, %d total tokens, %.1fKB' % (
        OUT, len(out_rows), total, os.path.getsize(OUT) / 1024))


if __name__ == '__main__':
    main()
