#!/usr/bin/env python3
"""vsl_multilingual_probe.py — multilingual/rare-token quality probe for the vocab-shortlist crop.

Design-doc gate D2 with anti-vacuity witness. Generates on multilingual prompts with
BOTH packs (greedy, same seed) and measures:
  - termination/cap-out: crop must not increase cap-outs
  - COVERAGE WITNESS: fraction of the FULL pack's generated token ids outside the
    shortlist. If this is ~0, the probe cannot detect tail damage and the gate must
    be reported UNINFORMATIVE, never silently passed.
  - divergence: fraction of rows whose token streams differ across the two packs
    (expected nonzero for a lossy change — the question is whether behavior degenerates)
  - off-list attempts: the vsl pack can never emit off-list ids by construction; what
    matters is whether rows that needed rare tokens degrade (cap-out/loop) instead.

Usage: python vsl_multilingual_probe.py --out /tmp/vsl_multilingual.json [--gen 256]
"""
import json
import os
import struct
import sys

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import gsm8k_eval

FULL = os.environ.get('PACK_FULL', '/Users/sonder/dageno-modelbench/sq10.strata')
VSL = os.environ.get('PACK_VSL', '/Users/sonder/dageno-modelbench/sq10-vsl24k.strata')
SL_PATH = os.environ.get('VSL_SHORTLIST', '/Users/sonder/dageno-modelbench/traj-data/vocab_shortlist_24k.bin')

PROMPTS = [
    "请用文言文写一段关于秋天的短文，大约一百字。",
    "Write a short poem mixing English and Japanese (日本語) naturally.",
    "解释一下「饕餮」「氤氲」「耄耋」这三个罕见汉字词的意思。",
    "Write a sentence that uses the emoji 🦤🪸🫠 exactly once each.",
    "한국어와 English를 섞어서 짧은 문장을 만들어 주세요.",
    "اكتب جملة قصيرة باللغة العربية عن العلم.",
    "List five mathematical symbols like ∀, ∃, ℤ, ∴, ⊕ and use each in a correct sentence.",
    "用繁體中文寫一句話，然後用簡體中文改寫同一句话。",
    "Write python code that prints the unicode escape \\u4e00-\\u9fff range boundaries.",
    "Répondez en français : quelle est la différence entre « é » et « è » ?",
    "请写一段包含生僻标点「〝〟『』﹏」的对话。",
    "Explain the difference between the characters 己, 已, and 巳.",
]


def run_pack(model, gen, env_extra):
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(gsm8k_eval.TOKD if hasattr(gsm8k_eval, 'TOKD') else '/Users/sonder/dageno-modelbench/hf-orig')
    jobs = []
    for i, pr in enumerate(PROMPTS):
        jobs.append(('m%d' % i, tok.encode(pr)))
    res, tail = gsm8k_eval.serve_batch(jobs, 1, gen, env_extra, model=model, timecap=3600)
    rows = []
    for rid, ids in jobs:
        toks = res.get(rid, [])
        rows.append({'rid': rid, 'tokens': toks, 'n': len(toks),
                     'finished': rid in res.done, 'at_cap': len(toks) >= gen - 1})
    return rows


def main():
    raw = open(SL_PATH, 'rb').read()
    count = struct.unpack_from('<I', raw, 4)[0]
    inset = set(struct.unpack_from('<%dI' % count, raw, 8))
    gen = 256
    if '--gen' in sys.argv:
        gen = int(sys.argv[sys.argv.index('--gen') + 1])

    rows_full = run_pack(FULL, gen, {'INK_VOCAB_SHORTLIST': '0'})
    rows_vsl = run_pack(VSL, gen, {'INK_VOCAB_SHORTLIST': '1'})

    def cov(rows):
        total = sum(r['n'] for r in rows)
        outside = sum(1 for r in rows for t in r['tokens'] if t not in inset)
        return outside, total, (outside / total if total else 0.0)

    of, tf, frac_full = cov(rows_full)
    ov, tv, frac_vsl = cov(rows_vsl)
    ndiff = sum(1 for a, b in zip(rows_full, rows_vsl) if a['tokens'] != b['tokens'])
    capf = sum(1 for r in rows_full if r['at_cap'])
    capv = sum(1 for r in rows_vsl if r['at_cap'])
    informative = frac_full > 0.001
    out = {
        'gen': gen, 'n_prompts': len(PROMPTS),
        'full_offlist_tokens': of, 'full_total': tf, 'full_offlist_frac': frac_full,
        'vsl_offlist_tokens': ov, 'vsl_total': tv,
        'rows_divergent': ndiff,
        'capout_full': capf, 'capout_vsl': capv,
        'anti_vacuity': {
            'informative': informative,
            'note': ('full pack DID emit off-shortlist tokens — probe can detect tail damage'
                     if informative else
                     'full pack never left the shortlist on these prompts — UNINFORMATIVE, strengthen the prompt set'),
        },
        'verdict_seed': {
            'termination_preserved': capv <= capf,
            'divergence_frac': ndiff / len(PROMPTS),
        },
        'rows_full': [{k: v for k, v in r.items() if k != 'tokens'} | {'n_tokens': r['n']} for r in rows_full],
        'rows_vsl': [{k: v for k, v in r.items() if k != 'tokens'} | {'n_tokens': r['n']} for r in rows_vsl],
    }
    path = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/tmp/vsl_multilingual.json'
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith('rows_')}, indent=1))


if __name__ == '__main__':
    main()
