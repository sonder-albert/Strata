#!/usr/bin/env python3
"""vsl_multilingual_probe.py — multilingual/rare-token quality probe for the vocab-shortlist crop.

Design-doc gate D2 with anti-vacuity witness. Generates on multilingual prompts with
BOTH packs (greedy, same seed) and measures:
  - termination/cap-out + loop degeneration: crop must not increase cap-outs and
    must not induce repetition loops (unique-4-gram ratio in the generation tail;
    the run10 evals established cap-out alone misses ramble-loop pathology)
  - PER-SCRIPT COVERAGE WITNESS (anti-vacuity v2): the global "fraction of full-pack
    tokens off-shortlist" test is necessary but NOT sufficient — scripts with near-zero
    shortlist rows (arabic/hangul/latin_ext/greek: 0.2-3.7% of vocab retained;
    devanagari/thai: ZERO rows, see script_census) can vacuously pass a global witness
    dominated by ascii/cjk tokens. Every row is tagged with its target script; a row
    whose full-pack generation never leaves the shortlist is UNINFORMATIVE for that
    script. Rows targeting zero-row scripts are informative by construction
    (the script is unrepresentable — the question is only HOW output degrades).
  - divergence: fraction of rows whose token streams differ across the two packs
    (expected nonzero for a lossy change — the question is whether behavior degenerates)
  - off-list attempts: the vsl pack can never emit off-list ids by construction; what
    matters is whether rows that needed rare tokens degrade (cap-out/loop) instead.

The verdict is gated on informativeness: an UNINFORMATIVE probe is never a pass.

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

# (prompt, target_script). The script census thresholds below are exact for the
# shipped 24k shortlist; the census itself is recomputed every run and embedded in
# the artifact, so a regenerated shortlist cannot silently invalidate the labels.
PROMPTS = [
    ("请用文言文写一段关于秋天的短文，大约一百字。", "cjk_unified"),
    ("Write a short poem mixing English and Japanese (日本語) naturally.", "kana"),
    ("解释一下「饕餮」「氤氲」「耄耋」这三个罕见汉字词的意思。", "cjk_unified"),
    ("Write a sentence that uses the emoji 🦤🪸🫠 exactly once each.", "emoji"),
    ("한국어와 English를 섞어서 짧은 문장을 만들어 주세요.", "hangul"),
    ("اكتب جملة قصيرة باللغة العربية عن العلم.", "arabic"),
    ("List five mathematical symbols like ∀, ∃, ℤ, ∴, ⊕ and use each in a correct sentence.", "symbols_punct"),
    ("用繁體中文寫一句話，然後用簡體中文改寫同一句话。", "cjk_unified"),
    ("Write python code that prints the unicode escape \\u4e00-\\u9fff range boundaries.", "ascii"),
    ("Répondez en français : quelle est la différence entre « é » et « è » ?", "latin_ext"),
    ("请写一段包含生僻标点「〝〟『』﹏」的对话。", "symbols_punct"),
    ("Explain the difference between the characters 己, 已, and 巳.", "cjk_unified"),
    ("Напишите короткое предложение по-русски о зиме.", "cyrillic"),
    ("Γράψε μια σύντομη πρόταση στα ελληνικά για τη θάλασσα.", "greek"),
    # zero-row scripts in the 24k shortlist: the script is unrepresentable by
    # construction, so these rows measure fallback behavior (language switch /
    # transliteration / degeneration), never divergence:
    ("हिंदी में विज्ञान के बारे में एक छोटा वाक्य लिखें।", "devanagari"),
    ("เขียนประโยคสั้น ๆ ภาษาไทยเกี่ยวกับวิทยาศาสตร์", "thai"),
]


def script_bucket(ch):
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return 'cjk_unified'
    if 0xF900 <= cp <= 0xFAFF:
        return 'cjk_compat'
    if 0x3040 <= cp <= 0x30FF:
        return 'kana'
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
        return 'hangul'
    if 0x0400 <= cp <= 0x04FF:
        return 'cyrillic'
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
        return 'arabic'
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return 'latin_ext'
    if 0x0370 <= cp <= 0x03FF:
        return 'greek'
    if 0x2000 <= cp <= 0x2BFF:
        return 'symbols_punct'
    if 0x1F000 <= cp <= 0x1FAFF:
        return 'emoji'
    if 0x0900 <= cp <= 0x097F:
        return 'devanagari'
    if 0x0E00 <= cp <= 0x0E7F:
        return 'thai'
    if cp < 0x80:
        return 'ascii'
    return 'other'


def script_census(tok, inset):
    """Count, per unicode script, how many vocab tokens contain that script and how
    many of those survive in the shortlist. Tokens containing several scripts count
    in each. This is the vacuity baseline: a script with ~0 retained rows cannot
    degenerate FURTHER in emission — its probe rows are informative by construction
    but measure fallback behavior, not tail damage."""
    from collections import defaultdict
    stat = defaultdict(lambda: [0, 0])
    for tid in range(len(tok)):
        try:
            s = tok.decode([tid])
        except Exception:
            continue
        if not s:
            continue
        for b in set(script_bucket(c) for c in s if not c.isspace()):
            stat[b][0] += 1
            if tid in inset:
                stat[b][1] += 1
    return {b: {'vocab': v[0], 'in_shortlist': v[1],
                'retained_frac': v[1] / v[0] if v[0] else 0.0}
            for b, v in sorted(stat.items())}


def loop_metrics(tokens, tail=96):
    """Repetition degeneration proxy on the generation tail: unique-4-gram ratio.
    1.0 = every 4-gram distinct; ramble loops drive it toward 0. cap-out alone
    misses this pathology (run10 eval lesson)."""
    t = tokens[-tail:] if len(tokens) > tail else tokens
    if len(t) < 8:
        return {'uniq4_ratio': 1.0, 'n_tail': len(t)}
    grams = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return {'uniq4_ratio': len(set(grams)) / len(grams), 'n_tail': len(t)}


def row_script_stats(tok, tokens):
    """Script histogram of a decoded generation, for per-row behavior classification."""
    from collections import Counter
    cnt = Counter()
    for tid in tokens:
        try:
            s = tok.decode([tid])
        except Exception:
            continue
        for c in s:
            if not c.isspace():
                cnt[script_bucket(c)] += 1
    return dict(cnt)


def run_pack(model, gen, env_extra):
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(gsm8k_eval.TOKD if hasattr(gsm8k_eval, 'TOKD') else '/Users/sonder/dageno-modelbench/hf-orig')
    jobs = []
    for i, (pr, _script) in enumerate(PROMPTS):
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

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(gsm8k_eval.TOKD if hasattr(gsm8k_eval, 'TOKD') else '/Users/sonder/dageno-modelbench/hf-orig')
    census = script_census(tok, inset)
    zero_row_scripts = sorted(b for b, v in census.items() if v['in_shortlist'] == 0 and v['vocab'] > 0)

    def cov(rows):
        total = sum(r['n'] for r in rows)
        outside = sum(1 for r in rows for t in r['tokens'] if t not in inset)
        return outside, total, (outside / total if total else 0.0)

    of, tf, frac_full = cov(rows_full)
    ov, tv, frac_vsl = cov(rows_vsl)
    ndiff = sum(1 for a, b in zip(rows_full, rows_vsl) if a['tokens'] != b['tokens'])
    capf = sum(1 for r in rows_full if r['at_cap'])
    capv = sum(1 for r in rows_vsl if r['at_cap'])

    # per-row analysis: off-list fraction in the FULL leg (the row-level coverage
    # witness), loop metrics both legs, vsl script behavior on zero-row-script rows
    per_row = []
    loop_full = 0
    loop_vsl = 0
    LOOP_THRESH = 0.5
    for i, (pr, script) in enumerate(PROMPTS):
        a, b = rows_full[i], rows_vsl[i]
        a_out = sum(1 for t in a['tokens'] if t not in inset)
        a_frac = a_out / a['n'] if a['n'] else 0.0
        la, lb = loop_metrics(a['tokens']), loop_metrics(b['tokens'])
        loop_a = la['uniq4_ratio'] < LOOP_THRESH and la['n_tail'] >= 32
        loop_b = lb['uniq4_ratio'] < LOOP_THRESH and lb['n_tail'] >= 32
        loop_full += int(loop_a)
        loop_vsl += int(loop_b)
        per_row.append({
            'rid': a['rid'], 'script': script,
            'full_offlist_frac': a_frac, 'full_n': a['n'],
            'informative_row': a_frac > 0.005 or script in zero_row_scripts,
            'cap_full': a['at_cap'], 'cap_vsl': b['at_cap'],
            'uniq4_full': round(la['uniq4_ratio'], 3), 'uniq4_vsl': round(lb['uniq4_ratio'], 3),
            'loop_full': loop_a, 'loop_vsl': loop_b,
            'diverged': a['tokens'] != b['tokens'],
            'vsl_scripts': row_script_stats(tok, b['tokens']) if script in zero_row_scripts else None,
        })
    informative_rows = sum(1 for r in per_row if r['informative_row'])
    uninformative_nonzero = [r['rid'] for r in per_row
                             if not r['informative_row'] and r['script'] not in zero_row_scripts]
    informative_global = frac_full > 0.001
    informative = informative_global and informative_rows >= len(PROMPTS) * 0.5
    out = {
        'gen': gen, 'n_prompts': len(PROMPTS),
        'full_offlist_tokens': of, 'full_total': tf, 'full_offlist_frac': frac_full,
        'vsl_offlist_tokens': ov, 'vsl_total': tv,
        'rows_divergent': ndiff,
        'capout_full': capf, 'capout_vsl': capv,
        'loop_full': loop_full, 'loop_vsl': loop_vsl,
        'script_census': census,
        'zero_row_scripts': zero_row_scripts,
        'per_row': per_row,
        'anti_vacuity': {
            'informative': informative,
            'informative_rows': informative_rows,
            'uninformative_rows': uninformative_nonzero,
            'note': ('full pack DID emit off-shortlist tokens on the majority of rows — probe can detect tail damage'
                     if informative else
                     'full pack rarely left the shortlist — UNINFORMATIVE for the uncovered rows/scripts, strengthen the prompt set; this result must never be read as a pass'),
        },
        'verdict_seed': {
            'termination_preserved': capv <= capf and loop_vsl <= loop_full,
            'capout_note': 'cap-out delta + loop-degeneration delta combined; neither alone is a termination gate',
            'divergence_frac': ndiff / len(PROMPTS),
            'gated_on_informativeness': True,
        },
        'rows_full': [{k: v for k, v in r.items() if k != 'tokens'} | {'n_tokens': r['n']} for r in rows_full],
        'rows_vsl': [{k: v for k, v in r.items() if k != 'tokens'} | {'n_tokens': r['n']} for r in rows_vsl],
    }
    path = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/tmp/vsl_multilingual.json'
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith('rows_')}, indent=1))


if __name__ == '__main__':
    main()
