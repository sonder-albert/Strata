#!/usr/bin/env python3
"""Clean dspark speed/acceptance A/B with INK_VERROW_DUMP forensics.

Rationale (wave26): queue11 speed A/B tail was corrupted by in-place script edit,
and base-pack 56.3% live acceptance is anomalously high. This rerun uses:
  - mixed traffic: natural chat prompts AND repetitive prompts (acceptance is
    traffic-dependent; repetitive content inflates acceptance for ANY draft)
  - INK_VERROW_DUMP per leg: per-verify-row top1/top2+margin JSONL
  - STRATA_INK_NO_AMAX=1 so verrow margins reflect true distributions
  - solo runs; DONE 9-field parsing per queue20-verified semantics

Outputs: <out> summary json + <out>.<tag>.verrow.jsonl raw dumps.
"""
import argparse, json, os, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'

NATURAL = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
]
REPETITIVE = [
    "Count from 1 to 100, one number per line.",
    "Repeat the word 'hello' fifty times, separated by commas.",
]
GEN_TOKENS = 256


def serve_run(model, ids_list, verrow_path):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['STRATA_INK_NO_AMAX'] = '1'
    env['INK_VERROW_DUMP'] = verrow_path
    err = open(verrow_path + '.stderr.log', 'w')
    p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, env=env)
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
    for ids, kind in ids_list:
        p.stdin.write('GEN %d %s\n' % (GEN_TOKENS, ','.join(map(str, ids))))
        p.stdin.flush()
        t0 = time.time()
        ntok = 0
        done = None
        while time.time() - t0 < 300:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith('T '):
                ntok += 1
            if line.startswith('DONE '):
                done = line.strip()
                break
        dt = time.time() - t0
        out.append(dict(kind=kind, ntok=ntok, seconds=dt, done=done))
    p.stdin.write('QUIT\n')
    p.stdin.flush()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()
    return out


def parse_done(raw):
    """DONE generated prompt_len prompt_ms dec_ms reason drafts_acc drafts_off reused (9 fields)."""
    if not raw:
        return {}
    parts = raw.split()
    if len(parts) >= 9:
        try:
            return dict(generated=int(parts[1]), drafts_acc=int(parts[6]),
                        drafts_off=int(parts[7]), reused=int(parts[8]),
                        dec_ms=float(parts[3]))
        except ValueError:
            return dict(raw_fields=len(parts))
    return dict(raw_fields=len(parts))


def verrow_stats(path):
    if not os.path.exists(path):
        return {'error': 'missing'}
    margins, rows = [], 0
    acc_pos, tot_pos = {}, {}
    for line in open(path):
        rows += 1
        try:
            r = json.loads(line)
        except Exception:
            continue
        # verrow schema (ink_serve.h): slot,row,pos,i,draft,tok,ok[,top1,top1v,top2,top2v]
        # margin = top1v - top2v in candidate-value space (not prob space; relative only)
        if r.get('top1v') is not None and r.get('top2v') is not None:
            margins.append(float(r['top1v']) - float(r['top2v']))
        # i = position within verify window (per-position acceptance curve)
        i, ok = r.get('i'), r.get('ok')
        if i is not None and ok is not None and i >= 0:
            tot_pos[i] = tot_pos.get(i, 0) + 1
            acc_pos[i] = acc_pos.get(i, 0) + (1 if ok else 0)
    margins.sort()
    st = {
        'rows': rows,
        'candval_margin_p10': margins[len(margins) // 10] if margins else None,
        'candval_margin_p50': margins[len(margins) // 2] if margins else None,
        'candval_margin_lt0.4_frac': sum(1 for m in margins if m < 0.4) / len(margins) if margins else None,
    }
    if tot_pos:
        st['per_position_acceptance'] = {
            str(p): round(acc_pos.get(p, 0) / tot_pos[p], 3) for p in sorted(tot_pos)}
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='base pack')
    ap.add_argument('--b', required=True, help='distill pack')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    ids_list = []
    pairs = [(p, 'natural') for p in NATURAL] + [(p, 'repetitive') for p in REPETITIVE]
    for pr, kind in pairs:
        ids = tok.apply_chat_template([{'role': 'user', 'content': pr}], add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = ids['input_ids']
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids_list.append((ids, kind))

    res = {}
    for tag, model in (('base', args.a), ('distill', args.b)):
        vp = '%s.%s.verrow.jsonl' % (args.out, tag)
        if os.path.exists(vp):
            os.rename(vp, vp + '.prev')
        print('--- serving %s: %s' % (tag, os.path.basename(model)), flush=True)
        rows = serve_run(model, ids_list, vp)
        for r in rows:
            r['parsed'] = parse_done(r.get('done'))
        tot_tok = sum(r['ntok'] for r in rows)
        tot_sec = sum(r['seconds'] for r in rows)
        acc = sum(r['parsed'].get('drafts_acc', 0) for r in rows)
        off = sum(r['parsed'].get('drafts_off', 0) for r in rows)
        res[tag] = dict(
            model=model, rows=rows, tokens=tot_tok, seconds=tot_sec,
            tok_per_s=tot_tok / tot_sec if tot_sec else 0,
            drafts_acc=acc, drafts_off=off,
            acceptance=acc / (acc + off) if (acc + off) else None,
            verrow=verrow_stats(vp),
        )
        for kind in ('natural', 'repetitive'):
            krows = [r for r in rows if r['kind'] == kind]
            ka = sum(r['parsed'].get('drafts_acc', 0) for r in krows)
            ko = sum(r['parsed'].get('drafts_off', 0) for r in krows)
            res[tag]['acceptance_' + kind] = ka / (ka + ko) if (ka + ko) else None
        print('%s: %d tok in %.1fs = %.2f tok/s, acceptance=%s' % (
            tag, tot_tok, tot_sec, res[tag]['tok_per_s'], res[tag]['acceptance']), flush=True)

    res['verdict_inputs'] = {
        'speedup_distill_vs_base': (res['base']['tok_per_s'] and
                                    res['distill']['tok_per_s'] / res['base']['tok_per_s']),
        'acceptance_delta': (res['distill']['acceptance'] or 0) - (res['base']['acceptance'] or 0),
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
