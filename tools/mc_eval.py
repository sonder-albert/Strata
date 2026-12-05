"""Multiple-choice generative eval (MMLU / ARC-C) through strata-inkling --serve.

Tier-2 bench item (bench-coverage-plan): knowledge breadth + commonsense,
generative letter-parse scoring — harsher than loglikelihood scoring but
consistent across our packs and checkpoints, which is what regression gates need.

Usage:
  mc_eval.py --bench mmlu [--n 1500] [--parallel 4] [--out /tmp/mmlu.json]
  mc_eval.py --bench arc-c [--n 0=all] [--shots 0]

Prompt format follows the repo convention (raw text, no chat template) so
scores are comparable with gsm8k/humaneval harness numbers. --shots N prepends
N in-context examples drawn from the dev split when available (mmlu only).
"""
import argparse, json, os, random, re, subprocess, sys, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('MC_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
DATA = '/Users/sonder/dageno-modelbench/bench-data'

LETTERS = ['A', 'B', 'C', 'D']

def fmt_q(q, choices):
    lines = [q.strip(), '']
    for i, c in enumerate(choices[:4]):
        lines.append('%s. %s' % (LETTERS[i], str(c).strip()))
    lines.append('')
    return '\n'.join(lines)

def load_mmlu(n, seed):
    import pandas as pd
    df = pd.read_parquet(os.path.join(DATA, 'mmlu_test.parquet'))
    rows = []
    for _, r in df.iterrows():
        rows.append({
            'q': r['question'], 'choices': list(r['choices']),
            'answer': LETTERS[int(r['answer'])], 'subject': r['subject'],
        })
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows

def load_arc(n, seed):
    import pandas as pd
    df = pd.read_parquet(os.path.join(DATA, 'arc_c_test.parquet'))
    rows = []
    for _, r in df.iterrows():
        ch = r['choices']
        # normalize labels: some arc items use 1/2/3/4 instead of A/B/C/D
        labels = [str(x) for x in ch['label']]
        texts = list(ch['text'])
        key = str(r['answerKey'])
        if key in labels:
            idx = labels.index(key)
        else:
            continue
        rows.append({'q': r['question'], 'choices': texts,
                     'answer': LETTERS[idx] if idx < 4 else key, 'subject': 'arc-c'})
        # fix: answer letter must be position-based after normalization
        rows[-1]['answer'] = LETTERS[idx]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows

PROMPT_TMPL = (
    "The following is a multiple choice question. "
    "Answer with only the letter of the correct option.\n\n"
    "{qbody}Answer:"
)

def parse_letter(text):
    # canonical: last standalone A-D letter in the tail after the final
    # 'answer' keyword (nokeep protocol); fall back to legacy strict-head parse
    tail = text[-200:]
    m = re.search(r'answer[^A-D]{0,30}\b([A-D])\b', tail, re.I)
    if m:
        return m.group(1)
    m2 = re.findall(r'\b([A-D])\b', tail)
    if m2:
        return m2[-1]
    m = re.match(r'\s*\(?([A-D])\b', text)
    if m:
        return m.group(1)
    m = re.search(r'\b([A-D])\b', text[:24])
    return m.group(1) if m else None

def serve_batch(jobs, parallel, gen):
    """jobs: list of (rid, ids). Returns ({rid: tokens}, elapsed)"""
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'off',
           '--parallel', str(parallel), '--max-context', '4096']
    extra = os.environ.get('MC_EXTRA_FLAGS', '')
    if extra:
        cli += extra.split()
    p = gpu_lock.popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open('/tmp/inkengine_mc.stderr', 'w'), text=True, env=env)
    t0 = time.time(); ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            print('NO-READY'); sys.exit(1)
        if line.startswith('READY '):
            ready = True; break
    outs, active, pending = {}, set(), list(jobs)
    done_ct = 0
    def submit(j):
        rid, ids = j
        p.stdin.write('GENERATE %s %d temperature=0 seed=1 %s\n' % (rid, gen, ','.join(map(str, ids))))
        p.stdin.flush()
    while pending and len(active) < parallel:
        j = pending.pop(0); submit(j); active.add(j[0])
    tstart = time.time()
    while done_ct < len(jobs) and time.time() - tstart < 14400:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if not parts: continue
        if parts[0] == 'T' and len(parts) >= 3:
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == 'DONE' and len(parts) >= 2:
            done_ct += 1
            active.discard(parts[1])
            while pending and len(active) < parallel:
                j = pending.pop(0); submit(j); active.add(j[0])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        try: p.kill()
        except Exception: pass
    return outs, time.time() - tstart

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True, choices=['mmlu', 'arc-c'])
    ap.add_argument('--n', type=int, default=1500, help='0 = full set')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--shots', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template with this effort level '
                         '(canonical community-comparable protocol, e.g. --chat 0.9); 0 = raw legacy format')
    ap.add_argument('--reasoning', action='store_true',
                    help='canonical think-then-answer prompt form with reasoning-sized '
                         'generation budget (gen default becomes 768); pairs with --chat')
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

    gen = args.gen
    if args.reasoning and gen == 8:
        gen = 768

    rows = load_mmlu(args.n, args.seed) if args.bench == 'mmlu' else load_arc(args.n, args.seed)
    print('%s: %d questions' % (args.bench, len(rows)))

    jobs = []
    for i, r in enumerate(rows):
        body = fmt_q(r['q'], r['choices'])
        if args.reasoning:
            qtext = ("The following is a multiple choice question about %s.\n\n%s"
                     "Think it through, then end your reply with a final line of exactly "
                     "the form \"Answer: X\"" % (r['subject'].replace('_', ' '), body))
        else:
            qtext = PROMPT_TMPL.format(qbody=body)
        if chat_render is not None:
            ids = tok.encode(chat_render(qtext))
        else:
            ids = tok.encode(qtext)
        jobs.append(('mc%d' % i, ids))

    outs, elapsed = serve_batch(jobs, args.parallel, gen)

    correct = noparse = cap_hit = 0
    per_subject = {}
    details = []
    for i, r in enumerate(rows):
        toks = outs.get('mc%d' % i, [])
        text = tok.decode(toks)
        pred = parse_letter(text)
        ok = (pred == r['answer'])
        correct += 1 if ok else 0
        noparse += 1 if pred is None else 0
        cap_hit += 1 if len(toks) >= gen else 0
        st = per_subject.setdefault(r['subject'], [0, 0])
        st[0] += 1 if ok else 0
        st[1] += 1
        details.append({'i': i, 'subject': r['subject'], 'answer': r['answer'],
                        'pred': pred, 'ok': ok, 'raw': text[:40],
                        # gen_tokens: full generation length for think-length
                        # distribution analysis (q44 pre-registration requires
                        # the median-token comparison across checkpoints; raw/tail
                        # truncations make it impossible without this field).
                        'gen_tokens': len(toks),
                        'tail': text[-300:] if pred is None else ''})

    total = len(rows)
    acc = correct / max(1, total)
    print('%s accuracy: %.4f (%d/%d) noparse=%d cap_hit=%d/%d elapsed=%.0fs' % (
        args.bench, acc, correct, total, noparse, cap_hit, total, elapsed))
    out = args.out or ('/tmp/mc_%s.json' % args.bench)
    # atomic write: a crashed/interrupted leg must never leave a partial or
    # stale-looking JSON at the canonical path (2026-12-02 stale-output trap:
    # a dead leg's 09:13 leftover was almost read as the running leg's verdict).
    tmp = out + '.tmp.%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump({'bench': args.bench, 'n': total, 'acc': acc, 'correct': correct,
                   'noparse': noparse, 'cap_hit': cap_hit, 'termination_rate': 1 - cap_hit / max(1, total),
                   'elapsed': elapsed, 'model': MODEL,
                   'shots': args.shots, 'seed': args.seed,
                   'per_subject': {k: {'acc': v[0] / v[1], 'n': v[1]} for k, v in sorted(per_subject.items())},
                   'details': details[:200]}, f, indent=1)
    os.replace(tmp, out)
    print('written:', out)

if __name__ == '__main__':
    main()
