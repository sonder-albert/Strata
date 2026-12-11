"""GPQA Diamond eval (multiple-choice, boxed-letter) through strata-inkling --serve.

GPQA Diamond is the graduate-level science MC bench (198 questions: biology/chemistry/physics,
written so that non-experts fail even with web access). The upstream HF repo
`Idavidrein/gpqa` is gated (gated: auto), so the harness reads the community mirror
`hendrydong/gpqa_diamond_mc` — the multiple-choice formatting of the same 198 diamond rows,
choices pre-shuffled, gold letter in the solution field (verified answer distribution
A40/B52/C54/D52, i.e. properly randomized).

Data setup (hf-mirror, 74 KiB):
  mkdir -p ~/dageno-modelbench/bench-data/gpqa && cd ~/dageno-modelbench/bench-data/gpqa
  curl -L -o gpqa_diamond_mc.parquet \
    "https://hf-mirror.com/datasets/hendrydong/gpqa_diamond_mc/resolve/main/data/test-00000-of-00001.parquet"

Scoring: strict boxed-letter extraction — last \\boxed{A..D}; fallbacks in order:
`answer is X` / `answer: X` keyword form, then last standalone A-D in the final 200 chars.
Unparseable output counts as wrong (never as correct); rows the server did not finish
inside --timecap are not_run and enter neither numerator nor denominator (coverage reported).

Run (defaults are the full diamond set; ~30 tok/s decode, parallel 4 prior, gen 2048,
CoT-heavy answers ~400-1500 tok => roughly 2.5-6 h for all 198):
  PY=/opt/anaconda3/envs/pytorch_venv/bin/python
  $PY gpqa_eval.py --n 198 --parallel 4 --gen 2048 --temp 0.0 \
      --out /tmp/gpqa_sq10.json --timecap 21600
  # quick smoke slice:
  $PY gpqa_eval.py --n 16 --parallel 4 --gen 2048 --timecap 3600 --out /tmp/gpqa_smoke.json
  # offline harness check (no GPU, no engine):
  $PY gpqa_eval.py --selftest

Usage: gpqa_eval.py [--n N] [--parallel P] [--gen G] [--temp T] [--seed S]
                    [--env K=V ...] [--out FILE] [--selftest]
"""
import os, sys, json, re, time, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = os.environ.get('GPQA_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = os.environ.get('GPQA_DATA', '/Users/sonder/dageno-modelbench/bench-data/gpqa/gpqa_diamond_mc.parquet')

# math500/aime convention: build with .replace or plain concatenation, never .format —
# the instruction contains a literal \boxed{answer} example whose braces would be eaten.
INSTR = ("Answer the following multiple choice question. Think step by step, then end your "
         "solution with the final answer in a LaTeX boxed expression with the letter of the "
         "correct option, like this: \\\\boxed{answer}.\n\n")


def gold_letter(solution_field):
    m = re.search(r'\\boxed\{\s*\(?([A-D])\)?\s*\}', solution_field)
    return m.group(1) if m else None


def parse_letter(text):
    """Strict boxed-first extraction. Returns the predicted letter or None (noparse).
    Order: (1) last \\boxed{A-D}; (2) 'answer is/= X' or bare 'Answer: X' keyword form;
    (3) last standalone A-D in the final 200 chars. Mid-text letters are never evidence."""
    from math500_eval import boxed_spans
    for b in reversed(boxed_spans(text)):
        m = re.match(r'^\s*\(?([A-D])\)?\s*\.?\s*$', b)
        if m:
            return m.group(1)
    # keyword form: scan the 80 chars after the LAST 'answer' occurrence for a
    # standalone capital. The letter class must stay case-sensitive — a caseless
    # [A-D] matches the 'b' of "boxed" when the keyword regex backtracks, and
    # \b is letter-context-blind (the 'B' of "Boxed" has word boundaries).
    tail = text[-400:]
    hits = list(re.finditer(r'answer', tail, re.I))
    if hits:
        seg = tail[hits[-1].end():][:80]
        mm = re.search(r'(?<![A-Za-z])([A-D])(?![A-Za-z])', seg)
        if mm:
            return mm.group(1)
    m = re.findall(r'(?<![A-Za-z])([A-D])(?![A-Za-z])', text[-200:])
    return m[-1] if m else None


def load_rows(path):
    import pandas as pd
    df = pd.read_parquet(path)
    rows = []
    skipped = 0
    for _, r in df.iterrows():
        g = gold_letter(str(r['solution']))
        prob = str(r['problem'])
        # sanity: problem must embed all four options and the boxed-letter instruction
        if g is None or not all('(%s)' % L in prob for L in 'ABCD'):
            skipped += 1
            continue
        rows.append({'problem': prob, 'gold': g, 'domain': str(r.get('domain', '?'))})
    return rows, skipped


def selftest():
    """Offline harness check: data load, prompt construction, answer extraction, scoring.
    Uses hard-coded fake model outputs — no engine, no GPU."""
    failures = []

    # 1. data load and integrity
    rows, skipped = load_rows(DATA)
    if len(rows) != 198:
        failures.append('row count %d != 198 (skipped %d)' % (len(rows), skipped))
    dist = {}
    for r in rows:
        dist[r['gold']] = dist.get(r['gold'], 0) + 1
    if sorted(dist) != ['A', 'B', 'C', 'D'] or min(dist.values()) < 20:
        failures.append('answer distribution suspicious: %s' % dist)
    print('selftest data: %d rows, answer dist %s, skipped %d' % (len(rows), dist, skipped))

    # 2. prompt construction: the instruction's literal braces must survive verbatim
    body = INSTR + rows[0]['problem']
    if '\\\\boxed{answer}' not in INSTR:
        failures.append('instruction lost its \\boxed{answer} literal (format-string regression)')
    if '(A)' not in body or '\\boxed{A}' not in body:
        failures.append('prompt body missing options or embedded boxed-letter instruction')
    print('selftest prompt: instruction literal intact, problem embedded (%d chars)' % len(body))

    # 3. extraction on hard-coded fake model outputs
    cases = [
        ('Reasoning... The answer is \\boxed{B}.', 'B'),
        ('blah blah \\boxed{A} and then trailing words', 'A'),
        ('\\boxed{(C)}', 'C'),
        ('So the answer is D, no doubt about that.', 'D'),
        ('Answer: C', 'C'),
        ('I think B. Final answer: A', 'A'),
        ('no letter here at all', None),
        ('\\boxed{42}', None),               # numeric boxed content: not a letter
        ('\\boxed{B}\\boxed{D}', 'D'),       # last boxed wins
        ('the answer is \\boxed{E}', None),  # outside A-D: never evidence
    ]
    bad = 0
    for text, want in cases:
        got = parse_letter(text)
        if got != want:
            bad += 1
            failures.append('parse_letter(%r) = %r, want %r' % (text[:40], got, want))
    print('selftest parse: %d/%d extraction cases correct' % (len(cases) - bad, len(cases)))

    # 4. scoring discrimination on fake finished rows (coverage semantics check)
    gold = 'B'
    fake = {'correct': parse_letter('The answer is \\boxed{B}.'),
            'wrong': parse_letter('The answer is \\boxed{C}.'),
            'noparse': parse_letter('hmm, hard question')}
    if not (fake['correct'] == gold and fake['wrong'] != gold and fake['noparse'] is None):
        failures.append('scoring path broken: %s' % fake)
    print('selftest scoring: correct/wrong/noparse discrimination ok')

    if failures:
        print('SELFTEST FAIL')
        for f in failures:
            print('  -', f)
        sys.exit(1)
    print('SELFTEST PASS')
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=198)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=2048)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template with this effort (community protocol)')
    ap.add_argument('--timecap', type=int, default=3600,
                    help='wall-clock batch budget in seconds; rows not finished inside the cap '
                         'are excluded from accuracy as not_run (coverage reported separately)')
    ap.add_argument('--selftest', action='store_true',
                    help='offline harness check (data load, prompts, extraction, scoring); no GPU')
    args = ap.parse_args()

    if args.selftest:
        selftest()

    from gsm8k_eval import serve_batch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows, skipped = load_rows(DATA)
    rows = rows[:args.n]
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
    jobs, meta = [], {}
    for i, r in enumerate(rows):
        body = INSTR + r['problem']
        ids = tok.encode(chat_render(body) if chat_render else body)
        if len(ids) > 2048:
            continue
        rid = 'q%d' % i
        jobs.append((rid, ids))
        meta[rid] = r
    print(f'gpqa eval: {len(jobs)} questions (skipped {skipped} malformed), parallel={args.parallel} gen={args.gen}')
    t0 = time.time()
    env_extra = {}
    for kv_pair in args.env:
        k, _, v = kv_pair.partition('=')
        if k:
            env_extra[k] = v
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed) if args.temp > 0 else ''
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk, model=MODEL,
                                 timecap=args.timecap)
    dt = time.time() - t0
    correct = total = ntok = noparse = 0
    total_jobs = len(meta)
    by_domain = {}
    detail = []
    for rid, m in meta.items():
        toks = outs.get(rid, [])
        ran = rid in outs.done
        ntok += len(toks)
        text = tok.decode(toks)
        pred = parse_letter(text)
        ok = False
        if ran:
            # only finished rows carry evidence — a timed-out or never-started row
            # is not_run and enters neither the accuracy denominator nor by_domain.
            total += 1
            ok = (pred == m['gold'])
            correct += ok
            noparse += 1 if pred is None else 0
            dm = m['domain']
            a, b = by_domain.get(dm, (0, 0))
            by_domain[dm] = (a + ok, b + 1)
        detail.append({'rid': rid, 'status': 'finished' if ran else 'not_run',
                       'domain': m['domain'], 'ok': ok, 'pred': pred, 'gold': m['gold'],
                       'ntok': len(toks)})
    acc = correct / max(1, total)
    coverage = total / max(1, total_jobs)
    cov_note = f' coverage={total}/{total_jobs}={coverage:.3f}' if total < total_jobs else ''
    print(f'RESULT n={total} correct={correct} acc={acc:.4f} noparse={noparse}{cov_note} '
          f'time={dt:.0f}s tok_total={ntok} tok/s={ntok/max(1,dt):.1f}')
    for dm in sorted(by_domain):
        a, b = by_domain[dm]
        print(f'  {dm}: {a}/{b} = {a/max(1,b):.3f}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'bench': 'gpqa_diamond', 'n': total, 'total_jobs': total_jobs,
                       'coverage': coverage, 'correct': correct, 'acc': acc, 'noparse': noparse,
                       'time_s': dt, 'tok_per_s': ntok / max(1, dt),
                       'by_domain': {k: {'correct': v[0], 'n': v[1]} for k, v in by_domain.items()},
                       'env': env_extra, 'stderr_tail': err_tail,
                       'data_source': 'hendrydong/gpqa_diamond_mc (mirror of gated Idavidrein/gpqa diamond subset)',
                       'protocol': {'gen': args.gen, 'temp': args.temp, 'seed': args.seed,
                                    'parallel': args.parallel, 'timecap': args.timecap,
                                    'chat_effort': args.chat},
                       'detail': detail}, f)


if __name__ == '__main__':
    main()
