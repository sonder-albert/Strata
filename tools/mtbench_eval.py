"""MT-Bench (80x2-turn) sampling-quality eval through strata-inkling --serve.

Why this exists: greedy byte-identity between spec-on/spec-off proves nothing
about distributional fidelity at temperature>0. MT-Bench gives a standard,
two-turn, free-form generation workload whose *distribution features* (length,
repetition, n-gram diversity) expose sampled-draft drift without any judge API.

Data: bench-data/mtbench_question.jsonl — the canonical 80 questions from
lm-sys/FastChat fastchat/llm_judge/data/mt_bench/question.jsonl (vendored
2026-12-07, identical copy). Two-turn dialogue rendered through the Inkling
chat template with reasoning history preserved, matching the other harnesses.

Modes (default: export):
  --mode export      generate answers and write FastChat-standard answer jsonl
                     (question_id/answer_id/model_id/choices/tstamp) that any
                     external judge pipeline (fastchat gen_judgment.py, your own
                     judge model, arena scripts) can score. No API cost here.
  --mode self-judge  additionally run Inkling itself as the FastChat single-v1
                     judge (reference answers for math/reasoning/coding qids
                     101-130 from vendored gpt-4 references). BIASED: a model
                     rating its own answers is a coarse filter only; the output
                     carries biased_judge_warning and must not be cited as an
                     MT-Bench score.

Judge-consensus note (checked 2026-12): the community has no accepted free
judge — FastChat still defaults to GPT-4, and Arena-Hard pipelines assume a
strong proprietary judge; open-weight judges are used ad hoc without consensus.
We therefore export the standard format and let the user pick the judge instead
of baking in a silent-quality substitute. GPT-4 reference answers are vendored
purely so the self-judge math grading template has its reference block.

Sampling sensitivity design: --temp/--seed are per-run fixed (same input, same
seed across arms => matched comparison). Engine arm is chosen at launch:
  arm spec-off      : default --draft off
  arm greedy-draft  : --draft on   (legacy chain draft)
  arm sampled-draft : --draft on plus --extra-flags for the dflash2/sampled
                      verify path being tested (flags are passed through raw)
Run the harness once per arm with distinct --tag/--out, then:
  python3 mtbench_eval.py --compare out_off.json out_greedy.json out_sampled.json
prints per-arm proxy-metric deltas (token count, distinct-1/2, rep4, self-BLEU).
At temp>0 these are the drift signals; at temp 0 all arms should be identical.

Usage:
  python3 mtbench_eval.py --selftest                      # offline, no GPU
  python3 mtbench_eval.py --tag specoff  --draft off --temp 0.7 --seed 42 \
      --chat 0.9 --out /tmp/mtb_off.json
  python3 mtbench_eval.py --tag greedy   --draft on  --temp 0.7 --seed 42 \
      --chat 0.9 --out /tmp/mtb_greedy.json
  python3 mtbench_eval.py --tag sampled  --draft on  --temp 0.7 --seed 42 \
      --chat 0.9 --extra-flags '<sampled-verify flags>' --out /tmp/mtb_smp.json
  python3 mtbench_eval.py --compare /tmp/mtb_off.json /tmp/mtb_greedy.json /tmp/mtb_smp.json
  # offline afterwards, no GPU needed:
  python3 mtbench_eval.py --analyze /tmp/mtb_off.json     # print metrics
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('MTB_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
DATA = '/Users/sonder/dageno-modelbench/bench-data'
QFILE = os.path.join(DATA, 'mtbench_question.jsonl')
JFILE = os.path.join(DATA, 'mtbench_judge_prompts.jsonl')
RFILE = os.path.join(DATA, 'mtbench_reference_gpt4.jsonl')
REF_QIDS = set(range(101, 131))  # reasoning/math/coding qids carry gpt-4 reference answers
BIASED_JUDGE_WARNING = ('BIASED-JUDGE: scores are Inkling judging its own answers; '
                        'expect inflation, use as coarse regression filter only, '
                        'never cite as an MT-Bench score')

# ---------------------------------------------------------------- questions

def load_questions(path=QFILE):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    assert all(len(r['turns']) == 2 for r in rows), 'mtbench is defined as two-turn'
    return rows

def load_judge_templates(path=JFILE):
    return {r['name']: r for r in map(json.loads, open(path))}

def load_references(path=RFILE):
    out = {}
    for r in map(json.loads, open(path)):
        out[r['question_id']] = r['choices'][0]['turns']
    return out

# ------------------------------------------------------- generation plumbing

def serve_batch(jobs, parallel, gen, draft, extra_flags, temp, seed,
                progress_path=None, stderr_path='/tmp/inkengine_mtbench.stderr',
                max_context=8192):
    """jobs: list of (rid, ids, chain) where chain(tokens) may return follow-up
    jobs appended to the run (mtbench turn-2 depends on turn-1 output).
    IMPORTANT: submits GENERATE <rid> lines — never plain GEN (solo slot-0
    vacuous trap). Returns ({rid: tokens}, elapsed)."""
    import subprocess
    import gpu_lock
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    cli = [EXE, '--serve', '--native', MODEL, '--draft', draft,
           '--parallel', str(parallel), '--max-context', str(max_context)]
    if extra_flags:
        cli += extra_flags.split()
    p = gpu_lock.popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open(stderr_path, 'w'), text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            print('NO-READY'); sys.exit(1)
        if line.startswith('READY '):
            break
    outs, active, pending = {}, set(), list(jobs)
    by_rid = {j[0]: j for j in jobs}
    done_ct = 0
    total = [len(jobs)]  # grows as chained turn-2 jobs are appended

    def submit(j):
        rid, ids = j[0], j[1]
        p.stdin.write('GENERATE %s %d temperature=%g seed=%d %s\n'
                      % (rid, gen, temp, seed, ','.join(map(str, ids))))
        p.stdin.flush()

    while pending and len(active) < parallel:
        j = pending.pop(0); submit(j); active.add(j[0])
    tstart = time.time()
    while done_ct < total[0] and time.time() - tstart < 21600:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if not parts: continue
        if parts[0] == 'T' and len(parts) >= 3:
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == 'DONE' and len(parts) >= 2:
            done_ct += 1
            rid = parts[1]
            active.discard(rid)
            if progress_path:
                rec = {'rid': rid, 'tokens': outs.get(rid, []), 'done_at': time.time()}
                with open(progress_path, 'a') as pf:
                    pf.write(json.dumps(rec, separators=(',', ':')) + '\n')
            job = by_rid.get(rid)
            if job and len(job) > 2 and job[2]:
                for nj in job[2](outs.get(rid, [])) or []:
                    jobs.append(nj)
                    by_rid[nj[0]] = nj
                    total[0] += 1
                    pending.append(nj)
            while pending and len(active) < parallel:
                j = pending.pop(0); submit(j); active.add(j[0])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        try: p.kill()
        except Exception: pass
    return outs, time.time() - tstart

# ----------------------------------------------------------- answer handling

SPECIAL_CUT = ['<|end_message|>', '<|content_model_end_sampling|>',
               '<|message_user|>', '<|message_model|>', '<|message_system|>']

def split_answer(text):
    """Split decoded generation into (reasoning, answer) at <|content_text|>.
    Strips special-token tails. Empty-input safe."""
    reasoning, answer = '', text
    if '<|content_text|>' in text:
        reasoning, answer = text.split('<|content_text|>', 1)
    for cut in SPECIAL_CUT:
        if cut in answer:
            answer = answer.split(cut)[0]
    if '<|content_thinking|>' in reasoning:
        reasoning = reasoning.split('<|content_thinking|>', 1)[1]
    for cut in SPECIAL_CUT:
        if cut in reasoning:
            reasoning = reasoning.split(cut)[0]
    return reasoning.strip(), answer.strip()

def build_turn1_prompt(q1, effort):
    import inkling_template
    return (inkling_template.render([{'role': 'user', 'content': q1}], effort)
            + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

def build_turn2_prompt(q1, reasoning, answer1, q2, effort):
    import inkling_template
    msgs = [{'role': 'user', 'content': q1},
            {'role': 'assistant', 'content': answer1, 'reasoning_content': reasoning},
            {'role': 'user', 'content': q2}]
    return (inkling_template.render(msgs, effort)
            + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

# ------------------------------------------------------------- proxy metrics

def word_tokens(text):
    # word chunks for latin; CJK chars counted individually so repetition
    # metrics stay meaningful for Chinese answers
    return re.findall(r"[A-Za-z0-9']+|[一-鿿]|[^\sA-Za-z0-9一-鿿]", text.lower())

def distinct_n(tokens, n):
    if len(tokens) < n:
        return 1.0 if tokens else 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)

def rep_rate(tokens, n=4):
    """Fraction of n-grams repeating an already-seen n-gram (standard rep-n
    sampling-degeneration proxy)."""
    if len(tokens) < n + 1:
        return 0.0
    seen, rep, total = set(), 0, 0
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i:i + n])
        total += 1
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / total

def self_bleu(texts, n=4):
    """Mean smoothed BLEU of each text against all others. High self-BLEU
    across 80 diverse prompts = mode collapse toward generic text. None for
    <2 usable texts."""
    import math
    usable = [t for t in texts if word_tokens(t)]
    if len(usable) < 2:
        return None
    def grams(toks, k):
        return [tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)]
    scores = []
    for i, t in enumerate(usable):
        cand = word_tokens(t)
        refs = [word_tokens(usable[j]) for j in range(len(usable)) if j != i]
        refs = [r for r in refs if r]
        if not refs:
            continue
        logp, used = 0.0, 0
        for k in range(1, n + 1):
            cg = grams(cand, k)
            if not cg:
                continue
            used += 1
            hit = 0
            for g in cg:
                if any(g in grams(r, k) or (k == 1 and g[0] in r) for r in refs):
                    hit += 1
            prec = (hit + 1) / (len(cg) + 1)  # add-one smoothing
            logp += math.log(prec)
        if not used:
            continue
        geo = math.exp(logp / used)
        rlens = [len(r) for r in refs]
        closest = min(rlens, key=lambda x: (abs(x - len(cand)), x))
        bp = math.exp(1 - closest / max(1, len(cand))) if len(cand) < closest else 1.0
        scores.append(bp * geo)
    return sum(scores) / len(scores) if scores else None

def metrics_for_answers(turn_texts):
    toks = [word_tokens(t) for t in turn_texts]
    nonempty = [t for t in toks if t]
    per_len = [len(t) for t in toks]
    return {
        'n_texts': len(turn_texts),
        'tok_total': sum(per_len),
        'tok_mean': sum(per_len) / max(1, len(per_len)),
        'tok_min': min(per_len) if per_len else 0,
        'tok_max': max(per_len) if per_len else 0,
        'empty_count': len(turn_texts) - len(nonempty),
        'distinct1': sum(distinct_n(t, 1) for t in nonempty) / max(1, len(nonempty)),
        'distinct2': sum(distinct_n(t, 2) for t in nonempty) / max(1, len(nonempty)),
        'rep4': sum(rep_rate(t) for t in nonempty) / max(1, len(nonempty)),
        'self_bleu': self_bleu(turn_texts),
    }

# ------------------------------------------------------------ judging (biased)

def build_judge_prompt(q, answers, refs, templates):
    """FastChat single-(math-)v1-multi-turn grading template."""
    if q['question_id'] in REF_QIDS:
        tmpl = templates['single-math-v1-multi-turn']
        ref = refs.get(q['question_id'], ['', ''])
        return tmpl['prompt_template'].format(
            question_1=q['turns'][0], question_2=q['turns'][1],
            answer_1=answers[0], answer_2=answers[1],
            ref_answer_1=ref[0], ref_answer_2=ref[1])
    tmpl = templates['single-v1-multi-turn']
    return tmpl['prompt_template'].format(
        question_1=q['turns'][0], question_2=q['turns'][1],
        answer_1=answers[0], answer_2=answers[1])

def parse_judge_score(text):
    m = re.findall(r'\[\[(\d+(?:\.\d+)?)\]\]', text)
    if m:
        return float(m[-1])
    m = re.findall(r'(?:rating|score)[: ]+(\d+(?:\.\d+)?)', text, re.I)
    return float(m[-1]) if m else None

# ------------------------------------------------------------------- output

def write_export(path, rows, answers_by_qid, model_id):
    with open(path, 'w') as f:
        for q in rows:
            rec = {'question_id': q['question_id'], 'answer_id': 'a%d' % q['question_id'],
                   'model_id': model_id,
                   'choices': [{'index': 0, 'turns': list(answers_by_qid[q['question_id']])}],
                   'tstamp': time.time()}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

def validate_export_format(path):
    """Offline check that a file is valid FastChat MT-Bench answer jsonl."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    keys = {'question_id', 'answer_id', 'model_id', 'choices', 'tstamp'}
    for r in rows:
        assert keys <= set(r), 'missing keys in export row'
        assert isinstance(r['choices'], list) and len(r['choices']) == 1
        turns = r['choices'][0]['turns']
        assert len(turns) == 2, 'mtbench export must carry both turns'
        assert all(isinstance(t, str) for t in turns)
    return len(rows)

# ------------------------------------------------------------------ pipeline

def collect_metrics_and_write(rows, outs, tok, elapsed, args, extra=None):
    answers_by_qid = {}
    detail = []
    turn_texts = []
    for q in rows:
        i = q['question_id']
        _, a1 = split_answer(tok.decode(outs.get('mt%da' % i, [])))
        _, a2 = split_answer(tok.decode(outs.get('mt%db' % i, [])))
        answers_by_qid[i] = (a1, a2)
        turn_texts.extend([a1, a2])
        detail.append({'qid': i, 'category': q['category'],
                       'len1': len(word_tokens(a1)), 'len2': len(word_tokens(a2)),
                       'rep4_1': rep_rate(word_tokens(a1)), 'rep4_2': rep_rate(word_tokens(a2))})
    metrics = metrics_for_answers(turn_texts)
    out = {'bench': 'mtbench', 'mode': args.mode, 'model': MODEL,
           'model_id': args.tag, 'draft': args.draft, 'temp': args.temp,
           'seed': args.seed, 'gen': args.gen, 'chat_effort': args.chat,
           'extra_flags': args.extra_flags, 'n_questions': len(rows),
           'completed_pairs': sum(1 for q in rows if 'mt%db' % q['question_id'] in outs),
           'metrics': metrics, 'elapsed': elapsed,
           'answers_file': args.out + '.answers.jsonl', 'details': detail}
    if extra:
        out.update(extra)
    write_export(out['answers_file'], rows, answers_by_qid, args.tag)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('metrics: tok_mean=%.1f distinct2=%.3f rep4=%.3f self_bleu=%s empty=%d'
          % (metrics['tok_mean'], metrics['distinct2'], metrics['rep4'],
             ('%.3f' % metrics['self_bleu']) if metrics['self_bleu'] is not None else 'n/a',
             metrics['empty_count']))
    print('written:', args.out, '+', out['answers_file'])
    return out

def run_generation(rows, args, tok):
    jobs = []
    for q in rows:
        i = q['question_id']
        ids1 = tok.encode(build_turn1_prompt(q['turns'][0], args.chat))

        def chain(tokens1, q=q, i=i):
            text1 = tok.decode(tokens1)
            reasoning, answer1 = split_answer(text1)
            ids2 = tok.encode(build_turn2_prompt(q['turns'][0], reasoning, answer1,
                                                 q['turns'][1], args.chat))
            return [('mt%db' % i, ids2, None)]

        jobs.append(('mt%da' % i, ids1, chain))
    return serve_batch(jobs, args.parallel, args.gen, args.draft, args.extra_flags,
                       args.temp, args.seed, progress_path=args.out + '.progress.jsonl')

def run_self_judge(rows, outs, args, tok):
    templates = load_judge_templates()
    refs = load_references()
    answers = {}
    for q in rows:
        i = q['question_id']
        _, a1 = split_answer(tok.decode(outs.get('mt%da' % i, [])))
        _, a2 = split_answer(tok.decode(outs.get('mt%db' % i, [])))
        answers[i] = (a1, a2)
    jobs = []
    for q in rows:
        i = q['question_id']
        jp = build_judge_prompt(q, answers[i], refs, templates)
        ids = tok.encode(build_turn1_prompt(jp, args.chat))
        jobs.append(('j%d' % i, ids, None))
    jouts, _ = serve_batch(jobs, args.parallel, 1024, args.draft, args.extra_flags,
                           0.0, 1, progress_path=None,
                           stderr_path='/tmp/inkengine_mtbench_judge.stderr')
    scores = {}
    for q in rows:
        i = q['question_id']
        raw = tok.decode(jouts.get('j%d' % i, []))
        _, jtxt = split_answer(raw)
        scores[i] = parse_judge_score(jtxt or raw)
    return scores

def compare(paths):
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append((p, json.load(f)))
    keys = ['tok_mean', 'distinct1', 'distinct2', 'rep4', 'self_bleu', 'empty_count']
    print('%-28s %-12s %-5s %-9s %-8s %-8s %-8s %-9s %s'
          % ('file', 'arm', 'temp', 'tok_mean', 'dist1', 'dist2', 'rep4', 'self_bleu', 'empty'))
    for p, r in runs:
        m = r.get('metrics', {})
        print('%-28s %-12s %-5s %-9.1f %-8.3f %-8.3f %-8.3f %-9s %d'
              % (os.path.basename(p), r.get('model_id', '?'), r.get('temp'),
                 m.get('tok_mean', 0), m.get('distinct1', 0), m.get('distinct2', 0),
                 m.get('rep4', 0),
                 ('%.3f' % m['self_bleu']) if m.get('self_bleu') is not None else 'n/a',
                 m.get('empty_count', 0)))
    base = runs[0][1].get('metrics', {})
    print('\ndeltas vs %s:' % os.path.basename(paths[0]))
    for p, r in runs[1:]:
        m = r.get('metrics', {})
        ds = {k: ((m.get(k) or 0) - (base.get(k) or 0)) for k in keys
              if isinstance(m.get(k), (int, float)) and isinstance(base.get(k), (int, float))}
        print('  %-26s ' % os.path.basename(p)
              + ' '.join('%s=%+.3f' % (k, v) for k, v in ds.items()))

# ------------------------------------------------------------------ selftest

def selftest():
    import tempfile
    fails = []
    def check(name, cond, extra=''):
        print(('PASS' if cond else 'FAIL'), name, extra)
        if not cond:
            fails.append(name)

    # 1. question loading: canonical 80x2
    rows = load_questions()
    check('questions: 80 rows x 2 turns', len(rows) == 80 and all(len(r['turns']) == 2 for r in rows),
          'got %d rows' % len(rows))
    cats = sorted(set(r['category'] for r in rows))
    check('questions: 8 canonical categories', len(cats) == 8, ','.join(cats))
    refq = sorted(r['question_id'] for r in rows if r['category'] in ('math', 'reasoning', 'coding'))
    check('reference qids match reasoning+math+coding 101-130', refq == sorted(REF_QIDS), 'got %s' % refq)

    # 2. two-turn prompt construction through the chat template
    p1 = build_turn1_prompt(rows[0]['turns'][0], 0.9)
    check('turn1 prompt has effort+user markers, opens thinking channel',
          '<|message_system|>' in p1 and '<|message_user|>' in p1
          and p1.endswith('<|message_model|><|content_thinking|>'))
    fake_t1 = 'thinking steps here<|end_message|><|content_text|>The answer is 42.<|end_message|>'
    reasoning, answer1 = split_answer(fake_t1)
    check('split_answer separates reasoning and answer',
          reasoning == 'thinking steps here' and answer1 == 'The answer is 42.',
          'got %r / %r' % (reasoning, answer1))
    p2 = build_turn2_prompt(rows[0]['turns'][0], reasoning, answer1, rows[0]['turns'][1], 0.9)
    check('turn2 prompt embeds turn1 answer before turn2 question',
          answer1 in p2 and rows[0]['turns'][1] in p2
          and p2.index(answer1) < p2.index(rows[0]['turns'][1]))
    check('turn2 assistant history closed with end_sampling',
          '<|content_model_end_sampling|>' in p2)
    er, ea = split_answer('')
    check('split_answer empty input safe', er == '' and ea == '')
    _, nm = split_answer('plain no markers<|end_message|>')
    check('split_answer strips trailing end_message', nm == 'plain no markers')

    # 3. proxy metrics discriminate collapsed vs diverse distributions
    diverse = ['the quick brown fox jumps over lazy dogs in %d different ways' % i for i in range(20)]
    collapsed = ['the answer is always the same the answer is always the same'] * 20
    md, mc = metrics_for_answers(diverse), metrics_for_answers(collapsed)
    check('rep4 higher for collapsed text', mc['rep4'] > md['rep4'],
          'collapsed %.3f vs diverse %.3f' % (mc['rep4'], md['rep4']))
    check('distinct2 lower for collapsed text', mc['distinct2'] < md['distinct2'])
    check('self_bleu higher for collapsed text',
          mc['self_bleu'] is not None and md['self_bleu'] is not None
          and mc['self_bleu'] > md['self_bleu'],
          'collapsed %.3f vs diverse %.3f' % (mc['self_bleu'], md['self_bleu']))
    check('empty answers counted', metrics_for_answers(['', 'x y z'])['empty_count'] == 1)

    # 4. export format round-trip validation
    tmp = tempfile.mktemp(suffix='.jsonl')
    answers = {q['question_id']: ('ans one', 'ans two') for q in rows[:5]}
    write_export(tmp, rows[:5], answers, 'selftest-model')
    n = validate_export_format(tmp)
    check('export round-trips as valid FastChat answer jsonl', n == 5)
    rec = json.loads(open(tmp).readline())
    check('export row matches FastChat schema',
          set(rec) == {'question_id', 'answer_id', 'model_id', 'choices', 'tstamp'}
          and rec['choices'][0]['turns'] == ['ans one', 'ans two'])
    os.remove(tmp)

    # 5. judge templates + score parsing
    templates = load_judge_templates()
    refs = load_references()
    mathq = [q for q in rows if q['question_id'] in REF_QIDS][0]
    plainq = [q for q in rows if q['question_id'] not in REF_QIDS][0]
    jm = build_judge_prompt(mathq, ('a1', 'a2'), refs, templates)
    jp = build_judge_prompt(plainq, ('a1', 'a2'), refs, templates)
    check('math judge prompt embeds reference answers', 'Reference Answer' in jm)
    check('plain judge prompt has no reference block', 'Reference Answer' not in jp)
    check('reference data covers all 101-130', all(i in refs for i in REF_QIDS), 'have %d' % len(refs))
    check('parse_judge_score [[8]]', parse_judge_score('verdict [[8]]') == 8.0)
    check('parse_judge_score miss -> None', parse_judge_score('no rating here') is None)

    if fails:
        print('\nSELFTEST FAIL: %d checks failed' % len(fails))
        sys.exit(1)
    print('\nSELFTEST PASS (offline: questions, two-turn prompts, metrics, export, judge templates)')

# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['export', 'self-judge'], default='export')
    ap.add_argument('--n', type=int, default=0, help='0 = all 80 questions')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=1024, help='max tokens per turn')
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--draft', default='off', choices=['off', 'on', 'auto'],
                    help='engine --draft value; pass sampled-verify config via --extra-flags')
    ap.add_argument('--extra-flags', default='',
                    help='raw extra engine CLI flags, e.g. sampled-draft verify switches')
    ap.add_argument('--tag', default=None,
                    help='model_id/arm label written into output (default: draft-temp-seed composite)')
    ap.add_argument('--chat', type=float, default=0.9, metavar='EFFORT',
                    help='Inkling chat template effort; mtbench is inherently a chat bench')
    ap.add_argument('--out', default='/tmp/mtbench.json')
    ap.add_argument('--compare', nargs='+', default=None,
                    help='compare metric summaries of 2+ existing output JSONs and exit (no GPU)')
    ap.add_argument('--analyze', default=None,
                    help='print metrics of an existing output JSON and exit (no GPU)')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.compare:
        compare(args.compare)
        return
    if args.tag is None:
        args.tag = 'mtb-%s-t%g-s%d' % (args.draft, args.temp, args.seed)

    if args.analyze:
        with open(args.analyze) as f:
            r = json.load(f)
        print(json.dumps({'file': args.analyze, 'arm': r.get('model_id'),
                          'metrics': r.get('metrics')}, indent=1))
        return

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    rows = load_questions()
    if args.n:
        rows = rows[:args.n]
    print('mtbench: %d questions x 2 turns, mode=%s arm=%s temp=%g seed=%d'
          % (len(rows), args.mode, args.tag, args.temp, args.seed))

    outs, elapsed = run_generation(rows, args, tok)
    extra = {}
    if args.mode == 'self-judge':
        print('running BIASED self-judge pass (Inkling judging itself)...')
        scores = run_self_judge(rows, outs, args, tok)
        valid = [s for s in scores.values() if s is not None]
        extra = {'self_judge_scores': {str(k): v for k, v in scores.items()},
                 'self_judge_mean': sum(valid) / max(1, len(valid)),
                 'self_judge_parsed': len(valid),
                 'biased_judge_warning': BIASED_JUDGE_WARNING}
        print('self-judge mean %.2f (%d/%d parsed) — %s'
              % (extra['self_judge_mean'], len(valid), len(rows), BIASED_JUDGE_WARNING))
    collect_metrics_and_write(rows, outs, tok, elapsed, args, extra=extra)

if __name__ == '__main__':
    main()
