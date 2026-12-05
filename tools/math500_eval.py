"""MATH-500 eval (HuggingFaceH4/MATH-500) through strata-inkling --serve.
Community-standard hard-math bench — the right yardstick for loop-pass / quantization /
Unbound-style capability questions where GSM8K saturates or is too easy.
Answer checking: last \\boxed{...} in the model output vs the gold answer, math_verify
sympy equivalence (falls back to normalized string equality when sympy can't parse).
Usage: math500_eval.py [--n N] [--parallel P] [--gen G] [--temp T] [--seed S] [--env K=V ...] [--out FILE]
"""
import os, sys, json, re, time, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsm8k_eval import serve_batch  # reuse the exact serve driver

MODEL = os.environ.get('MATH_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/math500.jsonl'

PROMPT_FMT = ("Solve the following math problem step by step. End your solution with the final answer "
              "in a LaTeX boxed expression, like this: \\\\boxed{answer}.\n\nProblem: {q}\n\nSolution:")


def boxed_spans(text):
    """Extract contents of all \\boxed{...} with brace matching."""
    out = []
    for m in re.finditer(r'\\boxed\s*\{', text):
        i = m.end()
        depth = 1
        while i < len(text) and depth:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[m.end():i - 1])
    return out


try:
    from mathcheck_nokeep import is_equiv as _hendrycks_equiv
except Exception:
    _hendrycks_equiv = None


def mathscan_normalize(s):
    """Symmetric latex normalizations for math_verify blind spots:
    1) row separators with optional spacing args:  \\\\[2pt]  ->  \\\\
       (math_verify parses the bracketed length as a factor multiplied into the next row)
    2) a leading simple assignment:  \\mathbf v=<matrix>  ->  <matrix>
       (the lhs text poisons the latex-to-sympy parse; both sides are normalized so the
       transformation is never asymmetric)."""
    s = re.sub(r'(\\\\+)\[[^\]]*\]', r'\1', s)
    s = re.sub(r'^\s*(\\(?:mathbf|vec|boldsymbol|bm)\s*\{?\s*\w\s*\}?|\w)\s*(\^\s*T)?\s*=\s*', '', s)
    return s


def _math_verify_equiv(pred_str, gold_str):
    try:
        from math_verify import parse, verify, LatexExtractionConfig
        cfg = [LatexExtractionConfig()]
        g = parse('$' + gold_str.strip() + '$', extraction_config=cfg)
        p = parse('$' + pred_str.strip() + '$', extraction_config=cfg)
        return bool(verify(g, p))
    except Exception:
        return False


def check(pred_str, gold_str):
    """hendrycks is_equiv (community protocol) with math_verify fallback."""
    if _hendrycks_equiv is not None:
        try:
            if _hendrycks_equiv(pred_str, gold_str):
                return True
        except Exception:
            pass
    if _math_verify_equiv(pred_str, gold_str):
        return True
    # second attempt on the normalized pair (assignment stripping + row-separator cleanup);
    # applied to both sides symmetrically so it cannot manufacture a match from nothing.
    np_, ng = mathscan_normalize(pred_str), mathscan_normalize(gold_str)
    if (np_, ng) != (pred_str, gold_str) and _math_verify_equiv(np_, ng):
        return True
    norm = lambda s: re.sub(r'\s+', '', s).replace('\\left', '').replace('\\right', '')
    return norm(pred_str) == norm(gold_str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=1024)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--level-max', type=int, default=5, help='only levels <= this (1 easiest, 5 hardest)')
    ap.add_argument('--out', default='')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template with this effort (community protocol)')
    ap.add_argument('--timecap', type=int, default=3600,
                    help='wall-clock batch budget in seconds; rows not finished inside the cap '
                         'are excluded from accuracy as not_run (coverage reported separately)')

    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows = []
    with open(DATA) as f:
        for line in f:
            r = json.loads(line)
            try:
                if int(r.get('level', 0)) > args.level_max:
                    continue
            except (TypeError, ValueError):
                pass
            rows.append(r)
            if len(rows) >= args.n:
                break
    jobs, meta = [], {}
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
    for i, r in enumerate(rows):
        body = (r['problem'] + '\n\nGive the final answer in \\boxed{}.') if chat_render else PROMPT_FMT.replace('{q}', r['problem'])
        ids = tok.encode(chat_render(body) if chat_render else body)
        if len(ids) > 1500:
            continue
        rid = 'r%d' % i
        jobs.append((rid, ids))
        meta[rid] = {'answer': r['answer'], 'level': r.get('level'), 'subject': r.get('subject')}
    print(f'math500 eval: {len(jobs)} problems, parallel={args.parallel} gen={args.gen}')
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
    correct = total = ntok = 0
    total_jobs = len(meta)
    by_level = {}
    detail = []
    for rid, m in meta.items():
        toks = outs.get(rid, [])
        ran = rid in outs.done
        ntok += len(toks)
        text = tok.decode(toks)
        boxes = boxed_spans(text)
        pred = boxes[-1] if boxes else None
        ok = False
        if ran:
            # only finished rows carry evidence — a timed-out or never-started row
            # is not_run and enters neither the accuracy denominator nor by_level.
            total += 1
            ok = bool(pred) and check(pred, m['answer'])
            correct += ok
            lv = str(m.get('level'))
            a, b = by_level.get(lv, (0, 0))
            by_level[lv] = (a + ok, b + 1)
        detail.append({'rid': rid, 'status': 'finished' if ran else 'not_run',
                       'level': m['level'], 'subject': m['subject'], 'ok': ok,
                       'ntok': len(toks), 'pred': (pred or '')[:200], 'gold': m['answer'][:200]})
    acc = correct / max(1, total)
    coverage = total / max(1, total_jobs)
    cov_note = f' coverage={total}/{total_jobs}={coverage:.3f}' if total < total_jobs else ''
    print(f'RESULT n={total} correct={correct} acc={acc:.4f}{cov_note} time={dt:.0f}s tok_total={ntok} tok/s={ntok/max(1,dt):.1f}')
    for lv in sorted(by_level):
        a, b = by_level[lv]
        print(f'  level {lv}: {a}/{b} = {a/max(1,b):.3f}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'bench': 'math500', 'n': total, 'total_jobs': total_jobs, 'coverage': coverage,
                       'correct': correct, 'acc': acc,
                       'time_s': dt, 'tok_per_s': ntok / max(1, dt),
                       'by_level': {k: {'correct': v[0], 'n': v[1]} for k, v in by_level.items()},
                       'env': env_extra, 'stderr_tail': err_tail,
                       'protocol': {'gen': args.gen, 'temp': args.temp, 'seed': args.seed,
                                    'parallel': args.parallel, 'timecap': args.timecap,
                                    'chat_effort': args.chat},
                       'detail': detail}, f)


if __name__ == '__main__':
    main()
