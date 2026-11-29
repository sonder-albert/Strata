"""AIME eval (HuggingFaceH4/aime_2024 + yentinglin/aime_2025, 30 problems each) through strata-inkling --serve.
The high-difficulty capstone bench: GSM8K saturates and MATH-500 mid-levels are too easy for
RL-distilled checkpoints (unbound/Prime claims, NeMo GRPO 29->65% AIME 2024). AIME answers are
integers 000-999; checking is last \\boxed{...} parsed as int vs gold (no sympy needed).
n=30 is small, so sampled mode (--temp T --reps K) reports mean accuracy over K independent
repetitions (the NeMo/community pass1-avg protocol); greedy mode (--temp 0) is pass@1 deterministic.
Usage: aime_eval.py [--year 2024|2025|both] [--n N] [--reps K] [--parallel P] [--gen G] [--temp T]
                    [--seed S] [--lcd W] [--env K=V ...] [--out FILE]
"""
import os, sys, json, re, time, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsm8k_eval import serve_batch
from math500_eval import boxed_spans

MODEL = os.environ.get('AIME_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA_DIR = '/Users/sonder/dageno-modelbench/bench-data'

PROMPT_FMT = ("Solve the following math problem step by step. End your solution with the final answer "
              "in a LaTeX boxed expression, like this: \\\\boxed{answer}. The answer is an integer "
              "from 0 to 999.\n\nProblem: {q}\n\nSolution:")


def pred_int(text):
    boxes = boxed_spans(text)
    if not boxes:
        return None
    s = boxes[-1].strip().replace(',', '').replace('\\!', '').strip()
    m = re.match(r'^-?\d+$', s)
    if m:
        return int(s)
    m2 = re.search(r'-?\d+', s)
    return int(m2.group(0)) if m2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', default='2024', choices=['2024', '2025', 'both'])
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=4096)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lcd', type=float, default=0.0)
    ap.add_argument('--out', default='')
    ap.add_argument('--env', action='append', default=[])
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    years = ['2024', '2025'] if args.year == 'both' else [args.year]
    rows = []
    for y in years:
        with open(os.path.join(DATA_DIR, f'aime{y}.jsonl')) as f:
            for line in f:
                r = json.loads(line)
                r['year'] = y
                rows.append(r)
    rows = rows[:args.n]
    jobs, meta = [], {}
    for rep in range(args.reps):
        for i, r in enumerate(rows):
            ids = tok.encode(PROMPT_FMT.replace('{q}', r['problem']))
            rid = f'y{r["year"]}_p{i}_k{rep}'
            jobs.append((rid, ids))
            meta[rid] = {'answer': int(r['answer']), 'year': r['year'], 'pid': i, 'rep': rep}
    print(f'aime eval: {len(jobs)} jobs ({len(rows)} problems x {args.reps} reps), parallel={args.parallel} gen={args.gen} temp={args.temp}')
    t0 = time.time()
    env_extra = {}
    for kv_pair in args.env:
        k, _, v = kv_pair.partition('=')
        if k:
            env_extra[k] = v
    if args.lcd:
        env_extra['INK_LCD_W'] = str(args.lcd)
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed) if args.temp > 0 else ''
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk)
    dt = time.time() - t0

    per_problem = {}
    ntok = 0
    detail = []
    for rid, m in meta.items():
        toks = outs.get(rid, [])
        ntok += len(toks)
        text = tok.decode(toks)
        p = pred_int(text)
        ok = (p is not None) and (p == m['answer'])
        key = (m['year'], m['pid'])
        a, b = per_problem.get(key, (0, 0))
        per_problem[key] = (a + ok, b + 1)
        detail.append({'rid': rid, 'year': m['year'], 'pid': m['pid'], 'rep': m['rep'],
                       'ok': ok, 'ntok': len(toks), 'pred': p, 'gold': m['answer']})
    # mean-of-reps accuracy (community pass1-avg protocol); with reps=1 this is plain accuracy
    acc = sum(a / b for a, b in per_problem.values()) / max(1, len(per_problem))
    solved = sum(1 for a, b in per_problem.values() if a > 0)
    print(f'RESULT problems={len(per_problem)} jobs={len(meta)} mean_acc={acc:.4f} any_correct={solved}/{len(per_problem)} time={dt:.0f}s tok_total={ntok} tok/s={ntok/max(1,dt):.1f}')
    by_year = {}
    for (y, _), (a, b) in per_problem.items():
        x, z = by_year.get(y, (0.0, 0))
        by_year[y] = (x + a / b, z + 1)
    for y in sorted(by_year):
        x, z = by_year[y]
        print(f'  AIME {y}: mean_acc {x/max(1,z):.3f} over {z} problems')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'bench': f'aime{args.year}', 'problems': len(per_problem), 'jobs': len(meta),
                       'mean_acc': acc, 'any_correct': solved, 'time_s': dt, 'tok_per_s': ntok / max(1, dt),
                       'reps': args.reps, 'temp': args.temp, 'seed': args.seed, 'lcd': args.lcd,
                       'env': env_extra, 'stderr_tail': err_tail, 'detail': detail}, f)


if __name__ == '__main__':
    main()
