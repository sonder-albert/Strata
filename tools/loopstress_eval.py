"""Loop-stress eval for checkpoint selection (EVAL-PROTOCOL): 24 hard reasoning
prompts run at gen 4096 with FULL text capture, scored with the lab's loop flags
(span32x3 / gram30x20, word-level, from tinker-run5/vendor/rewards.py).

Rationale: gsm8k harness stores only head/tail snippets, so loop rate cannot be
measured post-hoc. This harness keeps full text (bounded 200KB/row).

Usage: loopstress_eval.py --model <pack.strata> --out /tmp/loopstress_x.json
       [--parallel 4] [--gen 4096] [--temp 0.6] [--seed 42] [--chat 0.9]
Env: LOOPSTRESS_MODEL fallback for --model; extra engine env via --env KEY=VAL.
"""
import os, sys, json, time, argparse, re
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lock  # noqa: F401  (imported by serve_batch users; kept for parity)
from gsm8k_eval import serve_batch

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

# 24 hard reasoning prompts: multi-step arithmetic/algebra, proof-ish verification,
# constraint satisfaction — the categories where Inkling stock loops hardest
# (per raspy135 stress-suite description and our own repeat-suffix mining).
PROMPTS = [
 "A farmer has 17 cows. All but 9 die. He then buys 3 times as many cows as he has left, minus 4. How many cows does he have now? Show every step.",
 "Compute the exact value of 37*43 + 28*72 - 19*51, then verify it by computing the three products in a different order and recombining. Both computations must agree.",
 "A number is doubled, then increased by 14, then halved, then decreased by the original number. The result is 7. What was the original number? Prove it by substitution.",
 "How many integers between 1 and 1000 are divisible by neither 3, 5, nor 7? Use inclusion-exclusion and show each term.",
 "Solve for x: (x-3)(x-5) = 2x - 11. Check both roots by substitution; if a root is extraneous, explain why.",
 "A tank fills in 6 hours through pipe A and empties in 10 hours through pipe B. With both open, how long to fill? Then verify: compute the net fill after 15 hours and check consistency.",
 "Prove or disprove: the sum of any three consecutive integers is divisible by 3, but the sum of any four consecutive integers is never divisible by 4.",
 "A clock shows 3:15. What is the exact angle between the hour and minute hands in degrees? Show the calculation for each hand separately.",
 "If f(x) = x^2 - 4x + 3, find all x where f(f(x)) = 0. List the solutions of the inner equation first, then solve each outer case.",
 "A shop sells a jacket at 25% profit. During a sale the price is reduced by 20% and the shop now makes a 5% loss on cost. Is this consistent? Compute the actual profit or loss percentage.",
 "How many trailing zeros does 75! have? Show the counting argument, then double-check by counting factors of 2 as well and explaining which is limiting.",
 "Three workers paint a house in 4, 6, and 12 hours respectively working alone. Working together, one of them leaves after the first hour. How long does the whole job take?",
 "Find the smallest positive integer that leaves remainder 1 when divided by 2, remainder 2 when divided by 3, remainder 3 when divided by 4, and remainder 4 when divided by 5.",
 "A rectangle's length is 3 more than twice its width. If both dimensions are increased by 2, the area increases by 56. Find the original dimensions; verify the area increase numerically.",
 "Evaluate the sum 1 + 2 - 3 + 4 + 5 - 6 + 7 + 8 - 9 + ... up to the 99th term, where the pattern ++- repeats. Show the grouping trick and verify with the first 9 terms directly.",
 "A bag has 5 red and 7 blue balls. Two are drawn without replacement. What is the probability both are red? Then compute the probability at least one is blue and verify the two answers are consistent.",
 "Solve the system: 2x + 3y = 12 and x - y = 1. Verify the solution in both equations, then also solve it by the other method (substitution vs elimination) to confirm.",
 "An investment doubles every 9 years. Starting with $500, what is the exact value after 27 years, and after how many years will it first exceed $10,000? Show the log calculation.",
 "How many distinct arrangements are there of the letters in BANANA? Verify by computing total arrangements and dividing by the repetitions explicitly.",
 "A train 240m long crosses a pole in 12 seconds. How long does it take to cross a 360m platform? Verify with the speed computed from the first measurement.",
 "Find all primes p such that p+2 and p+4 are also prime. Prove there are no others beyond the ones you find (consider residues mod 3).",
 "Water flows into a cone-shaped cup (point down) at 2 cm^3/s. The cup is 12 cm tall with rim radius 4 cm. How fast is the water level rising when the depth is 6 cm? Use similar triangles.",
 "Simplify (2^10 * 3^7) / (6^5 * 4^2) to a fraction in lowest terms with prime factorization shown at every step.",
 "A two-digit number is 4 times the sum of its digits. The digits are then swapped and the new number is 27 less than triple the original. Find the number and verify both conditions.",
]

WORD_RE = re.compile(r"[A-Za-z0-9_]+")

def has_repeated_span(words, span=32, times=3):
    if len(words) < span * times:
        return False
    counts = Counter(tuple(words[i:i+span]) for i in range(len(words) - span + 1))
    return max(counts.values()) >= times

def has_frequent_ngram(words, n=30, times=20):
    if len(words) < n + times - 1:
        return False
    counts = Counter(tuple(words[i:i+n]) for i in range(len(words) - n + 1))
    return max(counts.values()) >= times

def loop_flags(text):
    w = WORD_RE.findall(text)
    return {'span32x3': has_repeated_span(w), 'gram30x20': has_frequent_ngram(w)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.environ.get('LOOPSTRESS_MODEL', ''))
    ap.add_argument('--out', default='')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=4096)
    ap.add_argument('--temp', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--chat', type=float, default=0.9)
    ap.add_argument('--timecap', type=int, default=9600)
    ap.add_argument('--env', action='append', default=[])
    args = ap.parse_args()
    if not args.model:
        ap.error('--model required (or LOOPSTRESS_MODEL)')

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

    jobs = []
    for i, q in enumerate(PROMPTS):
        prompt = chat_render(q) if chat_render else q
        ids = tok.encode(prompt)
        jobs.append(('p%d' % i, ids))
    print(f'loopstress eval: {len(jobs)} prompts, parallel={args.parallel}, model={args.model}')

    env_extra = {}
    for kv in args.env:
        k, _, v = kv.partition('=')
        if k: env_extra[k] = v
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed) if args.temp > 0 else ''
    t0 = time.time()
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk,
                                 model=args.model, timecap=args.timecap)
    dt = time.time() - t0

    rows = []
    n_loop = 0
    n_done = 0
    ntoks = []
    for i in range(len(jobs)):
        rid = 'p%d' % i
        toks = outs.get(rid, [])
        finished = rid in outs.done
        text = tok.decode(toks)[:200000] if toks else ''
        flags = loop_flags(text) if finished else {'span32x3': None, 'gram30x20': None}
        looped = bool(flags['span32x3'] or flags['gram30x20']) if finished else None
        if finished:
            n_done += 1
            ntoks.append(len(toks))
            if looped: n_loop += 1
        rows.append({'rid': rid, 'finished': finished, 'ntok': len(toks),
                     'looped': looped, 'flags': flags, 'text': text})
    ntoks.sort()
    summary = {
        'n': len(rows), 'done': n_done,
        'loop_rate': (n_loop / n_done) if n_done else None,
        'n_span32x3': sum(1 for r in rows if r['flags'].get('span32x3')),
        'n_gram30x20': sum(1 for r in rows if r['flags'].get('gram30x20')),
        'think_tok_median': ntoks[len(ntoks)//2] if ntoks else None,
        'think_tok_mean': sum(ntoks)/len(ntoks) if ntoks else None,
        'wall_s': dt, 'model': args.model,
        'protocol': {'chat': args.chat, 'temp': args.temp, 'seed': args.seed, 'gen': args.gen},
    }
    print(json.dumps({k: v for k, v in summary.items() if k != 'model'}, indent=1))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'summary': summary, 'rows': rows, 'stderr_tail': err_tail}, f)
        print('wrote', args.out)

if __name__ == '__main__':
    main()
