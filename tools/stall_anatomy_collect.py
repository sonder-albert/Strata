"""Stall-anatomy collector: regenerate run13-failed math500 rows and save FULL
generations for n-gram/stall-proxy dissection (run14 redesign evidence).

The math500 harness only stores the extracted boxed answer, not the generation
text — post-hoc n-gram analysis on /tmp/math500_*.json is impossible. This tool
re-runs exactly the rows run13 got wrong (same protocol: gen4096 temp0.6 seed42
chat0.9) and writes full decoded text per row.

Usage: stall_anatomy_collect.py --src /tmp/math500_run13-stall-step16.json --out FILE
"""
import os, sys, json, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsm8k_eval import serve_batch

MODEL = os.environ.get('MATH_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/math500.jsonl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='math500 result json whose failed rows are re-run')
    ap.add_argument('--out', required=True)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=4096)
    ap.add_argument('--temp', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--chat', type=float, default=0.9)
    ap.add_argument('--timecap', type=int, default=7200)
    ap.add_argument('--invert', action='store_true', help='re-run the CORRECT rows (control arm)')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    src = json.load(open(args.src))
    if args.invert:
        # control arm: match the failed-row count with the first correct rows
        # (same-cost symmetric comparison, not a 429-row full re-run)
        n_fail = sum(1 for r in src['detail'] if not r['ok'] and r['status'] == 'finished')
        corr = [r['rid'] for r in src['detail'] if r['ok'] and r['status'] == 'finished']
        fail_rids = set(corr[:n_fail])
    else:
        fail_rids = {r['rid'] for r in src['detail'] if not r['ok'] and r['status'] == 'finished'}
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
    # rid convention in math500_eval: 'r%d' % i over the first-n loaded rows,
    # skipping rows with prompt len > 1500 — reproduce the same indexing.
    jobs, meta = [], {}
    import inkling_template
    def chat_render(q):
        return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
    # reproduce math500_eval.py's exact row iteration: take the first total_jobs
    # rows (no level filter — run13 used default level_max 5), index rids over
    # that window, and skip overlong prompts the same way.
    for i, r in enumerate(rows[:src.get('total_jobs', 500)]):
        rid = 'r%d' % i
        body = r['problem'] + '\n\nGive the final answer in \\boxed{}.'
        ids = tok.encode(chat_render(body))
        if len(ids) > 1500:
            continue  # never got a rid-slot in the eval either — indexing unaffected
        if rid not in fail_rids:
            continue
        jobs.append((rid, ids))
        meta[rid] = {'answer': r['answer'], 'level': r.get('level'), 'subject': r.get('subject')}
    print(f'stall anatomy collect: {len(jobs)} failed rows to regenerate')
    gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed)
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, {}, gk, model=MODEL,
                                 timecap=args.timecap)
    n_done = 0
    with open(args.out, 'w') as f:
        for rid, m in meta.items():
            toks = outs.get(rid, [])
            if rid not in outs.done:
                continue
            n_done += 1
            f.write(json.dumps({'rid': rid, 'level': m['level'], 'subject': m['subject'],
                                'gold': m['answer'], 'ntok': len(toks),
                                'text': tok.decode(toks)}) + '\n')
    print(f'RESULT rows_written={n_done}/{len(meta)}')


if __name__ == '__main__':
    main()
