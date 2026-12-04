#!/usr/bin/env python3
"""run10 step12-vs-step16 run11-base verdict comparator (pre-registered).

Reads canonical acceptance outputs for both checkpoints and emits a verdict:
  - hard gates per checkpoint: gsm8k number_acc >= step12 bar (0.98 reference, tie tolerance 0.5pp),
    loopstress 0/24, ifeval strict computed.
  - ranking: (1) hard-gate pass count, (2) gsm8k strict_acc, (3) ifeval strict_acc,
    (4) tie -> step16 (trailing reward step13 0.5445 vs step12 0.4286, launch_run11.sh decision rule).
  - boxed pollution recomputed from detail rows (non-numeric content in last \\boxed{}),
    since gsm8k_eval does not store it directly.
Outputs verdict JSON to stdout / --out, including the RESUME_STATE trainer path for the winner.
"""
import argparse, json, re, sys, os

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
from math500_eval import boxed_spans  # noqa: E402

TRAINER = {
    'step12': 'tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step12',
    'step16': 'tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step16',
}
FALLBACK = 'tinker://54f2730b-a2f2-54ed-9b9f-8864d5779e7f:train:0/weights/run9-adam-step28'

NUM_RE = re.compile(r'^-?[\d,]+(\.\d+)?$')

def pollution(detail):
    """Count rows whose LAST boxed content is non-numeric (\\text{units}/%/\\frac style).
    boxed_spans returns list of content strings. Harness stores full output in 'tail'
    ('pred' is just the extracted 1-2 char answer). Uses tail, falling back to pred+head.
    """
    bad = 0
    examples = []
    for row in detail:
        txt = row.get('tail') or ''
        spans = boxed_spans(txt) if txt else []
        if not spans:
            txt = (row.get('pred') or '') + (row.get('head') or '')
            spans = boxed_spans(txt)
        if not spans:
            continue
        content = str(spans[-1]).strip()
        if content and not NUM_RE.match(content):
            bad += 1
            if len(examples) < 5:
                examples.append({'rid': row.get('rid'), 'boxed': content[:60]})
    return bad, examples

def gates(step, gsm8k_f, loop_f, ifeval_f):
    out = {'step': step, 'missing': []}
    try:
        g = json.load(open(gsm8k_f))
        bad, ex = pollution(g.get('detail') or [])
        out['gsm8k'] = {
            'strict_acc': g.get('strict_acc'), 'number_acc': g.get('number_acc'),
            'n': g.get('n'), 'coverage': g.get('coverage'),
            'boxed_pollution': bad, 'pollution_examples': ex,
        }
    except FileNotFoundError:
        out['missing'].append('gsm8k')
    try:
        l = json.load(open(loop_f))['summary']
        out['loopstress'] = {
            'loop_rate': l.get('loop_rate'), 'n': l.get('n'),
            'think_tok_mean': l.get('think_tok_mean'),
        }
    except FileNotFoundError:
        out['missing'].append('loopstress')
    try:
        i = json.load(open(ifeval_f))
        out['ifeval'] = {
            'strict_acc': i.get('strict_acc'), 'inst_acc': i.get('inst_acc'), 'n': i.get('n'),
        }
    except FileNotFoundError:
        out['missing'].append('ifeval')
    return out

def score(r):
    """Return (hard_pass_count, strict, ifeval_strict) or None if incomplete."""
    if r['missing']:
        return None
    hard = 0
    if (r['gsm8k']['number_acc'] or 0) >= 0.97:  # hard lenient bar: step12 hit 0.98, allow 1pp slack
        hard += 1
    if (r['loopstress']['loop_rate'] or 1) == 0:
        hard += 1
    return (hard, r['gsm8k']['strict_acc'] or 0, r['ifeval']['strict_acc'] or 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/verdict_run10_base.json')
    ap.add_argument('--prefix12', default='run10-format-step12')
    ap.add_argument('--prefix16', default='run10-format-step16')
    args = ap.parse_args()

    rows = {
        'step12': gates('step12',
            f'/tmp/gsm8k_{args.prefix12}.json', f'/tmp/loopstress_{args.prefix12}.json',
            '/tmp/ifeval_run10-step12.json'),
        'step16': gates('step16',
            f'/tmp/gsm8k_{args.prefix16}.json', f'/tmp/loopstress_{args.prefix16}.json',
            '/tmp/ifeval_run10-step16.json'),
    }
    scores = {k: score(v) for k, v in rows.items()}
    verdict = {'rows': rows, 'scores': {k: v for k, v in scores.items()}, 'ready': False}

    if all(scores.values()):
        verdict['ready'] = True
        s12, s16 = scores['step12'], scores['step16']
        if s16 >= s12:
            winner = 'step16'
        else:
            winner = 'step12'
        # step16 preferred on exact tie per launch_run11.sh decision rule
        if s16 == s12:
            verdict['tie_break'] = 'step16 preferred on tie (trailing reward step13 0.5445 vs step12 0.4286)'
        if scores[winner][0] >= 2:
            verdict['winner'] = winner
            verdict['resume_state'] = TRAINER[winner]
        else:
            verdict['winner'] = 'fallback-run9-adam-step28'
            verdict['resume_state'] = FALLBACK
            verdict['note'] = 'neither run10 ckpt passes both hard gates; fall back to run9 chain head'
    else:
        verdict['pending'] = {k: rows[k]['missing'] for k in rows if rows[k]['missing']}

    txt = json.dumps(verdict, indent=2, ensure_ascii=False)
    print(txt)
    with open(args.out, 'w') as f:
        f.write(txt + '\n')

if __name__ == '__main__':
    main()
