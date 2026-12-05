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
        verdict['decision_tree'] = 'run11-readiness-audit.md §4.1 (Laplace, pre-registered from RUN10-LAUNCH-PREP gates)'
        verdict.update(decide(rows))
    else:
        verdict['pending'] = {k: rows[k]['missing'] for k in rows if rows[k]['missing']}

    txt = json.dumps(verdict, indent=2, ensure_ascii=False)
    print(txt)
    with open(args.out, 'w') as f:
        f.write(txt + '\n')


def decide(rows):
    """run11-readiness-audit §4.1 decision tree, pre-registered gates:
       strict>=0.9367 (+3pp over run9-step28 0.9067), pollution<=3/150,
       lenient>=0.9583 hard, loopstress 0/24.
       step12 measured: strict 0.9333 (FAIL by one problem), pollution 7-9 (FAIL).
       step16 IS the '+4 more steps at +0.25 penalty' partial answer — the tree
       compares trend, not absolute pass only."""
    LENIENT_HARD = 0.9583  # 0.9733 - 1.5pp
    STRICT_GATE = 0.9367
    POLL_GATE = 3
    d = {'actions': []}

    def prof(step):
        r = rows[step]
        return {
            'strict': r['gsm8k']['strict_acc'], 'lenient': r['gsm8k']['number_acc'],
            'pollution': r['gsm8k']['boxed_pollution'], 'loop_rate': r['loopstress']['loop_rate'],
            'ifeval': r['ifeval']['strict_acc'],
        }
    p12, p16 = prof('step12'), prof('step16')
    d['profiles'] = {'step12': p12, 'step16': p16}

    # hard lenient gate first
    hard_fail = [s for s, p in (('step12', p12), ('step16', p16)) if p['lenient'] < LENIENT_HARD]
    if p16['lenient'] < LENIENT_HARD and p12['lenient'] < LENIENT_HARD:
        d['branch'] = 'reject-arm'
        d['winner'] = 'fallback-run9-adam-step28'
        d['resume_state'] = FALLBACK
        d['note'] = 'both candidates break the lenient hard gate — run10 arm rejected, DPO-pair fallback design needed'
        return d

    # loopstress behavior gate (drift check, not pass/fail on rate>0 alone but flag)
    for s_, p in (('step12', p12), ('step16', p16)):
        if p['loop_rate'] and p['loop_rate'] > 0:
            d['actions'].append(f'WARN {s_}: loopstress loop_rate={p["loop_rate"]} — behavior drift, inspect before use')

    def passes(step_p):
        return (step_p['strict'] >= STRICT_GATE and step_p['pollution'] <= POLL_GATE
                and step_p['lenient'] >= LENIENT_HARD)

    if passes(p16):
        d['branch'] = 'step16-passes'
        d['winner'] = 'step16'
        d['resume_state'] = TRAINER['step16']
        d['note'] = 'run10 actually passes gates at step16 — no penalty extension needed, ignite run11 on step16 state'
        return d

    # step12 passes while step16 fails: the launcher's own decision rule says ANY passing
    # run10 ckpt is adopted (step16 preferred only on ties). This branch exists because
    # the trend paths below never ignite — without it a hard-gate-passing base would be
    # silently stranded. Trainer-state downloadability: the run10 train log records a
    # non-null persisted path at step 12 (state-from 12; step 4/8 are null and can never
    # be candidates) — if that ever changes, write needs_human instead of igniting.
    if passes(p12):
        d['branch'] = 'step12-passes-step16-fails'
        step12_ckpt_ok = bool(TRAINER.get('step12'))
        if step12_ckpt_ok:
            d['winner'] = 'step12'
            d['resume_state'] = TRAINER['step12']
            d['note'] = ('step12 passes the same hard gates while step16 fails them — ignite run11 on step12 '
                         'per the launcher decision rule (any passing ckpt; step16 preference is tie-only)')
        else:
            d['winner'] = 'needs-human'
            d['resume_state'] = None
            d['note'] = 'step12 passes but its trainer-state path is unavailable — do NOT ignite; human must source the checkpoint'
        return d

    # step16 fails gates: compare trend vs step12 (which already failed)
    strict_diff = p16['strict'] - p12['strict']       # positive = improvement with more training
    poll_diff = p16['pollution'] - p12['pollution']   # negative = less pollution with more training
    d['trend'] = {'strict_diff': strict_diff, 'pollution_diff': poll_diff}

    if strict_diff > 0.005 or poll_diff < -1:
        d['branch'] = 'improving-trend-extra-train'
        d['winner'] = 'penalty-extension-pending'
        d['resume_state'] = None
        d['actions'].append('FIRE penalty extension: train_run10.py --tag run10-format-ext --steps 8 --start-step 16 '
                            '--format-penalty 0.5 --resume-state ' + TRAINER['step16'])
        d['note'] = ('trend supports continued training (strict %+.4f, pollution %+d) — execute pre-registered '
                     '+0.5 penalty 8-step extension from step16; run11 base decided after extension acceptance') % (strict_diff, poll_diff)
        return d

    if abs(strict_diff) <= 0.0133 and poll_diff >= 0:
        d['branch'] = 'flat-or-worse-diminished'
        d['winner'] = 'penalty-extension-lowexpectation'
        d['resume_state'] = None
        d['actions'].append('OPTIONAL once-only penalty extension at +0.5/8steps with lowered expectations; '
                            'simultaneously prep DPO-pair fallback design')
        d['note'] = ('4 extra steps saturated (strict %+.4f within noise, pollution %+d not better) — '
                     'pre-registered extension may still be tried once, but DPO fallback design becomes the critical path') % (strict_diff, poll_diff)
        return d

    # strictly worse regression
    d['branch'] = 'regression'
    d['winner'] = 'step12-best-available' if not hard_fail or 'step12' not in hard_fail else 'fallback-run9-adam-step28'
    d['resume_state'] = TRAINER['step12'] if d['winner'] == 'step12-best-available' else FALLBACK
    d['note'] = 'step16 regressed vs step12 — training more hurts; use best available or fall back; format-penalty direction needs redesign review'
    return d


if __name__ == '__main__':
    main()
