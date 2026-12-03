"""GSM8K exact-match eval through strata-inkling --serve (concurrent slots).
Usage: gsm8k_eval.py [--lcd W] [--n N] [--parallel P] [--out FILE]
Answers extracted with the standard #### / last-number protocol.

--chat effort renders prompts through Inkling's official chat template (effort
system message injected, user/assistant role tokens) — the community-comparable
protocol (nokeep stock baseline: strict 67.1% / number 96.3% full-test at
temp0.6 effort0.9 think4096/answer8192). Raw mode (default) is our internal
same-protocol control; never compare raw-mode numbers against community figures.
"""
import os, subprocess, sys, time, json, re, argparse

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/gsm8k_test.jsonl'

PROMPT_FMT = "Solve the following grade-school math problem step by step, then give the final numeric answer after '####'.\n\nProblem: {q}\n\nSolution:"

def extract(text):
    m = re.search(r'####\s*\$?([\-0-9,\.]+)', text)
    if m:
        return m.group(1).replace(',', '').rstrip('.')
    nums = re.findall(r'-?\d[\d,\.]*', text)
    if nums:
        return nums[-1].replace(',', '').rstrip('.')
    return None

def gold(answer_field):
    m = re.search(r'####\s*\$?([\-0-9,\.]+)', answer_field)
    return m.group(1).replace(',', '').rstrip('.') if m else None

class ServeResult(dict):
    """{rid: token list} plus a `.done` attribute: the set of rids the server
    actually finished (DONE line seen). Rids that timed out mid-generation or
    were never submitted are absent from .done — rows outside .done are
    not_run and must not count in accuracy denominators."""
    done = frozenset()


def serve_batch(jobs, parallel, gen, env_extra, gen_kwargs='', model=None, timecap=3600):
    """jobs: list of (rid, ids). Returns (ServeResult, stderr_tail).
    model: explicit pack path — callers reusing this driver (math500 etc.) must pass theirs;
    default keeps the historical GSM8K_MODEL behavior.
    timecap: wall-clock budget in seconds for the whole batch (default 3600,
    the historical hard-coded cap). Rows not finished inside the cap are
    reported via ServeResult.done, never as wrong answers."""
    env = dict(os.environ)
    env.update(env_extra)
    kv = env_extra.pop('GSM8K_KV', None)
    maxctx = env_extra.pop('GSM8K_MAXCTX', os.environ.get('GSM8K_MAXCTX', '2048'))
    cli = [EXE, '--serve', '--native', model or MODEL, '--draft', 'off',
           '--parallel', str(parallel), '--max-context', str(maxctx)]
    extra = os.environ.get('GSM8K_EXTRA_FLAGS', '')
    if extra:
        cli += extra.split()
    if kv:
        cli += ['--kv', kv]
    errf = open('/tmp/inkengine_last.stderr', 'w')
    p = gpu_lock.popen(cli,
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=errf, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    # submit all; server queues internally? No - slots limited. Submit in waves.
    outs = ServeResult()
    active = set()
    pending = list(jobs)
    submitted = {}
    done_ct = 0
    target = len(jobs)
    t0 = time.time()
    done_rids = set()
    def submit(job):
        rid, ids = job
        p.stdin.write('GENERATE %s %d %s' % (rid, gen, gen_kwargs) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()
    # initial fill
    while pending and len(active) < parallel:
        j = pending.pop(0)
        submit(j); active.add(j[0])
    while done_ct < target and time.time() - t0 < timecap:
        line = p.stdout.readline()
        if not line: break
        # rid is caller-chosen (gsm8k uses r%d, loopstress p%d, math500 m%d):
        # match the protocol shape 'T <rid> <tok>' / 'DONE <rid> ...', not a
        # hard-coded 'r' prefix — the 2026-12-03 loopstress "deadlock" was this
        # prefix filter silently discarding every DONE, leaving the batch to
        # idle out the full timecap with zero rows finished.
        if line.startswith('T '):
            parts = line.split()
            rid = parts[1]
            outs.setdefault(rid, []).append(int(parts[2]))
        elif line.startswith('DONE '):
            rid = line.split()[1]
            done_ct += 1
            done_rids.add(rid)
            active.discard(rid)
            while pending and len(active) < parallel:
                j = pending.pop(0)
                submit(j); active.add(j[0])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    try: p.wait(timeout=30)
    except Exception:
        try: p.kill()
        except Exception: pass
    err_tail = ''
    try:
        errf.close()
        err = open('/tmp/inkengine_last.stderr').read()
        err_tail = '\n'.join(err.splitlines()[-8:])
    except Exception: pass
    outs.done = frozenset(done_rids)
    if done_ct < target:
        print(f'WARNING: server ended early, {done_ct}/{target} done. Unfinished rows are scored as not_run, never as wrong answers. stderr tail:\n{err_tail}')
    return outs, err_tail

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lcd', type=float, default=0.0)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--parallel', type=int, default=8)
    ap.add_argument('--gen', type=int, default=320)
    ap.add_argument('--out', default='')
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--env', action='append', default=[],
                    help='extra env for the engine, KEY=VAL (repeatable), e.g. INK_PASSES=2 or INK_EE=0.95')
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template with this effort level '
                         '(community-comparable protocol, e.g. --chat 0.9); 0 = raw legacy format')
    ap.add_argument('--boxed', action='store_true',
                    help='use the nokeep-style boxed instruction prompt + strict/number dual scoring '
                         '(requires or implies community comparability work)')
    ap.add_argument('--timecap', type=int, default=3600,
                    help='wall-clock batch budget in seconds; rows not finished inside the cap '
                         'are excluded from accuracy as not_run (coverage reported separately)')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n: break
    jobs = []
    meta = {}
    for i, r in enumerate(rows):
        if args.boxed:
            body = r['question'] + '\n\nGive the final answer in \\boxed{}.'
        else:
            body = PROMPT_FMT.format(q=r['question'])
        prompt = chat_render(body) if chat_render else body
        ids = tok.encode(prompt)
        if len(ids) > 1024: continue
        rid = 'r%d' % i
        jobs.append((rid, ids))
        meta[rid] = gold(r['answer'])
    print(f'gsm8k eval: {len(jobs)} problems, lcd={args.lcd}, parallel={args.parallel}')
    t0 = time.time()
    env_extra = {'INK_LCD_W': str(args.lcd)} if args.lcd else {}
    for kv_pair in args.env:
        k, _, v = kv_pair.partition('=')
        if k: env_extra[k] = v
    gk = ''
    if args.temp > 0:
        gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed)
    outs, err_tail = serve_batch(jobs, args.parallel, args.gen, env_extra, gk, timecap=args.timecap)
    dt = time.time() - t0
    correct = 0
    total = 0
    total_jobs = len(meta)
    ntok = 0
    detail = []
    strict_hit = number_hit = 0
    for rid, g in meta.items():
        toks = outs.get(rid, [])
        ran = rid in outs.done
        ntok += len(toks)
        text = tok.decode(toks)
        pred = extract(text)
        if ran:
            total += 1
        ok = False
        if ran:
            # Partial output of a timed-out row is not evidence: only finished rows
            # are scored. not_run rows enter neither correct nor the accuracy denominator.
            try:
                ok = bool(pred) and g is not None and abs(float(pred) - float(g)) < 1e-4
            except (TypeError, ValueError):
                ok = False
            if args.boxed:
                # dual scoring (nokeep protocol): strict = exact numeric match of the LAST \\boxed{},
                # number = lenient single-number reading tolerant of units/separators
                import mathcheck_nokeep as mc
                from math500_eval import boxed_spans
                boxes = boxed_spans(text)
                goldn = mc.gold_number(g)
                s_ok = n_ok = False
                if boxes and goldn is not None:
                    bn = mc.number_value(boxes[-1])
                    n_ok = bn is not None and mc.same_number(bn, goldn)
                    raw = boxes[-1].strip().replace(',', '').replace('\\!', '').replace(' ', '')
                    try:
                        s_ok = abs(float(raw) - goldn) <= 1e-6 * max(1.0, abs(goldn))
                    except ValueError:
                        s_ok = False
                strict_hit += s_ok
                number_hit += n_ok
                ok = n_ok  # the community-comparable headline is the lenient number
            if ok: correct += 1
        # keep head+tail text for failure forensics (bounded; full text can be 100KB+ at gen 3072)
        detail.append({'rid': rid, 'status': 'finished' if ran else 'not_run',
                       'gold': g, 'pred': pred, 'ok': ok, 'ntok': len(toks),
                       'head': text[:400], 'tail': text[-400:]})
    acc = correct / max(1, total)
    coverage = total / max(1, total_jobs)
    crashed = sum(1 for r in detail if r['status'] == 'finished' and r['ntok'] == 0)
    crash_note = f' CRASHED_ROWS={crashed} (zero-token rows: engine died, these are NOT wrong answers)' if crashed else ''
    boxed_note = f' strict={strict_hit/max(1,total):.4f} number={number_hit/max(1,total):.4f}' if args.boxed else ''
    cov_note = f' coverage={total}/{total_jobs}={coverage:.3f}' if total < total_jobs else ''
    print(f'RESULT lcd={args.lcd} n={total} correct={correct} acc={acc:.4f}{boxed_note}{cov_note} time={dt:.0f}s tok_total={ntok} tok/s={ntok/max(1,dt):.1f}{crash_note}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'lcd': args.lcd, 'n': total, 'total_jobs': total_jobs, 'coverage': coverage,
                       'correct': correct, 'acc': acc,
                       'strict_acc': (strict_hit / max(1, total)) if args.boxed else None,
                       'number_acc': (number_hit / max(1, total)) if args.boxed else None,
                       'time_s': dt, 'tok_per_s': ntok/max(1,dt), 'stderr_tail': err_tail, 'detail': detail,
                       'protocol': {'gen': args.gen, 'temp': args.temp, 'seed': args.seed, 'parallel': args.parallel,
                                    'env': args.env, 'model': MODEL, 'chat_effort': args.chat, 'boxed': args.boxed,
                                    'timecap': args.timecap},
                       'crashed_rows': crashed}, f)

if __name__ == '__main__':
    main()
