#!/usr/bin/env python3
"""P0 discriminator probe: official MTP draft vs distilled draft in OUR engine.

Design (wave53-draftalign.md P0, dspark-acceptance-gap-analysis.md 2026-12-04):
  Same production trunk (sq10.strata), greedy spec decode, same traffic, two legs:
    leg "distilled" : --dspark kaggle-out/inkling-dspark-distill/mtp_ft.safetensors
    leg "official"  : --dspark hf-orig/mtp.safetensors (official bundled MTP)
  The --dspark external-safetensors override replaces the embedded draft at load
  time (ink_gguf_loader.h: external dspark_file populates dspark_tensors; BF16
  unquantized in both legs -> ingestion-path-neutral comparison).

Verdict gates (frozen pre-run — do not move post-hoc). Reference frame: vllm PR
#69028 measured the SAME official MTP at mean acceptance length 3.58 (GSM8K T0,
GB200); the model card family number is 3.52. wave53's 4.2/4.64 reference was
DFlash2-weights-on-nanoattention and does NOT apply to the MTP drafter our engine
implements — the same-family gate is the MTP band:
  official mean_step >= 3.2 AND pos1 >= 0.75  -> ENGINE-CLEAN: draft quality is a
      distill/repack-chain problem; proceed to P1 tap audit of the DISTILL chain.
  official mean_step < 2.6                     -> ENGINE-FAULTY: stop all draft
      training; the defect is in OUR tap/verify/draft path. Training would bake it in.
  [2.6, 3.2)                                   -> GRAY: partial engine fault or
      alignment-object mismatch (SQ10 trunk); inspect depth profile before deciding.
Chain length is pinned with INK_SPEC_ND=7 for vllm comparability.

Byte-identity: greedy spec decode is lossless => committed token streams MUST be
identical across legs (same trunk). Divergence = correctness bug in the verify
path, reported as such (same protocol as dspark_speedab.py).

Acceptance metrics come from the INK_VERROW_DUMP jsonl (chain rows keyed
(slot,pos,i)) PLUS the DONE-line drafts_accepted/drafts_offered counters.
mean_step = mean(drafts_accepted)/cycle + 1 (tokens/step, vllm-comparable).

Usage:
  python3 dflash2_official_probe.py --out /tmp/dflash2_p0.json [--n-per-class 2] [--gen 300]
  env: INK_EXE, GSM8K_MODEL (trunk), DSPARK_DISTILLED, DSPARK_OFFICIAL
  MUST run under gpu_lock (gpurun.py wrapper) — GPU is shared with the eval queue.
"""
import argparse, json, os, select, subprocess, sys, tempfile, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DSPARK_DISTILLED = os.environ.get('DSPARK_DISTILLED', '/Users/sonder/dageno-modelbench/kaggle-out/inkling-dspark-distill/mtp_ft.safetensors')
DSPARK_OFFICIAL = os.environ.get('DSPARK_OFFICIAL', '/Users/sonder/dageno-modelbench/hf-orig/mtp.safetensors')

# production-style traffic: math reasoning / code / prose (mirrors dspark_speedab + fg_probe)
PROMPT_CLASSES = [
    ('math', "Solve step by step: A train travels 120 km in 1.5 hours, then 80 km in 45 minutes. What is its average speed for the whole journey? "),
    ('math2', "A store sells apples for $2 each. If you buy more than 10 apples, you get a 20% discount on the total. How much do 25 apples cost? Show your reasoning step by step."),
    ('code', "Write a Python implementation of binary search with detailed comments. "),
    ('code2', "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices."),
    ('prose', "Write a very detailed essay about the history of mathematics. "),
]


def serve_leg(model, dspark_path, jobs, verrow_path, parallel=4, max_ctx=4096, timecap=3000, env_overlay=None):
    """Run one leg. jobs = [(rid, ids, gen)]; returns dict with per-request meta,
    committed token streams, verrow path, and engine stderr witness."""
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_VERROW_DUMP'] = verrow_path
    env['INK_SPEC_ND'] = '7'   # pin chain length for vllm comparability (EMAK off by default)
    if env_overlay:
        env.update(env_overlay)
    if os.path.exists(verrow_path):
        os.remove(verrow_path)
    cli = [EXE, '--serve', '--native', model, '--draft', 'on',
           '--parallel', str(parallel), '--max-context', str(max_ctx)]
    if dspark_path:
        cli += ['--dspark', dspark_path]
    errlog = tempfile.NamedTemporaryFile(mode='w+', prefix='dflash2p0_stderr_', suffix='.log', delete=False)
    _gpu_lock_obj = gpu_lock.acquire()
    try:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=errlog, env=env, bufsize=0)
        # raw-fd select reader: text-mode readline() blocks forever and makes every
        # timeout dead code (the 2026-12-04 fg-probe wedge class). No userspace buffer
        # mixing: we own the buffering here.
        _rbuf = b''
        def read_line(deadline_s, what):
            nonlocal _rbuf
            t_end = time.time() + deadline_s
            while time.time() < t_end:
                if b'\n' in _rbuf:
                    ln, _rbuf = _rbuf.split(b'\n', 1)
                    return ln.decode(errors='replace') + '\n'
                if p.poll() is not None:
                    return ''
                r, _, _ = select.select([p.stdout.fileno()], [], [], min(5.0, max(0.5, t_end - time.time())))
                if r:
                    chunk = os.read(p.stdout.fileno(), 65536)
                    if not chunk:
                        return ''
                    _rbuf += chunk
            return None
        t0 = time.time()
        ready = False
        while time.time() - t0 < 900:
            line = read_line(900 - (time.time() - t0), 'READY')
            if line in (None, ''):
                break
            if line.startswith('READY '):
                ready = True
                break
        if not ready:
            p.kill()
            return None
        outs, meta, act = {}, {}, set()
        pend = list(jobs)
        def submit(j):
            rid, ids, gen = j
            p.stdin.write(('GENERATE %s %d temperature=0 seed=99 %s\n' % (rid, gen, ','.join(map(str, ids)))).encode())
            p.stdin.flush()
        while pend and len(act) < parallel:
            j = pend.pop(0); submit(j); act.add(j[0])
        tstart = time.time()
        done = 0
        while done < len(jobs) and time.time() - tstart < timecap:
            line = read_line(timecap - (time.time() - tstart), 'decode')
            if line in (None, ''):
                break
            parts = line.split()
            if parts and parts[0] == 'T':
                outs.setdefault(parts[1], []).append(int(parts[2]))
            elif parts and parts[0] == 'DONE' and len(parts) >= 9:
                rid = parts[1]
                try:
                    meta[rid] = {
                        'generated': int(parts[2]), 'dec_ms': float(parts[5]),
                        'accepted': int(parts[7]), 'offered': int(parts[8]),
                    }
                except Exception:
                    meta[rid] = {'parse_fail': line.strip()[:100]}
                done += 1
                act.discard(rid)
                while pend and len(act) < parallel:
                    j = pend.pop(0); submit(j); act.add(j[0])
        try:
            p.stdin.write(b'QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
        except Exception:
            p.kill()
    finally:
        gpu_lock.release(_gpu_lock_obj)
    witness = ''
    try:
        errlog.flush(); errlog.seek(0); witness = errlog.read(); errlog.close()
    except Exception:
        pass
    return {'tokens': outs, 'meta': meta, 'stderr_tail': witness[-3000:], 'verrow': verrow_path}


def verrow_acc_by_depth(path):
    """Per-depth acceptance + TRUE chain reconstruction (no independence assumption).

    Row semantics (ink_serve.h merged-verify emission): each row is (slot,pos,i)
    with i the chain depth (0 = first draft after anchor, pos = cur_pos + i),
    draft = offered draft token or -1 for the anchor/bonus row. Within one verify
    cycle the rows for a slot are contiguous with i and pos incrementing together;
    a new cycle starts when that contiguity breaks. mean_step = 1 + mean(run) where
    run = consecutive accepted offered-drafts from i=0. Validated against
    research/dcut/verrow.jsonl: reproduces the i3-zero hard wall and run histogram.
    """
    rows = []
    try:
        for ln in open(path):
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if 'i' not in r or 'probe' in r:
                continue
            rows.append((r['slot'], r['pos'], r['i'], r['ok'], r.get('draft', -1)))
    except FileNotFoundError:
        return {}
    # per-depth acceptance over offered drafts only
    acc, n = {}, {}
    for slot, pos, i, ok, draft in rows:
        if draft == -1:
            continue
        acc[i] = acc.get(i, 0) + (1 if ok else 0)
        n[i] = n.get(i, 0) + 1
    # chain reconstruction per slot
    cycles, cur = [], {}
    for row in rows:
        slot, pos, i = row[0], row[1], row[2]
        if slot in cur and cur[slot] and i == cur[slot][-1][2] + 1 and pos == cur[slot][-1][1] + 1:
            cur[slot].append(row)
        else:
            if slot in cur and cur[slot]:
                cycles.append(cur[slot])
            cur[slot] = [row]
    for slot in cur:
        if cur[slot]:
            cycles.append(cur[slot])
    runs = []
    for cyc in cycles:
        chain = sorted((r for r in cyc if r[4] != -1), key=lambda r: r[2])
        if not chain:
            continue
        run = 0
        for r in chain:
            if r[3]:
                run += 1
            else:
                break
        runs.append(run)
    out = {i: {'acc': round(acc[i] / n[i], 4), 'n': n[i]} for i in sorted(acc)}
    if runs:
        mean_run = sum(runs) / len(runs)
        out['mean_accepted_run'] = round(mean_run, 3)
        out['mean_step'] = round(1.0 + mean_run, 3)
        out['cycles'] = len(runs)
        out['run_hist'] = {str(k): runs.count(k) for k in sorted(set(runs))}
    return out


def leg_metrics(leg):
    meta = leg['meta']
    tot_acc = sum(m.get('accepted', 0) for m in meta.values())
    tot_off = sum(m.get('offered', 0) for m in meta.values())
    gen = sum(m.get('generated', 0) for m in meta.values())
    dec_ms = sum(m.get('dec_ms', 0.0) for m in meta.values())
    # acceptance length per DFlash2/vllm definition: completion tokens / verify steps.
    # verify steps per request ~= offered/nd_chain is not directly visible; use the
    # counters' own ratio plus verrow depth distribution for the canonical metrics:
    out = {
        'requests': len(meta),
        'drafts_accepted': tot_acc,
        'drafts_offered': tot_off,
        'acc_rate_offered': round(tot_acc / tot_off, 4) if tot_off else None,
        'generated_tokens': gen,
        'tokens_per_sec': round(gen / (dec_ms / 1000.0), 2) if dec_ms else None,
        'acc_by_depth': verrow_acc_by_depth(leg['verrow']),
    }
    # pos1 = depth-index-0 offered acceptance (first draft position after anchor)
    d0 = out['acc_by_depth'].get(0)
    if isinstance(d0, dict):
        out['pos1_acc'] = d0['acc']
    # canonical mean_step: 1 + mean accepted run, TRUE chain reconstruction
    if 'mean_step' in out['acc_by_depth']:
        out['mean_step'] = out['acc_by_depth']['mean_step']
        out['mean_accepted_run'] = out['acc_by_depth']['mean_accepted_run']
        out['cycles'] = out['acc_by_depth']['cycles']
        out['run_hist'] = out['acc_by_depth']['run_hist']
        out['acc_by_depth'] = {k: v for k, v in out['acc_by_depth'].items() if isinstance(k, int)}
    return out


def byte_identity(a, b):
    """Compare committed token streams rid by rid (same rids in both legs)."""
    common = sorted(set(a) & set(b))
    report = {}
    for rid in common:
        ta, tb = a[rid], b[rid]
        n = min(len(ta), len(tb))
        div = next((k for k in range(n) if ta[k] != tb[k]), None)
        report[rid] = {'len_a': len(ta), 'len_b': len(tb), 'first_divergence': div}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-rounds', type=int, default=2, help='rounds of the 5-prompt class set')
    ap.add_argument('--gen', type=int, default=300)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--legs', default='D0,D1,O1', help='comma subset of D0,D1,O1,O0 (or legacy distilled,official,embedded)')
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)

    jobs = []
    for rnd in range(args.n_rounds):
        for name, text in PROMPT_CLASSES:
            ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True)
            # BatchEncoding coercion (transformers returns Encoding objects, not ints —
            # same bug class as the fg-probe silent wedge of 2026-12-04)
            if hasattr(ids, 'input_ids'):
                ids = ids.input_ids
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if ids and not isinstance(ids[0], int):
                while ids and not isinstance(ids[0], int) and hasattr(ids[0], 'ids'):
                    ids = ids[0].ids
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
            if not ids or not isinstance(ids[0], int):
                raise RuntimeError('chat template produced non-int ids for %s' % name)
            jobs.append(('r%d_%s' % (rnd, name), ids, args.gen))

    # three-arm rope design (research/dspark-rope-alignment-design.md §3):
    #   D0 distilled+current-rope (baseline), D1 distilled+rope+1 (sensitivity control),
    #   O1 official+rope+1 (discriminator), O0 official+current (optional 4th arm).
    # env_overlay rides the per-leg engine env so INK_DSPARK_ROPE_PLUS1 flips the
    # Metal/CPU/CUDA rope bias for exactly one leg.
    leg_specs = {
        'D0': (DSPARK_DISTILLED, {}),
        'D1': (DSPARK_DISTILLED, {'INK_DSPARK_ROPE_PLUS1': '1'}),
        'O1': (DSPARK_OFFICIAL,  {'INK_DSPARK_ROPE_PLUS1': '1'}),
        'O0': (DSPARK_OFFICIAL,  {}),
        # legacy aliases kept so old dropfiles don't silently no-op
        'distilled': (DSPARK_DISTILLED, {}),
        'official': (DSPARK_OFFICIAL, {}),
        'embedded': (None, {}),
    }
    result = {'model': MODEL, 'gen': args.gen, 'parallel': args.parallel, 'legs': {}}
    for legname in [x for x in args.legs.split(',') if x in leg_specs]:
        dsp, overlay = leg_specs[legname]
        if dsp and not os.path.exists(dsp):
            result['legs'][legname] = {'error': 'dspark file missing: ' + dsp}
            continue
        verrow = args.out + '.%s.verrow.jsonl' % legname
        print('== leg %s (dspark=%s, env_overlay=%s) ==' % (legname, dsp or 'embedded', overlay or '{}'), flush=True)
        leg = serve_leg(MODEL, dsp, jobs, verrow, parallel=args.parallel, env_overlay=overlay)
        if leg is None:
            result['legs'][legname] = {'error': 'engine no-ready'}
            continue
        leg['metrics'] = leg_metrics(leg)
        result['legs'][legname] = {
            'metrics': leg['metrics'], 'meta': leg['meta'],
            'tokens': {k: v for k, v in leg['tokens'].items()},
            'stderr_tail': leg['stderr_tail'], 'verrow': verrow,
        }

    # byte-identity across the first two legs that produced tokens
    done_legs = [l for l in result['legs'] if 'tokens' in result['legs'][l]]
    if len(done_legs) >= 2:
        a, b = done_legs[0], done_legs[1]
        result['byte_identity'] = {
            'legs': [a, b],
            'per_request': byte_identity(result['legs'][a]['tokens'], result['legs'][b]['tokens']),
        }

    # frozen verdict gates (rope three-arm matrix, design doc §3 — supersedes the
    # single-arm version: O1 is the discriminator, D1-D0 measures rope sensitivity,
    # thresholds frozen at mean_step 3.2/2.6, pos1 0.75 — unchanged from pre-rope gates)
    o1 = result['legs'].get('O1', {}).get('metrics', {})
    d0 = result['legs'].get('D0', {}).get('metrics', {})
    d1 = result['legs'].get('D1', {}).get('metrics', {})
    ms_o1, p1_o1 = o1.get('mean_step'), o1.get('pos1_acc')
    ms_d0, ms_d1 = d0.get('mean_step'), d1.get('mean_step')
    if ms_o1 is None:
        verdict = 'INCONCLUSIVE (O1 leg missing)'
    elif ms_o1 >= 3.2 and ms_d0 is not None and ms_d0 >= 3.2:
        verdict = 'VACUITY-CHECK: O1 and D0 both >=3.2 contradicts prior measurements — inspect stderr witness lines before trusting anything'
    elif ms_o1 >= 3.2 and (p1_o1 or 0) >= 0.75:
        verdict = ('ENGINE-CLEAN: official draft hits reference acceptance under its native rope semantics '
                   '(mean_step %.2f); defect is in the distill/data chain -> retrain with v2 payload, '
                   'rope permanent switch rides that retrain' % ms_o1)
    elif ms_o1 < 2.6:
        if ms_d1 is not None and ms_d0 is not None and ms_d1 < 0.7 * ms_d0:
            verdict = ('ENGINE-FAULTY candidate (rope-sensitive: D1 %.2f << D0 %.2f, O1 %.2f still collapses '
                       'with rope excluded) — audit engine tap/verify path at P0' % (ms_d1, ms_d0, ms_o1))
        else:
            verdict = ('ENGINE-FAULTY strong (rope-insensitive: D1 %.2f ~ D0 %.2f; O1 %.2f collapses even in '
                       'native semantics) — engine tap/verify defect confirmed' % (ms_d1 or -1, ms_d0 or -1, ms_o1))
    else:
        verdict = ('GRAY: O1 mean_step %.2f in [2.6, 3.2) — partial engine fault or SQ10-alignment-object '
                   'mismatch; inspect depth profile' % ms_o1)
    result['verdict'] = verdict
    result['gate'] = {'engine_clean': 'mean_step>=3.2 and pos1>=0.75 (MTP frame: vllm 3.58 / card 3.52)',
                      'engine_faulty': 'mean_step<2.6',
                      'note': 'mean_step = 1 + mean accepted run from TRUE chain reconstruction on verrow rows; INK_SPEC_ND pinned to 7'}
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps({'verdict': verdict,
                      'O1': {k: o1.get(k) for k in ('mean_step', 'pos1_acc', 'acc_rate_offered', 'tokens_per_sec')},
                      'D0': {k: d0.get(k) for k in ('mean_step', 'pos1_acc', 'acc_rate_offered', 'tokens_per_sec')},
                      'D1': {k: d1.get(k) for k in ('mean_step', 'pos1_acc', 'acc_rate_offered', 'tokens_per_sec')}}, indent=1))


if __name__ == '__main__':
    main()
