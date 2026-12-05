#!/usr/bin/env python3
"""Floodgates untrained-mask-row probe runner + h1 verdict (INK_FG_PROBE=1).

Leg design per research/floodgates-maskrow-probe-design.md:
  - 100 requests (50 gsm8k-style math + 50 mixed code/prose), greedy, parallel 4
  - merged verify runs with INK_FG_PROBE=1: probe rows ride the verify forward
  - offline: probe argmax vs actual future tokens reconstructed from chain rows
    (stream order: the FIRST chain row with the same slot+pos AFTER the probe line)

Verdict gates (frozen in the design doc, do not move post-hoc):
  h1 < 0.36              -> CLOSED (Floodgates/LoopD family dead)
  0.36 <= h1 < 0.60      -> GRAY (layer-depth variant probe before deciding)
  h1 >= 0.60             -> ACTIVE (training evaluation, behind engram restart)
Reference: DFlash2-trained pos1 acceptance ~0.60 (60% death-line basis).

Usage: fg_probe_run.py --out /tmp/fg_probe.json [--n-math 50] [--n-mix 50] [--nd1]
       env: INK_EXE, GSM8K_MODEL
"""
import argparse, json, os, re, select, subprocess, sys, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('GSM8K_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/gsm8k_test.jsonl'

MATH_FMT = "Solve the following grade-school math problem step by step, then give the final numeric answer after '####'.\n\nProblem: {q}\n\nSolution:"
MIXED = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Describe the difference between TCP and UDP, and when you would choose each.",
]


def load_math(n):
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return [MATH_FMT.format(q=r['question']) for r in rows]


def serve_probe(prompts, out_verrow, nd1=False, gen=256, parallel=4, timecap=5400):
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_FG_PROBE'] = '1'
    env['INK_VERROW_DUMP'] = out_verrow
    if nd1:
        env['INK_SPEC_ND'] = '1'   # nd1 variant: shortest chains, cheapest probe (design-doc cost cut)
    err = open(out_verrow + '.stderr.log', 'w')
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'on',
           '--parallel', str(parallel), '--max-context', '4096']
    _gpu_lock_obj = gpu_lock.acquire()
    try:
        p = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, env=env, bufsize=0)
        t0 = time.time()
        # 2026-12-04 wedge postmortem: p.stdout.readline() blocks forever, so
        # EVERY timeout in this function (READY, per-request, timecap) was dead
        # code — a wedged shim/pool handshake produced a zero-CPU, zero-output
        # leg that held the queue hostage indefinitely (fg-probe-full burned
        # 17min before manual diagnosis). All reads now go through select() with
        # real deadlines on the RAW fd (mixing select with TextIOWrapper.readline
        # re-introduces the userspace-buffer deadlock class), and a stall produces
        # a loud exception instead of silence.
        _rbuf = b''
        def read_line(deadline_s, what):
            """One stdout line (str) with a real timeout. Returns None on timeout,
            raises if the process died or the pipe closed. Raw-fd reader, no
            hidden userspace buffering."""
            nonlocal _rbuf
            t_end = time.time() + deadline_s
            while time.time() < t_end:
                if b'\n' in _rbuf:
                    line, _rbuf = _rbuf.split(b'\n', 1)
                    return line.decode(errors='replace') + '\n'
                if p.poll() is not None:
                    raise RuntimeError('%s: engine/shim exited rc=%s (see %s)'
                                       % (what, p.returncode, out_verrow + '.stderr.log'))
                r, _, _ = select.select([p.stdout.fileno()], [], [], min(5.0, max(0.5, t_end - time.time())))
                if r:
                    chunk = os.read(p.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError('%s: stdout EOF (shim/pool dropped the session)' % what)
                    _rbuf += chunk
            return None
        while True:
            line = read_line(600 - (time.time() - t0), 'READY wait')
            if line is None:
                raise RuntimeError('READY timeout after %.0fs — shim/pool handshake wedged '
                                   '(check serve_pool.log attach/READY lines)' % (time.time() - t0))
            if line.startswith('READY '):
                break
        done = 0
        stats = []
        t_start = time.time()
        # 2026-12-04 evidence-channel fix: merged verify (the probe rows' ride) only
        # composes when n_active > 1 — the serial dispatch loop kept exactly one
        # request in flight, so the probe could NEVER produce verrow rows no matter
        # how long it ran. Dispatch is now pipelined: up to `parallel` requests in
        # flight, new ones admitted as DONEs arrive. DONE lines carry no request id
        # in solo mode, so we track counts only — the verrow rows themselves carry
        # (slot,pos,plen) provenance, which is what the offline join consumes.
        def encode_ids(prompt):
            ids = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True)
            # BatchEncoding/Encoding coercion (see below at first use for the full note)
            if hasattr(ids, 'input_ids'):
                ids = ids.input_ids
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if ids and not isinstance(ids[0], int):
                while ids and not isinstance(ids[0], int) and hasattr(ids[0], 'ids'):
                    ids = ids[0].ids
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if not ids or not isinstance(ids[0], int):
                raise RuntimeError('chat template produced non-int ids (type=%s)' % (type(ids),))
            return ids
        encoded = [encode_ids(pr) for pr in prompts]
        next_dispatch = 0
        inflight = 0
        last_progress = time.time()
        noise_budget = 6
        while done < len(prompts):
            while next_dispatch < len(prompts) and inflight < parallel:
                ids = encoded[next_dispatch]
                # solo GEN hard-pins slot 0 — concurrent solo GENs collide with
                # 'ERR BGEN: slot 0 is busy' (the 16:48 evidence-channel retry massacre).
                # GENERATE <rid> admits across all slots, which is the only way n_active > 1
                # and merged verify (the probe rows' ride) ever composes.
                p.stdin.write(('GENERATE r%d %d temperature=0 %s\n' % (next_dispatch, gen, ','.join(map(str, ids)))).encode())
                p.stdin.flush()
                next_dispatch += 1
                inflight += 1
                if next_dispatch % 10 == 0:
                    print('[fg-probe] %d/%d dispatched, %d done (%.0fs)' % (next_dispatch, len(prompts), done, time.time() - t_start), flush=True)
            line = read_line(300, 'pipelined DONE wait (done=%d inflight=%d)' % (done, inflight))
            if line is None:
                print('[fg-probe] STALL: no output in 300s with %d in flight — engine wedged, aborting' % inflight, flush=True)
                break
            last_progress = time.time()
            if line.startswith('DONE '):
                done += 1
                inflight -= 1
                stats.append({'idx': done, 'done': line.strip()})
                if done % 10 == 0:
                    print('[fg-probe] %d/%d DONE (%.0fs)' % (done, len(prompts), time.time() - t_start), flush=True)
            elif line.startswith(('ERR', 'err')):
                raise RuntimeError('engine rejected the request: %s' % line.strip())
            elif noise_budget > 0 and not line.startswith('T '):
                noise_budget -= 1
                print('[fg-probe] noise: %s' % line.strip()[:120], flush=True)
            if time.time() - t_start > timecap:
                print('[fg-probe] timecap hit at %d/%d DONE' % (done, len(prompts)), flush=True)
                break
        p.stdin.write(b'QUIT\n')
        p.stdin.flush()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
    finally:
        gpu_lock.release(_gpu_lock_obj)
    return stats


def analyze(verrow_path):
    """h1/h2: probe argmax vs actual token at the probed position, reconstructed by
    stream-order join: first subsequent chain row with same (slot, pos) gives tok."""
    probes, chains = [], []
    order = []
    for ln in open(verrow_path):
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        order.append(r)
    # stream-order join: probe -> actual token at the probed position. P1-1 fixed.
    # Key (slot, pos, plen). Correctness argument: within ONE generation, the stream reaches
    # each chain position exactly once, so the FIRST chain hit after the probe belongs to the
    # probe's own generation whenever provenance is clean. A second hit with the same full key
    # means two generations shared (slot, pos, plen) — same-length prompts on a reused slot —
    # making provenance ambiguous. probes k=1/k=2 never alias each other because their pos
    # differs, and probes vs chain rows are disjoint by the probe field; so the first hit is
    # always the own-generation one and later hits only signal ambiguity of the FIRST hit.
    # Ambiguous matches are discarded (never fabricated), counted in 'collisions'.
    # A hit with different plen is a cross-request contaminant by definition and is skipped
    # without colliding (plen disambiguates different-length prompts exactly).
    matched, unmatched, collisions = [], 0, 0
    for pi, r in enumerate(order):
        if r.get('probe') != 1:
            continue
        want = (r['slot'], r['pos'], r.get('plen'))
        hits = []
        for q in order[pi + 1:]:
            if 'i' in q and 'probe' not in q and (q['slot'], q['pos'], q.get('plen')) == want:
                hits.append(q['tok'])
                if len(hits) >= 2:
                    break
        if not hits:
            unmatched += 1
        elif len(hits) > 1:
            collisions += 1   # ambiguous provenance: discard, never fabricate a match
        else:
            matched.append({'k': r['k'], 'ok': 1 if r['argmax'] == hits[0] else 0,
                            'nd': r.get('nd'), 'pos': r['pos'], 'plen': r.get('plen')})
    by_k = {}
    for m in matched:
        by_k.setdefault(m['k'], []).append(m['ok'])
    res = {'matched': len(matched), 'unmatched': unmatched, 'collisions': collisions}
    for k, v in sorted(by_k.items()):
        res['h%d' % k] = round(sum(v) / len(v), 4)
        res['h%d_n' % k] = len(v)
    # reference: same-traffic dspark pos1 acceptance (chain rows i=1, offered only)
    off = [r for r in order if 'i' in r and 'probe' not in r and r.get('i') == 1 and r.get('draft', -1) != -1]
    if off:
        res['dspark_pos1_acc'] = round(sum(r['ok'] for r in off) / len(off), 4)
        res['dspark_pos1_n'] = len(off)
    # death-line verdict against 60% of dspark-pos1-basis 0.60 frozen threshold
    h1 = res.get('h1')
    # P1-2 minimum-evidence gate: 100 requests x gen256 yield thousands of probe rows when
    # merged verify actually runs; matched < 200 means the verify/probe pipeline barely
    # fired (config regression, starvation, or vacuous traffic) and no verdict may be drawn
    # from it — small samples must not produce ACTIVE/CLOSED either way.
    MIN_MATCHED = 200
    res['min_matched_gate'] = MIN_MATCHED
    if h1 is None:
        res['verdict'] = 'INCONCLUSIVE (no matched probes)'
    elif res['matched'] < MIN_MATCHED:
        res['verdict'] = 'INCONCLUSIVE (matched %d < min %d: insufficient probe evidence)' % (res['matched'], MIN_MATCHED)
    elif h1 < 0.36:
        res['verdict'] = 'CLOSED'
    elif h1 < 0.60:
        res['verdict'] = 'GRAY'
    else:
        res['verdict'] = 'ACTIVE'
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-math', type=int, default=50)
    ap.add_argument('--n-mix', type=int, default=50)
    ap.add_argument('--nd1', action='store_true')
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--parallel', type=int, default=4)
    args = ap.parse_args()

    prompts = load_math(args.n_math)
    mix = (MIXED * ((args.n_mix // len(MIXED)) + 1))[:args.n_mix]
    allp = prompts + mix
    verrow = args.out + '.verrow.jsonl'
    print('[fg-probe] serving %d prompts (math %d + mixed %d), nd1=%s' % (len(allp), len(prompts), len(mix), args.nd1), flush=True)
    stats = serve_probe(allp, verrow, nd1=args.nd1, gen=args.gen, parallel=args.parallel)
    print('[fg-probe] witness: %d/%d requests DONE' % (sum(1 for s in stats if 'done' in s), len(allp)), flush=True)
    res = analyze(verrow) if os.path.exists(verrow) else {'verdict': 'INCONCLUSIVE (no verrow file)'}
    res['requests_done'] = sum(1 for s in stats if 'done' in s)
    res['requests_total'] = len(allp)
    res['nd1'] = args.nd1
    res['verrow'] = verrow
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('[fg-probe] h1 verdict: %s' % json.dumps(res), flush=True)
    # P2 witness-evidence alignment: the completion witness (DONE count) does not cover
    # probe evidence quality; surface it in the same log so a coverage-passed but
    # evidence-starved leg is visibly distinguishable from a real verdict.
    print('[fg-probe] evidence: matched=%s unmatched=%s collisions=%s gate=%s'
          % (res.get('matched'), res.get('unmatched'), res.get('collisions'), res.get('min_matched_gate')), flush=True)


if __name__ == '__main__':
    main()
