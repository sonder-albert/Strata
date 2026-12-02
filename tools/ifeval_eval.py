"""IFEval strict instruction-following eval through strata-inkling --serve.

Tier-2 bench item (bench-coverage-plan). Uses the vendored google-research
instruction_following_eval checker (bench-data/ifeval-checker/) — strict
prompt-level accuracy: every instruction in the row must pass.

Usage: ifeval_eval.py [--n 0=all] [--parallel 4] [--gen 1280] [--out /tmp/ifeval.json]
"""
import argparse, json, os, subprocess, sys, time

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('IFEVAL_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
DATA = '/Users/sonder/dageno-modelbench/bench-data/ifeval_input_data.jsonl'
sys.path.insert(0, '/Users/sonder/dageno-modelbench/bench-data/ifeval-checker')

def serve_batch(jobs, parallel, gen):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    cli = [EXE, '--serve', '--native', MODEL, '--draft', 'off',
           '--parallel', str(parallel), '--max-context', '4096']
    p = gpu_lock.popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=open('/tmp/inkengine_ifeval.stderr', 'w'), text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            print('NO-READY'); sys.exit(1)
        if line.startswith('READY '):
            break
    outs, active, pending = {}, set(), list(jobs)
    done_ct = 0
    def submit(j):
        rid, ids = j
        p.stdin.write('GENERATE %s %d temperature=0 seed=1 %s\n' % (rid, gen, ','.join(map(str, ids))))
        p.stdin.flush()
    while pending and len(active) < parallel:
        j = pending.pop(0); submit(j); active.add(j[0])
    tstart = time.time()
    while done_ct < len(jobs) and time.time() - tstart < 21600:
        line = p.stdout.readline()
        if not line: break
        parts = line.split()
        if not parts: continue
        if parts[0] == 'T' and len(parts) >= 3:
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == 'DONE' and len(parts) >= 2:
            done_ct += 1
            active.discard(parts[1])
            while pending and len(active) < parallel:
                j = pending.pop(0); submit(j); active.add(j[0])
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        try: p.kill()
        except Exception: pass
    return outs, time.time() - tstart

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='0 = all 541')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--gen', type=int, default=1280)
    ap.add_argument('--out', default='/tmp/ifeval.json')
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render prompts via Inkling chat template (canonical chat-tuned protocol); 0 = legacy raw')
    args = ap.parse_args()

    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    from instruction_following_eval import instructions_registry
    tok = AutoTokenizer.from_pretrained(TOKD)

    chat_render = None
    if args.chat > 0:
        import inkling_template
        def chat_render(q):
            return (inkling_template.render([{'role': 'user', 'content': q}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_THINKING)

    rows = [json.loads(l) for l in open(DATA)]
    if args.n:
        rows = rows[:args.n]
    print('ifeval: %d rows' % len(rows))

    jobs = []
    for i, r in enumerate(rows):
        # Inkling chat-ish raw prompt: instructions are the entire point, no extra wrapper
        qtext = r['prompt']
        ids = tok.encode(chat_render(qtext) if chat_render is not None else qtext + '\n\n')
        jobs.append(('if%d' % i, ids))

    outs, elapsed = serve_batch(jobs, args.parallel, args.gen)

    strict_pass = inst_total = inst_pass = 0
    details = []
    for i, r in enumerate(rows):
        text = tok.decode(outs.get('if%d' % i, []))
        row_ok = True
        for k, iid in enumerate(r['instruction_id_list']):
            cls = instructions_registry.INSTRUCTION_DICT[iid]
            inst = cls(iid)
            kw = ((r.get('kwargs') or []) + [{}])[k] or {}
            inst.build_description(**{kk: vv for kk, vv in kw.items() if vv is not None})
            ok = bool(inst.check_following(text))
            inst_total += 1
            inst_pass += 1 if ok else 0
            row_ok = row_ok and ok
        strict_pass += 1 if row_ok else 0
        details.append({'i': i, 'ok': row_ok, 'text_head': text[:80]})

    total = len(rows)
    acc = strict_pass / max(1, total)
    inst_acc = inst_pass / max(1, inst_total)
    print('ifeval strict prompt-level: %.4f (%d/%d); instruction-level: %.4f (%d/%d); elapsed %.0fs' % (
        acc, strict_pass, total, inst_acc, inst_pass, inst_total, elapsed))
    with open(args.out, 'w') as f:
        json.dump({'bench': 'ifeval', 'n': total, 'strict_acc': acc, 'inst_acc': inst_acc,
                   'strict_pass': strict_pass, 'model': MODEL, 'gen': args.gen,
                   'elapsed': elapsed, 'details': details[:100]}, f, indent=1)
    print('written:', args.out)

if __name__ == '__main__':
    main()
