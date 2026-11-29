"""HumanEval pass@1 eval through strata-inkling --serve.
Completion-only generation, stop at first def/class after the signature or EOS.
Execution check: compile + run the generated function body with test cases."""
import os, subprocess, sys, time, json, re, argparse, tempfile

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/humaneval.jsonl'

def serve_batch(jobs, parallel, gen, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', str(parallel), '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line: break
    outs = {}
    active = set()
    pending = list(jobs)
    done_ct = 0
    target = len(jobs)
    t0 = time.time()
    def submit(job):
        rid, ids = job
        p.stdin.write('GENERATE %s %d ' % (rid, gen) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()
    while pending and len(active) < parallel:
        j = pending.pop(0); submit(j); active.add(j[0])
    while done_ct < target and time.time() - t0 < 3600:
        line = p.stdout.readline()
        if not line: break
        if line.startswith('T r'):
            parts = line.split()
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif line.startswith('DONE r'):
            rid = line.split()[1]
            done_ct += 1
            active.discard(rid)
            while pending and len(active) < parallel:
                j = pending.pop(0); submit(j); active.add(j[0])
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
        err = p.stderr.read() if p.stderr else ''
        err_tail = '\n'.join(err.splitlines()[-8:])
    except Exception: pass
    if done_ct < target:
        print(f'WARNING: server ended early, {done_ct}/{target} done. stderr tail:\n{err_tail}')
    return outs

def truncate_completion(prompt, completion):
    """Standard humaneval truncation: cut at first line starting a new def/class or 'if __name__'"""
    lines = completion.splitlines()
    out = []
    for ln in lines:
        if re.match(r'^(def |class |if __name__|# Example|>>> )', ln):
            break
        out.append(ln)
    return '\n'.join(out)

def check_candidate(task, completion_text):
    """Run the canonical solution harness: prompt + completion + test."""
    full = task['prompt'] + completion_text + '\n' + task['test'] + f"\ncheck({task['entry_point']})\n"
    full = full.replace(f"def check(candidate):", "def check(candidate):")
    # humaneval test uses 'candidate' param name
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(full)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], timeout=15, capture_output=True)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try: os.unlink(path)
        except: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lcd', type=float, default=0.0)
    ap.add_argument('--n', type=int, default=164)
    ap.add_argument('--parallel', type=int, default=8)
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n: break
    jobs = []
    meta = {}
    for i, r in enumerate(rows):
        # prompt the model with the signature+docstring, completion continues
        prompt = r['prompt']
        ids = tok.encode(prompt)
        if len(ids) > 1200: continue
        rid = 'r%d' % i
        jobs.append((rid, ids))
        meta[rid] = r
    print(f'humaneval eval: {len(jobs)} tasks, lcd={args.lcd}, parallel={args.parallel}')
    t0 = time.time()
    env_extra = {'INK_LCD_W': str(args.lcd)} if args.lcd else {}
    outs = serve_batch(jobs, args.parallel, args.gen, env_extra)
    dt = time.time() - t0
    passed = 0
    total = 0
    detail = []
    for rid, task in meta.items():
        toks = outs.get(rid, [])
        text = tok.decode(toks)
        comp = truncate_completion(task['prompt'], text)
        total += 1
        ok = check_candidate(task, comp)
        if ok: passed += 1
        detail.append({'rid': rid, 'task_id': task['task_id'], 'ok': ok, 'ntok': len(toks)})
    acc = passed / max(1, total)
    print(f'RESULT lcd={args.lcd} n={total} passed={passed} pass@1={acc:.4f} time={dt:.0f}s')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'lcd': args.lcd, 'n': total, 'passed': passed, 'pass1': acc, 'time_s': dt, 'detail': detail}, f)

if __name__ == '__main__':
    main()
