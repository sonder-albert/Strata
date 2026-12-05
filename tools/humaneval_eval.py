"""HumanEval pass@1 eval through strata-inkling --serve.
Completion-only generation, stop at first def/class after the signature or EOS.
Execution check: compile + run the generated function body with test cases."""
import os, subprocess, sys, time, json, re, argparse, tempfile

import gpu_lock

EXE = os.environ.get('INK_EXE', '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('HUMANEVAL_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
DATA = '/Users/sonder/dageno-modelbench/bench-data/humaneval.jsonl'

def serve_batch(jobs, parallel, gen, env_extra, gen_kwargs=''):
    env = dict(os.environ)
    env.update(env_extra)
    p = gpu_lock.popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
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
        p.stdin.write('GENERATE %s %d %s' % (rid, gen, gen_kwargs) + ','.join(map(str, ids)) + '\n')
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

def strip_fences(text):
    import re as _re
    m = _re.search(r'```(?:python)?\n(.*?)```', text, _re.S)
    return m.group(1) if m else text

def truncate_completion(prompt, completion):
    """Standard humaneval truncation: cut at first line starting a new def/class or 'if __name__'"""
    lines = completion.splitlines()
    out = []
    for ln in lines:
        if re.match(r'^(def |class |if __name__|# Example|>>> )', ln):
            break
        out.append(ln)
    return '\n'.join(out)

def extract_chat_code(text):
    """Canonical-protocol extraction for chat-mode generations.
    The model may emit think/prose wrappers, markdown fences, or bare code. Order:
    1. fenced ```python block (preferred — the instruction says only code, models comply with fences anyway)
    2. bare code starting at the first 'def '/'import '/'from ' line (signature-first implementations)
    3. fall back to the raw text (scoring will fail honestly if it is prose)"""
    # strip think/reasoning wrapper segments wholesale
    t = re.sub(r'<\|content_thinking\|>.*?<\|end_message\|>', '', text, flags=re.S)
    t = re.sub(r'</?answer[^>]*>', '', t)
    # strip residual special tokens (<|end_message|>, <|content_model_end_sampling|> etc).
    # q49 forensic (2026-12-01): the answer segment's terminator rides on the same line as
    # the final code statement (`return False<|end_message|>...`), producing invalid syntax
    # in every compile-executed candidate — pass@1 0/164 was a HARNESS artifact, the raw
    # generations were correct implementations. Any inline special token contaminates the
    # compile step, so all of them must go before extraction.
    t = re.sub(r'<\|[^>]+\|>', '', t)
    m = re.search(r'```(?:python)?\s*\n(.*?)```', t, re.S)
    if m:
        return m.group(1)
    lines = t.splitlines()
    for i, ln in enumerate(lines):
        if re.match(r'^(def |import |from |class |@)', ln):
            return '\n'.join(lines[i:])
    return t

def truncate_chat_completion(code, entry_point):
    """Cut a chat-mode implementation at the end of the first function.
    The humaneval truncation rule (cut at first def/class) is designed for raw-mode
    continuations where the signature lives in the prompt. In chat mode the model
    restates the full implementation, so the FIRST `def <entry_point>` is the
    implementation itself and must be kept — truncation applies from the NEXT
    top-level def/class/if __name__ onward."""
    lines = code.splitlines()
    out = []
    seen_entry = False
    for ln in lines:
        is_entry_def = re.match(r'^def ' + re.escape(entry_point) + r'\b', ln)
        if is_entry_def and not seen_entry:
            seen_entry = True
            out.append(ln)
            continue
        if seen_entry and re.match(r'^(def |class |if __name__|# Example|>>> )', ln):
            break
        if not seen_entry and re.match(r'^(class |if __name__)', ln):
            break
        out.append(ln)
    return '\n'.join(out)

def check_candidate(task, completion_text, chat_mode=False):
    """Run the canonical solution harness. Raw mode: prompt+completion+test;
    chat mode: the answer IS the full implementation (signature was shown in the user msg)."""
    if chat_mode:
        # if the extracted implementation restates the signature, use it standalone;
        # otherwise prepend the humaneval prompt (signature+docstring) so body-only
        # continuations still form a complete module.
        if re.search(r'^def ' + re.escape(task['entry_point']), completion_text, re.M):
            # restated-signature answers are used standalone, but the harness prompt carries
            # module-level imports (e.g. `from typing import List`) that annotations reference.
            # Dedupe import lines already present in the completion to avoid harmless repeats.
            head_lines = []
            for ln in task['prompt'].splitlines():
                if re.match(r'^(import |from )', ln) and ln.strip() not in completion_text:
                    head_lines.append(ln)
            body = ('\n'.join(head_lines) + '\n' if head_lines else '') + completion_text
        else:
            body = task['prompt'] + completion_text
    else:
        body = task['prompt'] + completion_text
    full = body + '\n' + task['test'] + f"\ncheck({task['entry_point']})\n"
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
    ap.add_argument('--chat', type=float, default=0.0, metavar='EFFORT',
                    help='render via official chat template at this effort (canonical-protocol comparability)')
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    rows = []
    with open(DATA) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n: break
    chat_render = None
    if args.chat > 0:
        import sys as _s
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import inkling_template
        def chat_render(body):
            return (inkling_template.render([{'role': 'user', 'content': body}], args.chat)
                    + inkling_template.MESSAGE_MODEL + inkling_template.CONTENT_TEXT)
    jobs = []
    meta = {}
    for i, r in enumerate(rows):
        # prompt the model with the signature+docstring, completion continues
        prompt = r['prompt'] if not chat_render else chat_render(
            "Complete this Python function. Return ONLY the implementation code, no explanation, no markdown fences.\n\n" + r['prompt'])
        ids = tok.encode(prompt)
        if len(ids) > 1200: continue
        rid = 'r%d' % i
        jobs.append((rid, ids))
        meta[rid] = r
    print(f'humaneval eval: {len(jobs)} tasks, lcd={args.lcd}, parallel={args.parallel}')
    t0 = time.time()
    env_extra = {'INK_LCD_W': str(args.lcd)} if args.lcd else {}
    gk = ''
    if args.temp > 0:
        gk = 'temperature=%.3f seed=%d ' % (args.temp, args.seed)
    outs = serve_batch(jobs, args.parallel, args.gen, env_extra, gk)
    dt = time.time() - t0
    passed = 0
    total = 0
    detail = []
    for rid, task in meta.items():
        toks = outs.get(rid, [])
        text = tok.decode(toks)
        if chat_render:
            extracted = extract_chat_code(text)
            comp = truncate_chat_completion(extracted, task['entry_point'])
        else:
            comp = truncate_completion(task['prompt'], text)
        total += 1
        ok = check_candidate(task, comp, chat_mode=bool(chat_render))
        if ok: passed += 1
        detail.append({'rid': rid, 'task_id': task['task_id'], 'ok': ok, 'ntok': len(toks)})
    acc = passed / max(1, total)
    print(f'RESULT lcd={args.lcd} n={total} passed={passed} pass@1={acc:.4f} time={dt:.0f}s')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'lcd': args.lcd, 'n': total, 'passed': passed, 'pass1': acc, 'time_s': dt, 'detail': detail}, f)

if __name__ == '__main__':
    main()
