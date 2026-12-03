#!/usr/bin/env python3
"""run9 auto-ignition watcher.

Phase 1 (verdict): poll eval outputs of the dimuon-vs-adam packs until the two
dimuon converged endpoints (lo-step28, mid-step28) and the adam-control
reference (step24 preferred, step20 fallback) all have coverage-complete
gsm8k + loopstress jsons. Apply the decision rule documented in
RUN9-LAUNCH-PREP.md (evidence-locked, recorded in the decision file):
    dimuon wins iff acc_dimuon >= acc_adam + 0.02  (2pp margin on converged
    endpoints) AND dimuon loop-any rate not worse than adam's.
    lr choice for dimuon: whichever arm carried the winning accuracy
    (lo=3e-4, mid=1e-3); tie -> lo (safer spectral step).
    else adam (lr 1e-4, run7a-verbatim control arm).
Then launch train_run9.py in a screen session.

Phase 2 (first-mile): watch the run9 train log; abort = think_tok_mean < 400
at any step >= 1 (run7 length-collapse signature, RUN9-LAUNCH-PREP abort rule).
On abort: kill the screen, write decision file, osascript-notify the user.

Log: /tmp/run9_watcher.log   Decision evidence: RUN9-DECISION.json in this dir.
Never re-launches after firing; remove the DONE marker manually to re-arm.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = '/tmp/run9_watcher.log'
DONE = '/tmp/run9_done'
DECISION = os.path.join(HERE, 'RUN9-DECISION.json')
STATE = '/tmp/eval_orch_state.json'
MB = '/Users/sonder/dageno-modelbench'
PYT = os.path.expanduser('~/dageno-modelbench/tinker-prime/.venv/bin/python')

# adam reference: run8-adam-control-step24/20 preferred when those packs land
# (engine-free windows only on this 32GB machine); run7a-adam-step24 is the
# fallback reference per WATCHER-AND-HARVEST-FIX.md CORRECTION 10:05 — confound
# (run7a is a slightly different training line) is recorded in the decision file.
ADAM_ARMS = {'step24': ['run8-adam-control-step24', 'run7-run7a-adam-step24'],
             'step20': ['run8-adam-control-step20', 'run7-run7a-adam-step20']}
DIMUON = {'lo': ('run8-dimuon-lo-step28', 3e-4), 'mid': ('run8-dimuon-mid-step28', 1e-3)}

def log(*a):
    line = time.strftime('[%m-%d %H:%M:%S]') + ' ' + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def notify(title, msg):
    try:
        subprocess.run(['osascript', '-e',
            f'display notification "{msg}" with title "{title}" sound name "Glass"'],
            capture_output=True, timeout=10)
    except Exception:
        pass

def load_rows(path):
    try:
        d = json.load(open(path))
    except Exception:
        return None
    return d

def gsm8k_acc(tag):
    d = load_rows(f'/tmp/gsm8k_{tag}.json')
    if not d:
        return None
    if 'acc' in d and d.get('coverage', 0) >= 0.95:
        return d['acc']
    rows = d.get('detail') or d.get('rows') or d.get('results') or []
    n = len(rows)
    if n < 143:  # 0.95 * 150
        return None
    ok = sum(1 for r in rows if isinstance(r, dict) and r.get('ok'))
    return ok / max(n, 1)

def loopstress_rate(tag):
    d = load_rows(f'/tmp/loopstress_{tag}.json')
    if not d:
        return None
    if 'loop_any' in d:
        return d['loop_any']
    rows = d.get('rows') or d.get('detail') or []
    if not rows:
        return None
    n = len(rows)
    bad = sum(1 for r in rows if isinstance(r, dict) and (r.get('loop') or r.get('is_loop')))
    return bad / max(n, 1)

def evidence_table():
    ev = {}
    for key, tags in ADAM_ARMS.items():
        acc = loop = None
        used = None
        for tag in tags:
            acc = gsm8k_acc(tag)
            loop = loopstress_rate(tag)
            if acc is not None and loop is not None:
                used = tag
                break
        ev[key] = {'tag': used or tags[0], 'acc': acc, 'loop': loop,
                   'fallback': used is not None and used != tags[0]}
    for key, (tag, lr) in DIMUON.items():
        ev[key] = {'tag': tag, 'acc': gsm8k_acc(tag), 'loop': loopstress_rate(tag)}
    return ev

def decide(ev):
    adam = ev['step24'] if ev['step24']['acc'] is not None else ev['step20']
    lo, mid = ev['lo'], ev['mid']
    ready = (adam['acc'] is not None and adam['loop'] is not None
             and lo['acc'] is not None and lo['loop'] is not None
             and mid['acc'] is not None and mid['loop'] is not None)
    if not ready:
        return None
    best_dimuon = lo if lo['acc'] >= mid['acc'] else mid
    arm = 'lo' if best_dimuon is lo else 'mid'
    win = (best_dimuon['acc'] >= adam['acc'] + 0.02
           and best_dimuon['loop'] <= adam['loop'])
    out = {
        'adam': adam, 'dimuon_lo': lo, 'dimuon_mid': mid,
        'best_dimuon_arm': arm, 'dimuon_wins': win,
        'optimizer': 'dimuon' if win else 'adam',
        'lr': DIMUON[arm][1] if win else 1e-4,
        'margin_rule': 'dimuon wins iff acc >= adam+2pp and loop rate not worse',
        'adam_reference_fallback': adam.get('fallback', False),
    }
    return out

def main():
    if os.path.exists(DONE):
        log('DONE marker exists — exiting (remove /tmp/run9_done to re-arm)')
        return
    log('run9 watcher armed')
    # ---- phase 1: verdict
    while not os.path.exists(DONE):
        ev = evidence_table()
        dec = decide(ev)
        if dec is None:
            missing = []
            for k, v in ev.items():
                if v['acc'] is None or v['loop'] is None:
                    missing.append(f"{k}({'a' if v['acc'] is None else ''}{'l' if v['loop'] is None else ''})")
            log('waiting for eval legs:', ', '.join(missing) or '(unknown)')
            time.sleep(300)
            continue
        dec['evidence'] = ev
        dec['decided_at'] = time.strftime('%F %T')
        json.dump(dec, open(DECISION, 'w'), indent=1, sort_keys=True)
        log('VERDICT:', json.dumps({k: dec[k] for k in ('optimizer', 'lr', 'dimuon_wins', 'best_dimuon_arm')}))
        notify('run9 verdict', f"optimizer={dec['optimizer']} lr={dec['lr']} — igniting")
        break
    else:
        return

    # ---- phase 2: ignite + first-mile watch
    opt, lr = dec['optimizer'], dec['lr']
    arm = f"run9-{opt}"
    tag = f"run9-{opt}"
    out = os.path.join(HERE, 'logs', f'launch_{tag}.out')
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    if subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout.find(tag) >= 0:
        log(f'screen {tag} already exists — not double-launching')
        echo_done = 'already-running'
    else:
        api = open(os.path.expanduser('~/.tinker/api_key')).read().strip()
        cmd = (
            f"cd {HERE} && export TINKER_API_KEY={api} && "
            f"{PYT} train_run9.py --tag {tag} --optimizer {opt} --arm {arm} --lr {lr} "
            f"--steps 28 --save-every 4 --state-from 12 "
            f"--prompts prompts_train_run8.jsonl --prompts-per-step 32 --loop-share 0.40 "
            f"--text-loop-cats loop --anchors data/anchors_prime.jsonl --anchor-n 16 "
            f"--anchor-part answer --anchor-weight 1.0 --off-frac 0.25 --seed 31 "
            f"--use-underthink --use-eos-reward --acoer "
            f"> {out} 2>&1")
        r = subprocess.run(['screen', '-dmS', tag, 'bash', '-c', cmd], capture_output=True, text=True)
        if r.returncode != 0:
            log('screen launch FAILED:', r.stderr[:200])
            notify('run9 IGNITE FAILED', 'screen launch error — see /tmp/run9_watcher.log')
            sys.exit(1)
        log(f'IGNITED run9 in screen {tag} (optimizer={opt} lr={lr}) out={out}')
    trainlog = os.path.join(HERE, 'logs', f'train_{tag}.log')
    aborted = False
    completed = False
    deadline = time.time() + 40 * 3600  # hard stop guardrail
    while time.time() < deadline:
        time.sleep(180)
        try:
            steps = []
            for line in open(trainlog):
                if '"event": "step"' in line:
                    steps.append(json.loads(line))
        except Exception:
            steps = []
        for s in steps:
            if s.get('step', 0) >= 1 and s.get('think_tok_mean', 9999) < 400:
                log(f"ABORT: think_tok_mean={s['think_tok_mean']} < 400 at step {s['step']} — length-collapse signature")
                subprocess.run(['screen', '-S', tag, '-X', 'quit'], capture_output=True)
                subprocess.run(['bash', '-c', f'pkill -f "train_run9.p[y].*{tag}"'], capture_output=True)
                dec['aborted'] = True
                dec['abort_step'] = s['step']
                dec['abort_reason'] = f"think_tok_mean {s['think_tok_mean']} < 400"
                json.dump(dec, open(DECISION, 'w'), indent=1, sort_keys=True)
                notify('run9 ABORTED', f"length collapse at step {s['step']} — see RUN9-DECISION.json")
                aborted = True
                break
        if aborted:
            break
        # completion = screen dead AND final checkpoint or step-28 event present
        alive = tag in subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout
        if not alive:
            last = steps[-1] if steps else {}
            completed = last.get('step', 0) >= 28 or any(
                '"event": "checkpoint"' in l and '"step": 28' in l for l in open(trainlog).readlines()[-200:]) if os.path.exists(trainlog) else False
            log(f'screen exited; steps seen: {len(steps)}, last step: {last.get("step")}')
            break
    if not aborted:
        dec['completed'] = completed
        json.dump(dec, open(DECISION, 'w'), indent=1, sort_keys=True)
        notify('run9 training ended', f"completed={completed} — inspect {trainlog}")
    log('watcher done')
    open(DONE, 'w').write('done\n')

if __name__ == '__main__':
    main()
