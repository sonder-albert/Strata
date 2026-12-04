#!/usr/bin/env python3
"""run10 verdict watcher: fires when step16 acceptance gates all land.
1) polls /tmp/gsm8k_run10-format-step16.json + loopstress + ifeval outputs
   — coverage-checked: a low-coverage eval output is NOT a landed gate
   (ifeval >= 0.5, gsm8k >= 0.9; loopstress has no coverage key, n==24 rows
   in summary is the completeness check)
2) runs verdict_run10_base.py
3) if ready: patches launch_run11.sh RESUME_STATE and FIRES run11 in screen
   — idempotent: /tmp/run11_fired sentinel is written BEFORE firing; if it
   already exists nothing is ever fired twice (double-fire = real money)
4) writes full evidence to /tmp/run11_launch_verdict.log
Timeouts (unattended-operation guard, P1-2 fix): the watcher exits and writes
/tmp/run11_needs_human instead of waiting forever — hard deadline 6h from
watcher start, or 3h after the FIRST eval output appears, whichever comes
first. The needs_human file names the missing/insufficient gates.
Stop with: touch /tmp/run11_watcher_stop
"""
import json, os, subprocess, sys, time

LOG = '/tmp/run11_launch_verdict.log'
HOME = '/Users/sonder/dageno-modelbench'
LAUNCHER = f'{HOME}/tinker-run8/launch_run11.sh'
NEEDS_HUMAN = '/tmp/run11_needs_human'
FIRED = '/tmp/run11_fired'
HARD_DEADLINE_S = 6 * 3600        # from watcher start
AFTER_FIRST_LANDING_S = 3 * 3600  # from first eval output landing

START_T = time.time()
FIRST_LANDING_T = [None]  # boxed for closure mutation

GATE_FILES = {
    'gsm8k': '/tmp/gsm8k_run10-format-step16.json',
    'loopstress': '/tmp/loopstress_run10-format-step16.json',
    'ifeval': '/tmp/ifeval_run10-step16.json',
}

def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def write_needs_human(reason):
    payload = {
        'when': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': 'verdict_watcher',
        'reason': reason,
        'gate_files': GATE_FILES,
        'log': LOG,
    }
    with open(NEEDS_HUMAN, 'w') as f:
        json.dump(payload, f, indent=1)
    log('NEEDS_HUMAN written: ' + reason)

def gate_status():
    """Per-gate landing report. A gate is LANDED only when its file exists,
    parses, is not partial, and meets its coverage floor. Returns
    {gate: 'ok'|'missing'|'insufficient'|'unreadable'}."""
    out = {}
    for name, f in GATE_FILES.items():
        if not os.path.exists(f) or os.path.getsize(f) < 200:
            out[name] = 'missing'
            continue
        try:
            d = json.load(open(f))
        except Exception:
            out[name] = 'unreadable'
            continue
        if isinstance(d, dict) and d.get('partial'):
            out[name] = 'insufficient'
            continue
        if name == 'ifeval':
            cov = d.get('coverage')
            if cov is not None and cov < 0.5:
                out[name] = 'insufficient'
                continue
        elif name == 'gsm8k':
            cov = d.get('coverage')
            if cov is not None and cov < 0.9:
                out[name] = 'insufficient'
                continue
        elif name == 'loopstress':
            n = (d.get('summary') or {}).get('n')
            if n is not None and n < 24:
                out[name] = 'insufficient'
                continue
        out[name] = 'ok'
    return out

def have_all(status):
    return all(v == 'ok' for v in status.values())

def any_landed(status):
    return any(v == 'ok' for v in status.values())

def deadline_hit():
    now = time.time()
    if now - START_T > HARD_DEADLINE_S:
        return 'hard deadline: 6h since watcher start'
    if FIRST_LANDING_T[0] and now - FIRST_LANDING_T[0] > AFTER_FIRST_LANDING_S:
        return 'deadline: 3h since first eval output landed'
    return None

def fire_idempotent(argv_screen, what):
    """Write the sentinel BEFORE spawning — a crash after spawn leaves the
    sentinel in place, which is the safe direction (no double fire = no double
    spend; a missed fire surfaces in the log for a human)."""
    if os.path.exists(FIRED):
        log(f'{what}: NOT firing — {FIRED} already exists (idempotency guard)')
        return False
    with open(FIRED, 'w') as f:
        f.write(json.dumps({'when': time.strftime('%Y-%m-%d %H:%M:%S'), 'what': what}) + '\n')
    r = subprocess.run(argv_screen, capture_output=True, text=True)
    log(f'{what}: fired rc={r.returncode} (sentinel at {FIRED})')
    return True

def main():
    log('verdict watcher started')
    while True:
        if os.path.exists('/tmp/run11_watcher_stop'):
            log('stopped by flag'); return 1
        status = gate_status()
        if FIRST_LANDING_T[0] is None and any_landed(status):
            FIRST_LANDING_T[0] = time.time()
            log('first eval output landed — 3h deadline now armed')
        if have_all(status):
            break
        why = deadline_hit()
        if why:
            missing = [f'{k}={v}' for k, v in status.items() if v != 'ok']
            write_needs_human(f'{why}; gates not complete: {", ".join(missing) or "none"}')
            return 5
        time.sleep(120)
    log('step16 gates all present — running verdict comparator')
    r = subprocess.run(['python3', f'{HOME}/tinker-run8/tools/verdict_run10_base.py'],
                       capture_output=True, text=True, cwd=HOME)
    log('comparator output:\n' + r.stdout[-2000:])
    if r.returncode != 0:
        log(f'comparator failed rc={r.returncode}: {r.stderr[-500:]}'); return 2
    v = json.load(open('/tmp/verdict_run10_base.json'))
    if not v.get('ready'):
        log('verdict not ready (missing data?) — stopping for human review'); return 3
    resume = v.get('resume_state')
    winner = v.get('winner')
    branch = v.get('branch')
    log(f'VERDICT: branch={branch} winner={winner} resume={resume}')
    log('actions: ' + ' | '.join(v.get('actions', []) or ['<none>']))

    if branch == 'step16-passes':
        # the only branch where run11 ignites immediately
        src = open(LAUNCHER).read()
        src = src.replace('RESUME_STATE="FILL_ME_AFTER_RUN10_VERDICT"', f'RESUME_STATE="{resume}"')
        open(LAUNCHER, 'w').write(src)
        log('launcher patched; igniting run11')
        fire_idempotent(['screen', '-dmS', 'run11launch', 'zsh', '-c', f'zsh {LAUNCHER}'],
                        'run11 ignition')
        return 0

    if branch == 'step12-passes-step16-fails':
        if not resume:
            log('branch says needs-human (step12 ckpt unavailable) — writing needs_human')
            write_needs_human('step12 passes gates but trainer-state path unavailable; cannot ignite')
            return 6
        src = open(LAUNCHER).read()
        src = src.replace('RESUME_STATE="FILL_ME_AFTER_RUN10_VERDICT"', f'RESUME_STATE="{resume}"')
        open(LAUNCHER, 'w').write(src)
        log('launcher patched with step12 state; igniting run11')
        fire_idempotent(['screen', '-dmS', 'run11launch', 'zsh', '-c', f'zsh {LAUNCHER}'],
                        'run11 ignition (step12 base)')
        return 0

    if branch == 'improving-trend-extra-train':
        # pre-registered once-only penalty extension; run11 base re-decided after its acceptance.
        cmd = ('cd {h}/tinker-run8 && export TINKER_API_KEY=$(cat ~/.tinker/api_key) && '
               'exec {h}/tinker-prime/.venv/bin/python train_run10.py '
               '--tag run10-format-ext --optimizer adam --lr 1e-4 --arm run10-format '
               '--steps 24 --start-step 16 --format-penalty 0.5 '
               '--resume-state {rs} > logs/launch_run10-ext.out 2>&1').format(
                   h=HOME, rs='tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step16')
        # NOTE: steps 24 with start-step 16 = 8 continuation steps (train counts absolute).
        fire_idempotent(['screen', '-dmS', 'run10ext', 'zsh', '-c', cmd],
                        'penalty extension')
        log('run11 base pending extension acceptance — manual or watcher-v2 decision point')
        return 0

    # all other branches: do NOT ignite anything, surface for leader decision
    log(f'branch {branch} requires leader review — no automatic ignition. Verdict json at /tmp/verdict_run10_base.json')
    return 4

if __name__ == '__main__':
    sys.exit(main())
