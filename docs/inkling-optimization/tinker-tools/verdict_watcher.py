#!/usr/bin/env python3
"""run10 verdict watcher: fires when step16 acceptance gates all land.
1) polls /tmp/gsm8k_run10-format-step16.json + loopstress + ifeval outputs
2) runs verdict_run10_base.py
3) if ready: patches launch_run11.sh RESUME_STATE and FIRES run11 in screen
4) writes full evidence to /tmp/run11_launch_verdict.log
Stop with: touch /tmp/run11_watcher_stop
"""
import json, os, subprocess, sys, time

LOG = '/tmp/run11_launch_verdict.log'
HOME = '/Users/sonder/dageno-modelbench'
LAUNCHER = f'{HOME}/tinker-run8/launch_run11.sh'

def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def have_all():
    for f in ('/tmp/gsm8k_run10-format-step16.json',
              '/tmp/loopstress_run10-format-step16.json',
              '/tmp/ifeval_run10-step16.json'):
        if not os.path.exists(f) or os.path.getsize(f) < 200:
            return False
        try:
            d = json.load(open(f))
            if isinstance(d, dict) and d.get('partial'):
                return False
        except Exception:
            return False
    return True

def main():
    log('verdict watcher started')
    while True:
        if os.path.exists('/tmp/run11_watcher_stop'):
            log('stopped by flag'); return 1
        if have_all():
            break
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
        r = subprocess.run(['screen', '-dmS', 'run11launch', 'zsh', '-c', f'zsh {LAUNCHER}'],
                           capture_output=True, text=True)
        log(f'screen run11launch spawned rc={r.returncode}')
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
        r = subprocess.run(['screen', '-dmS', 'run10ext', 'zsh', '-c', cmd],
                           capture_output=True, text=True)
        log(f'penalty extension fired in screen run10ext rc={r.returncode}; run11 base pending its acceptance — manual or watcher-v2 decision point')
        return 0

    # all other branches: do NOT ignite anything, surface for leader decision
    log(f'branch {branch} requires leader review — no automatic ignition. Verdict json at /tmp/verdict_run10_base.json')
    return 4

if __name__ == '__main__':
    sys.exit(main())
