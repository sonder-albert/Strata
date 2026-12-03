#!/usr/bin/env python3
"""MVE-0 ctrlgate p1-weight scan sequencer.

Runs three arms on the same Kaggle kernel slug, strictly sequentially:
  p1=0.25 -> pull -> p1=0 -> pull -> p1=0.5 -> pull
Rationale: pushing a new version of one slug while an old version is running
replaces/cancels the old run, and outputs with the same filename overwrite.
So each arm must complete and be downloaded before the next push.
"""
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CTRL = Path('/Users/sonder/dageno-modelbench/kaggle-ctrlgate')
OUTROOT = Path('/Users/sonder/dageno-modelbench/kaggle-results')
LOG = CTRL / 'mve0-sequence.log'
SLUG = 'canhun2026/inkling-ctrlgate-adapt'
ARMS = [('0.25', 'p1w025'), ('0', 'p1w0'), ('0.5', 'p1w05')]
ENV = dict(os.environ)
ENV['HTTPS_PROXY'] = 'http://127.0.0.1:7897'
ENV['HTTP_PROXY'] = 'http://127.0.0.1:7897'
PYBUILD = '/opt/anaconda3/envs/pytorch_venv/bin/python'


def log(msg):
    line = f"{dt.datetime.now().strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def run(cmd, timeout=120, cwd=CTRL):
    p = subprocess.run(cmd, cwd=str(cwd), env=ENV, text=True,
                       capture_output=True, timeout=timeout)
    return p.returncode, (p.stdout or '') + (p.stderr or '')


def status():
    rc, out = run(['kaggle', 'kernels', 'status', SLUG], timeout=90)
    m = re.search(r'status\s+"?([A-Za-z0-9_.]+)"?', out)
    return (m.group(1) if m else out.strip()[-120:])


def set_arm(p1):
    runpy = CTRL / 'run.py'
    txt = runpy.read_text()
    txt2, n = re.subn(r"P1_WEIGHT_DEFAULT = '[^']+'", f"P1_WEIGHT_DEFAULT = '{p1}'", txt)
    if n != 1:
        raise RuntimeError('P1_WEIGHT_DEFAULT substitution failed')
    runpy.write_text(txt2)
    rc, out = run([PYBUILD, 'build_ctrlgate_kernel.py'], timeout=60)
    if rc != 0:
        raise RuntimeError('kernel rebuild failed: ' + out[-500:])


def push_arm(tag):
    for attempt in range(1, 97):
        rc, out = run(['kaggle', 'kernels', 'push', '-p', '.'], timeout=120)
        log(f'{tag}: push attempt {attempt}: rc={rc} {out.strip()[:240]}')
        if re.search(r'success|pushed', out, re.I):
            return True
        time.sleep(900)
    return False


def pull_arm(tag):
    dst = OUTROOT / f'ctrlgate-mve0-{tag}'
    dst.mkdir(parents=True, exist_ok=True)
    patterns = ['ctrlgate_adapter', r'\.log$', r'\.txt$', r'\.json$', r'\.csv$']
    pulled = []
    for pat in patterns:
        rc, out = run(['kaggle', 'kernels', 'output', SLUG, '-p', str(dst), '--file-pattern', pat], timeout=1800)
        log(f'{tag}: pull {pat}: rc={rc} {out.strip()[-180:]}')
        pulled.append((pat, rc))
    return dst, pulled


def wait_terminal(tag):
    while True:
        st = status()
        log(f'{tag}: status {st}')
        if 'COMPLETE' in st or 'ERROR' in st or 'CANCEL' in st:
            return st
        time.sleep(600)


def main():
    log('MVE-0 sequencer armed; waiting for quota reset date 2026-12-05')
    while dt.datetime.now().strftime('%Y%m%d') < '20261205':
        time.sleep(1800)
        if Path('/tmp/ctrlgate_push_stop').exists():
            log('stopped by flag before start')
            return 0
    for p1, tag in ARMS:
        if Path('/tmp/ctrlgate_push_stop').exists():
            log('stopped by flag')
            return 0
        try:
            set_arm(p1)
        except Exception as e:
            log(f'{tag}: setup failed: {e!r}; aborting sequence')
            return 2
        if not push_arm(tag):
            log(f'{tag}: push never succeeded; aborting sequence')
            return 3
        st = wait_terminal(tag)
        dst, pulled = pull_arm(tag)
        log(f'{tag}: terminal={st} pulled={pulled} dst={dst}')
        if 'COMPLETE' not in st:
            log(f'{tag}: non-complete terminal state; stopping scan rather than burning quota')
            return 4
    log('MVE-0 scan complete')
    return 0


if __name__ == '__main__':
    sys.exit(main())
