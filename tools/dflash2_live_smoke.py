#!/usr/bin/env python3
"""Live smoke of the DFlash2 IPC path: engine + mlx helper over a socketpair.

Usage: python3 dflash2_live_smoke.py [prompt_ids_file]
Sends one GEN of 64 greedy tokens, prints DONE line stats (accepted/offered).
Compare with the no-draft arm for bitwise identity manually or via --compare.
"""
import os
import socket
import struct
import subprocess
import sys
import threading
import time

ENGINE = os.path.expanduser('~/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling')
MODEL = os.environ.get('SMOKE_MODEL', os.path.expanduser('~/dageno-modelbench/run5-noloopv2-sq10-sq10repack.strata'))
HELPER = os.path.expanduser('~/dageno-modelbench/strata-fork/tools/dflash2_mlx_helper.py')
PY = '/opt/anaconda3/envs/pytorch_venv/bin/python'

# simple GREETING-ish prompt ids are engine-dependent; use a tiny fixed prompt:
# we let the engine tokenize? GEN protocol takes raw ids. Use a minimal known-good
# sequence: BOS + a few common tokens. For a smoke, ANY ids work — bitwise-identity
# comparison is against the same ids on both arms.
IDS = [int(x) for x in os.environ.get('SMOKE_IDS', '3711,149878,152743,150131,149890,155262,82,149876,220,46389,152090,13').split(',')]


def main():
    max_new = int(os.environ.get('SMOKE_NEW', '64'))
    par, child = socket.socketpair()
    # helper end: pass as plain fd integer
    helper_fd = child.fileno()
    engine_fd = par.fileno()
    env = dict(os.environ)
    if os.environ.get('SMOKE_MODE', 'ipc') != 'plain':
        env['INK_DFLASH_FD'] = str(engine_fd)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    helper_env = dict(os.environ)
    helper_env['DFLASH_FD'] = str(helper_fd)
    if os.environ.get('SMOKE_MODE', 'ipc') == 'ipc':
        pass
    hp = subprocess.Popen([PY, HELPER, str(helper_fd)], pass_fds=(helper_fd,),
                          env=helper_env, stdout=open('/tmp/dflash_helper.out', 'w'),
                          stderr=subprocess.STDOUT)
    ep = subprocess.Popen([ENGINE, '--serve', '--native', MODEL,
                           '--parallel', '1', '--max-context', '4096'] + (['--draft', 'off'] if os.environ.get('SMOKE_MODE','ipc') in ('plain','nospec') else []),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=open('/tmp/dflash_engine.err', 'w'),
                          pass_fds=(engine_fd,), env=env, text=True, bufsize=1)
    lines = []
    cv = threading.Condition()

    def pump():
        for ln in ep.stdout:
            with cv:
                lines.append(ln.rstrip('\n'))
                cv.notify_all()
        with cv:
            lines.append(None)
            cv.notify_all()

    threading.Thread(target=pump, daemon=True).start()
    pos = 0

    def next_line(timeout):
        nonlocal pos
        end = time.time() + timeout
        with cv:
            while pos >= len(lines):
                left = end - time.time()
                if left <= 0:
                    raise TimeoutError('no line from engine')
                cv.wait(left)
            ln = lines[pos]
            pos += 1
            return ln

    t0 = time.time()
    while True:
        ln = next_line(600)
        if ln is None:
            raise RuntimeError('engine died before READY')
        if ln.startswith('READY'):
            break
    print(f'engine ready in {time.time()-t0:.0f}s')
    ep.stdin.write(f'GEN {max_new} ' + ','.join(str(t) for t in IDS) + '\n')
    ep.stdin.flush()
    out = []
    done = None
    while True:
        ln = next_line(300)
        if ln is None:
            raise RuntimeError('engine died mid-generation')
        if ln.startswith('T '):
            out.append(int(ln.split()[1]))
        elif ln.startswith('DONE'):
            done = ln
            break
        elif ln.startswith('ERR'):
            raise RuntimeError('engine: ' + ln)
    print('tokens:', len(out), out[:16], '...')
    print('DONE:', done)
    import json as _j
    _j.dump({'out': out, 'done': done}, open('/tmp/smoke_out_%s.json' % os.environ.get('SMOKE_MODE','ipc').replace('plain','nospec'), 'w'))
    ep.stdin.write('QUIT\n')
    ep.stdin.flush()
    time.sleep(2)
    ep.terminate()
    hp.terminate()


if __name__ == '__main__':
    main()
