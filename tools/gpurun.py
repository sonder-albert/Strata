#!/usr/bin/env python3
"""gpurun — the ONLY permitted entry point for local GPU work on this Mac.

Hard rules (post-2026-12-02 watchdog-reset postmortem):
  1. one GPU process at a time, enforced by the gpu_lock mutex
  2. MPS liveness probe before the job and after it; probe failure = GPU wedged,
     job aborted (or cooldown extended), never "just try anyway"
  3. hard wall-clock cap per job (default 30 min) — no resident/infinite GPU load
  4. mandatory cooldown after each job (default 120s) so Metal driver state settles
  5. if the machine reboots mid-job, the lock dies with the pid — no stale state

Usage:
  gpurun.py --name myjob [--cap-minutes 30] [--cooldown-s 120] -- <cmd> [args...]
  gpurun.py --probe-only          # just run the probe, print verdict
  gpurun.py --status              # lock + last-run state

Exit codes: 0 job ok, 2 probe failed pre-job, 3 probe failed post-job (GPU may
be wedged — ALERT), 4 lock timeout, 5 job exceeded cap (killed), else job rc.
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import gpu_lock

PYTORCH = '/opt/anaconda3/envs/pytorch_venv/bin/python'
STATE = '/tmp/gpurun_state.json'
PROBE_CODE = (
    "import torch,sys;"
    "x=torch.randn(512,512,device='mps');"
    "y=(x@x).sum().item();"
    "print('GPU_OK' if y==y else 'GPU_NAN')"
)


def probe(timeout=25):
    """MPS liveness: allocate + matmul + sync. Returns True/False."""
    try:
        r = subprocess.run([PYTORCH, '-c', PROBE_CODE], capture_output=True,
                           text=True, timeout=timeout)
        return 'GPU_OK' in r.stdout
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def write_state(**kw):
    st = {}
    try:
        st = json.load(open(STATE))
    except Exception:
        pass
    st.update(kw)
    st['updated_at'] = time.time()
    tmp = STATE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='unnamed')
    ap.add_argument('--cap-minutes', type=float, default=30)
    ap.add_argument('--cooldown-s', type=float, default=120)
    ap.add_argument('--lock-timeout-s', type=float, default=3600)
    ap.add_argument('--probe-only', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--no-cooldown', action='store_true')
    ap.add_argument('--no-lock', action='store_true',
                    help='harness acquires gpu_lock itself; gpurun still probes/caps/cools')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.status:
        try:
            print(open(STATE).read())
        except Exception:
            print('no state yet')
        return 0

    if args.probe_only:
        ok = probe()
        print('probe:', 'GPU_OK' if ok else 'GPU_WEDGED_OR_DEAD')
        return 0 if ok else 2

    cmd = args.cmd
    if cmd and cmd[0] == '--':
        cmd = cmd[1:]
    if not cmd:
        print('no command given', file=sys.stderr)
        return 64

    t0 = time.time()
    # 1. pre-job probe (outside the lock: probe is tiny; avoids holding the
    #    lock on a dead GPU)
    if not probe():
        write_state(last=args.name, verdict='pre-probe-failed')
        print(f'[gpurun] pre-job probe FAILED — GPU wedged, aborting {args.name}',
              file=sys.stderr)
        return 2

    # 2. exclusive lock (unless the harness owns it)
    lock = None
    if not args.no_lock:
        try:
            lock = gpu_lock.acquire(blocking=True, timeout=args.lock_timeout_s)
        except gpu_lock.GpuLockTimeout:
            write_state(last=args.name, verdict='lock-timeout')
            print(f'[gpurun] lock timeout after {args.lock_timeout_s}s', file=sys.stderr)
            return 4

    rc = 5
    try:
        print(f'[gpurun] {args.name}: lock acquired, running (cap {args.cap_minutes}min)')
        proc = subprocess.Popen(cmd)
        cap_s = args.cap_minutes * 60
        try:
            rc = proc.wait(timeout=cap_s)
        except subprocess.TimeoutExpired:
            print(f'[gpurun] {args.name}: cap exceeded, killing', file=sys.stderr)
            proc.kill()
            try:
                proc.wait(timeout=20)
            except Exception:
                pass
            rc = 5
    finally:
        if lock is not None:
            try:
                gpu_lock.release(lock)
            except Exception:
                pass

    # 3. post-job probe
    post = probe()
    verdict = 'ok' if rc == 0 else f'rc{rc}'
    if not post:
        verdict += '+POST-PROBE-FAILED'
        write_state(last=args.name, verdict=verdict, wall_s=time.time() - t0)
        print(f'[gpurun] POST-JOB PROBE FAILED — GPU may be wedged. '
              f'Do NOT run more GPU work until manual check.', file=sys.stderr)
        return 3

    write_state(last=args.name, verdict=verdict, wall_s=time.time() - t0)

    # 4. cooldown
    if not args.no_cooldown and args.cooldown_s > 0:
        print(f'[gpurun] cooldown {args.cooldown_s}s')
        time.sleep(args.cooldown_s)
        if not probe():
            print('[gpurun] post-cooldown probe FAILED', file=sys.stderr)
            return 3

    print(f'[gpurun] {args.name}: done rc={rc} wall={time.time()-t0:.0f}s')
    return rc


if __name__ == '__main__':
    sys.exit(main())
