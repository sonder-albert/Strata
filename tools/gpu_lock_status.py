#!/usr/bin/env python3
"""Inspect the GPU engine mutex (/tmp/gpu_engine_lock by default).

Diagnostics only: this command never steals or deletes a lock.  It reports the
holder metadata, whether the recorded pid is still alive, heartbeat freshness,
the process currently occupying that pid, and registered blocked waiters.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lock


def fmt_epoch(x):
    if x is None:
        return 'unknown'
    try:
        return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(float(x)))
    except Exception:
        return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    ap.add_argument('--lock-path', default=gpu_lock.LOCK_PATH,
                    help='override lock path (mainly for tests)')
    args = ap.parse_args()

    snap = gpu_lock.inspect_lock(args.lock_path)
    waiters = gpu_lock.list_waiters(args.lock_path)
    live_waiters = [w for w in waiters if w.get('alive')]
    stale_waiters = [w for w in waiters if not w.get('alive')]
    payload = dict(snap)
    payload['waiters'] = waiters
    payload['waiter_counts'] = {'live': len(live_waiters), 'stale': len(stale_waiters)}

    if args.json:
        print(json.dumps(payload, indent=1, sort_keys=True))
        return 0

    print('GPU engine lock: %s' % snap['path'])
    print('  state: %s' % snap['state'])
    if snap.get('reasons'):
        print('  reasons: %s' % ', '.join(snap['reasons']))
    if snap.get('lock_age_s') is not None:
        print('  lock age: %.1fs' % snap['lock_age_s'])
    if snap.get('heartbeat_age_s') is not None:
        print('  heartbeat age: %.1fs' % snap['heartbeat_age_s'])

    owner = snap.get('owner') or {}
    if owner:
        print('  holder:')
        print('    pid: %s (alive=%s)' % (owner.get('pid'), snap.get('pid_alive')))
        print('    acquired: %s' % fmt_epoch(owner.get('acquired_at')))
        print('    process started: %s' % fmt_epoch(owner.get('process_started_at')))
        print('    cmdline: %s' % (owner.get('cmdline') or 'unknown'))

    cur = snap.get('current_process') or {}
    if cur.get('cmdline'):
        print('  current process at pid:')
        print('    started: %s' % fmt_epoch(cur.get('start_epoch')))
        print('    cmdline: %s' % cur.get('cmdline'))

    print('  waiters: %d live, %d stale records' % (len(live_waiters), len(stale_waiters)))
    for w in live_waiters:
        print('    waiter pid=%s since=%s cmdline=%s' % (
            w.get('pid'), fmt_epoch(w.get('since')), (w.get('cmdline') or 'unknown')[:160]))
    if stale_waiters:
        print('  stale waiter records are diagnostic leftovers; no automatic deletion was attempted')
    return 0 if snap['state'] in ('free', 'held') else 2


if __name__ == '__main__':
    sys.exit(main())
