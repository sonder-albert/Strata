"""Atomic mutex for the local GPU engine.

The lock is the directory /tmp/gpu_engine_lock/ itself: os.mkdir is the only
atomic compare-and-set operation needed by contenders.  The holder writes
owner metadata into that directory and keeps a heartbeat current while it is
alive.  Contenders never trust mere directory existence: if the recorded owner
pid is dead, or the pid has demonstrably been reused by an unrelated process,
they may steal the stale lock by renaming the whole directory aside before
retrying mkdir.

Default stale semantics are deliberately conservative: process exit is what
invalidates a lock.  The heartbeat is evidence for diagnostics and future
lease policies, not a time-based kill switch.

Typical harness use:

    p = gpu_lock.popen([EXE, '--serve', ...], stdin=subprocess.PIPE, ...)

gpu_lock.popen acquires the mutex before calling subprocess.Popen and starts a
daemon monitor that releases it only after the child has exited.  This keeps
the critical section exactly matched to one engine lifetime.
"""

import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

LOCK_PATH = os.environ.get('GPU_ENGINE_LOCK_PATH', '/tmp/gpu_engine_lock')
HEARTBEAT_INTERVAL_S = 30.0
MISSING_OWNER_GRACE_S = 10.0
START_TIME_TOLERANCE_S = 3.0
POLL_MIN_S = 0.35
POLL_MAX_S = 0.9

OWNER_JSON = 'owner.json'
KNOWN_FILES = {
    OWNER_JSON,
    OWNER_JSON + '.tmp',
    'pid',
    'cmdline',
    'start_time',
    'heartbeat',
    'heartbeat.tmp',
}


class GpuLockError(RuntimeError):
    """Base error for GPU lock failures."""


class GpuLockTimeout(GpuLockError, TimeoutError):
    """Blocking acquisition exceeded its timeout."""


def _atomic_write(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_text(path):
    try:
        with open(path, errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def _read_owner(lock_path):
    raw = _read_text(os.path.join(lock_path, OWNER_JSON))
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _parse_ps_lstart(text):
    """Parse the fixed ctime-like prefix emitted by `ps -o lstart=`."""
    m = re.match(r'\s*(\w{3}\s+\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4})\s*(.*)$',
                 text, re.S)
    if not m:
        return None, ''
    start_s, cmd = m.group(1), m.group(2).strip()
    for fmt in ('%a %b %d %H:%M:%S %Y', '%a %b  %d %H:%M:%S %Y'):
        try:
            return datetime.strptime(start_s, fmt).timestamp(), cmd
        except ValueError:
            pass
    return None, cmd


def process_info(pid):
    """Best-effort (start_epoch, cmdline) for a live process.

    ps is used rather than /proc so the same path works on macOS and Linux.
    Missing or unparsable fields are returned as None/empty; callers treat
    that as weak evidence, never as proof of staleness by itself.
    """
    try:
        r = subprocess.run(['ps', '-p', str(int(pid)), '-o', 'lstart=', '-o', 'command='],
                           capture_output=True, text=True, timeout=2)
    except Exception:
        return None, ''
    if r.returncode != 0:
        return None, ''
    return _parse_ps_lstart(r.stdout)


def process_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but is not inspectable by us.  Treat as alive; stealing on a
        # permission artifact would be worse than waiting.
        return True
    except (OverflowError, ValueError):
        return False


def looks_like_lock_candidate(cmdline):
    """True when a cmdline is plausibly a Python harness or inkling engine.

    This check exists to prevent false-positive steals after pid reuse.  It is
    keyed on the executable identity, not on incidental arguments: on macOS the
    interpreter can appear as Python.app/.../Python and many harnesses are
    launched through `python -c` wrappers with no literal `.py` token.
    """
    low = (cmdline or '').lower()
    if not low:
        return False
    if '<defunct>' in low:
        return False
    if 'strata-inkling' in low or 'inkling' in low:
        return True
    exe = os.path.basename((cmdline or '').split()[0]).lower() if cmdline.split() else ''
    if exe.startswith('python') or exe == 'python':
        return True
    if '.py' in low:
        return True
    return False


def _cmdline_matches(owner_cmd, current_cmd):
    """Loose compatibility check; exact equality is too brittle across ps output."""
    if not owner_cmd or not current_cmd:
        return True
    o = os.path.basename(owner_cmd.split()[0]) if owner_cmd.split() else ''
    c = os.path.basename(current_cmd.split()[0]) if current_cmd.split() else ''
    if o and c and o == c:
        return True
    # Script name is the strongest stable token for harness invocations.
    owner_scripts = [os.path.basename(x) for x in owner_cmd.split() if x.endswith('.py')]
    return bool(owner_scripts and any(x in current_cmd for x in owner_scripts))


def inspect_lock(lock_path=LOCK_PATH):
    """Return a JSON-serializable diagnosis of the lock state."""
    now = time.time()
    out = {
        'path': lock_path,
        'state': 'free',
        'exists': os.path.exists(lock_path),
        'stale': False,
        'reasons': [],
        'owner': None,
        'pid_alive': None,
        'current_process': None,
    }
    if not out['exists']:
        return out
    out['state'] = 'held'
    try:
        st = os.stat(lock_path)
        out['lock_inode'] = st.st_ino
        out['lock_age_s'] = round(max(0.0, now - st.st_ctime), 3)
    except OSError:
        out['state'] = 'unknown'
        out['reasons'].append('stat-failed')
        return out

    hb_path = os.path.join(lock_path, 'heartbeat')
    try:
        out['heartbeat_age_s'] = round(max(0.0, now - os.stat(hb_path).st_mtime), 3)
    except OSError:
        out['heartbeat_age_s'] = None

    owner = _read_owner(lock_path)
    if owner is None:
        age = out.get('lock_age_s') or 0.0
        if age < MISSING_OWNER_GRACE_S:
            out['reasons'].append('owner-metadata-initializing')
            return out
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-metadata-missing-or-malformed')
        return out

    out['owner'] = owner
    try:
        pid = int(owner.get('pid'))
    except (TypeError, ValueError):
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-pid-malformed')
        return out

    alive = process_alive(pid)
    out['pid_alive'] = alive
    if not alive:
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-process-exited')
        return out

    start_epoch, cmdline = process_info(pid)
    out['current_process'] = {'start_epoch': start_epoch, 'cmdline': cmdline}

    # kill(pid, 0) succeeds for an unreaped zombie on macOS even though the
    # owner has exited.  A zombie cannot be the holder; waiting for its parent
    # to reap it would only reproduce the stale-lock failure mode.
    if '<defunct>' in (cmdline or ''):
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-process-zombie')
        return out

    # Anti-missteal validation: a live pid is not enough.  If it is plainly an
    # unrelated process, or its start time disagrees with the recorded owner's
    # process start, the pid was reused and the original owner is gone.
    if cmdline and not looks_like_lock_candidate(cmdline):
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-pid-reused-by-unrelated-process')
        return out

    owner_start = owner.get('process_started_at')
    if (owner_start is not None and start_epoch is not None
            and abs(float(owner_start) - float(start_epoch)) > START_TIME_TOLERANCE_S):
        out['state'] = 'stale'
        out['stale'] = True
        out['reasons'].append('owner-pid-start-time-mismatch')
        return out

    if cmdline and owner.get('cmdline') and not _cmdline_matches(owner.get('cmdline'), cmdline):
        # Weak evidence only.  It is decisive when the process is not even a
        # candidate (handled above); otherwise the start-time invariant is the
        # authoritative pid-reuse check.
        out['reasons'].append('owner-cmdline-differs-weak')

    return out


def _waiter_dir(lock_path):
    return lock_path.rstrip('/') + '.waiters'


def _atomic_write_in_dir(directory, name, text):
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        pass
    path = os.path.join(directory, name)
    try:
        _atomic_write(path, text)
    except OSError:
        return None
    return path


def list_waiters(lock_path=LOCK_PATH):
    """Read waiter registration files, separating live from stale entries."""
    directory = _waiter_dir(lock_path)
    rows = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []
    for name in names:
        if not name.endswith('.json'):
            continue
        path = os.path.join(directory, name)
        try:
            data = json.loads(_read_text(path))
        except Exception:
            data = {}
        pid = data.get('pid')
        alive = process_alive(pid) if pid is not None else False
        rows.append({
            'file': path,
            'pid': pid,
            'alive': alive,
            'stale': not alive,
            'since': data.get('since'),
            'cmdline': data.get('cmdline'),
            'token': data.get('token'),
        })
    return rows


class GpuEngineLock:
    """One acquisition of the GPU-engine mutex.

    Instances are intentionally not reentrant.  A harness that runs several
    engines sequentially should acquire once per engine lifetime; this lets
    independent harnesses interleave between legs instead of starving each
    other behind one long-lived harness-wide lock.
    """

    def __init__(self, lock_path=LOCK_PATH, heartbeat_interval=HEARTBEAT_INTERVAL_S):
        self.lock_path = lock_path
        self.heartbeat_interval = float(heartbeat_interval)
        self.token = uuid.uuid4().hex
        self.acquired = False
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self._waiter_file = None

    def _write_owner_metadata(self):
        started, cmdline = process_info(os.getpid())
        if not cmdline:
            cmdline = ' '.join([sys.executable] + sys.argv)
        meta = {
            'pid': os.getpid(),
            'token': self.token,
            'host': socket.gethostname(),
            'acquired_at': time.time(),
            'process_started_at': started,
            'cmdline': cmdline,
            'python': sys.executable,
            'lock_format': 1,
        }
        base = self.lock_path
        _atomic_write(os.path.join(base, OWNER_JSON), json.dumps(meta, indent=1, sort_keys=True))
        _atomic_write(os.path.join(base, 'pid'), str(os.getpid()) + '\n')
        _atomic_write(os.path.join(base, 'cmdline'), cmdline + '\n')
        _atomic_write(os.path.join(base, 'start_time'),
                      '' if started is None else ('%.6f\n' % started))
        self._touch_heartbeat()

    def _touch_heartbeat(self):
        if not self.acquired:
            return
        try:
            _atomic_write(os.path.join(self.lock_path, 'heartbeat'), '%.6f\n' % time.time())
        except OSError:
            pass

    def _heartbeat_loop(self):
        while not self._hb_stop.wait(self.heartbeat_interval):
            self._touch_heartbeat()

    def _start_heartbeat(self):
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop,
                                           name='gpu-lock-heartbeat', daemon=True)
        self._hb_thread.start()

    def _register_waiter(self):
        if self._waiter_file:
            return
        started, cmdline = process_info(os.getpid())
        if not cmdline:
            cmdline = ' '.join([sys.executable] + sys.argv)
        data = {
            'pid': os.getpid(),
            'token': self.token,
            'since': time.time(),
            'process_started_at': started,
            'cmdline': cmdline,
        }
        self._waiter_file = _atomic_write_in_dir(
            _waiter_dir(self.lock_path), '%d-%s.json' % (os.getpid(), self.token),
            json.dumps(data, indent=1, sort_keys=True))

    def _unregister_waiter(self):
        path = self._waiter_file
        self._waiter_file = None
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _steal_stale(self, snapshot):
        """Rename the stale lock directory aside, then let mkdir decide the winner.

        The inode check narrows the impossible-to-remove validation/rename race:
        if another contender has already stolen and recreated the lock, this
        process must not rename the fresh directory.
        """
        inode = snapshot.get('lock_inode')
        try:
            if inode is not None and os.stat(self.lock_path).st_ino != inode:
                return
        except OSError:
            return
        tombstone = '%s.stale-%d-%d' % (self.lock_path, os.getpid(), time.time_ns())
        try:
            os.rename(self.lock_path, tombstone)
        except OSError:
            return

    def acquire(self, blocking=True, timeout=None):
        """Acquire the mutex.  Returns True; non-blocking failure returns False.

        timeout is measured in wall-clock seconds.  Blocking contention writes
        a small sibling waiter record so gpu_lock_status.py can show who is
        queued; the record is removed as soon as acquisition finishes or fails.
        """
        if self.acquired:
            raise GpuLockError('GpuEngineLock instances are single-use/non-reentrant')
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        try:
            while True:
                try:
                    os.mkdir(self.lock_path)
                    self.acquired = True
                    try:
                        self._write_owner_metadata()
                        self._start_heartbeat()
                    except Exception:
                        # Never leave a half-created lock behind because metadata
                        # writing failed; release is deliberately best-effort.
                        self.acquired = False
                        self._remove_owned_lock(force=True)
                        raise
                    return True
                except FileExistsError:
                    snapshot = inspect_lock(self.lock_path)
                    if snapshot.get('stale'):
                        self._steal_stale(snapshot)
                        continue
                    if not blocking:
                        return False
                    self._register_waiter()
                    if deadline is not None and time.monotonic() >= deadline:
                        raise GpuLockTimeout('timed out waiting for %s' % self.lock_path)
                    time.sleep(random.uniform(POLL_MIN_S, POLL_MAX_S))
        finally:
            self._unregister_waiter()

    def _remove_owned_lock(self, force=False):
        base = self.lock_path
        if not force:
            owner = _read_owner(base)
            if not owner or owner.get('token') != self.token:
                return False
        # Detach atomically first.  File-by-file deletion in the live lock path
        # is unsafe: a contender can mkdir between our unlink() calls and then
        # have its fresh owner metadata deleted by the old holder.  Rename makes
        # the whole directory disappear from the mutex namespace in one step.
        tombstone = '%s.released-%d-%d' % (base, os.getpid(), time.time_ns())
        try:
            os.rename(base, tombstone)
        except OSError:
            return False
        # Only files written by this lock implementation are removed.  Unknown
        # forensic files are left in place rather than recursively deleted.
        for name in sorted(KNOWN_FILES):
            try:
                os.unlink(os.path.join(tombstone, name))
            except FileNotFoundError:
                pass
            except OSError:
                pass
        try:
            os.rmdir(tombstone)
            return True
        except OSError:
            return False

    def release(self):
        """Release the mutex if this instance still owns it."""
        if not self.acquired:
            return False
        self.acquired = False
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=2.0)
            self._hb_thread = None
        return self._remove_owned_lock()

    def __enter__(self):
        self.acquire(blocking=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


def acquire(blocking=True, timeout=None, lock_path=LOCK_PATH):
    """Acquire and return a held GpuEngineLock.

    In non-blocking mode, returns None when the lock is already held.  Use
    release(lock) or lock.release() when the critical section ends.
    """
    lock = GpuEngineLock(lock_path=lock_path)
    ok = lock.acquire(blocking=blocking, timeout=timeout)
    return lock if ok else None


def release(lock):
    """Release a lock returned by acquire()."""
    if lock is not None:
        return lock.release()
    return False


@contextmanager
def locked(blocking=True, timeout=None, lock_path=LOCK_PATH):
    """Context-manager form for one GPU-engine critical section."""
    lock = GpuEngineLock(lock_path=lock_path)
    ok = lock.acquire(blocking=blocking, timeout=timeout)
    if not ok:
        yield None
        return
    try:
        yield lock
    finally:
        lock.release()


def _release_when_process_exits(proc, lock):
    try:
        proc.wait()
    except Exception:
        pass
    finally:
        lock.release()


def popen(*args, blocking=True, timeout=None, lock_path=LOCK_PATH, **kwargs):
    """subprocess.Popen under the GPU mutex, released after child exit.

    The child process object is returned exactly as subprocess.Popen returns
    it; callers keep their existing stdin/stdout/stderr protocol handling.
    """
    lock = GpuEngineLock(lock_path=lock_path)
    ok = lock.acquire(blocking=blocking, timeout=timeout)
    if not ok:
        raise GpuLockError('GPU engine lock is held by another process')
    try:
        proc = subprocess.Popen(*args, **kwargs)
    except Exception:
        lock.release()
        raise
    # Deliberately non-daemon: Python may tear daemon threads down before they
    # finish releasing a lock during normal interpreter shutdown.  Harnesses
    # already QUIT/kill their engine before returning, so joining this monitor
    # at exit is the safer default; a forgotten live engine would otherwise
    # leave the GPU mutex stale until pid-reuse evidence accumulated.
    threading.Thread(target=_release_when_process_exits, args=(proc, lock),
                     name='gpu-lock-process-watch').start()
    return proc


__all__ = [
    'GpuEngineLock', 'GpuLockError', 'GpuLockTimeout', 'LOCK_PATH',
    'acquire', 'release', 'locked', 'popen', 'inspect_lock', 'list_waiters',
    'looks_like_lock_candidate', 'process_alive', 'process_info',
]
