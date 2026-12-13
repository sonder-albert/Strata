"""zombiedisc — zombie-kernel discipline for cloud training payloads (2026-12-13).

Origin: engram v13 postmortem (research/engram-v13-zombie-postmortem.md).
The zombie shape: child process dies or wedges while the kernel wrapper stays
alive; platform status reads RUNNING forever; no watcher can tell life from
death because kernel logs are invisible until the session ends. ~7-9h of
quota burned that way. The fix has three pieces:

  1. PROGRESS MARKER — a JSON file under /kaggle/working (or $ZOMBIEDISC_DIR)
     rewritten atomically at least every few minutes, carrying step/phase/
     timestamp. Kernel output snapshots pick it up even mid-session, so the
     harvester can judge death by marker age (>30min stale = dead) instead of
     trusting kernel status.

  2. EVIDENCE-FIRST — the pre-training validation witness (hit rate etc.)
     must land in the marker BEFORE the training loop starts. If no evidence
     exists 30 minutes after ignition, the run is vacuous by construction and
     the harness must kill itself rather than burn quota. This module's
     EvidenceDeadline thread implements the suicide pact.

  3. EXPLICIT PHASE TRANSITIONS — every long preparation stage (data build,
     download, conversion) writes begin/DONE markers, so a death point can be
     localized to a stage boundary instead of 'the log just stops'.

Usage:
    from zombiedisc import ZombieDisc
    zd = ZombieDisc('engram', deadline_min=30)
    zd.phase('data-build', done=False)   # at stage start
    ...
    zd.phase('data-build', done=True)    # at stage end
    zd.witness('hit_rate', value=0.62)   # pre-training evidence — clears deadline
    ...training loop...
        zd.step(step, loss=..., dt=...)  # every step (writes at most every 60s)

The module never raises into the training path: all IO is best-effort.
"""
import json
import os
import sys
import threading
import time

_DEFAULT_DIR = '/kaggle/working' if os.path.isdir('/kaggle') else os.environ.get('ZOMBIEDISC_DIR', '/tmp')


class ZombieDisc:
    def __init__(self, run_name, deadline_min=30, out_dir=None, min_write_interval=45.0):
        self.run_name = run_name
        self.out_dir = out_dir or os.environ.get('ZOMBIEDISC_DIR') or _DEFAULT_DIR
        os.makedirs(self.out_dir, exist_ok=True)
        self.marker_path = os.path.join(self.out_dir, f'progress_{run_name}.json')
        self.min_write_interval = min_write_interval
        self.t0 = time.time()
        self.state = {
            'run': run_name,
            'pid': os.getpid(),
            'start_time': self.t0,
            'phases': {},
            'witnesses': {},
            'step': -1,
            'last_write': 0.0,
        }
        # merge with any pre-existing marker for the same run name: kernel_main
        # wrapper and the training payload both drive the same file, and the
        # wrapper's phase history must survive the payload's instantiation.
        try:
            if os.path.exists(self.marker_path):
                prev = json.load(open(self.marker_path))
                self.state['phases'].update(prev.get('phases', {}))
                self.state['witnesses'].update(prev.get('witnesses', {}))
                if 'start_time' in prev:
                    self.state['start_time'] = prev['start_time']
                    self.t0 = prev['start_time']
                if prev.get('witnesses'):
                    self._witnessed_pre = True
        except Exception:
            pass
        self._write(force=True)
        # suicide pact: no validation witness within deadline_min -> die loud.
        # daemon thread; if the process wedges the thread wedges with it, which is
        # exactly the zombie shape — but the marker file then goes stale and the
        # HARVESTER-side judge (marker age) catches it. The thread handles the
        # live-but-vacuous case.
        self._deadline = deadline_min
        self._witnessed = False
        t = threading.Thread(target=self._deadline_watch, daemon=True, name='zombiedisc-deadline')
        t.start()

    def _deadline_watch(self):
        time.sleep(self._deadline * 60)
        if not self._witnessed and not getattr(self, '_witnessed_pre', False):
            sys.stderr.write(
                f'FATAL zombiedisc: no validation witness within {self._deadline}min — '
                'run is vacuous by construction (engram-v13 lesson); exiting rather than burning quota\n')
            sys.stderr.flush()
            self.phase('zombiedisc-suicide', done=True)
            os._exit(41)

    def _write(self, force=False):
        now = time.time()
        if not force and (now - self.state['last_write']) < self.min_write_interval:
            return
        self.state['last_write'] = now
        self.state['marker_age_ok'] = True
        self.state['elapsed_s'] = round(now - self.t0, 1)
        tmp = self.marker_path + '.tmp'
        try:
            with open(tmp, 'w') as f:
                json.dump(self.state, f)
            os.replace(tmp, self.marker_path)
        except Exception:
            pass  # best-effort: never kill training over marker IO

    def phase(self, name, done=False):
        self.state['phases'][name] = {'done': done, 'time': time.time()}
        self._write(force=True)

    def witness(self, name, **fields):
        """pre-training evidence. First witness clears the suicide deadline."""
        self.state['witnesses'][name] = {'time': time.time(), **fields}
        self._witnessed = True
        self._write(force=True)

    def step(self, step, **fields):
        self.state['step'] = step
        self.state['step_fields'] = {k: v for k, v in fields.items()
                                     if isinstance(v, (int, float, str, bool))}
        self._write()


def marker_age_seconds(path):
    """harvester-side judge: how stale is this marker file? None = missing."""
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return None


def verdict_for_marker(path, stale_after=1800):
    """harvester-side one-liner verdict: 'alive' | 'STALE' | 'missing'."""
    age = marker_age_seconds(path)
    if age is None:
        return 'missing'
    return 'alive' if age < stale_after else 'STALE'
