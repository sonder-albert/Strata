#!/usr/bin/env python3
"""GPU-lock behavioral tests.  These never load weights or touch the real engine.

The tests use isolated lock paths under /tmp and tiny Python sleeper processes;
they are safe to run while production GPU work is active.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_lock


WORKER = r'''
import json, os, sys, time
sys.path.insert(0, {tools_dir!r})
import gpu_lock
lock_path = sys.argv[1]
hold_s = float(sys.argv[2])
lock = gpu_lock.acquire(blocking=True, lock_path=lock_path)
t0 = time.time()
time.sleep(hold_s)
lock.release()
t1 = time.time()
print(json.dumps({{"pid": os.getpid(), "start": t0, "end": t1}}), flush=True)
'''


KILLER = r'''
import sys, time
sys.path.insert(0, {tools_dir!r})
import gpu_lock
lock = gpu_lock.acquire(blocking=True, lock_path=sys.argv[1])
time.sleep(float(sys.argv[2]))
# Deliberately no release: parent kills this process with SIGKILL.
'''


class GpuLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='gpu-lock-test-')
        self.lock_path = os.path.join(self.tmp, 'gpu_engine_lock')
        self.tools_dir = os.path.dirname(os.path.abspath(__file__))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _worker_cmd(self, source, *args):
        script = os.path.join(self.tmp, 'worker.py')
        with open(script, 'w') as f:
            f.write(source.format(tools_dir=self.tools_dir))
        return [sys.executable, script, *args]

    def test_two_contenders_serialize(self):
        cmd = self._worker_cmd(WORKER, self.lock_path, '1.0')
        procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for _ in range(2)]
        intervals = []
        for p in procs:
            out, err = p.communicate(timeout=20)
            self.assertEqual(p.returncode, 0, err)
            intervals.append(json.loads(out.strip().splitlines()[-1]))
        a, b = sorted(intervals, key=lambda x: x['start'])
        self.assertGreaterEqual(b['start'], a['end'] - 1e-6,
                                'critical sections overlapped: %r' % intervals)

    def test_sigkilled_holder_is_stolen(self):
        killer_cmd = self._worker_cmd(KILLER, self.lock_path, '30')
        victim = subprocess.Popen(killer_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = __import__('time').time() + 5
            while __import__('time').time() < deadline:
                if os.path.exists(os.path.join(self.lock_path, 'owner.json')):
                    break
                __import__('time').sleep(0.05)
            self.assertTrue(os.path.exists(os.path.join(self.lock_path, 'owner.json')))
            victim.kill()
            victim.wait(timeout=5)

            cmd = self._worker_cmd(WORKER, self.lock_path, '0.1')
            winner = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out, err = winner.communicate(timeout=15)
            self.assertEqual(winner.returncode, 0, err)
            row = json.loads(out.strip().splitlines()[-1])
            self.assertIn('start', row)
            self.assertFalse(os.path.exists(self.lock_path),
                             'winner did not release the lock cleanly')
        finally:
            if victim.poll() is None:
                victim.kill()
                victim.wait(timeout=5)

    def test_nonblocking_reports_contention(self):
        first = gpu_lock.acquire(blocking=False, lock_path=self.lock_path)
        self.assertIsNotNone(first)
        second = gpu_lock.acquire(blocking=False, lock_path=self.lock_path)
        self.assertIsNone(second)
        first.release()
        third = gpu_lock.acquire(blocking=False, lock_path=self.lock_path)
        self.assertIsNotNone(third)
        third.release()

    def test_foreign_pid_reuse_is_stale(self):
        lock = gpu_lock.acquire(blocking=False, lock_path=self.lock_path)
        self.assertIsNotNone(lock)
        owner_path = os.path.join(self.lock_path, 'owner.json')
        with open(owner_path) as f:
            meta = json.load(f)
        shell = subprocess.Popen(['/bin/sh', '-c', 'sleep 20'])
        try:
            meta['pid'] = shell.pid
            meta['process_started_at'] = None
            with open(owner_path, 'w') as f:
                json.dump(meta, f)
            snap = gpu_lock.inspect_lock(self.lock_path)
            self.assertTrue(snap['stale'], snap)
            self.assertIn('owner-pid-reused-by-unrelated-process', snap['reasons'])
        finally:
            shell.kill()
            shell.wait(timeout=5)
            lock.release()


if __name__ == '__main__':
    unittest.main()
