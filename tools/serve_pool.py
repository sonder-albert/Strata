#!/usr/bin/env python3
"""serve_pool — resident weight-grouped serve daemon for the strata eval pipeline.

THE problem this solves (2026-12-02 postmortem): every eval leg used to spawn a
fresh strata-inkling --serve process. One leg pins ~21 GiB of wired memory on
this 32 GiB Mac (IOAccelerator + KV slots — invisible in process RSS), the
machine's watchdog-reset zone is ~24 GiB, and the kill/reload cycle already
wedged the machine twice. Weights are zero-copy mmap'd so REUSE is cheap;
process churn was pure waste and mortal risk.

Design:
  - Owns at most ONE resident serve process (KV/GPU buffers can't coexist).
  - Keyed by (model, parallel, maxctx, extra flags, INK_* env fingerprint):
    a leg whose key differs retires the resident process and loads fresh.
    Queue order groups same-key legs, so most legs reuse the resident engine.
  - Clients are thin shims (ink_shim.py) connecting over a unix socket.
    One client at a time (gpu_lock serializes evals anyway).
  - Clean detach (all requests DONE) keeps the engine resident.
    Dirty detach (timecap truncation, client death mid-flight) invalidates
    the engine — reload on next attach. Correctness over reuse.
  - Does NOT use gpu_lock for the resident engine (deadlock: eval harnesses
    hold gpu_lock around the shim itself — pool would wait on a lock held by
    its own client). Serialization comes from the harnesses instead: each
    shim's attach waits until the pool is free, so the resident engine is
    implicitly single-tenant. Stray non-harness GPU work (a manual popen)
    can still collide — same exposure as the old chains had with --no-lock,
    and gpurun's probe+memwatch are the backstops.
  - Honors /tmp/gpu_embargo.flag, crisis flag and wired ceiling before
    (re)loading — same gates as gpurun.
  - Memory sentinel: if wired exceeds WIRED_RETIRE_MB at attach time, the
    resident engine is retired and reloaded rather than stacking.

Socket protocol (line-based JSON on /tmp/serve_pool.sock):
  -> {"op":"attach","key":{...},"cli":[...],"env":{...}}
  <- {"ok":true,"event":"attached","reused":true|false} or {"ok":false,"error":...}
  -> {"op":"stdin","data":"GENERATE ...\n"}        (client -> engine)
  <- {"op":"stdout","data":"T r0 123\n"}           (engine -> client, streamed)
  -> {"op":"detach","clean":true|false}
  -> {"op":"quit"}                                  (immediate engine teardown)
"""
import json, os, select, signal, socket, subprocess, sys, threading, time

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import gpu_lock

SOCK = '/tmp/serve_pool.sock'
STATE = '/tmp/serve_pool_state.json'
LOGP = '/tmp/serve_pool.log'
IDLE_RELEASE_S = 600
WIRED_RETIRE_MB = 20000   # retire+reload rather than stack past this at attach
WIRED_HARD_MB = 23000     # never attach at all above this (watchdog zone)

def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    with open(LOGP, 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)

def wired_mb():
    try:
        out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if 'wired down' in line:
                return int(line.split(':')[1].strip().rstrip('.')) * 16384 // (1024 * 1024)
    except Exception:
        pass
    return None

def env_fingerprint(env):
    """INK_*/STRATA_* vars that shape engine behavior; sorted for stable keying."""
    keys = sorted(k for k in env if k.startswith(('INK_', 'STRATA_')))
    return tuple((k, env[k]) for k in keys)

class ServePool:
    def __init__(self):
        self.proc = None            # subprocess.Popen of strata-inkling
        self.key = None             # dict of the resident engine's key
        self.dirty = False          # True => must reload before next attach
        self.lock_held = False
        self.client = None          # active client connection
        self.client_addr = None
        self.last_client_detach = time.time()
        self.lock = threading.Lock()
        self.reader_thread = None
        self.stop = False
        self._lock_obj = None
        # liveness telemetry: counts distinguish 'engine never got the work'
        # from 'got it but stalls' — the 2026-12-03 loopstress deadlock class
        self.n_stdin_fwd = 0        # GENERATE/QUIT lines relayed client->engine
        self.n_stdout_fwd = 0       # T/DONE lines relayed engine->client
        self.t_last_stdin = 0.0
        self.t_last_stdout = 0.0

    # ---------- engine lifecycle ----------
    def acquire_gpu_lock(self):
        if self.lock_held:
            return True
        try:
            # gpu_lock intentionally unused for resident engines (see module
            # docstring). This path only matters for non-shim native jobs.
            self._lock_obj = gpu_lock.acquire(blocking=False)
            if self._lock_obj is None:
                log('gpu_lock acquire returned None')
                return False
            self.lock_held = True
            log('gpu_lock acquired')
            return True
        except Exception as e:
            log(f'gpu_lock acquire failed: {e}')
            return False

    def release_gpu_lock(self):
        if self.lock_held:
            try:
                self._lock_obj.release()
            except Exception:
                pass
            self._lock_obj = None
            self.lock_held = False
            log('gpu_lock released')

    def engine_alive(self):
        return self.proc is not None and self.proc.poll() is None

    def kill_engine(self, reason):
        if self.proc is None:
            return
        pid = self.proc.pid
        log(f'killing engine pid={pid} reason={reason}')
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self.proc = None
        self.key = None
        self.dirty = False

    def start_engine(self, key):
        cli = key['cli']
        env = dict(os.environ)
        env.update(key.get('env', {}))
        log(f"starting engine: {' '.join(cli[:6])}... key-env={len(key.get('env', {}))} vars")
        # Per-engine stderr path. The old single /tmp/inkengine_pool.stderr was
        # opened with 'w' on every load, so the next key-change erased the previous
        # engine's diagnostics. That destroyed the 2026-12-03 INK_EF_PROF evidence:
        # the probe leg completed, then ifeval's fresh engine overwrote the file
        # before anyone could read the encode/gpu lines. Keep a compatibility
        # symlink at the old path for live inspection, but never let a later
        # engine truncate an earlier engine's log.
        ts = time.strftime('%Y%m%d-%H%M%S')
        model_tag = 'engine'
        try:
            if '--native' in cli:
                model_tag = os.path.splitext(os.path.basename(cli[cli.index('--native') + 1]))[0]
        except Exception:
            pass
        safe_tag = ''.join(c if c.isalnum() or c in '._-' else '_' for c in model_tag)[:80]
        errpath = f'/tmp/inkengine_pool_{safe_tag}_{ts}.stderr'
        errf = open(errpath, 'w')
        try:
            tmplink = '/tmp/inkengine_pool.stderr.tmp'
            if os.path.exists(tmplink):
                os.unlink(tmplink)
            os.symlink(errpath, tmplink)
            os.replace(tmplink, '/tmp/inkengine_pool.stderr')
        except Exception as e:
            log(f'stderr symlink update failed (non-fatal): {e}')
        self.engine_stderr_path = errpath
        self.proc = subprocess.Popen(cli, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=errf, text=True, env=env, bufsize=1)
        self.key = key
        self.dirty = False
        # single reader thread owns stdout from birth. NEVER mix select() with
        # buffered readline — the READY line lands in userspace buffer and
        # select then waits forever on an empty pipe (the 20:42 wedge).
        self.ready_event = threading.Event()
        self.start_reader()
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                log('engine died during startup')
                return False
            if self.ready_event.wait(timeout=5):
                log(f'engine READY in {time.time()-t0:.0f}s pid={self.proc.pid}')
                return True
        self.kill_engine('startup-timeout')
        return False

    # ---------- attach / detach ----------
    def gates_ok(self):
        if os.path.exists('/tmp/gpu_embargo.flag'):
            return False, 'embargo active'
        try:
            ts = float(open('/tmp/memory_crisis.flag').read().strip())
            if time.time() - ts < 3600:
                return False, 'crisis cooldown'
        except Exception:
            pass
        w = wired_mb()
        if w is not None and w >= WIRED_HARD_MB:
            return False, f'wired {w}MB in watchdog zone'
        return True, ''

    def attach(self, key, conn):
        with self.lock:
            ok, why = self.gates_ok()
            if not ok:
                return False, f'gate: {why}'
            if self.client is not None and self.client is not conn:
                return False, 'pool busy — another eval leg is active'
            same = (self.key is not None and self.key['cli'] == key['cli']
                    and self.key.get('env', {}) == key.get('env', {}))
            w = wired_mb()
            if self.engine_alive() and same and not self.dirty:
                if w is not None and w >= WIRED_RETIRE_MB:
                    log(f'wired {w}MB >= retire threshold — reloading rather than stacking')
                    self.kill_engine('wired-retire')
                else:
                    log('attach: reusing resident engine')
                    self.client = conn
                    return True, 'reused'
            elif self.engine_alive():
                self.kill_engine('key-change' if not self.dirty else 'dirty')
            if not self.start_engine(key):
                return False, 'engine failed to start'
            self.client = conn
            return True, 'loaded'

    def detach(self, clean):
        with self.lock:
            if self.client is None:
                return  # idempotent: a clean detach already happened; the
                        # socket close that follows must NOT downgrade to dirty
            log(f'detach clean={clean}')
            if not clean:
                self.dirty = True
                # any in-flight requests poison the stream for the next client
                self.kill_engine('dirty-detach')
            self.client = None
            self.last_client_detach = time.time()

    # ---------- io relay ----------
    def start_reader(self):
        def reader():
            while self.engine_alive() and not self.stop:
                line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith('READY '):
                    try:
                        self.ready_event.set()
                    except Exception:
                        pass
                    continue  # READY is pool-internal; clients never see it
                c = self.client
                if c is not None:
                    try:
                        c.sendall(json.dumps({'op': 'stdout', 'data': line}).encode() + b'\n')
                        self.n_stdout_fwd += 1
                        self.t_last_stdout = time.time()
                    except Exception:
                        pass
            log('engine reader exited')
            # Engine stdout EOF (crash) or exit while a client is attached: drop the
            # client connection so the shim fails fast instead of blocking forever on
            # recv for tokens that can never arrive. Deliberate kill_engine for a dirty
            # detach also lands here — the client already got detached/EOF'd by its own
            # close, so closing again is a no-op.
            c = self.client
            if c is not None:
                try:
                    c.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    c.close()
                except Exception:
                    pass
        self.reader_thread = threading.Thread(target=reader, daemon=True)
        self.reader_thread.start()

    def to_engine(self, data):
        if self.engine_alive():
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
                self.n_stdin_fwd += 1
                self.t_last_stdin = time.time()
            except Exception as e:
                log(f'engine stdin write failed: {e}')

    def idle_check_loop(self):
        while not self.stop:
            time.sleep(60)
            with self.lock:
                if (self.client is None and self.engine_alive()
                        and time.time() - self.last_client_detach > IDLE_RELEASE_S):
                    self.kill_engine('idle-timeout')
                    self.release_gpu_lock()

def handle_client(conn, pool):
    buf = b''
    attached = False          # THIS connection became the pool's client at some point
    try:
        while True:
            data = conn.recv(65536)
            if not data:
                # client died — treat as dirty detach (state unknown), but ONLY if this
                # connection actually owns the session. A read-only status probe or a
                # refused-attacher closing its socket must not kill the active leg's
                # engine (the 2026-12-03 deadlock class: probe EOF -> dirty detach ->
                # mid-run engine kill -> shim/harness/pool three-way silent wait).
                if attached and pool.client is conn:
                    pool.detach(clean=False)
                return
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                try:
                    msg = json.loads(line.decode())
                except Exception:
                    continue
                op = msg.get('op')
                if op == 'attach':
                    ok, how = pool.attach(msg['key'], conn)
                    if ok:
                        attached = True
                    conn.sendall(json.dumps({'ok': ok, 'event': how if ok else 'error',
                                             'error': None if ok else how}).encode() + b'\n')
                elif op == 'stdin':
                    if attached and pool.client is conn:
                        pool.to_engine(msg['data'])
                elif op == 'detach':
                    if attached and pool.client is conn:
                        pool.detach(clean=bool(msg.get('clean')))
                elif op == 'quit':
                    pool.kill_engine('client-quit-request')
                elif op == 'status':
                    conn.sendall(json.dumps({
                        'ok': True, 'engine_alive': pool.engine_alive(),
                        'dirty': pool.dirty, 'lock_held': pool.lock_held,
                        'wired_mb': wired_mb(),
                        'n_stdin_fwd': pool.n_stdin_fwd,
                        'n_stdout_fwd': pool.n_stdout_fwd,
                        'stdin_age_s': round(time.time() - pool.t_last_stdin) if pool.t_last_stdin else None,
                        'stdout_age_s': round(time.time() - pool.t_last_stdout) if pool.t_last_stdout else None,
                        'engine_pid': pool.proc.pid if pool.proc else None}).encode() + b'\n')
    except Exception as e:
        log(f'client handler error: {e}')
        # Ownership-guarded, same as the EOF path: an EBADF/EINTR on a READ-ONLY
        # status probe or a refused attacher must NEVER invalidate the active
        # leg's engine. The 15:15 incident: reader closed the client socket on
        # engine reload, the handler's recv raised EBADF, and this bare detach
        # killed the freshly loaded replacement engine — a self-perpetuating
        # dirty-detach cascade that masqueraded as the "loopstress deadlock".
        if attached and pool.client is conn:
            pool.detach(clean=False)

def main():
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    pool = ServePool()
    threading.Thread(target=pool.idle_check_loop, daemon=True).start()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    os.chmod(SOCK, 0o600)
    srv.listen(4)
    log('serve_pool listening')
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle_client, args=(conn, pool), daemon=True).start()

if __name__ == '__main__':
    main()
