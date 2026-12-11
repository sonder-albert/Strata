#!/usr/bin/env python3
"""ink_shim — drop-in replacement for the strata-inkling binary in eval harnesses.

Eval tools spawn `EXE --serve --native MODEL --draft off --parallel P
--max-context C` then talk the GENERATE/T/DONE/QUIT line protocol over
stdin/stdout. This shim presents the identical interface but delegates to the
serve_pool daemon, which owns ONE resident engine per weight/env group. Legs
sharing a group reuse the resident engine instead of paying a fresh
~21 GiB-wired load per leg (the 2026-12-02 watchdog-freeze root cause).

Attach handshake: the shim sends the full cli+env key, waits for the pool's
ready reply, prints `READY pooled` to the harness, then transparently pipes:
  harness stdin -> pool -> engine stdin
  engine stdout -> pool -> harness stdout
QUIT is intercepted: it detaches the shim WITHOUT forwarding QUIT to the
engine (the whole point — the engine outlives the leg). The shim exits when
the harness closes its stdin or the pool connection drops.

A generation after a dirty detach never leaks into a new session: the pool
kills and reloads the engine on any dirty detach, so a freshly attached shim
always talks to a clean engine or a resident one whose previous client
detached clean (all requests DONE — nothing in flight).
"""
import json, os, socket, sys, threading

SOCK = '/tmp/serve_pool.sock'


def parse_cli(argv):
    """Rebuild the real engine cli from shim argv (identity mapping) and
    extract the keying fields."""
    cli = list(argv)
    key = {'cli': cli}
    env = {}
    for k, v in os.environ.items():
        if k.startswith(('INK_', 'STRATA_')):
            env[k] = v
    key['env'] = env
    return cli, key


def main():
    # argv[0] is the shim path; argv[1:] is the exact cli the harness built
    real_exe = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
    cli, key = parse_cli([real_exe] + sys.argv[1:])

    if not os.path.exists(SOCK):
        sys.stderr.write('ink_shim: serve_pool not running (no socket); '
                         'start it with: screen -dmS servepool python3 '
                         'tools/serve_pool.py\n')
        sys.exit(2)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(SOCK)
    except Exception as e:
        sys.stderr.write(f'ink_shim: connect failed: {e}\n')
        sys.exit(2)

    buf = b''
    def send(obj):
        sock.sendall(json.dumps(obj).encode() + b'\n')

    def recv_line(timeout=None):
        nonlocal buf
        while b'\n' not in buf:
            try:
                data = sock.recv(65536)
            except socket.timeout:
                return None
            if not data:
                return ''
            buf += data
        line, buf = buf.split(b'\n', 1)
        return line.decode()

    # attach with retry: pool busy = another leg in flight; the orchestrator is
    # serial so this is rare, but a dropped connection/retry must not kill a leg
    import time as _t
    deadline = _t.time() + 3600
    while True:
        send({'op': 'attach', 'key': key})
        reply = recv_line()
        if reply is None or reply == '':
            sys.stderr.write('ink_shim: pool closed during attach\n')
            sys.exit(2)
        msg = json.loads(reply)
        if msg.get('ok'):
            break
        err = msg.get('error', '')
        if 'pool busy' in err and _t.time() < deadline:
            _t.sleep(20)
            continue
        sys.stderr.write(f"ink_shim: attach refused: {err}\n")
        sys.exit(3)

    # READY handshake toward the harness — identical shape to the real engine
    sys.stdout.write('READY pooled\n')
    sys.stdout.flush()

    def stdin_to_pool():
        """harness stdin -> engine (via pool). QUIT = clean end-of-leg:
        detach clean and EXIT immediately. Harnesses write QUIT then p.wait —
        a shim that waits for stdin EOF deadlocks them forever, because they
        never close the pipe themselves (the 20:46 bug). TextIO iteration is
        line-by-line over a pipe, so no post-QUIT bytes can be lost."""
        clean = True
        try:
            for line in sys.stdin:
                if line.strip() == 'QUIT':
                    try:
                        send({'op': 'detach', 'clean': True})
                    except Exception:
                        pass
                    os._exit(0)
                send({'op': 'stdin', 'data': line})
        except Exception:
            clean = False
        try:
            send({'op': 'detach', 'clean': clean})
        except Exception:
            pass
        os._exit(0)

    t = threading.Thread(target=stdin_to_pool, daemon=True)
    t.start()

    # pool -> harness stdout (main thread; exits when connection drops)
    try:
        while True:
            line = recv_line()
            if line in (None, ''):
                break
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get('op') == 'stdout':
                sys.stdout.write(msg['data'])
                sys.stdout.flush()
    except Exception:
        pass
    os._exit(0)


if __name__ == '__main__':
    main()
