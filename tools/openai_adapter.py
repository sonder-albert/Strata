#!/usr/bin/env python3
"""OpenAI-compatible HTTP shim over the strata-inkling GEN protocol.

Purpose: plug mainstream eval tooling (lm-eval-harness local-completions /
openai-completions, MT-bench runners, etc.) into the serve engine without
touching the engine itself. One adapter process owns one serve subprocess
and multiplexes requests over the GEN protocol.

Endpoints (subset, OpenAI v1):
  POST /v1/completions      {model, prompt, max_tokens, temperature, seed, stop}
  POST /v1/chat/completions {model, messages, max_tokens, temperature, seed}
  GET  /v1/models

Usage:
  openai_adapter.py --serve-binary PATH --model PATH --port 8100 [--parallel 4] \
      [--tokenizer DIR] [--draft off] [--max-context 4096]

Concurrency: up to --parallel simultaneous generations; excess requests queue.
NOTE the shim itself adds no batching logic — the engine's CB scheduler owns that.
"""
import os, sys, json, time, threading, queue, subprocess, argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def log(*a):
    print('[adapter]', *a, file=sys.stderr, flush=True)

class Engine:
    """One serve subprocess + GEN-protocol client with a writer lock."""
    def __init__(self, args):
        env = dict(os.environ)
        env['STRATA_METAL_KEEPALIVE_MS'] = env.get('STRATA_METAL_KEEPALIVE_MS', '0')
        cmd = [args.serve_binary, '--serve', '--native', args.model,
               '--draft', args.draft, '--parallel', str(args.parallel),
               '--max-context', str(args.max_context)]
        log('spawning:', ' '.join(cmd))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env, bufsize=1)
        self.lock = threading.Lock()
        self.pending = {}  # rid -> dict(tokens=[], lp=[], done=Event, meta={})
        self.seq = 0
        # wait READY
        t0 = time.time()
        while time.time() - t0 < 900:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine died before READY')
            if line.startswith('READY '):
                log('engine ready:', line.strip())
                break
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    def _read_loop(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                for st in self.pending.values():
                    st['error'] = 'engine EOF'
                    st['done'].set()
                return
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'T' and len(parts) >= 3:
                st = self.pending.get(parts[1])
                if st is not None:
                    try:
                        st['tokens'].append(int(parts[2]))
                        if len(parts) >= 4:
                            st['lp'].append(float(parts[3]))
                    except ValueError:
                        pass
            elif parts[0] == 'DONE' and len(parts) >= 2:
                st = self.pending.pop(parts[1], None)
                if st is not None:
                    st['finish'] = parts[5] if len(parts) > 5 else 'unknown'
                    st['done'].set()

    def generate(self, ids, max_tokens, temperature, seed, timeout=1800):
        self.seq += 1
        rid = 'oa%d' % self.seq
        st = {'tokens': [], 'lp': [], 'done': threading.Event()}
        self.pending[rid] = st
        with self.lock:
            self.p.stdin.write('GENERATE %s %d temperature=%.4f seed=%d %s\n' % (
                rid, max_tokens, temperature, seed, ','.join(map(str, ids))))
            self.p.stdin.flush()
        ok = st['done'].wait(timeout)
        self.pending.pop(rid, None)
        if not ok:
            return None, 'timeout'
        if 'error' in st:
            return None, st['error']
        return st, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--serve-binary', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--tokenizer', default='/Users/sonder/dageno-modelbench/hf-orig')
    ap.add_argument('--port', type=int, default=8100)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--draft', default='off')
    ap.add_argument('--max-context', type=int, default=4096)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eng = Engine(args)
    sem = threading.Semaphore(args.parallel)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == '/v1/models':
                self._json(200, {'object': 'list', 'data': [
                    {'id': 'strata-inkling', 'object': 'model', 'created': 0, 'owned_by': 'local'}]})
            else:
                self._json(404, {'error': 'not found'})
        def do_POST(self):
            ln = int(self.headers.get('Content-Length', 0))
            try:
                req = json.loads(self.rfile.read(ln) or b'{}')
            except Exception:
                return self._json(400, {'error': 'bad json'})
            if self.path not in ('/v1/completions', '/v1/chat/completions'):
                return self._json(404, {'error': 'not found'})
            chat = self.path.endswith('chat/completions')
            if chat:
                msgs = req.get('messages') or []
                # minimal chat template: concatenate with role markers (Inkling format)
                text = ''
                for m in msgs:
                    role = m.get('role', 'user')
                    text += '<|%s|>%s<|end_message|>' % (role, m.get('content', ''))
                text += '<|assistant|>'
                prompt_ids = tok.encode(text)
            else:
                prompt_ids = tok.encode(req.get('prompt') or '')
            max_tokens = int(req.get('max_tokens') or req.get('max_completion_tokens') or 256)
            temp = float(req.get('temperature') or 0.0)
            seed = int(req.get('seed') or 0)
            with sem:
                st, err = eng.generate(prompt_ids, max_tokens, temp, seed)
            if err:
                return self._json(500, {'error': err})
            text_out = tok.decode(st['tokens'])
            finish = 'stop' if st.get('finish', '').startswith('eos') else 'length'
            if chat:
                resp = {'id': 'chatcmpl-local', 'object': 'chat.completion', 'created': int(time.time()),
                        'model': req.get('model', 'strata-inkling'),
                        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text_out},
                                     'finish_reason': finish}],
                        'usage': {'prompt_tokens': len(prompt_ids), 'completion_tokens': len(st['tokens']),
                                  'total_tokens': len(prompt_ids) + len(st['tokens'])}}
            else:
                resp = {'id': 'cmpl-local', 'object': 'text_completion', 'created': int(time.time()),
                        'model': req.get('model', 'strata-inkling'),
                        'choices': [{'index': 0, 'text': text_out, 'finish_reason': finish}],
                        'usage': {'prompt_tokens': len(prompt_ids), 'completion_tokens': len(st['tokens']),
                                  'total_tokens': len(prompt_ids) + len(st['tokens'])}}
            self._json(200, resp)

    srv = ThreadingHTTPServer(('127.0.0.1', args.port), H)
    log('listening on 127.0.0.1:%d' % args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
