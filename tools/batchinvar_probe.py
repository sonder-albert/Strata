#!/usr/bin/env python3
"""Batch-invariance probe: per-request byte identity of parallel-4 merged output
vs serial solo baseline, draft on/off.

Pre-registered decision input (2026-12-07): bpdiag-v2 showed vmerge catastrophic
(2454 prefill rows inside verify windows; r0_essay diverged at token 6) but
sbp-only arm also diverged mildly in 3/7 rows. Hypothesis: byte-identity across
scheduling variants is unreachable in this engine (row composition shifts with
scheduler, MoE kernel dispatch shifts with M). If confirmed, acceptance policy
must become per-request-vs-serial-baseline identity instead of cross-variant
batch invariance.

Design:
  baseline arm: 4 fixed prompts, each generated SOLO (parallel=1, one at a time)
  batch arm:    same 4 prompts, parallel=4 in one serve instance
  draft on/off are separate invocations (--draft arg)
Output: <out> json {rows:[{prompt, ntok_base, ntok_batch, first_diff_pos,
        byte_identical}], counters}
Byte comparison is on emitted token ids, seeds fixed, temperature=0.
"""
import argparse, json, os, subprocess, sys, tempfile, time

EXE = '/Users/sonder/modelbench_tmp/../dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

PROMPTS = [
    ('essay', 'Write a very detailed essay about the history of mathematics. ', 300),
    ('repeat', 'The following is a repetitive pattern: abc abc ' + 'abc ' * 60, 200),
    ('math', 'Solve step by step: A train travels 120 km in 1.5 hours, then 80 km in 45 minutes. What is its average speed for the whole journey? ', 350),
    ('code', 'Write a Python implementation of binary search with detailed comments. ', 250),
]


def load_tok():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKD)


class Serve:
    def __init__(self, model, draft, parallel):
        env = dict(os.environ)
        env['STRATA_METAL_KEEPALIVE_MS'] = '0'
        env['INK_CB'] = env.get('INK_CB', '1')
        self.err = tempfile.mktemp(prefix='binv_err_', suffix='.log')
        errf = open(self.err, 'w')
        self.p = subprocess.Popen([EXE, '--serve', '--native', model, '--draft', draft,
                                   '--parallel', str(parallel), '--max-context', '4096'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=errf, text=True, env=env)
        t0 = time.time()
        while time.time() - t0 < 900:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('engine died before READY: ' + open(self.err).read()[-400:])
            if line.startswith('READY '):
                break

    def generate(self, rid, ids, gen, timeout=900):
        self.p.stdin.write('GENERATE %s %d temperature=0 seed=99 %s\n' % (rid, gen, ','.join(map(str, ids))))
        self.p.stdin.flush()
        return rid

    def collect(self, wanted, timeout=3600):
        """collect TOKEN lines for the wanted request ids until all DONE"""
        out = {r: [] for r in wanted}
        pend = set(wanted)
        t0 = time.time()
        while pend and time.time() - t0 < timeout:
            line = self.p.stdout.readline()
            if not line:
                break
            parts = line.split()
            if len(parts) >= 3 and parts[0] == 'T':
                if parts[1] in out:
                    out[parts[1]].append(int(parts[2]))
            elif len(parts) >= 2 and parts[0] == 'DONE':
                pend.discard(parts[1])
        return out

    def close(self):
        try:
            self.p.stdin.write('QUIT\n'); self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/Users/sonder/dageno-modelbench/sq10.strata')
    ap.add_argument('--draft', default='on')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    tok = load_tok()
    enc = [(name, tok.encode(txt), gen) for name, txt, gen in PROMPTS]

    # baseline: solo sequential
    base = {}
    s1 = Serve(args.model, args.draft, 1)
    try:
        for name, ids, gen in enc:
            rid = 'b_' + name
            s1.generate(rid, ids, gen)
            r = s1.collect([rid])
            base[name] = r[rid]
    finally:
        s1.close()

    # batch: parallel-4 all in flight
    batch = {}
    s4 = Serve(args.model, args.draft, 4)
    try:
        rids = []
        for name, ids, gen in enc:
            rids.append('p_' + name)
            s4.generate('p_' + name, ids, gen)
        r = s4.collect(rids)
        for name, _, _ in enc:
            batch[name] = r['p_' + name]
    finally:
        s4.close()

    rows = []
    for name, ids, gen in enc:
        b, q = base.get(name, []), batch.get(name, [])
        n = min(len(b), len(q))
        fd = next((i for i in range(n) if b[i] != q[i]), -1)
        rows.append({'prompt': name, 'ntok_base': len(b), 'ntok_batch': len(q),
                     'first_diff_pos': fd, 'byte_identical': fd == -1 and len(b) == len(q)})
    ident = sum(1 for r in rows if r['byte_identical'])
    summ = {'draft': args.draft, 'rows': rows, 'n_identical': ident, 'n_rows': len(rows),
            'verdict_input': ('cross-variant byte identity holds' if ident == len(rows)
                              else 'cross-variant identity BROKEN in %d/%d rows -> per-request-vs-serial policy required' % (len(rows) - ident, len(rows)))}
    with open(args.out, 'w') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: summ[k] for k in ('n_identical', 'n_rows', 'verdict_input')}, indent=1))


if __name__ == '__main__':
    main()
