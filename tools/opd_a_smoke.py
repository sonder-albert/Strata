#!/usr/bin/env python3
"""OPD-A smoke: does draft-induced context itself collapse pos1/pos2 acceptance?

Background (research/dspark-live-reversal-rca.md): dspark-distill improved
offline teacher-forced acceptance (+41% prefix_run) yet live coverage collapsed
50.7% -> 20.5%. The Draft-OPD framework (arXiv 2611.20205) explains this as a
state-distribution mismatch: training fed gold contexts; live decoding feeds
the draft its own continuation. OPD-A is the cheap falsifiable smoke of that
mechanism, run BEFORE any OPD-B on-policy retraining is funded.

Protocol (per anchor, greedy, draft on, parallel=2):
  Phase C (collect): generate free-running streams with INK_VERROW_DUMP.
    Within every verify window the draft chain is self-conditioned, and rows
    are logged up to and including the first rejection. The first rejection
    gives (error position e_pos, error token err_tok != gold stream[e_pos]).
  Phase P (probe, iterative deepening, depth d = 1..D):
    induced ctx = prompt + stream[0:e_pos] + chain[0:d]
        where chain[0] = err_tok and chain[1:] are the draft tokens the
        *induced probe itself* produced in earlier rounds (the draft's own
        continuation, correct or not -- exactly the Draft-OPD distribution).
    gold ctx    = prompt + stream[0:e_pos+d]   (same length, same end position)
    Both probes run as one synchronized GENERATE pair (merged verify => verrow
    rows). pos1/pos2 acceptance = ok flags of the probe's FIRST verify window.
    The chain is then extended with the induced probe's observed draft tokens
    (rows i=0..first-rejection inclusive), so deeper rounds need no extra
    construction passes.

Pre-registered decision gate:
  if induced pos1 acceptance at depth 1 drops by more than 30% RELATIVE to gold
  pos1 acceptance at depth 1 (with n >= 20 measured anchors), the draft-induced
  context collapse is confirmed on this machine and OPD-B on-policy retraining
  is justified. Otherwise the mechanism is not confirmed by this smoke.

CPU self-test: --cpu-smoke runs the full pipeline against opd_a_fake_engine.py
(a deterministic line-protocol stand-in). It never loads weights and never
spawns the real strata-inkling binary.
"""
import argparse
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import gpu_lock

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
FAKE = '/Users/sonder/dageno-modelbench/strata-fork/tools/opd_a_fake_engine.py'
HF = '/Users/sonder/dageno-modelbench/hf-orig'

PROMPTS = [
    "Write a Python function that finds the longest palindromic substring in a string, with detailed comments explaining the algorithm.",
    "Explain how attention mechanisms work in transformer neural networks, including the math.",
    "Write a short story about a robot who learns to paint, about 300 words.",
    "Implement a simple LRU cache in C++ with O(1) get and put operations. Explain your design choices.",
    "Count from 1 to 100, one number per line.",
    "Write a detailed technical note about transformer attention, mixture-of-experts routing, and speculative decoding.",
]


def load_tokenizer():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF)


def chat_ids(tok, prompt):
    ids = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = ids['input_ids']
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


class Engine:
    """One serve process, parallel=2, verrow dump enabled. The verrow file is
    ofstream-buffered, so rows are only reliable after the process exits; all
    verrow parsing is post-hoc per session."""

    def __init__(self, exe_cmd, model, verrow_path, parallel=2, max_ctx=4096):
        env = dict(os.environ)
        env['STRATA_METAL_KEEPALIVE_MS'] = '0'
        env['INK_VERROW_DUMP'] = verrow_path
        self.stderr_path = verrow_path + '.stderr.log'
        err = open(self.stderr_path, 'w')
        cmd = list(exe_cmd) + ['--serve', '--native', model, '--draft', 'on',
                               '--parallel', str(parallel), '--max-context', str(max_ctx)]
        popen = subprocess.Popen
        # The deterministic fake engine is a CPU-only protocol stand-in; putting
        # it behind the GPU mutex would make --cpu-smoke depend on unrelated GPU
        # queue state.  Real strata-inkling invocations are mutexed per engine.
        real_engine = any('strata-inkling' in os.path.basename(str(x)) for x in list(exe_cmd)[:1])
        if real_engine:
            popen = gpu_lock.popen
        self.p = popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=err, text=True, env=env)
        self._err_file = err
        self._buf = b''
        t0 = time.time()
        while time.time() - t0 < 900:
            line = self.read_line(remaining=900 - (time.time() - t0))
            if not line:
                raise RuntimeError('engine exited before READY; see ' + self.stderr_path)
            if line.startswith('READY '):
                return
        raise RuntimeError('READY timeout; see ' + self.stderr_path)

    def read_line(self, remaining=120.0):
        """Raw-byte line reader: mixing select() with Python's buffered
        readline() deadlocks when bytes sit in the Python buffer but not the
        pipe, so all reads go through one manual buffer."""
        deadline = time.time() + max(1.0, remaining)
        fd = self.p.stdout.fileno()
        while time.time() < deadline:
            nl = self._buf.find(b'\n')
            if nl >= 0:
                line = self._buf[:nl].decode(errors='replace')
                self._buf = self._buf[nl + 1:]
                return line
            r, _, _ = select.select([fd], [], [], max(0.5, deadline - time.time()))
            if not r:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._buf:
                    line = self._buf.decode(errors='replace')
                    self._buf = b''
                    return line
                return ''
            self._buf += chunk
        raise TimeoutError('engine stdout silent for %.0fs' % remaining)

    def submit(self, req_id, max_new, ids):
        self.p.stdin.write('GENERATE %s %d %s\n' % (req_id, max_new, ','.join(map(str, ids))))
        self.p.stdin.flush()

    def wait_done(self, req_ids, deadline_s=600):
        """Collect T tokens and DONE lines for the given requests."""
        streams = {r: [] for r in req_ids}
        dones = {}
        t0 = time.time()
        while len(dones) < len(req_ids) and time.time() - t0 < deadline_s:
            line = self.read_line(remaining=deadline_s - (time.time() - t0))
            if not line:
                break
            parts = line.split()
            if parts[0] == 'T' and len(parts) >= 3 and parts[1] in streams:
                try:
                    streams[parts[1]].append(int(parts[2]))
                except ValueError:
                    pass
            elif parts[0] == 'DONE' and len(parts) >= 10 and parts[1] in streams:
                try:
                    dones[parts[1]] = {
                        'generated': int(parts[2]),
                        'prompt_len': int(parts[3]),
                        'finish': parts[6],
                        'drafts_accepted': int(parts[7]),
                        'drafts_offered': int(parts[8]),
                        'raw': line.strip(),
                    }
                except (ValueError, IndexError):
                    dones[parts[1]] = {'raw': line.strip(), 'parse_error': True}
        return streams, dones

    def quit(self):
        try:
            self.p.stdin.write('QUIT\n')
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass
        try:
            self._err_file.close()
        except Exception:
            pass


def parse_verrow(path):
    """Parse verrow JSONL post-quit. Returns {slot: [rows in file order]}."""
    by_slot = {}
    if not os.path.exists(path):
        return by_slot
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if 'slot' in r and 'pos' in r and 'i' in r:
                by_slot.setdefault(r['slot'], []).append(r)
    return by_slot


def windows_of(seg_rows, prompt_len):
    """Split one request's rows into verify windows. Rows are already in
    file/append order. Within a window i increments by exactly 1 per row; any
    non-incrementing i starts a new window. (Absolute pos overlaps across
    windows: a verify emits nd+1 rows but only advances the stream by the
    accepted count, so pos is NOT monotonic within a request and must not be
    used for segmentation.) Each row is annotated with sp = pos - prompt_len."""
    wins = []
    cur = []
    prev_i = -1
    for r in seg_rows:
        r = dict(r)
        r['sp'] = r['pos'] - prompt_len
        if cur and r['i'] != prev_i + 1:
            wins.append(cur)
            cur = []
        cur.append(r)
        prev_i = r['i']
    if cur:
        wins.append(cur)
    return wins


def attribute(rows_by_slot, rounds, validation):
    """Map verrow rows to requests. rounds = list of dicts with keys
    first/second -> request records carrying slot/prompt_len/stream. Slot
    assignment is deterministic (rounds are synchronized; first submit ->
    lowest free slot).

    Segmentation is token-driven, not pos-driven: within one request the
    appended row order reproduces the emitted T-stream exactly (the verify
    loop logs a row immediately before emitting its token), so rows are
    consumed against each occupant's emitted stream in order. Rows that match
    no occupant are counted as orphans."""
    per_req = {}
    for slot in sorted(rows_by_slot):
        occupants = []
        for rd in rounds:
            for key in ('first', 'second'):
                if rd[key]['slot'] == slot:
                    occupants.append(rd[key])
        oi = 0           # current occupant index
        consumed = 0     # emitted tokens of current occupant covered so far
        seg_rows = []
        segs = {}        # occupant index -> rows
        orphans = 0
        for r in rows_by_slot.get(slot, []):
            placed = False
            tried = 0
            j = oi
            while j < len(occupants) and tried < 2:
                occ = occupants[j]
                stream = occ['stream']
                k = consumed if j == oi else 0
                # exact-order match, tolerating uncovered gaps (tokens emitted
                # outside the merged-verify path leave no rows): scan forward
                # a few positions before giving up on this occupant
                hit = -1
                for k2 in range(k, min(len(stream), k + 16)):
                    if stream[k2] == r.get('tok'):
                        hit = k2
                        break
                if hit >= 0:
                    if j != oi:
                        # advancing to the next occupant
                        segs.setdefault(oi, []).extend(seg_rows)
                        seg_rows = []
                        oi = j
                        consumed = 0
                    if hit > (consumed if j == oi else 0):
                        validation['skipped_uncovered_tokens'] = validation.get('skipped_uncovered_tokens', 0) + (hit - consumed)
                    seg_rows.append(r)
                    consumed = hit + 1
                    placed = True
                    break
                j += 1
                tried += 1
            if not placed:
                orphans += 1
        if seg_rows:
            segs.setdefault(oi, []).extend(seg_rows)
        if orphans:
            validation['orphan_rows'] = validation.get('orphan_rows', 0) + orphans
        for occ_i, rows in segs.items():
            if occ_i >= len(occupants):
                continue
            occ = occupants[occ_i]
            wins = windows_of(rows, occ['prompt_len'])
            # sanity: coverage of the occupant stream by attributed rows
            occ['row_stream_coverage'] = len(rows) / max(1, len(occ['stream']))
            per_req[occ['req_id']] = wins
    return per_req


def run_pair_session(exe_cmd, model, verrow_path, pairs, max_new, validation):
    """Run one server session over a list of (first_ids, second_ids, meta)
    pairs. Both requests of a pair are submitted back-to-back in synchronized
    rounds, so slot assignment is deterministic (first -> lowest free slot).
    Returns per-request window rows plus request records."""
    try:
        os.unlink(verrow_path)
    except FileNotFoundError:
        pass
    eng = Engine(exe_cmd, model, verrow_path)
    rounds = []
    requests = {}
    try:
        for ids_a, ids_b, meta in pairs:
            ra, rb = meta['id_a'], meta['id_b']
            eng.submit(ra, max_new, ids_a)
            eng.submit(rb, max_new, ids_b)
            streams, dones = eng.wait_done([ra, rb])
            for key, rid, ids in (('first', ra, ids_a), ('second', rb, ids_b)):
                d = dones.get(rid) or {}
                requests[rid] = {
                    'req_id': rid,
                    'stream': streams[rid],
                    'ids': ids,
                    'done': d,
                    'prompt_len': d.get('prompt_len', len(ids)),
                    'slot': 0 if key == 'first' else 1,
                }
            rounds.append({'first': requests[ra], 'second': requests[rb], 'meta': meta})
    finally:
        eng.quit()
    rows_by_slot = parse_verrow(verrow_path)
    per_req = attribute(rows_by_slot, rounds, validation)
    return per_req, requests, rounds


def collect_anchors(per_req, requests, depth_max, max_anchors):
    """Extract anchors: verify windows with a first rejection, so chain[0] is
    a genuine draft error token."""
    anchors = []
    for rid, wins in per_req.items():
        req = requests[rid]
        stream = req['stream']
        for w in wins:
            rows = sorted(w, key=lambda r: r['i'])
            rej = None
            for r in rows:
                if not r.get('ok') and r.get('draft', -1) >= 0:
                    rej = r
                    break
            if rej is None:
                continue
            e_pos = rej['sp']
            err_tok = rej['draft']
            if e_pos >= len(stream) or err_tok == stream[e_pos]:
                continue  # not a true divergence
            if e_pos + depth_max + 2 >= len(stream):
                continue  # need room for gold probes at all depths
            anchors.append({
                'req_id': rid,
                'prompt_index': req.get('prompt_index'),
                'e_pos': e_pos,
                'err_tok': err_tok,
                'gold_tok': stream[e_pos],
                'nd': max(r['i'] for r in rows),
            })
    anchors.sort(key=lambda a: (str(a['req_id']), a['e_pos']))
    if len(anchors) > max_anchors:
        step = len(anchors) / max_anchors
        anchors = [anchors[int(i * step)] for i in range(max_anchors)]
    for i, a in enumerate(anchors):
        a['anchor_index'] = i
    return anchors


def probe_pair_ids(req, stream, e_pos, chain, d):
    gold_ids = req['ids'] + stream[0:e_pos + d]
    ind_ids = req['ids'] + stream[0:e_pos] + chain[:d]
    return gold_ids, ind_ids


def window_pos_stats(win):
    """ok flags of the first window at i=0 (pos1) and i=1 (pos2), plus draft
    tokens up to and including the first rejection (chain-extension material)."""
    if not win:
        return None
    rows = sorted(win, key=lambda r: r['i'])
    out = {}
    for r in rows:
        if r['i'] == 0:
            out['pos1_ok'] = bool(r.get('ok'))
        elif r['i'] == 1:
            out['pos2_ok'] = bool(r.get('ok'))
    ext = []
    for r in rows:
        if r.get('draft', -1) >= 0:
            ext.append(r['draft'])
        if not r.get('ok'):
            break
    out['extension'] = ext
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def run_opd_a(args, exe_cmd, tok, prompts, tag='full'):
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    validation = {}
    model = args.model

    # ---------- phase C: collection ----------
    idsets = [chat_ids(tok, p) for p in prompts]
    pairs = []
    for k in range(0, len(prompts), 2):
        meta = {'id_a': 'c%d' % k, 'id_b': 'c%d' % (k + 1)}
        pairs.append((idsets[k], idsets[k + 1], meta))
    print('[opd-a] phase C: collecting streams (%d pairs x %d tok)' % (len(pairs), args.n_collect), flush=True)
    cpath = str(outdir / 'verrow-collect.jsonl')
    per_req, requests, rounds = run_pair_session(
        exe_cmd, model, cpath, pairs, args.n_collect, validation)
    for k, (ids_a, ids_b, meta) in enumerate(pairs):
        requests[meta['id_a']]['prompt_index'] = 2 * k
        requests[meta['id_b']]['prompt_index'] = 2 * k + 1
    anchors = collect_anchors(per_req, requests, args.depth, args.max_anchors)
    print('[opd-a] anchors with draft-error divergence: %d' % len(anchors), flush=True)

    # ---------- phase P: iterative deepening probes ----------
    chains = {a['anchor_index']: [a['err_tok']] for a in anchors}
    active = {a['anchor_index']: True for a in anchors}
    measurements = []

    for d in range(1, args.depth + 1):
        todo = [a for a in anchors
                if active[a['anchor_index']] and len(chains[a['anchor_index']]) >= d]
        if not todo:
            print('[opd-a] depth %d: no anchors with long enough chains, stopping' % d, flush=True)
            break
        ppairs = []
        for a in todo:
            req = requests[a['req_id']]
            stream = req['stream']
            g_ids, i_ids = probe_pair_ids(req, stream, a['e_pos'], chains[a['anchor_index']], d)
            meta = {'id_a': 'g%d_%d' % (d, a['anchor_index']),
                    'id_b': 'i%d_%d' % (d, a['anchor_index'])}
            ppairs.append((g_ids, i_ids, meta))
        print('[opd-a] depth %d: %d probe pairs' % (d, len(ppairs)), flush=True)
        ppath = str(outdir / ('verrow-probe-d%d.jsonl' % d))
        pper, preqs, prounds = run_pair_session(
            exe_cmd, model, ppath, ppairs, args.probe_new, validation)
        for a in todo:
            ai = a['anchor_index']
            gid = 'g%d_%d' % (d, ai)
            iid = 'i%d_%d' % (d, ai)
            gw = pper.get(gid)
            iw = pper.get(iid)
            gstats = window_pos_stats(gw[0]) if gw else None
            istats = window_pos_stats(iw[0]) if iw else None
            row = {'anchor_index': ai, 'depth': d, 'e_pos': a['e_pos'],
                   'prompt_index': a['prompt_index']}
            if gstats:
                row['gold_pos1_ok'] = gstats.get('pos1_ok')
                row['gold_pos2_ok'] = gstats.get('pos2_ok')
            if istats:
                row['ind_pos1_ok'] = istats.get('pos1_ok')
                row['ind_pos2_ok'] = istats.get('pos2_ok')
            # gold-consistency validation: greedy target is deterministic, so
            # the gold probe's first emitted token must equal stream[e_pos + d]
            req = requests[a['req_id']]
            stream = req['stream']
            gstream = preqs[gid]['stream']
            expect = stream[a['e_pos'] + d] if a['e_pos'] + d < len(stream) else None
            row['gold_consistent'] = (bool(gstream) and expect is not None and gstream[0] == expect)
            measurements.append(row)
            # extend chain from the induced probe's own draft tokens
            if istats and istats['extension']:
                chain = chains[ai]
                for t in istats['extension']:
                    if len(chain) < args.depth + 2:
                        chain.append(t)
                chains[ai] = chain
            else:
                active[ai] = False
                row['terminal'] = 'no_extension_material'

    # ---------- statistics + gate ----------
    def acc_at(depth, group, pos):
        key = '%s_pos%d_ok' % (group, pos)
        xs = [m[key] for m in measurements if m['depth'] == depth and m.get(key) is not None]
        return {'n': len(xs), 'acc': mean([1.0 if x else 0.0 for x in xs])}

    acceptance = {}
    comparison = {}
    for d in range(1, args.depth + 1):
        acceptance[str(d)] = {
            'gold': {'pos1': acc_at(d, 'gold', 1), 'pos2': acc_at(d, 'gold', 2)},
            'induced': {'pos1': acc_at(d, 'ind', 1), 'pos2': acc_at(d, 'ind', 2)},
        }
        g1 = acceptance[str(d)]['gold']['pos1']['acc']
        i1 = acceptance[str(d)]['induced']['pos1']['acc']
        g2 = acceptance[str(d)]['gold']['pos2']['acc']
        i2 = acceptance[str(d)]['induced']['pos2']['acc']
        comparison[str(d)] = {
            'pos1_rel_drop': (g1 - i1) / g1 if g1 and i1 is not None else None,
            'pos2_rel_drop': (g2 - i2) / g2 if g2 and i2 is not None else None,
            'pos1_abs_drop': (g1 - i1) if g1 is not None and i1 is not None else None,
        }

    prim = acceptance.get('1', {})
    g_n = prim.get('gold', {}).get('pos1', {}).get('n', 0)
    i_n = prim.get('induced', {}).get('pos1', {}).get('n', 0)
    rel1 = comparison.get('1', {}).get('pos1_rel_drop')
    min_n = args.min_anchors
    if min(g_n, i_n) < min_n:
        decision = 'inconclusive'
        reason = 'measured anchors at depth 1 below minimum (%d < %d)' % (min(g_n, i_n), min_n)
    elif rel1 is not None and rel1 > args.gate_threshold:
        decision = 'opd_b_justified'
        reason = ('induced-context pos1 acceptance dropped %.1f%% relative to gold '
                  '(threshold %.0f%%): draft-induced context collapse confirmed, '
                  'fund OPD-B on-policy retraining' % (rel1 * 100, args.gate_threshold * 100))
    else:
        decision = 'mechanism_not_confirmed'
        reason = ('induced-context pos1 acceptance drop %.1f%% does not exceed the '
                  'pre-registered %.0f%% threshold' % ((rel1 or 0) * 100, args.gate_threshold * 100))

    consistency = [m['gold_consistent'] for m in measurements if 'gold_consistent' in m]
    result = {
        'created': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
        'tag': tag,
        'model': model,
        'exe': exe_cmd if isinstance(exe_cmd, str) else ' '.join(exe_cmd),
        'params': {
            'n_collect': args.n_collect, 'probe_new': args.probe_new,
            'depth': args.depth, 'max_anchors': args.max_anchors,
            'min_anchors': min_n, 'gate_threshold': args.gate_threshold,
        },
        'protocol': {
            'induced_ctx': 'prompt + gold_stream[0:e_pos] + draft-chain[0:d]; chain[0] is the first-rejection draft token, chain[1:] are the draft tokens the induced probe itself produced (draft self-conditioned continuation = Draft-OPD distribution)',
            'gold_ctx': 'prompt + gold_stream[0:e_pos+d] (same end position, zero draft pollution)',
            'measurement': 'ok flags of the probe FIRST verify window (merged verify, parallel=2); pos1 = i=0 unconditional, pos2 = i=1 conditional on pos1 acceptance (rows are only logged up to the first rejection)',
        },
        'collection': {
            'n_anchors': len(anchors),
            'anchors': anchors,
        },
        'measurements': measurements,
        'acceptance': acceptance,
        'comparison': comparison,
        'gate': {
            'preregistered_threshold_rel_drop': args.gate_threshold,
            'primary_metric': 'pos1 acceptance at depth 1, induced vs gold',
            'depth1_rel_drop_pos1': rel1,
            'min_anchor_requirement': min_n,
            'decision': decision,
            'reason': reason,
        },
        'validation': dict(validation, **{
            'gold_consistency_frac': mean([1.0 if c else 0.0 for c in consistency]),
            'gold_consistency_n': len(consistency),
        }),
    }
    outfile = outdir / ('results.smoke.json' if tag == 'cpu-smoke' else 'results.json')
    with open(outfile, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'acceptance': acceptance, 'comparison': comparison,
                      'gate': result['gate'], 'out': str(outfile)}, indent=2), flush=True)
    return result


def cpu_smoke(args):
    """Full pipeline against the deterministic fake engine. No weights, no GPU,
    never spawns strata-inkling."""
    args.n_collect = 48
    args.probe_new = 6
    args.depth = 2
    args.max_anchors = 8
    args.min_anchors = 3
    prompts = PROMPTS[:4]
    exe_cmd = [sys.executable, FAKE]

    class FakeTok:
        def apply_chat_template(self, msgs, add_generation_prompt=True):
            base = sum((ord(c) * (i + 1)) for i, c in enumerate(msgs[0]['content'])) % 500
            return [1000 + base + j for j in range(12)]

        def decode(self, ids):
            return '<fake>'

    print('[opd-a cpu-smoke] running full pipeline against fake engine', flush=True)
    result = run_opd_a(args, exe_cmd, FakeTok(), prompts, tag='cpu-smoke')
    ok = True
    problems = []
    if result['collection']['n_anchors'] < 1:
        ok = False
        problems.append('no anchors extracted')
    if not result['measurements']:
        ok = False
        problems.append('no probe measurements')
    vfrac = result['validation'].get('gold_consistency_frac')
    if vfrac is not None and vfrac < 0.5:
        ok = False
        problems.append('gold consistency %.2f < 0.5 (alignment broken)' % vfrac)
    for m in result['measurements'][:1]:
        if 'gold_pos1_ok' not in m:
            ok = False
            problems.append('first measurement missing gold_pos1_ok')
    print('[opd-a cpu-smoke] %s%s' % (
        'OK' if ok else 'FAILED',
        (' -- ' + '; '.join(problems)) if problems else ''), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/Users/sonder/dageno-modelbench/sq10-dsparkdistill.strata',
                    help='pack under test (default: the distill pack, the production candidate)')
    ap.add_argument('--exe', default=EXE)
    ap.add_argument('--outdir', default='/Users/sonder/dageno-modelbench/research/opd-a-smoke')
    ap.add_argument('--n-collect', type=int, default=160, help='tokens per collection stream')
    ap.add_argument('--probe-new', type=int, default=8, help='max_new per probe')
    ap.add_argument('--depth', type=int, default=3, help='max induced-chain depth')
    ap.add_argument('--max-anchors', type=int, default=40)
    ap.add_argument('--min-anchors', type=int, default=20, help='minimum measured anchors for a conclusive gate')
    ap.add_argument('--gate-threshold', type=float, default=0.30,
                    help='pre-registered relative pos1 acceptance drop that justifies OPD-B')
    ap.add_argument('--cpu-smoke', action='store_true',
                    help='self-test against the fake engine; never touches GPU or weights')
    args = ap.parse_args()
    if args.cpu_smoke:
        sys.exit(cpu_smoke(args))
    tok = load_tokenizer()
    run_opd_a(args, [args.exe], tok, PROMPTS)


if __name__ == '__main__':
    main()
