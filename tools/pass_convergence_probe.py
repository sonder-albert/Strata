#!/usr/bin/env python3
"""pass_convergence_probe.py — wave31 gate experiment for the whole loop-spec family
(DAS-MatureV / LoopSkim / Floodgates / ELGO ports).

Question: do the per-pass attention inputs (raw q/k/v projections) of Inkling-2-Mini's
looped core CONVERGE across passes 0->1->2? DAS-MatureV assumes Q/K ripen early while V
ripens late; LoopSkim/LoopSpec assume shallow readouts are usable at all. Inkling is a
fixed-3-pass checkpoint with no all-depth supervision, so this is an empirical property
of the weights, measurable with zero training.

Artifacts consumed (all produced by the engine, env-gated, default-off):
  INK_QKV_TAP=<file>     per-decode-step raw projection outputs per visit (binary + .meta.json)
  INK_TOPK_DUMP=<file>   per-decode-step per-visit expert top-8 ids (binary + .meta.json)
  INK_HTAP=<file>        hidden-state taps at pass boundaries {6,18,30,42} (existing facility)

Subcommands:
  collect   drive a serve session (~20 short prompts x gen64) with the three env taps on.
            Refuses to start while another weight-loading process holds /tmp/gpu_engine_lock
            unless --force is given (wave discipline: one GPU weight loader at a time).
  analyze   parse the artifacts, compute:
              (a) per-layer/pass-pair cosine similarity of q/k/v (adjacent passes + vs-final)
              (b) shallow-readout agreement replay (pass-boundary hidden -> unembed argmax vs
                  final-pass readout and vs actual next token; cross-check of the 1.9-2.4% prior)
              (c) adjacent-pass expert-set Jaccard per layer
            writes JSON report + prints a human summary with the pre-registered verdict.
  selftest  format/parser validation on synthetic records (no GPU, no weights).

Verdict thresholds (pre-registered, wave31):
  mean adjacent-pass cos(q) AND cos(k) >= 0.90 in pass pair (1,2) across core layers
      => projections ripe by pass 2; DAS-style shallow-query/deep-V port has a substrate.
  mean cos in (1,2) < 0.70 for q or k
      => no convergence; loop-spec family port DEAD, consistent with the 1.9-2.4% logits prior.
  between: gray zone, port only behind a training adapter (Floodgates line).
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXE_DEFAULT = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL_DEFAULT = os.environ.get('PROBE_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
OUT_DEFAULT = os.path.expanduser('~/dageno-modelbench/research/pass-convergence')
HF_BF16 = '/Users/sonder/dageno-modelbench/hf-bf16/model.safetensors'

D_HIDDEN = 2304
UNPADDED = 200058
GPU_LOCK = '/tmp/gpu_engine_lock'

# 20 short prompts spanning prose/code/math/multilingual so ripeness is not a genre artifact.
PROMPTS = [
    'Write a short story about a lighthouse keeper who discovers a strange tide.',
    'Explain photosynthesis to a ten year old in three paragraphs.',
    'Write a Python function that computes the edit distance between two strings.',
    'Solve step by step: what is 17 times 23 plus 19?',
    'Describe the history of the printing press in four sentences.',
    'Write a bash one-liner that counts lines in all files of a directory.',
    'What are the main causes of the French revolution? Answer concisely.',
    'Write a haiku about the first snow of winter.',
    'Solve step by step: a shop sells apples at 3 for 5 dollars. How much for 24 apples?',
    'Explain the difference between a mutex and a semaphore.',
    'Write a short dialogue between a teacher and a curious student about gravity.',
    'List five uses of machine learning in medicine with one sentence each.',
    '用中文写一段关于秋天山林的描写,一百字左右。',
    'Write a JavaScript snippet that debounces a function.',
    'Solve step by step: if a rectangle has perimeter 36 and width 5, what is its area?',
    'Summarize the plot of Romeo and Juliet in three sentences.',
    'Write a SQL query that finds the top 10 customers by total order value.',
    'Explain why the sky is blue in two short paragraphs.',
    'Write a limerick about a cat who learned to type.',
    'Solve step by step: convert 98.6 degrees Fahrenheit to Celsius.',
]


# ----------------------------------------------------------------------------- collect

def collect(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    got_lock = False
    if not args.force:
        try:
            os.mkdir(GPU_LOCK)
            got_lock = True
        except FileExistsError:
            sys.exit('GPU engine lock %s exists — another weight-loading process is active. '
                     'Refusing to start. Rerun with --force only when the queue is free.' % GPU_LOCK)
    try:
        _collect_inner(args, out)
    finally:
        if got_lock:
            try:
                os.rmdir(GPU_LOCK)
            except OSError:
                pass


def _collect_inner(args, out):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        sys.exit('need transformers (run with /opt/anaconda3/envs/pytorch_venv/bin/python)')
    tok = AutoTokenizer.from_pretrained(TOKD)

    qkv = str(out / 'qkvtap.bin')
    tkd = str(out / 'topkdump.bin')
    htp = str(out / 'htap.bin')
    for f in (qkv, tkd, htp, qkv + '.meta.json', tkd + '.meta.json'):
        if os.path.exists(f):
            os.unlink(f)

    env = dict(os.environ)
    env['INK_QKV_TAP'] = qkv
    env['INK_TOPK_DUMP'] = tkd
    env['INK_HTAP'] = htp  # default visits {6,18,30,42} = shallow/pass0-end/pass1-end/pass2-end
    env['INK_TRACE_EXPERTS'] = '1'
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    errpath = str(out / 'engine.stderr')
    sf = open(errpath, 'w')
    p = subprocess.Popen([args.exe, '--serve', '--native', args.model, '--draft', 'off',
                          '--parallel', str(args.parallel), '--max-context', str(args.max_ctx)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=sf, text=True, env=env)
    t0 = time.time()
    ready = False
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('READY '):
            ready = True
            break
    if not ready:
        p.kill()
        sf.close()
        sys.exit('engine never became READY; see %s' % errpath)

    jobs = [('p%02d' % i, tok.encode(txt), args.gen) for i, txt in enumerate(PROMPTS[:args.n])]
    outs, active, pending, done_ct = {}, set(), list(jobs), 0

    def submit(job):
        rid, ids, gen = job
        p.stdin.write('GENERATE %s %d ' % (rid, gen) + ','.join(map(str, ids)) + '\n')
        p.stdin.flush()

    while pending and len(active) < args.parallel:
        j = pending.pop(0)
        submit(j)
        active.add(j[0])
    while done_ct < len(jobs) and time.time() - t0 < 7200:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('T '):
            parts = line.split()
            outs.setdefault(parts[1], []).append(int(parts[2]))
        elif line.startswith('DONE '):
            rid = line.split()[1]
            done_ct += 1
            active.discard(rid)
            while pending and len(active) < args.parallel:
                j = pending.pop(0)
                submit(j)
                active.add(j[0])
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        p.wait(timeout=60)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    sf.close()
    ntok = sum(len(v) for v in outs.values())
    elapsed = time.time() - t0
    # witness check: the tap must have actually fired, anti-vacuity rule (wave27e lesson)
    qsize = os.path.getsize(qkv) if os.path.exists(qkv) else 0
    witness = False
    try:
        witness = any('QKV_TAP' in l for l in open(errpath))
    except OSError:
        pass
    print('collect: %d/%d prompts done, %d tokens in %.0fs; qkvtap.bin=%d bytes witness=%s'
          % (done_ct, len(jobs), ntok, elapsed, qsize, witness))
    if qsize == 0 or not witness:
        sys.exit('VACUOUS RUN: qkv tap produced no data or no witness line — do not analyze.')
    with open(out / 'collect_meta.json', 'w') as f:
        json.dump({'n_prompts': done_ct, 'n_tokens': ntok, 'elapsed_s': round(elapsed, 1),
                   'gen': args.gen, 'model': args.model, 'exe': args.exe,
                   'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)


# ----------------------------------------------------------------------------- parsing

def load_qkv(path):
    """Returns (meta, pos array, tok array, data [n_rec, n_visits, stride])."""
    meta = json.load(open(path + '.meta.json'))
    stride = meta['dims']['visit_stride']
    nv = meta['n_visits']
    rec = 32 + nv * stride * 4
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // rec
    raw = raw[:n * rec].reshape(n, rec)
    hdr = raw[:, :32].copy().view(np.int32).reshape(n, 8)
    assert (hdr[:, 0] == 0x514B5654).all(), 'bad QKVT magic'
    pos = hdr[:, 2]
    tok = hdr[:, 3]
    data = raw[:, 32:].copy().view(np.float32).reshape(n, nv, stride)
    return meta, pos, tok, data


def load_topk(path):
    meta = json.load(open(path + '.meta.json'))
    nv, tk = meta['n_visits'], meta['top_k']
    rec = 32 + nv * tk * 4
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // rec
    raw = raw[:n * rec].reshape(n, rec)
    hdr = raw[:, :32].copy().view(np.int32).reshape(n, 8)
    assert (hdr[:, 0] == 0x544B4431).all(), 'bad TKD1 magic'
    ids = raw[:, 32:].copy().view(np.int32).reshape(n, nv, tk)
    return meta, hdr[:, 2], hdr[:, 3], ids


def load_htap(path):
    rec = 12 + D_HIDDEN * 4
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // rec
    raw = raw[:n * rec].reshape(n, rec)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    tok = raw[:, 4:8].copy().view(np.int32).reshape(-1)
    tag = raw[:, 8:12].copy().view(np.int32).reshape(-1)
    hid = raw[:, 12:].copy().view(np.float32).reshape(n, D_HIDDEN)
    return pos, tok, tag, hid


# ----------------------------------------------------------------------------- analysis

def _cos(a, b):
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    denom[denom == 0] = 1e-30
    return (a * b).sum(-1) / denom


def qkv_ripeness(meta, data):
    """Per core layer li in 0..11: passes at visits core_start + p*ncore + li.
    Returns per-tensor per-layer mean cosine for adjacent pairs and vs final pass."""
    cs, ce, npass = meta['core_start'], meta['core_end'], meta['num_passes']
    ncore = ce - cs
    qd, kvd = meta['dims']['q'], meta['dims']['kv']
    out = {}
    for name, sl in (('q', slice(0, qd)), ('k', slice(qd, qd + kvd)), ('v', slice(qd + kvd, qd + 2 * kvd))):
        per_layer = {}
        for li in range(ncore):
            vpass = [cs + p * ncore + li for p in range(npass)]
            vec = [data[:, v, sl] for v in vpass]  # [n_rec, dim] per pass
            rows = {}
            for p in range(npass - 1):
                rows['cos_p%d_p%d' % (p, p + 1)] = _cos(vec[p], vec[p + 1])
            for p in range(npass - 1):
                rows['ripe_p%d_final' % p] = _cos(vec[p], vec[npass - 1])
            per_layer[li] = rows
        out[name] = per_layer
    # aggregate: mean over layers then over records
    agg = {}
    for name, per_layer in out.items():
        keys = sorted(next(iter(per_layer.values())).keys())
        lmeans = {}
        for li, rows in sorted(per_layer.items()):
            lmeans[str(li)] = {k: round(float(rows[k].mean()), 4) for k in keys}
        agg[name] = {
            'per_layer_mean': lmeans,
            'overall_mean': {k: round(float(np.mean([rows[k].mean() for rows in per_layer.values()])), 4) for k in keys},
            'overall_p10': {k: round(float(np.quantile(np.concatenate([rows[k] for rows in per_layer.values()]), 0.1)), 4) for k in keys},
        }
    return agg


def expert_jaccard(meta, ids):
    cs, ce, npass = meta['core_start'], meta['core_end'], meta['num_passes']
    ncore = ce - cs
    per_layer = {}
    for li in range(ncore):
        vpass = [cs + p * ncore + li for p in range(npass)]
        sets = [[set(ids[r, v].tolist()) for v in vpass] for r in range(ids.shape[0])]
        rows = {}
        for p in range(npass - 1):
            key = 'jac_p%d_p%d' % (p, p + 1)
            vals = []
            for r in range(ids.shape[0]):
                a, b = sets[r][p], sets[r][p + 1]
                u = len(a | b)
                vals.append(len(a & b) / u if u else 0.0)
            rows[key] = float(np.mean(vals))
        per_layer[li] = rows
    keys = sorted(next(iter(per_layer.values())).keys())
    overall = {k: round(float(np.mean([rows[k] for rows in per_layer.values()])), 4) for k in keys}
    # analytic random baseline: E|inter| = k^2/n_exp hypergeometric mean, union = 2k - inter
    k = meta['top_k']
    ei = k * k / 128.0
    rand_j = ei / (2 * k - ei)
    return {'per_layer_mean': {str(li): {kk: round(vv, 4) for kk, vv in rows.items()}
                               for li, rows in sorted(per_layer.items())},
            'overall_mean': overall,
            'random_baseline': round(rand_j, 4),
            'note': 'per-step Jaccard of the 8-expert sets, same physical layer across adjacent passes'}


def shallow_readout(htap_path):
    """Replay of shallow_logits_probe on the pass-boundary htap: agreement of the
    pass-end hidden readout with the deepest readout and with the actual next token."""
    if not (os.path.exists(HF_BF16) and os.path.exists(htap_path)):
        return {'status': 'unavailable',
                'reason': 'hf-bf16 unembed or htap file missing; agreement replay skipped'}
    try:
        import torch  # noqa: F401
        from safetensors import safe_open
    except ImportError:
        return {'status': 'unavailable', 'reason': 'torch/safetensors missing in this python'}
    with safe_open(HF_BF16, framework='pt') as f:
        W = nw = None
        for k in f.keys():
            if 'unembed' in k:
                W = f.get_tensor(k).float().numpy()[:UNPADDED]
            if k.endswith('llm.norm.weight'):
                nw = f.get_tensor(k).float().numpy()
    if W is None or nw is None:
        return {'status': 'unavailable', 'reason': 'unembed/norm tensors not found in hf-bf16'}

    pos, tok, tag, hid = load_htap(htap_path)
    ntag = int(tag.max()) + 1 if len(tag) else 0
    if ntag < 2:
        return {'status': 'unavailable', 'reason': 'fewer than 2 htap targets present'}

    def rmsnorm(h, w, eps=1e-6):
        ms = (h * h).mean(-1, keepdims=True)
        return h / np.sqrt(ms + eps) * w

    layers = {}
    for t in range(ntag):
        m = tag == t
        order = np.argsort(pos[m], kind='stable')
        layers[t] = (pos[m][order], tok[m][order], hid[m][order])
    ref_t = max(layers, key=lambda t: len(layers[t][0]))
    ref_pos = layers[ref_t][0]
    pos_in_all = None
    for t in layers:
        s = set(layers[t][0].tolist())
        pos_in_all = s if pos_in_all is None else (pos_in_all & s)
    keep = np.array([pp in pos_in_all for pp in ref_pos])

    def aligned(t):
        pp, tk, h = layers[t]
        idx = {int(x): i for i, x in enumerate(pp)}
        sel = np.array([idx[int(x)] for x in ref_pos[keep]])
        return h[sel]

    def argmax_of(h):
        hn = rmsnorm(h, nw)
        best = np.zeros(len(h), dtype=np.int64)
        for i0 in range(0, len(h), 32):
            best[i0:i0 + 32] = (hn[i0:i0 + 32] @ W.T).argmax(-1)
        return best

    tags_sorted = sorted(layers)
    final_t = tags_sorted[-1]  # deepest readout in the dump (pass2-end tap at visit 42)
    top1 = {t: argmax_of(aligned(t)) for t in tags_sorted}
    final = top1[final_t]
    # actual next token as gold reference
    pp, tk, _ = layers[ref_t]
    idx = {int(x): i for i, x in enumerate(pp)}
    sel = np.array([idx[int(x)] for x in ref_pos[keep]])
    pos_sel = pp[sel]
    pos2tok = {}
    for t in layers:
        for x, tt in zip(layers[t][0].tolist(), layers[t][1].tolist()):
            pos2tok[x] = tt
    nxt = np.array([pos2tok.get(int(x) + 1, -1) for x in pos_sel])
    mask = nxt >= 0
    taps = {}
    names = {0: 'shallow_v6', 1: 'pass0_end_v18', 2: 'pass1_end_v30', 3: 'pass2_end_v42'}
    for t in tags_sorted:
        agree = float((top1[t] == final).mean())
        hit = float((top1[t][mask] == nxt[mask]).mean()) if mask.any() else None
        taps[names.get(t, 'tag%d' % t)] = {
            'agree_with_final': round(agree, 4),
            'hit_actual_next': round(hit, 4) if hit is not None else None,
        }
    return {'status': 'ok', 'n_positions': int(keep.sum()), 'taps': taps,
            'note': 'agree_with_final = argmax match vs pass2-end readout; hit_actual_next = match vs '
                    'the token the engine actually emitted next (greedy gold). Prior probe measured '
                    '1.9-2.4% at pass2-mid; pass1-end here is the LoopSkim decision number.'}


def analyze(args):
    out = Path(args.out)
    rep = {'artifacts': str(out), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}

    qkv_path = str(out / 'qkvtap.bin')
    meta, pos, tok, data = load_qkv(qkv_path)
    rep['n_steps'] = int(data.shape[0])
    rep['qkv'] = qkv_ripeness(meta, data)

    tkd_path = str(out / 'topkdump.bin')
    if os.path.exists(tkd_path):
        tmeta, _, _, ids = load_topk(tkd_path)
        rep['expert_jaccard'] = expert_jaccard(tmeta, ids)
    rep['shallow_readout'] = shallow_readout(str(out / 'htap.bin'))

    # pre-registered verdict
    q12 = rep['qkv']['q']['overall_mean']['cos_p1_p2']
    k12 = rep['qkv']['k']['overall_mean']['cos_p1_p2']
    v12 = rep['qkv']['v']['overall_mean']['cos_p1_p2']
    q01 = rep['qkv']['q']['overall_mean']['cos_p0_p1']
    k01 = rep['qkv']['k']['overall_mean']['cos_p0_p1']
    if min(q12, k12) >= 0.90:
        verdict = 'RIPE-BY-PASS2'
        expl = ('q/k projections converge by pass 2 (cos p1-p2 >= 0.90): DAS-style shallow-query '
                'readout of deep V has a substrate. Compare v12=%.3f for the late-ripening-V '
                'hypothesis; DAS-MatureV port may proceed to a cost model.' % v12)
    elif min(q12, k12) < 0.70:
        verdict = 'NO-CONVERGENCE'
        expl = ('q/k projections do NOT converge across passes (cos p1-p2 < 0.70): combined with '
                'the 1.9-2.4%% shallow-logits prior, the loop-spec family port (LoopSkim/LoopSpec/'
                'DAS-MatureV zero-training variants) is DEAD for this checkpoint. Only a trained '
                'adapter (Floodgates line) remains.')
    else:
        verdict = 'GRAY-ZONE'
        expl = ('partial convergence: no zero-training port; evaluate only behind a training '
                'adapter (Floodgates line merged into the dflash2 retrain program).')
    rep['verdict'] = {'label': verdict, 'explanation': expl,
                      'key_numbers': {'q_cos_p0p1': q01, 'k_cos_p0p1': k01,
                                      'q_cos_p1p2': q12, 'k_cos_p1p2': k12, 'v_cos_p1p2': v12}}

    rpath = out / 'pass_convergence_report.json'
    with open(rpath, 'w') as f:
        json.dump(rep, f, indent=1)

    print('=' * 72)
    print('PASS-CONVERGENCE PROBE — %d decode steps' % rep['n_steps'])
    print('=' * 72)
    print('(a) projection cosine ripeness (mean over 12 core layers, fp32 raw projections)')
    for name in ('q', 'k', 'v'):
        m = rep['qkv'][name]['overall_mean']
        p10 = rep['qkv'][name]['overall_p10']
        print('  %s: cos(p0,p1)=%.3f cos(p1,p2)=%.3f ripe(p0|final)=%.3f ripe(p1|final)=%.3f'
              % (name, m['cos_p0_p1'], m['cos_p1_p2'], m['ripe_p0_final'], m['ripe_p1_final']))
        print('     p10: cos(p1,p2)=%.3f ripe(p1|final)=%.3f' % (p10['cos_p1_p2'], p10['ripe_p1_final']))
    if 'expert_jaccard' in rep:
        ej = rep['expert_jaccard']
        print('(c) expert-set Jaccard across adjacent passes (random baseline %.3f)' % ej['random_baseline'])
        for k, v in sorted(ej['overall_mean'].items()):
            print('  %s = %.3f' % (k, v))
    sr = rep['shallow_readout']
    print('(b) shallow readout replay: %s' % sr['status'])
    if sr['status'] == 'ok':
        for tname, vals in sr['taps'].items():
            print('  %-16s agree@final=%.4f hit_actual_next=%s'
                  % (tname, vals['agree_with_final'], vals['hit_actual_next']))
    else:
        print('  skipped: %s' % sr['reason'])
    print('-' * 72)
    print('VERDICT: %s' % verdict)
    print(expl)
    print('report: %s' % rpath)


# ----------------------------------------------------------------------------- selftest

def selftest(args):
    """Synthetic-format validation: build fake records, parse them back, verify the
    analysis math on planted convergence structure. No GPU, no weights."""
    tmp = Path(args.out) / 'selftest'
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nv, npass, cs, ce = 48, 3, 6, 18
    qd, kvd = 3072, 1024
    stride = qd + 2 * kvd
    ncore = ce - cs
    meta = {'format': 1, 'dims': {'q': qd, 'kv': kvd, 'visit_stride': stride},
            'n_visits': nv, 'core_start': cs, 'core_end': ce, 'num_passes': npass,
            'visits': [{'visit': v,
                        'pass': (v - cs) // ncore if cs <= v < cs + npass * ncore else 0,
                        'phys_layer': v, 'is_swa': 0} for v in range(nv)]}
    path = str(tmp / 'qkvtap.bin')
    with open(path + '.meta.json', 'w') as f:
        json.dump(meta, f)
    # plant convergence: base direction per (layer, tensor); pass p adds noise with
    # amplitude decreasing in p -> cos(p1,p2) high, cos(p0,p1) lower.
    nrec = 40
    with open(path, 'wb') as f:
        for r in range(nrec):
            hdr = struct.pack('<8i', 0x514B5654, 1, 100 + r, 200000 + r, nv, stride, 0, 0)
            f.write(hdr)
            buf = np.zeros((nv, stride), dtype=np.float32)
            for li in range(ncore):
                base = rng.standard_normal(stride).astype(np.float32)
                for pp in range(npass):
                    noise_scale = [0.9, 0.15, 0.05][pp]
                    v = cs + pp * ncore + li
                    buf[v] = base + noise_scale * rng.standard_normal(stride).astype(np.float32)
            f.write(buf.tobytes())
    m2, pos, tok, data = load_qkv(path)
    assert data.shape == (nrec, nv, stride), data.shape
    assert pos[3] == 103 and tok[3] == 200003
    agg = qkv_ripeness(m2, data)
    q12 = agg['q']['overall_mean']['cos_p1_p2']
    q01 = agg['q']['overall_mean']['cos_p0_p1']
    ok_conv = q12 > 0.9 and q01 < q12

    # topk format round-trip + jaccard math
    tk = 8
    tmeta = {'n_visits': nv, 'top_k': tk, 'core_start': cs, 'core_end': ce, 'num_passes': npass}
    tpath = str(tmp / 'topkdump.bin')
    with open(tpath + '.meta.json', 'w') as f:
        json.dump(tmeta, f)
    with open(tpath, 'wb') as f:
        for r in range(nrec):
            f.write(struct.pack('<8i', 0x544B4431, 1, 100 + r, 0, nv, tk, 64, 0))
            ids = np.zeros((nv, tk), dtype=np.int32)
            for li in range(ncore):
                # plant: pass0 random, pass1 shares 4/8 with pass2, pass2 fixed per layer
                fixed = np.arange(li * tk, li * tk + tk, dtype=np.int32) % 128
                ids[cs + 0 * ncore + li] = rng.choice(128, tk, replace=False)
                ids[cs + 2 * ncore + li] = fixed
                shared = fixed[:4]
                rest = rng.choice(128, 4, replace=False)
                ids[cs + 1 * ncore + li] = np.concatenate([shared, rest]) % 128
            f.write(ids.tobytes())
    tm2, _, _, ids = load_topk(tpath)
    assert ids.shape == (nrec, nv, tk)
    jac = expert_jaccard(tm2, ids)
    j12 = jac['overall_mean']['jac_p1_p2']
    # planted 4/8 intersection: union is 12 distinct (or fewer on collision) -> J ~ 4/12 = 0.33
    ok_jac = 0.25 < j12 < 0.45

    print('selftest: shapes ok; planted cos(p1,p2)=%.3f cos(p0,p1)=%.3f (expect high > lower)'
          % (q12, q01))
    print('selftest: planted jaccard p1-p2=%.3f (expect ~0.33)' % j12)
    if not (ok_conv and ok_jac):
        sys.exit('SELFTEST FAILED: parser or analysis math does not recover planted structure')
    print('selftest PASS')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--exe', default=EXE_DEFAULT)
    c.add_argument('--model', default=MODEL_DEFAULT)
    c.add_argument('--out', default=OUT_DEFAULT)
    c.add_argument('--n', type=int, default=20)
    c.add_argument('--gen', type=int, default=64)
    c.add_argument('--parallel', type=int, default=1,
                   help='taps are single-slot gated; >1 only pipelines prompt prefill, keep 1')
    c.add_argument('--max-ctx', type=int, default=2048)
    c.add_argument('--force', action='store_true')
    a = sub.add_parser('analyze')
    a.add_argument('--out', default=OUT_DEFAULT)
    s = sub.add_parser('selftest')
    s.add_argument('--out', default=OUT_DEFAULT)
    args = ap.parse_args()
    if args.cmd == 'collect':
        collect(args)
    elif args.cmd == 'analyze':
        analyze(args)
    else:
        selftest(args)


if __name__ == '__main__':
    main()
