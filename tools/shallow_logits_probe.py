#!/usr/bin/env python3
"""Shallow-logits pass-boundary probe (LoopSkim 2609.06975 admission test).

Reads an INK_HTAP dump. Record format (appended per row per target):
  pos:int32, tok:int32, tag:int32, hidden:fp32[2304]
  tag = index into the visits list (default {6,18,30} = shallow-control /
  pass0-end / pass1-end; b_cur at visit START = previous pass output).

Metrics per tap: agree@final / hit actual next / top5-capture / entropy,
plus width-2 chain all-correct rate. Verdict thresholds pre-registered in
~/.codex/skills/loop-model-inference-optimization/shallow-logits-probe.md:
  pass1-end agree@final < 10% or width2-chain < 3%  => LoopSkim DEAD
  > 30% and width2 > 15%                          => ADOPT prototype
  else                                            => gray zone, no self-drafting

Usage: shallow_logits_probe.py <htap.bin> [--visits 6,18,30] [--out report.json]
"""
import json, sys
import numpy as np

D = 2304

def _bf16_to_fp32(arr):
    # numpy lacks bf16; safetensors may hand back raw uint16 bits for bf16 tensors
    if arr.dtype == np.uint16 or str(arr.dtype) == 'bfloat16':
        u = arr.view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32)
    return _bf16_to_fp32(arr)

UNPADDED = 200058


def load_unembed():
    # torch framework: safetensors numpy path cannot represent bf16
    import torch
    from safetensors import safe_open
    path = '/Users/sonder/dageno-modelbench/hf-bf16/model.safetensors'
    with safe_open(path, framework='pt') as f:
        for k in f.keys():
            if 'unembed' in k:
                t = f.get_tensor(k)
                print('unembed:', k, tuple(t.shape), t.dtype, file=sys.stderr)
                return t.float().numpy()
    raise RuntimeError('unembed not found')


def load_norm():
    from safetensors import safe_open
    path = '/Users/sonder/dageno-modelbench/hf-bf16/model.safetensors'
    import torch  # noqa
    with safe_open(path, framework='pt') as f:
        for k in f.keys():
            if k.endswith('llm.norm.weight'):
                return f.get_tensor(k).float().numpy()
    raise RuntimeError('norm not found')


def load_htap(path):
    rec = 12 + D * 4
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // rec
    raw = raw[:n * rec].reshape(n, rec)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    tok = raw[:, 4:8].copy().view(np.int32).reshape(-1)
    tag = raw[:, 8:12].copy().view(np.int32).reshape(-1)
    hid = raw[:, 12:].copy().view(np.float32).reshape(n, D)
    return pos, tok, tag, hid


def rmsnorm(h, w, eps=1e-6):
    ms = (h * h).mean(-1, keepdims=True)
    return h / np.sqrt(ms + eps) * w


def main():
    path = sys.argv[1]
    out = None
    visits = [6, 18, 30, 42]
    if '--out' in sys.argv:
        out = sys.argv[sys.argv.index('--out') + 1]
    if '--visits' in sys.argv:
        visits = [int(x) for x in sys.argv[sys.argv.index('--visits') + 1].split(',')]
    pos, tok, tag, hid = load_htap(path)
    ntag = int(tag.max()) + 1 if len(tag) else 0
    print(f'{len(pos)} records, {ntag} tap targets, pos range {pos.min()}..{pos.max()}', file=sys.stderr)
    W = load_unembed()[:UNPADDED]
    nw = load_norm()

    # group by tag; rows aligned by pos within each tag
    layers = {}
    for t in range(ntag):
        m = tag == t
        order = np.argsort(pos[m], kind='stable')
        layers[t] = (pos[m][order], tok[m][order], hid[m][order])

    # use the largest tag set as reference positions; require presence in all tags
    ref_t = max(layers, key=lambda t: len(layers[t][0]))
    ref_pos = layers[ref_t][0]
    pos_in_all = None
    for t in layers:
        s = set(layers[t][0].tolist())
        pos_in_all = s if pos_in_all is None else (pos_in_all & s)
    keep = np.array([p in pos_in_all for p in ref_pos])
    print(f'{keep.sum()} positions present in all {ntag} taps', file=sys.stderr)

    def aligned(t):
        p, tk, h = layers[t]
        idx = {int(pp): i for i, pp in enumerate(p)}
        sel = np.array([idx[int(pp)] for pp in ref_pos[keep]])
        return p[sel], tk[sel], h[sel]

    def argmax_top5(h):
        hn = rmsnorm(h, nw)
        best1 = np.zeros(len(h), dtype=np.int64)
        top5 = np.zeros((len(h), 5), dtype=np.int64)
        ent = np.zeros(len(h))
        for i0 in range(0, len(h), 32):
            lg = hn[i0:i0 + 32] @ W.T
            best1[i0:i0 + 32] = lg.argmax(-1)
            top5[i0:i0 + 32] = np.argsort(-lg, axis=-1)[:, :5]
            z = lg - lg.max(-1, keepdims=True)
            e = np.exp(z)
            pp = e / e.sum(-1, keepdims=True)
            ent[i0:i0 + 32] = -(pp * np.log(pp + 1e-12)).sum(-1)
        return best1, top5, ent

    data = {}
    for t in layers:
        p, tk, h = aligned(t)
        t1, t5, en = argmax_top5(h)
        data[t] = dict(pos=p, tok=tk, top1=t1, top5=t5, ent=en)

    # final reference: the last-pass-end tap (visit 42 = start of coda = pass-2 core
    # output) is the deepest readout in the dump. NOTE this is core-end, not post-coda
    # final; hit_actual_next (greedy emitted tokens) is the gold-standard reference.
    final_t = max(data.keys())
    final = data[final_t]['top1']

    pos2tok = {}
    for t in data:
        for pp, tt in zip(data[t]['pos'].tolist(), data[t]['tok'].tolist()):
            pos2tok[pp] = tt
    nxt = np.array([pos2tok.get(int(p) + 1, -1) for p in data[final_t]['pos']])

    rep = {'n_positions': int(keep.sum()), 'visits': visits, 'taps': {}}
    for t in sorted(data):
        top1, top5, ent = data[t]['top1'], data[t]['top5'], data[t]['ent']
        agree = float((top1 == final).mean())
        mask = nxt >= 0
        hit = float((top1[mask] == nxt[mask]).mean()) if mask.any() else None
        in5 = float(np.any(top5 == final[:, None], axis=-1).mean())
        # width-2 chain: positions where BOTH pos and pos+1 agree with final
        agree_arr = (top1 == final)
        pos_arr = data[t]['pos']
        pos_set = set(pos_arr.tolist())
        w2num = w2den = 0
        for i, p in enumerate(pos_arr.tolist()):
            if (p + 1) in pos_set:
                w2den += 1
                j = np.searchsorted(pos_arr, p + 1)
                if j < len(pos_arr) and pos_arr[j] == p + 1 and agree_arr[i] and agree_arr[j]:
                    w2num += 1
        rep['taps'][f'tag{t}_visit{visits[t] if t < len(visits) else "?"}'] = {
            'agree_with_final': round(agree, 4),
            'hit_actual_next': round(hit, 4) if hit is not None else None,
            'top5_contains_final': round(in5, 4),
            'width2_chain_allcorrect': round(w2num / w2den, 4) if w2den else None,
            'entropy_mean': round(float(ent.mean()), 3),
            'entropy_p10': round(float(np.quantile(ent, 0.1)), 3),
        }
    rep['verdict_key'] = ('pass1-end agree@final <10% or width2<3% => LoopSkim DEAD; '
                          '>30% and width2>15% => ADOPT prototype; else gray zone')
    txt = json.dumps(rep, indent=1)
    print(txt)
    if out:
        with open(out, 'w') as f:
            f.write(txt)


if __name__ == '__main__':
    main()
