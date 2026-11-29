#!/usr/bin/env python3
"""Shallow-logits draft-quality probe (LoopSkim 2609.06975 admission test).

Reads an INK_TAPDUMP file (records: pos:int32, tok:int32, then 4 x [2304] fp32
for visits 5/23/41/48 = pre-loop / pass-1 / pass-2 / pass-3-final) and the
unembed matrix, then answers: how good a FREE drafter is each intermediate pass?

Metrics per tap layer (1=pass1, 2=pass2, 3=pass3-final):
  - agree_with_final: fraction of positions where layer's greedy argmax == final pass argmax
    (this IS the achievable draft acceptance at temperature 0 for a 1-token chain)
  - hit_actual_next: fraction where layer argmax == the actually emitted next token
    (needs token at pos+1 in the stream)
  - top5_contains_final: final argmax within layer's top-5 (multi-token-chain viability)
  - entropy stats: how peaked the shallow distribution is (confidence proxy)

Verdict thresholds (wave27): pass-2 agree_with_final > 0.6 makes LoopSkim-style
self-drafting competitive with a weak MTP draft; compare against measured
dspark conditional acceptance ~0.4-0.56.

Usage: shallow_logits_probe.py <tapdump.bin> [--out report.json]
"""
import json, sys, os
import numpy as np

D = 2304
V = 201024  # padded vocab; unpadded 200058
UNPADDED = 200058


def load_unembed():
    from safetensors import safe_open
    path = '/Users/sonder/dageno-modelbench/hf-bf16/model.safetensors'
    with safe_open(path, framework='numpy') as f:
        for k in f.keys():
            if 'unembed' in k:
                arr = f.get_tensor(k)
                print('unembed:', k, arr.shape, arr.dtype, file=sys.stderr)
                return arr.astype(np.float32)
    raise RuntimeError('unembed not found')


def load_tapdump(path):
    rec_bytes = 8 + 4 * D * 4
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // rec_bytes
    raw = raw[:n * rec_bytes].reshape(n, rec_bytes)
    pos = raw[:, :4].copy().view(np.int32).reshape(-1)
    tok = raw[:, 4:8].copy().view(np.int32).reshape(-1)
    hid = raw[:, 8:].copy().view(np.float32).reshape(n, 4, D)
    order = np.argsort(pos, kind='stable')
    return pos[order], tok[order], hid[order]


def main():
    path = sys.argv[1]
    out = None
    if '--out' in sys.argv:
        out = sys.argv[sys.argv.index('--out') + 1]
    pos, tok, hid = load_tapdump(path)
    print(f'{len(pos)} token records, pos range {pos.min()}..{pos.max()}', file=sys.stderr)
    W = load_unembed()[:UNPADDED]  # [V, D]

    # logits per layer: hid @ W.T in chunks
    def argmax_top5(h):
        # h: [n, D]
        logits = h @ W.T  # [n, V] fp32; n small so fine
        top1 = logits.argmax(-1)
        top5 = np.argsort(-logits, axis=-1)[:, :5]
        # entropy of softmax (chunked to avoid overflow)
        z = logits - logits.max(-1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(-1, keepdims=True)
        ent = -(p * np.log(p + 1e-12)).sum(-1)
        return top1, top5, ent

    n = len(pos)
    tops, top5s, ents = [], [], []
    for layer in range(4):
        t1, t5, en = argmax_top5(hid[:, layer, :])
        tops.append(t1); top5s.append(t5); ents.append(en)

    final = tops[3]
    # next-token in stream: token whose pos == pos[i]+1
    pos2tok = dict(zip(pos.tolist(), tok.tolist()))
    nxt = np.array([pos2tok.get(int(p) + 1, -1) for p in pos])

    rep = {'n_tokens': int(n), 'layers': {}}
    names = {0: 'pre_loop_v5', 1: 'pass1_v23', 2: 'pass2_v41', 3: 'pass3_final_v48'}
    for layer in range(4):
        valid = slice(None)
        agree = float((tops[layer] == final).mean())
        mask = nxt >= 0
        hit = float((tops[layer][mask] == nxt[mask]).mean()) if mask.any() else None
        in5 = float(np.any(top5s[layer] == final[:, None], axis=-1).mean())
        rep['layers'][names[layer]] = {
            'agree_with_final': round(agree, 4),
            'hit_actual_next': round(hit, 4) if hit is not None else None,
            'top5_contains_final_argmax': round(in5, 4),
            'entropy_mean': round(float(ents[layer].mean()), 3),
            'entropy_p10': round(float(np.quantile(ents[layer], 0.1)), 3),
        }
    rep['verdict_key'] = ('pass2 agree_with_final > 0.6 => LoopSkim self-drafting viable vs '
                          'dspark conditional 0.40-0.56; < 0.3 => dead')
    txt = json.dumps(rep, indent=1)
    print(txt)
    if out:
        with open(out, 'w') as f:
            f.write(txt)


if __name__ == '__main__':
    main()
