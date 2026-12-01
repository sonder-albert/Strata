#!/usr/bin/env python3
"""FlyingStart (arXiv 2611.34492) feasibility fit on Inkling pass-convergence tap data.

Wave36 ADOPT-candidate pre-analysis. Fits the closed-form linear warm start
    s_{t+1} ~= W s_t   (+ optional bias b)
on consecutive-token final-pass hidden states harvested by INK_HTAP during the
q40 pass-convergence probe, and answers three questions BEFORE any engine work:

  1. predictability — ridge regression held-out cosine/R^2 of W s_t vs actual s_{t+1}.
     FlyingStart is only interesting if a linear map explains most of the update.
  2. contraction — ||s_{t+1} - W s_t|| / ||s_t - s_{t-1}|| style residual ratios and
     spectral radius of W; the paper's loop-saving estimate comes from contraction.
  3. pass-structure caveat — Inkling injects per-pass messages, so s here is the
     pass-3-exit state, not a strict fixed point. We also fit the map from the
     pass-1 state to the pass-3 state of the SAME token (the one-loop predictor
     direction of 2611.37142), which shares the same tap data.

Usage:
  python3 flyingstart_fit.py /Users/sonder/dageno-modelbench/research/pass-convergence
Reads htap.bin (+ collect_meta.json) written by pass_convergence_probe.py collect.
Writes flyingstart_report.json next to the inputs. Pure numpy, no GPU needed.
"""
import json
import os
import sys

import numpy as np

D_HIDDEN = 2304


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


def ridge_fit(X, Y, lam=1e-3):
    """Closed-form ridge: W,b minimizing ||X W^T + b - Y||^2 + lam ||W||^2.
    X,Y: [n, d]. Returns W [d, d], b [d]."""
    Xm = X.mean(0, keepdims=True)
    Ym = Y.mean(0, keepdims=True)
    Xc = X - Xm
    Yc = Y - Ym
    A = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float64)
    B = Xc.T @ Yc
    W = np.linalg.solve(A, B).T  # [d, d], row i maps x -> y_i
    b = (Ym - Xm @ W.T).reshape(-1)
    return W.astype(np.float32), b.astype(np.float32)


def cosine_rows(a, b):
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    d = na * nb
    d[d == 0] = 1e-30
    return (a * b).sum(-1) / d


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else '/Users/sonder/dageno-modelbench/research/pass-convergence'
    htap = os.path.join(src, 'htap.bin')
    meta_p = os.path.join(src, 'collect_meta.json')
    if not os.path.exists(htap):
        print('FATAL: htap.bin not found at', htap, '— run pass_convergence_probe.py collect first')
        return 2
    pos, tok, tag, hid = load_htap(htap)
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    npass = meta.get('num_passes', 3)

    # CORRECTED 2026-12-01: INK_HTAP defaults to visits {6,18,30,42} and the tag is
    # the TARGET INDEX into that list, not the pass index:
    #   tag0 = visit 6  — shallow control (mid pass-0)
    #   tag1 = visit 18 — pass-0 EXIT state (input of pass-1 core)
    #   tag2 = visit 30 — pass-1 exit state
    #   tag3 = visit 42 — pass-2 EXIT state = FINAL readout state
    # The earlier pass-index reading made the "same-token pass1->final" fit actually
    # fit shallow(v6) -> pass1-exit(v30) — the 0.8817 number in the wave36 report is
    # the wrong pair and must not be cited as pass1->pass2 evidence.
    final_tag = 3   # pass-2 exit (final)
    first_tag = 1   # pass-0 exit — the correct input state for a one-loop predictor

    # group by position: consecutive positions form the (s_t, s_{t+1}) pairs.
    fin = {}
    fst = {}
    for p, t, g, h in zip(pos, tok, tag, hid):
        if g == final_tag:
            fin[int(p)] = h
        elif g == first_tag:
            fst[int(p)] = h
    positions = sorted(fin)
    pairs = [(p, q) for p, q in zip(positions, positions[1:]) if q == p + 1 and p in fin and q in fin]
    if len(pairs) < 50:
        print('FATAL: only', len(pairs), 'consecutive-token pairs — tap data too sparse for a fit')
        return 2
    X = np.stack([fin[p] for p, _ in pairs]).astype(np.float64)
    Y = np.stack([fin[q] for _, q in pairs]).astype(np.float64)

    # train/test split: contiguous 80/20 by position (no shuffle — temporal structure)
    ntr = int(0.8 * len(pairs))
    Xtr, Ytr, Xte, Yte = X[:ntr], Y[:ntr], X[ntr:], Y[ntr:]
    W, b = ridge_fit(Xtr, Ytr)
    pred = Xte @ W.T + b
    cos = cosine_rows(pred.astype(np.float32), Yte.astype(np.float32))
    resid = np.linalg.norm(Yte - pred, axis=-1) / np.linalg.norm(Yte, axis=-1)

    # baseline comparisons: persistence (predict s_{t+1} = s_t) and zero-map
    cos_persist = cosine_rows(Xte.astype(np.float32), Yte.astype(np.float32))
    resid_persist = np.linalg.norm(Yte - Xte, axis=-1) / np.linalg.norm(Yte, axis=-1)

    # contraction estimate: spectral radius of W (cheap-ish on 2304^2, do it)
    eigmax = float(np.abs(np.linalg.eigvals(W.astype(np.float64))).max())

    # same-token pass1 -> pass3 predictor (one-loop direction, 2611.37142)
    same_pairs = [p for p in positions if p in fin and p in fst]
    oneloop = {}
    if len(same_pairs) >= 50:
        X1 = np.stack([fst[p] for p in same_pairs]).astype(np.float64)
        Y3 = np.stack([fin[p] for p in same_pairs]).astype(np.float64)
        ntr1 = int(0.8 * len(same_pairs))
        W1, b1 = ridge_fit(X1[:ntr1], Y3[:ntr1])
        pred1 = X1[ntr1:] @ W1.T + b1
        cos1 = cosine_rows(pred1.astype(np.float32), Y3[ntr1:].astype(np.float32))
        oneloop = {
            'n': len(same_pairs),
            'test_cos_mean': round(float(cos1.mean()), 4),
            'test_cos_p10': round(float(np.quantile(cos1, 0.1)), 4),
        }

    report = {
        'n_pairs': len(pairs),
        'd_hidden': D_HIDDEN,
        'cross_token': {
            'test_cos_mean': round(float(cos.mean()), 4),
            'test_cos_p10': round(float(np.quantile(cos, 0.1)), 4),
            'test_relresid_mean': round(float(resid.mean()), 4),
            'persistence_cos_mean': round(float(cos_persist.mean()), 4),
            'persistence_relresid_mean': round(float(resid_persist.mean()), 4),
            'spectral_radius_W': round(eigmax, 4),
            'lift_vs_persistence': round(float(cos.mean() - cos_persist.mean()), 4),
        },
        'same_token_pass1_to_final': oneloop,
        'verdict_hints': {
            'flyingstart_viable': bool(cos.mean() > 0.9 and cos.mean() - cos_persist.mean() > 0.02),
            'note': 'viable = linear map beats persistence baseline by >0.02 cosine at high absolute cosine; '
                    'spectral radius <1 predicts contraction (loops saved), >=1 means iteration may diverge '
                    'from the warm start — then the exit certificate saves correctness but not speed.',
        },
    }
    outp = os.path.join(src, 'flyingstart_report.json')
    with open(outp, 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    print('written:', outp)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
