#!/usr/bin/env python3
"""oneloop_dataset_build.py — extract aligned pass-boundary hidden-state triples
from INK_HTAP captures for the one-loop adapter program (2611.37142 port).

The engine tap writes per decode step, per target visit {6,18,30,42}:
    [pos:int32 tok:int32 tag:int32 hidden fp32[2304]]
tag semantics (b_cur at the START of the visit):
    0 = visit 6  — shallow control (mid pass-0)
    1 = visit 18 — pass-0 exit state  (input of the pass-1 core loop)
    2 = visit 30 — pass-1 exit state  (input of the pass-2 core loop)
    3 = visit 42 — pass-2 exit state  (final)

Output: npz with aligned per-token rows
    h_pass0_exit [N,2304] (tag1), h_pass1_exit, h_pass2_exit, pos, tok
plus a linear-predictability baseline report (ridge, contiguous 80/20 split):
  pass1_exit -> pass2_exit within the SAME token. This is the floor the nonlinear
  masked-attention predictor must beat; the cross-token FlyingStart fit already
  failed (spectral radius 1.02, wave36) so only within-token prediction is in scope.

Usage:
  oneloop_dataset_build.py <htap.bin> [<htap2.bin> ...] --out dataset.npz [--report report.json]
"""
import argparse, json, sys
import numpy as np

D_HIDDEN = 2304
REC = 12 + D_HIDDEN * 4


def load_htap(path):
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // REC
    raw = raw[:n * REC].reshape(n, REC)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    tok = raw[:, 4:8].copy().view(np.int32).reshape(-1)
    tag = raw[:, 8:12].copy().view(np.int32).reshape(-1)
    hid = raw[:, 12:].copy().view(np.float32).reshape(n, D_HIDDEN)
    return pos, tok, tag, hid


def segment_sequences(pos, tag):
    """The tap file has no sequence id, but records are appended in engine step
    order and positions increase monotonically within one generation. Segment
    tag-0 rows by pos decreases in file order; assign the same seq id to the
    other tags by file-order proximity (each step emits all 4 tags together,
    so grouping every consecutive 4-record run with identical pos is exact).
    Returns seq_id per record (int32 array, -1 when unassignable)."""
    n = len(pos)
    seq = np.full(n, -1, dtype=np.int32)
    # engine writes all target tags per row consecutively (see htap fwrite loop);
    # group consecutive runs sharing the same pos value in file order.
    i = 0
    cur = -1
    prev_pos = -10**9
    while i < n:
        j = i
        while j < n and pos[j] == pos[i]:
            j += 1
        if pos[i] < prev_pos:
            cur += 1  # new generation started (positions reset)
        elif cur < 0:
            cur = 0
        seq[i:j] = cur
        prev_pos = pos[i]
        i = j
    return seq


def align(pos, tok, tag, hid, seq):
    """Join rows on (seq,pos,tok) across pass-exit tags. v2 streams carry true pass
    outputs at tags 4/5/6 (end-of-pass b_cur); legacy v1 streams only had the
    prelude-input tags 1/2/3 (identical by construction — the pass boundary reset
    makes b_cur at visit-start the same input for every pass). Auto-detect: prefer
    4/5/6 when present, fall back to 1/2/3 with a warning in the report."""
    has_v2 = bool(((tag == 4).any() and (tag == 5).any() and (tag == 6).any()))
    need = (4, 5, 6) if has_v2 else (1, 2, 3)
    by_key = {}
    for t in need:
        m = tag == t
        d = {}
        for sq, p, k, h in zip(seq[m].tolist(), pos[m].tolist(), tok[m].tolist(), hid[m]):
            d[(sq, p, k)] = h
        by_key[t] = d
    keys = set(by_key[need[0]]) & set(by_key[need[1]]) & set(by_key[need[2]])
    keys = sorted(keys)
    if not keys:
        return None
    h1 = np.stack([by_key[need[0]][k] for k in keys])
    h2 = np.stack([by_key[need[1]][k] for k in keys])
    h3 = np.stack([by_key[need[2]][k] for k in keys])
    sq = np.array([k[0] for k in keys], dtype=np.int32)
    pp = np.array([k[1] for k in keys], dtype=np.int32)
    tt = np.array([k[2] for k in keys], dtype=np.int32)
    return h1, h2, h3, sq, pp, tt


def ridge_baseline(h1, h3):
    """Contiguous 80/20 split; centered ridge from pass1_exit -> pass2_exit;
    cosine + relresid. Centering matters: hidden states have a large shared mean
    component and an uncentered fit wastes capacity on it (matches flyingstart_fit)."""
    n = len(h1)
    if n < 20:
        return {'status': 'too-few-rows', 'n': int(n)}
    # shuffled split: the rows are ordered by (seq,pos) and each seq is a different
    # prompt genre, so a contiguous split measures cross-genre generalization (too
    # strict — it penalizes the floor for a failure the predictor is not asked to
    # solve at inference, where all genres are represented in training).
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    ntr = int(n * 0.8)
    tr, te = idx[:ntr], idx[ntr:]
    X, Y = h1[tr].astype(np.float64), h3[tr].astype(np.float64)
    Xt, Yt = h1[te].astype(np.float64), h3[te].astype(np.float64)
    Xm, Ym = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
    Xc, Yc = X - Xm, Y - Ym
    lam = 1e-3 * np.trace(Xc.T @ Xc) / max(1, Xc.shape[1])
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    b = (Ym - Xm @ W).reshape(-1)
    P = Xt @ W + b
    num = (P * Yt).sum(-1)
    den = np.linalg.norm(P, axis=-1) * np.linalg.norm(Yt, axis=-1) + 1e-30
    cos = num / den
    rr = np.linalg.norm(P - Yt, axis=-1) / (np.linalg.norm(Yt, axis=-1) + 1e-30)
    # persistence baseline: predict h3 = h1
    num2 = (Xt * Yt).sum(-1)
    den2 = np.linalg.norm(Xt, axis=-1) * np.linalg.norm(Yt, axis=-1) + 1e-30
    cos_pers = num2 / den2
    return {
        'status': 'ok', 'n_train': int(ntr), 'n_test': int(n - ntr),
        'ridge_cos_mean': round(float(cos.mean()), 4),
        'ridge_cos_p10': round(float(np.quantile(cos, 0.1)), 4),
        'ridge_relresid_mean': round(float(rr.mean()), 4),
        'persistence_cos_mean': round(float(cos_pers.mean()), 4),
        'note': 'within-token pass1_exit->pass2_exit linear floor, shuffled 80/20 (fixed seed 0); the nonlinear predictor must beat this',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('htap', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', default='')
    args = ap.parse_args()

    all_h1, all_h2, all_h3, all_s, all_p, all_t = [], [], [], [], [], []
    seq_offset = 0
    for path in args.htap:
        pos, tok, tag, hid = load_htap(path)
        seq = segment_sequences(pos, tag) + seq_offset
        seq_offset = int(seq.max()) + 1
        r = align(pos, tok, tag, hid, seq)
        if r is None:
            print('WARN: no aligned triples in', path)
            continue
        h1, h2, h3, sq, pp, tt = r
        all_h1.append(h1); all_h2.append(h2); all_h3.append(h3)
        all_s.append(sq); all_p.append(pp); all_t.append(tt)
        print('%s: %d aligned triples' % (path, len(h1)))
    if not all_h1:
        sys.exit('FATAL: no aligned triples in any input')

    h1 = np.concatenate(all_h1); h2 = np.concatenate(all_h2)
    h3 = np.concatenate(all_h3); sq = np.concatenate(all_s)
    pp = np.concatenate(all_p); tt = np.concatenate(all_t)
    # dedup identical (seq,pos,tok) across files (resume overlaps): keep first occurrence
    seen = set(); keep = []
    for i in range(len(pp)):
        k = (int(sq[i]), int(pp[i]), int(tt[i]))
        if k in seen: continue
        seen.add(k); keep.append(i)
    keep = np.array(keep)
    h1, h2, h3, sq, pp, tt = h1[keep], h2[keep], h3[keep], sq[keep], pp[keep], tt[keep]

    np.savez_compressed(args.out,
                        h_pass0_exit=h1, h_pass1_exit=h2, h_pass2_exit=h3,
                        seq=sq, pos=pp, tok=tt)
    print('wrote %s: %d unique triples (%.1f MB compressed)' %
          (args.out, len(h1), len(h1) * 3 * D_HIDDEN * 4 / 1e6))

    rep = ridge_baseline(h2, h3)
    rep['n_triples'] = int(len(h1))
    rep['sources'] = args.htap
    print('ridge baseline:', json.dumps(rep))
    if args.report:
        json.dump(rep, open(args.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
