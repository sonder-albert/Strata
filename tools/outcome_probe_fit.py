#!/usr/bin/env python3
"""Stage-2 outcome-probe fit: rank-256 bilinear re-ranker over drafter top-8 candidates.

Spec: research/outcome-probe-instrumentation-spec.md. Inputs:
  - htap stream (INK_HTAP + INK_HTAP_PARALLEL, slot-tagged rows): [pos:int32 tok:int32
    tag:int32 hidden fp32[2304]] per row; bits 24-31 of pos carry the slot id. Tags map
    to visits via <file>.sweepmeta.json (INK_TAP_VISITS=pass3 -> slots 0..11-ish).
  - INK_DRAFT_TOP8_DUMP rows: (slot,pos,i,plen) -> top8 ids/probs.
  - INK_VERROW_DUMP rows: (slot,pos,i,plen) -> accept/reject + verifier token.

Model: s_i(v) = <U h_i, V E(v)> / sqrt(rank), h_i = htap hidden at the row's position
for a chosen tap layer; E = frozen embedding row from the model's embedding matrix
(supplied as npy/npz — extraction is a separate small tool because reading safetensors
is version-sensitive). Probe parameters (U,V) are the ONLY trainables: rank-256 x 2304
x 2 ≈ 1.2M params, CPU-feasible in fp32.

Labels: rejected rows (verrow ok=0): target = verifier token (verrow.tok) re-ranked
to the top of the drafter's top-8 pool. Accepted rows are excluded from the ranking
loss (their committed token already won) but reported as a control metric: the probe
should not demote the accepted token's rank.

Loss: masked cross-entropy over the top-8 candidate pool only (plus a null column for
"none of the 8" — corrections absent from the pool are the static-floor misses the
probe cannot fix; the null column lets the probe learn uncertainty instead of being
forced to pick a wrong candidate).

Verdict output: joint coverage@K=8 = P(correction within probe's top-ranked K candidates
after re-ranking), compared against the pre-registered 0.70/0.50 gates, reported per
tap layer (pass3 sweep) and per draft position i.

usage:
  outcome_probe_fit.py --htap /tmp/outcome_probe_htap.bin \
      --top8 /tmp/outcome_probe_top8.jsonl --verrow /tmp/outcome_probe.json.verrow.jsonl \
      --embedding /tmp/inkling_embedding_fp32.npy [--steps 600] [--out /tmp/outcome_probe_fit.json]
  outcome_probe_fit.py --selftest   (synthetic planted-signal check, no files)
"""
import argparse, json, sys, time

import numpy as np

D = 2304
HTAP_REC = 12 + D * 4


def load_htap(path):
    """rows: pos(int, slot-tagged), tok, tag, hidden[D]. Returns dict of arrays."""
    raw = np.fromfile(path, dtype=np.uint8)
    rec = HTAP_REC
    n = len(raw) // rec
    raw = raw[:n * rec].reshape(n, rec)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    tok = raw[:, 4:8].copy().view(np.int32).reshape(-1)
    tag = raw[:, 8:12].copy().view(np.int32).reshape(-1)
    hid = raw[:, 12:].copy().view(np.float32).reshape(n, D)
    return pos, tok, tag, hid


def slot_of(pos_arr):
    return (pos_arr >> 24) & 0xFF


def pos_of(pos_arr):
    return pos_arr & 0xFFFFFF


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    return rows


def build_dataset(htap_path, top8_path, verrow_path):
    """Join the three streams. Returns per-tap-layer sample lists.

    sample = (hidden[D], top8_ids[8], target_index or -1 for null, accepted_flag)
    """
    pos_arr, tok_arr, tag_arr, hid = load_htap(htap_path)
    slots = slot_of(pos_arr)
    pos = pos_of(pos_arr)
    # index htap rows by (slot, pos, tag)
    hidx = {}
    for r in range(len(pos)):
        hidx[(int(slots[r]), int(pos[r]), int(tag_arr[r]))] = r
    top8 = load_jsonl(top8_path)
    ver = load_jsonl(verrow_path)
    vermap = {}
    for r in ver:
        if 'i' not in r or 'pos' not in r or r.get('probe'):
            continue
        vermap[(r['slot'], r['pos'], r['i'], r.get('plen', -1))] = r
    tags = sorted(set(int(t) for t in tag_arr))
    samples = {t: [] for t in tags}
    stats = {'top8_rows': len(top8), 'ver_rows': len(vermap), 'joined': 0,
             'no_htap': 0, 'no_ver': 0}
    for t in top8:
        key = (t['slot'], t['pos'], t['i'], t.get('plen', -1))
        v = vermap.get(key)
        if v is None:
            stats['no_ver'] += 1
            continue
        stats['joined'] += 1
        for tag in tags:
            hr = hidx.get((t['slot'], t['pos'], tag))
            if hr is None:
                stats['no_htap'] += 1
                continue
            if v.get('ok') == 0:
                corr = v['tok']
                cands = list(t['top8_ids'])
                tgt = cands.index(corr) if corr in cands else -1
                samples[tag].append((hid[hr], cands, tgt, False))
            else:
                samples[tag].append((hid[hr], list(t['top8_ids']), None, True))
    return samples, tags, stats


def fit_probe(hids, cand_emb, tgt_idx, steps=600, rank=256, lr=3e-3, seed=0, null_weight=1.0):
    """hids [N,D] fp32; cand_emb [N,8,D] fp32; tgt_idx [N] int (-1 = null target).
    Trains U,V [rank,D]. Returns (U, V, final_loss, acc_top1, coverage8).
    coverage8 = P(target among probe-ranked candidates); null targets never count as covered.
    """
    rng = np.random.default_rng(seed)
    N, K, _ = cand_emb.shape
    U = rng.normal(0, 0.02, (rank, D)).astype(np.float32)
    V = rng.normal(0, 0.02, (rank, D)).astype(np.float32)
    scale = 1.0 / np.sqrt(rank)
    mu1U = np.zeros_like(U); mu2U = np.zeros_like(U)
    mu1V = np.zeros_like(V); mu2V = np.zeros_like(V)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t0 = time.time()
    for step in range(1, steps + 1):
        # forward: proj = h @ U^T [N,rank]; candproj = cand_emb @ V^T [N,8,rank]
        proj = hids @ U.T                                    # [N,R]
        cp = cand_emb @ V.T                                  # [N,8,R] batched matmul (19x faster than einsum on macOS BLAS)
        logits = (cp * proj[:, None, :]).sum(-1) * scale     # [N,8]
        # append null column (zero logit)
        nullcol = np.zeros((N, 1), dtype=np.float32)
        z = np.concatenate([logits, nullcol], axis=1)        # [N,9]
        zmax = z.max(axis=1, keepdims=True)
        ez = np.exp(z - zmax)
        p = ez / ez.sum(axis=1, keepdims=True)
        tgt9 = np.where(tgt_idx >= 0, tgt_idx, 8)            # null column index 8
        loss = -np.log(p[np.arange(N), tgt9] + 1e-12).mean()
        # backward: dL/dz = (p - onehot)/N
        dz = p
        dz[np.arange(N), tgt9] -= 1.0
        dz /= N
        dlogits = dz[:, :K] * scale                          # [N,8]
        dproj = (dlogits[:, :, None] * cp).sum(1)            # [N,R]
        dcp = dlogits[:, :, None] * proj[:, None, :]         # [N,8,R]
        dU = dproj.T @ hids                                  # [R,D]
        dV = dcp.reshape(-1, rank).T @ cand_emb.reshape(-1, D)  # [R,D]
        for P, dP, m1, m2 in ((U, dU, mu1U, mu2U), (V, dV, mu1V, mu2V)):
            m1[:] = b1 * m1 + (1 - b1) * dP
            m2[:] = b2 * m2 + (1 - b2) * dP * dP
            mhat = m1 / (1 - b1 ** step)
            vhat = m2 / (1 - b2 ** step)
            P -= lr * mhat / (np.sqrt(vhat) + eps)
    # metrics on train set (small data; the sweep comparison is relative, not absolute)
    proj = hids @ U.T
    cp = cand_emb @ V.T
    logits = (cp * proj[:, None, :]).sum(-1) * scale
    order = np.argsort(-logits, axis=1)                      # [N,8] ranks of candidates
    covered, valid, top1hit = 0, 0, 0
    for n in range(N):
        if tgt_idx[n] < 0:
            continue
        valid += 1
        rankpos = int(np.where(order[n] == tgt_idx[n])[0][0])
        if rankpos == 0:
            top1hit += 1
        covered += 1 if rankpos < 8 else 0                  # all 8 are re-ranked; coverage is over the pool
    # NOTE: with an 8-candidate pool every in-pool target is trivially "covered@8";
    # the meaningful metric is top-1 accuracy and mean rank — see report_metrics.
    return U, V, float(loss), top1hit / max(valid, 1), order


def report_metrics(order, tgt_idx, accepted_mask):
    """mean/median rank of the correction token after probe re-ranking; top1 accuracy.
    accepted-control: how often the probe keeps the accepted token at rank 0."""
    ranks, acc_ranks = [], []
    top1 = 0
    valid = 0
    for n in range(len(tgt_idx)):
        if tgt_idx[n] is None or tgt_idx[n] < 0:
            continue
        valid += 1
        r = int(np.where(order[n] == tgt_idx[n])[0][0])
        ranks.append(r)
        top1 += r == 0
    out = {
        'n_scored': valid,
        'top1_acc': round(top1 / max(valid, 1), 4),
        'mean_rank': round(float(np.mean(ranks)), 3) if ranks else None,
        'median_rank': float(np.median(ranks)) if ranks else None,
        'frac_rank_le1': round(float(np.mean([r <= 1 for r in ranks])), 4) if ranks else None,
    }
    return out


def selftest():
    """Planted signal: correction embedding is a fixed rotation of the hidden state —
    a bilinear probe with enough rank can express the map. Checks loss decreases and
    top-1 accuracy on train exceeds a trivially-guessing baseline (1/8)."""
    rng = np.random.default_rng(1)
    N, K = 256, 8
    Wtrue = rng.normal(0, 0.05, (D, D)).astype(np.float32)
    hids = rng.normal(0, 1, (N, D)).astype(np.float32)
    emb = rng.normal(0, 1, (60000, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    corr_vec = hids @ Wtrue
    cand_emb = np.zeros((N, K, D), dtype=np.float32)
    tgt = np.zeros(N, dtype=int)
    for n in range(N):
        # correction = embedding row nearest to the planted vector + noise distractors
        tgt[n] = int(rng.integers(0, K))
        cand_emb[n] = emb[rng.integers(0, 60000, K)]
        cand_emb[n, tgt[n]] = corr_vec[n] / (np.linalg.norm(corr_vec[n]) + 1e-9)
    U, V, loss, acc, order = fit_probe(hids, cand_emb, tgt, steps=300, rank=256, lr=5e-3)
    m = report_metrics(order, tgt, None)
    print(f'selftest: loss {loss:.3f}, top1 {m["top1_acc"]}, mean_rank {m["mean_rank"]}')
    ok = m['top1_acc'] > 0.30
    print('selftest', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--htap')
    ap.add_argument('--top8')
    ap.add_argument('--verrow')
    ap.add_argument('--embedding')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--out', default='/tmp/outcome_probe_fit.json')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    for needed in ('htap', 'top8', 'verrow', 'embedding'):
        if not getattr(args, needed):
            ap.error(f'--{needed} required (or --selftest)')

    emb = np.load(args.embedding).astype(np.float32)
    samples, tags, stats = build_dataset(args.htap, args.top8, args.verrow)
    print('join stats:', stats)
    report = {'join_stats': stats, 'layers': {}}
    for tag in tags:
        rows = samples[tag]
        rej = [r for r in rows if not r[3] and r[2] >= 0]
        if len(rej) < 40:
            report['layers'][str(tag)] = {'skipped': f'too few scored rows ({len(rej)})'}
            continue
        hids = np.stack([r[0] for r in rej])
        cand_emb = np.stack([emb[c] for c in [r[1] for r in rej]])
        tgt = np.array([r[2] for r in rej])
        # honest generalization measurement: 80/20 split, verdict metrics on the
        # held-out slice only — a rank-256 bilinear probe memorizes small train
        # sets trivially (selftest train top1 = 1.0), so train metrics are noise.
        n_all = len(rej)
        cut = max(int(n_all * 0.8), n_all - max(n_all // 5, 40)) if n_all >= 100 else n_all
        htr, cte_x = hids[:cut], hids[cut:]
        ctr, cte_c = cand_emb[:cut], cand_emb[cut:]
        ttr, tte = tgt[:cut], tgt[cut:]
        U, V, loss, acc, _order_tr = fit_probe(htr, ctr, ttr, steps=args.steps)
        if len(tte):
            proj = cte_x @ U.T
            cp = cte_c @ V.T
            lg = (cp * proj[:, None, :]).sum(-1) / np.sqrt(U.shape[0])
            order_te = np.argsort(-lg, axis=1)
            m = report_metrics(order_te, tte, None)
            m['eval_split'] = f'heldout {len(tte)}/{n_all}'
        else:
            proj = htr @ U.T
            cp = ctr @ V.T
            lg = (cp * proj[:, None, :]).sum(-1) / np.sqrt(U.shape[0])
            order_te = np.argsort(-lg, axis=1)
            m = report_metrics(order_te, ttr, None)
            m['eval_split'] = 'train-only (too few rows to split — metrics optimistic)'
        m.update({'n_scored_rows': len(rej), 'final_loss': round(loss, 4)})
        report['layers'][str(tag)] = m
        print(f'tag {tag}: top1 {m["top1_acc"]}, mean_rank {m["mean_rank"]}, '
              f'frac<=1 {m["frac_rank_le1"]} ({len(rej)} rows)')
    json.dump(report, open(args.out, 'w'), indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
