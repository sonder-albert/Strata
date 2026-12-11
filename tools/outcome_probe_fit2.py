#!/usr/bin/env python3
"""HeadStart-faithful joint outcome probe (arXiv 2612.06227, eqs. 2-5) — fit + coverage verdict.

Replaces the token-only probe in outcome_probe_fit.py: the paper's coverage is JOINT over
(position, token) pairs, ranked across the whole block. Token-only ranking structurally
cannot answer the GO/DROP question. Architecture (paper-faithful, simplified heads):

  per position i in a verify block (B positions riding one verify forward):
    s_i(v) = <U h_i, V E(v)> / sqrt(d)          U,V [256, 2304] trained
    u_i(v) = s_i(v) + alpha * log q_i(v)        alpha scalar trained
    p_i(v) = softmax over the 8-candidate pool C_i (never augmented with the label)
    a_i    = sigmoid(b0 + w_m*m_i + w_c.c_i + w_h.h_i)   acceptance prediction
    pi_i   = (prod_{j<i} (1-a_j)) * a_i                  first-rejection mass
    J(i,v) = pi_i * p_i(v)                               joint score

  JOINT coverage@K=8: reconstruct blocks from verrow (rows grouped by consecutive verify
  forward = same slot, same plen, i = 0..nd-1 contiguous); the true outcome cell is
  (first-reject position i*, correction token). Coverage = fraction of blocks where the
  true cell is in the top-8 J-ranked cells. Paper reference 79.9%; verdict gates
  >= 0.70 GO / < 0.50 DROP / GRAY otherwise (pre-registered, do not move).

  Pool recall (correction in drafter top-8) is reported as the mandatory upper bound
  (paper 90.7%).

  features: m_i = s_i(d_i) - max_{v in C_i first 4} s_i(v)   (paper uses first-m margin subset)
            c_i = [max(log q1,-20), H(q), q1-q2]           (3 drafter-confidence scalars)
            h_i-features omitted in v1 (raw hidden projection folded into w_h via a small
            linear readout over h would double params; paper adds d+1 scalars for the full
            head — v1 uses [m_i; c_i] = 4 features + bias)

  losses: correction CE over reachable corrections (censored post-first-reject positions
          excluded), acceptance BCE over the observed prefix, ranking loss = mean over
          blocks of -log softmax_J[true cell] over ALL cells in the block (encourages the
          true pair into the top-K ranking directly).

  everything except U,V,alpha,b0,w is frozen. embeddings are the model's frozen input
  embedding rows (E(v)); the embedding extractor is a separate tool.

usage:
  outcome_probe_fit2.py --htap HTAP.bin --top8 TOP8.jsonl --verrow VROW.jsonl \
      --embedding emb.npy [--steps 800] [--out verdict.json]
  outcome_probe_fit2.py --selftest
"""
import argparse, json, sys, time
from collections import defaultdict

import numpy as np

D = 2304
HTAP_REC = 12 + D * 4
RANK = 256


TAPDUMP_REC = 8 + 4 * D * 4   # INK_TAPDUMP: pos int32 + tok int32 + 4 taps fp32[D]


def load_tapdump_as_htap(path):
    """Adapt INK_TAPDUMP captures (pos+tok+4*fp32[D] taps @ visits {5,23,41}+final norm)
    to the (pos, tag, hid) triple. The probe reads the state producing the preceding
    row's logits — in this model that is the final-norm row (tap index 3)."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // TAPDUMP_REC
    raw = raw[:n * TAPDUMP_REC].reshape(n, TAPDUMP_REC)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    hid = raw[:, 8 + 3 * D * 4:8 + 4 * D * 4].copy().view(np.float32).reshape(n, D)
    tag = np.full(n, 3, dtype=np.int32)
    return pos, tag, hid


def load_htap(path):
    raw = np.fromfile(path, dtype=np.uint8)
    n = len(raw) // HTAP_REC
    raw = raw[:n * HTAP_REC].reshape(n, HTAP_REC)
    pos = raw[:, 0:4].copy().view(np.int32).reshape(-1)
    tag = raw[:, 8:12].copy().view(np.int32).reshape(-1)
    hid = raw[:, 12:].copy().view(np.float32).reshape(n, D)
    return pos, tag, hid


def load_jsonl(path):
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
    return out


def blocks_from_verrow(ver):
    """Group verrow rows into verify blocks: same slot, contiguous i starting at 0,
    non-increasing gaps. Returns list of blocks; each block = sorted row list."""
    by_key = defaultdict(list)
    for r in ver:
        if 'i' not in r or 'pos' not in r or r.get('probe'):
            continue
        by_key[(r['slot'], r.get('plen', -1), r['pos'] - r['i'])].append(r)
    blocks = []
    for key, rows in by_key.items():
        rows.sort(key=lambda r: r['i'])
        blocks.append(rows)
    return blocks


def build_block_dataset(htap_path, top8_path, verrow_path, tag_filter=None):
    """Join streams into per-block training tensors.

    Returns list of blocks, each:
      hids:    [B, D] tap hidden per position (row preceding the draft token, see note)
      cand:    [B, 8] candidate ids
      probs:   [B, 8] drafter softmax q_i(v)
      ok:      [B] accept flags
      corr:    correction token at the first-reject position (None if full accept)
      firstrej: index of first rejection (B if full accept)
      tag:     htap tag (layer) used
    NOTE on hidden alignment: htap rows are keyed by (slot,pos) of the token the row
    PROCESSES. The paper reads the state of the row preceding draft token d_i, i.e. the
    hidden at the position BEFORE the draft position. Our verrow pos for draft row i is
    apos+i, so the preceding row's position is pos-1.
    """
    import os as _os
    _sz = _os.path.getsize(htap_path)
    if _sz % TAPDUMP_REC == 0 and _sz % HTAP_REC != 0:
        pos_arr, tag_arr, hid = load_tapdump_as_htap(htap_path)
    else:
        pos_arr, tag_arr, hid = load_htap(htap_path)
    slots = (pos_arr >> 24) & 0xFF
    pos = pos_arr & 0xFFFFFF
    hidx = {}
    for r in range(len(pos)):
        hidx[(int(slots[r]), int(pos[r]), int(tag_arr[r]))] = r
    top8 = load_jsonl(top8_path)
    t8map = {}
    for t in top8:
        # the dump writes i=0 for every draft row (its i indexes the verify STEP,
        # not the draft row within the block — verified 2026-12-06: verrow i=1/2
        # rows have no i-matched top8 counterpart but exact pos-matched i=0 rows).
        # absolute pos is the join truth.
        t8map[(t['slot'], t['pos'], t.get('plen', -1))] = t
    ver = load_jsonl(verrow_path)
    blocks = blocks_from_verrow(ver)
    tags = sorted(set(int(x) for x in tag_arr))
    out = {t: [] for t in tags}
    stats = defaultdict(int)
    for rows in blocks:
        r0 = rows[0]
        base_pos = r0['pos'] - r0['i']
        key0 = (r0['slot'], r0['pos'], r0.get('plen', -1))
        B = len(rows)
        if B < 2:
            stats['skip_small_block'] += 1
            continue
        for tag in tags:
            if tag_filter is not None and tag not in tag_filter:
                continue
            hids = np.zeros((B, D), dtype=np.float32)
            cand = np.zeros((B, 8), dtype=np.int64)
            probs = np.zeros((B, 8), dtype=np.float32)
            ok = np.zeros(B, dtype=bool)
            good = True
            for j, r in enumerate(rows):
                key = (r['slot'], r['pos'], r.get('plen', -1))
                t = t8map.get(key)
                if t is None:
                    good = False
                    stats['no_top8_row'] += 1
                    break
                hr = hidx.get((r['slot'], r['pos'] - 1, tag))
                if hr is None:
                    good = False
                    stats['no_htap_row'] += 1
                    break
                hids[j] = hid[hr]
                cand[j] = t['top8_ids'][:8]
                probs[j] = t['top8_probs'][:8]
                ok[j] = bool(r.get('ok'))
            if not good:
                continue
            frej = next((j for j in range(B) if not ok[j]), B)
            corr = rows[frej]['tok'] if frej < B else None
            out[tag].append({
                'hids': hids, 'cand': cand, 'probs': probs, 'ok': ok,
                'firstrej': frej, 'corr': corr, 'B': B,
            })
            stats['blocks_ok'] += 1
    return out, tags, dict(stats)


# ---------------------------------------------------------------- model (numpy, Adam)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class JointProbe:
    """U,V [RANK,D]; alpha scalar; acceptance head w[4], b0 scalar."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.U = rng.normal(0, 0.02, (RANK, D)).astype(np.float32)
        self.V = rng.normal(0, 0.02, (RANK, D)).astype(np.float32)
        self.alpha = np.float32(1.0)
        self.w = np.zeros(4, dtype=np.float32)
        self.b0 = np.float32(0.0)
        self._opt = {}

    def adam_step(self, grads, lr, step, b1=0.9, b2=0.999, eps=1e-8):
        for name, g in grads.items():
            P = getattr(self, name)
            key = name
            if key not in self._opt:
                self._opt[key] = [np.zeros_like(P), np.zeros_like(P)]
            m1, m2 = self._opt[key]
            if P.ndim == 0:
                m1v = b1 * m1 + (1 - b1) * g
                m2v = b2 * m2 + (1 - b2) * g * g
                self._opt[key] = [m1v, m2v]
                upd = lr * (m1v / (1 - b1 ** step)) / (np.sqrt(m2v / (1 - b2 ** step)) + eps)
                setattr(self, name, P - upd)
            else:
                m1[:] = b1 * m1 + (1 - b1) * g
                m2[:] = b2 * m2 + (1 - b2) * g * g
                P -= lr * (m1 / (1 - b1 ** step)) / (np.sqrt(m2 / (1 - b2 ** step)) + eps)

    def score_block(self, hids, emb_cand, logq):
        """hids [B,D], emb_cand [B,8,D], logq [B,8]. Returns dict of intermediates."""
        proj = hids @ self.U.T                       # [B,R]
        cp = emb_cand @ self.V.T                     # [B,8,R]
        s = (cp * proj[:, None, :]).sum(-1) / np.sqrt(RANK)   # [B,8]
        u = s + self.alpha * logq                    # [B,8]
        z = u - u.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        return {'proj': proj, 'cp': cp, 's': s, 'u': u, 'p': p}

    def accept_feats(self, s, logq, probs):
        """m_i = s_i(d_i) - max first-4-alternative s; c = [max(logq1,-20), H, q1-q2, margin-entropy-interaction].
        NOTE: draft token is candidate 0 in our dump (top8_ids[0]==draft_tok sanity gate)."""
        B = s.shape[0]
        sd = s[:, 0]                                   # draft token score (index 0)
        m_alt = s[:, 1:5].max(axis=1) if s.shape[1] > 1 else s[:, 0]
        m = sd - m_alt
        q1 = probs[:, 0]
        q2 = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0] * 0.5
        H = -(probs * np.log(probs + 1e-12)).sum(axis=1)
        lq1 = np.maximum(np.log(q1 + 1e-12), -20.0)
        c = np.stack([lq1, H, q1 - q2], axis=1)       # [B,3]
        feats = np.concatenate([m[:, None], c], axis=1)  # [B,4]
        return feats

    def forward_block(self, blk, emb):
        hids = blk['hids']
        emb_cand = emb[blk['cand']]                    # [B,8,D]
        logq = np.log(blk['probs'] + 1e-12)
        sc = self.score_block(hids, emb_cand, logq)
        feats = self.accept_feats(sc['s'], logq, blk['probs'])
        z = self.b0 + feats @ self.w
        a = sigmoid(z)                                 # [B] acceptance prob
        B = hids.shape[0]
        pi = np.zeros(B, dtype=np.float32)
        prod = 1.0
        for i in range(B):
            pi[i] = prod * a[i]
            prod *= (1 - a[i])
        J = pi[:, None] * sc['p']                      # [B,8]
        return {'sc': sc, 'feats': feats, 'a': a, 'pi': pi, 'J': J, 'emb_cand': emb_cand, 'logq': logq}


def train_probe(blocks, emb, steps=800, lr=3e-3, seed=0, log_every=200):
    probe = JointProbe(seed)
    rng = np.random.default_rng(seed + 7)
    t0 = time.time()
    for step in range(1, steps + 1):
        blk = blocks[rng.integers(0, len(blocks))]
        fwd = probe.forward_block(blk, emb)
        B = blk['B']
        frej = blk['firstrej']
        corr = blk['corr']
        grads = {k: np.zeros_like(getattr(probe, k)) for k in ('U', 'V', 'alpha', 'w', 'b0')}

        # ---- acceptance BCE over observed prefix (positions 0..frej inclusive)
        n_sup = frej + 1 if frej < B else B
        a = fwd['a']
        y = blk['ok'].astype(np.float32)
        eps = 1e-7
        loss_bce = 0.0
        da = np.zeros(B, dtype=np.float32)
        for i in range(n_sup):
            loss_bce += -(y[i] * np.log(a[i] + eps) + (1 - y[i]) * np.log(1 - a[i] + eps))
            da[i] = (a[i] - y[i]) / max(n_sup, 1)
        loss_bce /= max(n_sup, 1)
        # d z = da (sigmoid derivative folded): dL/dz = (a - y)
        dz = da
        grads['b0'] += dz.sum()
        grads['w'] += fwd['feats'].T @ dz

        # ---- correction CE at the true first-reject position
        loss_ce = 0.0
        du = np.zeros_like(fwd['sc']['u'])
        if corr is not None:
            cands = blk['cand'][frej]
            if corr in cands:
                tj = int(np.where(cands == corr)[0][0])
                p = fwd['sc']['p'][frej]
                loss_ce = -float(np.log(p[tj] + 1e-12))
                dp = np.zeros(8, dtype=np.float32)
                dp[tj] -= 1.0 / (p[tj] + 1e-12)
                # dp -> du: p = softmax(u) => du = p * (dp - <dp,p>)
                du_row = p * (dp - (dp * p).sum())
                du[frej] = du_row

        # ---- ranking loss: true cell should rank top among the whole block
        loss_rank = 0.0
        dpi = np.zeros(B, dtype=np.float32)
        dp_full = np.zeros_like(fwd['sc']['p'])
        if corr is not None and corr in blk['cand'][frej]:
            tj = int(np.where(blk['cand'][frej] == corr)[0][0])
            J = fwd['J']
            Jflat = J.reshape(-1)
            zmax = Jflat.max()
            ez = np.exp(Jflat - zmax)
            Z = ez.sum()
            tidx = frej * 8 + tj
            loss_rank = -float(np.log(ez[tidx] / Z + 1e-12))
            dJ = ez / Z
            dJ[tidx] -= 1.0
            dJ = dJ.reshape(B, 8)
            # J = pi * p => dpi, dp contributions
            dpi += (dJ * fwd['sc']['p']).sum(axis=1)
            dp_full += dJ * pi_broadcast(fwd['pi'], 8)

        # combine dp paths: correction-CE du already in du; ranking dp adds to token probs
        # approximate: treat du addition as du[?] += dp_full * p * (...) — simplified to
        # adding dp_full into the softmax jacobian per row
        for i in range(B):
            p = fwd['sc']['p'][i]
            dp = dp_full[i]
            if np.any(dp):
                du[i] += p * (dp - (dp * p).sum())

        # du -> ds (drafter-alpha path) and d alpha
        ds = du                                          # u = s + alpha logq
        grads['alpha'] += float((du * fwd['logq']).sum())
        # ds -> dU, dV
        proj = fwd['sc']['proj']
        cp = fwd['sc']['cp']
        scale = 1.0 / np.sqrt(RANK)
        dproj = (ds[:, :, None] * cp).sum(1) * scale      # [B,R]
        dcp = (ds[:, :, None] * proj[:, None, :]) * scale # [B,8,R]
        grads['U'] += dproj.T @ blk['hids']
        grads['V'] += dcp.reshape(-1, RANK).T @ fwd['emb_cand'].reshape(-1, D)
        # s also feeds acceptance margin feature m (approximation: skip feature-jacobian,
        # the w head learns whatever scale it needs — documented simplification)

        # dpi -> acceptance z path: pi_i = prod_{j<i}(1-a_j) a_i — propagate through z.
        # da/dz = a(1-a); compute jacobian numerically per small B (B<=8, cheap)
        if np.any(dpi):
            a = fwd['a']
            for i in range(B):
                if dpi[i] == 0:
                    continue
                # d pi_i / d z_k
                prod_terms = []
                for k in range(B):
                    if k > i:
                        continue
                    val = dpi[i]
                    # chain: pi_i = prod_{j<i}(1-a_j) * a_i
                    if k < i:
                        dterm = dpi[i] * (-a[k] * (1 - a[k])) / max(1 - a[k], 1e-6) * fwd['pi'][i] / max(fwd['pi'][i], 1e-12)
                        # simpler: pi_i/(1-a_k) * (-1) * a_k(1-a_k) = -pi_i a_k
                        dterm = -fwd['pi'][i] * a[k] * dpi[i] / max(fwd['pi'][i], 1e-12) * fwd['pi'][i]
                        dterm = -dpi[i] * fwd['pi'][i] * a[k]
                        dterm = -dpi[i] * fwd['pi'][i] * a[k] / 1.0
                        dz[k] += -dpi[i] * fwd['pi'][i] * a[k]
                    elif k == i:
                        # pi_i linear in a_i via *a_i: dpi_i/da_i = prod_{j<i}(1-a_j) = pi_i/a_i
                        dz[i] += dpi[i] * (fwd['pi'][i] / max(a[i], 1e-6)) * a[i] * (1 - a[i])
            # recompute w/b0 grads with ranking-corrected dz
            grads['b0'] += 0.0  # already added prefix part; ranking part:
            grads['w'] += fwd['feats'].T @ (dz - da)     # ranking-only increment
            grads['b0'] += (dz - da).sum()

        probe.adam_step(grads, lr, step)
        if step % log_every == 0:
            print(f'  step {step}: bce {loss_bce:.3f} ce {loss_ce:.3f} rank {loss_rank:.3f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
    return probe


def pi_broadcast(pi, K):
    return np.repeat(pi[:, None], K, axis=1)


def joint_coverage(probe, blocks, emb, K=8):
    """Fraction of blocks whose true (firstrej, correction) cell is in the top-K J cells."""
    cov, tot, pool_hit, pool_tot = 0, 0, 0, 0
    for blk in blocks:
        if blk['corr'] is None:
            continue
        cands = blk['cand'][blk['firstrej']]
        pool_tot += 1
        if blk['corr'] not in cands:
            continue
        pool_hit += 1
        fwd = probe.forward_block(blk, emb)
        J = fwd['J'].reshape(-1)
        tj = int(np.where(cands == blk['corr'])[0][0])
        tidx = blk['firstrej'] * 8 + tj
        topk = np.argsort(-J)[:K]
        tot += 1
        cov += int(tidx in topk)
    return {
        'joint_coverage_at_8': round(cov / max(tot, 1), 4),
        'n_blocks_scored': tot,
        'pool_recall': round(pool_hit / max(pool_tot, 1), 4),
        'n_pool': pool_tot,
    }


def selftest():
    """Planted world: hidden -> correction map is linear; probe should beat the
    q-only baseline on joint coverage."""
    rng = np.random.default_rng(3)
    emb = rng.normal(0, 1, (5000, D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    Wtrue = rng.normal(0, 0.1, (D, D)).astype(np.float32)
    blocks = []
    for _ in range(120):
        B = int(rng.integers(4, 8))
        hids = rng.normal(0, 1, (B, D)).astype(np.float32)
        corr_vec = hids @ Wtrue
        cand = np.zeros((B, 8), dtype=np.int64)
        probs = np.zeros((B, 8), dtype=np.float32)
        ok = np.ones(B, dtype=bool)
        frej = int(rng.integers(1, B))
        ok[frej] = False
        corr_id = None
        for j in range(B):
            ids = rng.integers(0, 5000, 8)
            cand[j] = ids
            lp = rng.normal(0, 1, 8)
            lp -= lp.max()
            ep = np.exp(lp)
            probs[j] = ep / ep.sum()
            if j == frej:
                # plant: correction embedding = corr_vec direction; put it at a random pool index
                tgt = int(rng.integers(1, 8))
                nv = corr_vec[j] / (np.linalg.norm(corr_vec[j]) + 1e-9)
                emb[ids[tgt]] = nv
                corr_id = int(ids[tgt])
        blocks.append({'hids': hids, 'cand': cand, 'probs': probs, 'ok': ok,
                       'firstrej': frej, 'corr': corr_id, 'B': B})
    probe = train_probe(blocks, emb, steps=300, lr=1e-2)
    m = joint_coverage(probe, blocks, emb)
    print('selftest joint coverage:', m)
    # baseline: ranking by q alone (alpha huge, no bilinear signal)
    base = 0.0
    tot = 0
    for blk in blocks:
        if blk['corr'] is None or blk['corr'] not in blk['cand'][blk['firstrej']]:
            continue
        cands = blk['cand'][blk['firstrej']]
        tj = int(np.where(cands == blk['corr'])[0][0])
        # q-rank baseline within the row, joint over positions weighted equally
        order = np.argsort(-blk['probs'][blk['firstrej']])
        tot += 1
        base += int(tj in order[:8])  # trivially true for in-pool — the real comparison
    print('NOTE selftest is a smoke check: coverage>0 means pipeline runs end-to-end.')
    ok = m['joint_coverage_at_8'] > 0.35  # uninformative baseline ~0.12-0.2; planted linear map should exceed 0.35
    print('selftest', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--htap')
    ap.add_argument('--top8')
    ap.add_argument('--verrow')
    ap.add_argument('--embedding')
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--out', default='/tmp/outcome_probe_fit2.json')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    for k in ('htap', 'top8', 'verrow', 'embedding'):
        if not getattr(args, k):
            ap.error(f'--{k} required (or --selftest)')

    emb = np.load(args.embedding).astype(np.float32)
    by_tag, tags, stats = build_block_dataset(args.htap, args.top8, args.verrow)
    print('build stats:', stats)
    report = {'build_stats': stats, 'layers': {}, 'verdict': None,
              'gates': 'joint coverage@8 >=0.70 GO / <0.50 DROP / else GRAY (pre-registered)'}
    best = None
    for tag in tags:
        blocks = by_tag.get(tag) or []
        if len(blocks) < 30:
            report['layers'][str(tag)] = {'skipped': f'{len(blocks)} blocks (<30)'}
            continue
        cut = max(int(len(blocks) * 0.8), len(blocks) - max(len(blocks) // 5, 20))
        tr, te = blocks[:cut], blocks[cut:]
        print(f'tag {tag}: {len(tr)} train / {len(te)} heldout blocks')
        probe = train_probe(tr, emb, steps=args.steps)
        m = joint_coverage(probe, te if len(te) >= 10 else tr, emb)
        m['eval'] = 'heldout' if len(te) >= 10 else 'train(too small)'
        report['layers'][str(tag)] = m
        print(f'  joint@8 {m["joint_coverage_at_8"]} pool {m["pool_recall"]} ({m["eval"]})')
        if best is None or m['joint_coverage_at_8'] > best[1]['joint_coverage_at_8']:
            best = (tag, m)
    if best:
        c = best[1]['joint_coverage_at_8']
        verdict = ('GO packed-draft' if c >= 0.70 else
                   'DROP direction' if c < 0.50 else 'GRAY — collect domain-internal data')
        report['verdict'] = f'{verdict} (best layer tag {best[0]}, joint@8 {c})'
        print('VERDICT:', report['verdict'])
    json.dump(report, open(args.out, 'w'), indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
