"""EcoSpec Phase-1 build_dataset (2026-12-13) — change 3, first component.

Joins the three aligned capture streams into predictor training examples:

  latent stream (DLD1, path=0 chain): (slot, apos, i) -> 256fp32 drafter latent
    of chain step s=i+1, i.e. the state BEFORE predicting chain[i+1].
  label stream (TKD3): window records keyed by pos0 (=apos of the owning draft),
    rows m with exact pos deltas; per (visit v, row m) the top-k experts.
  candidate stream (top8 JSONL): (slot, apos, i) -> top-8 ids/probs (Phase-3
    rescore target; pass-through joined but not required for v1 training).

JOIN RULE (exact, validated by construction): window at pos0 was produced by
the draft at apos=pos0; latent(apos, i) pairs with window row m=i. Rows of one
window are the chain steps the verify actually consumed. Latents from a draft
whose chain row was NEVER consumed (rejected before reaching depth i+1) are
dropped with a counter — training on them would teach cost for rows that
never happened (distribution-shift defense, inverse direction).

LABELS per row m of window W (phys-layer decomposition per ecospec_phase0):
  - union multi-hot: distinct (phys_layer, expert) pairs seen in rows 0..m,
    emitted as per-visit binary vectors (48 x 128 bits, packed) — aux target
    for the recall@8 acceptance gate.
  - marginal_new[m]: count of (phys, expert) pairs first appearing at row m
    (not in rows 0..m-1) — the direct cost-learning scalar sequence.
  - total distinct at window end + per-pass decomposition.

Output: /tmp/ecospec_dataset.ndN.npz  (X float32 [n,256], Y_multihot uint8
[n,48,16] bitpacked, Y_marginal int16 [n,16] per row-in-window index,
meta json sidecar). numpy required.
Anti-vacuity: dataset rows < 800 -> INCONCLUSIVE verdict, do not train.
"""
import json, math, os, struct, sys

import numpy as np

CORE_START, CORE_END = 6, 18
NCORE = CORE_END - CORE_START

def phys_layer(visit):
    if visit < CORE_START:
        return visit, -1
    core_visits = 3 * NCORE
    if visit < CORE_START + core_visits:
        off = visit - CORE_START
        return CORE_START + (off % NCORE), off // NCORE
    return visit - 2 * NCORE, -1

def load_tkd(path):
    meta = json.load(open(path + '.meta.json'))
    nv, tk = meta['n_visits'], meta['top_k']
    data = open(path, 'rb').read()
    recs = []
    off = 0
    while off + 32 <= len(data):
        hdr = struct.unpack('<8i', data[off:off + 32])
        if hdr[0] != 0x544B4433 or hdr[7] < 1 or hdr[7] > 16:
            break
        M = hdr[7]
        body = off + 32
        deltas = list(struct.unpack(f'<{M}i', data[body:body + M * 4]))
        body += M * 4
        need = nv * M * tk * 4
        if body + need > len(data):
            break
        rows = []
        for v in range(nv):
            vr = []
            for m in range(M):
                vb = body + (v * M + m) * tk * 4
                vr.append(struct.unpack(f'<{tk}i', data[vb:vb + tk * 4]))
            rows.append(vr)   # rows[visit][row] = topk tuple
        recs.append({'pos': hdr[2], 'tok': hdr[3], 'M': M, 'rows': rows, 'deltas': deltas})
        off = body + need
    return recs, (nv, tk)

def load_dld1(path):
    data = open(path, 'rb').read()
    recs = []
    off = 0
    while off + 1056 <= len(data):
        hdr = struct.unpack('<8i', data[off:off + 32])
        if hdr[0] != 0x444C4431:
            break
        lat = struct.unpack('<256f', data[off + 32:off + 1056])
        recs.append({'slot': hdr[2], 'apos': hdr[3], 'i': hdr[4], 'plen': hdr[5],
                     'tok': hdr[6], 'path': hdr[7], 'lat': lat})
        off += 1056
    return recs

def build(nd, verbose=True):
    tk_path = f'/tmp/ecospec_topk.bin.nd{nd}'
    lat_path = f'/tmp/ecospec_latent.bin.nd{nd}'
    if not (os.path.exists(tk_path) and os.path.exists(lat_path)):
        return {'nd': nd, 'error': 'streams missing'}
    wins, (nv, tk) = load_tkd(tk_path)
    lats = load_dld1(lat_path)
    # latent lookup: (apos, i) -> latent vector. pos=apos+i pairs with window row.
    lat_map = {}
    lat_tok_map = {}
    for l in lats:
        if l['path'] != 0:
            continue
        lat_map[(l['apos'], l['i'])] = l['lat']
        lat_tok_map[(l['apos'], l['i'])] = l['tok']   # draft token chain[i+1] this latent predicts

    X, Ymarg, Yhot, Yrow, Toks = [], [], [], [], []
    stats = {'windows': 0, 'rows_total': 0, 'rows_joined': 0, 'rows_dropped_nolatent': 0,
             'rows_dropped_prefill': 0, 'rows_anchor_accum_only': 0, 'latents_unconsumed': len(lat_map)}
    consumed_keys = set()
    # bitpack helper: 48 visits x 128 experts -> [48,16] uint8
    def pack_visit_bits(visit_expert_sets):
        out = np.zeros((nv, 16), dtype=np.uint8)
        for v, eset in visit_expert_sets.items():
            for e in eset:
                if 0 <= e < 128:
                    out[v, e // 8] |= (1 << (e % 8))
        return out

    for w in wins:
        M = w['M']
        if M > 8:   # prefill/merged rows: M beyond nd+1 can never be a verify window at nd<=6
            stats['rows_dropped_prefill'] += M
            continue
        stats['windows'] += 1
        stats['rows_total'] += M
        # per-row expert sets per visit, with phys decomposition. Rows WITHOUT a
        # latent (structurally row 0, the anchor — its latent was never captured as
        # a chain step) still feed the cumulative union: the marginal cost of row m
        # is its experts new vs rows 0..m-1, so skipping the anchor row's experts
        # would corrupt every later row's marginal. Only latent-bearing rows emit
        # training examples; latentless rows are accumulation-only, not drops.
        seen_pairs = set()          # (phys_layer, expert) cumulative within window
        row_examples = []           # (m, key_or_None, marginal, row_sets)
        for m in range(M):
            # corrected join (2026-12-13, vacuity catch): latent(apos, i) is the state
            # BEFORE predicting chain[i+1]; chain[i+1] is verified at window row m=i+1
            # (verrow convention: row i sits at cur_pos+i; row 0 is the anchor consuming
            # next_tok — it never has a latent, correctly). The first-cut m=i pairing was
            # a systematic one-row feature-label shift — noise by construction.
            key = (w['pos'], m - 1) if m >= 1 else None
            has_lat = key is not None and key in lat_map
            row_sets = {}
            marginal = 0
            for v in range(nv):
                pl, ps = phys_layer(v)
                es = set(e for e in w['rows'][v][m] if e >= 0)
                row_sets[v] = es
                for e in es:
                    if (pl, e) not in seen_pairs:
                        marginal += 1
                        seen_pairs.add((pl, e))
            row_examples.append((m, key if has_lat else None, marginal, row_sets))
            if not has_lat:
                stats['rows_anchor_accum_only'] = stats.get('rows_anchor_accum_only', 0) + 1
        # cumulative union multi-hot per row; examples only where a latent exists
        cum_sets = {v: set() for v in range(nv)}
        for m, key, marginal, row_sets in row_examples:
            for v in range(nv):
                cum_sets[v] |= row_sets[v]
            if key is None:
                continue
            X.append(lat_map[key])
            Toks.append(lat_tok_map.get(key, 0))
            Ymarg.append((m, marginal))
            Yhot.append(pack_visit_bits(cum_sets).copy())
            Yrow.append(pack_visit_bits(row_sets).copy())
            consumed_keys.add(key)
            stats['rows_joined'] += 1
    stats['latents_unconsumed'] -= len(consumed_keys)
    # note: chain step nd (i=nd-1 -> row nd) IS consumed; only the final chain token's
    # own step has no verify row when the window is full-length

    if not X:
        return {'nd': nd, 'error': 'no joined rows', 'stats': stats}
    Xa = np.array(X, dtype=np.float32)
    maxm = 16
    Ym = np.zeros((len(Ymarg), maxm), dtype=np.int16)
    for r, (idx, marg) in enumerate(Ymarg):
        Ym[r, idx] = marg
    Yh = np.stack(Yhot)
    Yr = np.stack(Yrow)
    out = f'/tmp/ecospec_dataset.nd{nd}.npz'
    np.savez_compressed(out, X=Xa, Y_marginal=Ym, Y_multihot=Yh, Y_rowhot=Yr, Toks=np.array(Toks, dtype=np.int32))
    meta = {'nd': nd, 'rows': len(X), 'stats': stats,
            'X': 'float32 [n,256] draft-time latent (chain path=0)',
            'Y_marginal': 'int16 [n,16], nonzero only at row-in-window index — marginal new (phys,expert) pairs',
            'Y_multihot': 'uint8 [n,48,16] bitpacked cumulative union multi-hot (128 experts per visit)',
            'Y_rowhot': 'uint8 [n,48,16] bitpacked PER-ROW expert multi-hot — the primary prediction target'}
    json.dump(meta, open(out + '.meta.json', 'w'), indent=1)
    if verbose:
        print(f'nd{nd}: rows={len(X)} windows={stats["windows"]} joined={stats["rows_joined"]} '
              f'anchor_accum={stats["rows_anchor_accum_only"]} dropped_prefill={stats["rows_dropped_prefill"]} '
              f'unconsumed_latents={stats["latents_unconsumed"]}')
    return {'nd': nd, 'rows': len(X), 'stats': stats,
            'verdict': 'OK' if len(X) >= 800 else 'INCONCLUSIVE-volume'}

def main():
    only = os.environ.get('ECOSPEC_ONLY_ND')
    nds = [int(only)] if only else [1, 3, 6]
    rep = {}
    for nd in nds:
        rep[f'nd{nd}'] = build(nd)
    json.dump(rep, open('/tmp/ecospec_dataset_report.json', 'w'), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'stats'} for k, v in rep.items()}, indent=1))

if __name__ == '__main__':
    main()
