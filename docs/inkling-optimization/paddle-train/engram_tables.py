"""fp16 memmap engram table reader — numpy-side, same lookup semantics as the torch
train_engram_cloud.py EngramTablesFp16. Tables were built by build_engram_tables_fp16.py
(16 shards of donor layer 1, 8 bigram heads then 8 trigram heads, dim 96 each)."""
import json
import numpy as np


class EngramTablesFp16:
    def __init__(self, table_dir, donor_layer=1):
        man = json.load(open(f'{table_dir}/fp16_manifest.json'))
        self.tables = {}
        self.primes = {}
        for t in man['tables']:
            key = (t['ngram_order'], t['head'])
            self.primes[key] = t['rows']
            self.tables[key] = np.memmap(f"{table_dir}/{t['file']}", dtype=np.float16,
                                         mode='r', shape=(t['rows'], 96))
        assert len(self.tables) == 16, f'need 16 tables, got {len(self.tables)}'

    def lookup(self, cids_window):
        """cids_window: [T,3] canonical ids. returns [T,1536] fp32. Vectorized:
        mix = xor_k(c_k * m_k) % rows per (order, head) — pure numpy reduce,
        no python row loops (matters at 800 samples x 512 positions per boot)."""
        T = len(cids_window)
        out = np.zeros((T, 16, 96), dtype=np.float32)
        mults = self._mults
        for order in (2, 3):
            span = cids_window[:, 3-order:].astype(np.int64)
            valid = (span >= 0).all(axis=1)
            if not valid.any():
                continue
            idxs = np.nonzero(valid)[0]
            span_v = span[idxs]
            m = mults[order][:order].astype(np.int64)
            prod = span_v * m[:order].reshape(1, order)
            mix = np.bitwise_xor.reduce(prod, axis=1)
            for head in range(8):
                key = (order, head)
                rows = mix % np.int64(self.primes[key])
                vecs = self.tables[key][rows].astype(np.float32)
                out[idxs, (order-2)*8 + head, :] = vecs
        return out.reshape(T, 1536)

    def bind_multipliers(self, layer_id):
        def layer_multipliers(layer_id, max_ngram=3, seed=0, n_canonical=88501):
            PRIME_1 = 10007
            max_long = np.iinfo(np.int64).max
            M_max = int(max_long // n_canonical)
            half_bound = max(1, M_max // 2)
            g = np.random.default_rng(int(seed + PRIME_1 * int(layer_id)))
            r = g.integers(low=0, high=half_bound, size=(max_ngram,), dtype=np.int64)
            return r * 2 + 1
        lm = layer_multipliers(layer_id)
        self._mults = {2: lm[:2], 3: lm[:3]}


def aligned_emb(cids_donor, pos_map, tables):
    """Per-sample embed construction: cids over donor tokens, pos_map inkling->donor index.
    Returns [T, 1536] fp32 (zero rows for unmappable positions)."""
    T = len(pos_map)
    out = np.zeros((T, 3), dtype=np.int64)
    for t in range(T):
        j = pos_map[t]
        if j < 0:
            out[t] = -1
            continue
        for kk in range(3):
            jj = j - (2 - kk)
            out[t, kk] = cids_donor[jj] if 0 <= jj < len(cids_donor) else 0
    emb = tables.lookup(out).astype(np.float32)
    emb[np.array(pos_map) < 0] = 0.0
    return emb
