"""CPU golden reference of the LoopBridge KV fold — for bit-level validation of the Metal port.

Usage:
    python fold_ref.py selftest          # random-tensor self-consistency checks
    python fold_ref.py dump <out.npz>    # emit a fixed random test vector set for Metal A/B

The fold operates on a prefill cache with m passes and produces a decode cache with n passes.
Only GLOBAL attention layers are remapped (kv_map_layers='global'):
  - in-loop globals: physical L11 (loop offset 5), L17 (loop offset 11)
  - post-loop globals: physical L23 (post offset 5)
SWA layers and conv states are copied 1:1 from the tail-paired pass.
"""

import numpy as np

NUM_LAYERS = 24
LOOP_START, LOOP_END = 6, 18
NUM_LOOP = LOOP_END - LOOP_START
GLOBAL_LAYERS = (5, 11, 17, 23)
LOCAL_LAYERS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)


def is_global(l):
    return l not in LOCAL_LAYERS


def cache_slot(p, l, num_layers=NUM_LAYERS):
    if l < LOOP_START or l >= LOOP_END or p == 0:
        return l
    return num_layers + (p - 1) * NUM_LOOP + (l - LOOP_START)


def tail_pairing(m, n):
    return [max(0, min(m - 1, m - n + k)) for k in range(n)]


def fold_cache(kv, m, n, k_loop_delta, v_loop_delta, k_post_delta, v_post_delta):
    """kv: dict slot -> (K, V) with K,V shaped [B, H, L, D]. Returns dict slot -> (K, V).

    k_loop_delta: [n][off_idx][max_m][H,D,D] fp32 (cross-pass fusion deltas)
    k_post_delta: [off_idx][H,D,D]
    off_idx: index into (in-loop global offsets) = positions of L11,L17 within 6..17 -> (0,1)
    """
    out = {}
    pairing = tail_pairing(m, n)
    max_m = k_loop_delta.shape[2] if k_loop_delta.ndim >= 4 else m

    # 1. pre-loop layers copied unmodified (identical across passes)
    for l in range(LOOP_START):
        out[l] = kv[l]

    # 2. looped core
    for k, j in enumerate(pairing):
        for l in range(LOOP_START, LOOP_END):
            src_slot, dst_slot = cache_slot(j, l), cache_slot(k, l)
            Ks, Vs = kv[src_slot]
            if is_global(l) and LOOP_START <= l < LOOP_END:
                off_idx = (0 if l == 11 else 1)  # L11 -> 0, L17 -> 1
                Kf, Vf = Ks.astype(np.float32).copy(), Vs.astype(np.float32).copy()
                keys_all = [kv[cache_slot(p, l)][0].astype(np.float32) for p in range(m)]
                vals_all = [kv[cache_slot(p, l)][1].astype(np.float32) for p in range(m)]
                m_cur = len(keys_all)
                slot_offset = max_m - m_cur
                for p in range(m_cur):
                    slot = max(0, min(max_m - 1, slot_offset + p))
                    Kf += np.einsum("bhti,hoi->bhto", keys_all[p], k_loop_delta[k, off_idx, slot])
                    Vf += np.einsum("bhti,hoi->bhto", vals_all[p], v_loop_delta[k, off_idx, slot])
                out[dst_slot] = (Kf, Vf)
            else:
                out[dst_slot] = (Ks, Vs)

    # 3. post-loop coda layers
    for l in range(LOOP_END, NUM_LAYERS):
        Ks, Vs = kv[l]
        if is_global(l):
            Kf = Ks.astype(np.float32) + np.einsum("bhti,hoi->bhto", Ks.astype(np.float32), k_post_delta[0])
            Vf = Vs.astype(np.float32) + np.einsum("bhti,hoi->bhto", Vs.astype(np.float32), v_post_delta[0])
            out[l] = (Kf, Vf)
        else:
            out[l] = (Ks, Vs)
    return out


def selftest():
    rng = np.random.default_rng(0)
    m, n, B, H, L, D = 3, 2, 1, 8, 16, 128
    max_m = 3
    kv = {}
    for p in range(m):
        for l in range(NUM_LAYERS):
            kv[cache_slot(p, l)] = (rng.standard_normal((B, H, L, D)).astype(np.float32),
                                    rng.standard_normal((B, H, L, D)).astype(np.float32))
    kd = rng.standard_normal((n, 2, max_m, H, D, D)).astype(np.float32) * 0.01
    vd = rng.standard_normal((n, 2, max_m, H, D, D)).astype(np.float32) * 0.01
    kpd = rng.standard_normal((1, H, D, D)).astype(np.float32) * 0.01
    vpd = rng.standard_normal((1, H, D, D)).astype(np.float32) * 0.01

    out = fold_cache(kv, m, n, kd, vd, kpd, vpd)

    # identity check: zero deltas -> exact copy of paired pass
    out0 = fold_cache(kv, m, n, np.zeros_like(kd), np.zeros_like(vd),
                      np.zeros_like(kpd), np.zeros_like(vpd))
    pairing = tail_pairing(m, n)
    for k, j in enumerate(pairing):
        for l in range(LOOP_START, LOOP_END):
            a, b = out0[cache_slot(k, l)], kv[cache_slot(j, l)]
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), f"identity fail pass{k} layer{l}"
    # pre-loop untouched
    for l in range(LOOP_START):
        assert out[l][0] is kv[l][0]
    # fold actually modifies globals when deltas nonzero
    assert not np.allclose(out[cache_slot(0, 11)][0], kv[cache_slot(1, 11)][0])
    # SWA layers pass through even with nonzero deltas
    assert np.array_equal(out[cache_slot(0, 6)][0], kv[cache_slot(1, 6)][0])
    print("fold selftest OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
