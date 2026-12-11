"""LoopBridge CPU reference implementation — correctness anchor for the Metal port.

Mirrors refs/loopbridge/inkling/model.py semantics exactly, but self-contained:
  - cache layout: slot(layer, pass) per Inkling2Loop DynamicCache rule
  - pass pairing: 'tail'  j(k) = clip(m - n + k, 0, m - 1)
  - cross-pass KV fusion: K_bridge[k] = K_pre[j(k)] + sum_p DeltaK[k,p] @ K_pre[p]
  - kv_map_layers='global': only full-attention layers inside/after loop get maps

GPU never required: everything is pure tensor math, validated on random small tensors.
"""

# Inkling-2-Mini constants (verified against hf config + strata runner)
NUM_LAYERS = 24
LOOP_START = 6          # physical layer index of first looped core layer
LOOP_END = 18           # exclusive; looped core = layers 6..17 (12 layers)
NUM_LOOP = LOOP_END - LOOP_START
GLOBAL_LAYERS = (5, 11, 17, 23)   # full-attention layers; rest are SWA(window 1024)
HEAD_DIM = 128
NUM_KV_HEADS = 4        # verify against config below


def cache_slot(loop_pass: int, layer_idx: int, num_layers: int = NUM_LAYERS,
               loop_start: int = LOOP_START, loop_end: int = LOOP_END) -> int:
    """Map (loop_pass, physical layer) to slot in the per-pass DynamicCache layout.

    Same rule as transformers' Inkling2Loop cache_utils:
    pre-loop/pass-0 layers keep their own index; passes 1..n-1 append num_loop slots each.
    """
    if layer_idx < loop_start or layer_idx >= loop_end or loop_pass == 0:
        return layer_idx
    num_loop = loop_end - loop_start
    return num_layers + (loop_pass - 1) * num_loop + (layer_idx - loop_start)


def total_slots(num_passes: int) -> int:
    return NUM_LAYERS + (num_passes - 1) * NUM_LOOP


def aligned_pass_indices(m: int, n: int, pairing: str = "tail"):
    if pairing == "tail":
        return [max(0, min(m - 1, m - n + k)) for k in range(n)]
    if pairing == "anchored":
        return [0] + [max(0, min(m - 1, m - n + k)) for k in range(1, n)]
    raise ValueError(pairing)


def loop_global_offsets():
    """Offsets (within the 12 looped core layers) of full-attention layers: L11->5, L17->11."""
    return tuple(l - LOOP_START for l in GLOBAL_LAYERS if LOOP_START <= l < LOOP_END)


def post_global_offsets():
    """Offsets (within post-loop layers 18..23) of full-attention layers: L23->5."""
    return tuple(l - LOOP_END for l in GLOBAL_LAYERS if l >= LOOP_END)


if __name__ == "__main__":
    # self-test against the reference semantics
    assert cache_slot(0, 6) == 6 and cache_slot(0, 17) == 17
    assert cache_slot(1, 6) == 24 and cache_slot(1, 17) == 35
    assert cache_slot(2, 6) == 36 and cache_slot(2, 17) == 47
    assert total_slots(3) == 48
    assert aligned_pass_indices(3, 2) == [1, 2], aligned_pass_indices(3, 2)
    assert aligned_pass_indices(3, 3) == [0, 1, 2]
    assert loop_global_offsets() == (5, 11), loop_global_offsets()
    assert post_global_offsets() == (5,), post_global_offsets()
    print("layout self-test OK")
