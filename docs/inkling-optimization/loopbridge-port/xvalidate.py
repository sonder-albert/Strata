"""Cross-validate fold_ref.py against the paper's own torch reference with REAL checkpoint maps.

If this passes, any Metal kernel matching fold_ref.py bit-for-bit also matches the paper.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/Users/sonder/dageno-modelbench/refs/loopbridge/inkling")
sys.path.insert(0, "/Users/sonder/dageno-modelbench/research/loopbridge-port")

# load real adapter maps from checkpoint
ck = torch.load("/Users/sonder/dageno-modelbench/loopbridge/checkpoint-3x2-24m.pt",
                map_location="cpu", weights_only=False)
ts = ck["trainable_state"]
cfg = ck["system_config"]
n = 2  # decode depth for the 3x2 cell
m = 3  # prefill passes
max_m = ck["system_config"].get("max_prefill_passes", 3)

kl = ts["kv_maps.k_loop.2"].float().numpy()   # [n, num_loop_global, max_m, hkv, hd, hd]
vl = ts["kv_maps.v_loop.2"].float().numpy()
kp = ts["kv_maps.k_post.2"].float().numpy()   # [num_post_global, hkv, hd, hd]
vp = ts["kv_maps.v_post.2"].float().numpy()
print("kv map shapes:", kl.shape, kp.shape)

from fold_ref import fold_cache, cache_slot, NUM_LAYERS

rng = np.random.default_rng(42)
B, H, L, D = 1, 8, 32, 128
kv = {}
for p in range(m):
    for l in range(NUM_LAYERS):
        kv[cache_slot(p, l)] = (rng.standard_normal((B, H, L, D)).astype(np.float32),
                                rng.standard_normal((B, H, L, D)).astype(np.float32))

out_np = fold_cache(kv, m, n, kl, vl, kp, vp)

# torch reference: InklingKVMapAdapter.map_loop_cross for one global layer, compare numerically
from model import InklingKVMapAdapter
class C: pass
c = C()
c.loop_layer_index_start, c.loop_layer_index_end, c.num_hidden_layers = 6, 18, 24
# full attention = not in local_layer_ids: L5,11,17,23 -> hybrid
c.layer_types = ["hybrid" if l in (5, 11, 17, 23) else "hybrid_sliding" for l in range(24)]
c.num_key_value_heads, c.head_dim, c.loop_num_passes = 8, 128, 3

ad = InklingKVMapAdapter(c, device=torch.device("cpu"), decode_depths=(2,), kv_map_layers="global",
                         cross_pass=True, max_prefill_passes=max_m)
with torch.no_grad():
    ad.k_loop["2"].copy_(torch.from_numpy(kl))
    ad.v_loop["2"].copy_(torch.from_numpy(vl))
    ad.k_post["2"].copy_(torch.from_numpy(kp))
    ad.v_post["2"].copy_(torch.from_numpy(vp))

fails = 0
for k in range(n):
    for l, off in ((11, 5), (17, 11)):
        keys_all = [torch.from_numpy(kv[cache_slot(p, l)][0]) for p in range(m)]
        vals_all = [torch.from_numpy(kv[cache_slot(p, l)][1]) for p in range(m)]
        j = max(0, min(m - 1, m - n + k))
        kt, vt = ad.map_loop_cross(n, k, j, off, keys_all, vals_all, pass_pairing="tail")
        kn, vn = out_np[cache_slot(k, l)]
        dk = np.abs(kt.detach().numpy() - kn).max()
        dv = np.abs(vt.detach().numpy() - vn).max()
        print(f"pass{k} L{l}: max|dK|={dk:.2e} max|dV|={dv:.2e}")
        if dk > 1e-4 or dv > 1e-4:
            fails += 1
print("XVALIDATE", "PASS" if fails == 0 else f"FAIL({fails})")
