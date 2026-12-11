"""Generate fixed golden test vectors for Metal fold kernel bit-validation.

Produces:
  golden_in.npz   — input KV cache state (3-pass, small L) + adapter deltas
  golden_out.npz  — expected output after fold_cache(m=3, n=2)
  golden_meta.json — layout description

Deterministic: fixed seed, small sizes so exact comparison is meaningful.
Metal kernel output should match golden_out within fp16 storage tolerance.
"""
import numpy as np
import json
import sys
sys.path.insert(0, "/Users/sonder/dageno-modelbench/research/loopbridge-port")
from fold_ref import fold_cache, cache_slot, NUM_LAYERS, LOOP_START, LOOP_END

rng = np.random.default_rng(20261202)
m, n, B, H, L, D = 3, 2, 1, 8, 64, 128
max_m = 3

# input cache: all slots for m=3 passes
kv = {}
for p in range(m):
    for l in range(NUM_LAYERS):
        kv[cache_slot(p, l)] = (
            rng.standard_normal((B, H, L, D)).astype(np.float32),
            rng.standard_normal((B, H, L, D)).astype(np.float32),
        )

# adapter: use REAL trained deltas for the v2-48m checkpoint when available,
# else random. Real deltas matter because they have structured magnitudes.
try:
    import torch
    ck = torch.load("/Users/sonder/dageno-modelbench/loopbridge/checkpoint-3x2-v2-48m.pt",
                    map_location="cpu", weights_only=False)
    ts = ck["trainable_state"]
    kd = ts["kv_maps.k_loop.2"].float().numpy()
    vd = ts["kv_maps.v_loop.2"].float().numpy()
    kpd = ts["kv_maps.k_post.2"].float().numpy()
    vpd = ts["kv_maps.v_post.2"].float().numpy()
    src = "real-v2-48m"
except Exception:
    kd = rng.standard_normal((n, 2, max_m, H, D, D)).astype(np.float32) * 0.01
    vd = rng.standard_normal((n, 2, max_m, H, D, D)).astype(np.float32) * 0.01
    kpd = rng.standard_normal((1, H, D, D)).astype(np.float32) * 0.01
    vpd = rng.standard_normal((1, H, D, D)).astype(np.float32) * 0.01
    src = "random"

out = fold_cache(kv, m, n, kd, vd, kpd, vpd)

outdir = "/Users/sonder/dageno-modelbench/research/loopbridge-port/golden"
import os
os.makedirs(outdir, exist_ok=True)

# pack input cache into flat arrays keyed by slot
slots_in = {}
for slot, (K, V) in kv.items():
    slots_in[f"in_k_{slot}"] = K
    slots_in[f"in_v_{slot}"] = V
np.savez(os.path.join(outdir, "golden_in.npz"),
         k_loop_delta=kd, v_loop_delta=vd, k_post_delta=kpd, v_post_delta=vpd,
         **slots_in)

slots_out = {}
for slot, (K, V) in out.items():
    slots_out[f"out_k_{slot}"] = K
    slots_out[f"out_v_{slot}"] = V
np.savez(os.path.join(outdir, "golden_out.npz"), **slots_out)

meta = {
    "m": m, "n": n, "B": B, "H": H, "L": L, "D": D, "max_m": max_m,
    "adapter_source": src,
    "layout": "cache_slot(p,l) = l if l<6 or l>=18 or p==0 else 24+(p-1)*12+(l-6)",
    "global_layers": [11, 17, 23],
    "note": "fp32 throughout; Metal kernel in fp16 storage should match within fp16 rounding",
}
with open(os.path.join(outdir, "golden_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"golden vectors written ({src}) -> {outdir}")
print("in slots:", len(slots_in), "out slots:", len(slots_out))
