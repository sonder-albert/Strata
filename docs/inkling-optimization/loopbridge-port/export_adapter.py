"""Export LoopBridge trainable_state into a flat, engine-friendly package.

Outputs:
  loopbridge_adapter.safetensors  — all tensors, flat keys, fp32
  loopbridge_adapter.json         — metadata: config, cell (m,n), key schema, shapes

Key schema (Metal-port oriented):
  kv.k_loop[n][pass][off]   -> (max_prefill_passes, hkv, hd, hd) fp32   (cross_pass=True)
  kv.k_post[n][off]         -> (hkv, hd, hd)
  lora.<layer>.<module>.{a,b}   — kept as pairs; merge happens in the weight-repack step
  delta.<layer>.<target>        — router gate / attnres query deltas
"""

import json
import sys
from pathlib import Path

import torch


def main(ckpt_path: str, out_dir: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ts = ck["trainable_state"]
    out = {}
    for k, v in ts.items():
        out[k] = v.float().contiguous()
    meta = {
        "mode": ck["mode"],
        "cells": ck["cells"],
        "system_config": ck["system_config"],
        "kl_tokens": ck["kl_tokens"],
        "optimizer_steps": ck["optimizer_steps"],
        "source": str(ckpt_path),
        "n_tensors": len(out),
    }
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import save_file
        save_file(out, str(outdir / "loopbridge_adapter.safetensors"))
        st = "safetensors"
    except ImportError:
        torch.save(out, str(outdir / "loopbridge_adapter.pt"))
        st = "torch"
    with open(outdir / "loopbridge_adapter.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"exported {len(out)} tensors ({st}) -> {outdir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
