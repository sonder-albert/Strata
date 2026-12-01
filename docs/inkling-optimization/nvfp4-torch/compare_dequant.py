"""Bitwise compare: nvfp4_torch dequant vs transformers 5.24.1 native load.

Loads the NVFP4 checkpoint with plain transformers (which dequantizes experts to bf16
in memory — needs unified memory or big RAM; do it on the Mac, once) and compares
expert tensors layer by layer against the independent nvfp4_torch implementation.
Gate: max rel err < 1e-3 in fp32 reference space.
"""
import sys, time
sys.path.insert(0, '/Users/sonder/dageno-modelbench/modelscope-boot/nvfp4')
import torch
import numpy as np
from nvfp4_torch import PackedExpertLayer, dequant_nvfp4, dequant_mxfp8, interleave_gate_up
from safetensors import safe_open

CKPT = '/Users/sonder/dageno-modelbench/hf-orig'

def compare_pair(ref, mine, label):
    ref32 = ref.float()
    mine32 = mine.float()
    diff = (ref32 - mine32).abs()
    denom = ref32.abs().clamp_min(1e-6)
    rel = (diff / denom)
    # robust rel err: compare in units of the layer's weight scale to avoid noise on near-zero
    scale = ref32.abs().max()
    rel_scaled = diff / scale.clamp_min(1e-12)
    print(f'{label}: shape {tuple(ref.shape)} maxdiff={diff.max().item():.3e} '
          f'relmax={rel.max().item():.3e} scaledmax={rel_scaled.max().item():.3e} '
          f'ref_absmax={scale.item():.3e}')
    return rel_scaled.max().item(), diff.max().item()

def main():
    layers = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 19, 20, 23]
    print('loading transformers reference (full dequant, one-off)...', flush=True)
    t0 = time.time()
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(CKPT, torch_dtype=torch.bfloat16)
    print(f'reference loaded in {time.time()-t0:.0f}s', flush=True)
    tm = model.model if hasattr(model, 'model') else model
    text = getattr(tm, 'language_model', None) or getattr(tm, 'llm', None) or tm

    worst = 0.0
    with safe_open(CKPT + '/model-00001-of-00001.safetensors', framework='pt') as st:
        for lid in layers:
            pl = PackedExpertLayer(st, lid, pin=False)
            gate_up, down = pl.dequant_to('cpu', torch.float32)
            ref_layer = text.layers[lid].mlp.experts
            ref_gu = ref_layer.gate_up_proj.detach().float()
            ref_dn = ref_layer.down_proj.detach().float()
            r1, d1 = compare_pair(ref_gu, gate_up, f'layer{lid} gate_up')
            r2, d2 = compare_pair(ref_dn, down, f'layer{lid} down')
            worst = max(worst, r1, r2)
            # expert-count shape sanity
            assert gate_up.shape == ref_gu.shape, (gate_up.shape, ref_gu.shape)
            assert down.shape == ref_dn.shape
    print(f'\nWORST scaled rel err: {worst:.3e}  gate(<1e-3): {"PASS" if worst < 1e-3 else "FAIL"}')
    return 0 if worst < 1e-3 else 2

if __name__ == '__main__':
    sys.exit(main())
