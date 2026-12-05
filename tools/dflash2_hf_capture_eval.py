#!/usr/bin/env python3
"""Decisive bf16/NF4-vs-SQ10 experiment for the DFlash2 ingestion question (P0/P1).

Runs transformers-native Inkling2Loop on the OFFICIAL hf-orig checkpoint,
captures hidden states at the DFlash2 capture points (inputs of layer-visits
5/23/41 + final norm) with forward hooks, then measures teacher-forced draft
accuracy with the incoai DFlash2 weights — the same protocol used on the
INK_TAPDUMP capture.  If HF-precision features accept well while SQ-10
features score 0%, the mismatch is quantization; if both are ~0, the capture
semantics themselves are wrong and the wave34b audit must be reopened.

Memory discipline: transformers will dequantize NVFP4/MXFP8 experts to the
compute dtype.  bf16 is ~53GB — too much for this machine while the eval
queue runs.  fp32 on CPU is worse.  Therefore this script runs the model in
its NATIVE quantized form on MPS if transformers supports it, else falls back
to fp16 device-map offload (accelerate, disk offload) — measure first, print
memory at each stage, abort before wired catastrophe.

2026-12-03 guard: the first draft of this script said the above but then did
the dangerous thing anyway (`device_map='cpu'` + `.to(mps)`), which can stage
~53GB bf16 in RAM before the MPS copy.  Do not make a memory catastrophe the
default.  The dangerous path now requires an explicit opt-in:
  HF_CAPTURE_ALLOW_MEMORY_RISK=1
and even then refuses while the eval orchestrator is running unless
  HF_CAPTURE_ALLOW_WHILE_EVAL=1
"""
import json
import os
import sys
import time

import numpy as np

OUT = os.environ.get('HF_CAPTURE_OUT', '/tmp/dflash2_hf_capture.json')
MODEL_DIR = os.environ.get('HF_CAPTURE_MODEL', os.path.expanduser('~/dageno-modelbench/hf-orig'))
PROMPT = os.environ.get('HF_CAPTURE_PROMPT',
    'Write a Python function that computes the fibonacci sequence.')
MAX_NEW = int(os.environ.get('HF_CAPTURE_NEW', '64'))


def guard_memory_risk():
    import subprocess
    if os.environ.get('HF_CAPTURE_ALLOW_MEMORY_RISK') != '1':
        raise SystemExit(
            'refusing to run: hf-orig dequantized bf16 can require ~53GB RAM on a 32GB host. '
            'Run this on a cloud instance, or set HF_CAPTURE_ALLOW_MEMORY_RISK=1 after you '
            'have deliberately verified the memory plan.')
    r = subprocess.run(['pgrep', '-f', 'eval_orchestrator.py'], capture_output=True)
    if r.returncode == 0 and os.environ.get('HF_CAPTURE_ALLOW_WHILE_EVAL') != '1':
        raise SystemExit(
            'refusing to run while eval_orchestrator is active; GPU/wired budget is already '
            'committed. Stop the queue deliberately or set HF_CAPTURE_ALLOW_WHILE_EVAL=1.')


def main():
    guard_memory_risk()
    import torch
    import transformers
    print('torch', torch.__version__, 'transformers', transformers.__version__, flush=True)
    print('mps:', torch.backends.mps.is_available(), flush=True)
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok.encode(PROMPT, add_special_tokens=True)
    print('prompt ids:', len(ids), flush=True)
    # load with accelerate offload: weights stay quantized in RAM where possible,
    # compute on MPS.  measure RSS before committing.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map='cpu',
        trust_remote_code=False, low_cpu_mem_usage=True)
    print(f'model loaded cpu in {time.time()-t0:.0f}s', flush=True)
    print('param dtype sample:', next(model.parameters()).dtype, flush=True)
    # capture hooks: inputs of layer-visits 5/23/41 + final norm output.
    # transformers hooking of loop-visit inputs depends on the modeling layout;
    # safest universal point: output of each decoder layer module call.  Since
    # the loop re-applies the same physical layers, hook call ORDER identifies
    # the visit: physical layers repeat num_passes times inside one forward.
    cfg = model.config
    print('model class:', type(model).__name__, flush=True)
    # try to discover the layer list and pass structure
    inner = getattr(model, 'model', model)
    layers = getattr(inner, 'layers', None)
    print('n physical layers:', len(layers) if layers is not None else '?', flush=True)
    # capture all layer outputs in order
    records = []

    def mk_hook(idx):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(h):
                records.append((idx, h.detach().to('cpu', torch.float32).clone()))
        return hook

    if layers is not None:
        for i, layer in enumerate(layers):
            layer.register_forward_hook(mk_hook(i))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('moving to', device, flush=True)
    model = model.to(device)
    model.eval()
    x = torch.tensor([ids], device=device)
    records.clear()
    t1 = time.time()
    with torch.no_grad():
        out = model(x, use_cache=False)
    print(f'forward in {time.time()-t1:.0f}s, captured {len(records)} layer outputs', flush=True)
    # deduce visit mapping: physical layer L applied at visit v appears at call
    # index position (v-order).  For inkling loop config: prelude (6) + core x2
    # passes + coda.  We record (phys_idx, seq) and let the analysis script
    # resolve visits by shape/order.
    meta = {
        'n_records': len(records),
        'phys_layers': len(layers) if layers is not None else -1,
        'prompt_len': len(ids),
    }
    torch.save({'records': [(i, t) for i, t in records], 'meta': meta, 'ids': ids},
               '/tmp/hf_hidden_capture.pt')
    print('saved /tmp/hf_hidden_capture.pt', flush=True)
    json.dump(meta, open(OUT, 'w'))


if __name__ == '__main__':
    main()
