#!/usr/bin/env python3
"""Fold a Paddle-trained ctrlgate adapter (.pdparams) into the inference-time
safetensors sidecar the Metal engine expects:

    one fp32 tensor `bias` with shape [4, 12, 2, 2, 2304]
    = [gate_kind, loop_layer, pass_slot, {forget,message}, hidden]

The paddle trainer saves {'pass_bias': np.ndarray same layout} via paddle.save,
which is a pickle of the state dict — readable with plain pickle after the
paddle-free ndarray extraction below (no paddle dependency on the Mac side).

Usage:
  python3 ctrlgate_pdparams_fold.py adapter.pdparams out.safetensors
Then either:
  INK_CTRLGATE_BIAS=out.safetensors strata-inkling --serve ...
or use it as the B-leg env in dspark_speedab.py for the quality-neutral A/B.
"""
import json
import pickle
import struct
import sys

import numpy as np


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, 'rb') as f:
        obj = pickle.load(f)
    if 'pass_bias' in obj:
        arr = obj['pass_bias']
    else:
        # raw paddle state-dict: find the bias tensor by suffix
        key = next((k for k in obj if k.endswith('bias') and getattr(obj[k], 'ndim', 0) == 5), None)
        if key is None:
            print('FATAL: no pass_bias entry; keys:', list(obj)[:8])
            return 2
        arr = obj[key]
    arr = np.asarray(arr, dtype=np.float32)
    want = (4, 12, 2, 2, 2304)
    if tuple(arr.shape) != want:
        print('FATAL: shape', arr.shape, '!= expected', want)
        return 2
    if not np.isfinite(arr).all():
        print('FATAL: non-finite values in adapter — training diverged')
        return 2
    data = arr.tobytes()
    header = json.dumps({'bias': {'dtype': 'F32', 'shape': list(want), 'data_offsets': [0, len(data)]}})
    pad = (8 - (len(header) + 8) % 8) % 8
    header = header + ' ' * pad
    with open(dst, 'wb') as f:
        f.write(struct.pack('<Q', len(header)))
        f.write(header.encode())
        f.write(data)
    amax = float(np.abs(arr).max())
    nz = float((np.abs(arr) > 1e-6).mean())
    print(json.dumps({'written': dst, 'abs_max': round(amax, 5), 'nonzero_frac': round(nz, 4),
                      'note': 'abs_max ~0 means training did not move the bias — check loss curve before A/B'}))
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
