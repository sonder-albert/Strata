#!/usr/bin/env python3
"""Fold a Paddle-trained engram adapter (.pdparams) into the inference-time
safetensors sidecar an injection host (torch eval harness or, later, the
engine) consumes:

    fp32 tensors, all in the canonical EngramAdapter layout:
      key_proj   [1536, 2304]  embed -> key projection
      value_proj [1536, 2304]  embed -> value projection
      norm_k     [2304]        RMSNorm weight of key path
      norm_q     [2304]        RMSNorm weight of hidden-state query path
      conv_w     [2304, 4]     depthwise causal shortconv, tap i multiplies v[t-3+i]
      out_scale  [1]           global output scale (delta = out_scale * (v + conv(v)))

The paddle trainer (train_engram_paddle.py) saves paddle.save(state) where state
is a pickle of numpy arrays keyed by parameter name, plus optimizer state under
'_sparrow'/'_adamw' and training metadata '_step'/'_loss'/'_mean20'. Optimizer
state is training-only and is intentionally dropped here. Readable with plain
pickle — no paddle dependency on the Mac side.

IMPORTANT: unlike ctrlgate, the adapter weights are NOT the whole engram runtime.
Serving also needs the static donor ngram tables (16 x ~10M rows x 96 dims),
the hy4 tokenizer, and hy4_id2cid.npy for donor re-tokenization. This file carries
only the trained graft; see the manifest it emits for the serving contract.

Usage:
  python3 engram_pdparams_fold.py engram_adapter_step1180.pdparams engram_step1180.safetensors
Then in torch validation:
  adapter = EngramAdapter(); adapter.load_state_dict(
      {k: torch.from_numpy(v) for k, v in load_safetensors(path).items()})
"""
import json
import pickle
import struct
import sys

import numpy as np

EXPECTED = {
    'key_proj': (1536, 2304),
    'value_proj': (1536, 2304),
    'norm_k': (2304,),
    'norm_q': (2304,),
    'conv_w': (2304, 4),
    'out_scale': (1,),
}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, 'rb') as f:
        obj = pickle.load(f)
    missing = [k for k in EXPECTED if k not in obj]
    if missing:
        print('FATAL: missing adapter keys', missing, '; keys present:', sorted(obj)[:12])
        return 2
    tensors = {}
    for k, want in EXPECTED.items():
        arr = np.ascontiguousarray(np.asarray(obj[k], dtype=np.float32))
        if tuple(arr.shape) != want:
            print(f'FATAL: {k} shape {arr.shape} != expected {want}')
            return 2
        if not np.isfinite(arr).all():
            print(f'FATAL: non-finite values in {k} — training diverged')
            return 2
        tensors[k] = arr

    # canonical safetensors: 8-byte LE header length + JSON header + contiguous data
    header = {}
    off = 0
    blobs = []
    for k in sorted(tensors):
        data = tensors[k].tobytes()
        header[k] = {'dtype': 'F32', 'shape': list(tensors[k].shape),
                     'data_offsets': [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    step = int(obj.get('_step', -1))
    header['__metadata__'] = {
        'source': 'paddle engram graft, train_engram_paddle.py',
        'train_step': str(step),
        'train_mean20_loss': f"{float(obj.get('_mean20', float('nan'))):.4f}",
        'insert_after_layer': '3',
        'semantics': 'delta = out_scale * (gate * emb@value_proj + depthwise_causal_conv4(gate * emb@value_proj)); conv tap i multiplies v[t-3+i]',
    }
    hjson = json.dumps(header)
    pad = (8 - (len(hjson) + 8) % 8) % 8
    hjson = hjson + ' ' * pad
    with open(dst, 'wb') as f:
        f.write(struct.pack('<Q', len(hjson)))
        f.write(hjson.encode())
        for b in blobs:
            f.write(b)

    stats = {k: {'abs_max': round(float(np.abs(v).max()), 5),
                 'rms': round(float(v.std()), 5)} for k, v in tensors.items()}
    print(json.dumps({'written': dst, 'train_step': step,
                      'tensors': stats,
                      'note': 'conv_w/out_scale far from zero means the graft moved off identity; '
                              'this says nothing about heldout gain — perplexity A/B decides'}))
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
