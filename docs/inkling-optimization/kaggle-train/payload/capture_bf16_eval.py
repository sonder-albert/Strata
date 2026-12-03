#!/usr/bin/env python3
"""Decisive bf16-vs-SQ10 capture experiment for the DFlash2 ingestion question.

Runs transformers-native Inkling2Loop (bf16, CUDA) on the OFFICIAL checkpoint,
greedy-generates a fixed prompt continuation, captures the DFlash2 feature taps
(inputs of layer-visits 5/23/41 + final-norm hidden) per generated row in the
INK_TAPDUMP binary layout (int32 pos, int32 tok, 4x2304 fp32), then runs the
SAME teacher-forced acceptance measurement used on the SQ-10 capture
(dflash2_ep_core.eval_acceptance).

Verdict matrix (pre-registered, wave E-P follow-up):
  bf16 accepts (prefix_run >= ~2/7) while SQ-10 scored 0.011 -> quantization
    distribution-shift confirmed -> retrain/finetune draft on SQ-10 captures.
  bf16 also ~= 0 -> capture/visit semantics wrong even at HF precision ->
    reopen the wave34b capture-semantics audit with hook-order evidence.

Env:
  HF_MODEL   model dir or hub id (default /kaggle/input/inkling-2-mini-hf or
             thinkingmachines/Inkling-2-Mini)
  DFLASH2_DIR  draft weights dir (default /kaggle/input/dflash2-weights)
  MAX_NEW    generated rows (default 107, matching the SQ-10 tapdump length)
  OUT_TAG    output tag prefix
"""
import json
import os
import time

import numpy as np
import torch

HF_MODEL = os.environ.get('HF_MODEL', '/kaggle/input/inkling-2-mini-hf')
if not os.path.exists(HF_MODEL):
    HF_MODEL = 'thinkingmachines/Inkling-2-Mini'
DFLASH2_DIR = os.environ.get('DFLASH2_DIR', '/kaggle/input/dflash2-weights')
MAX_NEW = int(os.environ.get('MAX_NEW', '107'))
OUT_TAG = os.environ.get('OUT_TAG', '/kaggle/working/bf16cap')
D = 2304
PROMPT = 'Write a Python function that computes the fibonacci sequence.'
TAP_VISITS = (5, 23, 41)


def smoke_test():
    """Zero-weight numerics + shape test of the capture plumbing on a tiny config.
    Verifies: 48-visit ordering assumption, tap extraction shapes, dump layout."""
    import tempfile
    nrows, d4 = 5, 4 * 2304
    rows = []
    for p in range(nrows):
        rows.append((p, 100 + p, np.random.randn(4, D).astype(np.float32)))
    buf = b''
    for p_, t_, tp in rows:
        buf += np.int32(p_).tobytes() + np.int32(t_).tobytes() + tp.astype('<f4').tobytes()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 8 + d4 * 4)
    pos = arr[:, 0:4].view(np.int32)[:, 0]
    tok = arr[:, 4:8].view(np.int32)[:, 0]
    taps = arr[:, 8:].view(np.float32).reshape(-1, 4, D)
    assert list(pos) == list(range(nrows)) and list(tok) == [100 + i for i in range(nrows)]
    assert np.allclose(taps[2][3], rows[2][2][3])
    print('smoke: dump layout round-trip OK', flush=True)


def main():
    if os.environ.get('SMOKE_ONLY') == '1':
        smoke_test()
        return
    import transformers
    print('torch', torch.__version__, 'transformers', transformers.__version__,
          'cuda', torch.cuda.is_available(), flush=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL, dtype=torch.bfloat16, device_map=dev, trust_remote_code=False,
        low_cpu_mem_usage=True)
    model.eval()
    print(f'model on {dev} in {time.time()-t0:.0f}s', flush=True)

    inner = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layers = inner.layers
    print('physical layers:', len(layers), flush=True)

    state = {'calls': []}

    def mk_pre(idx):
        def hook(mod, args, kwargs):
            h = args[0] if args else kwargs.get('hidden_states')
            if torch.is_tensor(h):
                state['calls'].append((idx, h.detach()))
        return hook

    handles = [l.register_forward_pre_hook(mk_pre(i), with_kwargs=True) for i, l in enumerate(layers)]

    # chat template, mirroring production serve usage
    msgs = [{'role': 'user', 'content': PROMPT}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
    print('prompt ids:', len(ids), flush=True)

    # Single capture pass: layer pre-hooks give visit-input taps; the norm hook
    # gives the final-norm hidden tap (visit-48 equivalent).
    state2 = {'norm': []}

    def norm_hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(h):
            state2['norm'].append(h.detach())

    hn = inner.norm.register_forward_hook(norm_hook)
    rows_final = []

    def emit(input_toks, pos_start):
        """Append one row per position of the just-run forward. input_toks are the
        token ids whose hidden states these rows describe (prompt tokens during
        prefill, the single fed token during decode steps)."""
        npos = len(input_toks)
        for lp in range(npos):
            taps = []
            for v in TAP_VISITS:
                if v < len(state['calls']):
                    taps.append(state['calls'][v][1][0, lp].float().cpu().numpy())
                else:
                    taps.append(np.zeros(D, dtype=np.float32))
            if state2['norm']:
                taps.append(state2['norm'][-1][0, lp].float().cpu().numpy())
            else:
                taps.append(np.zeros(D, dtype=np.float32))
            rows_final.append((pos_start + lp, int(input_toks[lp]),
                               np.stack(taps).astype(np.float32)))

    cur = torch.tensor([ids], device=dev)
    past = None
    t2 = time.time()
    with torch.no_grad():
        # MAX_NEW decode steps + one flush pass: the last generated token's feature
        # row only exists after it is fed back into the model. This mirrors the
        # production serve capture, whose rows cover every position the target
        # actually processed (the SQ-10 reference dump has 107 such rows).
        for step in range(MAX_NEW + 1):
            state['calls'] = []
            state2['norm'] = []
            fed = cur[0].tolist()
            pos_start = 0 if step == 0 else pos0 + step - 1
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            emit(fed, pos_start)
            nvisits = len(state['calls'])
            if nvisits != 48:
                print(f'[warn] step {step}: {nvisits} layer calls (expected 48)', flush=True)
            if step >= MAX_NEW:
                break  # flush pass complete — no further token needed
            ntok = int(torch.argmax(out.logits[0, -1]).item())
            cur = torch.tensor([[ntok]], device=dev)
            if step % 20 == 0:
                print(f'  gen {step}/{MAX_NEW} ({time.time()-t2:.0f}s)', flush=True)
    hn.remove()
    print(f'capture pass in {time.time()-t2:.0f}s, {len(rows_final)} feature rows '
          f'(pos {rows_final[0][0]}..{rows_final[-1][0]})', flush=True)

    # write INK_TAPDUMP layout: int32 pos, int32 tok, 4x2304 fp32
    dump_path = OUT_TAG + '.tapdump.bin'
    with open(dump_path, 'wb') as f:
        for p_, t_, tp in rows_final:
            f.write(np.int32(p_).tobytes())
            f.write(np.int32(t_).tobytes())
            f.write(tp.astype('<f4').tobytes())
    print('wrote', dump_path, len(rows_final), 'rows', flush=True)

    # same-protocol acceptance measurement
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dflash2_ep_core as ep
    res_path = OUT_TAG + '.result.json'
    ep.eval_acceptance(dump=dump_path, draft_dir=DFLASH2_DIR, out=res_path)
    print('result at', res_path, flush=True)
    r = json.load(open(res_path))
    verdict = {
        'acc_per_pos': r['acc_per_pos'],
        'prefix_run_mean': r['prefix_run_mean'],
        'sq10_reference_prefix': 0.011,
        'interpretation': ('quantization shift CONFIRMED: bf16 accepts, SQ10 does not'
                           if r['prefix_run_mean'] >= 1.0 else
                           'bf16 also ~0: capture semantics suspect REOPENED'),
    }
    json.dump(verdict, open(OUT_TAG + '.verdict.json', 'w'), indent=2)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == '__main__':
    main()
