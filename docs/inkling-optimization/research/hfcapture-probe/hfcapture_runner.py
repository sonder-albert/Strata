"""dflash2 hf-capture decisive experiment: capture runner (2026-12-13).
Experiment card: docs/inkling-optimization/research/dflash2-hfcapture-experiment-card.md

Captures bf16-native hidden states at the DFlash2 tap points on the hf-orig
quantized checkpoint (JIT dequant, forward-only), then runs the SAME acceptance
protocol as dflash2_offline_ep_eval.py against the incoai DFlash2 weights.

Tap spec (from offline-eval line 55 + arch spec):
  tap0 = input-side hidden at visit 5   (execution order, 0-based)
  tap1 = input-side hidden at visit 23
  tap2 = input-side hidden at visit 41
  tap3 = final-norm output
Loop structure (24 physical layers, core 6..17, 3 passes):
  exec-order visits per forward: 6 prelude + 12x3 core + 6 coda = 48.
  visit 5  = output of physical layer 4 (pre-loop) — position-invariant
  visit 23 = pass-1 core firings 6..17 are exec 6..17; pass-2 = 18..29; so v23 = pass-2, physical layer 11
  visit 41 = pass-3 spans exec 30..41; v41 = pass-3, physical layer 17 (last core layer)
  capture point: OUTPUT of the decoder layer at that visit (input-side of the
  next visit is output-side of this one — equivalent up to one residual step,
  matching the engine's visit-start tap which records b_cur at visit START;
  the eval treats these as the same quantity as in the SQ-10 tapdump protocol).
"""
import json, os, sys, time
import numpy as np
import torch

TAP_VISITS = (5, 23, 41)
CORE_START, CORE_END, NPRE = 6, 18, 6
NLOOP = CORE_END - CORE_START   # 12
NPASS = 3


def visit_of_call(call_idx):
    """execution-order call index -> (visit, pass_idx, phys_layer) for core layers.
    prelude: calls 0..5 = visits 0..5 (phys == visit).
    core: pass0 calls 6..17, pass1 18..29, pass2 30..41.
    coda: calls 42..47."""
    if call_idx < NPRE:
        return call_idx, 0, call_idx
    if call_idx < NPRE + NLOOP * NPASS:
        k = call_idx - NPRE
        p = k // NLOOP
        ll = k % NLOOP
        return NPRE + k, p, CORE_START + ll
    return call_idx, NPASS - 1, CORE_END + (call_idx - NPRE - NLOOP * NPASS)


class TapCapture:
    def __init__(self):
        self.counter = 0
        self.records = {}   # tap_index -> [n_pos, H] fp32 cpu rows appended per forward
        self.reset()

    def reset(self):
        self.counter = 0
        for i in range(4):
            self.records.setdefault(i, [])

    def hook_for(self, phys_layer):
        def hook(mod, args, out):
            idx = self.counter
            self.counter += 1
            visit, p, pl = visit_of_call(idx)
            # capture visits 5/23/41 by exec order; layer outputs serve as next-visit inputs
            capture_exec = {v - 1: ti for ti, v in enumerate(TAP_VISITS)}  # output of visit v-1 = input of v
            # except visit 5 input = output of layer 4 at exec 4 (prelude)
            if idx in capture_exec and pl == phys_layer:
                h = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(h):
                    self.records[capture_exec[idx]].append(
                        h.detach().to('cpu', torch.float32))
        return hook


def capture_forward(model, text_model, ids, device):
    """one no-cache forward over the full sequence; returns per-tap [T, H] tensors
    plus final-norm-output rows. NOTE: no-cache full-forward means every position is
    processed in one pass — teacher-forcing semantics, matching the offline eval."""
    layers = text_model.layers
    cap = TapCapture()
    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(cap.hook_for(i)))
    # final norm output hook (tap3): the model's last op
    norm_rows = []

    def norm_hook(mod, args, out):
        h = out if torch.is_tensor(out) else out[0]
        norm_rows.append(h.detach().to('cpu', torch.float32))

    handles.append(text_model.norm.register_forward_hook(norm_hook))
    x = torch.tensor([ids], device=device)
    cap.reset()
    t0 = time.time()
    with torch.no_grad():
        model(input_ids=x, use_cache=False)
    dt = time.time() - t0
    for h in handles:
        h.remove()
    taps = {}
    for ti in range(3):
        rows = cap.records.get(ti, [])
        if rows:
            taps[ti] = torch.cat(rows, dim=1)[0] if rows[0].dim() == 3 else torch.cat(rows, dim=0)
    if norm_rows:
        taps[3] = torch.cat(norm_rows, dim=1)[0] if norm_rows[0].dim() == 3 else torch.cat(norm_rows, dim=0)
    return taps, dt


def main():
    ckpt = os.environ.get('CKPT', '/kaggle/input/inkling2mini-raw-nvfp4')
    sys.path.insert(0, '/kaggle/working')
    from depthkv_common import load_native_inkling, log
    device = torch.device('cuda')
    ckpt_file = None
    for cand in ('model-00001-of-00001.safetensors', 'model.safetensors'):
        p = os.path.join(ckpt, cand)
        if os.path.exists(p):
            ckpt_file = p
            break
    assert ckpt_file, 'no safetensors in mount'
    model, missing, unexpected, eb = load_native_inkling(ckpt_file, ckpt, device)
    model.eval()
    text_model = model.model.text_model if hasattr(model.model, 'text_model') else model.model
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ckpt)
    prompts = [
        'Write a Python function that computes the fibonacci sequence.',
        'Explain the difference between a process and a thread, with examples.',
        'Solve step by step: a train travels 120 km in 1.5 hours, then 80 km in 0.5 hours. What is its average speed for the whole journey?',
    ]
    out_rows = []
    for pi, prompt in enumerate(prompts):
        ids = tok.encode(prompt, add_special_tokens=True)
        log(f'[capture] prompt {pi}: {len(ids)} tokens')
        taps, dt = capture_forward(model, text_model, ids, device)
        shapes = {k: list(v.shape) for k, v in taps.items()}
        log(f'[capture] forward {dt:.1f}s taps={shapes}')
        torch.save({'taps': taps, 'ids': ids, 'prompt': prompt}, f'/kaggle/working/capture_p{pi}.pt')
        # cheap feature-health stats (anti-vacuity: FEATURE-BROKEN gate)
        for k, v in taps.items():
            vf = v.float()
            out_rows.append({'prompt': pi, 'tap': k, 'rms': float(vf.pow(2).mean().sqrt()),
                             'mean': float(vf.mean()), 'shape': shapes[k]})
    json.dump(out_rows, open('/kaggle/working/capture_health.json', 'w'), indent=1)
    log('capture done — acceptance eval is a separate stage (eval_dflash2_accept.py)')
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
