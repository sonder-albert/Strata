"""Per-pass controller-bias adaptation on cloud GPU (T4x2/L4).

Sibling of train_loopgate_cloud.py. Instead of external LoopGate modules,
this trains ADDITIVE per-pass biases on the checkpoint's OWN message-gate
logits (Inkling2LoopMessageGate.forget_gate_proj / .message_gate_proj):

    forget_gate  = tanh(forget_gate_proj(gh)  + bias_forget[k])
    message_gate = tanh(message_gate_proj(gh) + bias_msg[k])

with k = 0 for pass-1 messages, k = 1 for pass-2 (pass 0 has no messages
and is untouched). 48 gates (4 per loop layer x 12), 2 x 2304 params each
=> ~442k trainable, all vectors (AdamW). Fold cost at inference: one
broadcast add per gate on passes >=1 - effectively zero new ops.

Protocol identical to the loopgate trainer so the two runs A/B directly:
  Rollout A (no_grad): capture last-pass K/V (+ conv/rec state).
  Rollout B (grad):    early passes see the stored last-pass state
                       (KVRouter), CE on next-token gold.
Flags: --kv-prob / --gate-only behave the same (--gate-only = pure
pass-bias adapt without the KV swap).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_HID = 2304
LOOP_START = 6
LOOP_END = 18          # exclusive; 12 loop layers
NUM_PASSES = 3
N_LAYERS = 24
NUM_LOOP = LOOP_END - LOOP_START
N_MSG_PASSES = NUM_PASSES - 1     # biases only exist where messages do
GATE_KINDS = ('q', 'k', 'v', 'mlp')

LAST_IDS = set(range(N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP,
                     N_LAYERS + (NUM_PASSES - 1) * NUM_LOOP))          # 36..47


def log(*a):
    print(*a, flush=True)


class PassBiasBank(nn.Module):
    """bias[kind][layer][pass_slot][gate][D]; gate dim: 0=forget, 1=message."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(
            len(GATE_KINDS), NUM_LOOP, N_MSG_PASSES, 2, D_HID))


class GateBiasPatch:
    """Wrap each loop layer's four message gates with the per-pass bias.

    A layer's gates fire once per messaged pass; a per-gate counter
    mod N_MSG_PASSES gives the pass slot (0 for pass-1 msgs, 1 for
    pass-2). reset() is called once per training step to re-phase.
    """

    def __init__(self, text_model, bank):
        self.bank = bank
        self.wrapped = []
        layers = text_model.layers
        for ll in range(NUM_LOOP):
            layer = layers[LOOP_START + ll]
            for ki, kind in enumerate(GATE_KINDS):
                gate = getattr(layer, f'{kind}_message_gate')
                orig = gate.forward
                counter = {'k': 0}

                def make(orig=orig, counter=counter, ki=ki, ll=ll, bank=bank):
                    def fwd(hidden_states, message):
                        hs, msg = hidden_states.float(), message.float()
                        gh = torch.cat([orig.norm(hs), orig.norm(msg)], dim=-1)
                        gh = orig.down_proj(gh.to(orig.down_proj.weight.dtype)).float()
                        k = counter['k']
                        counter['k'] = (k + 1) % N_MSG_PASSES
                        b = bank.bias[ki, ll, k]
                        forget = torch.tanh(orig.forget_gate_proj(gh) + b[0])
                        msg_g = torch.tanh(orig.message_gate_proj(gh) + b[1])
                        return (1 - forget) * hs + msg_g * msg
                    return fwd

                gate.forward = make()
                self.wrapped.append((gate, orig, counter))

    def reset(self):
        for _, _, c in self.wrapped:
            c['k'] = 0

    def close(self):
        for gate, orig, _ in self.wrapped:
            gate.forward = orig


class KVRouter:
    """Identical to the loopgate trainer: early-pass cache reads return
    stored last-pass state (detached) without writing."""

    def __init__(self, cache, stored, stored_state=None):
        self.cache = cache
        self.stored = stored
        self.stored_state = stored_state or {}

    def __enter__(self):
        self.orig = self.cache.update
        self.orig_conv = getattr(self.cache, 'update_conv_state', None)
        self.orig_rec = getattr(self.cache, 'update_recurrent_state', None)

        def patched(k, v, layer_idx, kwargs=None):
            if layer_idx in self.stored:
                return self.stored[layer_idx]
            return self.orig(k, v, layer_idx, kwargs=kwargs)

        def patched_conv(conv_states, layer_idx, state_idx=0, **kwargs):
            if (layer_idx, state_idx) in self.stored_state:
                return self.stored_state[(layer_idx, state_idx)]
            return self.orig_conv(conv_states, layer_idx, state_idx=state_idx, **kwargs)

        def patched_rec(rec_states, layer_idx, state_idx=0, **kwargs):
            if (layer_idx, state_idx) in self.stored_state:
                return self.stored_state[(layer_idx, state_idx)]
            return self.orig_rec(rec_states, layer_idx, state_idx=state_idx, **kwargs)

        self.cache.update = patched
        if self.orig_conv is not None:
            self.cache.update_conv_state = patched_conv
        if self.orig_rec is not None:
            self.cache.update_recurrent_state = patched_rec
        return self

    def __exit__(self, *exc):
        self.cache.update = self.orig
        if self.orig_conv is not None:
            self.cache.update_conv_state = self.orig_conv
        if self.orig_rec is not None:
            self.cache.update_recurrent_state = self.orig_rec


def capture_last_kv(model, ids, device):
    """Rollout A: no-grad forward collecting last-pass K/V + conv/rec state."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    stored = {}
    stored_state = {}
    orig = cache.update
    orig_conv = getattr(cache, 'update_conv_state', None)
    orig_rec = getattr(cache, 'update_recurrent_state', None)

    def patched(k, v, layer_idx, kwargs=None):
        out = orig(k, v, layer_idx, kwargs=kwargs)
        if layer_idx in LAST_IDS:
            stored[layer_idx] = (out[0].detach(), out[1].detach())
        return out

    def patched_conv(cs, layer_idx, state_idx=0, **kwargs):
        out = orig_conv(cs, layer_idx, state_idx=state_idx, **kwargs)
        if layer_idx in LAST_IDS:
            stored_state[(layer_idx, state_idx)] = out.detach()
        return out

    def patched_rec(rs, layer_idx, state_idx=0, **kwargs):
        out = orig_rec(rs, layer_idx, state_idx=state_idx, **kwargs)
        if layer_idx in LAST_IDS:
            stored_state[(layer_idx, state_idx)] = out.detach()
        return out

    cache.update = patched
    if orig_conv is not None:
        cache.update_conv_state = patched_conv
    if orig_rec is not None:
        cache.update_recurrent_state = patched_rec
    try:
        with torch.no_grad():
            model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        cache.update = orig
        if orig_conv is not None:
            cache.update_conv_state = orig_conv
        if orig_rec is not None:
            cache.update_recurrent_state = orig_rec
    return stored, stored_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/ctrlgate_adapter.pt')
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--kv-prob', type=float, default=0.5,
                    help='fraction of steps applying last-KV swap (curriculum hook)')
    ap.add_argument('--gate-only', action='store_true',
                    help='train pass-bias WITHOUT the last-KV swap (ablation)')
    ap.add_argument('--p1-weight', type=float, default=0.25,
                    help='weight of the pass-1 CE term in the total loss '
                         '(MoLT loop-forcing prior, arXiv 2611.34923 Table 3: '
                         'shallow-pass supervision trades against deep-pass quality '
                         'but the lever is tunable; 1:4 early:late ≈ 0.25 for the '
                         'first of two messaged passes. Set 0 to ablate.)')
    ap.add_argument('--grad-witness', action='store_true',
                    help='first-step autograd probe: print bank.grad after total-loss '
                         'backward and after isolated pass-1 CE backward. Prevents '
                         'vacuous loop-forcing scans when the shallow CE has no path '
                         'to the trainable surface.')
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, DynamicCache
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    log(f'cuda cc{cc[0]}.{cc[1]} -> {compute_dtype}')
    # composite inkling2_loop -> ImageTextToText; text-only ckpt -> CausalLM.
    from transformers import AutoModelForImageTextToText  # noqa

    def _load(quant):
        kw = dict(device_map='auto')
        if quant:
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
        else:
            kw['torch_dtype'] = compute_dtype
        try:
            return AutoModelForImageTextToText.from_pretrained(
                args.checkpoint, **kw)
        except ValueError as e:
            # nvfp4-vs-bnb merge conflict (class mismatch): ckpt declares native nvfp4
            # (post modelopt->nvfp4 rewrite); retry with no explicit quantization_config.
            if 'same quantization config class' in str(e) or 'NVFP4' in str(e):
                kw2 = dict(device_map='auto', torch_dtype=compute_dtype)
                try:
                    return AutoModelForImageTextToText.from_pretrained(args.checkpoint, **kw2)
                except Exception:
                    return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw2)
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)
        except Exception:
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)


    t0 = time.time()
    if args.quant4:
        try:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
            model = _load(quant=True)
            log('backbone NF4 across GPUs')
        except Exception as e:
            log(f'NF4 failed ({e}); {compute_dtype} single GPU')
            model = _load(quant=False)
    else:
        model = _load(quant=False)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded in {time.time()-t0:.0f}s')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    cfg = text_model.config
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    assert cfg.loop_num_passes == NUM_PASSES

    first_dev = next(model.parameters()).device
    bank = PassBiasBank().to(first_dev).float()
    # All-vectors -> AdamW only (Muon has nothing to orthogonalize).
    # WD=0 on all-1D/vector adapts — hillclimb iter-039 blood lesson: tiny-scalar
    # SFT drifts catastrophically at high pass depth; GLM-5.4/hillclimb anti-overfit
    # recipe fixes WD=0 for every 1D vector, norm, and AttnRes term. AdamW default
    # (0.01) would silently pull biases toward zero and mask the signal.
    adamw = torch.optim.AdamW(bank.parameters(), lr=args.lr, weight_decay=0.0)

    # ---- pass-1 supervision tap (MoLT loop-forcing prior) ----
    # The first loop pass ends at physical layer LOOP_END-1 (index 17); later
    # passes restart from pre-loop states. A forward hook on that layer
    # captures its output hidden — the genuine end-of-pass-1 residual stream.
    # CE is computed through the model's own final norm + lm_head, so the
    # shallow pass is supervised toward next-token prediction. Gradients reach
    # the bank only through the gate outputs, which is exactly the lever we
    # are adapting. Detach is deliberately NOT applied: MoLT's ablation shows
    # both variants work, and the through-gradient is the informative one for
    # a gate-only adapt.
    p1_capture = {}
    if args.p1_weight > 0:
        def _p1_hook(module, args_in, output):
            # the same physical layer object is re-invoked on every pass;
            # only the FIRST firing per step is the end of pass-1 — the rest
            # are pass-2/3 revisits. capture is cleared at step start.
            if 'hidden' in p1_capture:
                return
            hs = output[0] if isinstance(output, tuple) else output
            p1_capture['hidden'] = hs
        layers[LOOP_END - 1].register_forward_hook(_p1_hook)
    lm_head = getattr(model, 'lm_head', None)
    if lm_head is None and hasattr(model, 'model'):
        lm_head = getattr(model.model, 'lm_head', None)
    final_norm = getattr(text_model, 'norm', None)
    if args.p1_weight > 0:
        assert lm_head is not None and final_norm is not None, \
            'p1 supervision needs lm_head + final norm on the text model'

    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    log(f'{len(texts)} texts')

    from transformers import AutoTokenizer
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    samples = []
    for t in texts:
        ids = inkt(t, add_special_tokens=False)['input_ids'][:args.seq_len + 1]
        if len(ids) > 33:
            samples.append(ids)
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples')

    patch = GateBiasPatch(text_model, bank)

    rng = np.random.default_rng(0)
    tlosses = []
    log('training...')
    for step in range(args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i]) for i in bi)
        ids = torch.full((args.batchsize, maxlen),
                         int(inkt.eos_token_id or 0), dtype=torch.long)
        for j, i in enumerate(bi):
            ids[j, :len(samples[i])] = torch.tensor(samples[i])
        ids = ids.to(first_dev)
        inp, gold = ids[:, :-1], ids[:, 1:]

        patch.reset()
        p1_capture.clear()
        use_kv = (not args.gate_only) and (rng.random() < args.kv_prob)
        if use_kv:
            stored, stored_state = capture_last_kv(model, inp, first_dev)
            remap = {}
            for lid, kv in stored.items():
                ll = lid - (N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP)
                remap[LOOP_START + ll] = kv
                remap[N_LAYERS + ll] = kv
                remap[lid] = kv
            remap_state = {}
            for (lid, sidx), st in stored_state.items():
                ll = lid - (N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP)
                remap_state[(LOOP_START + ll, sidx)] = st
                remap_state[(N_LAYERS + ll, sidx)] = st
                remap_state[(lid, sidx)] = st
        else:
            remap, remap_state = {}, {}

        cache = DynamicCache(config=model.config)
        # clear AFTER rollout-A capture (capture_last_kv fires the hooked layer
        # in no-grad); the first firing inside THIS grad forward is pass-1.
        p1_capture.clear()
        with KVRouter(cache, remap, remap_state):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)

        logits = out.logits.float()
        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]), gold.reshape(-1),
            ignore_index=int(inkt.eos_token_id or 0))
        final_ce = float(loss.detach().item())
        p1_ce = None
        ce1_tensor = None
        if args.p1_weight > 0 and 'hidden' in p1_capture:
            h1 = final_norm(p1_capture['hidden'].float())
            lg1 = lm_head(h1).float()
            ce1 = F.cross_entropy(
                lg1.view(-1, lg1.shape[-1]), gold.reshape(-1),
                ignore_index=int(inkt.eos_token_id or 0))
            p1_ce = float(ce1.detach().item())
            ce1_tensor = ce1
            loss = (1.0 - args.p1_weight) * loss + args.p1_weight * ce1
            p1_capture.clear()

        if args.grad_witness and step == 0:
            # Diagnostic-only first step: do not apply an optimizer update. The
            # point is to measure reachability, not to train on a contaminated
            # gradient. First backward retains the graph so the isolated p1 CE
            # backward can traverse the same activations.
            loss.backward(retain_graph=True)
            g_total = None if bank.bias.grad is None else float(bank.bias.grad.detach().abs().max().item())
            if ce1_tensor is not None:
                adamw.zero_grad()
                ce1_tensor.backward()
                g_p1 = None if bank.bias.grad is None else float(bank.bias.grad.detach().abs().max().item())
            else:
                g_p1 = None
            log(f'GRADWITNESS step0 bank.grad.total={g_total} bank.grad.p1only={g_p1} (optimizer step skipped)')
            adamw.zero_grad()
        else:
            loss.backward()
            adamw.step(); adamw.zero_grad()
        tlosses.append(loss.item())
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            bmax = bank.bias.abs().max().item()
            ce_bits = f' final_ce {final_ce:.4f}'
            if p1_ce is not None:
                ce_bits += f' p1_ce {p1_ce:.4f}'
            log(f'step {step}: loss {np.mean(recent):.4f}{ce_bits} '
                f'|bias|max {bmax:.4f} kv={"on" if use_kv else "off"}')

    patch.close()
    torch.save({'pass_bias': bank.state_dict(),
                'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                           'num_passes': NUM_PASSES, 'gate_kinds': GATE_KINDS,
                           'd_hid': D_HID}},
               args.out)
    log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')


if __name__ == '__main__':
    main()
