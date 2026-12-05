"""Loop-gate + last-pass-KV adaptation training on cloud GPU (T4x2/L4).

Target: adapt the fixed-3-pass Inkling-2-Mini checkpoint so that
  (a) early loop passes tolerate attention over the FINAL pass's KV
      (Loop-Count-Schedules arXiv 2611.29704 discipline -> unlocks
      decode-time 1x KV and prefill pass-skip), and
  (b) per-token gated residual writes modulate pass>=1 layer deltas
      (UpLoop arXiv 2603.24024 / GLM-5.4 attention-residual damp gate (z.ai/blog/glm-5.4) style -
      h_out = h_in + g * (h_out - h_in), g ~ 1 at init).

Method: two-rollout steps on the HF inkling2_loop model.
  Rollout A (no_grad): run the model, capture K/V produced by the LAST
    pass at every loop layer (cache_layer_idx in {36..47} for the
    24-layer / 12-loop-layer / 3-pass config).
  Rollout B (grad): re-run the same batch; early-pass attention (cache
    ids {6..17} pass0, {24..35} pass1) receives the stored last-pass
    K/V (detached); last-pass ids {36..47} write/read normally.
    LoopGate adapters apply to layer outputs on passes >=1.
  Loss: next-token CE on rollout B logits (liger FLCE when available).

Backbone frozen (NF4 by default like the engram trainer). Only gates
train: per loop layer, Linear(2D->r)->Linear(r->D) sigmoid, zero-init
second weight + bias 3 so g~0.95 at start (near-identity).

Diagonal nuance: at decode the early pass will attend [last-KV history]
+ [fresh early KV at the current row]; training swaps ALL positions to
last-KV, so the diagonal source differs (early vs last). One row in C;
flagged for the engine-side integration check, not modeled here.
"""
import argparse
import json
import math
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
GATE_RANK = 64


def log(*a):
    print(*a, flush=True)


# --- cache-id maps for the 24L/12-loop/3-pass layout ---------------------
# pass0 loop layers write ids 6..17; pass p>=1 writes
# layer_idx + num_hidden_layers + (p-1)*num_loop_layers - loop_start
#   = (6+ll) + 24 + (p-1)*12 - 6 = 24 + ll + 12*(p-1)
NUM_LOOP = LOOP_END - LOOP_START
LAST_IDS = set(range(N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP,
                     N_LAYERS + (NUM_PASSES - 1) * NUM_LOOP))          # 36..47
EARLY_IDS = set(range(LOOP_START, LOOP_END)) | set(
    range(N_LAYERS, N_LAYERS + NUM_LOOP))                             # 6..17 + 24..35


class LoopGate(nn.Module):
    """Per-token gate on a loop layer's residual delta for passes >=1."""

    def __init__(self):
        super().__init__()
        self.norm_h = nn.Parameter(torch.ones(D_HID))
        self.norm_m = nn.Parameter(torch.ones(D_HID))
        self.down = nn.Linear(2 * D_HID, GATE_RANK, bias=True)
        self.up = nn.Linear(GATE_RANK, D_HID, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, 3.0)  # g ~ sigmoid(3) ~= 0.95 at init

    @staticmethod
    def rms(x, w, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def forward(self, h_in, msg):
        # msg: [B,T,4,D] message streams (q/k/v/mlp inputs). The gate pools
        # them into a single conditioning vector.
        if msg.dim() == 4:
            msg = msg.mean(dim=2)
        cat = torch.cat([self.rms(h_in, self.norm_h), self.rms(msg, self.norm_m)], dim=-1)
        return torch.sigmoid(self.up(torch.tanh(self.down(cat))))


class LoopGateBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.ModuleList(LoopGate() for _ in range(NUM_LOOP))


# ---- Sparrow optimizer (inline vendored from strata-fork tools/sparrow.py; paper CC BY,
# reimplementation, NOT copied from the unlicensed repo) — used for gate_value/spectral matrices
import torch


def _zeropower_ns(G, steps=5):
    """Newton-Schulz orthogonalization (same quintic as Muon reference implementations)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def _row_norm(X, r):
    """Rescale each row of X to norm r (rows already at zero stay zero)."""
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, X * (r / (n + 1e-12)), X)


def _row_clip(X, r):
    """Clip each row of X to norm <= r."""
    n = X.norm(dim=-1, keepdim=True)
    scale = torch.clamp(r / (n + 1e-12), max=1.0)
    return X * scale


class Sparrow(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=False, ns_steps=5,
                 weight_decay=0.0, s='muon'):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay, s=s, kind='spectral')
        super().__init__(params, defaults)

    def _scale_s(self, p, s_cfg):
        m, d = p.size(-2), p.size(-1)
        if isinstance(s_cfg, (int, float)):
            return float(s_cfg)
        if s_cfg == 'muon':
            return max(1.0, (m / d) ** 0.5)
        if s_cfg == 'mup':
            return (m / d) ** 0.5
        if s_cfg == 'rms':
            return float(max(m, d)) ** 0.5
        raise ValueError(f'unknown s preset {s_cfg}')

    def direction(self, G, kind, s, shape, ns_steps=5):
        m, d = shape
        r = s * min(1.0, (d / m) ** 0.5)
        if kind == 'row':
            return _row_norm(G, r)
        if kind == 'gate_value' and m > d:
            X = _row_norm(G, r)
            X = _zeropower_ns(X, ns_steps) * s
            return _row_clip(X, r)
        # spectral (default; also the degenerate gate_value when m <= d)
        return _zeropower_ns(G, ns_steps) * s

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError('Sparrow is for 2-D matrix params only; use AdamW for the rest')
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(g, alpha=1 - group['momentum'])
                eff = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                m, d = p.size(-2), p.size(-1)
                s = self._scale_s(p, group['s'])
                upd = self.direction(eff, group['kind'], s, (m, d), ns_steps=group['ns_steps'])
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(upd, alpha=-group['lr'])


def assign_kinds(named_matrix_params, attn_gate_names=(), swiglu_gv_names=()):
    """Convenience: split named 2-D params into sparrow groups by name matching.
    attn_gate_names / swiglu_gv_names: substrings identifying the special matrices."""
    groups = {'spectral': [], 'row': [], 'gate_value': []}
    for n, p in named_matrix_params:
        if any(k in n for k in attn_gate_names):
            groups['row'].append(p)
        elif any(k in n for k in swiglu_gv_names):
            groups['gate_value'].append(p)
        else:
            groups['spectral'].append(p)
    return [{'params': v, 'kind': k} for k, v in groups.items() if v]

class Muon(torch.optim.Optimizer):
    """Muon optimizer (momentum orthogonalized by Newton-Schulz iteration)."""

    def __init__(self, params, lr=3e-3, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @staticmethod
    def zeropower_ns(G, steps):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.to(torch.bfloat16)
        if G.size(-2) > G.size(-1):
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if G.size(-2) > G.size(-1):
            X = X.mT
        return X

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(g)
                if group['nesterov']:
                    g = g.add(buf, alpha=group['momentum'])
                else:
                    g = buf
                og = self.zeropower_ns(g, group['ns_steps'])
                p.add_(og.to(p.dtype), alpha=-group['lr'] *
                       max(1.0, g.size(-2) / g.size(-1)) ** 0.5)
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
        return loss


class KVRouter:
    """Intercepts cache writes to feed early passes the last pass's state.

    Wraps `update` (K/V) and `update_conv_state`/`update_recurrent_state`
    (hybrid conv + linear-attention state) for the duration of rollout B.
    `stored`: dict cache_layer_idx -> (k, v) plus `stored_state`: dict
    (layer_idx, state_idx) -> tensor, captured from rollout A (detached).
    Early ids return stored tensors WITHOUT writing; other ids pass through.
    """

    def __init__(self, cache, stored, stored_state=None):
        self.cache = cache
        self.stored = stored
        self.stored_state = stored_state or {}
        self.orig = None
        self.orig_conv = None
        self.orig_rec = None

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
    """Rollout A: no-grad forward collecting last-pass K/V (+ conv/rec
    state for hybrid layers) at every loop layer."""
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


class GateHooks:
    """Attach per-loop-layer residual gates on passes >=1.

    Loop decoder layers receive `messages` as their 3rd positional arg on
    passes >=1 (None on pass 0). Pre-hooks stash (h_in, msg); post-hooks
    replace h_out with h_in + g*(h_out - h_in).
    """

    def __init__(self, text_model, bank):
        self.handles = []
        self.bank = bank
        layers = text_model.layers
        for ll in range(NUM_LOOP):
            layer = layers[LOOP_START + ll]
            ctx = {}
            pre = layer.register_forward_pre_hook(self._pre(ctx))
            post = layer.register_forward_hook(self._post(ctx, ll))
            self.handles += [pre, post]

    @staticmethod
    def _pre(ctx):
        def h(module, args, kwargs=None):
            # signature: (hidden_states, block_states, messages=None, ...)
            ctx['h_in'] = args[0]
            ctx['msg'] = args[2] if len(args) > 2 else None
        return h

    def _post(self, ctx, ll):
        def h(module, args, output):
            msg = ctx.get('msg')
            if msg is None:
                return None  # pass 0: no gating
            istuple = isinstance(output, tuple)
            h_out = output[0] if istuple else output
            g = self.bank.gates[ll](ctx['h_in'], msg)
            h_out = ctx['h_in'] + g * (h_out - ctx['h_in'])
            return (h_out,) + output[1:] if istuple else h_out
        return h

    def close(self):
        for h_ in self.handles:
            h_.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/loopgate_adapter.pt')
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--kv-prob', type=float, default=1.0,
                    help='fraction of steps applying last-KV swap (curriculum hook)')
    ap.add_argument('--gate-only', action='store_true',
                    help='train gates WITHOUT the last-KV swap (ablation)')
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoConfig, DynamicCache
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
    bank = LoopGateBank().to(first_dev).float()
    mat = [p for p in bank.parameters() if p.ndim >= 2]
    vec = [p for p in bank.parameters() if p.ndim < 2]
    # wave29: Sparrow drop-in replaces plain Muon for matrix params (zero cost,
    # convergence proof via Halpern-iteration framing, arXiv 2611.31513)
    muon = Sparrow([{'params': mat, 'kind': 'spectral'}], lr=args.lr)
    adamw = torch.optim.AdamW(vec, lr=args.lr * 0.1, weight_decay=0.0)  # WD=0 on 1D/vectors — anti-overfit recipe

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

    hooks = GateHooks(text_model, bank)

    lm_w = None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        try:
            flce = LigerFusedLinearCrossEntropyLoss(softcap=30.0)
        except TypeError:
            flce = LigerFusedLinearCrossEntropyLoss()
            log('WARNING: liger lacks softcap')
        lm_w = model.get_output_embeddings().weight
        log('liger FLCE active')
    except Exception as e:
        flce = None
        log(f'no liger ({e}); naive CE')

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

        use_kv = (not args.gate_only) and (rng.random() < args.kv_prob)
        if use_kv:
            stored, stored_state = capture_last_kv(model, inp, first_dev)
            remap = {}
            for lid, kv in stored.items():
                ll = lid - (N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP)
                remap[LOOP_START + ll] = kv                      # pass0 id
                remap[N_LAYERS + ll] = kv                      # pass1 id
                remap[lid] = kv                                # last id: reuse stored too
            remap_state = {}
            for (lid, sidx), st in stored_state.items():
                ll = lid - (N_LAYERS + (NUM_PASSES - 2) * NUM_LOOP)
                remap_state[(LOOP_START + ll, sidx)] = st
                remap_state[(N_LAYERS + ll, sidx)] = st
                remap_state[(lid, sidx)] = st
        else:
            remap, remap_state = {}, {}

        cache = DynamicCache(config=model.config)
        with KVRouter(cache, remap, remap_state):
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)

        logits = out.logits.float()
        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]), gold.reshape(-1),
            ignore_index=int(inkt.eos_token_id or 0))

        loss.backward()
        muon.step(); muon.zero_grad()
        adamw.step(); adamw.zero_grad()
        tlosses.append(loss.item())
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            log(f'step {step}: loss {np.mean(recent):.4f} kv={"on" if use_kv else "off"}')

    hooks.close()
    torch.save({'gates': bank.state_dict(),
                'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                           'num_passes': NUM_PASSES, 'gate_rank': GATE_RANK}},
               args.out)
    log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')


if __name__ == '__main__':
    main()
