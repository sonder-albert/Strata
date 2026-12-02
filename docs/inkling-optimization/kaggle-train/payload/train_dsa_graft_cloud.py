"""DSA index-projection graft — Phase-1 dense warmup (GLM-5 recipe) on cloud GPU.

Goal: graft a cheap low-rank "indexer" onto every SWA-1024 (sliding) layer of
Inkling-2-Mini so that a later sparse-attention pass can retrieve keys beyond
the 1024 ring. This payload trains ONLY the index projections — the sparse
top-k inference is a serving-side change (see docs/inkling-optimization/
arch-adaptation-design.md, mod 1).

Method (GLM-5/V3.2 dense-warmup distillation):
  backbone frozen in NF4 (T4x2/L4 fits). For each sliding attention module we
  attach one LowRankIndex {index_q, index_k : head_dim -> INDEX_DIM} that is
  SHARED across the layer's 3 loop passes (cross-pass index reuse — the
  GLM-5.4 Index-Reuse pattern: one sparse index serves every 4th layer and
  both loop passes; second pass reuses first-pass extraction, z.ai/blog/glm-5.4).
  We patch the module-level `eager_attention_forward` to obtain the real
  head-averaged attention map `attn_weights` [B,Lq,Lk] as the distill target,
  and train index_score[b,i,j] = mean_h( iq[b,h,i] . ik[b,h,j] )/sqrt(INDEX_DIM)
  to match it by KL(target || index). Because the SWA mask already zeroes
  out-of-window positions, Phase-1 teaches the indexer the LOCAL ranking; the
  retrieved-global extension reuses the same projections with a global index_k
  cache (engine side).

Why patch eager_attention_forward: transformers calls the SAME module-level
function for every attention; `module.is_sliding` / `module.layer_idx` select
the SWA layers, and it returns (attn_output, attn_weights) so the target is
free. Requires attn_implementation="eager" at load.

Output: dsa_index_graft.pt -> {layer_idx: {index_q, index_k}} state_dicts.
Optimizer: Muon on the index matrices (matches the family recipe).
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

from transformers.models.inkling2_loop import modeling_inkling2_loop as MOD

INDEX_DIM = 64          # low-rank index dim (cheap scoring vs head_dim=128)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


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
                g = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                og = self.zeropower_ns(g, group['ns_steps'])
                p.add_(og.to(p.dtype), alpha=-group['lr'] *
                       max(1.0, g.size(-2) / g.size(-1)) ** 0.5)
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])


class LowRankIndex(nn.Module):
    """Per-sliding-layer index projections on the existing q/k stream."""

    def __init__(self, head_dim, index_dim=INDEX_DIM):
        super().__init__()
        self.index_q = nn.Linear(head_dim, index_dim, bias=False)
        self.index_k = nn.Linear(head_dim, index_dim, bias=False)
        nn.init.normal_(self.index_q.weight, std=0.02)
        nn.init.normal_(self.index_k.weight, std=0.02)


class IndexDistiller:
    """Patch eager_attention_forward -> KL distill of index vs main attn map.

    Accumulates a graph-carrying loss term per forward call on sliding
    layers; `pop_loss()` returns the mean distill loss for the step.
    """

    def __init__(self, model, index_dim=INDEX_DIM):
        self.indices = {}            # layer_idx -> LowRankIndex
        self.loss_terms = []
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        inner = model.model if hasattr(model, 'model') else model
        text = (getattr(inner, 'language_model', None) or
                getattr(inner, 'text_model', None) or
                getattr(inner, 'llm', None) or inner)
        for layer in text.layers:
            attn = getattr(layer, 'self_attn', None)
            if attn is None or not getattr(attn, 'is_sliding', False):
                continue
            li = attn.layer_idx
            if li not in self.indices:
                idx = LowRankIndex(attn.head_dim, index_dim).to(self.device)
                idx.to(self.dtype)
                self.indices[li] = idx
        log(f"grafted index on {len(self.indices)} sliding layers: "
            f"{sorted(self.indices)}")
        self._orig = MOD.eager_attention_forward
        MOD.eager_attention_forward = self._patched

    def _patched(self, module, query, key, value, attention_mask, scaling,
                 dropout=0.0, position_bias=None, sinks=None, **kwargs):
        out, weights = self._orig(module, query, key, value, attention_mask,
                                  scaling, dropout=dropout,
                                  position_bias=position_bias, sinks=sinks,
                                  **kwargs)
        idx = self.indices.get(getattr(module, 'layer_idx', -1))
        if idx is not None and module.training:
            k_rep = MOD.repeat_kv(key, module.num_key_value_groups)  # [B,H,Lk,hd]
            iq = idx.index_q(query)      # [B,H,Lq,d]
            ik = idx.index_k(k_rep)      # [B,H,Lk,d]
            score = torch.einsum('bhid,bhjd->bij', iq, ik) \
                / (iq.size(-1) ** 0.5)   # head-mean [B,Lq,Lk]
            target = weights.mean(dim=1).detach().float()  # [B,Lq,Lk]
            tgt = target.clamp_min(1e-9)
            tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-9)
            log_idx = F.log_softmax(score.float(), dim=-1)
            kl = F.kl_div(log_idx, tgt, reduction='none').sum(-1)  # [B,Lq]
            valid = (target.sum(-1) > 0)                            # [B,Lq]
            if valid.any():
                self.loss_terms.append((kl * valid).sum() / valid.sum())
        return out, weights

    def pop_loss(self):
        if not self.loss_terms:
            return None
        L = torch.stack(self.loss_terms).mean()
        self.loss_terms = []
        return L

    def params(self):
        return [p for m in self.indices.values() for p in m.parameters()]

    def state_dict(self):
        return {li: m.state_dict() for li, m in self.indices.items()}

    def close(self):
        MOD.eager_attention_forward = self._orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True, help='jsonl of {"text": ...}')
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--index-dim', type=int, default=INDEX_DIM)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/dsa_index_graft.pt')
    args = ap.parse_args()

    # composite inkling2_loop -> ImageTextToText; text-only ckpt -> CausalLM.
    from transformers import (AutoModelForImageTextToText,
                              AutoModelForCausalLM, AutoTokenizer)
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    log(f'cuda cc{cc[0]}.{cc[1]} -> {compute_dtype}')

    t0 = time.time()

    def load(quant):
        kw = dict(device_map='auto', attn_implementation='eager')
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
        except Exception:
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)

    try:
        model = load(quant=True)
        log('backbone NF4 across GPUs')
    except Exception as e:
        log(f'NF4 failed ({e}); {compute_dtype} fallback')
        model = load(quant=False)
    for p in model.parameters():
        p.requires_grad_(False)

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    texts = [r.get('text', r.get('prompt', '')) for r in rows]
    texts = [t for t in texts if t]
    log(f'{len(texts)} texts')

    dist = IndexDistiller(model, index_dim=args.index_dim)
    # wave29/wave-dec: Sparrow drop-in replaces plain Muon for matrix params (zero cost,
    # Halpern-iteration convergence framing, arXiv 2611.31513); vectors fall back to AdamW
    _all = list(dist.params())
    mat = [p for p in _all if p.ndim >= 2]
    vec = [p for p in _all if p.ndim < 2]
    opt = Sparrow([{'params': mat, 'kind': 'spectral'}], lr=args.lr)
    opt_vec = torch.optim.AdamW(vec, lr=args.lr * 0.1) if vec else None
    model.train()

    rng = np.random.default_rng(0)
    for step in range(args.steps):
        batch = [texts[i] for i in rng.integers(0, len(texts), args.batchsize)]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True,
                  max_length=args.seq_len).to(model.device)
        with torch.enable_grad():
            model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                  use_cache=False)
            loss = dist.pop_loss()
        if loss is None:
            log('no distill loss collected (eager path not hit?)')
            break
        opt.zero_grad(set_to_none=True)
        if opt_vec is not None: opt_vec.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if opt_vec is not None: opt_vec.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            log(f'step {step} distill_kl {loss.item():.4f}')

    torch.save(dist.state_dict(), args.out)
    dist.close()
    log(f'saved {args.out} in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
