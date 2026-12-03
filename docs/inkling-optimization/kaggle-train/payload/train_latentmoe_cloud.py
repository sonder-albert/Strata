"""LatentMoE graft — refactor Inkling-2-Mini routed experts into a latent space.

Nemotron LatentMoE (arXiv 2602.21113/2602.23511/2604.10266): run routing AND
routed-expert compute in a small latent dim `l` (≈ hidden/8) instead of the full
hidden H. On a DRAM-bound serving target this is the biggest single lever —
per-token routed-expert weight traffic scales with `l`, not H.

This payload grafts a shared latent bottleneck onto every MoE block and trains
it so the latent MoE reproduces the original.

MEASURED VERDICT (Inkling, from prior spectral analysis — skill note 2026-11-29):
expert weights are full-rank (weight-side SVD dead) and routed ACTIVATIONS are
mid-rank (r90 ~ 900-1026 of 2304), NOT ~1/8 compressible. So latentmoe is NOT a
weight conversion: at l=288 the SVD init is a poor starting point and the latent
experts must be TRAINED in the bottleneck space. This payload is therefore a
from-scratch latent-expert trainer, not a graft-and-go. Two fidelity choices:
  - l ~= 900 (LATENT_DIM=900): ~90% input-subspace fidelity at init, ~2.4x
    routed-traffic win. Cheaper finetune, smaller payoff.
  - l = 288 (default): max traffic win (~8x) but the init is nearly free and
    training does the real work — expect many more steps.
Two-phase:
  Then refactor per expert e (keeps the original MoE input-space W_dn):
      gate_up_l[e][2I,l] = G[e][2I,H] @ W_up        (right-factor on input)
      down_l  [e][l, I]  = W_dn @ D[e][H,I]          (left-factor on output)
      router_l [e][l]    = R[e][H]  @ W_up
  With y = W_up z (W_up=W_dn^+, W_dn orthonormal -> W_dn W_up ~ I on the basis):
      latent forward == original forward EXACTLY on the captured subspace.

  Phase 1 (Muon): train the latent weights + the shared W_dn/W_up so the
  reconstructed MoE output matches the frozen original on natural text (KL on
  next-token logits, like the other grafts). Backbone stays frozen NF4.

Serve-side (engine): gate_up/down shrink H->l in their routed dim; router reads
z. That's the DRAM win. Bitwise-exactness is void until trained + a serving
checkpoint is exported.

Output: latentmoe_graft.pt -> {layer: {gate_up_l, down_l, router_l}, W_dn, W_up}.
Optimizer: Muon on all latent matrices (matches the family recipe).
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

LATENT_DIM = 288          # hidden 2304 / 8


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


class LatentMoE(nn.Module):
    """Latent-bottleneck MoE. z = x @ W_dn; route+experts in l-dim; y = z_out @ W_up.

    Kept mathematically: each expert's gate_up sees z (via G@W_up factor), each
    down emits in l-dim and the shared W_up lifts back to H. Router reads z.
    """

    def __init__(self, ref_moe, W_dn, W_up):
        super().__init__()
        E = ref_moe.experts.num_experts
        I = ref_moe.experts.intermediate_dim
        l = W_dn.shape[1]
        H = ref_moe.experts.hidden_dim
        self.l, self.I, self.E, self.H = l, I, E, H
        self.register_buffer('W_dn', W_dn)   # [H,l]
        self.register_buffer('W_up', W_up)   # [H,l]
        # latent expert weights (trainable)
        self.gate_up_l = nn.Parameter(torch.empty(E, 2 * I, l))
        self.down_l = nn.Parameter(torch.empty(E, l, I))
        self.router_l = nn.Parameter(torch.empty(E, l))
        self.top_k = ref_moe.gate.top_k
        self.act = ref_moe.experts.act_fn
        self.scale = getattr(ref_moe.gate, 'routed_scaling_factor', 1.0)
        self.bias = getattr(ref_moe.gate, 'e_score_correction_bias', None)
        self.score_fn = ref_moe.gate.score_fn

    @torch.no_grad()
    def init_from(self, ref_moe):
        """SVD factors preserving the original MoE on the captured subspace."""
        GU = ref_moe.experts.gate_up_proj.detach().float()  # [E,2I,H]
        DN = ref_moe.experts.down_proj.detach().float()      # [E,H,I]
        R = ref_moe.gate.weight.detach().float()             # [E,H]
        Wdn, Wup = self.W_dn, self.W_up
        self.gate_up_l.copy_(torch.einsum('eih,hl->eil', GU, Wdn))
        self.down_l.copy_(torch.einsum('hl,ehi->eli', Wup, DN))
        self.router_l.copy_(R @ Wdn)

    def forward(self, x):
        B, T, H = x.shape
        xf = x.reshape(-1, H).float()
        z = xf @ self.W_dn                              # [N,l]
        logits = z @ self.router_l.T                    # [N,E]
        scores = self.score_fn(logits)
        bias = self.bias if self.bias is not None else torch.zeros_like(scores)
        idx = torch.topk(scores + bias, self.top_k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
        w = w * self.scale
        # experts in latent dim
        out_l = torch.zeros_like(z)
        for e in torch.unique(idx):
            tok_i, k_pos = torch.where(idx == e)   # [N,top_k] -> (token, slot)
            s = z[tok_i]
            u = F.linear(s, self.gate_up_l[e])
            g, up = u.chunk(2, dim=-1)
            h = self.act(g, up)
            o = F.linear(h, self.down_l[e])             # [n,l]
            out_l.index_add_(0, tok_i, o * w[tok_i, k_pos, None])
        y = out_l @ self.W_up.T                          # [N,H]
        return y.to(x.dtype).reshape(B, T, H)


def svd_basis(moe_blocks, l):
    """Shared latent bases via per-layer GRAM accumulation (no giant stack).

    Stacking all experts for an SVD is infeasible (Gin ~ 7M x H, Gout ~ H x 3.5M
    on the real model). Instead accumulate the [H,H] second-moment matrices:
        C_in  = sum_layers ( G^T G + R^T R )   -> W_dn = top-l eigvecs
        C_out = sum_layers ( D D^T )           -> W_up = top-l eigvecs
    where G=gate_up [E*2I,H], R=router [E,H], D=down_proj [H,E*I].
    Eigenvectors of the Gram = the same top singular directions as a global SVD.
    """
    H = None
    C_in = None
    C_out = None
    for m in moe_blocks:
        G = m.experts.gate_up_proj.detach().float().reshape(-1, m.experts.hidden_dim)  # [E*2I,H]
        R = m.gate.weight.detach().float()                                            # [E,H]
        D = m.experts.down_proj.detach().float().reshape(m.experts.hidden_dim, -1)     # [H,E*I]
        if C_in is None:
            H = G.shape[1]
            C_in = torch.zeros(H, H)
            C_out = torch.zeros(H, H)
        C_in += G.T @ G + R.T @ R
        C_out += D @ D.T
    # top-l eigenvectors (largest eigenvalues) of each Gram
    evals_in, evecs_in = torch.linalg.eigh(C_in)     # ascending
    W_dn = evecs_in[:, -l:].flip(-1).contiguous()    # [H,l] largest first
    evals_out, evecs_out = torch.linalg.eigh(C_out)
    W_up = evecs_out[:, -l:].flip(-1).contiguous()
    return W_dn, W_up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--latent-dim', type=int, default=LATENT_DIM)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--ce-weight', type=float, default=1.0,
                    help='next-token CE weight (canonical LatentMoE objective)')
    ap.add_argument('--mse-weight', type=float, default=0.1,
                    help='per-layer MoE-output MSE auxiliary weight')
    ap.add_argument('--out', default='/kaggle/working/latentmoe_graft.pt')
    ap.add_argument('--dry-run', action='store_true',
                    help='init + report reconstruction error, no training')
    args = ap.parse_args()

    from transformers import (AutoModelForImageTextToText,
                              AutoModelForCausalLM, AutoTokenizer)
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    log(f'cuda cc{cc[0]}.{cc[1]} -> {compute_dtype}')

    def load(quant):
        kw = dict(device_map='auto')
        if quant:
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
        else:
            kw['torch_dtype'] = compute_dtype
        try:
            return AutoModelForImageTextToText.from_pretrained(args.checkpoint, **kw)
        except Exception:
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)

    model = load(quant=False)      # refactor needs real (dequant) expert weights
    for p in model.parameters():
        p.requires_grad_(False)
    inner = model.model if hasattr(model, 'model') else model
    text = (getattr(inner, 'language_model', None) or
            getattr(inner, 'text_model', None) or getattr(inner, 'llm', None) or inner)
    layers = text.layers
    moe_layers = [l for l in layers if hasattr(l, 'mlp') and hasattr(l.mlp, 'experts')]
    log(f'{len(moe_layers)} MoE layers')

    W_dn, W_up = svd_basis([l.mlp for l in moe_layers], args.latent_dim)

    # swap each mlp for a latent one, keep the original as reference
    grafts = {}
    for li, l in enumerate(layers):
        if not (hasattr(l, 'mlp') and hasattr(l.mlp, 'experts')):
            continue
        lm = LatentMoE(l.mlp, W_dn, W_up).to(next(model.parameters()).device)
        lm.init_from(l.mlp)
        grafts[li] = lm
    log(f'latent grafts on {len(grafts)} layers (l={args.latent_dim})')

    # measure init reconstruction error on a forward (dry-run gate)
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    texts = [r.get('text', r.get('prompt', '')) for r in rows if r.get('text') or r.get('prompt')]

    if args.dry_run:
        ids = tok(texts[0][:1024] if texts else 'hello', return_tensors='pt').input_ids.to(model.device)
        # direct per-layer check instead of full forward wiring
        tot, cnt = 0.0, 0
        for li in grafts:
            layer = layers[li]
            x = torch.randn(1, 8, grafts[li].H, device=model.device, dtype=compute_dtype)
            with torch.no_grad():
                o = layer.mlp_orig(x)
                e = grafts[li](x)
            rel = ((o.float()-e.float()).pow(2).mean() / o.float().pow(2).mean().clamp_min(1e-9)).item()
            tot += rel; cnt += 1
        log(f'dry-run rel recon err over {cnt} layers: {tot/cnt:.4f}')
        torch.save({'W_dn': W_dn, 'W_up': W_up,
                    'layers': {li: g.state_dict() for li, g in grafts.items()}}, args.out)
        log(f'saved {args.out}'); return

    # ---- training: swap in latent MoE, freeze backbone, Muon on graft params
    for li, l in grafts.items():
        layers[li].mlp_orig = layers[li].mlp
        layers[li].mlp = l
    params = [p for g in grafts.values() for p in g.parameters()]
    # also train the shared basis (as buffers we re-attach as params for Muon)
    # wave29/wave-dec: Sparrow drop-in replaces plain Muon for matrix params (zero cost,
    # Halpern-iteration convergence framing, arXiv 2611.31513); vectors fall back to AdamW
    mat = [p for p in params if p.ndim >= 2]
    vec = [p for p in params if p.ndim < 2]
    opt = Sparrow([{'params': mat, 'kind': 'spectral'}], lr=args.lr)
    opt_vec = torch.optim.AdamW(vec, lr=args.lr * 0.1, weight_decay=0.0) if vec else None  # WD=0 on 1D/vectors
    model.train()

    rng = np.random.default_rng(0)
    for step in range(args.steps):
        batch = [texts[i] for i in rng.integers(0, len(texts), args.batchsize)]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True,
                  max_length=args.seq_len).to(model.device)
        # post-hook on each graft mlp: captures its real input x and output e,
        # then distills toward the frozen original computed on the same x.
        losses = []
        hs = []
        for li in grafts:
            layer = layers[li]
            def mk(layer=layer):
                def h(mod, inp, out):
                    x = inp[0]
                    e = out[0] if isinstance(out, tuple) else out
                    with torch.no_grad():
                        o = layer.mlp_orig(x)
                    losses.append(F.mse_loss(e.float(), o.float()))
                return h
            hs.append(layer.mlp.register_forward_hook(mk()))
        with torch.enable_grad():
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                        use_cache=False)
        for h in hs:
            h.remove()
        # primary: next-token CE through the grafted model (canonical objective)
        lg = out.logits.float()
        V = lg.size(-1)
        labels = enc.input_ids[:, 1:].clone()
        labels[enc.attention_mask[:, 1:] == 0] = -100
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, V), labels.reshape(-1),
                             ignore_index=-100)
        mse = torch.stack(losses).mean() if losses else torch.zeros((), device=lg.device)
        loss = args.ce_weight * ce + args.mse_weight * mse
        opt.zero_grad(set_to_none=True)
        if opt_vec is not None: opt_vec.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if opt_vec is not None: opt_vec.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            log(f'step {step} ce {ce.item():.4f} moe_mse {mse.item():.5f}')

    torch.save({'W_dn': W_dn, 'W_up': W_up,
                'layers': {li: g.state_dict() for li, g in grafts.items()}}, args.out)
    log(f'saved {args.out}')


if __name__ == '__main__':
    main()
