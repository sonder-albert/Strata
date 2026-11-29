"""Sparrow optimizer — reimplemented from the paper pseudocode (arXiv 2611.31513, App. C.1 eq. 49)
NOT copied from github.com/tmpethick/sparrow (no LICENSE in that repo). Paper is CC BY.

Per-matrix-kind LMO directions on the momentum buffer:
  spectral   (= plain Muon): attention W_Q/W_K/W_V/W_O, plain-MLP, SwiGLU W_o, everything else
  row        : attention/SSM gate matrices — pure row normalization (no spectral step)
  gate_value : SwiGLU W_g/W_v when tall (m > d): RowClip_r( Spectral_s( Row_r(G) ) )
Split ratio fixed by shape: r = s * min(1, sqrt(d/m)).
Embeddings, heads, gains, biases stay on AdamW (pass them to a separate optimizer).

Usage mirrors torch.optim.Optimizer; assign params into groups with an extra 'kind' key:
  Sparrow([
    {'params': swiglu_gv_matrices, 'kind': 'gate_value'},
    {'params': attn_gates, 'kind': 'row'},
    {'params': everything_else, 'kind': 'spectral'},
  ], lr=0.02, s='muon')
"""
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
