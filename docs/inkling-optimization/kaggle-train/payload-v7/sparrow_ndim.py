"""Sparrow (spectral/Muon-family) optimizer, ndim-generalized.

Vendored from train_cyclesurv_cloud.py with one change: the 2-D-only
restriction is lifted — the Newton-Schulz iteration is already batched over
leading dims (dim=(-2,-1) norms, @ contraction), so 3-D/4-D bank parameters
([layer, head, in, out] etc.) orthogonalize per-slice. This matches how the
engram payload applies Sparrow to matrix params and AdamW to vectors, and
satisfies the standing muon-family optimizer rule for the loom arms.

1-D params and per-head/per-layer GAIN tensors (accidentally-2D scalars like
gate_inject[layer, head]) must NOT go through orthogonalization — route them
to AdamW by name in the caller.
"""
import torch


def zeropower_ns(G, steps=5):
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


class SparrowND(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=False,
                 ns_steps=5, weight_decay=0.0, s='muon'):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay, s=s,
                        kind='spectral')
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

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim < 2:
                    raise ValueError('SparrowND is for >=2-D params; use AdamW for vectors/gains')
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(g, alpha=1 - group['momentum'])
                eff = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                s = self._scale_s(p, group['s'])
                upd = zeropower_ns(eff, group['ns_steps']) * s
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(upd, alpha=-group['lr'])


def split_optimizers(named_params, lr):
    """muon-family routing: true matrices -> SparrowND, gains/vectors -> AdamW.

    Rule: 1-D params and any param whose name contains 'gate' are vectors;
    everything >=2-D else is a matrix. Matches the engram payload precedent
    plus the explicit gain exclusion the accidental-2D gate tensors need.
    v7 addition: 'pass_emb' routes to AdamW explicitly — embedding-class
    parameter with no matrix semantics, SparrowND orthogonalization does not
    apply (user standing order, design section 10.3). Name-based, not ndim.
    Returns list of optimizers (step both per iteration) — empty list if no params.
    """
    mats, vecs = [], []
    for n, p in named_params:
        if p.ndim >= 2 and 'gate' not in n and 'pass_emb' not in n:
            mats.append(p)
        else:
            vecs.append(p)
    opts = []
    if mats:
        opts.append(SparrowND([{'params': mats, 'kind': 'spectral'}], lr=lr))
    if vecs:
        opts.append(torch.optim.AdamW(vecs, lr=lr * 0.1, weight_decay=0.0))
    return opts
