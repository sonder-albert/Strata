"""Paddle port of the engram graft adapter (mirrors train_engram_cloud.py torch logic).

Trainable params (~7.1M): key_proj/value_proj [1536, 2304], norm_k/norm_q [2304],
conv_w [2304, 4], out_scale [1]. Zero-init discipline: value path and conv start at
exact zero so the graft is a strict identity at init (first gradient decides direction).
out_scale starts at 1 so the first useful direction enters at full magnitude.
All params fp32 (iluvatar AdamW constraint inherited as a safe default; forward casts).
"""
import math

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

D_HID = 2304
E_DIM = 1536


def rmsnorm_np(x, w, eps=1e-6):
    dt = x.dtype
    x = x.astype('float32')
    x = x * paddle.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return (x * w).astype(dt)


class EngramAdapter(nn.Layer):
    def __init__(self, d_hid=D_HID, e_dim=E_DIM):
        super().__init__()
        self.d_hid = d_hid
        self.e_dim = e_dim
        kinit = nn.initializer.Normal(0.0, 0.02)
        self.key_proj = paddle.create_parameter(
            [e_dim, d_hid], 'float32', default_initializer=kinit)
        self.value_proj = paddle.create_parameter(
            [e_dim, d_hid], 'float32', default_initializer=nn.initializer.Constant(0.0))
        self.norm_k = paddle.create_parameter(
            [d_hid], 'float32', default_initializer=nn.initializer.Constant(1.0))
        self.norm_q = paddle.create_parameter(
            [d_hid], 'float32', default_initializer=nn.initializer.Constant(1.0))
        self.conv_w = paddle.create_parameter(
            [d_hid, 4], 'float32', default_initializer=nn.initializer.Constant(0.0))
        self.out_scale = paddle.create_parameter(
            [1], 'float32', default_initializer=nn.initializer.Constant(1.0))

    def forward(self, h, embeds):
        """h: [B, T, 2304] hidden at insertion layer output; embeds: [B, T, 1536].
        Returns delta [B, T, 2304] added to h."""
        dt = h.dtype
        h32 = h.astype('float32')
        e32 = embeds.astype('float32')
        k = paddle.matmul(e32, self.key_proj)
        nk = rmsnorm_np(k, self.norm_k)
        nq = rmsnorm_np(h32, self.norm_q)
        gate = (nk * nq).sum(-1) / math.sqrt(self.d_hid)
        # signed-sqrt gate compression, same as torch version
        gate = paddle.sqrt(gate.abs() + 1e-6) * paddle.sign(gate)
        gate = F.sigmoid(gate)
        v = gate.unsqueeze(-1) * paddle.matmul(e32, self.value_proj)
        # depthwise shortconv k=4, causal: cv[t] = sum_i conv_w[:, i] * v[t-3+i]
        T = v.shape[1]
        vp = F.pad(v, [0, 0, 3, 0], mode='constant', value=0.0)
        cv = sum(vp[:, 3 - i:3 - i + T] * self.conv_w[:, i].reshape([1, 1, -1])
                 for i in range(4))
        return (self.out_scale * (v + cv)).astype(dt)


class SparrowPaddle(paddle.optimizer.Optimizer):
    """Sparrow optimizer (paddle port of the torch version in train_engram_cloud.py):
    Newton-Schulz orthogonalized momentum for 2-D matrix params, spectral scaling.
    Vector/scalar params must go to a separate AdamW (this class raises on ndim != 2).

    Paddle optimizer subclassing contract: implement _append_optimize_op or use the
    simpler imperative path — we implement step() manually over parameter_list and
    use it as a plain object (not through paddle's LR scheduler machinery).
    """

    def __init__(self, params, lr=3e-3, momentum=0.95, nesterov=False, ns_steps=5,
                 weight_decay=0.0, s='muon'):
        self.params_list = list(params)
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.s = s
        self._bufs = [paddle.zeros_like(p) for p in self.params_list]

    @staticmethod
    def _zeropower_ns(G, steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        dt = G.dtype
        X = G.astype('bfloat16') if paddle.device.get_device() != 'cpu' else G.astype('float32')
        transposed = X.shape[-2] > X.shape[-1]
        if transposed:
            X = X.transpose([0, 1]) if X.ndim == 2 else X.transpose(list(range(X.ndim - 2)) + [X.ndim - 1, X.ndim - 2])
        # spectral-normalize via frobenius (matrix p-norm on paddle hits SVD, absent on cpu-only builds)
        nrm = paddle.sqrt((X * X).sum(axis=(-2, -1), keepdim=True)) + 1e-7
        X = X / nrm
        for _ in range(steps):
            Xt = X.transpose([1, 0]) if X.ndim == 2 else X.transpose(list(range(X.ndim - 2)) + [X.ndim - 1, X.ndim - 2])
            A = paddle.matmul(X, Xt)
            B = b * A + c * paddle.matmul(A, A)
            X = a * X + paddle.matmul(B, X)
        if transposed:
            X = X.transpose([0, 1]) if X.ndim == 2 else X.transpose(list(range(X.ndim - 2)) + [X.ndim - 1, X.ndim - 2])
        return X.astype(dt)

    def _scale_s(self, p):
        m, d = p.shape[-2], p.shape[-1]
        s_cfg = self.s
        if isinstance(s_cfg, (int, float)):
            return float(s_cfg)
        if s_cfg == 'muon':
            return max(1.0, (m / d) ** 0.5)
        if s_cfg == 'mup':
            return (m / d) ** 0.5
        if s_cfg == 'rms':
            return float(max(m, d)) ** 0.5
        raise ValueError(f'unknown s preset {s_cfg}')

    def step(self):
        with paddle.no_grad():
            for p, buf in zip(self.params_list, self._bufs):
                if p.grad is None:
                    continue
                if len(p.shape) != 2:
                    raise ValueError('Sparrow is for 2-D matrix params only; use AdamW for the rest')
                g = p.grad.astype('float32')
                buf.multiply_(paddle.to_tensor(self.momentum, dtype='float32'))
                buf.add_(g * (1 - self.momentum))
                eff = g + buf * self.momentum if self.nesterov else buf
                upd = self._zeropower_ns(eff, self.ns_steps)
                scale = max(1.0, p.shape[-2] / p.shape[-1]) ** 0.5
                upd = upd * scale
                if self.weight_decay:
                    p.multiply_(paddle.to_tensor(1 - self.lr * self.weight_decay, dtype='float32'))
                p.add_(upd.astype('float32') * (-self.lr))

    def clear_grad(self):
        for p in self.params_list:
            p.clear_gradient()

    def state_dict(self):
        return {'bufs': [b.numpy() for b in self._bufs]}

    def load_state_dict(self, sd):
        for b, arr in zip(self._bufs, sd['bufs']):
            b.set_value(arr)
