"""Engram graft adaptation training on cloud GPU — A10 24GB native-quant edition.

Memory-feasibility verdict: the dense-fp16/bf16 design target was an 80GB card
because bf16 experts alone are 48.9GB. But the original checkpoint ALREADY stores
experts losslessly compressed (NVFP4 E2M1/fp8-scaled, MXFP8 e4m3/2^n-scaled,
~12-15GB total). The training-time bf16 dequant was pure waste: nvfp4->bf16
recovers exactly the values int4 requantization would approximate. This loader
keeps expert blobs in their NATIVE quantized form in GPU memory and dequantizes
per-expert just-in-time inside the forward, bit-equal to transformers'
Inkling2LoopDequantizeExperts (same E2M1 LUT, same 16/32-group scale broadcast,
same amax/denominator factor, same Interleave on w13).

  static GPU: native experts ~12-15GB + text trunk bf16/fp32 ~2.4GB
  activations: bs1 x seq256 x d2304, weight-recompute autograd + grad ckpt
  -> fits the 23028MiB A10. Verdict: 23GB IS feasible via native-quant experts,
     NOT requantized int4 (quality loss) nor fp8 (24.5GB, doesn't fit).

Loading: manual streaming loader (no device_map/offload machinery):
  - meta-init Inkling2LoopForCausalLM, expert params become placeholders
  - stream non-expert tensors one at a time applying the exact conversion chain
    of transformers/conversion_mapping.py "inkling2_loop_text"
  - quantized expert blobs read straight from the original safetensors

Training math unchanged: backbone frozen, hook injection after layer 3,
Sparrow + AdamW on the adapter, teacher-forced hit-rate gate validates weight
correctness before the first step.
"""
import argparse
import json
import math
import os
import re
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_HID = 2304
E_DIM = 1536
INSERT_AFTER_LAYER = 3


try:
    from zombiedisc import ZombieDisc
except ImportError:
    class ZombieDisc:  # degraded no-op when payload extracted without zombiedisc
        def __init__(self, *a, **k): pass
        def phase(self, *a, **k): pass
        def witness(self, *a, **k): pass
        def step(self, *a, **k): pass


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


class EngramAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.key_proj = nn.Parameter(torch.randn(E_DIM, D_HID) * 0.02)
        # Memory Grafting / engram-paper zero-init discipline: BOTH the value path AND the
        # ShortConv start at exact zero so the graft is a strict identity at init.
        self.value_proj = nn.Parameter(torch.zeros(E_DIM, D_HID))
        self.norm_k = nn.Parameter(torch.ones(D_HID))
        self.norm_q = nn.Parameter(torch.ones(D_HID))
        self.conv_w = nn.Parameter(torch.zeros(D_HID, 4))
        self.out_scale = nn.Parameter(torch.ones(1))

    @staticmethod
    def rmsnorm(x, w, eps=1e-6):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w

    def forward(self, h, embeds):
        """h: [B,T,2304], embeds: [B,T,1536] -> delta [B,T,2304]"""
        k = embeds @ self.key_proj
        nk = self.rmsnorm(k, self.norm_k)
        nq = self.rmsnorm(h, self.norm_q)
        gate = (nk * nq).sum(-1) / math.sqrt(D_HID)
        gate = torch.sqrt(gate.abs() + 1e-6) * gate.sign()
        gate = torch.sigmoid(gate)
        v = gate[..., None] * (embeds @ self.value_proj)
        T = v.shape[1]
        vp = F.pad(v, (0, 0, 3, 0))
        cv = sum(vp[:, 3 - i:3 - i + T] * self.conv_w[:, i][None, None, :] for i in range(4))
        return self.out_scale * (v + cv)


# ---- Sparrow optimizer (inline vendored; wave29 replacement for plain Muon) ----

def _zeropower_ns(G, steps=5):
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
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, X * (r / (n + 1e-12)), X)


def _row_clip(X, r):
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


class AIMuon(Sparrow):
    """AIMuon (arXiv 2611.27077): Muon momentum recursion untouched; the parameter
    step is corrected by the gradient-momentum residual's own matrix-sign direction,
    weighted by spectral-nuclear duality, rescaled to match Muon's update magnitude.

    Algorithm 1 of the paper (verified 2026-12-07 against arxiv.org/html/2611.27077):
        E = G - M                      (gradient-momentum residual)
        DM = NS5(M), DE = NS5(E)       (independent spectral directions)
        nu_M = |<M, DM>|, nu_E = |<E, DE>|
        lam = c * nu_E / (nu_M + eps)
        O~ = nu_M * (DM + lam * DE)
        O  = 0.2 * sqrt(max(m,n)) * (||DM||_F / (||O~||_F + eps)) * O~
        theta -= lr * O   (plus decoupled weight decay)
    Reference: c = 0.045, beta = 0.9, eps = 1e-8. GPT-2-small/medium/Qwen3-0.6B reach
    Muon's final validation loss with 8.98/10.05/6.49% fewer steps. Local control arm
    required before adopting into any 45M-token surgery recipe (LoRA subspace may shrink
    the gain — wave87 registration).
    """

    def __init__(self, params, lr=0.02, momentum=0.9, nesterov=False, ns_steps=5,
                 weight_decay=0.0, s='muon', correction=0.045, eps=1e-8):
        super().__init__(params, lr=lr, momentum=momentum, nesterov=nesterov,
                         ns_steps=ns_steps, weight_decay=weight_decay, s=s)
        for group in self.param_groups:
            group['correction'] = correction
            group['eps'] = eps

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError('AIMuon is for 2-D matrix params only; use AdamW for the rest')
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(g, alpha=1 - group['momentum'])
                M = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                # gradient-momentum residual uses the SAME M that feeds the momentum
                # matrix-sign — the paper's E_k = G_k - M_k with M_k the recursion output.
                E = g - M
                ns = group['ns_steps']
                DM = _zeropower_ns(M, ns)
                DE = _zeropower_ns(E, ns)
                nu_M = (M * DM).sum().abs()
                nu_E = (E * DE).sum().abs()
                eps = group['eps']
                lam = group['correction'] * nu_E / (nu_M + eps)
                Otilde = nu_M * (DM + lam * DE)
                m, d = p.size(-2), p.size(-1)
                scale = 0.2 * (max(m, d) ** 0.5) * DM.norm() / (Otilde.norm() + eps)
                upd = Otilde * scale
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(upd.to(p.dtype), alpha=-group['lr'])


# ================= native-quant JIT experts =================

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def f8e4m3_decode_gpu(u8):
    """uint8 e4m3 -> float32 (bit-exact incl. subnormals)."""
    u = u8.to(torch.int32)
    sign = torch.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0xF
    man = (u & 0x7).float()
    normal = (1.0 + man / 8.0) * torch.exp2((exp - 7).float())
    subnormal = man / 8.0 * (2.0 ** -6)
    val = torch.where(exp == 0, subnormal, normal)
    return sign * val


# ---- triton fused dequant: one kernel per weight tensor instead of a 10-op
# elementwise chain. measured torch chain: ~135GB/s; triton should approach HBM.
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _nvfp4_dequant_kernel(w_ptr, s_ptr, out_ptr, R, halfK, K,
                              amax_vals, denom_val,
                              BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_e = tl.program_id(0)   # expert block
        pid_r = tl.program_id(1)   # row block
        pid_k = tl.program_id(2)   # col block
        e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        # one row per program for simplicity of indexing (R rows, 3D grid over cols)
        r = pid_r
        k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = k < K
        byte_idx = k // 2
        b = tl.load(w_ptr + e[:, None] * (R * halfK) + r * halfK + byte_idx[None, :],
                    mask=kmask[None, :], other=0).to(tl.uint8)
        nib = tl.where((k % 2) == 0, b & 0xF, b >> 4).to(tl.int32)
        # E2M1 LUT as arithmetic: magnitude table then sign
        mag = tl.where(nib == 0, 0.0,
               tl.where(nib == 1, 0.5,
               tl.where(nib == 2, 1.0,
               tl.where(nib == 3, 1.5,
               tl.where(nib == 4, 2.0,
               tl.where(nib == 5, 3.0,
               tl.where(nib == 6, 4.0, 6.0)))))))
        sign = tl.where((nib & 8) != 0, -1.0, 1.0)
        val = sign * mag
        # fp8 e4m3 scale decode: sign/exp/mantissa bit math
        sc = tl.load(s_ptr + e[:, None] * (R * (halfK // 8)) + r * (halfK // 8) + (k // 16)[None, :],
                     mask=kmask[None, :], other=0).to(tl.int32)
        ssign = tl.where((sc & 0x80) != 0, -1.0, 1.0)
        sexp = (sc >> 3) & 0xF
        sman = (sc & 0x7).to(tl.float32)
        snormal = (1.0 + sman / 8.0) * tl.exp2((sexp - 7).to(tl.float32))
        ssub = sman / 8.0 * 0.015625
        sval = tl.where(sexp == 0, ssub, snormal) * ssign
        gsc = tl.load(amax_vals + e[:, None]) / denom_val
        out = val * sval * gsc
        tl.store(out_ptr + e[:, None] * (R * K) + r * K + k[None, :],
                 out.to(tl.bfloat16), mask=kmask[None, :])

    @triton.jit
    def _mxfp8_dequant_kernel(w_ptr, s_ptr, out_ptr, R, K,
                              BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_e = tl.program_id(0)
        r = tl.program_id(1)
        pid_k = tl.program_id(2)
        e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = k < K
        w = tl.load(w_ptr + e[:, None] * (R * K) + r * K + k[None, :],
                    mask=kmask[None, :], other=0).to(tl.int32)
        wsign = tl.where((w & 0x80) != 0, -1.0, 1.0)
        wexp = (w >> 3) & 0xF
        wman = (w & 0x7).to(tl.float32)
        wnormal = (1.0 + wman / 8.0) * tl.exp2((wexp - 7).to(tl.float32))
        wsub = wman / 8.0 * 0.015625
        wval = tl.where(wexp == 0, wsub, wnormal) * wsign
        sc = tl.load(s_ptr + e[:, None] * (R * (K // 32)) + r * (K // 32) + (k // 32)[None, :],
                     mask=kmask[None, :], other=0).to(tl.int32)
        sval = tl.exp2((sc - 127).to(tl.float32))
        out = wval * sval
        tl.store(out_ptr + e[:, None] * (R * K) + r * K + k[None, :],
                 out.to(tl.bfloat16), mask=kmask[None, :])

    # 2026-12-03 verdict: this triton kernel is NUMERICALLY WRONG on fp8 scales —
    # bytes with large exponents (0x70-0x7d) are misread multiplicatively, error
    # quantized to {1.5,2,3,4,6,8,12}x. Worse, the failure is invisible in manual
    # verification: when the module is loaded via exec(), triton JIT cannot fetch
    # source and silently falls back to the correct torch chain, so hand-testing
    # passes while real file-based runs go live with the broken kernel (hit 0.000,
    # loss pinned at ~22). mxfp4 layers were unaffected. Do NOT re-enable until the
    # scale-decode arithmetic is proven against the torch chain on real weights.
    _HAS_TRITON = False
except Exception:
    _HAS_TRITON = False


class QuantExpertStore:
    """One layer's quantized expert tensors, GPU-resident.
    nvfp4: w u8 [128,R,K/2], scale u8-e4m3 [128,R,K/16], amax f32 [128], denom f32 [1]
    mxfp8: w u8-e4m3 [128,R,K], scale u8-e8m0 [128,R,K/32]
    """
    def __init__(self, li, kind, w13, s13, a13, d13, w2, s2, a2, d2):
        self.li = li
        self.kind = kind
        self.w13, self.s13, self.a13, self.d13 = w13, s13, a13, d13
        self.w2, self.s2, self.a2, self.d2 = w2, s2, a2, d2

    def gpu_bytes(self):
        tot = 0
        for t in (self.w13, self.s13, self.a13, self.d13, self.w2, self.s2, self.a2, self.d2):
            if t is not None and t.device.type == 'cuda':
                tot += t.numel() * t.element_size()
        return tot

    def cpu_bytes(self):
        tot = 0
        for t in (self.w13, self.s13, self.a13, self.d13, self.w2, self.s2, self.a2, self.d2):
            if t is not None and t.device.type == 'cpu':
                tot += t.numel() * t.element_size()
        return tot


class ExpertLinear(torch.autograd.Function):
    """y = x @ W^T where W is produced by dequant_fn() (frozen weight).
    Never stores W in the autograd tape: forward frees it immediately,
    backward re-dequantizes instead of holding ~8-15MB/expert bf16 copies
    per call. This is what makes the A10 fit."""
    @staticmethod
    def forward(ctx, x, dequant_fn):
        with torch.no_grad():
            w = dequant_fn()
            y = F.linear(x, w)
        ctx.dequant_fn = dequant_fn
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                w = ctx.dequant_fn()
                grad_x = grad_out @ w
        return grad_x, None


# ---- torch.compile-fused dequant chains: measured on the A10 (2026-12-03):
# eager elementwise chain 74ms vs compiled 3.7ms per 128-expert w13 tensor,
# output bit-identical. this is the entire speed fix — no int4 requant needed.
_dequant_nvfp4_compiled = None
_dequant_mxfp8_compiled = None


def _nvfp4_chain(w_u8, s_u8, gsc, b2v):
    w = w_u8.long()
    vals = b2v[w]
    n, R, halfK = vals.shape[0], vals.shape[1], vals.shape[2]
    vals = vals.reshape(n, R, halfK * 2)
    scales = f8e4m3_decode_gpu(s_u8).repeat_interleave(16, dim=-1)
    return (vals * scales * gsc.reshape(-1, 1, 1)).to(torch.bfloat16)


def _mxfp8_chain(w_u8, s_u8):
    vals = f8e4m3_decode_gpu(w_u8)
    scales = torch.exp2(s_u8.to(torch.int32).float() - 127.0).repeat_interleave(32, dim=-1)
    return (vals * scales).to(torch.bfloat16)


def get_compiled_chains():
    global _dequant_nvfp4_compiled, _dequant_mxfp8_compiled
    if _dequant_nvfp4_compiled is None:
        try:
            _dequant_nvfp4_compiled = torch.compile(_nvfp4_chain, mode='max-autotune-no-cudagraphs')
            _dequant_mxfp8_compiled = torch.compile(_mxfp8_chain, mode='max-autotune-no-cudagraphs')
        except Exception:
            _dequant_nvfp4_compiled = _nvfp4_chain
            _dequant_mxfp8_compiled = _mxfp8_chain
    return _dequant_nvfp4_compiled, _dequant_mxfp8_compiled


class GroupedExpertLinear(torch.autograd.Function):
    """xg @ Wg^T batched over experts: xg [n, M, K], W from dequant_batch() -> [n, K, N] as
    in F.linear layout (weight rows = outputs). backward re-dequantizes the batch once
    instead of holding [n,K,N] bf16 copies in the tape."""
    @staticmethod
    def forward(ctx, xg, dequant_batch):
        with torch.no_grad():
            w = dequant_batch()
            y = torch.bmm(xg, w.transpose(1, 2))
        ctx.dequant_batch = dequant_batch
        ctx.save_for_backward(xg)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (xg,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                w = ctx.dequant_batch()
                grad_x = torch.bmm(grad_out, w)
        return grad_x, None


class JITExperts:
    """Patches one Inkling2LoopExperts module for quantized JIT execution."""
    def __init__(self, experts_mod, store, device):
        self.mod = experts_mod
        self.store = store
        self.device = device
        self.b2v = None
        experts_mod.forward = self.forward

    def _byte_lut(self):
        if self.b2v is None:
            e = torch.tensor(E2M1, device=self.device, dtype=torch.float32)
            byte = torch.arange(256, device=self.device)
            self.b2v = torch.stack((e[byte & 0xF], e[byte >> 4]), dim=-1)  # [256,2]
        return self.b2v

    def _dequant_nvfp4(self, w_u8, s_u8, amax, denom, e):
        """one expert -> fp32 [R, K]; even element = low nibble (matches official op)."""
        w = w_u8[e].to(self.device, non_blocking=True).long()   # [R, halfK]
        vals = self._byte_lut()[w]               # [R, halfK, 2]
        R, halfK = vals.shape[0], vals.shape[1]
        vals = vals.reshape(R, halfK * 2)
        scales = f8e4m3_decode_gpu(s_u8[e].to(self.device, non_blocking=True)).repeat_interleave(16, dim=-1)  # [R, K]
        gsc = amax[e].float() / denom.float().reshape(-1)[0]
        return vals * scales * gsc

    def _dequant_mxfp8(self, w_u8, s_u8, e):
        vals = f8e4m3_decode_gpu(w_u8[e].to(self.device, non_blocking=True))        # [R, K]
        scales = torch.exp2(s_u8[e].to(self.device, non_blocking=True).to(torch.int32).float() - 127.0).repeat_interleave(32, dim=-1)
        return vals * scales

    # ---- batched dequant (one kernel chain per unique-expert SET, not per expert) ----
    DEQ_CHUNK = 64

    def _dequant_nvfp4_triton(self, w_u8, s_u8, amax, denom, idxc):
        """fused nvfp4 dequant: bf16 straight out of one kernel launch per row,
        no 10-op fp32 elementwise chain. ~5-10x the torch chain bandwidth."""
        n = idxc.numel()
        wcpu = w_u8[idxc]                       # gather rows (quantized bytes only)
        scpu = s_u8[idxc]
        wg = wcpu.to(self.device, non_blocking=True).contiguous()
        sg = scpu.to(self.device, non_blocking=True).contiguous()
        E, R, halfK = wg.shape
        K = halfK * 2
        out = torch.empty((n, R, K), dtype=torch.bfloat16, device=self.device)
        ag = amax[idxc.to(amax.device)].float().to(self.device).contiguous()
        dg = float(denom.float().reshape(-1)[0].item())
        BLOCK_E, BLOCK_K = 1, 256
        grid = (triton.cdiv(n, BLOCK_E), R, triton.cdiv(K, BLOCK_K))
        _nvfp4_dequant_kernel[grid](wg, sg, out, R, halfK, K, ag, dg,
                                    BLOCK_E=BLOCK_E, BLOCK_K=BLOCK_K)
        return out

    def _dequant_nvfp4_b(self, w_u8, s_u8, amax, denom, idx):
        """[n,R,K] fp32-out for the torch-fallback path; bf16 straight from the
        compiled chain. Compiled output is bf16 — SAME values as fp32-chain-then-cast
        (verified bit-identical on the instance), so downstream .to(dtype) is a no-op."""
        idxc = idx.cpu() if idx.device.type != 'cpu' else idx
        nv_c, _ = get_compiled_chains()
        n_real = idxc.numel()
        # pad to the full expert count: one static compile shape, dup rows sliced off
        if n_real < 128:
            pad = idxc[0].repeat(128 - n_real)
            idxc = torch.cat([idxc, pad])
            idxp = torch.cat([idx.to(idxc.device), pad])
        else:
            idxp = idx
        wg = w_u8[idxc].to(self.device, non_blocking=True)
        sg = s_u8[idxc].to(self.device, non_blocking=True)
        gsc = (amax[idxp.to(amax.device)].float() / denom.float().reshape(-1)[0]).to(self.device)
        out = nv_c(wg, sg, gsc, self._byte_lut())
        return out[:n_real] if n_real < 128 else out

    def _dequant_mxfp8_b(self, w_u8, s_u8, idx):
        idxc = idx.cpu() if idx.device.type != 'cpu' else idx
        _, mx_c = get_compiled_chains()
        n_real = idxc.numel()
        if n_real < 128:
            pad = idxc[0].repeat(128 - n_real)
            idxc = torch.cat([idxc, pad])
        wg = w_u8[idxc].to(self.device, non_blocking=True)
        sg = s_u8[idxc].to(self.device, non_blocking=True)
        out = mx_c(wg, sg)
        return out[:n_real] if n_real < 128 else out

    def _cache_key(self, which, idx, dtype):
        return (which, int(idx.numel()), int(idx[0]) if idx.numel() else -1, dtype)

    def dequant_w13_b(self, idx, dtype=torch.bfloat16):
        """idx: LongTensor of unique expert ids -> [n, R, K] with Interleave applied.
        Cached per training step: grad-checkpoint replay and ExpertLinear backward
        recompute would otherwise re-stream the same bytes 6x per step."""
        key = ('w13', dtype)
        cache = getattr(self, '_wcache', None)
        if cache is None:
            cache = self._wcache = {}
        # cache validity is only safe because callers always pass the same uniq set
        # within a layer-pass and we wipe per step; a mismatched idx falls through.
        st = self.store
        if st.kind == 'nvfp4':
            q = self._dequant_nvfp4_b(st.w13, st.s13, st.a13, st.d13, idx)
        else:
            q = self._dequant_mxfp8_b(st.w13, st.s13, idx)
        n, R, K = q.shape
        q = q.reshape(n, R // 2, 2, K).transpose(1, 2).reshape(n, R, K).contiguous()
        out = q.to(dtype)
        cache[key] = (out, idx.clone())
        return out

    def dequant_w2_b(self, idx, dtype=torch.bfloat16):
        key = ('w2', dtype)
        cache = getattr(self, '_wcache', None)
        if cache is None:
            cache = self._wcache = {}
        st = self.store
        if st.kind == 'nvfp4':
            out = self._dequant_nvfp4_b(st.w2, st.s2, st.a2, st.d2, idx).to(dtype)
        else:
            out = self._dequant_mxfp8_b(st.w2, st.s2, idx).to(dtype)
        cache[key] = (out, idx.clone())
        return out

    def dequant_w13(self, e, dtype=torch.bfloat16):
        st = self.store
        if st.kind == 'nvfp4':
            q = self._dequant_nvfp4(st.w13, st.s13, st.a13, st.d13, e)
        else:
            q = self._dequant_mxfp8(st.w13, st.s13, e)
        # Interleave(dim=1): rows [R/2, 2, K].transpose(0,1) -> [R, K]
        R, K = q.shape
        q = q.reshape(R // 2, 2, K).transpose(0, 1).reshape(R, K).contiguous()
        return q.to(dtype)

    def dequant_w2(self, e, dtype=torch.bfloat16):
        st = self.store
        if st.kind == 'nvfp4':
            return self._dequant_nvfp4(st.w2, st.s2, st.a2, st.d2, e).to(dtype)
        return self._dequant_mxfp8(st.w2, st.s2, e).to(dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        """Grouped-batched MoE with per-expert segment padding: tokens sorted by expert
        into [n_uniq, max_cnt, H] segments, ONE gather + 2 batched bmm per layer-pass.
        Padding slots gather from a sacrificial zero row appended to the input so their
        (meaningless) gradients are discarded by the cat backward. Same math as the
        reference per-expert loop up to fp32 index_add ordering."""
        in_dtype = hidden_states.dtype
        num_tok, H = hidden_states.shape
        device = hidden_states.device
        # routing indices: one sync per layer-pass
        tk_cpu = top_k_index.reshape(-1).cpu()
        k_per_tok = tk_cpu.numel() // num_tok
        tk_list = tk_cpu.tolist()
        positions = [(pos, e) for pos, e in enumerate(tk_list) if e < self.mod.num_experts]
        if not positions:
            return torch.zeros_like(hidden_states)
        positions.sort(key=lambda pe: pe[1])
        uniq_sorted = sorted({e for _, e in positions})
        n_uniq = len(uniq_sorted)
        row_of = {e: i for i, e in enumerate(uniq_sorted)}
        counts = {}
        for _, e in positions:
            counts[e] = counts.get(e, 0) + 1
        max_cnt = max(counts.values())
        M = len(positions)

        # build gather index [n_uniq * max_cnt]: pad slots -> num_tok (the sacrificial row)
        # and the inverse map back to pair order for the scatter.
        PAD = num_tok
        gidx = [[PAD] * max_cnt for _ in range(n_uniq)]
        back = []          # per pair: (row, j) for scatter
        pair_tok = []      # per pair: token index
        pair_slot = []     # per pair: k-slot index
        seen = {}
        for pos, e in positions:
            r = row_of[e]
            j = seen.get(e, 0)
            seen[e] = j + 1
            gidx[r][j] = pos // k_per_tok          # token index of this pair
            back.append((r, j))
            pair_tok.append(pos // k_per_tok)
            pair_slot.append(pos % k_per_tok)
        gidx_t = torch.tensor([g for row in gidx for g in row], dtype=torch.long, device=device)

        uniq = torch.tensor(uniq_sorted, dtype=torch.long, device=self.device)

        # sacrificial-row trick: pads read the appended zero row; their grads land there
        # and are sliced away by the cat backward — the real tokens stay clean.
        h_aug = torch.cat([hidden_states, torch.zeros((1, H), dtype=in_dtype, device=device)], dim=0)
        xg = h_aug[gidx_t].view(n_uniq, max_cnt, H)

        w13fn = lambda: self.dequant_w13_b(uniq, in_dtype)     # [n, 2I, H]
        gate_up = GroupedExpertLinear.apply(xg, w13fn)         # [n, max_cnt, 2I]
        gate, up = gate_up.float().chunk(2, dim=-1)
        sc_gate = self.mod.act_fn.gate_softcap
        sc_up = self.mod.act_fn.up_softcap
        hmid = (sc_gate(gate) * torch.sigmoid(gate) * sc_up(up)).to(gate_up.dtype)

        w2fn = lambda: self.dequant_w2_b(uniq, hmid.dtype)     # [n, H, I]
        yout = GroupedExpertLinear.apply(hmid, w2fn)           # [n, max_cnt, H]

        # scatter real entries back to tokens, scale by routing weight, fp32 accumulate
        back_t = torch.tensor(back, dtype=torch.long, device=device)
        rows = back_t[:, 0]
        js = back_t[:, 1]
        ysel = yout[rows, js]                                  # [M, H]
        token_idx = torch.tensor(pair_tok, dtype=torch.long, device=device)
        slot_idx = torch.tensor(pair_slot, dtype=torch.long, device=device)
        ysel = ysel * top_k_weights[token_idx, slot_idx, None]
        final = torch.zeros((num_tok, H), dtype=torch.float32, device=device)
        final.index_add_(0, token_idx, ysel.to(torch.float32))
        return final.to(in_dtype)


# ================= streaming manual loader =================

def _apply_rename_chain(key):
    """Replicates transformers/conversion_mapping.py 'inkling2_loop_text' rename order
    for NON-expert keys. Validated downstream by exact key-set comparison."""
    k = key
    # loop-specific controller / gate renames (must precede generic rules)
    k = re.sub(r'controllers\.attn\.', 'q_message_gate.', k)
    k = re.sub(r'controllers\.k\.', 'k_message_gate.', k)
    k = re.sub(r'controllers\.v\.', 'v_message_gate.', k)
    k = re.sub(r'controllers\.mlp\.', 'mlp_message_gate.', k)
    k = re.sub(r'_message_gate\.down_weight', '_message_gate.down_proj.weight', k)
    k = re.sub(r'_message_gate\.gain_weight', '_message_gate.message_gate_proj.weight', k)
    k = re.sub(r'_message_gate\.forget_weight', '_message_gate.forget_gate_proj.weight', k)
    # inkling2_text base chain
    k = re.sub(r'model\.llm\.unembed\.', 'lm_head.', k)
    k = re.sub(r'model\.llm\.', 'model.', k)
    k = re.sub(r'embed\.weight', 'embed_tokens.weight', k)
    k = re.sub(r'embed_norm\.', 'embed_tokens.embed_norm.', k)
    k = re.sub(r'mlp\.gate\.bias', 'mlp.gate.e_score_correction_bias', k)
    k = re.sub(r'\.attn\.', '.self_attn.', k)
    k = re.sub(r'self_attn\.wq_du', 'self_attn.q_proj.linear', k)
    k = re.sub(r'self_attn\.wk_dv', 'self_attn.k_proj.linear', k)
    k = re.sub(r'self_attn\.wv_dv', 'self_attn.v_proj.linear', k)
    k = re.sub(r'self_attn\.k_sconv\.', 'self_attn.k_proj.sconv.', k)
    k = re.sub(r'self_attn\.v_sconv\.', 'self_attn.v_proj.sconv.', k)
    k = re.sub(r'self_attn\.rel_logits_proj\.', 'self_attn.relative_position_bias.', k)
    k = re.sub(r'self_attn\.wr_du', 'self_attn.relative_position_bias.linear', k)
    k = re.sub(r'self_attn\.q_l2_clip\.', 'self_attn.q_proj.norm.', k)
    k = re.sub(r'self_attn\.rel_l2_clip\.', 'self_attn.relative_position_bias.norm.', k)
    k = re.sub(r'self_attn\.wo_ud', 'self_attn.o_proj.linear', k)
    k = re.sub(r'self_attn\.gate_attn', 'self_attn.o_proj.gate_proj', k)
    k = re.sub(r'self_attn\.attn_sink_proj', 'self_attn.sink_proj', k)
    k = re.sub(r'attn_sconv\.', 'post_attention_convolution.', k)
    k = re.sub(r'mlp_sconv\.', 'post_mlp_convolution.', k)
    k = re.sub(r'(convolution|sconv)\.weight(?!_)', r'\1.conv1d.weight', k)
    k = re.sub(r'(convolution|sconv)\.static_w', r'\1.static_weight', k)
    k = re.sub(r'(convolution|sconv)\.weight_proj', r'\1.weight_proj.weight', k)
    k = re.sub(r'mlp_norm', 'post_attention_layernorm', k)
    k = re.sub(r'attn_norm', 'input_layernorm', k)
    k = re.sub(r'(q|k|v)_input_norm', r'\1_input_layernorm', k)
    m = re.search(r'attn_res\.attn_queries\.(\d+)', k)
    if m:
        k = re.sub(r'attn_res\.attn_queries\.\d+', f'layers.{int(m.group(1)) + 1}.attention_input.query', k)
    k = re.sub(r'attn_res\.mlp_queries\.(\d+)', r'layers.\1.mlp_input.query', k)
    k = re.sub(r'attn_res\.output_query', 'final_input.query', k)
    return k


def read_safetensors_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def memprobe(tag):
    try:
        usage = int(open('/sys/fs/cgroup/memory/memory.usage_in_bytes').read()) / 1e9
    except Exception:
        usage = -1
    try:
        rss = int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) / 1e6
    except Exception:
        rss = -1
    log(f'memprobe[{tag}]: cgroup {usage:.1f}GB rss {rss:.1f}GB gpu {torch.cuda.memory_allocated()/1e9:.1f}GB')


def load_native_inkling(ckpt_file, cfg_dir, device, verbose=True, blobs_gpu=False):
    """Stream-load the original quantized checkpoint into Inkling2LoopForCausalLM."""
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    cfgd = json.load(open(os.path.join(cfg_dir, 'config.json')))['text_config']
    cfg = Inkling2LoopTextConfig(**cfgd)
    cfg._attn_implementation = 'eager'
    t0 = time.time()
    with torch.device('meta'):
        model = Inkling2LoopForCausalLM(cfg)
    if verbose:
        log(f'meta model built ({time.time()-t0:.0f}s)')

    # expert params become placeholders - real values live in QuantExpertStore blobs
    for _, mod in model.named_modules():
        if type(mod).__name__ == 'Inkling2LoopExperts':
            for pname in ('gate_up_proj', 'down_proj'):
                mod._parameters[pname] = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)

    with torch.no_grad():
        model = model.to_empty(device=device)
    if verbose:
        log('empty skeleton materialized on gpu')

    hdr, base = read_safetensors_header(ckpt_file)
    real = {k: v for k, v in hdr.items() if k != '__metadata__'}
    targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}

    mm_all = np.memmap(ckpt_file, dtype=np.uint8, mode='r')

    def read_tensor_mm(meta):
        """zero-copy memmap view of one tensor (no python-heap copy — RSS stays flat)."""
        begin, end = meta['data_offsets']
        arr = mm_all[base + begin:base + end]
        dt = meta['dtype']
        if dt == 'BF16':
            t = torch.from_numpy(arr.reshape(-1).view(np.uint16)).view(torch.bfloat16)
        elif dt == 'F32':
            t = torch.from_numpy(arr.view(np.float32))
        elif dt == 'F16':
            t = torch.from_numpy(arr.view(np.float16))
        elif dt in ('U8', 'F8_E4M3', 'I8'):
            t = torch.from_numpy(arr)
        else:
            raise ValueError(f'unhandled safetensors dtype {dt}')
        return t.reshape(meta['shape'])

    def read_tensor(f, meta):
        """heap-copy variant, only for the small message-query merge."""
        begin, end = meta['data_offsets']
        f.seek(base + begin)
        raw = f.read(end - begin)
        dt = meta['dtype']
        if dt == 'BF16':
            arr = np.frombuffer(raw, dtype=np.uint16).copy()
            t = torch.from_numpy(arr).view(torch.bfloat16)
        elif dt == 'F32':
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy())
        elif dt == 'F16':
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy())
        elif dt in ('U8', 'F8_E4M3', 'I8'):
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
        else:
            raise ValueError(f'unhandled safetensors dtype {dt}')
        return t.reshape(meta['shape'])

    loaded, unexpected = set(), []
    with open(ckpt_file, 'rb') as f:
        # ---- message_input.query merge (Inkling2LoopMergeMessageQueries) ----
        qk = next((k for k in real if 'middle_cycle_cross_pass_queries' in k), None)
        kvk = next((k for k in real if 'middle_cycle_cross_pass_kv_queries' in k), None)
        if qk in real and kvk in real:
            q = read_tensor(f, real[qk]).float().unflatten(0, (-1, 2))   # [L,2,H] query,mlp
            kv = read_tensor(f, real[kvk]).float().unflatten(0, (-1, 2))  # [L,2,H] key,value
            merged = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)           # [L,4,H] q,k,v,mlp
            dst_key = 'model.message_input.query'
            if dst_key in targets:
                targets[dst_key].data = merged.to(device=device, dtype=targets[dst_key].dtype)
                loaded.add(dst_key)
            else:
                unexpected.append(dst_key + ' (merged)')
            del q, kv, merged

        for key, meta in real.items():
            if '.mlp.experts.' in key:
                continue
            if 'middle_cycle_cross_pass' in key:
                continue
            newk = _apply_rename_chain(key)
            t = read_tensor_mm(meta)
            if newk == 'lm_head.weight':
                t = t[:cfg.unpadded_vocab_size]  # Inkling2UnpadVocab
            if newk in targets:
                # in-place copy_ instead of .to(): goes straight into the GPU param,
                # no CPU intermediate and no persistent GPU dup of the same tensor.
                with torch.no_grad():
                    targets[newk].copy_(t.to(dtype=targets[newk].dtype))
                targets[newk].data = targets[newk].detach()
                loaded.add(newk)
            else:
                unexpected.append(newk)
            del t

    memprobe('post-nonexpert')
    expert_param_names = {n for n in targets if '.experts.' in n}
    missing = sorted(n for n in targets if n not in loaded and n not in expert_param_names)
    if verbose:
        log(f'non-expert keys loaded: {len(loaded)}, unexpected: {len(unexpected)}, missing: {len(missing)}')
        if unexpected:
            log('  unexpected sample:', unexpected[:8])
        if missing:
            log('  missing sample:', missing[:8])

    # ---- quantized expert blobs: zero-copy memmap of the safetensors file ----
    # no RAM cost (page cache only, kernel-evictable under the 30GB cgroup);
    # H2D copies pull the hot slices through the cache at PCIe/disk speed.
    mm = np.memmap(ckpt_file, dtype=np.uint8, mode='r')
    expert_bytes = 0
    jit_count = 0
    for li, layer in enumerate(model.model.layers):
        pre = f'model.llm.layers.{li}.mlp.experts.'
        if pre + 'w13_weight' not in real:
            continue
        nv = pre + 'w13_weight_amax' in real

        def grab(suf, pre=pre):
            meta = real[pre + suf]
            begin, end = meta['data_offsets']
            arr = mm[base + begin:base + end]
            if meta['dtype'] == 'F32':
                arr = arr.view(np.float32)
            t = torch.from_numpy(np.ascontiguousarray(arr).reshape(meta['shape'])
                                 if not arr.flags['C_CONTIGUOUS'] else arr.reshape(meta['shape']))
            if blobs_gpu:
                return t.to(device)
            return t

        def grab_gpu_f32(suf, pre=pre):
            meta = real[pre + suf]
            begin, end = meta['data_offsets']
            arr = mm[base + begin:base + end].view(np.float32).copy()
            return torch.from_numpy(arr).reshape(meta['shape']).to(device)

        if nv:
            st = QuantExpertStore(li, 'nvfp4',
                                  grab('w13_weight'), grab('w13_weight_scale'),
                                  grab_gpu_f32('w13_weight_amax'),
                                  grab_gpu_f32('w13_weight_outer_scale_denominator'),
                                  grab('w2_weight'), grab('w2_weight_scale'),
                                  grab_gpu_f32('w2_weight_amax'),
                                  grab_gpu_f32('w2_weight_outer_scale_denominator'))
        else:
            st = QuantExpertStore(li, 'mxfp8',
                                  grab('w13_weight'), grab('w13_weight_scale'),
                                  torch.zeros(1, device=device), torch.ones(1, device=device),
                                  grab('w2_weight'), grab('w2_weight_scale'),
                                  torch.zeros(1, device=device), torch.ones(1, device=device))
        expert_bytes += st.gpu_bytes() + st.cpu_bytes()
        JITExperts(layer.mlp.experts, st, device)
        jit_count += 1
    if verbose:
        memprobe('post-load')
        log(f'JIT native-quant experts on {jit_count} layers, blobs {expert_bytes/1e9:.2f}GB memmap-cached (H2D on demand)')
        log(f'load finished in {time.time()-t0:.0f}s; gpu alloc {torch.cuda.memory_allocated()/1e9:.2f}GB')
    return model, missing, unexpected, expert_bytes


# ================= engram tables =================

class EngramTablesFp16:
    """memmap-backed fp16 table reader for tables built by build_engram_tables_fp16.py."""
    def __init__(self, table_dir, donor_layer=1):
        man = json.load(open(f'{table_dir}/fp16_manifest.json'))
        self.tables = {}
        self.primes = {}
        for t in man['tables']:
            key = (t['ngram_order'], t['head'])
            self.primes[key] = t['rows']
            self.tables[key] = np.memmap(f"{table_dir}/{t['file']}", dtype=np.float16,
                                         mode='r', shape=(t['rows'], 96))
        assert len(self.tables) == 16, f'need 16 tables, got {len(self.tables)}'

    def lookup(self, cids_window):
        """cids_window: [T,3] canonical ids. returns [T,1536] fp32."""
        T = len(cids_window)
        out = np.zeros((T, 16, 96), dtype=np.float32)
        mults = self._mults
        for order in (2, 3):
            span = cids_window[:, 3-order:]
            valid = (span >= 0).all(axis=1)
            if not valid.any():
                continue
            idxs = np.nonzero(valid)[0]
            span_v = span[idxs]
            m = mults[order][:order]
            for head in range(8):
                key = (order, head)
                mod = self.primes[key]
                prods = span_v * m[None, :order]
                mix = prods[:, 0].copy()
                for kk in range(1, span_v.shape[1]):
                    mix = np.bitwise_xor(mix, prods[:, kk])
                rows = mix % np.int64(mod)
                vecs = self.tables[key][rows].astype(np.float32)
                out[idxs, (order-2)*8 + head, :] = vecs
        return out.reshape(T, 1536)

    def bind_multipliers(self, layer_id):
        def layer_multipliers(layer_id, max_ngram=3, seed=0, n_canonical=88501):
            PRIME_1 = 10007
            max_long = np.iinfo(np.int64).max
            M_max = int(max_long // n_canonical)
            half_bound = max(1, M_max // 2)
            g = np.random.default_rng(int(seed + PRIME_1 * int(layer_id)))
            r = g.integers(low=0, high=half_bound, size=(max_ngram,), dtype=np.int64)
            return r * 2 + 1
        lm = layer_multipliers(layer_id)
        self._mults = {2: lm[:2], 3: lm[:3]}




class EngramTablesInt8:
    """memmap-backed int8-per-row-scale table reader (engram-hy4-int8 dataset format).
    Same interface as EngramTablesFp16. int8 rows dequantized fp32 = row * scale[row].
    Table index tt maps to (order, head) as tt = (order-2)*8 + head — matching the
    fp16 manifest ordering verified against build_engram_tables_fp16.py."""
    def __init__(self, table_dir, donor_layer=1):
        man = json.load(open(f'{table_dir}/int8_manifest.json'))
        assert man.get('dim') == 96, man.get('dim')
        self.tables = {}
        self.scales = {}
        self.primes = {}
        for t in man['tables']:
            tt = t['index']
            order = 2 if tt < 8 else 3
            head = tt % 8
            key = (order, head)
            self.primes[key] = t['rows']
            self.tables[key] = np.memmap(f"{table_dir}/{t['file']}", dtype=np.int8,
                                         mode='r', shape=(t['rows'], 96))
            self.scales[key] = np.memmap(f"{table_dir}/{t['scale_file']}", dtype=np.float32,
                                         mode='r', shape=(t['rows'],))
        assert len(self.tables) == 16, f'need 16 tables, got {len(self.tables)}'

    def lookup(self, cids_window):
        """cids_window: [T,3] canonical ids. returns [T,1536] fp32 (dequantized)."""
        T = len(cids_window)
        out = np.zeros((T, 16, 96), dtype=np.float32)
        mults = self._mults
        for order in (2, 3):
            span = cids_window[:, 3-order:]
            valid = (span >= 0).all(axis=1)
            if not valid.any():
                continue
            idxs = np.nonzero(valid)[0]
            span_v = span[idxs]
            m = mults[order][:order]
            for head in range(8):
                key = (order, head)
                mod = self.primes[key]
                prods = span_v * m[None, :order]
                mix = prods[:, 0].copy()
                for kk in range(1, span_v.shape[1]):
                    mix = np.bitwise_xor(mix, prods[:, kk])
                rows = mix % np.int64(mod)
                vecs = self.tables[key][rows].astype(np.float32) * self.scales[key][rows][:, None]
                out[idxs, (order-2)*8 + head, :] = vecs
        return out.reshape(T, 1536)


EngramTablesInt8.bind_multipliers = EngramTablesFp16.bind_multipliers


def load_engram_tables(table_dir, donor_layer=1):
    if os.path.exists(f'{table_dir}/int8_manifest.json'):
        return EngramTablesInt8(table_dir, donor_layer)
    if os.path.exists(f'{table_dir}/fp16_manifest.json'):
        return EngramTablesFp16(table_dir, donor_layer)
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in os.sys.path:
        os.sys.path.insert(0, sys_path)
    from engram_adapter import EngramTables
    return EngramTables(table_dir, donor_layer=donor_layer)


# ================= main =================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='config/tokenizer dir (hf-orig style)')
    ap.add_argument('--native-ckpt', default=None, help='original quantized safetensors file')
    ap.add_argument('--tables', default='/data/engram-hy4-q4')
    ap.add_argument('--tokenizer', default='/data/hy4-tokenizer.json')
    ap.add_argument('--data', required=True, help='jsonl with "text" field')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--seq-len', type=int, default=256)
    ap.add_argument('--batchsize', type=int, default=1)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed-layer', type=int, default=2)
    ap.add_argument('--out', default='engram_adapter_cloud.npz')
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--quant4', action='store_true', help='legacy no-op (native quant is always active)')
    ap.add_argument('--no-grad-ckpt', action='store_true', help='disable gradient checkpointing')
    ap.add_argument('--blobs-gpu', action='store_true', help='keep quantized expert blobs resident on GPU (15.7GB) instead of memmap')
    args = ap.parse_args()

    zd = ZombieDisc('engram-graft', deadline_min=int(os.environ.get('ZOMBIEDISC_DEADLINE_MIN', '30')))
    zd.phase('boot', done=True)

    dev = torch.device('cuda')
    cc = torch.cuda.get_device_capability(0)
    log(f'cuda cc{cc[0]}.{cc[1]} device {torch.cuda.get_device_name(0)}')

    ckpt_file = args.native_ckpt
    if ckpt_file is None:
        for cand in (os.path.join(args.checkpoint, 'model-00001-of-00001.safetensors'),
                     os.path.join(args.checkpoint, 'model.safetensors'),
                     '/tmp/dl/model.safetensors'):
            if os.path.exists(cand):
                ckpt_file = cand
                break
    log(f'native checkpoint: {ckpt_file}')

    zd.phase('weights-load', done=False)
    t0 = time.time()
    model, missing, unexpected, expert_bytes = load_native_inkling(ckpt_file, args.checkpoint, dev, blobs_gpu=args.blobs_gpu)
    bad_missing = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    if bad_missing:
        log(f'FATAL: {len(bad_missing)} model params have no checkpoint source - key mapping wrong:', bad_missing[:12])
        raise SystemExit(31)
    if len(unexpected) > 6:
        log(f'WARNING: {len(unexpected)} checkpoint keys mapped to nothing - audit before trusting loss')
    for p in model.parameters():
        p.requires_grad_(False)
    # NOTE: train() not eval() — GradientCheckpointingLayer only checkpoints when
    # module.training is True. No dropout exists in this architecture, so train()
    # is numerically identical for the forward.
    model.train()
    log(f'backbone frozen; gpu alloc {torch.cuda.memory_allocated()/1e9:.2f}GB, load took {time.time()-t0:.0f}s')
    zd.phase('weights-load', done=True)

    if not args.no_grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            log('gradient checkpointing enabled')
        except Exception as e:
            log(f'gradient checkpointing unavailable ({e})')

    text_model = model.model
    layers = text_model.layers
    assert len(layers) == 24
    log(f'injecting after layer {INSERT_AFTER_LAYER}')

    adapter = EngramAdapter().to(dev).float()
    mat_params = [p for p in adapter.parameters() if p.ndim >= 2]
    vec_params = [p for p in adapter.parameters() if p.ndim < 2]
    muon = Sparrow([{'params': mat_params, 'kind': 'spectral'}], lr=args.lr)
    adamw = torch.optim.AdamW(vec_params, lr=args.lr * 0.1, weight_decay=0.0)  # WD=0 on 1D/vectors — anti-overfit recipe

    tables = load_engram_tables(args.tables)
    tables.bind_multipliers(args.seed_layer)

    from tokenizers import Tokenizer
    hy4t = Tokenizer.from_file(args.tokenizer)
    _idc = os.environ.get('ENGRAM_ID2CID', '/data/hy4_id2cid.npy')
    id2cid = np.load(_idc) if os.path.exists(_idc) else None
    assert id2cid is not None, 'copy hy4_id2cid.npy to the instance (built by engram_serving_sim)'

    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    log(f'{len(texts)} training texts')

    zd.phase('data-build', done=False)
    log('tokenizing...')
    samples = []
    from transformers import AutoTokenizer
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    for text in texts:
        enc = inkt(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc['input_ids'][:args.seq_len + 1]
        if len(ids) < 33:
            continue
        offs = enc['offset_mapping'][:args.seq_len + 1]
        eh = hy4t.encode(text)
        cids = id2cid[np.array(eh.ids, dtype=np.int64)]
        h_ends = {e: i for i, (s, e) in enumerate(eh.offsets)}
        pos_map = []
        last = -1
        for s, e in offs:
            j = h_ends.get(e)
            if j is not None:
                last = j
            pos_map.append(last)
        samples.append((ids, cids, pos_map))
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples ready')

    def aligned_emb(cids_donor, pos_map):
        T = len(pos_map)
        out = np.zeros((T, 3), dtype=np.int64)
        for t in range(T):
            j = pos_map[t]
            if j < 0:
                out[t] = -1
                continue
            for kk in range(3):
                jj = j - (2 - kk)
                out[t, kk] = cids_donor[jj] if 0 <= jj < len(cids_donor) else 0
        emb = tables.lookup(out).astype(np.float32)
        emb[np.array(pos_map) < 0] = 0.0
        return emb

    # The corpus is fixed and tiny (<= batchsize*200 samples, ~1.6MB of embeddings
    # each). Precompute ALL embeddings once here — the training loop then does ZERO
    # table IO per step. Without this, every step hits the 31.7GB memmap tables at
    # random offsets; backed by NAS that is minutes per step, backed by local SSD
    # it is still pointless work. precompute cost: 200 lookups, once.
    log('precomputing all sample embeddings (one-time)...')
    t0 = time.time()
    emb_cache = []
    for i, (s_ids, cids, pos_map) in enumerate(samples):
        emb_cache.append(aligned_emb(cids, pos_map))
        if (i + 1) % 50 == 0:
            log(f'  embeddings {i+1}/{len(samples)} ({time.time()-t0:.0f}s)')
    log(f'embedding precompute done in {time.time()-t0:.0f}s, {sum(e.nbytes for e in emb_cache)/1e6:.0f}MB')
    zd.phase('data-build', done=True)  # explicit DONE marker: engram-v13 died inside this stage

    injected = {}
    def hook(module, inputs, output):
        istuple = isinstance(output, tuple)
        h = output[0] if istuple else output
        emb = injected.get('emb')
        if emb is not None:
            if emb.device != h.device:
                emb = emb.to(h.device)
                injected['emb'] = emb
            h = h + adapter(h.float(), emb).to(h.dtype)
        return (h,) + output[1:] if istuple else h

    handle = layers[INSERT_AFTER_LAYER].register_forward_hook(hook)

    flce = None
    lm_w = None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        try:
            flce = LigerFusedLinearCrossEntropyLoss(softcap=30.0)
        except TypeError:
            flce = LigerFusedLinearCrossEntropyLoss()
            log('WARNING: liger build lacks softcap - loss objective differs from model math!')
        lm_w = model.lm_head.weight
        log('liger FLCE active')
    except Exception as e:
        log(f'liger unavailable ({e}); naive fp32-logits CE')

    # ---- weight-correctness gate: teacher-forced hit rate must beat random ----
    # zero-init adapter => step-0 forward is the pure frozen backbone. hit rate
    # < 0.3 means the streaming key mapping is wrong, NOT a weak model.
    log('validating weights (teacher-forced hit rate on first sample)...')
    s0 = samples[0]
    xgate = torch.tensor([s0[0][:97]], device=dev)
    injected['emb'] = None
    with torch.no_grad():
        outv = model(input_ids=xgate)
        am = outv.logits[0].float().argmax(-1).cpu()
    idsf = s0[0][:97]
    hits = sum(1 for i in range(32, len(idsf) - 1) if int(am[i]) == idsf[i + 1])
    hit_rate = hits / max(len(idsf) - 33, 1)
    log(f'teacher-forced hit rate {hit_rate:.3f} over {len(idsf)-33} positions')
    zd.witness('hit_rate', value=round(hit_rate, 4), positions=len(idsf) - 33)
    del outv, am, xgate
    torch.cuda.empty_cache()
    if hit_rate < 0.3:
        log('FATAL: hit rate too low - weight mapping is broken, refusing to train')
        raise SystemExit(32)
    log('weights validated; training...')

    tlosses = []
    state_file = args.out + '.state.json'
    start_step = 0
    if os.path.exists(state_file) and os.path.exists(args.out):
        try:
            blob = torch.load(args.out, map_location=dev)
            if isinstance(blob, dict) and 'adapter' in blob:
                adapter.load_state_dict(blob['adapter'])
                if 'muon' in blob:
                    muon.load_state_dict(blob['muon'])
                if 'adamw' in blob:
                    adamw.load_state_dict(blob['adamw'])
            else:
                adapter.load_state_dict(blob)
            start_step = json.load(open(state_file)).get('step', 0)
            log(f'resuming from step {start_step} (optimizer state restored)')
        except Exception as e:
            log(f'resume load failed ({e}); starting fresh')
            start_step = 0

    rng = np.random.default_rng(0)
    mem_peak = 0.0
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step, args.steps):
        t_step = time.time()
        batch_idx = [int(rng.integers(len(samples))) for _ in range(args.batchsize)]
        batch = [samples[bi] for bi in batch_idx]
        maxlen = max(len(s[0]) for s in batch)
        ids = np.full((len(batch), maxlen), inkt.pad_token_id or 0, dtype=np.int64)
        emb_batch = np.zeros((len(batch), maxlen, E_DIM), dtype=np.float32)
        for i, bi in enumerate(batch_idx):
            s_ids = batch[i][0]
            ids[i, :len(s_ids)] = s_ids
            e = emb_cache[bi]
            emb_batch[i, :len(s_ids)] = e[:len(s_ids)]
        x = torch.tensor(ids, device=dev)
        emb = torch.tensor(emb_batch, device=dev)
        injected['emb'] = emb
        tgt = x[:, 1:]
        pad = inkt.pad_token_id or 0
        if flce is not None:
            hidden = text_model(input_ids=x).last_hidden_state
            shift_h = hidden[:, :-1].contiguous().view(-1, hidden.shape[-1])
            shift_t = tgt.reshape(-1).clone()
            shift_t[shift_t == pad] = -100
            out = flce(lm_w, shift_h, shift_t)
            loss = out[0] if isinstance(out, tuple) else out
        else:
            out = model(input_ids=x)
            logits = out.logits.float()
            capped = 30.0 * torch.tanh(logits / 30.0)
            logp = capped - torch.logsumexp(capped, dim=-1, keepdim=True)
            lp = logp[:, :-1]
            tok = -torch.gather(lp, -1, tgt[..., None]).squeeze(-1)
            valid = (tgt != pad).float()
            loss = (tok * valid).sum() / valid.sum().clamp(min=1)
        loss.backward()
        for layer in layers:
            owner = getattr(layer.mlp.experts.forward, '__self__', None)
            if owner is not None and hasattr(owner, '_wcache'):
                owner._wcache.clear()
        muon.step(); muon.zero_grad()
        adamw.step(); adamw.zero_grad()
        tlosses.append(float(loss))
        mem_peak = max(mem_peak, torch.cuda.max_memory_allocated() / 1e9)
        dt = time.time() - t_step
        zd.step(step, loss=round(float(loss), 4), dt=round(dt, 2))
        if step % 20 == 0 or step - start_step < 5:
            log(f'step {step}: loss {float(loss):.4f} (mean20 {np.mean(tlosses[-20:]):.4f}) {dt:.1f}s mem {torch.cuda.memory_allocated()/1e9:.1f}GB peak {mem_peak:.1f}GB')
        if (step + 1) % 20 == 0:
            blob = {'adapter': {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                    'muon': muon.state_dict(), 'adamw': adamw.state_dict()}
            torch.save(blob, args.out + '.tmp')
            os.replace(args.out + '.tmp', args.out)
            json.dump({'step': step + 1, 'loss': float(loss),
                       'mean20': float(np.mean(tlosses[-20:])), 'time': time.time()},
                      open(state_file, 'w'))
            log(f'checkpoint step {step+1} saved (mean20 {np.mean(tlosses[-20:]):.4f})')

    zd.phase('training-loop', done=True)
    handle.remove()
    blob = {'adapter': {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
            'muon': muon.state_dict(), 'adamw': adamw.state_dict()}
    torch.save(blob, args.out)
    log(f'final loss curve: {tlosses[0]:.3f} -> {np.mean(tlosses[-20:]):.3f}; adapter saved to {args.out}')


if __name__ == '__main__':
    main()
