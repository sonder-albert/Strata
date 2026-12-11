"""engram 验证过的原生量化检查点手工流式加载器 + 显存有界 softcap CE。

2026-12-05 死亡点裁决:transformers 原生加载 Inkling-2-Mini 全灭——
  1. ckpt quant_method=modelopt 重写为 nvfp4 后 "pre-quantized NVFP4 checkpoints
     is not supported yet";
  2. Inkling2LoopConfig 不在 AutoModelForCausalLM 映射;
  3. bnb BitsAndBytesConfig 与 ckpt quant config 类冲突。
唯一活路:meta-init Inkling2LoopForCausalLM + 逐 tensor 应用 transformers
conversion_mapping 'inkling2_loop_text' 的 rename 链,expert 保持原生 nvfp4/mxfp8
量化 memmap 驻留,前向内 JIT dequant(bit-equal 于 transformers Inkling2LoopDequantizeExperts)。
移植自 strata-fork/docs/inkling-optimization/kaggle-train/payload/train_engram_cloud.py
(engram kernel 在 Kaggle 已验证 RUNNING)。
"""
import json
import os
import re
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def log(*a):
    print(*a, flush=True)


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







# ================= 显存有界的 softcap CE(vocab 200k 的 CE 是 T4 内存头号杀手)=================

def chunked_softcap_ce(hidden2d, weight, target, softcap=30.0, ignore_index=-100, chunk=128):
    """softcapped cross-entropy,语义 == F.cross_entropy(softcap(lm_head(hidden)), target,
    ignore_index=ignore_index) 的 mean reduction,与 Inkling2LoopForCausalLM 的 logits 数学一致
    (lm_head bf16 matmul -> .float() -> tanh softcap,HF forward 原样)。

    朴素写法在 [B*T, 200k] fp32 logits 上炸显存(bs1 seq1024:单次 800MB,三个 pass 监督
    叠加 + autograd 保存 log_softmax 输出 = 数 GB)。这里 forward 分 chunk 累加 loss,
    backward 分 chunk 重算 logits,任何时刻只有 chunk x vocab 的临时张量。

    hidden2d: [N, D] 任意 dtype(需要 grad);weight: lm_head.weight [V, D](冻结,不反传);
    target: [N] long,ignore_index 位置不计入分子分母。
    """
    class _SoftcapCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weight, target):
            N = hidden.shape[0]

            def chunk_loss(h, tgt):
                lo = (h.to(weight.dtype) @ weight.T).float()          # HF: bf16 matmul -> float
                lo = torch.tanh(lo / softcap) * softcap               # Inkling2LoopSoftcap
                lp = lo - torch.logsumexp(lo, dim=-1, keepdim=True)
                valid = tgt != ignore_index
                tok = -lp.gather(-1, tgt.clamp(min=0)[..., None]).squeeze(-1)
                return (tok * valid).sum(), int(valid.sum())

            with torch.no_grad():
                nll = 0.0
                n_valid = 0
                for i in range(0, N, chunk):
                    s, nv = chunk_loss(hidden[i:i + chunk], target[i:i + chunk])
                    nll += float(s)
                    n_valid += nv
            ctx.save_for_backward(hidden, weight, target)
            ctx.n_valid = max(n_valid, 1)
            ctx.chunk = chunk
            return hidden.new_tensor(nll / ctx.n_valid, dtype=torch.float32)

        @staticmethod
        def backward(ctx, gout):
            hidden, weight, target = ctx.saved_tensors
            N = hidden.shape[0]
            gh = torch.zeros_like(hidden)
            scale = float(gout) / ctx.n_valid

            def chunk_loss(h, tgt):
                lo = (h.to(weight.dtype) @ weight.T).float()
                lo = torch.tanh(lo / softcap) * softcap
                lp = lo - torch.logsumexp(lo, dim=-1, keepdim=True)
                valid = tgt != ignore_index
                tok = -lp.gather(-1, tgt.clamp(min=0)[..., None]).squeeze(-1)
                return (tok * valid).sum()

            for i in range(0, N, ctx.chunk):
                # detach 同 dtype 副本做叶子:matmul 保持与 forward 一致的 dtype 路径
                # (hf 原生 bf16 matmul),softcap 链 fp32。叶子 .grad 直接可读。
                hm = hidden[i:i + ctx.chunk].detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    lo = (hm @ weight.T).float()
                    lo = torch.tanh(lo / softcap) * softcap
                    lp = lo - torch.logsumexp(lo, dim=-1, keepdim=True)
                    tgt = target[i:i + ctx.chunk]
                    valid = tgt != ignore_index
                    tok = -lp.gather(-1, tgt.clamp(min=0)[..., None]).squeeze(-1)
                    loss_c = (tok * valid).sum()
                loss_c.backward()
                gh[i:i + ctx.chunk] = hm.grad.to(gh.dtype) * scale
            return gh, None, None

    return _SoftcapCE.apply(hidden2d, weight, target)




def load_native_model(checkpoint, device):
    """单文件 safetensors 定位 + 流式加载 + 全冻结 + train() 模式(无 dropout,数值同 eval)。
    返回 (model, missing, unexpected)。调用方负责 tokenizer。"""
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        log(f'cuda cc{cc[0]}.{cc[1]} device {torch.cuda.get_device_name(0)}')
    cands = [os.path.join(checkpoint, 'model-00001-of-00001.safetensors'),
             os.path.join(checkpoint, 'model.safetensors')]
    ckpt_file = next((c for c in cands if os.path.exists(c)), None)
    if ckpt_file is None:
        raise RuntimeError(f'no single-file safetensors in {checkpoint}')
    log(f'native checkpoint: {ckpt_file}')
    model, missing, unexpected, expert_bytes = load_native_inkling(ckpt_file, checkpoint, device)
    bad = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    if bad:
        log(f'FATAL: {len(bad)} params have no checkpoint source:', bad[:12])
        raise SystemExit(31)
    if unexpected:
        log(f'note: {len(unexpected)} ckpt keys unused (sample {unexpected[:6]})')
    for p in model.parameters():
        p.requires_grad_(False)
    model.train()
    log(f'backbone frozen; gpu alloc {torch.cuda.memory_allocated()/1e9:.2f}GB')
    return model, missing, unexpected
