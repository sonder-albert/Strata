"""MoLT-R depth-KV 公共实现层(monkey-patch,不改库文件)。

设计依据:research/molt-r-depthkv-design.md(下称"设计文档"),节号在关键决策处引用。
数学定义:设计文档 §1.1——层 l、位置 t、pass r 的 attention 在**同一个 softmax** 里竞争
两个源集合的拼接:
  S = 当前 pass 当前层 local KV(位置 j<=t);
  D = D_cur^{<l} ⊔ D_prev,即当前 pass 更早层(同位置 t)+ 所有已完成 pass 全部层(同位置 t)。
Inkling 无 RoPE,用学习式相对位置偏置:depth 键与 query 同位置 => 距离 d=0,偏置走
偏置表第 0 列混合值,与对角线上的序列键同一路径(设计文档 §1.2 差异1)。

因果安全(设计文档 §1.3):pass p 位置 t 的 KV 只含 x_{<=t} 信息,pass r(>p)读它不引入
未来泄漏。实现若错位成读 t+1 则泄漏——因果截断测试先于一切实验,不过 = 实现无效。

维度约定(贯穿本文件):
  B=batch, H=24 query heads, KV=8 kv heads, T=seq len, C=head_dim=128, G=H/KV=3
  key_states/value_states: 投影+conv+norm 之后、cache.update 之前,shape [B, KV, T, C]
  query_states: [B, H, T, C]
  position_bias: [B, H, T, T](q_len==kv_len 的训练整段并行)
  sinks: [B, H, T, 1]
"""
import json
import os
import re
import struct
import time

# T4 显存死刑修复(2026-12-06):expandable_segments 抑制碎片,必须在 CUDA 初始化前设置。
# run.py 在子进程 import 前已设置;这里防御性再设一次(CUDA 未初始化时才生效,已初始化则
# 无害——env 读取发生在 caching allocator 初始化时)。
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOOP_START = 6          # loop core 物理层起点(含),设计文档 §1.2
LOOP_END = 18           # loop core 物理层终点(不含);12 层
NUM_PASSES = 3          # Inkling 是 3 passes(设计文档 §0.1)
N_LAYERS = 24
NUM_LOOP = LOOP_END - LOOP_START   # 12


# ================= 原生量化检查点加载器(engram A10 路径移植,已验证 RUNNING)===============
# 移植自 strata-fork/docs/inkling-optimization/kaggle-train/payload/train_engram_cloud.py。
# 这是唯一可行的加载路径:ckpt 的 quant_method=modelopt 是 transformers 不认识的原生压缩,
# nvfp4 重写触发 "pre-quantized NVFP4 loading not supported",bnb 与 nvfp4 config 类冲突。
# 手工流式加载 + 原生量化 expert blob JIT dequant(与 transformers Inkling2LoopDequantizeExperts
# bit-equal),不经过任何 transformers quantizer。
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
    per call. This is what makes the A10 fit.
    2026-12-06:不再 save_for_backward(x)——backward 只算 grad_x = grad_out @ W,
    不触及 x;旧实现白白把每层每次 firing 的输入激活钉到 step 结束。"""
    @staticmethod
    def forward(ctx, x, dequant_fn):
        with torch.no_grad():
            w = dequant_fn()
            y = F.linear(x, w)
        ctx.dequant_fn = dequant_fn
        return y

    @staticmethod
    def backward(ctx, grad_out):
        grad_x = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                w = ctx.dequant_fn()
                grad_x = grad_out @ w
        return grad_x, None


# ---- torch.compile-fused dequant chains: measured on the A10 (2026-12-03):
# eager elementwise chain 74ms vs compiled 3.7ms per 128-expert w13 tensor,
# output bit-identical. this is the entire speed fix — no int4 requant needed.
#
# 2026-12-06 T4 死刑修复:Kaggle T4 (14.56GB) 上 depthkv 第一步 forward OOM,
# 现场 = _nvfp4_chain 内 fp32 中间体分配 2.53GB(128 experts × 2304 × 2304 × 4B)。
# 两个结构性错误:(a) 为 torch.compile 单一静态形状把 uniq experts pad 到 128,
# n_real 通常远小于 128,pad 把 fp32 中间体和 bf16 输出放大数倍;
# (b) pad 后的输出用切片 out[:n_real] 返回——torch 切片是 view,整份 pad 显存永不释放。
# 修复设计(与旧 fp32-chain-then-cast 参考实现 bit-identical,本地实权重逐位验证):
#   * 不再 pad 到 128;按 DEQ_CHUNK=8 experts 分块,compile 只需一个静态形状,
#     compile 失败/禁用时的 eager fallback 峰值也被 chunk 钳住(单 chunk 中间体 <200MB)。
#   * nvfp4 链改为 bf16-exact 代数:E2M1 vals(≤3 尾数位)× e4m3 scales(≤4 尾数位,
#     无次正规溢出)的积只需 ≤8 尾数位,bf16 恰好无损;唯一舍入在 ×gsc(fp32 提升)后
#     cast bf16——与 fp32 链逐位一致(数学证明 + hf-orig 实权重逐位验证,见 payload/
#     compare_dequant 验证记录)。eager fallback 的 fp32 中间体因此从 4 份降到 1 份。
#   * 分块输出 cat 进紧凑缓冲,pad 行被 cat 排除——物理上不存在未释放的 pad。
_dequant_nvfp4_compiled = None
_dequant_mxfp8_compiled = None


def _nvfp4_chain_ref_fp32(w_u8, s_u8, gsc, b2v):
    """参考实现:旧版 fp32 中间体链(bit-exactness 验证的对照基准,不进热路径)。"""
    w = w_u8.long()
    vals = b2v.float()[w]
    n, R, halfK = vals.shape[0], vals.shape[1], vals.shape[2]
    vals = vals.reshape(n, R, halfK * 2)
    scales = f8e4m3_decode_gpu(s_u8).repeat_interleave(16, dim=-1)
    return (vals * scales * gsc.reshape(-1, 1, 1)).to(torch.bfloat16)


def _nvfp4_chain(w_u8, s_u8, gsc, b2v):
    """bf16-exact nvfp4 dequant:与 _nvfp4_chain_ref_fp32 逐位一致。
    b2v 须为 bf16 LUT(_byte_lut_bf16);scales decode fp32 后立即 cast bf16(e4m3 全部
    值在 bf16 无损)。广播乘替代 repeat_interleave:reshape 后每 16 列共享一个 scale,
    与 repeat_interleave(16, dim=-1) 元素级等价。"""
    w = w_u8.long()
    vals = b2v[w]                                       # bf16 [n,R,halfK,2]
    n, R, halfK = vals.shape[0], vals.shape[1], vals.shape[2]
    vals = vals.reshape(n, R, halfK * 2)                # bf16 [n,R,K]
    scales = f8e4m3_decode_gpu(s_u8).to(torch.bfloat16)  # bf16 [n,R,K/16],e4m3 无损
    K = halfK * 2
    prod = vals.reshape(n, R, K // 16, 16) * scales.unsqueeze(-1)   # bf16,broadcast,精确
    # ×gsc 是唯一舍入点:bf16 积提升 fp32 与 fp32 gsc 相乘后 cast bf16,
    # 与 fp32 链 ((vals*scales)*gsc).to(bf16) 逐位一致。
    return (prod.reshape(n, R, K).float() * gsc.reshape(-1, 1, 1)).to(torch.bfloat16)


def _mxfp8_chain(w_u8, s_u8):
    """mxfp8 链保持 fp32 中间体(e4m3 vals × e8m0 scales 的指数范围超出 bf16,
    提前 cast 会双舍入——bit-exactness 不许)。chunking 钳住 eager 峰值。"""
    vals = f8e4m3_decode_gpu(w_u8)
    scales = torch.exp2(s_u8.to(torch.int32).float() - 127.0)
    n, R, K = vals.shape
    prod = vals.reshape(n, R, K // 32, 32) * scales.unsqueeze(-1)
    return prod.reshape(n, R, K).to(torch.bfloat16)


def dequant_compile_enabled():
    return os.environ.get('DEPTHKV_NO_COMPILE', '0') != '1'


def get_compiled_chains():
    global _dequant_nvfp4_compiled, _dequant_mxfp8_compiled
    if _dequant_nvfp4_compiled is None:
        if not dequant_compile_enabled():
            _dequant_nvfp4_compiled = _nvfp4_chain
            _dequant_mxfp8_compiled = _mxfp8_chain
            return _dequant_nvfp4_compiled, _dequant_mxfp8_compiled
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
    instead of holding [n,K,N] bf16 copies in the tape.
    2026-12-06:不再 save_for_backward(xg)——backward 只算 grad_xg = grad_out @ W,
    xg 根本不进公式。旧实现把每个 firing 的 gather 输入(depthkv b1 s1024 ~113MB、
    loom b4 s512 ~226MB)钉在 tape 上到 step 结束,48 个 loop firing 累计 5-11GB——
    这是比 dequant pad 更大的 T4 杀手,且在 A10 上就吃掉了大半余量。"""
    @staticmethod
    def forward(ctx, xg, dequant_batch):
        with torch.no_grad():
            w = dequant_batch()
            y = torch.bmm(xg, w.transpose(1, 2))
        ctx.dequant_batch = dequant_batch
        return y

    @staticmethod
    def backward(ctx, grad_out):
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
            # bf16 LUT:E2M1 全部值在 bf16 无损(≤2 尾数位),bf16-exact 链的输入。
            e = torch.tensor(E2M1, device=self.device, dtype=torch.bfloat16)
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
    # chunk=8:compile 只需一个静态形状(pad 到 8 的倍数);eager fallback 单 chunk
    # fp32 中间体 ~43MB(8×2304×2304×4B)而不是 pad-128 的 2.5GB——T4 死刑的直接修复。
    DEQ_CHUNK = 8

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
        """[n,R,K] bf16-out,chunked over experts。与 fp32-chain-then-cast 参考实现逐位一致
        (bf16-exact 代数,见 _nvfp4_chain 头注释;hf-orig 实权重 CPU 逐位验证)。
        2026-12-06 修复:(1) pad 目标从 128 改为 DEQ_CHUNK 的倍数——n_real ~20-40 时
        计算量/显存降 3-6x;(2) 输出 cat 成紧凑缓冲,pad 行物理消失——旧实现
        out[:n_real] 切片是 view,整份 pad-128 显存被引用到 step 结束。"""
        idxc = idx.cpu() if idx.device.type != 'cpu' else idx
        nv_c, _ = get_compiled_chains()
        n_real = idxc.numel()
        ch = self.DEQ_CHUNK
        n_pad = ((n_real + ch - 1) // ch) * ch
        if n_pad != n_real:
            pad = idxc[0].repeat(n_pad - n_real)
            idxc = torch.cat([idxc, pad])
            idxp = torch.cat([idx.to(idxc.device), pad])
        else:
            idxp = idx
        wg = w_u8[idxc].to(self.device, non_blocking=True)
        sg = s_u8[idxc].to(self.device, non_blocking=True)
        gsc = (amax[idxp.to(amax.device)].float() / denom.float().reshape(-1)[0]).to(self.device)
        if n_pad == n_real and n_real <= ch:
            return nv_c(wg, sg, gsc, self._byte_lut())
        lut = self._byte_lut()
        parts = []
        for i in range(0, n_pad, ch):
            part = nv_c(wg[i:i + ch], sg[i:i + ch], gsc[i:i + ch], lut)
            # 末 chunk 裁掉 pad 行再 cat:输出物理紧凑,pad 显存随临时张量释放。
            # (不能 cat 后切片:连续张量的前缀切片 contiguous() 是 no-op view。)
            valid = min(ch, n_real - i)
            parts.append(part if valid == ch else part[:valid])
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _dequant_mxfp8_b(self, w_u8, s_u8, idx):
        idxc = idx.cpu() if idx.device.type != 'cpu' else idx
        _, mx_c = get_compiled_chains()
        n_real = idxc.numel()
        ch = self.DEQ_CHUNK
        n_pad = ((n_real + ch - 1) // ch) * ch
        if n_pad != n_real:
            pad = idxc[0].repeat(n_pad - n_real)
            idxc = torch.cat([idxc, pad])
        wg = w_u8[idxc].to(self.device, non_blocking=True)
        sg = s_u8[idxc].to(self.device, non_blocking=True)
        if n_pad == n_real and n_real <= ch:
            return mx_c(wg, sg)
        parts = []
        for i in range(0, n_pad, ch):
            part = mx_c(wg[i:i + ch], sg[i:i + ch])
            valid = min(ch, n_real - i)
            parts.append(part if valid == ch else part[:valid])
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _cache_key(self, which, idx, dtype):
        return (which, int(idx.numel()), int(idx[0]) if idx.numel() else -1, dtype)

    def dequant_w13_b(self, idx, dtype=torch.bfloat16):
        """idx: LongTensor of unique expert ids -> [n, R, K] with Interleave applied.
        2026-12-06:_wcache 整体删除。旧实现只写不读(cache.get 从未存在)——
        backward 的"重 dequant"设计本来就每次重算,cache 的唯一效果是把每层每次
        firing 的 bf16 权重副本(uniq≈128 时 w13+w2 ~2.2GB/layer-pass)钉到 step 结束,
        深度方向累计可达数十 GB。loomsidecar 甚至没有 wipe 逻辑,必死。
        显存语义回到 GroupedExpertLinear 头注释的原始设计:tape 不存权重,
        backward 重算。"""
        st = self.store
        if st.kind == 'nvfp4':
            q = self._dequant_nvfp4_b(st.w13, st.s13, st.a13, st.d13, idx)
        else:
            q = self._dequant_mxfp8_b(st.w13, st.s13, idx)
        n, R, K = q.shape
        q = q.reshape(n, R // 2, 2, K).transpose(1, 2).reshape(n, R, K).contiguous()
        return q.to(dtype)

    def dequant_w2_b(self, idx, dtype=torch.bfloat16):
        st = self.store
        if st.kind == 'nvfp4':
            return self._dequant_nvfp4_b(st.w2, st.s2, st.a2, st.d2, idx).to(dtype)
        return self._dequant_mxfp8_b(st.w2, st.s2, idx).to(dtype)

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
        sc_gate = self.mod.act_fn.gate_softcap
        sc_up = self.mod.act_fn.up_softcap

        def _nonlin(gu):
            gate, up = gu.float().chunk(2, dim=-1)
            return (sc_gate(gate) * torch.sigmoid(gate) * sc_up(up)).to(gu.dtype)

        # 2026-12-06 T4 修复:fp32 softcap 链的中间体(sc_gate/sc_up/sigmoid 输出及
        # 乘积,合计 ~5x fp32 gate_up ≈ 150-250MB/firing)此前全部驻留到 backward——
        # 48 个 loop firing 累计 7-12GB,比 dequant 更致命。checkpoint 后只 save
        # bf16 输入 gate_up,backward 重算同一条确定链:数值逐位不变,显存降 ~90%。
        if torch.is_grad_enabled() and xg.requires_grad:
            hmid = torch.utils.checkpoint.checkpoint(_nonlin, gate_up, use_reentrant=False)
        else:
            hmid = _nonlin(gate_up)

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





def log(*a):
    print(*a, flush=True)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """与 HF modeling_inkling2_loop.repeat_kv 语义一致:[B, KV, T, C] -> [B, H, T, C],
    query head h 用 kv-head h//n_rep(同组连续排列,n_rep=G=3)。"""
    batch, num_kv, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv * n_rep, slen, head_dim)


def merge_depth_attention(
    query_states,        # [B, H, T, C]
    key_states,          # [B, KV, T, C] 本层序列键(8 kv heads)
    value_states,        # [B, KV, T, C]
    attention_mask,      # [B, 1, T, T] 或 None,加性 causal 掩码
    scaling: float,
    position_bias,       # [B, H, T, T]
    sinks,               # [B, H, T, 1]
    depth_writers: list,  # [(writer_tag, k[B,KV,T,C], v[B,KV,T,C]), ...] 三角规则收集
    depth_bias,          # [H] per-head 可训练偏置(zero-init)或标量 0
    num_key_value_groups: int,   # G = H/KV
    fixed_depth_offset: float = 0.0,   # 缓冲退火项(设计文档 §6.1),正常为 0
):
    """eager 手动合并 logits 路线(设计文档 §2.1-2):
    logits_seq   = q @ K_seq^T * scaling + position_bias + mask      (原路径逐项复制)
    logits_depth[b,h,t,d] = sum_c q[b,h,t,c] * K_depth_d[b,h,t,c] * scaling
                            + bias0[b,h,t] + depth_bias[h] + fixed_depth_offset
    其中 bias0 = position_bias 的对角线(距离 d=0,设计文档 §1.2 差异1)。
    合并 softmax(cat([logits_seq, logits_depth..., sink], -1)),输出 =
    序列 V 加权和 + sum_d w_depth[d] * V_depth[d]。sink 是零值 logit,只吸收概率质量。

    depth_writers 为空时**精确退化**为 HF eager_attention_forward 的数值路径
    (selftest 里 bitwise 校验),这是"pass 1 行为与 baseline 一致"的关键不变量。

    返回 (attn_output [B, T, H, C], stats dict):
      stats['depth_mass'] [B, H, T] fp32 = softmax 分配给 depth 键的总质量
      stats['n_depth'] = depth 键个数
    """
    B, H, T, C = query_states.shape
    key_states_r = repeat_kv(key_states, num_key_value_groups)      # [B, H, T, C]
    value_states_r = repeat_kv(value_states, num_key_value_groups)  # [B, H, T, C]

    # ---- 序列源 logits,逐项复制 HF eager 路径 ----
    attn_weights = torch.matmul(query_states, key_states_r.transpose(2, 3)) * scaling
    if position_bias is not None:
        attn_weights = attn_weights + position_bias
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # ---- depth 源 logits(设计文档 §2.1-2)----
    depth_logits_list = []
    depth_values_list = []
    if depth_writers:
        # 距离-0 偏置:position_bias 的对角线。q_len==kv_len 的整段前向直接 diagonal;
        # [B, H, T, T] -> [B, H, T]
        bias0 = position_bias.diagonal(dim1=-2, dim2=-1)
        if torch.is_tensor(depth_bias):
            bias_vec = depth_bias.float().view(1, H, 1)             # [1, H, 1] 按 head 广播
        else:
            bias_vec = torch.zeros(1, H, 1, device=query_states.device) + float(depth_bias)
        for _tag, kd, vd in depth_writers:
            kd_r = repeat_kv(kd, num_key_value_groups)              # [B, H, T, C]
            # 逐位置对齐:位置 t 的 query 只点乘各写者**位置 t** 的键(§1.1:只读同 token 位置 t,
            # 不读前缀)。这是最容易错拼成序列维的地方,off-by-one 即因果泄漏(§6.3)。
            dl = (query_states * kd_r).sum(-1) * scaling            # [B, H, T]
            dl = dl + bias0 + bias_vec + fixed_depth_offset
            depth_logits_list.append(dl.unsqueeze(-1))              # [B, H, T, 1]
            depth_values_list.append(repeat_kv(vd, num_key_value_groups))

    # ---- 合并 softmax(§2.1-2):cat([seq, depth..., sink]) 一次性归一 ----
    # HF eager 原本 cat([attn_weights, sinks]) 后 `[..., :-1]` 切回序列权重;
    # 这里 depth 键插在 sink **之前**,三者显式拆开,sink 输出零值、仅吸质量,
    # HF 的 sink 拼接/截断语义不被改动(§1.4 attention sink 共存约束)。
    combined = torch.cat([attn_weights] + depth_logits_list + [sinks], dim=-1).float()
    probs = F.softmax(combined, dim=-1)                             # [B, H, T, T+D+1]
    n_depth = len(depth_writers)
    w_seq = probs[..., :T].to(query_states.dtype)                   # [B, H, T, T]
    w_depth = probs[..., T:T + n_depth]                             # [B, H, T, D] 保留 fp32 统计用

    attn_output = torch.matmul(w_seq, value_states_r)               # [B, H, T, C]
    for i, vdr in enumerate(depth_values_list):
        # w_depth[..., i]: [B, H, T] 标量权重乘**同位置** value,逐位置对齐(§1.1)
        attn_output = attn_output + w_depth[..., i].unsqueeze(-1).to(attn_output.dtype) * vdr

    attn_output = attn_output.transpose(1, 2).contiguous()          # [B, T, H, C]
    stats = {
        'depth_mass': w_depth.sum(-1),                              # [B, H, T]
        'n_depth': n_depth,
    }
    return attn_output, stats


def triangle_writers(depth_store, pass_idx, loop_layer_idx):
    """三角规则收集(设计文档 §1.2 差异3 的泛化规则,N=2 时退化回论文定义):
    pass r 层 l 位置 t 的读者读:
      - 所有已完成 pass(p < r)**全部 12 层**的 depth KV(含同层旧 pass 副本——
        own KV 排除只针对本 pass 本层,§1.1 注释);
      - 当前 pass 更早层(0..l-1)的 depth KV;
      - pass 1(r=0)返回空,行为与 baseline 完全一致。
    depth_store: dict[(pass, loop_layer)] -> (k, v)。输出顺序稳定(先旧 pass 再本 pass),
    保证逐层 depth mass 统计可复现。

    pass 1(0-indexed pass_idx=0)返回空(§2.1-2 明确"pass 1 不注入",§1.1 要求行为与
    baseline 完全一致):论文 Eq.1 仅说 r=1 时 D_prev=∅、未显式排除 D_cur,设计文档此处
    选择了更保守的口径(首 pass 完全原生),leader 如改判论文口径只需删掉下面这个早退。"""
    if pass_idx == 0:
        return []
    writers = []
    for p in range(pass_idx):                       # 已完成 pass 的全部 12 层
        for m in range(NUM_LOOP):
            kv = depth_store.get((p, m))
            if kv is not None:
                writers.append(((p, m), kv[0], kv[1]))
    for m in range(loop_layer_idx):                 # 本 pass 更早层(不含自身)
        kv = depth_store.get((pass_idx, m))
        if kv is not None:
            writers.append(((pass_idx, m), kv[0], kv[1]))
    return writers


class DepthKVPatch:
    """包装 loop core 12 层(物理层 6..17)的 self_attn.forward(设计文档 §2.1):
      1. writer 侧(§2.1-1):k/v 投影完成、cache.update **之前**截获本 firing 新产生的
         (k_new, v_new) [B, KV, T, C],按 (pass_idx, loop_layer_idx) 存入 depth_store。
         截获点必须在 conv+norm 之后(§1.2 差异2b:分布须与序列键一致)。
      2. reader 侧(§2.1-2):按三角规则收集 depth 键,用 merge_depth_attention 手动合并
         logits,不经过 attention_interface(因此 _attn_implementation 必须为 eager
         或等价路径——训练 seq1024/batch4 用 eager 足够,§2.1-2)。
      3. firing 计数器推断 pass:loop 层每 step 触发 NUM_PASSES 次,第 n 次 = pass n,
         与 ctrlgate GateBiasPatch 同款协议;**每 step/每次独立前向开始必须 reset()**
         (风险登记:firing 计数器错位是 ctrlgate 已有坑)。

    pass 0(第一个 loop pass)不写深度键到读者侧、读者集合为空——数学上自动成立,
    实现上 writers 自然为空,数值与 HF eager bitwise 一致。

    depth_bias: tensor [NUM_LOOP, H] 或 None;None = 零偏置(D0 探针语义)。
    annealed_offset: 全局标量加在全部 depth logits 上,缓冲退火用(§6.1),正常为 0。
    inject=False 时整个 patch 退化为纯透传(baseline 对照路径)。
    """

    def __init__(self, text_model, depth_bias=None, inject=True):
        self.inject = inject
        self.depth_bias = depth_bias          # tensor [NUM_LOOP, H] 或 None
        self.annealed_offset = 0.0
        self.wrapped = []                     # (attn_module, orig_forward, counter)
        self.depth_store = {}                 # (pass, loop_layer) -> (k, v)
        self.mass_records = {}                # (pass, loop_layer) -> depth_mass [B,H,T] fp32
        self.capture_stats = True
        layers = text_model.layers
        assert len(layers) >= LOOP_END, f'expected >= {LOOP_END} layers, got {len(layers)}'
        for ll in range(NUM_LOOP):
            attn = layers[LOOP_START + ll].self_attn
            orig = attn.forward
            counter = {'k': 0}

            def make(orig=orig, counter=counter, ll=ll, attn=attn):
                patch = self

                def fwd(hidden_states, attention_mask=None, relative_distance=None,
                        conv_mask=None, cache=None, key_hidden_states=None,
                        value_hidden_states=None, cache_offset=0, **kwargs):
                    pass_idx = counter['k'] % NUM_PASSES
                    counter['k'] += 1

                    if not patch.inject:
                        # 纯透传:完全不截获、不改写,baseline 路径零改动
                        return orig(hidden_states, attention_mask=attention_mask,
                                    relative_distance=relative_distance,
                                    conv_mask=conv_mask, cache=cache,
                                    key_hidden_states=key_hidden_states,
                                    value_hidden_states=value_hidden_states,
                                    cache_offset=cache_offset, **kwargs)

                    # ---- 投影复算(与 orig 相同语义,但要在 cache.update 前截获 k/v)----
                    # full attention 层的 q/k/v 输入 hidden 已被 decoder 层的
                    # attention_input/message_gate 改写,实参原样转发即可,正交(§1.4)。
                    khs = hidden_states if key_hidden_states is None else key_hidden_states
                    vhs = hidden_states if value_hidden_states is None else value_hidden_states
                    query_states = attn.q_proj(hidden_states, kwargs['position_ids'])
                    key_states = attn.k_proj(khs, cache=cache, conv_mask=conv_mask,
                                             cache_offset=cache_offset, **kwargs)
                    value_states = attn.v_proj(vhs, cache=cache, conv_mask=conv_mask,
                                               cache_offset=cache_offset, **kwargs)

                    # writer 捕获(§2.1-1):conv+norm 之后、cache.update 之前。
                    # 不 detach(§2.1-5 open gradients):C 臂 backbone 冻结时 autograd 图
                    # 穿过 depth 键,梯度只流到偏置标量。
                    patch.depth_store[(pass_idx, ll)] = (key_states, value_states)

                    if cache is not None:
                        key_states, value_states = cache.update(
                            key_states, value_states, attn.layer_idx + cache_offset, kwargs=kwargs)

                    # position_bias 延迟到 checkpoint 内计算(见 merge_depth_attention_ckpt
                    # 头注释):省掉每个 loop firing 一份 [B,H,T,T] 的 autograd 驻留。
                    position_bias_fn = lambda: attn.relative_position_bias(
                        hidden_states, relative_distance, kwargs['position_ids'])
                    sinks = attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

                    # ---- reader 收集与手动合并(§2.1-2)----
                    writers = triangle_writers(patch.depth_store, pass_idx, ll)
                    if patch.depth_bias is not None:
                        dbias = patch.depth_bias[ll]                # [H] 本读者层 per-head 偏置
                    else:
                        dbias = torch.zeros(attn.num_heads, dtype=torch.float32,
                                            device=query_states.device)
                    attn_out, stats = merge_depth_attention_ckpt(
                        query_states, key_states, value_states,
                        attention_mask, attn.scaling, position_bias_fn, sinks,
                        writers, dbias, attn.num_key_value_groups,
                        fixed_depth_offset=patch.annealed_offset)
                    if patch.capture_stats and stats['n_depth'] > 0:
                        patch.mass_records[(pass_idx, ll)] = stats['depth_mass'].detach()

                    input_shape = hidden_states.shape[:-1]
                    attn_out = attn_out.reshape(*input_shape, -1).contiguous()
                    attn_out = attn.o_proj(attn_out, hidden_states)
                    return attn_out, None

                return fwd

            attn.forward = make()
            self.wrapped.append((attn, orig, counter))

    def reset(self):
        """每 step/每次独立前向开始调用:计数器归零 + store 重建
        (风险登记:firing 计数器错位、depth_store autograd 图跨 step 泄漏)。"""
        for _, _, c in self.wrapped:
            c['k'] = 0
        self.depth_store = {}
        self.mass_records = {}

    def close(self):
        for attn, orig, _ in self.wrapped:
            attn.forward = orig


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


def merge_depth_attention_ckpt(query_states, key_states, value_states, attention_mask,
                               scaling, position_bias, sinks, depth_writers, depth_bias,
                               num_key_value_groups, fixed_depth_offset=0.0):
    """merge_depth_attention 的梯度检查点包装:seq1024 下 [B,H,T,T] fp32 softmax 输出
    是注入 firing 的最大显存项(bs1 单层 ~400-800MB,30 个下游 firing 累计 >10GB)。
    backward 时重算而非持有——depth bias 的梯度经重算图流回,数学不变。
    仅当确有梯度需求时启用(eval/probe no_grad 下直接跑原函数,零开销)。

    position_bias 传**零参数 callable**(返回 [B,H,T,T] 偏置)而非张量本身:
    2026-12-06 T4 修复——bias 与 attn_weights 同尺寸,若在 checkpoint 外算好传入,
    它作为输入被 checkpoint save 到 backward,每个 loop firing 驻留一份 [B,H,T,T]
    (depthkv b1 s1024 bf16 50MB × 36 firings ≈ 1.8GB)。改为闭包后 bias 只在
    forward/重算时短暂存在;relative_position_bias 是输入的确定函数,数学不变。
    兼容直传张量(自动包闭包,不省显存,仅防旧调用点崩溃)。

    非张量标量与 None mask 走闭包,writer 张量展平成位置参数(torch.utils.checkpoint
    use_reentrant=False 对闭包捕获的非输入张量正确接线,标量/None 不参与梯度)。"""
    if position_bias is not None and not callable(position_bias):
        _pb = position_bias
        position_bias = (lambda: _pb)
    need_grad = torch.is_grad_enabled() and torch.is_tensor(depth_bias) and depth_bias.requires_grad
    if not need_grad:
        return merge_depth_attention(query_states, key_states, value_states, attention_mask,
                                     scaling, position_bias(), sinks, depth_writers, depth_bias,
                                     num_key_value_groups, fixed_depth_offset)

    n_writers = len(depth_writers)

    def fn(q, k, v, sk, dbias, *flat):
        writers = [(depth_writers[i][0], flat[2 * i], flat[2 * i + 1]) for i in range(n_writers)]
        return merge_depth_attention(q, k, v, attention_mask, scaling, position_bias(), sk,
                                     writers, dbias, num_key_value_groups, fixed_depth_offset)

    flat = []
    for _tag, kd, vd in depth_writers:
        flat.extend((kd, vd))
    out, stats = torch.utils.checkpoint.checkpoint(
        fn, query_states, key_states, value_states, sinks, depth_bias,
        *flat, use_reentrant=False)
    return out, stats

# 官方实现对照(2026-12-05,wave61 情报 /tmp/moltpeek/MoLT-main):
# hustvl/MoLT 已开源 MoLT-R/MoLT-KV。libs/mola_triton._depth_merge_fwd 与
# u_molt._joint_attention 证实本实现的 merge 数学与官方同构:逐 token 位置对齐的
# depth slot(q[b,h,t]·K_slot[b,h,t] 标量 logit,同一 softmax 分母,输出 = 序列加权和
# + Σ p_slot·V_slot[t])。一处**刻意的**语义分歧:官方 loop-KV 层序列读 strict(j<t),
# own KV 同位置经 depth slot 进入;本设计(§1.1)序列读 inclusive causal(j<=t)、own KV 不
# 重复注入 depth——总信息通道等价、边界不同,这是设计文档写明的 Inkling 适配口径,不改动。
# 另有官方 depth logits 无位置偏置(Inkling 需 distance-0 bias,§1.2 差异1,架构差异使然)。
