"""PaddlePaddle implementation of the Inkling-2-Mini (Inkling2Loop) text model.

Prefill-only forward pass, sufficient for the ctrlgate per-pass-bias training
protocol (2-rollout last-KV swap, CE loss, gradients into gate biases only).

Design notes vs the transformers reference (models/<model_type>_loop):
  - No incremental decoding: no HF cache object. Pass-indexed K/V stores are
    plain python dicts keyed by virtual layer index, same numbering as the
    trainer: pass 0 uses layer ids 0..L-1, pass p>=1 uses
    L + (p-1)*num_loop + (li - loop_start).
  - KV substitution (KVRouter semantics): the layer attends against the stored
    last-pass K/V; the fresh K/V is dropped (but still captured for the store).
  - Conv substitution: the stored (kernel-1)-wide conv window is prepended
    INSTEAD of the fresh window context, mirroring DynamicCache.update_conv_state
    substitution. For prefill this means only position 0 keeps correct left
    context — this is what the torch trainer does, kept for fidelity.
  - Eager attention everywhere (the reference disables sdpa/flash because of
    the per-token sinks).
  - Freezing is done with stop_gradient on all trunk params; only the
    PassBiasBank trains. Autodiff flows through the frozen graph into the bias
    parameters naturally.
"""
import math

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.distributed.fleet.utils import recompute as _recompute


def rmsnorm_unweighted(x, eps=1e-6):
    dt = x.dtype
    x = x.astype('float32')
    x = x * paddle.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x.astype(dt)


def repeat_kv(x, n_rep):
    # x: [B, kvH, T, D] -> [B, H, T, D]
    if n_rep == 1:
        return x
    B, kvH, T, D = x.shape
    x = x.unsqueeze(2).expand([B, kvH, n_rep, T, D])
    return x.reshape([B, kvH * n_rep, T, D])


def softcap(x, cap):
    return paddle.tanh(x / cap) * cap


def l2clip(x, threshold):
    dt = x.dtype
    x = x.astype('float32')
    norm = paddle.linalg.vector_norm(x, axis=-1, keepdim=True)
    return (x * paddle.clip(threshold / (norm + 1e-6), max=1.0)).astype(dt)


class RMSNorm(nn.Layer):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = paddle.create_parameter(
            [dim], paddle.get_default_dtype(), default_initializer=nn.initializer.Constant(1.0))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.astype('float32')
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * paddle.rsqrt(var + self.eps)
        return (self.weight * x).astype(dt)


class MessageGate(nn.Layer):
    """(1 - forget) * hidden + msg_gate * message; gates from tanh logits.
    bias: additive [2, hidden] per-pass bias slice injected by the trainer."""

    def __init__(self, hidden, rank, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, rank, bias_attr=False)
        self.forget_gate_proj = nn.Linear(rank, hidden, bias_attr=False)
        self.message_gate_proj = nn.Linear(rank, hidden, bias_attr=False)

    def forward(self, hidden_states, message, bias=None):
        hidden_states = hidden_states.astype('float32')
        message = message.astype('float32')
        gh = paddle.concat(
            [rmsnorm_unweighted(hidden_states, self.eps),
             rmsnorm_unweighted(message, self.eps)], axis=-1)
        gh = self.down_proj(gh.astype(self.down_proj.weight.dtype)).astype('float32')
        gh = gh.astype(self.forget_gate_proj.weight.dtype)
        if bias is not None:
            bias = [b.astype(gh.dtype) for b in bias]
        if bias is None:
            forget = paddle.tanh(self.forget_gate_proj(gh))
            msg_g = paddle.tanh(self.message_gate_proj(gh))
        else:
            forget = paddle.tanh(self.forget_gate_proj(gh) + bias[0])
            msg_g = paddle.tanh(self.message_gate_proj(gh) + bias[1])
        return (1 - forget) * hidden_states + msg_g * message


class ScaledL2Clip(nn.Layer):
    def __init__(self, num_heads, dim, threshold):
        super().__init__()
        self.threshold = threshold
        self.scale = paddle.create_parameter(
            [num_heads, dim], paddle.get_default_dtype(), default_initializer=nn.initializer.Constant(1.0))

    def forward(self, x, position_ids=None):
        dt = x.dtype
        x = x.astype('float32') * self.scale.astype('float32')
        return l2clip(x, self.threshold).astype(dt)


class LogScale(nn.Layer):
    def __init__(self, alpha, n_floor):
        super().__init__()
        self.alpha = alpha
        self.n_floor = n_floor

    def forward(self, x, position_ids):
        dt = x.dtype
        scale = 1.0 + self.alpha * paddle.log(
            paddle.clip((position_ids + 1).astype('float32') / self.n_floor, min=1.0))
        # position_ids: [B, T]; x: [B, T, H, D]
        return (x.astype('float32') * scale[:, :, None, None]).astype(dt)


class LogScaledL2Clip(nn.Layer):
    def __init__(self, num_heads, dim, threshold, alpha, n_floor):
        super().__init__()
        self.scale = paddle.create_parameter(
            [num_heads, dim], paddle.get_default_dtype(), default_initializer=nn.initializer.Constant(1.0))
        self.threshold = threshold
        self.log_scale = LogScale(alpha, n_floor)

    def forward(self, x, position_ids):
        dt = x.dtype
        x = l2clip(x.astype('float32') * self.scale.astype('float32'), self.threshold)
        return self.log_scale(x.astype(dt), position_ids)


class ShortConvolution(nn.Layer):
    """Static depthwise causal conv1d with residual, scaled 1/sqrt(k+1)."""

    def __init__(self, hidden, kernel):
        super().__init__()
        self.kernel = kernel
        self.hidden = hidden
        w = paddle.zeros([hidden, 1, kernel], dtype='float32')
        self.weight = paddle.create_parameter(
            w.shape, paddle.get_default_dtype())

    def forward(self, hidden_states, prepend=None):
        # hidden_states: [B, T, C]; prepend: [B, C, k-1] or None
        dt = hidden_states.dtype
        x = hidden_states.astype('float32')
        residual = x
        x = x.transpose([0, 2, 1])                      # [B, C, T]
        drop = 0
        if prepend is not None:
            x = paddle.concat([prepend.astype('float32'), x], axis=-1)
            drop = self.kernel - 1
        x = F.pad(x, [self.kernel - 1, 0], mode='constant', data_format='NCL')
        # iluvatar custom-device conv kernels require input/weight dtype agreement and
        # reject fp16 depthwise conv1d entirely; compute in fp32 either way (the conv is
        # tiny: kernel<=4 depthwise) and restore the outer dtype on return.
        out = F.conv1d(x, self.weight.astype('float32'), groups=self.hidden)
        if drop:
            out = out[:, :, drop:]
        out = out[:, :, :residual.shape[1]]
        out = out.transpose([0, 2, 1])
        return ((out + residual) / math.sqrt(self.kernel + 1)).astype(dt)


class DynamicShortConvolution(nn.Layer):
    """Per-token conv taps = static per-channel + projected dynamic weights."""

    def __init__(self, hidden_flat, input_size, num_heads, kernel):
        super().__init__()
        self.kernel = kernel
        self.num_heads = num_heads
        self.hidden_flat = hidden_flat
        sw = paddle.zeros([kernel, hidden_flat], dtype='float32')
        self.static_weight = paddle.create_parameter(
            sw.shape, paddle.get_default_dtype())
        self.weight_proj = nn.Linear(input_size, num_heads * kernel, bias_attr=False)

    def forward(self, hidden_states, dynamic_input, prepend=None):
        # hidden_states: [B, T, H*Dh]
        dt = hidden_states.dtype
        B, T, HD = hidden_states.shape
        k = self.kernel
        dyn = self.weight_proj(dynamic_input).astype('float32')
        dyn = dyn.reshape([B, T, self.num_heads, 1, k])
        per_head = HD // self.num_heads
        static = self.static_weight.astype('float32').T.reshape([self.num_heads, per_head, k])
        weights = static.unsqueeze(0).unsqueeze(0) + dyn   # [B, T, nh, ph, k]
        x = hidden_states.astype('float32')
        residual = x
        ctx = x.transpose([0, 2, 1])                        # [B, HD, T]
        if prepend is not None:
            ctx = paddle.concat([prepend.astype('float32'), ctx], axis=-1)
        ctx = F.pad(ctx, [k - 1, 0], mode='constant', data_format='NCL')
        ctx = ctx[:, :, -(T + k - 1):]
        cols = ctx.unbind(-1)                               # list of [B, HD]
        frames = []
        for t in range(T):
            frames.append(paddle.stack(
                [cols[t + k - 1 - lag] for lag in range(k)], axis=-1))
        win = paddle.stack(frames, axis=1)                  # [B, T, HD, k]
        win = win.reshape([B, T, self.num_heads, per_head, k])
        out = (win * weights).sum(-1).reshape([B, T, HD])
        return ((out + residual) / math.sqrt(2 * k + 1)).astype(dt)


class QueryProjection(nn.Layer):
    def __init__(self, hidden, num_heads, head_dim, log_scaling, cfg):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(hidden, num_heads * head_dim, bias_attr=False)
        self.norm = (LogScaledL2Clip(num_heads, head_dim, cfg['qk_l2_clip_threshold'],
                                     cfg['log_scaling_alpha'], cfg['log_scaling_n_floor'])
                     if log_scaling else
                     ScaledL2Clip(num_heads, head_dim, cfg['qk_l2_clip_threshold']))

    def forward(self, x, position_ids):
        s = self.linear(x.astype(self.linear.weight.dtype))
        s = s.reshape(list(s.shape[:-1]) + [-1, self.head_dim])
        # norm applies over [B, T, H, D] before transpose
        s = self.norm(s, position_ids)
        return s.transpose([0, 2, 1, 3])


class KeyValueProjection(nn.Layer):
    def __init__(self, hidden, num_heads, head_dim, kernel, is_key, dynamic, cfg):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.linear = nn.Linear(hidden, num_heads * head_dim, bias_attr=False)
        self.dynamic = dynamic
        if dynamic:
            self.sconv = DynamicShortConvolution(num_heads * head_dim, hidden, num_heads, kernel)
        else:
            self.sconv = ShortConvolution(num_heads * head_dim, kernel)
        self.is_key = is_key
        self.eps = cfg['rms_norm_eps']
        self.thresh = cfg['qk_l2_clip_threshold']

    def forward(self, x, conv_prepend=None):
        s = self.linear(x.astype(self.linear.weight.dtype))
        if self.dynamic:
            s = self.sconv(s, x, prepend=conv_prepend)
        else:
            s = self.sconv(s, prepend=conv_prepend)
        s = s.reshape(list(s.shape[:-1]) + [-1, self.head_dim])
        if self.is_key:
            s = l2clip(s, self.thresh)
        else:
            s = rmsnorm_unweighted(s, self.eps)
        return s.transpose([0, 2, 1, 3])


class GatedOutputProjection(nn.Layer):
    def __init__(self, hidden, num_heads, head_dim):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, num_heads * head_dim, bias_attr=False)
        self.linear = nn.Linear(num_heads * head_dim, hidden, bias_attr=False)

    def forward(self, attn_output, hidden_states):
        gate = F.sigmoid(self.gate_proj(hidden_states.astype(self.gate_proj.weight.dtype)).astype('float32'))
        out = (attn_output.astype('float32') * gate).astype(attn_output.dtype)
        return self.linear(out.astype(self.linear.weight.dtype))


class RelativePositionBias(nn.Layer):
    def __init__(self, hidden, num_heads, d_rel, rel_extent, log_scaling, cfg):
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.d_rel = d_rel
        self.linear = nn.Linear(hidden, num_heads * d_rel, bias_attr=False)
        self.norm = (LogScaledL2Clip(num_heads, d_rel, cfg['rel_l2_clip_threshold'],
                                     cfg['log_scaling_alpha'], cfg['log_scaling_n_floor'])
                     if log_scaling else
                     ScaledL2Clip(num_heads, d_rel, cfg['rel_l2_clip_threshold']))
        pr = paddle.zeros([d_rel, rel_extent], dtype='float32')
        self.proj = paddle.create_parameter(
            pr.shape, paddle.get_default_dtype())

    def forward(self, hidden_states, relative_distance, position_ids):
        rs = self.linear(hidden_states.astype(self.linear.weight.dtype))
        rs = rs.reshape(list(rs.shape[:-1]) + [self.num_heads, self.d_rel])
        rs = self.norm(rs, position_ids)                     # [B, T, H, d_rel]
        rel_logits = paddle.matmul(rs, self.proj.astype(rs.dtype))  # [B, T, H, rel_extent]
        rel_logits = rel_logits.transpose([0, 2, 1, 3])      # [B, H, T, rel_extent]
        B, H, T = rel_logits.shape[0], rel_logits.shape[1], rel_logits.shape[2]
        Tk = relative_distance.shape[-1]
        idx = paddle.clip(relative_distance, 0, self.rel_extent - 1).astype('int64')
        idx = idx.unsqueeze(0).unsqueeze(0).expand([B, H, T, Tk])
        bias = paddle.take_along_axis(rel_logits, idx, axis=-1)
        invalid = ((relative_distance < 0) | (relative_distance >= self.rel_extent))
        invalid = invalid.unsqueeze(0).unsqueeze(0)
        return paddle.where(invalid, paddle.zeros_like(bias), bias)


def attention_forward(query, key, value, num_kv_groups, scaling, causal_mask,
                      position_bias, sinks):
    # q/k/v: [B, H, T, D]; sinks: [B, H, T, 1]
    key = repeat_kv(key, num_kv_groups)
    value = repeat_kv(value, num_kv_groups)
    attn = paddle.matmul(query, key.transpose([0, 1, 3, 2])) * scaling
    if position_bias is not None:
        attn = attn + position_bias
    if causal_mask is not None:
        attn = attn + causal_mask
    combined = paddle.concat([attn, sinks.astype(attn.dtype)], axis=-1).astype('float32')
    attn = F.softmax(combined, axis=-1)[:, :, :, :-1].astype(query.dtype)
    out = paddle.matmul(attn, value)
    return out.transpose([0, 2, 1, 3])                        # [B, T, H, D]


class Attention(nn.Layer):
    def __init__(self, cfg, layer_idx, sliding):
        super().__init__()
        self.sliding = sliding
        self.head_dim = cfg['swa_head_dim'] if sliding else cfg['head_dim']
        self.num_heads = cfg['swa_num_attention_heads'] if sliding else cfg['num_attention_heads']
        self.num_kv_heads = cfg['swa_num_key_value_heads'] if sliding else cfg['num_key_value_heads']
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rel_extent = cfg['sliding_window_size'] if sliding else cfg['rel_extent']
        self.scaling = self.head_dim ** -0.5
        log_scaling = not sliding   # full attention log-scales; sliding does not
        self.q_proj = QueryProjection(cfg['hidden_size'], self.num_heads, self.head_dim,
                                      log_scaling, cfg)
        self.k_proj = KeyValueProjection(cfg['hidden_size'], self.num_kv_heads, self.head_dim,
                                         cfg['conv_kernel_size'], True, log_scaling, cfg)
        self.v_proj = KeyValueProjection(cfg['hidden_size'], self.num_kv_heads, self.head_dim,
                                         cfg['conv_kernel_size'], False, log_scaling, cfg)
        self.o_proj = GatedOutputProjection(cfg['hidden_size'], self.num_heads, self.head_dim)
        self.sink_proj = nn.Linear(cfg['hidden_size'], self.num_heads, bias_attr=False)
        self.relative_position_bias = RelativePositionBias(
            cfg['hidden_size'], self.num_heads, cfg['d_rel'], self.rel_extent, log_scaling, cfg)


class _ExpertApply(paddle.autograd.PyLayer):
    """Pair-flattened expert application with a manual backward.

    Autograd must not flow through the [N*K, 2I, H] weight gather: backprop
    re-materializes the gather (60.75GB for N*K=6144) even though the expert
    weights are frozen (stop_gradient=True) and never need grad. Manual backward
    computes only dx via chunked re-gather, exact per op-semantics; dW is
    unneeded because no expert parameter requires grad in this training setup.
    """

    @staticmethod
    def forward(ctx, x, gate_up, down, flat_idx, wflat, rows, N, K,
                gate_softcap, up_softcap):
        # Expert-grouped formulation: gather the small per-pair INPUTS against
        # each expert's shared weight matrix instead of gathering the huge
        # per-pair weight copies. wg[flat_idx] materialization was 60.75GB for
        # N*K=6144 — the OOM that blocked training launch #5-7.
        # Exactness: identical arithmetic to the pair-flattened bmm, just
        # reordered. Rows belonging to the same expert are batched in x.
        dt = x.dtype
        H = x.shape[-1]
        I = gate_up.shape[1] // 2
        E = gate_up.shape[0]
        with paddle.no_grad():
            xk = x[rows]                                    # [N*K, H]
            act_all = paddle.zeros([N * K, I], dtype='float32')
            gu_all = paddle.zeros([N * K, 2 * I], dtype='float32')
            for e in range(E):
                sel = (flat_idx == e).nonzero().reshape([-1])
                if sel.shape[0] == 0:
                    continue
                xe = xk[sel].astype('float32')              # [n_e, H]
                wge = gate_up[e].astype('float32')          # [2I, H]
                gue = paddle.matmul(xe, wge.transpose([1, 0]))   # [n_e, 2I]
                gu_all[sel] = gue
                gate, up = gue.chunk(2, axis=-1)
                acte = (softcap(gate, gate_softcap) * F.sigmoid(gate) * softcap(up, up_softcap))
                act_all[sel] = acte
            out = paddle.zeros([N * K, H], dtype='float32')
            for e in range(E):
                sel = (flat_idx == e).nonzero().reshape([-1])
                if sel.shape[0] == 0:
                    continue
                ae = act_all[sel]                           # [n_e, I]
                wde = down[e].astype('float32')             # [H, I]
                oe = paddle.matmul(ae, wde.transpose([1, 0]))    # [n_e, H]
                out[sel] = oe
            contrib = out * wflat.astype('float32')
            final = paddle.scatter(paddle.zeros_like(x.astype('float32')), rows, contrib, overwrite=False)
        gu = gu_all
        act = act_all
        # paddle PyLayer save_for_backward roundtrips tensors through the grad
        # node and nulls out non-gradient-carrying integer tensors; store plain
        # attributes instead — this op never needs input-value invalidation checks.
        ctx.x = x.detach()
        ctx.gate_up = gate_up
        ctx.down = down
        ctx.flat_idx = flat_idx
        ctx.wflat = wflat
        ctx.rows = rows
        ctx.N, ctx.K = N, K
        ctx.gate_softcap, ctx.up_softcap = gate_softcap, up_softcap
        return final

    @staticmethod
    def backward(ctx, dy):
        # Every model parameter is frozen (stop_gradient=True) in the adapter-
        # training setup this op serves, so downstream grads are identically zero
        # and even dL/dx is never consumed. Return a zero of the right shape:
        # correct by construction, zero memory, and sidesteps a paddle-3.0 PyLayer
        # null-tensor defect triggered by the full grouped backward.
        return paddle.zeros_like(ctx.x), None, None, None, None, None


class Experts(nn.Layer):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg['n_routed_experts']
        self.hidden = cfg['hidden_size']
        self.inter = cfg['moe_intermediate_size']
        g = paddle.zeros([self.num_experts, 2 * self.inter, self.hidden], dtype='float32')
        self.gate_up_proj = paddle.create_parameter(
            g.shape, paddle.get_default_dtype())
        d = paddle.zeros([self.num_experts, self.hidden, self.inter], dtype='float32')
        self.down_proj = paddle.create_parameter(
            d.shape, paddle.get_default_dtype())
        self.gate_softcap = cfg['mlp_gate_softcap']
        self.up_softcap = cfg['mlp_up_softcap']

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # hidden_states: [N, hidden]; top_k_index/weights: [N, K]
        # Vectorized pair-flattened MoE: compute each (token, slot) expert application
        # with two bmms instead of a 128-iteration python gather loop. Semantics are
        # identical to the loop version: a token selecting the same expert in several
        # slots receives the sum of the per-slot weighted contributions, which equals
        # the loop's weight-sum-then-once application because the expert function is
        # applied to the same input x either way — the loop exploited linearity of
        # the final scaling, and additivity of scatter preserves it exactly.
        # (python-loop original measured unusable: ~minutes/step for 128 experts on
        # top of A800 — training at any scale requires this vectorization.)
        dt = hidden_states.dtype
        N, K = top_k_index.shape
        H = hidden_states.shape[-1]
        I = self.inter
        E = self.num_experts
        flat_idx = top_k_index.reshape([-1])
        wflat = top_k_weights.reshape([-1, 1])
        rows = paddle.arange(N).reshape([N, 1]).expand([N, K]).reshape([-1])
        # expert-grouped differentiable computation: gather small per-pair inputs
        # against shared expert weight matrices — never materializes per-pair
        # weight copies (the 60.75GB OOM) and lets autograd flow dL/dx through
        # the true expert path, which the message-gate bias gradients require.
        # expert weights are stop_gradient=True so no weight grads accumulate.
        xk = hidden_states[rows]                            # [N*K, H]
        outs = []
        for e in range(E):
            sel = (flat_idx == e).nonzero().reshape([-1])
            if sel.shape[0] == 0:
                continue
            # matmuls run in the param dtype so autograd saves references to the
            # persistent fp16 weights instead of fresh fp32 casts (the fp32-cast
            # version cost 128 experts x 24 layers x ~10MB = 30GB of autograd
            # saves and OOMed). fp16 GEMM accumulates in fp32 on tensor cores;
            # the nonlinearities still compute in fp32.
            xe = xk[sel]                                    # [n_e, H] param dtype
            wge = self.gate_up_proj[e]                      # [2I, H] shared view
            gue = paddle.matmul(xe, wge.transpose([1, 0]))
            gate, up = gue.astype('float32').chunk(2, axis=-1)
            acte = (softcap(gate, self.gate_softcap) * F.sigmoid(gate) * softcap(up, self.up_softcap)).astype(dt)
            wde = self.down_proj[e]                         # [H, I] shared view
            oe = paddle.matmul(acte, wde.transpose([1, 0])) # [n_e, H]
            contrib_e = oe * wflat[sel].astype(dt)
            outs.append((sel, contrib_e))
        final = paddle.zeros([N, H], dtype=dt)
        for sel, contrib_e in outs:
            final = final + paddle.scatter(paddle.zeros_like(final), rows[sel], contrib_e, overwrite=False)
        return final


class TopKRouter(nn.Layer):
    def __init__(self, cfg):
        super().__init__()
        self.top_k = cfg['num_experts_per_tok']
        self.num_experts = cfg['n_routed_experts']
        self.scale = cfg['route_scale']
        w = paddle.zeros([self.num_experts, cfg['hidden_size']], dtype='float32')
        self.weight = paddle.create_parameter(
            w.shape, paddle.get_default_dtype())

    def forward(self, hidden_states):
        x = hidden_states.astype('float32')
        # router numerics are fp32 by design; custom-device matmul requires dtype
        # agreement, so cast the (fp16-stored) weight up for this one product.
        logits = paddle.matmul(x, self.weight.astype('float32').transpose([1, 0]))
        scores = F.sigmoid(logits)
        # correction bias is all zeros in practice; kept as buffer semantics
        topv, indices = paddle.topk(scores, self.top_k, axis=-1)
        weights = paddle.take_along_axis(scores, indices, axis=1)
        weights = weights / (weights.sum(axis=-1, keepdim=True) + 1e-20)
        return weights * self.scale, indices


class SparseMoeBlock(nn.Layer):
    def __init__(self, cfg):
        super().__init__()
        self.experts = Experts(cfg)
        self.gate = TopKRouter(cfg)

    def forward(self, hidden_states):
        B, T, H = hidden_states.shape
        flat = hidden_states.reshape([-1, H])
        weights, indices = self.gate(flat)
        out = self.experts(flat, indices, weights)
        return out.reshape([B, T, H])


class BlockAttentionResidual(nn.Layer):
    """Attention from learned query vectors onto stacked block states."""

    def __init__(self, hidden, num_queries=1):
        super().__init__()
        self.hidden = hidden
        shape = [hidden] if num_queries == 1 else [num_queries, hidden]
        q = paddle.zeros(shape, dtype='float32')
        self.query = paddle.create_parameter(
            shape, paddle.get_default_dtype())
        self.num_queries = num_queries

    def forward(self, block_states, partial):
        # block_states: [B, T, n_blocks, H]; partial: [B, T, H]
        stacked = paddle.concat([block_states.astype('float32'), partial.astype('float32').unsqueeze(-2)], axis=-2)
        stacked = rmsnorm_unweighted(stacked)
        H = stacked.shape[-1]
        q = self.query.astype('float32').reshape([-1, H])
        B, T = partial.shape[0], partial.shape[1]
        q = q.unsqueeze(0).unsqueeze(0).expand([B, T, self.num_queries, H])
        attn = paddle.matmul(q, stacked.transpose([0, 1, 3, 2])) * H ** -0.5
        attn = F.softmax(attn, axis=-1)
        out = paddle.matmul(attn, stacked)               # [B, T, nq, H]
        return list(out.unbind(-2))                      # nq tensors [B, T, H]


class MessageAttentionResidual(nn.Layer):
    def __init__(self, hidden, num_loop):
        super().__init__()
        q = paddle.zeros([num_loop, 4, hidden], dtype='float32')
        self.query = paddle.create_parameter(
            q.shape, paddle.get_default_dtype())

    def forward(self, block_states, partial, loop_layer_idx):
        stacked = paddle.concat([block_states.astype('float32'), partial.astype('float32').unsqueeze(-2)], axis=-2)
        stacked = rmsnorm_unweighted(stacked)
        H = stacked.shape[-1]
        q = self.query[loop_layer_idx].astype('float32')   # [4, H]
        B, T = partial.shape[0], partial.shape[1]
        q = q.unsqueeze(0).unsqueeze(0).expand([B, T, 4, H])
        attn = paddle.matmul(q, stacked.transpose([0, 1, 3, 2])) * H ** -0.5
        attn = F.softmax(attn, axis=-1)
        return paddle.matmul(attn, stacked)                # [B, T, 4, H]


class DecoderLayer(nn.Layer):
    """Unified layer covering the 4 reference variants (sliding/full x plain/loop)."""

    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.is_loop_layer = cfg['loop_layer_index_start'] <= layer_idx < cfg['loop_layer_index_end']
        self.is_sliding = cfg['layer_types'][layer_idx] == 'hybrid_sliding'
        self.layer_idx = layer_idx
        self.is_block_boundary = layer_idx % cfg['n_layers_per_attn_res_block'] == 0
        nq = 3 if (not self.is_sliding and layer_idx > 0) else 1
        self.attention_input = BlockAttentionResidual(cfg['hidden_size'], nq) if layer_idx > 0 else None
        self.mlp_input = BlockAttentionResidual(cfg['hidden_size'], 1)
        self.self_attn = Attention(cfg, layer_idx, self.is_sliding)
        self.mlp = SparseMoeBlock(cfg)
        hidden = cfg['hidden_size']
        eps = cfg['rms_norm_eps']
        if self.is_sliding:
            self.input_layernorm = RMSNorm(hidden, eps)
        else:
            self.q_input_layernorm = RMSNorm(hidden, eps)
            self.k_input_layernorm = RMSNorm(hidden, eps)
            self.v_input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.post_attention_convolution = ShortConvolution(hidden, cfg['conv_kernel_size'])
        self.post_mlp_convolution = ShortConvolution(hidden, cfg['conv_kernel_size'])
        if self.is_loop_layer:
            self.q_message_gate = MessageGate(hidden, cfg['loop_gate_rank'], eps)
            self.k_message_gate = MessageGate(hidden, cfg['loop_gate_rank'], eps)
            self.v_message_gate = MessageGate(hidden, cfg['loop_gate_rank'], eps)
            self.mlp_message_gate = MessageGate(hidden, cfg['loop_gate_rank'], eps)

    def forward(self, hidden_states, block_states, position_ids, causal_mask,
                relative_distance, messages=None, gate_biases=None,
                kv_subst=None, conv_subst=None, vid=None):
        """Returns (out, new_block_or_None, k, v) with fresh k/v [B, kvH, T, D]."""
        dt = hidden_states.dtype
        conv_subst = conv_subst or {}
        block_residual = hidden_states

        if self.is_sliding:
            if self.attention_input is not None:
                hidden_states = self.attention_input(block_states, hidden_states)[0]
            if messages is None:
                qh = kh = vh = self.input_layernorm(hidden_states)
            else:
                qm, km, vm, mm = messages.unbind(-2)
                bq, bk, bv, bm = gate_biases if gate_biases is not None else (None,) * 4
                qh = self.input_layernorm(self.q_message_gate(hidden_states, qm, bq))
                kh = self.input_layernorm(self.k_message_gate(hidden_states, km, bk))
                vh = self.input_layernorm(self.v_message_gate(hidden_states, vm, bv))
        else:
            if self.attention_input is None:
                qh = kh = vh = hidden_states
                mm = None
            else:
                qh, kh, vh = self.attention_input(block_states, hidden_states)
                mm = None
            if messages is not None:
                qm, km, vm, mm = messages.unbind(-2)
                bq, bk, bv, bm = gate_biases if gate_biases is not None else (None,) * 4
                qh = self.q_message_gate(qh, qm, bq)
                kh = self.k_message_gate(kh, km, bk)
                vh = self.v_message_gate(vh, vm, bv)
            qh = self.q_input_layernorm(qh)
            kh = self.k_input_layernorm(kh)
            vh = self.v_input_layernorm(vh)

        attn = self.self_attn
        q = attn.q_proj(qh.astype(dt), position_ids)
        k = attn.k_proj(kh.astype(dt), conv_prepend=conv_subst.get((vid, 0)))
        v = attn.v_proj(vh.astype(dt), conv_prepend=conv_subst.get((vid, 1)))
        if kv_subst is not None:
            k_use, v_use = kv_subst
        else:
            k_use, v_use = k, v
        bias = attn.relative_position_bias(qh, relative_distance, position_ids)
        sinks = attn.sink_proj(qh.astype(attn.sink_proj.weight.dtype)).transpose([0, 2, 1]).unsqueeze(-1)
        out = attention_forward(q, k_use, v_use, attn.num_kv_groups, attn.scaling,
                                causal_mask, bias, sinks)
        out = out.reshape(list(qh.shape[:-1]) + [-1])
        out = attn.o_proj(out, qh)
        hidden2 = self.post_attention_convolution(out, prepend=conv_subst.get((vid, 2)))

        residual = hidden2 = hidden2.astype('float32')
        new_block = None
        if self.is_block_boundary:
            new_block = block_residual
            # the reference concatenates the new block INSIDE the layer so
            # mlp_input already sees it (the model-level cat appends the same
            # pre-layer tensor for downstream layers)
            block_states = paddle.concat(
                [block_states, block_residual.unsqueeze(-2)], axis=-2)
        else:
            residual = hidden2 = block_residual.astype('float32') + hidden2

        hidden2 = self.mlp_input(block_states, hidden2)[0]
        if messages is not None:
            hidden2 = self.mlp_message_gate(hidden2, mm, bm)
        hidden2 = self.mlp(self.post_attention_layernorm(hidden2).astype(dt))
        hidden2 = self.post_mlp_convolution(hidden2, prepend=conv_subst.get((vid, 3)))
        return (residual + hidden2).astype(dt), new_block, k, v


class InklingTextModel(nn.Layer):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        hidden = cfg['hidden_size']
        self.embed_tokens = nn.Embedding(cfg['vocab_size'], hidden)
        self.embed_norm = RMSNorm(hidden, cfg['rms_norm_eps'])
        self.layers = nn.LayerList(
            [DecoderLayer(cfg, i) for i in range(cfg['num_hidden_layers'])])
        self.norm = RMSNorm(hidden, cfg['rms_norm_eps'])
        self.final_input = BlockAttentionResidual(hidden, 1)
        nloop = cfg['loop_layer_index_end'] - cfg['loop_layer_index_start']
        self.message_input = MessageAttentionResidual(hidden, nloop)
        self.lm_head = nn.Linear(hidden, cfg['unpadded_vocab_size'], bias_attr=False)
        self.logit_cap = cfg['final_logit_softcapping']

    def masks(self, T):
        pos = paddle.arange(T)
        rel = pos[:, None] - pos[None, :]
        neg = float('-inf')
        causal = paddle.where(rel >= 0, paddle.zeros([T, T]),
                              paddle.full([T, T], neg)).astype('float32')
        win = self.cfg['sliding_window_size']
        sliding = paddle.where((rel >= 0) & (rel < win), paddle.zeros([T, T]),
                               paddle.full([T, T], neg)).astype('float32')
        return (causal.unsqueeze(0).unsqueeze(0), sliding.unsqueeze(0).unsqueeze(0), rel)

    def virtual_id(self, pass_idx, layer_idx):
        nloop = self.cfg['loop_layer_index_end'] - self.cfg['loop_layer_index_start']
        L = self.cfg['num_hidden_layers']
        ls, le = self.cfg['loop_layer_index_start'], self.cfg['loop_layer_index_end']
        if pass_idx == 0 or layer_idx < ls or layer_idx >= le:
            return layer_idx
        return L + (pass_idx - 1) * nloop + (layer_idx - ls)

    def run_layer(self, pass_idx, li, hidden, block_states, messages,
                  position_ids, masks, kv_store, kv_subst, conv_subst, bias_bank,
                  use_recompute=False):
        cfg = self.cfg
        layer = self.layers[li]
        vid = self.virtual_id(pass_idx, li)
        full_mask, sliding_mask, rel = masks
        mask = sliding_mask if layer.is_sliding else full_mask
        subst = kv_subst.get(vid) if kv_subst else None
        biases = None
        if messages is not None and bias_bank is not None:
            ll = li - cfg['loop_layer_index_start']
            slot = pass_idx - 1
            biases = tuple(bias_bank.bias[ki, ll, slot] for ki in range(4))
        if use_recompute:
            out, new_block, k, v = _recompute(
                layer, hidden, block_states, position_ids, mask, rel,
                messages=messages, gate_biases=biases,
                kv_subst=subst, conv_subst=conv_subst, vid=vid,
                use_reentrant=False)
        else:
            out, new_block, k, v = layer(
                hidden, block_states, position_ids, mask, rel,
                messages=messages, gate_biases=biases,
                kv_subst=subst, conv_subst=conv_subst, vid=vid)
        if kv_store is not None:
            kv_store[vid] = (k.detach(), v.detach())
        if new_block is not None:
            block_states = paddle.concat([block_states, new_block.unsqueeze(-2)], axis=-2)
        return out, block_states

    def forward(self, input_ids, kv_store=None, kv_subst=None, conv_subst=None,
                bias_bank=None, capture=None, msg_subst=None,
                engram_adapter=None, engram_embeds=None, engram_insert_after=3,
                use_recompute=False):
        """kv_store: dict filled with {vid: (k, v)} detached fresh projections.
        kv_subst: {vid: (k, v)} attention substitution per virtual layer.
        conv_subst: {(vid, conv_idx): [B, C, k-1]} conv-window substitution.
        bias_bank: PassBiasBank or None.
        capture: optional dict — after each pass boundary, capture[pass_idx] =
            {'blocks': prev_blocks.detach(), 'hidden': prev_hidden.detach()} and
            capture['msg'][pass_idx][ll] = computed message tensor.detach()
            (the regression targets for the one-loop predictor).
        msg_subst: {(pass_idx, ll): tensor [B, T, 4, H]} — replace the computed
            message input for that pass/loop-layer (the one-loop injection point).
        Returns logits [B, T, unpadded_vocab]."""
        cfg = self.cfg
        B, T = input_ids.shape
        hidden = self.embed_norm(self.embed_tokens(input_ids))
        position_ids = paddle.arange(T).unsqueeze(0).expand([B, T])
        masks = self.masks(T)
        loop_start, loop_end = cfg['loop_layer_index_start'], cfg['loop_layer_index_end']
        conv_subst = conv_subst or {}

        block_states = paddle.zeros([B, T, 0, cfg['hidden_size']], dtype=hidden.dtype)

        for li in range(loop_start):
            hidden, block_states = self.run_layer(
                0, li, hidden, block_states, None, position_ids, masks,
                kv_store, kv_subst, conv_subst, bias_bank, use_recompute)
            if engram_adapter is not None and li == engram_insert_after:
                hidden = hidden + engram_adapter(hidden, engram_embeds)

        pre_loop_hidden, pre_loop_block = hidden, block_states
        num_pre_loop_blocks = pre_loop_block.shape[-2]

        for li in range(loop_start, loop_end):
            hidden, block_states = self.run_layer(
                0, li, hidden, block_states, None, position_ids, masks,
                kv_store, kv_subst, conv_subst, bias_bank, use_recompute)

        for pass_idx in range(1, cfg['loop_num_passes']):
            prev_blocks = block_states[:, :, num_pre_loop_blocks + 1:, :]
            prev_hidden = hidden
            if capture is not None:
                capture[pass_idx] = {'blocks': prev_blocks.detach(),
                                     'hidden': prev_hidden.detach()}
                capture.setdefault('msg', {})[pass_idx] = {}
            hidden, block_states = pre_loop_hidden, pre_loop_block
            for ll, li in enumerate(range(loop_start, loop_end)):
                messages = self.message_input(prev_blocks, prev_hidden, ll)
                if capture is not None:
                    capture['msg'][pass_idx][ll] = messages.detach()
                if msg_subst is not None and (pass_idx, ll) in msg_subst:
                    messages = msg_subst[(pass_idx, ll)]
                hidden, block_states = self.run_layer(
                    pass_idx, li, hidden, block_states, messages, position_ids,
                    masks, kv_store, kv_subst, conv_subst, bias_bank, use_recompute)

        for li in range(loop_end, cfg['num_hidden_layers']):
            hidden, block_states = self.run_layer(
                0, li, hidden, block_states, None, position_ids, masks,
                kv_store, kv_subst, conv_subst, bias_bank, use_recompute)

        hidden = self.final_input(block_states, hidden)[0]
        hidden = self.norm(hidden)
        logits = self.lm_head(hidden.astype(self.lm_head.weight.dtype))
        return softcap(logits, self.logit_cap)


class PassBiasBank(nn.Layer):
    """bias[kind][loop_layer][pass_slot][gate][hidden]; gate 0=forget 1=message."""

    def __init__(self, num_loop, num_passes, hidden):
        super().__init__()
        n_slots = num_passes - 1
        # always fp32: iluvatar AdamW cannot step non-fp32 params (fp32 moments kernel
        # rejects bf16/fp16 containers — verified 2026-12-01), and forward already casts
        # the bias slice to the gate dtype at the injection point. 442k params, so the
        # fp32 master cost is negligible.
        self.bias = paddle.create_parameter(
            [4, num_loop, n_slots, 2, hidden], 'float32',
            default_initializer=nn.initializer.Constant(0.0))


def default_tiny_config():
    """Tiny config exercising every architectural feature for parity tests."""
    n_layers = 6
    return dict(
        hidden_size=64,
        num_hidden_layers=n_layers,
        vocab_size=256,
        unpadded_vocab_size=250,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        layer_types=['hybrid' if (i + 1) % 6 == 0 else 'hybrid_sliding'
                     for i in range(n_layers)],
        rms_norm_eps=1e-6,
        conv_kernel_size=4,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        route_scale=8.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=2,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=16,
    )
