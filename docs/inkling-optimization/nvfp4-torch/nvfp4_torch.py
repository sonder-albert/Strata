"""On-the-fly dequant forward for Inkling-2-Mini NVFP4/MXFP8 experts (frozen backbone training).

Format (ground truth = transformers 5.24.1 core_model_loading.Inkling2LoopDequantizeExperts):
  NVFP4 (layers 0-19): weight U8 packed nibbles [E, rows, cols/2]; even element = LOW nibble,
      odd element = HIGH nibble; scale F8_E4M3 per 16 values [E, rows, cols/16];
      per-expert factor = amax / outer_scale_denominator.
      w = e2m1(nibble) * scale.float() * (amax/denom)
  MXFP8 (layers 20-23): weight F8_E4M3 [E, rows, cols]; scale U8 per 32 values;
      w = fp8.float() * 2 ** (scale - 127)
  w13 -> gate_up_proj after Interleave(dim=1): logical even rows = gate, odd rows = up.

Memory model: packed tensors stay in CPU pinned memory (~15.7 GB total, system RAM 28 GB).
The LLM dense trunk (3.2 GB) + vision tower are dropped/kept per integration; experts stream
per layer through a small GPU ring cache. Expert params are frozen and do not require grad,
so no weight tensor ever enters the autograd graph - only activations do.
"""
import torch
import torch.nn.functional as F

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

# byte -> (lo_value, hi_value) LUT, exactly the reference construction
_byte = torch.arange(256, dtype=torch.int64)
_e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32)
BYTE_TO_VALUES = torch.stack((_e2m1[_byte & 0xF], _e2m1[_byte >> 4]), dim=-1)  # [256, 2] fp32


def dequant_nvfp4(weight_u8, scale_f8, amax_f32, denom_f32, out_dtype=torch.float32, device=None):
    """weight_u8 [E, rows, cols/2] packed nvfp4; scale_f8 [E, rows, cols/16] float8_e4m3fn;
    amax_f32 [E]; denom scalar. Returns [E, rows, cols] in out_dtype.
    Vectorized pure-torch; matches Inkling2LoopDequantizeExperts bit-for-bit in fp32.
    """
    if device is not None:
        weight_u8 = weight_u8.to(device, non_blocking=True)
        scale_f8 = scale_f8.to(device, non_blocking=True)
        amax_f32 = amax_f32.to(device, non_blocking=True)
        denom_f32 = denom_f32.to(device, non_blocking=True) if torch.is_tensor(denom_f32) else denom_f32
    lut = BYTE_TO_VALUES.to(weight_u8.device)
    codes = weight_u8.long()                          # [E, rows, cols/2]
    vals = lut[codes]                                 # [E, rows, cols/2, 2]
    E, rows, half = vals.shape[:3]
    vals = vals.reshape(E, rows, half * 2)            # even=lo nibble, odd=hi nibble
    cols = half * 2
    blk = scale_f8.float()                            # [E, rows, cols/16]
    vals = vals.view(E, rows, cols // 16, 16) * blk[..., None]
    factor = amax_f32.float() / float(denom_f32) if not torch.is_tensor(denom_f32) else amax_f32.float() / denom_f32.float()
    vals = vals * factor.view(E, 1, 1, 1)
    return vals.reshape(E, rows, cols).to(out_dtype)


def dequant_mxfp8(weight_f8, scale_u8, out_dtype=torch.float32, device=None):
    """weight_f8 [E, rows, cols] float8_e4m3fn; scale_u8 [E, rows, cols/32] uint8 exponent.
    w = fp8.float() * 2**(scale - 127). Matches reference."""
    if device is not None:
        weight_f8 = weight_f8.to(device, non_blocking=True)
        scale_u8 = scale_u8.to(device, non_blocking=True)
    vals = weight_f8.float()                          # [E, rows, cols]
    E, rows, cols = vals.shape
    blk = torch.exp2(scale_u8.float() - 127.0)        # [E, rows, cols/32]
    vals = vals.view(E, rows, cols // 32, 32) * blk[..., None]
    return vals.reshape(E, rows, cols).to(out_dtype)


def interleave_gate_up(w13):
    """WRONG PERMUTATION — do not use for runtime gate_up_proj (2026-12-02 finding).

    The checkpoint's w13 rows are interleaved (even = gate, odd = up), and
    transformers' Interleave(dim=1) conversion DE-interleaves them into
    gate-first layout: runtime row r <- ckpt row 2r (r < inter), row inter+r <-
    ckpt row 2r+1. This function re-interleaves instead, scrambling gate/up
    rows — feeding its output to SwiGLU pairs wrong rows and produces garbage
    logits (no "Paris", ppl 325). Proven by zero-memory capture of the true
    transformers post-Interleave param (refconvert_L0_gateup_postinterleave.pt);
    the correct de-interleave is stream_teacher.dequant_layer_to. Kept here
    only because GPU-side consumers may depend on its exact behavior; the
    "verified" claim in the original docstring covered the raw dequant math,
    never this permutation.

    w13 [E, 2*inter, hid] in checkpoint order -> gate_up_proj layout:
    row 2i <- w13 row i (gate), row 2i+1 <- w13 row inter+i (up)."""
    E, two_i, hid = w13.shape
    inter = two_i // 2
    gate, up = w13[:, :inter], w13[:, inter:]
    out = torch.stack((gate, up), dim=2)              # [E, inter, 2, hid]
    return out.reshape(E, two_i, hid)


class PackedExpertLayer:
    """CPU-pinned packed weights of one MoE layer; streams dequantized bf16 to GPU."""

    def __init__(self, st, layer_idx, pin=True):
        p = f'model.llm.layers.{layer_idx}.mlp.experts'
        self.layer_idx = layer_idx
        self.is_nvfp4 = layer_idx < 20
        self.w13 = st.get_tensor(p + '.w13_weight')
        self.w13_scale = st.get_tensor(p + '.w13_weight_scale')
        self.w2 = st.get_tensor(p + '.w2_weight')
        self.w2_scale = st.get_tensor(p + '.w2_weight_scale')
        if self.is_nvfp4:
            self.w13_amax = st.get_tensor(p + '.w13_weight_amax')
            self.w2_amax = st.get_tensor(p + '.w2_weight_amax')
            self.w13_denom = st.get_tensor(p + '.w13_weight_outer_scale_denominator')
            self.w2_denom = st.get_tensor(p + '.w2_weight_outer_scale_denominator')
        if pin:
            for t in self.tensors():
                if t.device.type == 'cpu' and t.is_contiguous():
                    try:
                        t.pin_memory()
                    except RuntimeError:
                        pass

    def tensors(self):
        ts = [self.w13, self.w13_scale, self.w2, self.w2_scale]
        if self.is_nvfp4:
            ts += [self.w13_amax, self.w2_amax]
        return ts

    def cpu_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors())

    def dequant_to(self, device, dtype=torch.bfloat16):
        """Full-layer dequant on GPU. Returns (gate_up [E, 2*inter, hid], down [E, hid, inter])."""
        if self.is_nvfp4:
            w13 = dequant_nvfp4(self.w13, self.w13_scale, self.w13_amax, self.w13_denom,
                                out_dtype=dtype, device=device)
            w2 = dequant_nvfp4(self.w2, self.w2_scale, self.w2_amax, self.w2_denom,
                               out_dtype=dtype, device=device)
        else:
            w13 = dequant_mxfp8(self.w13, self.w13_scale, out_dtype=dtype, device=device)
            w2 = dequant_mxfp8(self.w2, self.w2_scale, out_dtype=dtype, device=device)
        return interleave_gate_up(w13.contiguous()), w2


class ExpertLayerCache:
    """Ring cache of dequantized bf16 expert weights on GPU, per layer execution.

    capacity layers at a time; hit = reuse, miss = H2D + dequant. Pass-2/3 of loop
    layers hit in the ring when capacity spans the loop span.
    """

    def __init__(self, packed_layers, device, capacity=2, dtype=torch.bfloat16):
        self.packed = packed_layers          # dict layer_idx -> PackedExpertLayer
        self.device = device
        self.capacity = capacity
        self.dtype = dtype
        self.cache = {}                      # layer_idx -> (gate_up, down)
        self.order = []
        self.stats = {'hit': 0, 'miss': 0, 'bytes_h2d': 0}

    def get(self, layer_idx):
        if layer_idx in self.cache:
            self.stats['hit'] += 1
            self.order.remove(layer_idx)
            self.order.append(layer_idx)
            return self.cache[layer_idx]
        self.stats['miss'] += 1
        pl = self.packed[layer_idx]
        gate_up, down = pl.dequant_to(self.device, self.dtype)
        self.stats['bytes_h2d'] += pl.cpu_bytes()
        self.cache[layer_idx] = (gate_up, down)
        self.order.append(layer_idx)
        while len(self.order) > self.capacity:
            victim = self.order.pop(0)
            if victim in self.cache and victim != layer_idx:
                del self.cache[victim]
        return self.cache[layer_idx]

    def clear(self):
        self.cache.clear()
        self.order.clear()


def moe_forward_streaming(moe_block, hidden_states, cache, layer_idx):
    """Drop-in replacement for Inkling2LoopSparseMoeBlock.forward using the streaming cache.

    Bitwise contract with the reference implementation: per-expert loop in hit order,
    fp32 accumulation, softcapped SwiGLU, routing-weight multiply after down proj.
    Only difference: weights come from the dequant ring instead of parameters.
    Expert weights require no grad (frozen) -> autograd tracks activations only.
    """
    experts = moe_block.experts
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hs = hidden_states.view(-1, hidden_dim)
    _, routing_weights, selected_experts = moe_block.gate(hs)
    gate_up_all, down_all = cache.get(layer_idx)

    top_k_index = selected_experts
    top_k_weights = routing_weights
    final_hidden_states = torch.zeros_like(hs, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=experts.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == experts.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hs[token_idx]
        w1 = gate_up_all[expert_idx]
        w2 = down_all[expert_idx]
        current_hidden_states = experts._apply_gate(F.linear(current_state, w1))
        current_hidden_states = F.linear(current_hidden_states, w2)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    out = final_hidden_states.to(hs.dtype)
    return out.reshape(batch_size, sequence_length, hidden_dim)
