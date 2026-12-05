"""fp8-quantized frozen expert weights for Inkling2Loop training on 80GB cards.

The bf16 experts are 48.9GB of the 52.8GB checkpoint - with training activations
on top they do not fit, and bitsandbytes NF4 never applies to the bare 3D
nn.Parameter expert tensors (only nn.Linear is quantized), so --quant4 silently
fails to shrink the memory footprint that matters.

This module post-processes a loaded model in place:
  - quantizes every experts.gate_up_proj / down_proj to float8_e4m3fn rows
    (per-expert scale), freeing half the backbone memory
  - replaces Inkling2LoopExperts.forward with a vectorized implementation that
    gathers tokens per expert once and dequantizes weights on the fly

Backbone is frozen for graft training, so fp8 requantization of bf16 experts
only affects teacher fidelity (rel err ~1e-2 per weight, acceptable for a
frozen reference signal; recorded as a known degradation).
"""
import torch
import torch.nn.functional as F


def quantize_experts_fp8(model, verbose=True):
    """In-place: replace expert bf16 params with fp8 storage + scales.
    Returns number of expert tensors quantized."""
    inner = model.model if hasattr(model, 'model') else model
    tm = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    n = 0
    for layer in tm.layers:
        experts = layer.mlp.experts
        for name in ('gate_up_proj', 'down_proj'):
            p = getattr(experts, name)
            w = p.detach().data
            E = w.shape[0]
            flat = w.reshape(E, -1)
            scale = flat.abs().amax(dim=1) / 448.0  # e4m3 max
            scale = scale.clamp(min=1e-8)
            q = (flat / scale[:, None]).to(torch.float8_e4m3fn).reshape(w.shape)
            del flat, w
            # swap storage in place: keep the Parameter object so state_dict keys stay stable
            p.data = q
            experts.register_buffer(f'{name}_scale', scale.reshape(E, 1, 1).to(torch.float32))
            n += 1
        # patch forward once per experts module
        experts.forward = _make_fp8_forward(experts)
    if verbose:
        print(f'fp8-experts: quantized {n} tensors', flush=True)
    return n


def _make_fp8_forward(experts):
    def forward(hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=experts.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == experts.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            x = hidden_states[token_idx]
            gq = experts.gate_up_proj[expert_idx]
            gs = experts.gate_up_proj_scale[expert_idx]
            w1 = gq.to(torch.bfloat16) * gs.to(torch.bfloat16)
            h = experts._apply_gate(F.linear(x, w1))
            dq = experts.down_proj[expert_idx]
            ds = experts.down_proj_scale[expert_idx]
            w2 = dq.to(torch.bfloat16) * ds.to(torch.bfloat16)
            h = F.linear(h, w2)
            h = h * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h.to(final.dtype))
        return final.to(hidden_states.dtype)
    return forward
