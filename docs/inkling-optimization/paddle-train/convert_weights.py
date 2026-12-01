"""Weight conversion: torch state_dict naming -> paddle InklingTextModel param dict.

The paddle module deliberately mirrors the torch module tree names, so this is
mostly name-preserving with transposes where the frameworks disagree:
  - all nn.Linear weights [out, in] -> [in, out]
  - conv1d weights [C, 1, k] are already [out_ch, in_per_group, k] in both.
Direct parameter shapes (experts 3D, router weight, scales, queries) are copies.

`convert_state_dict` takes a flat torch state_dict (keys prefixed with `model.`
for trunk tensors, `lm_head.` for the head) and returns {paddle_name: ndarray}.
"""
import numpy as np

LINEAR_SUFFIXES = ('.linear.weight', '.down_proj.weight', '.forget_gate_proj.weight',
                   '.message_gate_proj.weight', '.weight_proj.weight',
                   '.gate_proj.weight', '.sink_proj.weight')


def convert_state_dict(torch_sd):
    out = {}
    for k, v in torch_sd.items():
        if 'e_score_correction_bias' in k:
            continue  # all-zero buffer; paddle router omits it
        t = v.detach().cpu().float().numpy()
        name = k
        # strip the wrapper prefixes to the paddle tree names
        if name.startswith('lm_head.'):
            t = t.T  # [vocab, hidden] -> [hidden, vocab]
            out[name] = t
            continue
        if name.startswith('model.'):
            name = name[len('model.'):]
        if name == 'embed_tokens.weight':
            out[name] = t
            continue
        if name == 'embed_tokens.embed_norm.weight':
            out['embed_norm.weight'] = t
            continue
        if name.endswith('.conv1d.weight'):
            # torch [C,1,k] -> paddle depthwise [C,1,k] identical
            name = name.replace('.conv1d.weight', '.weight')
            out[name] = t
            continue
        if name.endswith('.proj') and 'relative_position_bias' in name:
            out[name] = t.copy()
            continue
        if name.endswith('.scale') or name.endswith('.weight') and 'norm' in name and 'layernorm' in name:
            out[name] = t
            continue
        if name.endswith('experts.gate_up_proj') or name.endswith('experts.down_proj'):
            out[name] = t.copy()
            continue
        if name.endswith('mlp.gate.weight'):
            out[name] = t.copy()   # kept [E, hidden]; paddle F.linear transposed manually
            continue
        if name.endswith('.query'):
            out[name] = t.copy()
            continue
        if name.endswith('input_layernorm.weight') or 'input_layernorm' in name:
            out[name] = t
            continue
        # linear layers: transpose
        if name.endswith('.weight'):
            t = t.T
        out[name] = t
    return out


def load_into_paddle(model, torch_sd):
    """Copy a converted torch state dict into the paddle model by parameter name."""
    conv = convert_state_dict(torch_sd)
    params = {n: p for n, p in model.named_parameters()}
    missing, mismatched, unexpected = [], [], []
    import paddle
    for name, arr in conv.items():
        if name not in params:
            unexpected.append(name)
            continue
        p = params[name]
        if list(p.shape) != list(arr.shape):
            mismatched.append((name, list(arr.shape), list(p.shape)))
            continue
        p.set_value(arr.astype('float32'))
    not_loaded = [n for n in params if n not in conv]
    return dict(missing=not_loaded, mismatched=mismatched, unexpected=unexpected)
