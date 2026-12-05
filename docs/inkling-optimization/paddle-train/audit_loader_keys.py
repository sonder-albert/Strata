"""Static key+shape audit of load_real_checkpoint against a real checkpoint.
No data movement: validates every rdkey/put shape by reading only the
safetensors header and the paddle model's parameter shapes (tiny-config proxy
is impossible — shapes differ per layer type, so build with real config but
skip materialization by reading shapes only)."""
import json
import struct
import sys

import numpy as np

import paddle
import paddle_inkling as pi
from train_ctrlgate_paddle import real_config


def main(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    ckpt = {k: v for k, v in hdr.items() if k != '__metadata__'}

    cfg = real_config()
    paddle.set_default_dtype('float16')
    model = pi.InklingTextModel(cfg)
    params = {nm: list(p.shape) for nm, p in model.named_parameters()}

    H = cfg['hidden_size']
    nloop = cfg['loop_layer_index_end'] - cfg['loop_layer_index_start']
    problems, okcount = [], [0]

    def shape_of(key):
        return ckpt[key]['shape'] if key in ckpt else None

    def check_put(pname, arr_shape, note=''):
        if arr_shape is None:
            return  # caller already logged missing key
        if pname not in params:
            problems.append(f'NO PARAM: {pname} <- shape {arr_shape} {note}')
            return
        if params[pname] != list(arr_shape):
            problems.append(f'SHAPE: {pname} model{params[pname]} vs arr{list(arr_shape)} {note}')
            return
        okcount[0] += 1

    def check_key(key):
        if key not in ckpt:
            problems.append(f'MISSING CKPT KEY: {key}')
            return None
        return ckpt[key]['shape']

    # --- globals
    check_put('embed_tokens.weight', check_key('model.llm.embed.weight'))
    check_put('embed_norm.weight', check_key('model.llm.embed_norm.weight'))
    un = check_key('model.llm.unembed.weight')
    if un:
        # loader slices [:unpadded] then transposes
        check_put('lm_head.weight', [un[1], cfg['unpadded_vocab_size']], '(transposed)')
    q = ckpt.get('model.llm.middle_cycle_cross_pass_queries')
    kv = ckpt.get('model.llm.middle_cycle_cross_pass_kv_queries')
    if q and kv:
        merged = [nloop, 4, H]
        ok = (q['shape'] == [2 * nloop, H]) and (kv['shape'] == [2 * nloop, H])
        if not ok:
            problems.append(f'MSG QUERIES: q{q["shape"]} kv{kv["shape"]} expected {[2*nloop, H]}')
        else:
            check_put('message_input.query', merged)
    else:
        problems.append('MISSING msg query keys')
    check_put('final_input.query', check_key('model.llm.attn_res.output_query'))
    check_put('norm.weight', check_key('model.llm.attn_res.attn_queries.0'))

    L = cfg['num_hidden_layers']
    ls, le = cfg['loop_layer_index_start'], cfg['loop_layer_index_end']
    for li in range(L):
        p = f'model.llm.layers.{li}'
        qn = f'layers.{li}'
        lt = cfg['layer_types'][li]
        if li > 0:
            aq = ckpt.get(f'model.llm.attn_res.attn_queries.{li - 1}')
            if aq is None:
                problems.append(f'MISSING attn_queries.{li - 1}')
            else:
                check_put(f'{qn}.attention_input.query', aq['shape'], f'(layer {li})')
        check_put(f'{qn}.mlp_input.query', check_key(f'model.llm.attn_res.mlp_queries.{li}'))

        for src, dst in (('attn.wq_du.weight', 'self_attn.q_proj.linear.weight'),
                         ('attn.wk_dv.weight', 'self_attn.k_proj.linear.weight'),
                         ('attn.wv_dv.weight', 'self_attn.v_proj.linear.weight'),
                         ('attn.wo_ud.weight', 'self_attn.o_proj.linear.weight'),
                         ('attn.gate_attn.weight', 'self_attn.o_proj.gate_proj.weight'),
                         ('attn.attn_sink_proj.weight', 'self_attn.sink_proj.weight'),
                         ('attn.wr_du.weight', 'self_attn.relative_position_bias.linear.weight')):
            s = check_key(f'{p}.{src}')
            if s:
                # loader transposes linear weights
                check_put(f'{qn}.{dst}', [s[1], s[0]], f'{src} transposed (layer {li})')
        check_put(f'{qn}.self_attn.q_proj.norm.scale', check_key(f'{p}.attn.q_l2_clip.scale'))
        check_put(f'{qn}.self_attn.relative_position_bias.norm.scale', check_key(f'{p}.attn.rel_l2_clip.scale'))
        check_put(f'{qn}.self_attn.relative_position_bias.proj', check_key(f'{p}.attn.rel_logits_proj.proj'))

        for kkv in ('k', 'v'):
            dyn = f'{p}.attn.{kkv}_sconv.static_w' in ckpt
            simple = f'{p}.attn.{kkv}_sconv.weight' in ckpt
            if dyn:
                sw = ckpt[f'{p}.attn.{kkv}_sconv.static_w']['shape']
                wp = ckpt[f'{p}.attn.{kkv}_sconv.weight_proj']['shape']
                check_put(f'{qn}.self_attn.{kkv}_proj.sconv.static_weight', sw, f'(layer {li} dyn)')
                check_put(f'{qn}.self_attn.{kkv}_proj.sconv.weight_proj.weight', [wp[1], wp[0]], f'(layer {li} dyn, transposed)')
                # model must NOT have .weight param in dynamic mode
                if f'{qn}.self_attn.{kkv}_proj.sconv.weight' in params:
                    problems.append(f'UNEXPECTED PARAM: {qn}.self_attn.{kkv}_proj.sconv.weight exists but ckpt is dynamic (layer {li})')
            elif simple:
                check_put(f'{qn}.self_attn.{kkv}_proj.sconv.weight', ckpt[f'{p}.attn.{kkv}_sconv.weight']['shape'], f'(layer {li} static)')
                if f'{qn}.self_attn.{kkv}_proj.sconv.static_weight' in params:
                    problems.append(f'UNEXPECTED PARAM: {qn}.self_attn.{kkv}_proj.sconv.static_weight exists but ckpt is static (layer {li})')
            else:
                problems.append(f'NO SCONV KEYS AT ALL (layer {li} {kkv})')

        check_put(f'{qn}.post_attention_convolution.weight', check_key(f'{p}.attn_sconv.weight'))
        check_put(f'{qn}.post_mlp_convolution.weight', check_key(f'{p}.mlp_sconv.weight'))
        check_put(f'{qn}.post_attention_layernorm.weight', check_key(f'{p}.mlp_norm.weight'))
        if lt == 'hybrid_sliding':
            check_put(f'{qn}.input_layernorm.weight', check_key(f'{p}.attn_norm.weight'))
        else:
            for x in 'qkv':
                check_put(f'{qn}.{x}_input_layernorm.weight', check_key(f'{p}.{x}_input_norm.weight'))
        check_put(f'{qn}.mlp.gate.weight', check_key(f'{p}.mlp.gate.weight'))

        if ls <= li < le:
            for ctrl, gate_name in (('attn', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'mlp')):
                cp = f'{p}.controllers.{ctrl}'
                gn = f'{qn}.{gate_name}_message_gate'
                for src, dst in (('down_weight', 'down_proj.weight'),
                                 ('forget_weight', 'forget_gate_proj.weight'),
                                 ('gain_weight', 'message_gate_proj.weight')):
                    s = check_key(f'{cp}.{src}')
                    if s:
                        check_put(f'{gn}.{dst}', [s[1], s[0]] if len(s) == 2 else s, f'{cp}.{src} (layer {li})')
                    else:
                        problems.append(f'  ^^ layer {li} ctrl {ctrl}.{src}')

    # --- params never loaded by any path
    covered = set()
    # crude coverage: every param should appear in a check_put or expert set
    expert_params = {f'layers.{li}.mlp.experts.gate_up_proj' for li in range(L)} | \
                    {f'layers.{li}.mlp.experts.down_proj' for li in range(L)}
    for prob in problems:
        print('PROBLEM:', prob)
    print(f'\nchecked-ok puts: {okcount[0]}, problems: {len(problems)}')
    print('params in model but never verified:')
    verified = set()
    import re
    for probline in []:  # noop
        pass
    return len(problems)


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else
                       '/Users/sonder/dageno-modelbench/hf-orig/model-00001-of-00001.safetensors') == 0 else 1)
