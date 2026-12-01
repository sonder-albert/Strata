"""Load the real Inkling-2-Mini checkpoint (original training-framework layout,
as in hf-bf16/model.safetensors) into the paddle InklingTextModel.

Streaming version: reads tensors one at a time through STReader (memmap, BF16
support) and writes them straight into model parameters in the target dtype —
no fp32 materialization of the whole checkpoint (~100GB), peak extra memory is
a couple of expert-tensor copies (~1-2GB transiently).

Mapping rules mirror transformers/conversion_mapping.py (see module docstring
history); key list identical to the original implementation.
"""
import numpy as np

from st_reader import STReader


def _t(a):
    return np.ascontiguousarray(np.asarray(a).T)



# --- NVFP4/MXFP8 quantized-expert support (dequant-in-loader) --------------
# The hf-orig checkpoint stores expert tensors as nvfp4-packed nibbles (U8)
# with F8_E4M3 per-16 scales and F32 per-expert amax/denominator, or mxfp8
# (F8 weights + U8 e8m0 scales). Math verified locally against the bf16
# ground-truth checkpoint: mean relative error ~2e-3 (inherent nvfp4 noise).

E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


_E2M1_LUT = None

def _e2m1(nib):
    global _E2M1_LUT
    if _E2M1_LUT is None:
        lut = np.empty(16, dtype=np.float32)
        for i in range(16):
            lut[i] = (-1.0 if (i & 8) else 1.0) * E2M1_MAG[i & 7]
        _E2M1_LUT = lut
    return _E2M1_LUT[nib]


_F8E4M3_LUT = None

def _f8e4m3(u8):
    global _F8E4M3_LUT
    if _F8E4M3_LUT is None:
        lut = np.empty(256, dtype=np.float32)
        for i in range(256):
            sign = -1.0 if (i & 0x80) else 1.0
            exp = (i >> 3) & 0xF
            man = float(i & 0x7)
            val = man / 8.0 * 2.0 ** -6 if exp == 0 else (1.0 + man / 8.0) * 2.0 ** (exp - 7)
            lut[i] = sign * val
        _F8E4M3_LUT = lut
    return _F8E4M3_LUT[u8]


_E8M0_LUT = None

def _e8m0(u8):
    global _E8M0_LUT
    if _E8M0_LUT is None:
        lut = np.empty(256, dtype=np.float32)
        for i in range(256):
            lut[i] = 2.0 ** -127 if i == 0 else np.ldexp(1.0, i - 127)
        _E8M0_LUT = lut
    return _E8M0_LUT[u8]


def _memmap_raw(path, meta, base):
    begin, end = meta['data_offsets']
    return np.memmap(path, dtype=np.uint8, mode='r', offset=base + begin, shape=(end - begin,))


def dequant_expert_tensor(path, key_prefix, meta_map, base, dtype=np.float16):
    """Dequantize one expert tensor (nvfp4 or mxfp8) from the quantized ckpt.
    Returns array shaped like the original fp tensor [E, R, K]."""
    wmeta = meta_map[key_prefix + '_weight']
    E, R = wmeta['shape'][0], wmeta['shape'][1]
    is_nvfp4 = (key_prefix + '_weight_amax') in meta_map
    w = _memmap_raw(path, wmeta, base)
    sc = _memmap_raw(path, meta_map[key_prefix + '_weight_scale'], base)
    out = np.empty((E, R, wmeta['shape'][2] * 2 if is_nvfp4 else wmeta['shape'][2]),
                   dtype=dtype)
    chunk = 8
    if is_nvfp4:
        halfK = wmeta['shape'][2]
        K = halfK * 2
        amax = np.frombuffer(bytes(_memmap_raw(path, meta_map[key_prefix + '_weight_amax'], base)), dtype=np.float32)
        den = np.frombuffer(bytes(_memmap_raw(path, meta_map[key_prefix + '_weight_outer_scale_denominator'], base)), dtype=np.float32)
        gsc = (amax.reshape(-1) / float(den.reshape(-1)[0])).astype(np.float32)
        for e0 in range(0, E, chunk):
            e1 = min(e0 + chunk, E)
            wv = np.ascontiguousarray(w.reshape(E, R, halfK)[e0:e1])
            nib = np.empty((e1 - e0, R, K), dtype=np.uint8)
            nib[:, :, 0::2] = wv & 0xF
            nib[:, :, 1::2] = wv >> 4
            vals = _e2m1(nib)
            sv = sc.reshape(E, R, K // 16)[e0:e1]
            scales = np.repeat(_f8e4m3(sv), 16, axis=-1)
            out[e0:e1] = vals * scales * gsc[e0:e1].reshape(-1, 1, 1)
            del nib, vals, scales, wv
    else:
        K = wmeta['shape'][2]
        for e0 in range(0, E, chunk):
            e1 = min(e0 + chunk, E)
            vals = _f8e4m3(w.reshape(E, R, K)[e0:e1])
            sv = sc.reshape(E, R, K // 32)[e0:e1]
            scales = np.repeat(_e8m0(sv), 32, axis=-1)
            out[e0:e1] = vals * scales
            del vals, scales
    return out


def _dequant_layer_worker(args):
    """Worker: dequantize both expert tensors of one layer and apply the
    gate_up transpose+deinterleave, returning arrays ready for set_value."""
    path, li, dtype = args
    import json as _json
    import struct as _struct
    with open(path, 'rb') as f:
        n = _struct.unpack('<Q', f.read(8))[0]
        hdr = _json.loads(f.read(n))
    base = 8 + n
    meta_map = {k: v for k, v in hdr.items() if k != '__metadata__'}
    res = {}
    for proj in ('w13', 'w2'):
        key = f'model.llm.layers.{li}.mlp.experts.{proj}'
        arr = dequant_expert_tensor(path, key, meta_map, base, dtype=np.dtype(dtype))
        if proj == 'w13':
            arr = np.ascontiguousarray(arr.transpose(0, 2, 1))  # [E, 2I, H]
            E, twoI, Hd = arr.shape
            I = twoI // 2
            arr = np.ascontiguousarray(
                arr.reshape(E, I, 2, Hd).transpose(0, 2, 1, 3).reshape(E, twoI, Hd))
        res[proj] = arr
    return li, res['w13'], res['w2']


def load_experts_parallel(model, safetensors_path, cfg, dtype, workers, verbose=True):
    """Sequential dequant of all expert tensors straight into the model.

    Was ProcessPoolExecutor: on the A800 instance the workers never produced
    output (main process spun at 100% CPU inside ex.map for 30+ minutes with
    zero layers completed — pool startup/teardown pathology on the container).
    Sequential is the same wall time when cpu-bound numpy dominates (the pool
    never achieved real parallelism anyway: 4 cores, memory-bandwidth-bound
    dequant), and it cannot deadlock. Name kept for callers."""
    params = {n: p for n, p in model.named_parameters()}
    import time as _time
    t0 = _time.time()
    for li in range(cfg['num_hidden_layers']):
        li_, w13, w2 = _dequant_layer_worker((safetensors_path, li, dtype))
        gk = f'layers.{li}.mlp.experts.gate_up_proj'
        dk = f'layers.{li}.mlp.experts.down_proj'
        params[gk].set_value(w13)
        params[dk].set_value(w2)
        del w13, w2
        if verbose:
            print(f'[load] experts layer {li} done ({li + 1}/{cfg["num_hidden_layers"]}) '
                  f'{(_time.time()-t0)/60:.1f}min', flush=True)
    return set()  # no missing


def checkpoint_is_quantized(safetensors_path):
    rd = STReader(safetensors_path)
    return 'model.llm.layers.0.mlp.experts.w13_weight' in rd.meta


def load_real_checkpoint(model, safetensors_path, cfg, dtype='float32', verbose=True, expert_workers=6):
    """Stream-load checkpoint into model. `dtype` is the param storage dtype
    ('float16' recommended on GPU instances). Returns coverage report."""
    rd = STReader(safetensors_path)
    params = {n: p for n, p in model.named_parameters()}
    loaded, missing_keys, mismatched, unexpected_names = set(), [], [], []

    def put(name, arr):
        arr = np.asarray(arr)
        if arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        if name not in params:
            unexpected_names.append(name)
            return
        if list(params[name].shape) != list(arr.shape):
            mismatched.append((name, list(arr.shape), list(params[name].shape)))
            return
        params[name].set_value(np.ascontiguousarray(arr))
        loaded.add(name)

    L = cfg['num_hidden_layers']
    ls, le = cfg['loop_layer_index_start'], cfg['loop_layer_index_end']
    nloop = le - ls
    H = cfg['hidden_size']

    quantized = checkpoint_is_quantized(safetensors_path)
    expert_handled = set()
    if quantized:
        import paddle as _paddle
        dev = str(_paddle.device.get_device())
        if 'gpu' in dev or 'iluvatar' in dev:
            if verbose:
                print(f'[load] quantized checkpoint detected; GPU dequant on {dev}', flush=True)
            load_experts_gpu(model, safetensors_path, cfg, verbose=verbose)
        else:
            if verbose:
                print(f'[load] quantized checkpoint detected; sequential cpu expert dequant', flush=True)
            load_experts_parallel(model, safetensors_path, cfg, np.dtype(dtype).name,
                                  expert_workers, verbose=verbose)
        expert_handled = {f'layers.{li}.mlp.experts.gate_up_proj' for li in range(L)} | \
                         {f'layers.{li}.mlp.experts.down_proj' for li in range(L)}
        loaded.update(expert_handled)

    def rdkey(key, dtype='float32'):
        if key not in rd:
            raise KeyError(key)
        return rd.read(key, dtype=dtype)

    # --- global tensors
    put('embed_tokens.weight', rdkey('model.llm.embed.weight'))
    put('embed_norm.weight', rdkey('model.llm.embed_norm.weight'))
    un = rdkey('model.llm.unembed.weight')[:cfg['unpadded_vocab_size']]
    put('lm_head.weight', _t(un))
    del un
    # checkpoint stores two [2*nloop, H] tensors: queries = per-layer [query, mlp]
    # pairs, kv_queries = per-layer [key, value] pairs. merged order per
    # transformers Inkling2LoopMergeMessageQueries: [query, key, value, mlp].
    q = rdkey('model.llm.middle_cycle_cross_pass_queries').reshape(nloop, 2, H)
    kv = rdkey('model.llm.middle_cycle_cross_pass_kv_queries').reshape(nloop, 2, H)
    merged = np.stack([q[:, 0], kv[:, 0], kv[:, 1], q[:, 1]], axis=1)  # [nloop, 4, H]
    put('message_input.query', merged)
    del q, kv, merged
    put('final_input.query', rdkey('model.llm.attn_res.output_query'))
    put('norm.weight', rdkey('model.llm.norm.weight'))
    if verbose:
        print('[load] globals done', flush=True)

    for li in range(L):
        p = f'model.llm.layers.{li}'
        q = f'layers.{li}'
        if li > 0:
            put(f'{q}.attention_input.query', rdkey(f'model.llm.attn_res.attn_queries.{li - 1}'))
        put(f'{q}.mlp_input.query', rdkey(f'model.llm.attn_res.mlp_queries.{li}'))

        for src, dst in (('attn.wq_du.weight', 'self_attn.q_proj.linear.weight'),
                         ('attn.wk_dv.weight', 'self_attn.k_proj.linear.weight'),
                         ('attn.wv_dv.weight', 'self_attn.v_proj.linear.weight'),
                         ('attn.wo_ud.weight', 'self_attn.o_proj.linear.weight'),
                         ('attn.gate_attn.weight', 'self_attn.o_proj.gate_proj.weight'),
                         ('attn.attn_sink_proj.weight', 'self_attn.sink_proj.weight'),
                         ('attn.wr_du.weight', 'self_attn.relative_position_bias.linear.weight')):
            arr = rdkey(f'{p}.{src}')
            put(f'{q}.{dst}', _t(arr))
            del arr
        put(f'{q}.self_attn.q_proj.norm.scale', rdkey(f'{p}.attn.q_l2_clip.scale'))
        put(f'{q}.self_attn.relative_position_bias.norm.scale', rdkey(f'{p}.attn.rel_l2_clip.scale'))
        put(f'{q}.self_attn.relative_position_bias.proj', rdkey(f'{p}.attn.rel_logits_proj.proj'))

        for kv in ('k', 'v'):
            sk = f'{p}.attn.{kv}_sconv.static_w'
            simple = f'{p}.attn.{kv}_sconv.weight'
            if sk in rd:
                # dynamic per-token conv (full-attention layers): static_w +
                # weight_proj only — there is no .weight key in the checkpoint.
                put(f'{q}.self_attn.{kv}_proj.sconv.static_weight', rdkey(sk))
                put(f'{q}.self_attn.{kv}_proj.sconv.weight_proj.weight', _t(rdkey(f'{p}.attn.{kv}_sconv.weight_proj')))
            elif simple in rd:
                put(f'{q}.self_attn.{kv}_proj.sconv.weight', rdkey(simple))
            else:
                raise KeyError(f'no sconv keys for {p}.attn.{kv}_sconv')

        put(f'{q}.post_attention_convolution.weight', rdkey(f'{p}.attn_sconv.weight'))
        put(f'{q}.post_mlp_convolution.weight', rdkey(f'{p}.mlp_sconv.weight'))
        put(f'{q}.post_attention_layernorm.weight', rdkey(f'{p}.mlp_norm.weight'))
        if f'{p}.attn_norm.weight' in rd:
            put(f'{q}.input_layernorm.weight', rdkey(f'{p}.attn_norm.weight'))
        for x in 'qkv':
            k = f'{p}.{x}_input_norm.weight'
            if k in rd:
                put(f'{q}.{x}_input_layernorm.weight', rdkey(k))

        put(f'{q}.mlp.gate.weight', rdkey(f'{p}.mlp.gate.weight'))

        # experts: quantized ckpts are already loaded in parallel above.
        # For plain bf16/fp16 ckpts, stream through STReader here.
        if not quantized:
            w13 = rd.read(f'{p}.mlp.experts.w13.weight', dtype=dtype)  # [E, H, 2I]
            w13t = np.ascontiguousarray(w13.transpose(0, 2, 1))        # [E, 2I, H]
            del w13
            E, twoI, Hd = w13t.shape
            I = twoI // 2
            gate_up = w13t.reshape(E, I, 2, Hd).transpose(0, 2, 1, 3).reshape(E, twoI, Hd)
            put(f'{q}.mlp.experts.gate_up_proj', np.ascontiguousarray(gate_up))
            del w13t, gate_up
            put(f'{q}.mlp.experts.down_proj', rd.read(f'{p}.mlp.experts.w2.weight', dtype=dtype))

        if ls <= li < le:
            for ctrl, gate_name in (('attn', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'mlp')):
                cp = f'{p}.controllers.{ctrl}'
                gn = f'{q}.{gate_name}_message_gate'
                put(f'{gn}.down_proj.weight', _t(rdkey(f'{cp}.down_weight')))
                put(f'{gn}.forget_gate_proj.weight', _t(rdkey(f'{cp}.forget_weight')))
                put(f'{gn}.message_gate_proj.weight', _t(rdkey(f'{cp}.gain_weight')))
        if verbose and (li % 4 == 0 or li == L - 1):
            print(f'[load] layer {li + 1}/{L}', flush=True)

    not_loaded = [n for n in params if n not in loaded]
    return dict(missing=not_loaded, mismatched=mismatched, unexpected=unexpected_names)


# --- GPU dequant (2026-12-01) ----------------------------------------------
# CPU dequant measured ~25s/expert-tensor pair and *degrading* under memory
# pressure (4-core instance, 3 large fp32 temporaries per step). GPU-side
# nibble/LUT dequant verified BIT-EXACT against the CPU reference (max abs
# diff 0.0) at ~2s per layer pair — total expert load ~1 minute instead of ~2h.
# Everything below runs in paddle on whatever device the model lives on.

_F8E4M3_LUT_NP = None

def _f8e4m3_lut_np():
    global _F8E4M3_LUT_NP
    if _F8E4M3_LUT_NP is None:
        lut = np.empty(256, dtype=np.float32)
        for i in range(256):
            sg = -1.0 if (i & 0x80) else 1.0
            ex = (i >> 3) & 0xF
            man = float(i & 0x7)
            lut[i] = sg * (man / 8.0 * 2.0 ** -6 if ex == 0 else (1.0 + man / 8.0) * 2.0 ** (ex - 7))
        _F8E4M3_LUT_NP = lut
    return _F8E4M3_LUT_NP


def gpu_dequant_expert_tensor(path, key_prefix, meta_map, base, paddle_dtype):
    """GPU-side dequant of one expert tensor (nvfp4 or mxfp8). Returns a paddle
    tensor shaped [E, R, K] in paddle_dtype on the current device."""
    import paddle
    wmeta = meta_map[key_prefix + '_weight']
    E, R = wmeta['shape'][0], wmeta['shape'][1]
    is_nvfp4 = (key_prefix + '_weight_amax') in meta_map
    w = np.array(_memmap_raw(path, wmeta, base), dtype=np.uint8)
    sc = np.array(_memmap_raw(path, meta_map[key_prefix + '_weight_scale'], base), dtype=np.uint8)
    F_ = paddle.to_tensor(0xF, dtype='int32')
    SH = paddle.to_tensor(4, dtype='int32')
    EIGHT = paddle.to_tensor(8, dtype='int32')
    SEVEN = paddle.to_tensor(7, dtype='int32')
    if is_nvfp4:
        halfK = wmeta['shape'][2]
        K = halfK * 2
        amax = np.frombuffer(bytes(_memmap_raw(path, meta_map[key_prefix + '_weight_amax'], base)), dtype=np.float32)
        den = np.frombuffer(bytes(_memmap_raw(path, meta_map[key_prefix + '_weight_outer_scale_denominator'], base)), dtype=np.float32)
        gsc = (amax.reshape(-1) / float(den.reshape(-1)[0])).astype(np.float32)
        # signed e2m1 LUT: fold the sign into the magnitude lookup so no separate
        # sign tensor is materialized. index = full nibble 0..15.
        # nibble layout: b3=sign, b2..0 = e2m1 magnitude+exp index.
        smap = np.empty(16, dtype=np.float32)
        for v in range(16):
            mag_idx = v & 7
            sgn = -1.0 if (v & 8) else 1.0
            smap[v] = sgn * float(E2M1_MAG[mag_idx])
        smap_t = paddle.to_tensor(smap)
        lut_t = paddle.to_tensor(_f8e4m3_lut_np())
        # chunk over experts: the monolithic int32 nibble expand peaked at 60.75GB
        # (int32 nib [E,R,K] 7.2GB + slice-assign temporaries + fp32 mults,
        # all x4 vs the fp16 output). 16 experts/chunk -> peak < 4GB, bit-exact
        # because every op is elementwise or per-16-row-block scaled.
        CE = 16
        out = paddle.zeros([E, R, K], dtype=paddle_dtype)
        for e0 in range(0, E, CE):
            e1 = min(e0 + CE, E)
            ce = e1 - e0
            ti = paddle.to_tensor(
                w.reshape(E, R, halfK)[e0:e1].astype(np.int32))
            lo = ti & F_
            hi = ti >> SH
            nib = paddle.zeros([ce, R, K], dtype='int32')
            nib[:, :, 0::2] = lo
            nib[:, :, 1::2] = hi
            del ti, lo, hi
            vals = smap_t[nib]
            del nib
            sv = paddle.to_tensor(sc.astype(np.int32).reshape(E, R, K // 16)[e0:e1])
            scales = lut_t[sv].unsqueeze(-1).expand([ce, R, K // 16, 16]).reshape([ce, R, K])
            del sv
            gsc_t = paddle.to_tensor(gsc[e0:e1]).reshape([ce, 1, 1])
            out[e0:e1] = (vals * scales * gsc_t).astype(paddle_dtype)
            del vals, scales, gsc_t
    else:
        K = wmeta['shape'][2]
        lut_t = paddle.to_tensor(_f8e4m3_lut_np())
        vals = lut_t[paddle.to_tensor(w.reshape(E, R, K).astype(np.int32))]
        lut8 = np.empty(256, dtype=np.float32)
        for i in range(256):
            lut8[i] = 2.0 ** -127 if i == 0 else np.ldexp(1.0, i - 127)
        lut8_t = paddle.to_tensor(lut8)
        sv = paddle.to_tensor(sc.astype(np.int32)).reshape(E, R, K // 32)
        scales = lut8_t[sv].unsqueeze(-1).expand([E, R, K // 32, 32]).reshape([E, R, K])
        del sv
        out = vals * scales
    return out.astype(paddle_dtype)


def load_experts_gpu(model, safetensors_path, cfg, verbose=True):
    """Dequantize all expert tensors on-GPU straight into model params.
    dtype follows each target parameter (float16 in training runs)."""
    import paddle
    import json as _json
    import struct as _struct
    import time as _time
    t0 = _time.time()
    with open(safetensors_path, 'rb') as f:
        n = _struct.unpack('<Q', f.read(8))[0]
        hdr = _json.loads(f.read(n))
    base = 8 + n
    meta_map = {k: v for k, v in hdr.items() if k != '__metadata__'}
    params = {nm: p for nm, p in model.named_parameters()}
    L = cfg['num_hidden_layers']
    for li in range(L):
        for proj, pname in (('w13', 'gate_up_proj'), ('w2', 'down_proj')):
            key = f'model.llm.layers.{li}.mlp.experts.{proj}'
            target = params[f'layers.{li}.mlp.experts.{pname}']
            arr = gpu_dequant_expert_tensor(safetensors_path, key, meta_map, base, target.dtype)
            if proj == 'w13':
                arr = arr.transpose([0, 2, 1])                     # [E, 2I, H]
                E, twoI, Hd = arr.shape
                I = twoI // 2
                arr = arr.reshape([E, I, 2, Hd]).transpose([0, 2, 1, 3]).reshape([E, twoI, Hd])
            # device-to-device copy — set_value(arr.numpy()) roundtrips 1.4GB
            # per tensor GPU->CPU->GPU; arr already matches target dtype.
            paddle.assign(arr, target)
            del arr
        if verbose:
            print(f'[load-gpu] experts layer {li} done ({li + 1}/{L}) '
                  f'{(_time.time() - t0) / 60:.1f}min', flush=True)
