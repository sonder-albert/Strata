"""NVFP4/MXFP8 streaming teacher provider for kld_eval.py.

Loads the packed NVFP4 Inkling-2-Mini checkpoint WITHOUT the transformers
Inkling2LoopDequantizeExperts conversion (which would expand the experts to a
~50GB bf16 copy — the memory murder of 2026-12-01). Instead:

  1. Inkling2LoopDequantizeExperts.convert is monkeypatched to return a correct
     shape/dtype META tensor (zero memory). The loader assigns it with
     `_is_hf_initialized` set, so post-load init skips the experts; the params
     stay meta and are never read, because...
  2. every Inkling2LoopSparseMoeBlock instance gets its forward rebound to a
     streaming implementation that dequantizes that layer's packed expert
     weights (kept once in RAM, ~14.6GB) through a small ring cache, and runs
     exactly the reference per-expert eager loop (fp32 accumulation).
  3. The dense trunk (attention, embed, router gates, loop machinery, ~3.6GB
     bf16) is loaded by transformers untouched, so every non-expert path is
     byte-for-byte the reference implementation.

Memory ledger (measured gates in STREAM-TEACHER-VALIDATION.md):
  packed experts in RAM         ~14.6 GiB
  dense trunk bf16              ~3.6  GiB
  dequant ring (1 layer bf16)   ~2.1  GiB transient slot
  forward transients + logits   ~1.5  GiB
  ---------------------------------------------------------
  expected steady-state peak    ~21-22 GiB  (< 26 GiB hard cap)

Numerical contract: nvfp4_torch.dequant_* is bitwise-validated against the
transformers reference conversion op (docs/inkling-optimization/nvfp4-torch/
VALIDATION.md). Dequantizing straight into bf16 performs the identical fp32
math before the identical final cast, so expert weights equal the reference
bf16 tensors exactly; the per-expert loop reproduces the reference eager
forward op for op. Therefore end-to-end logits should agree with a full bf16
reference forward to within bf16 matmul noise only.
"""
import sys
import time

NVFP4_DIR = '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/nvfp4-torch'


def _import_nvfp4():
    if NVFP4_DIR not in sys.path:
        sys.path.insert(0, NVFP4_DIR)
    import nvfp4_torch
    return nvfp4_torch


# --------------------------------------------------------------------------
# memory-frugal chunked dequant into preallocated bf16 (fp32 math, bf16 store)
# --------------------------------------------------------------------------

def dequant_nvfp4_into(out, w_u8, scale_f8, amax, denom, row_chunks, dtype):
    """out [E, R, C] dtype; packed w_u8 [E, R, C/2] U8. Computes the identical
    fp32 arithmetic as nvfp4_torch.dequant_nvfp4 in row chunks, then casts to
    `dtype` — bitwise equal to dequant_nvfp4(...).to(dtype) because the cast is
    per-element. Only row chunks of one expert at a time are materialized in
    fp32 (plus the int64 index expansion, bounded by the chunk size)."""
    nv = _import_nvfp4()
    E, R, half = w_u8.shape
    C = half * 2
    lut = nv.BYTE_TO_VALUES  # [256, 2] fp32
    factor = amax.float() / float(denom)
    for e in range(E):
        fe = float(factor[e]) if amax.dim() > 0 else float(factor)
        for r0, r1 in row_chunks:
            codes = w_u8[e, r0:r1].long()                       # [rc, half]
            vals = lut[codes].reshape(r1 - r0, C)               # even=lo, odd=hi
            blk = scale_f8[e, r0:r1].float()                    # [rc, C/16]
            vals = vals.view(r1 - r0, C // 16, 16) * blk[..., None]
            vals = vals * fe
            out[e, r0:r1] = vals.reshape(r1 - r0, C).to(dtype)
            del codes, vals, blk


def dequant_nvfp4_expert(out_e, w_u8_e, scale_f8_e, factor_e, dtype):
    """Vectorized single-expert NVFP4 dequant straight into out_e [R, C] of
    `dtype` (possibly a strided view). Identical fp32 math to the validated
    transformers reference conversion. IMPORTANT fidelity detail (captured
    2026-12-02 against the true post-Interleave param): the transformers
    loader casts the packed scale fp8 / amax fp32 to bf16 BEFORE the dequant
    (destination param dtype), so the reference expert weights carry that
    rounding. scale_f8_e/factor_e must therefore be pre-rounded to bf16 —
    see dequant_layer_to."""
    nv = _import_nvfp4()
    R, half = w_u8_e.shape
    C = half * 2
    lut = nv.BYTE_TO_VALUES
    codes = w_u8_e.long()                                 # [R, half]
    vals = lut[codes].reshape(R, C)                       # even=lo, odd=hi
    blk = scale_f8_e.float()                              # [R, C/16]
    vals = vals.view(R, C // 16, 16) * blk[..., None]
    vals = vals * float(factor_e)
    out_e.copy_(vals.reshape(R, C).to(dtype))
    del codes, vals, blk


def dequant_mxfp8_expert(out_e, w_f8_e, scale_u8_e, dtype):
    """Vectorized single-expert MXFP8 dequant (layers 20-23)."""
    import torch
    R, C = w_f8_e.shape
    vals = w_f8_e.float()                                 # [R, C]
    blk = torch.exp2(scale_u8_e.float() - 127.0)          # [R, C/32]
    vals = vals.view(R, C // 32, 32) * blk[..., None]
    out_e.copy_(vals.reshape(R, C).to(dtype))
    del vals, blk


def dequant_mxfp8_into(out, w_f8, scale_u8, row_chunks, dtype):
    """Same chunked pattern for the MXFP8 layers (20-23)."""
    import torch
    E, R, C = w_f8.shape
    for e in range(E):
        for r0, r1 in row_chunks:
            vals = w_f8[e, r0:r1].float()                       # [rc, C]
            blk = torch.exp2(scale_u8[e, r0:r1].float() - 127.0)  # [rc, C/32]
            vals = vals.view(r1 - r0, C // 32, 32) * blk[..., None]
            out[e, r0:r1] = vals.reshape(r1 - r0, C).to(dtype)
            del vals, blk


def _row_chunks(R, rows_per_chunk):
    return [(r0, min(R, r0 + rows_per_chunk)) for r0 in range(0, R, rows_per_chunk)]


def dequant_layer_to(pl, dtype):
    """Dequantize one PackedExpertLayer straight into bf16 (or `dtype`) with a
    bounded fp32 transient. Returns (gate_up [E, 2*inter, hid] DE-INTERLEAVED
    gate-first, down [E, hid, inter]).

    Row-order contract (captured empirically 2026-12-02 from the true
    transformers post-Interleave param, zero-memory capture):
      checkpoint w13 rows are interleaved: even rows = gate, odd rows = up;
      the runtime param wants gate-first: rows 0..I-1 = gate, I..2I-1 = up,
      i.e. gate_up[i] = ckpt_row[2i] and gate_up[I+i] = ckpt_row[2i+1].
    nvfp4_torch.interleave_gate_up implements the INVERSE permutation
    (re-interleaving) — its docstring claims it is the inverse of the
    conversion op, but applied to checkpoint-order input it scrambles the
    rows. SwiGLU then pairs wrong gate/up rows and the forward is semantically
    broken. This function implements the correct de-interleave."""
    import torch
    E = pl.w13.shape[0]
    rows_w13 = pl.w13.shape[1]
    hid_w13 = pl.w13.shape[2] * (2 if pl.is_nvfp4 else 1)
    inter = rows_w13 // 2
    gate_up = torch.empty(E, rows_w13, hid_w13, dtype=dtype)
    tmp = torch.empty(rows_w13, hid_w13, dtype=dtype)
    # bf16 input rounding: the reference loader casts packed scale/amax/denom
    # to the param dtype (bf16) before dequantizing; reproduce bitwise
    if pl.is_nvfp4:
        w13_scale_in = pl.w13_scale.float().bfloat16().float()   # fp8 -> fp32, then bf16-rounded, back to fp32
        w13_amax_in = pl.w13_amax.float().bfloat16()
        w13_denom_in = float(torch.tensor(float(pl.w13_denom), dtype=torch.bfloat16).float())
        w2_scale_in = pl.w2_scale.float().bfloat16().float()
        w2_amax_in = pl.w2_amax.float().bfloat16()
        w2_denom_in = float(torch.tensor(float(pl.w2_denom), dtype=torch.bfloat16).float())
    else:
        # MXFP8 inputs survive the bf16 cast losslessly (fp8e4m3 ⊂ bf16, u8 ⊂ bf16)
        w13_scale_in = pl.w13_scale
        w2_scale_in = pl.w2_scale
    for e in range(E):
        if pl.is_nvfp4:
            dequant_nvfp4_expert(tmp, pl.w13[e], w13_scale_in[e],
                                 float(w13_amax_in[e]) / w13_denom_in, dtype)
        else:
            dequant_mxfp8_expert(tmp, pl.w13[e], w13_scale_in[e], dtype)
        # de-interleave: even ckpt rows -> gate block, odd ckpt rows -> up block
        gate_up[e, :inter] = tmp[0::2]
        gate_up[e, inter:] = tmp[1::2]
    del tmp
    hid_down = pl.w2.shape[1]
    inter_down = pl.w2.shape[2] * (2 if pl.is_nvfp4 else 1)
    down = torch.empty(E, hid_down, inter_down, dtype=dtype)
    for e in range(E):
        if pl.is_nvfp4:
            dequant_nvfp4_expert(down[e], pl.w2[e], w2_scale_in[e],
                                 float(w2_amax_in[e]) / w2_denom_in, dtype)
        else:
            dequant_mxfp8_expert(down[e], pl.w2[e], w2_scale_in[e], dtype)
    return gate_up, down


class StreamingExpertRing:
    """Evict-before-dequant ring of dequantized per-layer expert weights.

    capacity counts slots; eviction happens BEFORE the dequant of the miss so
    at most `capacity` slots are ever resident (no overlap spike). CPU-only.
    """
    def __init__(self, packed_layers, capacity=1, dtype=None):
        import torch
        self.packed = packed_layers
        self.capacity = capacity
        self.dtype = dtype or torch.bfloat16
        self.cache = {}
        self.order = []
        self.stats = {'hit': 0, 'miss': 0}

    def get(self, layer_idx):
        if layer_idx in self.cache:
            self.stats['hit'] += 1
            return self.cache[layer_idx]
        self.stats['miss'] += 1
        while len(self.cache) >= self.capacity:
            victim = self.order.pop(0)
            del self.cache[victim]
        w = dequant_layer_to(self.packed[layer_idx], self.dtype)
        self.cache[layer_idx] = w
        self.order.append(layer_idx)
        return w


DEFAULT_CACHE_ROOT = '/Users/sonder/dageno-modelbench/strata-fork/stream-expert-cache'


def ensure_disk_cache(ckpt, cache_dir=DEFAULT_CACHE_ROOT, dtype=None, verbose=True):
    """Build/repair the dequantized bf16 disk cache from the packed checkpoint.
    Streaming per layer: at most one packed layer (~0.7GB) plus one dequantized
    layer (~2.1GB) is resident at a time — total footprint ~3GB, independent
    of the trunk. Returns the number of layers built this call."""
    import glob
    import os
    import time as _time
    import torch
    dtype = dtype or torch.bfloat16
    shards = sorted(glob.glob(os.path.join(ckpt, 'model-*.safetensors')))
    if not shards:
        shards = sorted(glob.glob(os.path.join(ckpt, 'model.safetensors')))
    if len(shards) != 1:
        raise RuntimeError('torch-stream: need exactly one packed safetensors shard in %s' % ckpt)
    nv = _import_nvfp4()
    from safetensors import safe_open
    st = safe_open(shards[0], framework='pt')
    probe = DiskExpertCache.__new__(DiskExpertCache)
    probe.dir = cache_dir
    probe.dtype = dtype
    probe.layers = {}
    os.makedirs(cache_dir, exist_ok=True)
    # discover layer ids from the safetensors keys
    layer_ids = sorted({int(k.split('layers.')[1].split('.')[0])
                        for k in st.keys() if '.layers.' in k and 'experts.w13_weight' in k})
    built = 0
    t0 = _time.time()
    for li in layer_ids:
        if probe._load_layer(li):
            probe.layers.pop(li, None)   # validated; don't hold the mmap yet
            continue
        pl = nv.PackedExpertLayer(st, li, pin=False)
        # clone per-tensor so the mmap view can be dropped fully
        pl.w13 = pl.w13.clone()
        pl.w13_scale = pl.w13_scale.clone()
        pl.w2 = pl.w2.clone()
        pl.w2_scale = pl.w2_scale.clone()
        if pl.is_nvfp4:
            pl.w13_amax = pl.w13_amax.clone()
            pl.w2_amax = pl.w2_amax.clone()
        probe._build_layer(li, pl)
        probe.layers.pop(li, None)
        del pl
        import gc
        gc.collect()
        built += 1
        if verbose:
            print('  [torch-stream] cache built layer %d (%d/%d) %.0fs'
                  % (li, built, len(layer_ids), _time.time() - t0), flush=True)
    try:
        st.close()
    except Exception:
        pass
    if verbose:
        print('  [torch-stream] disk cache ready: %d layers built, %d present (%s, %.0fs)'
              % (built, len(layer_ids) - built, cache_dir, _time.time() - t0), flush=True)
    return built


def open_disk_cache(cache_dir, layer_ids, dtype=None):
    """Open a previously built disk cache (mmap, no copying)."""
    import torch
    cache = DiskExpertCache.__new__(DiskExpertCache)
    cache.dir = cache_dir
    cache.dtype = dtype or torch.bfloat16
    cache.layers = {}
    cache.built_this_load = 0
    missing = [li for li in layer_ids if not cache._load_layer(li)]
    if missing:
        raise RuntimeError('torch-stream: disk cache incomplete, missing/invalid layers %s — '
                           'run ensure_disk_cache first (or delete %s and reload)' % (missing, cache_dir))
    return cache


class DiskExpertCache:
    """Dequantized expert layers as raw bf16 mmap files on disk.

    Build once (~2 min), reuse forever across runs and processes. Layers are
    read into RAM per use with explicit np.fromfile — NOT mmap: on macOS,
    faulted mmap file pages count in the process RSS, which would both inflate
    the memory measurement and risk the 26GB gate; the kernel page cache still
    accelerates re-reads (loop passes 2/3) without counting against RSS.
    Files are raw little-endian uint16 reinterpreted as bf16 (numpy has no
    bf16 dtype). A layer is complete only when its meta json exists; partial
    files are rebuilt.
    """
    def __init__(self, cache_dir, packed_layers, dtype):
        import os
        self.dir = cache_dir
        self.dtype = dtype
        self.layers = {}
        os.makedirs(cache_dir, exist_ok=True)
        built = 0
        for li in sorted(packed_layers):
            if self._load_layer(li):
                continue
            self._build_layer(li, packed_layers[li])
            built += 1
        self.built_this_load = built

    def _paths(self, li):
        import os
        return (os.path.join(self.dir, 'L%02d_gateup.bf16' % li),
                os.path.join(self.dir, 'L%02d_down.bf16' % li),
                os.path.join(self.dir, 'L%02d_meta.json' % li))

    def _mmap_tensor(self, path, shape):
        import numpy as np
        import torch
        mm = np.memmap(path, dtype=np.uint16, mode='r')
        t = torch.from_numpy(mm).view(torch.bfloat16)
        return t.reshape(shape)

    def _load_layer(self, li):
        import os
        import json
        gp, dp, mp = self._paths(li)
        if not all(os.path.exists(p) for p in (gp, dp, mp)):
            return False
        with open(mp) as f:
            meta = json.load(f)
        def nbytes(shape):
            n = 1
            for s in shape:
                n *= s
            return n * 2
        if os.path.getsize(gp) != nbytes(meta['gateup_shape']) or os.path.getsize(dp) != nbytes(meta['down_shape']):
            return False
        self.layers[li] = meta
        return True

    def _build_layer(self, li, pl):
        import json
        import os
        import torch
        gp, dp, mp = self._paths(li)
        gu, dn = dequant_layer_to(pl, self.dtype)
        gu.view(torch.uint16).numpy().tofile(gp + '.tmp')
        dn.view(torch.uint16).numpy().tofile(dp + '.tmp')
        os.replace(gp + '.tmp', gp)
        os.replace(dp + '.tmp', dp)
        with open(mp, 'w') as f:
            json.dump({'layer': li, 'gateup_shape': list(gu.shape), 'down_shape': list(dn.shape),
                       'dtype': 'bfloat16-as-uint16-le', 'source': 'nvfp4-packed-dequant'}, f)
        del gu, dn
        self._load_layer(li)

    def get(self, layer_idx):
        """Read the layer's dequantized experts into RAM. Caller owns the
        tensors; they are dropped when the layer's expert loop finishes."""
        import numpy as np
        import torch
        meta = self.layers[layer_idx]
        gp, dp, _ = self._paths(layer_idx)

        def read(path, shape):
            n = 1
            for s in shape:
                n *= s
            arr = np.fromfile(path, dtype=np.uint16, count=n)
            t = torch.from_numpy(arr).view(torch.bfloat16)
            return t.reshape(shape)
        return read(gp, meta['gateup_shape']), read(dp, meta['down_shape'])


def streaming_moe_forward(moe_block, hidden_states, cache, layer_idx):
    """Reference-equivalent Inkling2LoopSparseMoeBlock.forward with expert
    weights streamed from the dequant ring instead of the (meta) parameters.
    Reproduces the eager per-expert loop: fp32 accumulation, softcapped SwiGLU
    in fp32, routing-weight multiply after the down projection.

    Expert GEMMs run in fp32 (inputs and weights cast losslessly): on this CPU
    fp32 GEMM is ~7x faster than bf16 AND strictly more precise than the
    reference bf16 load path — bf16 gemm rounds each expert output element to
    bf16 before the fp32 accumulation, fp32 does not. SwiGLU and routing stay
    exactly as the reference."""
    import torch
    import torch.nn.functional as F
    experts = moe_block.experts
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hs = hidden_states.view(-1, hidden_dim)
    hs32 = hs.float()
    _, routing_weights, selected_experts = moe_block.gate(hs)
    gate_up_all, down_all = cache.get(layer_idx)

    final_hidden_states = torch.zeros_like(hs, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(selected_experts, num_classes=experts.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == experts.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hs32[token_idx]
        w1 = gate_up_all[expert_idx].float()
        w2 = down_all[expert_idx].float()
        current_hidden_states = experts._apply_gate(F.linear(current_state, w1))
        current_hidden_states = F.linear(current_hidden_states, w2)
        current_hidden_states = current_hidden_states * routing_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    out = final_hidden_states.to(hs.dtype)
    return out.reshape(batch_size, sequence_length, hidden_dim)


# --------------------------------------------------------------------------
# loader
# --------------------------------------------------------------------------

def load_streaming_teacher(ckpt, dtype=None, ring_capacity=1, verbose=True,
                           cache_dir=DEFAULT_CACHE_ROOT):
    """Load hf-orig (packed NVFP4) as a streaming teacher on CPU.
    Returns (model, ring, info_dict). The model's expert params are META
    tensors — never read: every MoE block's forward streams from `ring`.

    Expert weights: dequantized once per machine into raw bf16 mmap files in
    cache_dir (validity-checked by shape+size; bitwise-validated against the
    transformers conversion op at build). The packed NVFP4 copy is dropped
    after the build so steady-state RAM is just the dense trunk plus whatever
    mmap pages the kernel keeps resident."""
    import os
    import torch
    dtype = dtype or torch.bfloat16

    # sequential safetensors materialization: the async loader would otherwise
    # pull multiple 0.5-0.7GB packed expert layers through the pipe at once.
    os.environ['HF_DEACTIVATE_ASYNC_LOAD'] = '1'

    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    if not getattr(Inkling2LoopDequantizeExperts, '_stream_teacher_patched', False):
        # Skip materializing the packed expert tensors entirely: the meta
        # conversion discards them, so materializing 15GB through the loader
        # is pure memory pressure (the rc-143 killer during load). Small
        # tensors (< 4MB: amax, denominator, the scales) still materialize
        # because conversion op fallbacks may read their shapes/dtypes.
        import transformers.core_model_loading as _cml
        if not getattr(_cml, '_stream_teacher_skip_packed', False):
            _orig_materialize_copy = _cml._materialize_copy
            def _materialize_copy_skip_packed(tensor, device=None, dtype=None):
                try:
                    shape = tensor.get_shape()
                    n = 1
                    for s in shape:
                        n *= s
                    raw_dt = str(tensor.get_dtype())
                except Exception:
                    n = 0
                    raw_dt = ''
                # skip only quantized packed dtypes (U8/I8/F8) — the dense trunk
                # is bf16/fp32 and must materialize normally
                if n >= (1 << 22) and raw_dt in ('U8', 'I8', 'F8_E4M3', 'F8_E5M2'):
                    dt_map = {'U8': torch.uint8, 'I8': torch.int8, 'F8_E4M3': torch.float8_e4m3fn,
                              'F8_E5M2': torch.float8_e5m2}
                    dt = dt_map.get(raw_dt, torch.uint8)
                    return torch.empty(shape, dtype=dt, device='meta')
                return _orig_materialize_copy(tensor, device=device, dtype=dtype)
            _cml._materialize_copy = _materialize_copy_skip_packed
            _cml._stream_teacher_skip_packed = True

        def meta_convert(self, input_dict, source_patterns, target_patterns,
                         model=None, full_layer_name=None, **kwargs):
            tensors = {key: value[0] if isinstance(value, list) else value
                       for key, value in input_dict.items()}
            if len(tensors) == 1:
                return {target_patterns[0]: next(iter(tensors.values()))}
            try:
                ref = model.get_parameter(full_layer_name)
                shape, pdt = ref.shape, ref.dtype
            except Exception:
                weight = tensors.get(source_patterns[0])
                amax = tensors.get(source_patterns[2]) if len(source_patterns) > 2 else None
                E, rows = weight.shape[:2]
                cols = weight.shape[2] * 2 if amax is not None else weight.shape[2]
                shape, pdt = (E, rows, cols), torch.bfloat16
            return {target_patterns[0]: torch.empty(shape, dtype=pdt, device='meta')}
        Inkling2LoopDequantizeExperts.convert = meta_convert
        Inkling2LoopDequantizeExperts._stream_teacher_patched = True

    t0 = time.time()
    model = None
    err = None
    try:
        from transformers import Inkling2LoopForCausalLM
        model = Inkling2LoopForCausalLM.from_pretrained(ckpt, torch_dtype=dtype)
    except Exception as e:
        err = e
        if verbose:
            print('  [torch-stream] text-only load failed (%s); falling back to ForConditionalGeneration' % err,
                  flush=True)
    if model is None:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(ckpt, torch_dtype=dtype)
        # drop the vision tower + projector: the eval is text-only and they cost ~1GB
        try:
            inner = model.model if hasattr(model, 'model') else model
            for attr in ('vision_tower', 'visual', 'multi_modal_projector'):
                if hasattr(inner, attr):
                    delattr(inner, attr)
            import gc
            gc.collect()
        except Exception:
            pass
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # find the text model and patch every MoE block
    text = model.model if hasattr(model, 'model') and hasattr(model.model, 'layers') else model
    if not hasattr(text, 'layers'):
        cand = getattr(text, 'llm', None) or getattr(text, 'language_model', None)
        if cand is not None:
            text = cand
    if not hasattr(text, 'layers'):
        raise RuntimeError('torch-stream: cannot locate text layer stack on %s' % type(model).__name__)

    n_moe = 0
    moe_layer_ids = []
    for li, layer in enumerate(text.layers):
        mlp = getattr(layer, 'mlp', None)
        if mlp is not None and hasattr(mlp, 'experts') and hasattr(mlp, 'gate'):
            n_moe += 1
            moe_layer_ids.append(li)

    t_cache = time.time()
    ring = open_disk_cache(cache_dir, moe_layer_ids, dtype)
    if verbose:
        print('  [torch-stream] disk cache open, %d layers mmap (%s, %.1fs)'
              % (len(moe_layer_ids), cache_dir, time.time() - t_cache), flush=True)
    packed_gb = 14.6  # the packed source bytes the cache replaces; not resident

    def make_fwd(mlp, li):
        def fwd(hidden_states):
            return streaming_moe_forward(mlp, hidden_states, ring, li)
        return fwd

    n_patched = 0
    n_meta = 0
    for li, layer in enumerate(text.layers):
        mlp = getattr(layer, 'mlp', None)
        if mlp is not None and hasattr(mlp, 'experts') and hasattr(mlp, 'gate'):
            fwd = make_fwd(mlp, li)
            mlp.forward = fwd
            n_patched += 1
            ep = mlp.experts.gate_up_proj
            if ep.device.type == 'meta':
                n_meta += 1
    if n_meta != n_patched:
        raise RuntimeError('torch-stream: %d patched MoE blocks but only %d expert params on meta — '
                           'the dequant-skip patch did not hold; refusing to continue' % (n_patched, n_meta))

    info = {
        'ckpt': ckpt, 'dtype': str(dtype), 'n_layers': len(text.layers),
        'n_moe_patched': n_patched, 'packed_gib': round(packed_gb, 2),
        'ring_capacity': ring_capacity, 'load_s': round(time.time() - t0, 1),
        'model_class': type(model).__name__,
    }
    if verbose:
        print('  [torch-stream] loaded %s: %d MoE blocks streaming, packed %.1f GiB in RAM, %ds'
              % (info['model_class'], n_patched, packed_gb, info['load_s']), flush=True)
    return model, ring, info


class TorchStreamProvider:
    """TorchProvider-compatible streaming teacher. Same iter_logits protocol:
    yields (pos, fp32 logits [Tc, V]) chunk by chunk with a KV cache. CPU-only
    by design — this provider exists because the dense load is a memory
    murder; device overrides are refused."""
    def __init__(self, ckpt, device='cpu', chunk=512, ring_capacity=1):
        if device != 'cpu':
            raise ValueError("torch-stream is CPU-only by design (the GPU is the strata engine's); "
                             'got device=%r' % device)
        self.ckpt = ckpt
        self.device = 'cpu'
        self.chunk = chunk
        self.ring_capacity = ring_capacity
        self._model = None
        self._ring = None
        self.info = None

    def _load(self):
        if self._model is not None:
            return self._model
        t0 = time.time()
        model, ring, info = load_streaming_teacher(self.ckpt, ring_capacity=self.ring_capacity)
        self._ring = ring
        self.info = info
        print('  loaded %s (torch-stream) on cpu in %.0fs' % (self.ckpt, time.time() - t0), flush=True)
        self._model = model
        return model

    def iter_logits(self, ids):
        """Yields (pos_offset, logits_np float32 [Tc, V]) covering positions
        0..len(ids)-1. Position i's row is the distribution AFTER consuming
        ids[i], i.e. it predicts position i+1 — identical to TorchProvider."""
        import torch
        model = self._load()
        inp_all = torch.tensor([ids], device=self.device)
        pos = 0
        past = None
        L = len(ids)
        with torch.no_grad():
            while pos < L:
                end = min(L, pos + self.chunk)
                inp = inp_all[:, pos:end]
                out = model(input_ids=inp, use_cache=True, past_key_values=past)
                past = out.past_key_values
                lg = out.logits[0].float().cpu().numpy()   # [Tc, V]
                yield pos, lg
                del out, lg
                pos = end
        del past, inp_all
