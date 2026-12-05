# ctrlgate pass-bias — Metal engine integration (2026-12-01)

Inference-side design + mechanism audit for folding the ctrlgate pass-bias
adapter into the Metal engine. Compile-validated only (no GPU run in this
pass); A/B numbers belong to a later measurement pass.

## 1. Training-side contract (verified against the actual artifact producer)

`payload/train_ctrlgate_cloud.py` saves `ctrlgate_adapter.pt` as

    {'pass_bias': {'bias': fp32 [4, 12, 2, 2, 2304]}, 'config': {...}}

dims = [kind(q/k/v/mlp), loop_layer(0..11, phys 6..17), pass_slot(0/1),
        gate(0=forget, 1=message), channel(2304)].

The gate math it patches (HF `Inkling2LoopMessageGate`):

    gh     = cat[norm(h), norm(msg)]          # unweighted RMS norm each half
    r      = down_proj(gh)                    # rank 64
    forget = tanh(forget_gate_proj(r) + b[0]) # bias INSIDE tanh, added in fp32
    msg    = tanh(message_gate_proj(r) + b[1])
    out    = (1 - forget) * h + msg * message

Pass slot: each gate fires once per messaged pass; the per-gate counter
mod (num_passes - 1) is reset once per training step, so slot = p - 1 for
pass p in {1, 2} of the fixed 3-pass checkpoint. Pass 0 has no messages
and is untouched.

NOTE on shape: the handoff said "[4 kinds, 18 loop layers, …]" — the real
artifact is 12 loop layers (`LOOP_END = 18` is the EXCLUSIVE physical index
end). The fold tool validates `[4,12,2,2,2304]` and rejects anything else.

## 2. Engine mechanism audit (ink_metal_runner.h + ink_metal_ops/mpp.metal)

The Metal engine implements the same message gates as the checkpoint's own
`controllers.{attn,k,v,mlp}.{down,gain,forget}_weight`:

- HF `q_message_gate` maps to engine `controllers.attn` (query input path),
  and `{k,v,mlp}_message_gate` to `controllers.{k,v,mlp}` — messages unbind
  in (q,k,v,mlp) order in both. kind index: q=attn=0, k=1, v=2, mlp=3.
- `gain_weight` = HF `message_gate_proj`; `forget_weight` = HF
  `forget_gate_proj`. Both no-bias linears on the rank-64 down-projection.
- Three execution paths, all computing the two logits in fp32 and applying
  `tanh(clamp(x,-15,15))` inside a fuse kernel:

  | path                       | logits produced by                              | tanh inside                    |
  |----------------------------|-------------------------------------------------|--------------------------------|
  | M <= 8                     | ink_ctrl_gf_64{,_bf16} fused GEMV+apply (regs)  | the same kernel                |
  | M > 8, non-MPP             | push_trunk_linear GEMMs into sg/sf buffers      | ink_ctrl_fuse_norm             |
  | M > 8, MPP trunk           | push_mpp_gemm packed [gain;forget] stride 4608  | ink_mpp_ctrl_fuse_gf_norm      |

  The fused kernels already apply the post-gate input layernorm, matching
  HF (`input_layernorm(q_message_gate(h, msg))`). The pipeline only runs on
  messaged passes (`has_msgs == true` i.e. `p_idx > 0`), exactly where the
  training patch fires: 48 firings per forward = 4 kinds x 12 loop layers.

- Mathematical equivalence: the bias must be added to the PRE-tanh fp32
  logit. All three paths produce the logits before tanh inside one kernel,
  so the correct injection is inside those kernels:
  `tanh(clamp((x + b), -15, 15))`. `x + b` is the identical fp32 add to
  training (logits are fp32 in all paths); the GEMM reduction order is
  untouched.

- No mathematical blocker found. Injection is equivalent by construction.

## 3. Integration design (opt-in, zero default-path delta)

- `--ctrlgate-bias FILE` CLI flag (serve binary) / `INK_CTRLGATE_BIAS=FILE`
  env; CLI wins. FILE is a safetensors written by
  `terminal/tools/ctrlgate_fold.py` with one fp32 tensor `bias`
  [4,12,2,2,2304] in the training bank's exact layout (C-order, channel
  contiguous).
- Runner loads it in `init()` into one zeroed GPU buffer
  (`b_ctrlgate_bias`, 442368 B) — `cx->alloc` is guaranteed zeroed, so the
  default path binds zeros; a `has_bias` constant argument additionally
  gates the add out of the kernel when no file is loaded, making the
  default path bit-identical by construction (not just numerically).
- Kernel changes (additive args only, no dispatch-structure change):
  `ink_ctrl_gf_64`, `ink_ctrl_gf_64_bf16`, `ink_ctrl_fuse_norm`,
  `ink_mpp_ctrl_fuse_gf_norm` gain two trailing args:
  `bias_pair` (device float*, base of the [forget, message] pair for this
  firing: offset `(((kind*12 + ll)*2 + slot)*2) * 2304` floats, forget at
  [0..2304), message at [2304..4608)) and `has_bias` (constant int). When
  set: `logit += bias[d]` before clamp+tanh.
- Pass-slot wiring: `run_visit(ip, visit, pass_idx, has_msgs)` already
  carries `pass_idx`; slot = `(pass_idx - 1) & 1` (messaged-pass counter
  mod 2, matching training exactly for the 3-pass checkpoint and consistent
  for pass_override > 3; INK_MAX_PASSES experiments are research-only).
  ll = ip - core_start.
- One-shot witness on stderr when the file loads:
  `[ink ctrlgate] pass-bias loaded: <file> (4x12x2x2x2304 fp32, |b|max=…)`.
- Not covered / deliberate: CUDA/SYCL runners unchanged (Metal-only task).
  `ink_ctrl_apply_norm` is pipeline-registered but never dispatched — left
  untouched. Prefill-pass reduction skips whole passes, but slot indexing
  is per-pass-number, so remaining firings keep the correct slot.

## 4. Verification contract

Compile-only pass (GPU production queue owns the hardware):

- ninja build of strata-inkling (+metal plugin) in engine/build/inkling-mac
- mock regression test_shared_prefix.py 59/59, default env and with
  INK_CTRLGATE_BIAS pointing at a synthetic fold output (the mock never
  reaches the Metal backend — this run proves zero interference in the
  shared serve/CLI layer only)
- ctrlgate_fold.py unit-verified in Python: real-layout synthetic .pt ->
  safetensors -> round-trip byte equality + shape/dtype/config validation,
  error paths for wrong shape/wrong dtype/missing tensor
- NOT covered here (needs GPU, later pass): on-device bit-exactness of the
  bias-off path (argued by construction: has_bias=0 removes the add, same
  instruction order otherwise), and bias-on quality/parity runs against the
  HF reference.
