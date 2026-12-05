# [Engine] fix raw HF safetensors trunk norms read as F32 — widen BF16 vectors at load

## Problem and result

Loading the official `thinkingmachines/Inkling-2-Mini` safetensors directly
(`--native model-00001-of-00001.safetensors` or a converted bf16 `model.safetensors`)
produced **pure garbage output on every GPU backend**, while `.strata` packs of the
same weights were correct.

Root cause: the HF checkpoint stores every rank-1 norm vector
(`embed_norm`, `attn_norm`, `mlp_norm`, `q/k/v_input_norm`, final `norm`) and the
`q/rel l2_clip.scale` tensors as **BF16**, but the backend kernels read them through
`device const float*` / `const float* __restrict__`:

- Metal: `ink_embed_bf16` (norm_w `const float*`), `ink_rms_norm` (w `const float*`),
  `ink_qr_clip_tau` (q_scale/r_scale `const float*`)
- CUDA: `k_ink_embed_norm` (emb_norm_w `const float* __restrict__`), same pattern downstream
- HIP/SYCL share the same F32-read convention

The squant packer already upgrades exactly these tensors to FP32
("exact FP32 for tiny sensitive control tensors, norms, routers, biases, sinks"),
which is why `.strata` packs were correct — and why the bug only shows on the direct
safetensors path this PR's ancestor (#6520) added. It is also the same bug class the
GGUF loader already fixes for the drafter trunk (`ink_widen.hpp`: rank<=1 / norm / bias
widened to F32); the trunk side of the safetensors adapter simply missed it.
A BF16 1.0 read as raw F32 is ~4.6e-41 — embeddings and every normalized activation
were effectively unscaled noise, hence garbage from the very first op.

Fix: in the safetensors adapter's trunk loop, apply the same widening the drafter
loop already uses — rank≤1/norm/bias tensors plus the small rank-2 `l2_clip.scale`
tensors ([24,128]/[24,16], read as F32 by `ink_qr_clip_tau`) in BF16/F16 are widened
to F32 in the virtual Section-1 image (fmt 101, bytes ×2). Big matrices keep their
BF16 kernels; already-F32 tensors (e.g. `attn_res` queries) pass through unchanged.

## Evidence

Before: garbage tokens from the first generated token, both HF-NVFP4 and HF-BF16 variants.
After: [RUNTIME-EVIDENCE-PENDING — gpu_queue4 leg1 compares sq10.strata vs hf-bf16 vs
hf-orig generations on the same prompt; will paste outputs before undrafting]

CPU manifest test (8/8 pass): embed_norm/attn_norm/q_l2_clip/rel_l2_clip land at fmt 101
with doubled bytes; embed.weight/wq_du stay BF16; attn_res queries stay F32.
Mock backend regression: test_shared_prefix.py 34/34 PASS.

## Scope notes

- No behavior change for `.strata` packs or GGUF (their loaders already produce F32 norms).
- No new dependencies; reuses `ink_widen16_to_f32` from `strata/core/ink_widen.hpp`.
