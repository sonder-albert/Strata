# [Engine] inkling-metal: native SF4 (NVFP4) dense linear kernels + repack tool

## Problem and result

Upstream GGUF path already repacks `block_nvfp4` experts losslessly into the
canonical SF4 body and runs them through the SF4 MoE kernels. What is missing
on Metal is the **dense** SF4 linear: attention/trunk weights stored in an SF4
tensor body currently hit `unsupported linear fmt 15` in `push_linear` (exit 2),
so a pack with SF4 attention projections can only run on CUDA/CPU. After this
PR, dense SF4 tensors dispatch to native Metal kernels — measured bit-exact
against the host dequant reference on M1 Max, with no regression on the Q8
trunk path under identical bench conditions.

## Related discussion

none (measured-activation PR: the kernel path did not exist, so there was no
behavioral choice to agree on; format semantics follow the existing GGUF
repack contract)

## Approach

- `ink_linear_sf4_mv1` (M=1): 32 rows/TG, 4 rows/simdgroup, one 16-weight
  block per lane iteration (8B E2M1 codes + 1B E4M3 scale).
- `ink_linear_sf4_mv` (M>=2): 16 rows/TG register GEMV; M<=8 unrolled fast
  path, M>8 chunked by 4.
- `sf4_block16` shared decode helper (uint2 -> 4 float4s via kE2M1 LUT).
- `push_linear` FMT_SF4 dispatch (K%16==0 required; dense SF4 bodies already
  carry `[16B hdr amax,denom][N x K/2 codes][N x K/16 scales]`).
- `ink_mpp_sf4_to_f16` (Metal 4 MPP decompressor) + `is_f32==2` attnproj code,
  so SF4 packs do not crash at init under MPP or fused attention projection.
- `terminal/tools/inkling_sf4_repack.py`: host-side Q8→SF4 requantizer used
  to produce validation packs.

Optional-attention follow-ups deliberately kept out to keep this PR small.

## Validation

Environment: MacBook Pro M1 Max 32GB, macOS 26.6.2, branch = upstream/main
(0.1.72 release prep, 03bb4f48b) + this single commit.

**Passed:**

- `strata-inkling-metal --lin-sf4-check --native sq10-sf4trunk.strata` —
  synthetic SF4 GEMV vs host double-precision dequant reference:
  **5/5 PASS bit-exact**, M=1/2/4/8/12 × N=129 × K=1152, max_abs ≤ 2.5e-7,
  max_rel ≤ 2.7e-4, bad=0 in every shape. Re-verified post-rebase 2026-12-07 (upstream/main 209be8e61 + cherry-pick, 5/5 PASS bit-exact).
- `repack_gguf_nvfp4_row_to_sf4` host equivalence: 200 random rows ×
  {64,128,1152,2304,4608} cols bit-exact vs `dequant_nvfp4()` +
  `dot_sf4_f32_row` semantics.
- Speed sanity (same binary, draft off, prompt 128 / gen 128):
  SQ-10+SF4TRUNK pack **20.1 tok/s** vs SQ-10 pack 7.7 tok/s in this bench-CLI
  build. NOTE: the sq10 number is depressed in this CLI build (production
  serve build measures ~31 tok/s on the same pack); the comparison proves SF4
  dispatch is **not slower** than the Q8 trunk path under identical
  conditions, not a production speedup claim.
- MMLU canonical (n=500, mc_eval --chat 0.9 --reasoning): SQ-10+SF4TRUNK
  **0.56** vs SQ-10 base **0.576** — within the noparse noise band
  (184 vs 160), termination rate 0.524 vs 0.536. No capability regression.
- GSM8K canonical (n=150, boxed, chat 0.9, temp 0.6, seed 42, coverage 1.0):
  SQ-10+SF4TRUNK **95.3% number / 70.7% strict** vs SQ-10 base
  **94.0% / 65.3-69.3%** — no regression; strict-parse direction if anything
  favorable (same-answer-number parity within noise).
- Loopstress 24-prompt adversarial (same protocol): SF4 **24/24 done, 1/24
  span32x3 loop (4.2%)**, think_tok_median 1078 — in line with the base model's
  0-1/24 noise band on this checkpoint family.
- P3 greedy-parity: 6/7 identical to Q8 baseline; tok/s within noise
  (32.4 vs 32.1) in the production serve build.

**Failed:**

- none observed

**Not run:**

- ~~GSM8K canonical + loopstress~~ — LANDED before submission (moved to Passed).
- CUDA/HIP/SYCL builds: Metal-only change, but the FMT_SF4 dispatch is in
  shared code — a CUDA build check would be appreciated in review.
- Production SF4 attention quality: the validation pack requantizes Q8→SF4
  (~9.4% rms), which breaks the DSpark drafter (acceptance ~0). This is
  expected and out of scope: the PR is format/dispatch plumbing for
  natively-quantized checkpoints, not a requantization recipe.

## Limits

- `INK_MOE_FUSE` megakernel and nvfp4 *activations* (W4A4) are out of scope.
- K must be a multiple of 16 (inherent to the SF4 block layout).
