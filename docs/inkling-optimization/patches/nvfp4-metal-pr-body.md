# Metal: dense SF4 (NVFP4) trunk matvec

Upstream GGUF path already repacks `block_nvfp4` experts losslessly into
the canonical SF4 body and runs them through the SF4 MoE kernels. What
is missing on Metal is the **dense** SF4 linear: attention/trunk weights
stored in an SF4 tensor body currently hit `unsupported linear fmt 15`
in `push_linear` (exit 2), so a pack with SF4 attention projections can
only run on CUDA/CPU.

This PR adds:

- `ink_linear_sf4_mv1` (M=1): 32 rows/TG, 4 rows/simdgroup, one
  16-weight block per lane iteration (8B E2M1 codes + 1B E4M3 scale).
- `ink_linear_sf4_mv` (M>=2): 16 rows/TG register GEMV; M<=8 unrolled
  fast path, M>8 chunked by 4.
- `sf4_block16` shared decode helper (uint2 -> 4 float4s via kE2M1 LUT).
- `push_linear` FMT_SF4 dispatch (K%16==0 required; dense SF4 bodies
  already carry `[16B hdr amax,denom][N x K/2 codes][N x K/16 scales]`).

Optional-attention follow-ups in the same direction (kept out to keep
this PR small): `ink_attnproj_fused_mv1` is_f32 code 2 (SF4 inside the
fused attention-projection kernel) and `ink_mpp_sf4_to_f16` (Metal 4
MPP decompressor; without it SF4+MPP crashes at init).

## Validation

- `--lin-sf4-check`: synthetic SF4 GEMV vs host `dot_sf4_f32_row`,
  5/5 bit-exact on M1 Max.
- `repack_gguf_nvfp4_row_to_sf4` dequant equivalence proven on CPU:
  200 random rows x {64,128,1152,2304,4608} cols bit-exact vs
  `dequant_nvfp4()` + `dot_sf4_f32_row` semantics.
- Quality (measured on a SQ-10 + SF4-repacked trunk pack,
  `sq10-sf4trunk.strata`): P3 6/7 identical to Q8 baseline; tok/s within
  noise (32.4 vs 32.1). NOTE: the repack requantizes Q8->SF4 (~9.4% rms)
  which breaks the DSpark drafter; production SF4 attention wants a
  natively-quantized checkpoint - this PR is the format/dispatch
  plumbing that makes that possible.

## Not in scope

- Fused MoE megakernel (`INK_MOE_FUSE`) — separate perf PR.
- nvfp4 *activations* (W4A4) — weights only.

## Patch verification (2026-11-29, host-side MTL JIT)

The diff's codec block was extracted into `ink_metal_codecs.metal`'s decl
prefix and compiled via `newLibraryWithSource` on the local M1 Max:
`ink_linear_sf4_mv` + `ink_linear_sf4_mv1` compile clean (2 kernels, no
warnings). Runner dispatch wiring (`push_linear` FMT_SF4, `p_lin_sf4_*`
pipelines, `ink_mpp_sf4_to_f16` registration, `is_f32==2` attnproj code) is
already present locally at ink_metal_runner.h:301-302,1028-1036,730,1543.
GPU-execution validation (`--lin-sf4-check` 5/5 bit-exact + P3 6/7 + tok/s)
was measured earlier on this machine; the wedge blocks re-running it now,
but the patch payload itself is syntactically complete and compilable.
