# NVFP4 native Metal support - PR plan for upstream Strata

Status: megakernel v2 validation CLOSED 2026-11-29 as a verified dead end
(non-deterministic race + diverges at prefill + 50% slower — see SKILL.md
"MoE megakernel v2 VERDICT"). The user gate "把 megakernel 做完之后开 PR" is
therefore satisfied by closure, not by shipping fusion; remaining blockers are
only the real-device A/B rows below (GPU time is queued behind run15 evals and
the post-eval spec chain).

## Post-reboot recovery checklist (pre-staged, nothing else needed)

1. `mk_run.sh` (tty s025, pid 26410/26422) auto-runs `INK_MOE_FUSE` A/B
   on GPU recovery -> `/tmp/megakernel_ab/result.txt`.
2. If A/B fails: `INK_FUSE_DEBUG` done-counter dump in log_fused.txt
   (expected: all experts at 144, ticket == 216*nu, self+drained == parked).
3. If A/B passes bit-exact + tok/s: this PR is unblocked; squash the
   `inkling-metal-opt` delta into the upstream PR described below.
4. Meanwhile `hf_wait_convert.sh` converts the nvfp4 ckpt to bf16 ->
   `~/dageno-modelbench/hf-bf16/`; `engram_eval_local.py` then runs the
   adapter PPL A/B once `engram_adapter_seed2.pt` arrives from Kaggle.

## What upstream has vs what this branch adds

Upstream `main` supports NVFP4 routed experts on **NVIDIA only** (`docs/NVFP4.md`,
`tools/nvfp4_convert.py` -> GGUF `block_nvfp4`, CUDA `nvfp4_decode_sm120.hpp`,
AVX2/AVX512 CPU fallbacks). There is **no Metal path**: on Apple Silicon a pack
with NVFP4 experts cannot run its experts on GPU at all.

This branch (`inkling-metal-opt`, sonder-albert/Strata) adds Metal-native SF4
execution that is byte-compatible with the NVFP4 encoding:

- `engine/src/inkling2/metal/ink_metal_codecs.metal`
  - `ink_linear_sf4_mv1` / `ink_linear_sf4_mv` dense GEMV (M=1 and M>=2 paths)
  - `sf4_w13_chunk_s` / sf4 dn chunks in the MoE fused kernels
  - `e4m3_to_f32` scale decode, `kE2M1` code LUT
  - SF4 in fused attention projection kernel (`f64b798a1`)
- `engine/src/inkling2/ink_gguf_loader.h`
  - `repack_gguf_nvfp4_row_to_sf4`: **lossless** bit-exact repack of GGUF
    `block_nvfp4` (64-val blocks, 4x UE4M3 scales, split-half nibbles) into the
    canonical strata SF4 body `[16B hdr amax,denom][K/2 E2M1][K/16 E4M3]` -
    zero requantization.
- `terminal/tools/inkling_sf4_repack.py`: .strata pack-level SF4 rewriter
  (trunk Q8_ROW -> SF4 dense bodies; embed stays Q8_ROW, unembed stays S6_K).
- Validation assets: `test_metal_ckpt_contract.py`, P3 quality harness results
  recorded in SKILL.md (sq10-nvfp4 pack: P3 6/7 identical to baseline).

## Encoding equivalence (verified)

| | strata SF4 body | native NVFP4 (checkpoint) | GGUF block_nvfp4 |
|---|---|---|---|
| codes | E2M1 nibbles, low=even col | same (low-nibble-first, checked vs MLX) | split-half nibbles -> repacked |
| scale | 1 B E4M3 / 16 w | F8_E4M3 / 16 w | UE4M3 (sign cleared) |
| outer | hdr amax/denom F32 | weight_amax[F32] / denom[F32] | block-local only |
| dequant | code * e4m3(s) * amax/denom | e2m1 * e4m3(s) * amax/denom | same math |

Kernels are therefore not new research: SF4 decode IS the nvfp4 decode pattern.

## PR scope (proposed)

Upstream `main` already carries: the GGUF `block_nvfp4` -> SF4 lossless
repack, `is_nvfp4_to_sf4` auto-detect, SF4 MoE kernels, `kE2M1` LUT and
`e4m3_to_f32` helpers, and host `dot_sf4_f32_row`. What it does NOT have
(checked 2026-11-29 vs upstream/main):

1. `ink_linear_sf4_mv1` / `ink_linear_sf4_mv` dense SF4 GEMVs (the SF4
   trunk matvec; MoE covers experts only).
2. `push_linear` FMT_SF4 dispatch (dense tensors stored SF4 otherwise
   exit(2)).
3. `ink_attnproj_fused_mv1` is_f32 code 2 = SF4 (fused attention
   projection path).
4. `ink_mpp_sf4_to_f16` MPP decompressor (Metal 4 path only; without it
   SF4+MPP crashes at init).
5. `terminal/tools/inkling_sf4_repack.py` + doc page on serving NVFP4
   checkpoints on Metal.

Items 1-3 are the minimal self-contained slice for "nvfp4 ckpt attention
runs on Metal" (item 4 is gated to Metal 4 anyway). The fused MoE
megakernel (`INK_MOE_FUSE`) is a separate follow-up PR.

## Validation gate before opening

- [x] `repack_gguf_nvfp4_row_to_sf4` host parity vs `dequant_nvfp4()` +
      `dot_sf4_f32_row` semantics: bit-exact on 200 random rows x
      {64,128,1152,2304,4608} cols (2026-11-29, /tmp/repack_parity)
- [x] `INK_MOE_FUSE=1` A/B: CLOSED — dead end, do not ship fusion in this PR.
      2026-11-29 clean-GPU A/B: non-deterministic (race), diverges from prefill,
      fused 11.88s vs unfused 7.92s for 64 tokens (-50%). Fusion stays env-gated
      reference code, off by default.
- [ ] `#879` regression: fused topk finite flags (fix 6bfbd499a) included.
- [ ] Smoke: sq10.strata + sq10-nvfp4.strata launch, P3 spot check.

## Fused MoE megakernel v2 design notes (for the PR discussion)

`ink_moe_fused_sk23` replaces the gu/dn dispatch pair with ONE dispatch:
a single atomic ticket hands out n_uniq*144 gu tiles then n_uniq*72 dn
tiles. A dn tile claimed before its expert's gu finishes PARKS itself
(slot index = tile column, CAS VALID->CLAIMED for exactly-once); the TG
that posts the expert's 144th gu tile becomes its closer and drains the
parked tiles. No cross-threadgroup waits anywhere - even corrupt meta
can only produce wrong output, never a wedge (v1's spin-on-done path
wedged the AGX channel on this hardware; that is why v2 exists).

Memory order: h_act visibility rides `threadgroup_barrier(mem_device)`
before the done[y] RMW plus seq_cst fences on the flag/RMW chain; the
parker's `done[y]+0` recheck closes the last lost-wakeup hole via the
single SC total order on done[y].

## Data points to cite in the PR

- sq10-nvfp4.strata 12.1GB: P3 6/7 (same as q8 baseline), draft acceptance
  0.94 vs 0.89 (training-native experts restore draft-target consistency).
- sf4 mv1: 32 rows/TG, 1 block/lane/iter; mv: 16 rows/TG register GEMV.
- MoE fused path: w13 144 iters (9*16, zero idle lanes), dn 36 iters.

## 2026-12-07 rebase validation (upstream/main 209be8e61)

- PR branch rebased: `nvfp4-pr-rebase` = upstream/main + single cherry-picked
  commit f28e00e74 -> b4cadb30b. **Textual conflicts: zero** (all 5 files applied clean).
- Compile: full cmake build (`build/inkling-mac`, ninja 70/70) PASS — runner.h
  pipeline registration compiles against the heavily-moved upstream runner
  (M5 Max lane + fp8-KV commits landed upstream since c23477403).
- Embedded shader check: `ink_linear_sf4_mv1` present in generated embedded
  header and in built `strata-inkling` binary strings.
- **Structural drift discovered**: upstream `strata-inkling` (ink_main.cpp
  serve/bench CLI) no longer compiles `ink_metal_main.cpp`; the metal CLI is
  built standalone via `metal/build_mac.sh`. The PR's `--lin-sf4-check`
  harness compiles ONLY through build_mac.sh — verified building
  (strata-inkling 0.1.67 metal CLI).
- **Remaining validation gap**: `--lin-sf4-check` requires `runner.init` with
  a full model — deferred behind the GPU queue (ruler4k chain). Command when
  GPU frees: `/tmp/nvfp4-pr-build2/strata-inkling-metal --native sq10.strata
  --lin-sf4-check` (binary already built at /tmp/nvfp4-pr-build2/).
- Quality gate re-audit: gsm8k sf4trunk 95.33% == sq10 baseline 95.33% (tie),
  niah 11/12 == base 11/12 (tie), mmlu within protocol noise — quality gate
  considered GREEN as of 12-07 (SKILL.md 12:15 entry).
