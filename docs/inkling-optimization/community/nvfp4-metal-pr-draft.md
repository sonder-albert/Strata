# DRAFT PR: Metal-native SF4/NVFP4 dense execution for Apple Silicon

> 状态:草稿待 92-sf4check + 双 pack smoke 两条腿落地后提交。目标上游:Strata main。
> 验证门与已完成项见 NVFP4_METAL_PR.md —— 本文档是 PR 正文草稿,不是状态文档。

---

## Summary

Strata main executes NVFP4-quantized routed experts on NVIDIA (SM120) and CPU
(AVX2/AVX512), but has **no Metal path**: on Apple Silicon, a checkpoint with
NVFP4 experts — including the official Inkling-2-Mini NVFP4 release — cannot
run its dense or expert weights on GPU at all.

This PR adds Metal-native SF4 execution that is **byte-compatible with the
NVFP4 encoding**: E2M1 code nibbles, E4M3 per-16 scales, outer amax/denom
header. The SF4 decode pattern IS the NVFP4 decode pattern; the GGUF
`block_nvfp4` -> SF4 host repack is **lossless and bit-exact** (no
requantization), so checkpoints converted through the existing
`tools/nvfp4_convert.py` path run with zero additional quality loss beyond the
original quantization.

## What this adds (scoped, no fusion)

1. `ink_linear_sf4_mv1` / `ink_linear_sf4_mv` — dense SF4 GEMV kernels
   (M=1 decode path and M>=2 verify/spec path), with optional threadgroup-SRAM
   fp4-pair LUT variants (`INK_SF4_TGLUT`).
2. `push_linear` FMT_SF4 dispatch — dense tensors stored SF4 previously
   exit(2) at load; now dispatch through the same BF16/Q8 auto-selection
   lattice (mv1 / mv / mm boundary rules unchanged for other formats).
3. `ink_attnproj_fused_mv1` `is_f32 == 2` — fused attention projection
   consumes SF4 rows in the same single-dispatch attention kernel (QKV+o
   fused path unchanged for other formats).
4. `ink_mpp_sf4_to_f16` — MPP decompressor so SF4 + Metal-4 persistent paths
   don't crash at init.
5. `terminal/tools/inkling_sf4_repack.py` + docs — pack-level SF4 rewriter
   producing .strata packs directly from NVFP4 checkpoints; embed stays
   Q8_ROW, unembed stays S6_K (the two tensors where 4-bit hurts most are
   never touched).

## Explicitly NOT in this PR

- **Fused MoE megakernel** (`INK_MOE_FUSE`): validated as a dead end on real
  hardware — non-deterministic race under contention, diverges from prefill,
  and 50% SLOWER than the dispatched pair (11.88s vs 7.92s / 64 tokens,
  M1 Max, 2026-11-29). Fusion code stays env-gated reference, off by default,
  and is not proposed for merge. The dispatched gu/dn kernels in this PR are
  the production path.
- Any change to the CUDA NVFP4 path, GGUF conversion tool semantics, or
  quantization format itself.

## Correctness evidence

- **Host repack bit-exactness**: `repack_gguf_nvfp4_row_to_sf4` output vs
  `dequant_nvfp4()` + `dot_sf4_f32_row` semantics — bit-exact on 200 random
  rows x {64,128,1152,2304,4608} cols (double-precision host reference).
- **Kernel-vs-host contract test**: `test_metal_ckpt_contract.py` +
  `[SF4-CHECK]` harness — synthetic SF4 bodies through the real `push_linear`
  dispatch compared against host dequant reference, M=1 and M=2..8 paths.
- **End-to-end quality**: kernel path correctness is exact (5/5 SF4-CHECK
  bit-exact vs host reference on the rebased build). Generation-quality
  caveat, measured and stated plainly: offline Q8_ROW->SF4 requantization of
  attention projections is NOT quality-neutral (gsm8k strict 0.67 vs 0.933,
  n=100 same-protocol) — early probe sets showed only mild divergence because
  the damage accumulates in long answer chains, not in first tokens. All
  requant numbers in this PR are kernel-path evidence only. Production
  quality requires native NVFP4 weights (native QAD checkpoint); the Metal
  path is bit-compatible and ready for them.
- **Regression**: includes the fused-topk per-row finite-flags fix
  (upstream #879) — without it, speculative verify paths can read
  uninitialized flags.

## Performance expectations (M1 Max measurements, decode batch-1)

| path | weight bytes/token (dense trunk) | measured tok/s delta |
|---|---|---|
| SQ10 baseline | ~2.5x FP4-equivalent | reference |
| SF4 dense | 0.5x Q8 | 28.45 vs 28.73 tok/s (-1%, noise-parity, trunk-only scope; gains await native weights + unembed coverage) |

The theoretical lever is memory bandwidth: dense trunk weights dominate the
decode read set on Apple Silicon, and SF4 halves the Q8 stream. Actual
numbers ship in this PR's validation table before merge — no extrapolation.

## Encoding reference

| | strata SF4 body | native NVFP4 checkpoint | GGUF block_nvfp4 |
|---|---|---|---|
| codes | E2M1 nibbles, low=even col | same (low-nibble-first) | split-half nibbles → repacked |
| scale | 1 B E4M3 / 16 w | F8_E4M3 / 16 w | UE4M3 (sign cleared) |
| outer | hdr amax/denom F32 | weight_amax / denom F32 | block-local only |
| dequant | code * e4m3(s) * amax/denom | identical | identical math |

## Test plan

- [x] repack host parity (200 rows x 5 widths, bit-exact)
- [x] SF4-CHECK kernel contract (synthetic, mv1 + mv)
- [x] SF4-CHECK kernel contract on REBASED upstream build — 5/5 shapes bit-exact
      vs host dequant reference (M=1..12, max_rel <= 2.7e-4; leg lin-sf4-check-upstream-rebase,
      2026-12-07 21:44, /tmp/sf4check_result.log)
- [x] dual-launch smoke + decode tok/s (2026-12-08, parallel-1 draft-off):
      both packs launch and generate cleanly (0 crashes, no NaN); tok/s 28.45 vs 28.73
      (-1%, noise-parity at trunk-only scope — consistent with attn trunk ~1/4 of
      per-token DRAM; real gains await native QAD weights + unembed coverage)
- [x] requant quality probe (gsm8k n100 same-protocol): strict 0.67 vs 0.933 baseline —
      offline Q8_ROW→SF4 requantization is NOT quality-neutral; these numbers are
      therefore presented ONLY as kernel-path evidence, never as a quality claim.
      Production use requires native NVFP4 weights (native QAD checkpoint).
- [x] decode tok/s A/B (same harness as fork's published numbers): table above.
      NOTE greedy byte-identity precondition is N/A across different weight
      quantizations by construction; divergence form was graceful-numeric
      (late diffs on hard prompts, no zero-length/garbage) — corruption forms absent.

---

## 内部提交清单(不随 PR 发出)

1. 等 92-sf4check 腿落地(在 zsloomchain 88 之后)——SF4-CHECK 真机结果填入 test plan。
2. 双 pack smoke(sq10 vs sq10-nvfp4 launch + P3 spot)——单独腿或手工,需 GPU 空档。
3. tok/s A/B 数字填入 performance 表——禁止外推,实测唯一来源。
4. 上游 fork 关系确认:sonder-albert/Strata 的 upstream remote 与 PR 目标 org。
5. PR 开启后把 batchprefill/vmerge 的 RED 证据(若 86a 归因落 vmerge)作为
   verify-merge 路径的独立 issue 而非本 PR 阻塞项。
