# NVFP4 streaming teacher — integration validation (2026-12-02)

Status: **all runnable gates PASS.** One integration leg not run (strata
student — the GPU is held by a running serve instance; teacher-leg evidence
is complete and independent).

## What this is

`tools/stream_teacher.py` implements the `torch-stream` provider for
`tools/kld_eval.py`: the packed NVFP4 checkpoint (`hf-orig`, 19.5GB) is loaded
WITHOUT the transformers full-expert dequant (~50GB — the memory murder of
2026-12-01). The dense trunk loads normally through transformers (every
non-expert path is byte-for-byte the reference implementation); every
`Inkling2LoopSparseMoeBlock.forward` is rebound to a streaming implementation
that reads dequantized expert weights from a disk cache
(`strata-fork/stream-expert-cache/`, raw bf16, 50GB) and computes expert GEMMs
in fp32.

## Critical correctness findings (root causes of the initial semantic breakage)

The first integration produced garbage logits (no "Paris", ppl 325 — see
SEMANTIC-PROBE-EVIDENCE.md). Two independent bugs, both proven against
zero-memory captures of the TRUE transformers conversion output
(`~/dageno-modelbench/refconvert_L0/L20_*.pt`):

1. **w13 row permutation was inverted.** The checkpoint stores expert w13 rows
   INTERLEAVED (even rows = gate, odd rows = up). transformers'
   `Interleave(dim=1)` conversion op DE-interleaves them into gate-first layout
   (captured row mapping: ref row r ← ckpt row 2r for r < I; ref row I+r ←
   ckpt row 2r+1). `nvfp4_torch.interleave_gate_up` implements the inverse
   permutation — applied to checkpoint-order input it scrambles gate/up rows,
   so SwiGLU paired wrong rows. (The earlier VALIDATION.md bitwise claim
   covered only the raw dequant math, not the row permutation.)
   `stream_teacher.dequant_layer_to` now de-interleaves correctly and matches
   the true transformers param **bitwise (2304/2304 rows on layer 0)**.

2. **The reference dequant rounds packed inputs to bf16 first.** The loader
   casts scale (fp8) / amax (fp32) / denominator to the destination param
   dtype (bf16) BEFORE the conversion op runs. Dequantizing with the exact
   fp8/fp32 inputs differs from the true reference in ~25% of elements
   (max 2e-3); with bf16-rounded inputs it is **bitwise identical** — verified
   on gate_up AND down, layer 0 (NVFP4) and layer 20 (MXFP8). MXFP8 inputs
   survive the bf16 cast losslessly (fp8e4m3 ⊂ bf16, u8 ⊂ bf16).

Caveat for other consumers: `hf-bf16/model.safetensors` stores experts in the
raw checkpoint interleaved row layout — it is NOT a valid oracle for the
runtime `gate_up_proj` layout. `nvfp4_torch.interleave_gate_up` retains the
wrong permutation; the correct de-interleave lives in
`stream_teacher.dequant_layer_to`.

## Gates (all measured, none estimated)

| gate | result | evidence |
|---|---|---|
| dequant bitwise vs true transformers param (L0 NVFP4, L20 MXFP8, gate_up + down) | **PASS bitwise** | refconvert_L0/L20 captures vs `dequant_layer_to` |
| semantic: "The capital of France is" → Paris in top-3 | **PASS: Paris top-1** (logit 27.29; runner-up 25.85) | stream_semantic2.log |
| semantic: natural-sentence teacher-forced ppl < 20 | **PASS: ppl 2.41** (mean NLL 0.880, 24 positions) | stream_semantic2.log |
| positional sanity on eval row (mini_chat[:64]) | PASS: early boilerplate mean NLL 9.0 (special-token cold start), late-context mean NLL 4.16 with semantically correct predictions (` road`, `\n` exact top-1 hits) | stream_positional.log |
| kld_eval `--self-check` torch-stream vs torch-stream must be zero drift | **PASS: kld=0.00000 tv=0.00000 top1=1.0000** over 128 positions, 2 rows | kld_selfcheck.log, kld_selfcheck_mini.json |
| kld_eval memory: peak RSS over the full self-check run (load + 2 rows × 64 pos) | **PASS: 4.28 GiB** ≪ 26 GiB cap (macOS compresses the file-backed cache; ps-sampled every 2s) | kld_selfcheck sampler |
| memory: disk-cache build (one-off, standalone) | PASS: 16.7 GiB transient peak, 75-91s | cache_build2.log |
| end-to-end integration `--student-provider strata` | NOT RUN — GPU serve instance busy; teacher leg alone exercises the full iter_logits chunk+KV protocol in the self-check | — |

## Memory design notes

- Packed expert tensors are never materialized during model load: the
  transformers conversion op is patched to emit correct-shape META tensors,
  and `core_model_loading._materialize_copy` is patched to skip materializing
  quantized packed dtypes entirely (the original killer: ~15GB of packed data
  materialized just to be discarded — the rc-143 kills during early testing).
- Steady state: dense trunk ~2-4GB + one expert layer transient ~2.1GB bf16
  (+ fp32 cast copies in the GEMM) + one logits chunk; kernel page cache
  accelerates re-reads without counting toward RSS.
- fp32 expert GEMMs: measured 698 GFLOP/s vs 94 GFLOP/s for bf16 on this
  machine's CPU (256×2304×4608 tile), AND strictly more precise than the
  reference bf16 gemm (which rounds each expert output element to bf16 before
  fp32 accumulation). Correctness is anchored by the bitwise weight equality;
  the compute upcast is a precision improvement, not a deviation.

## Performance (CPU, causal_conv1d reference fallback)

- model load: ~20-30s (disk-cache hit), ~3s when the OS caches are warm
- forward: ~40s for a 5-token prompt, ~45s for 64 tokens, ~107-140s per
  64-token row inside kld_eval (includes scoring). A full 2048-token row is a
  ~1-hour-scale measurement, as designed.

## Unfinished / follow-ups

- Full-length rows (624-2048 tokens) not yet soaked end-to-end; mini rows
  (64 tokens) validated the complete protocol.
- The strata-student mixed-mode integration test remains for when the GPU is
  free — expected to be a pure driver exercise since the dense-side sparse
  adaptation (`adapt_dense_rows`) is provider-agnostic.
- `nn.Linear` lm_head and attention still run in bf16 (unchanged transformers
  trunk); a full-fp32 trunk variant could be explored if speed matters.
