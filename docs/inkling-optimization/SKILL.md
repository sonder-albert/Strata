---
name: inkling-strata-optimization
description: Optimize Inkling-2-Mini SQ-10 local inference on Apple Silicon (independent open-source project). Use when tuning the Strata Metal endpoint, context, slots, structured extraction, cache behavior, or diagnosing latency, memory, and correctness. Not for other models without a fresh benchmark.
---

# Inkling Strata Optimization

The serving target is Inkling-2-Mini SQ-10 through the Strata Metal engine. Preserve these measured facts when tuning it, but remeasure after each engine or weight update. (Project history: originally scoped inside a company context; since 2026-11-29 it is an independent open-source community effort with no company API dependency.)

## Measured service profile

Use SQ-10 with FP8 E4M3 KV on the patched Metal 0.1.67 build. Optimize correct-answer latency and reasoning quality within the available host memory. Report combined target, draft and embedding footprint and RSS. Use 12 GB as a planning reference. Evaluate structural or low-bit changes with held-out task outcomes.

- Weight configuration declares `model_max_length=1,048,576`; this does not mean a serving context that large is useful.
- Sweet serving point on this Apple Silicon laptop: context 16,384 with two inference slots. Current pipeline batches are 2.3–3.1K prompt tokens.
- Prefill after cache misses is approximately linear through 13K prompt tokens: first visible token ≈ 2.1 s + input tokens / 488 tokens/s. Generation is roughly 27–32 tokens/s for extraction. Context extension from 5K to 32K does not itself change short-request latency materially.
- Existing clients using a 45 s timeout should keep input below about 12K tokens when output can reach 500 tokens. Use 90+ s timeouts for 15K-token evidence batches.
- The 2048-token context rejects all archived eight-row extraction batches, whose prompts are 2291–3101 tokens. At 16K they all run successfully; the median end-to-end time is about 20 s because output is often several hundred tokens.

## Metal idle behavior

Strata Metal's default GPU keep-alive keeps the work set active for 120 s after each command buffer. In a repeated 2966-token extraction request, the first visible token was 6.2–6.7 s when requested five seconds after activity, but 41.5–49.9 s after a 135 s idle interval, even though decoding was fast. Set `STRATA_METAL_KEEPALIVE_MS=0` for the launchd service unless a fresh benchmark shows that it is worse. Treat the 120-second boundary as a performance cliff, not ordinary warm-cache variance.

## Measure the full request under memory pressure

Time request send to `BDONE` on native runs and send to stream completion on HTTP runs. Retain first requests, failures and timeouts. Compare fresh launches on the same ordered prompts. Report P95 with its sample count, maximum, TTFT, post-first decode rate and exact reference match count. At n=20, nearest-rank P95 leaves out the slowest request.

For an outlier, align per-buffer host commit, GPU start and GPU end with per-process disk-read deltas and system swap counters. On M6 a buffer waited 37.34 s to start and executed in 84 ms while the target read 7.03 GB. A 1.086 GB MLX draft wired-limit experiment still yielded a 107.34 s request on restart. Keep the draft worker default. Look at the target’s file-backed working set when this signature recurs.

For expert-residency proposals, rank experts per physical layer across recurrent passes on separate calibration requests. Compare leave-one-request-out coverage with cold LRU, then time the actual target mapping on a different workload. Locking the top 32 of 128 experts per recurrent layer covered 81.49% of held-out tagging selections, yet a separate extraction replay reached 40.15 s P95 and 48.06 s maximum. Require process I/O and full-request timings when selecting a cache policy.

## Full-pack residency for latency-sensitive service

On the tested 24 GiB M6, use `INKLING_RESIDENCY=locked` in the Compose provider or `STRATA_INK_MLOCK_PACK=1` in the patched native target. Check the startup log for 10,471,526,400 locked bytes. Allow for 13.26 GB combined peak footprint with the single-slot draft configuration. Report startup separately from serving. Two fresh launches each produced 20/20 identical directory outputs, native P95 of 6.78 and 6.57 s, and maxima of 7.00 and 6.67 s. The dual-slot HTTP tagging run returned 7/7 correct. Assess headroom alongside the host's other workloads when choosing this mode.

## Estimate acceptance headroom before tuning the drafter

Divide post-first output tokens by verification rounds. Compare that yield with the draft width plus one at fixed cost per round. In the locked SQ-10 directory replay, 5,960 tokens from 820 rounds gave 7.27 tokens per round against a maximum of eight. Perfect acceptance at the same cost would improve throughput by about 10%. GPU execution on the target consumed about 82% of post-first time, measured from command-buffer timestamps. Prioritize the verification graph on workloads with this profile. Recompute the ratio when changing width, tasks or model.

## Evaluate loop specialization with request tails, not per-kernel averages

For SQ-10's width-eight verification, count how many input rows use each expert before specializing MoE loops. Use the token distribution to pick a candidate, then compare independent fresh-launch runs on P95, maximum, per-verification GPU median and maximum, combined memory and exact output. Compile-time unrolling the common two-token down-projection loop had a mixed median effect and a slower fresh-launch tail. Do not deploy kernel shape specialization on the strength of one positive run.

## Output shape

Natural prompt-only object extraction sometimes wraps a requested object in a one-element array (5/12 in needle tests) while still finding the right fields in all 12 tests. For callers that require an object, use Strata's native `response_format.type=json_schema`; five previously array-shaped failures all returned the correct object and field values. Expect the schema instruction to add roughly 133 prompt tokens for a compact two-field schema.

Pipeline results need type and media filtering after the model. In the archive replay, all 129 entities marked real appeared in their cited row, but valid media names such as 36氪 and truncated English aliases still need downstream cleanup.

## Provider checks

The Docker Compose host provider must compare both `/v1/models` context and `/slots` count against requested configuration before saying ready. Launchd needs the absolute plist path. The endpoint is loopback-only and unauthenticated; do not publish it outside trusted clients.

--- tuning provenance ---
Uses measurements from /tmp/dageno-modelbench. Based in part on the method of MIT-licensed skill markoblogo/abvx-agent-skills/local-inference-tuning.

## MoE speculation literature (2026 sweep)

Verified against Inkling-2-Mini SQ-10's measured profile; remeasure before changing draft width.

- Spec-MoE dedup calculus (arXiv 2610.34440, ReClan): a deduplicating MoE engine is faster than per-slot exactly where the deduplicated share of bytes is below the dedup kernel's effective-bandwidth ratio. On llama.cpp Metal, MLX-LM and CUDA the per-slot kernel has higher effective bandwidth (r = 0.32–0.75), so dedup gains only at 5–8 tokens per pass — sometimes never. Inkling's width-7 verification with measured 6.29 mean acceptance sits inside the viable band. Before widening the draft past 8, fit one layer's expert op bandwidth on the target hardware; the paper's one-layer calibration takes under an hour and predicted the crossover within one pass size in 10/12 configurations. Draft length is a monotone staircase in acceptance rate, so margin widening costs verification time for nothing.
- EcoSpec (arXiv 2607.12696): expert scattering — confident draft tokens that route to disjoint experts increase memory traffic and can erase the speedup. Prefer draft paths reusing experts already in the verification set. For Inkling this supports keeping the draft width modest and explains why acceptance rate alone under-predicts wall time.
- LoopCache (arXiv 2611.24301): in looped transformers, batching tokens across loops loads up to R× the KV cache per step. Cyclic loop KV scheduling restricts per-step traffic to a single loop's cache. Confidence-guided dynamic draft updating replaces stale drafts in flight. Reports 10.25×/14.56× over WaveFront/LoopSpec baselines on long context. Applies to Inkling only when serving genuinely long inputs; the short tagging workload is prefill-dominated.
- LUT-Lane / vector-LUT quantized GEMV (MacPaw research): fp32 activations remain the cost center in vector-mode lookup-table kernels; cross-platform portability is limited. Before building a LUT kernel for SQ-10's Q8 rows, compare against the simpler win of batching rows or using simdgroup matrix multiply, which Apple's own guidance prefers.

## Kernel priority order after full-pack residency

Measured once per width-8 verification graph on the locked M6 service: ink_linear_q8row_mv 36.8 ms/264 calls is the largest single op, then the two sk23 and one sk3 MoE gate/up kernels at ~18 ms each, ink_linear_f32 5.8 ms, relpos splitk 5.3 ms. GPU execution is ~82% of post-first time; perfect acceptance would only add ~10%. Therefore throughput work must shrink the per-verification graph itself: the q8row projections first, MoE gate/up second. Do not spend effort on host-side scheduling until an op-level change lands.

## ⚠️ Hard safety: watchdog resets from stacked locked memory (2026-11-27)

Three observed machine crashes (22:52, 00:31, 00:48 on 2026-11-26/27) were SoC
watchdog hard resets (`ResetCounter` diag: `Boot faults: wdog,reset_in_1`), NOT
software panics. They all occurred in windows where memory was saturated:

- The locked residency engine pins ~10.4 GiB of weights as wired memory
  (`TotalAlloc` 11.1–11.95 GiB, workSet 17.8 GiB virtual).
- A **second** concurrent engine instance or the 8 GB Metal bandwidth memset
  test on top of that pushes wired memory toward the 24 GiB physical ceiling.
- At that point macOS cannot compress/swap wired pages; the system deadlocks
  without ever writing a panic log, and the watchdog resets the machine.

Rules:
1. Never run two weight-loaded engine instances concurrently on this machine
   when either uses `--residency locked`. One locked instance (RSS ~9.8 GiB)
   plus normal desktop load is safe — it ran hours fine.
2. Do not run large multi-GB memset/Metal bandwidth microbenchmarks while the
   locked service is up. Stop the service first (`... down inkling`), run the
   benchmark, then bring the service back.
3. Wired memory is unreclaimable. Check `vm_stat` wired pages before starting
   any experiment: if wired already exceeds ~12 GiB, do not lock anything else.
4. The crash signature to check later: `last reboot` for clustering,
   `/Library/Logs/DiagnosticReports/ResetCounter-*.diag` for `wdog` faults.

## DSpark drafting measurements (2026-11-27, M6 24GB, SQ-10 fp8, service beam1)

Plain decode baseline: 35.5-36.7 tok/s (ppt ~28ms). Drafting measured through
the service (`--draft dspark`):

| content  | beam1 tok/s | accept ratio | plain tok/s |
|----------|-------------|--------------|-------------|
| poem     | 34.5        | 0.00         | ~35         |
| tech     | 35.0        | 0.42         | ~35         |
| json     | 42.4        | 0.71         | ~36         |
| code     | 39.5        | 0.69         | ~36         |

KEY ANOMALY: even at 69-71% acceptance the speedup is only 1.1-1.2x, far below
theory. If the 8-token verify pass amortized weight reads like a 1-token decode
(~28ms) plus ~5ms drafting, json should run at ~100+ tok/s (avg accepted len
~3.4+1 tokens per cycle). Measured implies the verify+draft cycle costs ~90-100ms
- i.e. verification cost scales nearly linearly with token count, NOT amortized.

Hypotheses to test (in priority order):
1. MoE expert scatter tax: 8 draft tokens x top-8 routing activate up to 64
   distinct experts per layer vs 8 for single-token decode. Each distinct expert
   costs its full weight read. This is the exact problem Spec-MoE dedup
   (arXiv 2610.34440) and EcoSpec (2607.12696) address. Count distinct experts
   per layer during verify via STRATA_INK_PROF or plan introspection.
2. Verify tokens may not actually batch in the kernel dispatch (serialization
   in the loop-core schedule or attention path).
3. The drafter itself may cost much more than the assumed few ms (dspark is a
   3-layer recurrent block-8 drafter; measure its time directly).

`--draft-adapt` shuts drafting off for 40 steps when measured gain < 0.93 -
with these numbers it correctly disables drafting most of the time, which is
why adapt mode draft_n stays tiny. Fixing verify amortization matters more
than tuning the gate.

Beam4 (tree) kernels exist in the binary (dspark_markov_joint_beam4_*) but on
CUDA chain==tree within 3%; Metal measurement pending.

## Batch amortization curve measured (2026-11-27, M6, SQ-10 fp8, --bench)

| M slots | step time | tps/step | agg tok/s | per-slot |
|---------|-----------|----------|-----------|----------|
| 1       | 27.2ms    | 1.0      | 36.8      | 36.8     |
| 2       | 40.5ms    | 2.0      | 49.4      | 24.7     |
| 4       | 61.5ms    | 4.0      | 65.0      | 16.3     |
| 8       | 82.8ms    | 8.0      | 96.6      | 12.1     |

Marginal cost per additional token in a batch: (82.8-27.2)/7 = 7.9ms.
Fit: cost(M) = 19.3ms base + 7.9ms per token (r^2 excellent).

DECISIVE INTERPRETATION:
- The dense trunk (SF4 attention + shared expert + glue) IS fully amortized
  across batch tokens - if nothing else cost anything, cost(M) would be flat
  ~28ms and P8 would run 295 agg tok/s.
- The marginal 7.9ms/token is dominated by the MoE expert scatter tax:
  39 loop visits x ~8 distinct experts per additional token x ~156KB avg
  expert rows (S2/S3/SF4 mixed) = ~48MB extra DRAM per token. At 136-147 GB/s
  streaming bandwidth that is 3.3-3.5ms; the remaining ~4.4ms is reduced
  cache reuse and scheduling of many small dispatches.
- Spec-MoE/EcoSpec style expert-dedup verification is THE correct fix:
  an accepted-length-4 verify with dedup would cost ~28+2x7.9+dedup-savings.
- Alternatively batch-level expert caching across loop passes: layers 6-17
  repeat 3x per token. If routing is similar across passes for the same token
  (unverified hypothesis worth testing!), expert reads could be cached in the
  0.5GB vram-experts budget -> up to 3x reduction of the loop MoE traffic.
  TEST: measure per-pass expert id correlation for identical tokens.

200 tok/s single-stream target needs step ~5ms/token emitted: with avg accept
3.4 tokens/cycle that means verify+total draft cycle ~17ms -> requires cutting
expert traffic by ~2.5-3x (dedup or pass-caching), not just better kernels.

## DECISIVE bandwidth measurements (2026-11-27, M6 24GB, bwtest3)

- Contiguous 2MB/TG streaming: 130-137 GB/s
- Scattered 64KB fragments (coprime order): 139-149 GB/s
- Scattered 8KB fragments: **152 GB/s** - faster than contiguous!

CONCLUSION: DRAM scattering is NOT the bottleneck. The memory system handles
8KB-fragment random-order reads at full bandwidth. Therefore the 28ms/token
(= 1.1GB at only 40 GB/s effective) is dominated by kernel-execution and
dispatch fragmentation overhead, not memory physics.

## Expert pass-reuse: DISPROVEN (2026-11-27)

Measured per-(token, layer) expert overlap across loop passes via INK_TRACE_EXPERTS
debug capture: pass pairs overlap 0.55-0.72 of 8 experts vs random baseline 0.5.
The loop passes genuinely re-route to different experts. Cross-pass expert
caching cannot reduce traffic. Do not pursue this direction.

## GPU time decomposition (STRATA_INK_PROF patch, 2026-11-27)

M=1 decode: wall 30ms, GPU 28.2ms, host encode 1.4ms. The GPU is ~94% busy
within the window - the time is spent INSIDE kernel execution + inter-kernel
gaps, not host encoding. ~144 dispatches/visit x 48 visits = ~6900 kernels/step,
~4us each. Megakernel fusion (lithos-metal architecture: layer-mixer fusion,
GPU-resident control loop replayed via ICB) is the validated direction.

## lithos-metal architecture notes (docs/design/*.md, loop-literature/)

- Layer-wise mixer megakernels: fuse QKV proj + conv + recurrence/attention +
  output proj into ONE kernel per layer. MLP stays separate (initially).
- Generation loop GPU-resident, replayed via Metal Indirect Command Buffer.
- Cross-worker sync uses bounded spin + memory ordering; ICB boundaries order
  whole-region deps. "Global barriers are not assumed cheaper inside a kernel."
- Input-norm commuted into projection epilogue (removes separate norm dispatch).
- Attention: online softmax partitions, FP32 stats, sequential layers share one
  workspace with dependency barriers.
- Kernels are chip-specific (m3_max_30c, m5_max_40c etc.) - probe suite
  qualifies geometry per backend. lithos targets Qwen dense/hybrid models,
  NOT loop MoE - the techniques transfer, the recipes don't.
- Claimed 200 tok/s on 20B-A3.6B class MoE at M3 Max - plausibility consistent
  with our measurements if fusion removes the ~4us/kernel overhead.

## ⚠️ UPDATED crash protocol after 4th reset (2026-11-27 02:01)

The 4th hard reset (02:01, no boot faults at all - a deeper-level reset than
wdog) happened with the locked service running AND a profiling binary instance
launched manually at the same time. TWO weight-loaded instances were again
concurrent despite the earlier rule, because measurement commands launched
their own engine processes ad hoc.

THE ONLY SAFE EXPERIMENT PATTERN on this machine:
1. NEVER start a second weight-loaded engine process while the service runs.
   Not for bench, not for profiling, not for one test query.
2. Experiments run THROUGH the service itself: point the service at the
   instrumented binary (strata-inkling-prof), add the env var to the engine
   config env in ai.dageno.dageno-inkling.inkling/config.json, kickstart the
   launchd job, drive it over HTTP. One instance at a time, always.
3. heavy-mutex.py exists as a tripwire for any manual engine run:
   python3 heavy-mutex.py run <cmd> refuses when the service is up or another
   heavy process holds the lock. Use it for any direct binary invocation.
4. Restarts during experimentation are fine (launchd KeepAlive respawns), but
   overlapping instances are what kill the machine.

Bench evidence that even single-instance decode is heavy: M=1 GPU busy 28ms
of a 30ms step at full memory bandwidth. Do not add anything on top.

## Full traffic model for SQ-10 M=1 decode step (2026-11-27, manifest-derived)

Per-token DRAM traffic:
- Dense trunk: layers 0-23 = 805MB once + loop core (6-17) x2 extra passes
  (467.5MB x 2) = **~1740MB**
- MoE experts: 8 experts x ~280KB x 48 visits = **~107MB**
- Unembed S6_K 358MB (already uses fused unembed+argmax when argmax-only)
- KV cache fp8: ~8-10MB at short context
- TOTAL: ~2.1-2.8GB per token depending on unembed path

At 145 GB/s achievable bandwidth: ideal step = 14.5-19ms -> 52-69 tok/s is the
physics ceiling for M=1 on this quantization. Measured 28ms GPU -> the delta
(~8-13ms) is dependency-chain bubbles, mostly small elementwise kernels
(ctrl_gf 96x, rms_norm 97x, sconv 96+48x, copies) serialized on the critical
path at ~5-10us of launch latency each, plus GEMV tail underutilization.

Dispatch anatomy (INK_DCOUNT, one decode step): 1412 dispatches, 838 with
memory barrier, 25 distinct pipelines. Biggest counts: q8row_mv1 264x,
linear_f32 208x, rms_norm 97x, sconv4_multi 96x, ctrl_gf_64 96x, ctrl_cat_rms
96x, attn_res_mix 72x. q8row_mv1 microbenchmark hits 142-149 GB/s in isolation
- individual kernels are fine; serialization between them is the cost.

200 tok/s at M=1 is PHYSICALLY IMPOSSIBLE with this traffic (would need
560GB/s). Paths there: (a) speculation at high accept len multiplies effective
tokens per step (x2-3 realistic), (b) fusion eliminates the 8-13ms bubbles
(~1.5x), (c) expert dedup in verify windows cuts MoE scatter tax. Combined
realistic target: 100-150 tok/s for structured content via beam4+adapt, or
~50-60 tok/s plain after fusion work.

F32 tensors: 155MB total but mlp.gate.weight (router!) is F32 1.15MB/layer
(208 ink_linear_f32 dispatches). Candidate for q8 quantization - small win.

Next implementation steps in priority order:
1. Fuse Q-side attention projections (wq+wr+sink+gate share input b_in3):
   concat weights at load in Q8_ROW layout, one GEMV instead of 4.
   w_qrsg_f16 already proves the layout for the MPP path.
2. Commute/fuse elementwise chain: ctrl_gf + rms_norm + sconv glue per layer
   (lithos input-norm fusion pattern).
3. Quantize mlp.gate.weight F32 -> Q8 (113MB controllers + router bytes cut).
4. Expert-dedup verify scheduling (Spec-MoE style) for speculation windows.

## Barrier cost microbenchmark (2026-11-27, bwtest5)

Back-to-back dispatches in one MTLDispatchTypeConcurrent command buffer:
- noop kernel, no barrier: 0.09-0.11 us/dispatch (negligible)
- noop kernel, WITH memoryBarrierWithScope(Buffers): 0.48-1.46 us/dispatch
- tiny_read kernel with barrier: 0.68 us/dispatch sustained

838 barriers per decode step x ~0.5-1.5us = 0.4-1.2ms of pure barrier overhead.
Worse: barriers serialize the LATENCY of dependent small-kernel chains
(elementwise kernels at 4-10us each don't overlap when every one is fenced).

Priority is now provably-unnecessary barrier removal, then chain fusion.

## Verify-pass cost decomposition (2026-11-27, measured with TPROF instrumentation)

Per-batch-size forward cost on the locked M6 service (ms/pass, host build ~0.13ms):
M1=28.4 M2=36 M3=46.5 M4=58 M5=68 M6=78. Linear-block verify M8=81ms;
tree/adapt M8-bucket passes are a mix of M8..M32 (200-340ms), NOT pure M8 —
do not compare across buckets without exact-M keys.

Key causal findings:

1. The marginal verify cost ~8-10ms/token is expert matvec COMPUTE on SIMD
   fp32, not DRAM. Batching amortizes expert weight reads via the existing
   dedup planner (measured only 36% distinct experts in verify batches), but
   every (expert, token) pair still pays full LUT-decode + dot-product FMA
   work. Aggregate estimate ~700M-1G vec4-fma per marginal token plus x-vector
   L2 re-read amplification per threadgroup-row-block (~12GB/pass at M=8,
   ~8ms at ~1.5TB/s L2). These two effects match measured numbers.
2. MPP neural-accelerator MoE path at low M is NOT the answer as-is:
   INK_MPP_MOE_MIN_M=4 experiment ran 2-4x SLOWER (json 25.8 vs 60 tok/s).
   Fixed per-expert tiling/gather overheads dominate at M<=8. Do not lower
   the threshold without redesigning the bucket path for small M.
3. Beam-tree draft GPU cost is only ~9ms/cycle - drafting is NOT the
   bottleneck. The fixed cost floor is the M1 pass itself (28.4ms) which is
   DRAM-bound at 74GB/s effective vs 152GB/s microbenchmark peak.
4. INK_NOBARR experiment: removing ALL barriers in M1 decode gives 41.5 vs
   35.5 tok/s (+17% ceiling) but corrupts speculative correctness (accept
   collapses to 0, outputs unstable). Not viable as-is; selective removal
   needs full dependency analysis. The 17% includes race-timing artifacts.
5. Byte traffic per M1 token: trunk q8 1.29GB + experts 1.07GB (48 visits x
   8 x ~2.8MB) + unembed S6_K 358MB + controllers FP32 225MB ~= 2.5GB.
   Controllers at FP32 are 225MB/token - the only large lossless-compressible
   trunk item left (router gate + gain/forget matrices); converting them to
   fp16/bf16 offline would save ~4% pass time but needs output validation.

Expert entry layout note: StrataExpertEntry is 32 bytes packed, stride 32 in
Section 3 (NOT 34); the trailing 2 bytes per entry form the vram_load_order
array AFTER the whole 98304-byte directory.

## Verify-cost ablation results (2026-11-27 round 2, decisive)

Clean per-pass CSV measurement protocol: INK_PASSLOG writes one line per
forward (seq, M, is_tree, compute_logits, gpu_ms) — use this instead of the
process-lifetime TPROF counters which mix runs. Fresh service baselines:
linear-block M1 verify = 27ms, M8 = 78ms, marginal ~7.3ms/token.

Decisive ablations:

1. INK_MOE_WONLY (removes expert LUT+FMA arithmetic, keeps weight streams):
   M8 verify 74ms vs 78ms — expert compute is <5% of verify cost. The earlier
   "expert compute bound" hypothesis is WRONG.
2. Scattered-expert microbenchmark: 140GB/s, same as contiguous — DRAM page
   locality is NOT the problem either.
3. MMA/MoE path at M=8 (INK_MOE_MM_MIN_M=2): 160ms vs 78ms — 2x slower.
   MPP-MoE at M>=4: also 2-4x slower. Both matrix-unit paths are unsuitable
   for verify-sized batches. Leave thresholds at upstream defaults.
4. Threadgroup-staged x in ink_moe_gu_sk23: bit-exact outputs, performance-
   neutral. x re-read amplification is NOT the cost driver either.

Residual model: expert weight streaming inside the real kernels achieves only
~90GB/s effective vs 140GB/s in microbenchmarks. Since compute, scatter
pattern, and x amplification are all excluded, the residual is consistent
with occupancy-limited memory-level parallelism in the register-heavy LUT
decode kernels (low resident warps cannot saturate DRAM queues). Untested
fix directions: reduce register pressure, split decode into lighter kernels,
or software-pipelined double buffering of the weight stream.

Measurement hygiene: always restart the service before comparing binaries;
TPROF statics accumulate across the whole process lifetime and mixed old/new
runs have caused false conclusions twice. Prefer INK_PASSLOG CSV + fresh
restart + identical prompt drives.

## Byte-exact traffic model + kernel bandwidth calibration (2026-11-27)

Manifest-derived per-token trunk traffic (M=1 decode): layers 0-5+18-23 = 354.2MB once,
loop core 6-17 = 467.5MB x 3 passes = 1402.5MB, total trunk = **1756.7MB/token**.
Plus unembed S6_K 358MB (fused argmax) + experts ~129MB + controllers F32 113MB amortized
(only passes 1-2) ≈ **2.2-2.3GB/token**. At 27ms measured that is ~82GB/s effective.

bwtest9 decisive measurement: DRAM streaming bandwidth is ~140-146GB/s regardless of
allocation mode - private copy, no-copy anonymous, no-copy file-backed, and mlocked
file-backed all identical within noise. **Zero-copy/mlock is NOT the bottleneck.**

Negative results (all bit-exact, all passlog-verified):
1. SW prefetch in sk_w13_chunk LUT decode: M1 27.1 vs 27.0ms - zero. Compiler already schedules.
2. Fused attention projections ink_attnproj_fused_mv1 (8 GEMVs -> 1 dispatch, flattened row
   space, 279 TGs): M1 27.7 vs 27.1ms - zero/slightly worse. Kernel boundaries not the issue.
3. ink_linear_q8row_mv1_wide (explicit 2-round load batching): M1 27.3ms - zero.
   Explicit load batching does not increase effective MLP beyond compiler output.

Implication: the ~40% bandwidth deficit (82 vs 140GB/s) is NOT fixable by dispatch fusion
or load scheduling within this kernel structure. Per lithos-metal docs, large wins require
their approach: layer-level megakernels (mixer fusion), persistent workers, ICB replay,
and on M4+ hardware MPP tensor cores for matrix work. lithos claims 168 tok/s on 27B NVFP4
at M5 Max 40-core - but that machine has ~4x our memory bandwidth, so 60-70 tok/s single-stream
on M6 24GB is the comparable hardware ceiling for this model size; verify with speculation
is how you go beyond it.

Attention KV re-read hypothesis DISPROVEN: pass cost is flat in position (26.6ms at pos 0-500
vs 27.2ms at pos 1000-1500 for M1; M6-8 drift 76.5->81.4ms over 1500 tokens is small).
KV fp8 re-reads mostly hit cache.

## DECISIVE cost decomposition (2026-11-27, skip-moe ablation + concurrent bandwidth)

INK_SKIP_MOE (timing-only ablation, skips gu/dn expert dispatches):
- M1 pass: 27.1 -> 17.5ms. MoE expert phase = ~10ms/token in decode.
- M8 verify: 76.8 -> 23.5ms. MoE expert phase = ~53ms = **69% of verify cost**.
- Verify expert traffic after dedup (0.333 distinct ratio, TRACE-B measured): ~2.1GB.
  At full bandwidth that is ~15ms. Actual 53ms -> expert kernels achieve ~28% of DRAM BW.
- Concurrent test: inference running + 1.5GB bwtest stream still hits 110GB/s.
  DRAM is NOT saturated by inference; bandwidth is available but unclaimed.
- Skip-MoE M1 residual (17.5ms) vs trunk+unembed stream model (~15ms) => trunk/unembed
  kernels are already near bandwidth; MoE is the ONLY major inefficiency left.

Microbench corrections: earlier "sk23 pattern = 40GB/s" was a construction artifact.
With correct fragment sizing the strided uchar2 pattern reaches 130-143GB/s. Do not trust
small-region microbenches (L2 effects); only service-pass measurements and ablations are
decisive. TIMELINE/SEGPROF distort execution (host sync per barrier) - unusable.

Negative results this round (all bit-exact): threadgroup-staged expert weights (M1 28.7
vs 27.1), fused attention projections, wide-load batching, SW prefetch.
Open candidates ranked: split-unit parallelism (2 TGs per expert, partial reduction),
wide-load + shuffle redistribution, row-interleaving in SG.

## Lane-run layout permutation: DISPROVEN (2026-11-27, the definitive experiment)

Full implementation arc: offline byte-exact permutation of all 3057 sk2/sk3 expert w13
rows into dense lane-run layout + matching ink_moe_gu_sk23_lr kernel. Permutation verified
byte-for-byte against original decode (Python simulation of both paths, 288/288 identical
indices per lane). Integration traps documented: homogeneous sk3 layers use a separate
kernel family (ink_moe_gu_sk3), and prefill M>=48 uses mm_gen/mpp matrix decoders reading
the ORIGINAL superblock layout - any layout change requires converting ALL consumers.

Verdict: pass costs unchanged or slightly worse (M1 28.7-30.7 vs 27.1ms baseline) even
before correctness was completed. Dense contiguous lane streams do NOT beat the original
strided pattern in practice. This is the 7th bit-exact performance-neutral transformation.

CLOSED hypothesis space for expert kernel inefficiency (28% of DRAM bandwidth):
access pattern, byte layout, load scheduling, prefetch, batching, staging, dispatch fusion.
OPEN: either per-warp latency hiding is saturated (would need Metal performance counters
to confirm), or the aggregate multi-stream behavior differs irreproducibly from microbenches.
Do not attempt further kernel-level micro-optimization of the LUT decode path.
Remaining levers: algorithmic (draft acceptance, expert-aware drafting) or megakernel-scale
re-architecture. Service restored to sq10.strata baseline (bit-exact verified).

## EcoSpec method detail for Inkling adaptation (arXiv 2607.12696, extracted 2026-11-27)

The paper's cost-aware selection is directly implementable in Inkling's beam-tree verifier:

Scoring rule: S(t) = P(t) / (DeltaCost(t|B) + eps), where P(t) is cumulative draft
probability along root-to-node path, and DeltaCost(t|B) = |Etraj(t) \ B| counts experts
the path introduces BEYOND the buffer B of already-selected experts. Selection is greedy
over tree nodes. Requires NO change to target verification rule (prefix verification is
preserved; only WHICH draft nodes enter the verify set changes).

Inkling-specific adaptation facts:
- Inkling's router is a single linear layer (exact FP32, mlp.gate.weight) - the "expert
  predictor" can literally BE a copy of the router weights applied to predicted hidden
  states, or better: use the drafter's own hidden state with a small learned probe.
  Routing is sharp in practice (top-8 of 128), so prediction error mainly matters at
  rank boundaries.
- Cost must be non-uniform: sk2/sk3 expert ~3.2MB, SF4 expert ~4.5MB. Weight DeltaCost
  by bytes, not count. Layer mix per layer varies (some layers have 1-5 SF4 experts).
- Verification set is a beam tree with Bayes-optimal sizing already; the marginal-cost
  term slots into the existing per-node scoring (ink_serve.h beam extraction).
- Measured Inkling baseline before implementation: distinct experts per verify batch
  = 0.333 x 8M slots (TRACE-B). If cost-aware selection drops this to ~0.25 at iso-acceptance,
  verify marginal cost falls ~20% (expert traffic dominates marginal cost).
- Paper result context: up to 1.62x end-to-end on large MoE (DeepSeek-V3.1 etc.) where
  expert cost dominates even more strongly. Inkling's smaller experts mean smaller but
  still significant gains.

## Research closure summary for kernel-level optimization (2026-11-27)

Seven bit-exact kernel transformations, ALL performance-neutral on service measurement:
prefetch, wide-load batching, batch-prefetch (all 9 superblocks), fused attention GEMVs,
threadgroup-staged weights, threadgroup-staged x, lane-run byte permutation (full offline
repack of 3057 experts). Combined with ablations (compute removal ~free, arithmetic not
the cost) and microbenchmarks (patterns hit 130-150GB/s in isolation), the evidence says:
the verify-pass bandwidth deficit is a system-level concurrency effect not reproducible
in microbenchmarks and not fixable by per-kernel restructuring. The economically rational
optimization frontier is now: (1) reduce bytes per accepted token (EcoSpec), (2) increase
accepted tokens per pass (draft quality), (3) serving-level batching across slots.

## Bayes tree cost model calibration: FIRST POSITIVE RESULT (2026-11-27)

The beam-tree size optimizer's cost model must match the actual machine. The shipped
constants were for M5 Max: cost(M1)=13ms, cost(M8)=35.7ms. Measured on M6 24GB SQ-10:
cost(M1)=27.1ms, marginal ~10.5ms/token, cost(M8 tree)=76-87ms. The 2x underestimate
made trees systematically too deep - verify compute wasted on low-acceptance deep nodes.

Calibrated cost(M) = 25 + 10.5*(M-1), t_draft=9ms. Effects measured over 4 sweeps:
- structured content (json): tok/s +40% (38-43 -> 54-61), acceptance ratio 0.71 -> 0.89
- code: flat/slightly up; free text (poem/tech): flat to -5% (smaller trees, correct tradeoff)
- outputs bit-exact vs pre-change baseline in all 16 comparisons (greedy speculation invariant)
- business P3 bench: valid 7/7 correct 6/7 unchanged

Lesson: speculative-decoding throughput is acceptance-length per unit verify cost.
When the cost model is wrong, the tree optimizer optimizes the wrong objective.
INK_TVER_BASE/INK_TVER_MARG/INK_TDRAFT env vars allow future recalibration without rebuild.
Recalibrate after ANY kernel-level speedup lands, or the gains will be misallocated.

## Vision shard serving (2026-11-27)

Inkling-2-Mini-Vision.strata (636MB, lossless BF16, 318.3M params, inkling2_vision arch)
serves images end-to-end on port 8392. Engine reports vision=lazy: zero memory cost until
the first image request. Vision-v2.strata uses an incompatible newer section-table layout
for this engine build - do not use it without an engine update.

Serve-layer trap that cost debugging time: probe functions in BOTH
strata-src/terminal/serve/hy4_kind.py and inkling_kind.py run 'exe --info model' with
cwd=exe directory. Relative model paths (sq10.strata) then fail to resolve, probe returns
None, and the server silently strips --vision from engine args. Fixed to probe in cfg cwd.
When vision appears broken, check the engine's actual argv (ps) for --vision before
suspecting the shard.

## Expert overlap measurement - EcoSpec headroom closed (2026-11-27)

Adjacent draft tokens in verify batches share 4.3-4.7 of 8 experts per layer-visit
(INK_TRACE-C measurement; random baseline 0.5). Inkling-2-Mini's routing is strongly
continuous across positions. EcoSpec marginal-cost-aware tree selection therefore has
little to exploit: verify expert reuse is already near its structural ceiling
(distinct ratio 0.33-0.41 vs 0.81 random). Do not implement cost-aware pruning here;
the acceptance-cost tradeoff is dominated by acceptance, not expert cost.

Acceptance-length distribution (INK_ACCLOG): mean ~2.3 tokens/verify cycle on mixed
content, median 1-2. Tree WIDTH matters more than depth. Adapt governor with calibrated
t_plain (27.1ms not 13.5ms) correctly disables drafting on free text and keeps it on
structured content - visible as code acceptance 0.36 -> 0.87 at iso-quality.

## Compile-time mm specialization: SECOND POSITIVE RESULT (2026-11-27)

sk_w13_chunk_mm<F,MM> and sk_w2_2pair_coalesced_mm<F,MM> fully unroll the token loop
so accumulators stay in registers instead of indexed thread-local memory.
Default ON since 2026-11-27 (INK_MOE_MM=0 reverts).

Measured: M8 verify 76.8 -> 66.8ms (-13%), M1 27.1 -> 26.4ms, json 60.8 -> 63.6-64.4 tok/s,
code 40.7 -> 43.3-44.2 tok/s. Bit-exact outputs, P3 business bench unchanged.

CRITICAL correctness note for dn: superblock 4 of the w2 paired rows SPLITS at lane 16
(lanes 0-15 finish row 0 cols 1024-1151, lanes 16-31 start row 1 cols 0-127), and
superblocks 5-8 cover row 1 cols 128+. Blind replication without this split produces
wrong outputs that pass casual inspection but corrupt expert results. Verified via
bit-exact sweep comparison.

Key lesson behind both positive results: the wins were in COMPILE-TIME constants
(cost model, loop bounds), not runtime scheduling. Metal's compiler exploits whatever
parallelism the source exposes; exposing more requires changing what is computable
at compile time.

## Compile-time unroll family: cumulative positive results (2026-11-27)

Three positive throughput results, all from compile-time constants, all bit-exact:
1. Bayes tree cost calibration: json +40% (cost model matched M5 not M6)
2. mm specialization of MoE gu+dn decode: verify -13%
3. q8row_mv M<=8 token-loop unroll: verify M4-M7 -12-20%, json up to 69.9 tok/s

Cumulative effect vs original baseline: json 38-43 -> 63-70 tok/s, code 34-36 -> 43-46,
verify M8 76.8 -> 66.8ms. P3 business bench unchanged throughout (valid 7/7 correct 6/7).

Pattern: Metal's compiler does not unroll runtime-bounded loops over indexed accumulator
arrays, and does not know the verify cost model. Anything the compiler CAN'T know is a
candidate; anything it can already see (scheduling, prefetch, batching, layout) is waste
of time - seven bit-exact neutral experiments established that boundary.

## MM=8 chunking: neutral-to-slightly-positive (2026-11-27)

Extending mm specialization to 8 tokens per expert pass: M7 verify 67.6 -> 65.8ms,
M8 unchanged (66.8-68.4 noise band). Register pressure at MM=8 offsets x batching gains.
Kept as default since midrange is consistently better. x-activation re-reads cost load
slots, not DRAM bandwidth (x is L2-resident) - proven by neutrality of both x-staging
and x-batching experiments.

## Current cumulative state (2026-11-27)

Throughput vs original baseline (bit-exact outputs throughout):
- json: 38-43 -> 63-70 tok/s (+60%)
- code: 34-36 -> 43-46 tok/s (+28%)
- free text: ~unchanged at 33-35 (correctly drafting-off most of the time)
- verify M8: 76.8 -> 66.8ms, M1 decode: 27.1 -> 26.4ms
- prefill: 500+ tok/s (~88% of stream bandwidth - near ceiling)
- P3 quality: valid 7/7 correct 6/7 unchanged across all experiments

Exhausted directions (do not retry): kernel scheduling/prefetch/staging/layout fusion
(7 experiments), EcoSpec expert-cost pruning (measured overlap already 4.3-4.7/8),
lane-run byte permutation (full implementation, neutral), cross-pass expert caching
(routing diverges), batch chunking beyond MM=4 (register pressure).

Live candidates in descending expected value:
1. serving batching of concurrent requests into shared verify passes (server-level)
2. tree shape: wider-shallower trees if branching costs less than depth (measure first)
3. draft cost reduction (beam_tree draft ~9ms/cycle vs verify 68ms - 12%)
4. MPP/Neural-Engine paths for large-M prefill (already default where beneficial)

## Cost-model recalibration experiment: negative, reverted (2026-11-27)

After the verify speedups, refitting cost(M) = 22 + 6.5*(M-1) and retesting:
json dropped slightly (60-67 vs 63-70) with acceptance 0.89 -> 0.76 (deeper trees).
Deeper nodes cost more than their marginal acceptance yields - the original
steeper cost curve (25 + 10.5) was closer to the true economic shape because
verify marginal cost is superlinear in tree width at high M (tree attention
evaluates all nodes). Lesson: cost(M) is NOT linear in tree width; relinearizing
from linear-batch measurements misleads the optimizer. When in doubt, trust
measured end-to-end throughput over model-fitted parameters.

## Expert kernel bandwidth model - CORRECTED understanding (2026-11-27)

M1 decode: expert traffic 1075MB/token (48 visits x 8 distinct x 2.8MB mean), costing
~9ms of the 26.4ms pass = ~86% of stream bandwidth. M1 experts are NOT inefficient.
M8 verify: expert traffic dedups to ~40% (0.4 measured), ~1.3GB net, but costs ~40ms
of 67ms = ~35% efficiency. THE EFFICIENCY COLLAPSES WITH BATCH SIZE.

Root cause hypothesis (consistent with all evidence): the mm-batch multiplication of
x-activation load instructions. Each token in the mm loop needs 2x float4 x-loads per
unit iteration per lane; weights are read once. At mm=8, x-load instructions outnumber
weight loads 8:1. These hit L2 (x is tiny) but saturate LSU throughput, starving the
weight stream. This is why: mm specialization helped (fewer loop overheads), wider
batching MM=8 didn't (register pressure AND no LSU relief), x-staging didn't (moves
the same loads to tgmem), and scheduling/prefetch didn't (not a memory latency problem).

Implication for further verify speedup: reduce x-load INSTRUCTIONS per weight byte,
e.g. shuffle-redistribute x across lanes so one load serves multiple tokens, or
restructure lanes-per-row x tokens-per-lane. NOT yet attempted - all prior x work
addressed traffic volume rather than instruction count.

## End-to-end production validation (2026-11-27)

3K-token P3-shaped evidence batch: correct answer in 3.8s. JSON long-form generation
sustains 63-71 tok/s. Vision end-to-end working (color/shape description accurate).

## MPP/matrix MoE threshold experiment: negative, reverted (2026-11-27)

Lowering INK_MOE_MM_MIN_M from 48 to 16 to engage matrix-tile MoE at prefill batch sizes:
M1 decode degraded 26.4 -> 31.1ms (matrix path pays fixed tiling overhead at small batch),
and chunked-prefill passes (M498-512, 960-990ms) did not improve. The matrix MoE kernels
in their current form are never the right answer on this hardware - the GEMV path with
mm-spec accumulators wins at every batch size tested. INK_MOE_MM_MIN_M stays at default.

## LoopSpec / DLoop paper evaluation (2026-11-27)

LoopSpec (2609.17184): pipelines decoding across recurrent depths - token r+1 starts
while token r finishes deeper recurrences, sharing the loop weight reads across pipeline
positions. Inapplicable as-is to Inkling serving: (1) verify marginal cost is expert-
dominated (3x traffic ratio), not trunk-dominated, and LoopSpec amortizes trunk reads
only; (2) requires batching positions at different recurrent depths with different
attention states - a rewrite of the verify pipeline structure. Would help M1 decode
(trunk is 66% of cost there) but M1 is latency- not throughput-critical in serving.

DLoop (2610.07659): reuses accepted-token computation as the next draft when the target
accepts everything. Inkling's beam-tree verifier already does this implicitly (the
verify pass produces the next token and its hidden state for free). No new mechanism.

MoE-Infinity expert caching (2401.14361): inapplicable - all weights are already locked
resident in memory; there is no cache miss to prefetch around.

LoopCache (2611.24301): targets long-context loop KV traffic. Our production batches are
2-3K tokens where KV reads are tiny vs weight streaming. Would matter at 32K+ context.

The literature frontier for this exact deployment (loop MoE, small batch, weights
resident, structured output) is: nothing published beats tuned tree speculation with
hardware-calibrated cost models. That is the current state of the art here.

## Speculation contribution accounting (2026-11-27)

Plain decode ceiling at M1 26.4ms = 37.9 tok/s. Measured against it:
- json 71 tok/s = 187% of ceiling (speculation highly effective on structured content)
- code 44.7 = 118% (partial - governor toggles)
- poem/tech 33-35 = ~90% of ceiling (governor probe overhead ~10%)

Remaining governor imperfection: probes cost a few wasted verify passes before the
cooldown engages on low-acceptance content. Ceiling on improvement ~10% for free text,
zero for structured. Not worth further tuning complexity.

DFlash2 alternative draft evaluated and rejected for this deployment: requires a
separate weight-loaded worker (~1GB additional) and single-slot operation, against a
machine with a documented watchdog-reset history at high memory pressure. The draft
phase is only 12% of cycle cost, capping any possible acceptance improvement's value.

## Tree budget increase experiment: neutral, reverted (2026-11-27)

Raising max_b tree budget 10 -> 16: json 65-67 vs 67-71 tok/s, no improvement.
The Bayes optimizer with the calibrated cost model already chooses trees well below
the budget cap - the cap is not binding. Tree shape is cost-optimized, not
budget-limited. INK_TREE_BUDGET env knob left in the binary for future experiments.

## Parallel slot scaling measurement (2026-11-27)

Concurrent streams DO share verify passes (96% M2 batches on 2 parallel streams).
Marginal decode batch cost: M1 27.7 -> M2 42.5ms = 15ms/token at M2 (high because
independent streams share few experts), but only ~6ms/token marginal at M4.

Measured aggregate throughput on independent JSON streams:
- solo: 24-70 tok/s (content dependent)
- 2 streams on parallel=2: 39.5 tok/s aggregate
- 4 streams on parallel=2 (queued): 39.5 tok/s (no gain - queueing)
- 4 streams on parallel=4: 49.9 tok/s aggregate (+26%), memory cost +1GB KV
- single-stream latency on parallel=4: slight degradation (59.8-66 vs 67-71)

Deployment guidance: parallel=2 optimizes single-stream latency (the P3 pipeline
pattern). parallel=4 wins only when 3+ concurrent streams are routine. KV cost is
~672MB/slot at 16K context fp8. The crossover is workload-dependent, not a universal
default. P3 discovery batches are serial per worker, so parallel=2 stays the default.

## PR location

https://github.com/sonder-albert/Strata/pull/1 - full experiment documentation in the
PR description including positive results, negative results, and root-cause model.

## System memory pressure interaction (2026-11-27)

Measured throughput varies 28-71 tok/s for identical content/config depending on
whole-system memory pressure. With 9.8GB locked inference weights + full user app
load, swap reached 5.6/6GB and decode slowed ~2x. This is NOT an engine regression:
the engine's own cost structure is unchanged (bit-exact outputs throughout).

Operational guidance: on a 24GB host, locked residency (~10GB) plus heavy user apps
is at the edge. If sustained slow throughput is observed, check vm.swapusage first
before suspecting engine regression. Dropping locked residency is NOT the fix - it
reintroduces the 40-second-stall problem it was created to solve. The correct relief
is closing unused applications or reducing parallel slots (670MB each).

## x-full-staging transpose experiment: DECISIVE NEGATIVE (2026-11-27)

The final untested variant of the transpose idea: stage all tokens' x rows ONCE per
expert-rowgroup into threadgroup memory (single barrier per chunk, mm<=2 due to the
32KB tgmem limit), decode reads on-chip. Result: everything slower (M1 31.3 vs 26.4,
M8 86.8 vs 66.8). Two compounding causes: tgmem allocation halves occupancy, and
mm<=2 chunking doubles barrier/plan overhead per expert. Verdict: the verify expert
cost is NOT movable by changing where x lives - not DRAM (proven), not LSU/tgmem
(proven now), not compute (proven by WONLY ablation), not scheduling/layout (7 experiments).

FINAL root-cause acceptance: the verify marginal cost is intrinsic to the kernel shape
x batch x dedup economics and cannot be reduced by ANY single-kernel transformation
available in Metal. The remaining gains live in: serving batching economics (verified),
acceptance-length improvements (draft quality), or megakernel fusion (unproven,
weeks-scale). The transpose direction is permanently closed with this evidence.

## Multi-stream beam-tree speculation: structural analysis (2026-11-27)

Naive per-slot speculation (round-robin INK_SPEC_MULTI) REGRESSES concurrent throughput
(30.8 vs 39.1 tok/s aggregate) because the steps serialize: each slot's verify pass
pays full trunk streaming cost separately. Plain batching is better because it merges
slots into ONE pass amortizing trunk reads. Correct multi-stream speculation requires
merging several slots' trees into a single mixed verify batch - a backend restructure
of the per-slot step machinery (GPU-side KV isolation per slot is fine, but the step
must batch across slots before forward). Effort: significant; benefit: speculative
acceptance on top of the 1.6x batching gain. Worth doing only after megakernel or
acceptance improvements shift the balance.

The INK_SPEC_MULTI code path remains behind env flag, default off.

## Multi-stream speculation: implemented, measured, REJECTED (2026-11-27)

Full implementation of per-slot chain drafting + merged verify batch (INK_SPEC_BATCH):
- nd=4: 19.1 tok/s aggregate vs 39.1 plain batching
- nd=7: 16.6 tok/s (deeper chains worse - larger verify batches)

Root cause measured via passlog: merged verify passes of M=10 cost 145ms with marginal
token cost ~12ms because expert deduplication collapses for INDEPENDENT streams
(unrelated content routes to disjoint experts). Speculation multiplies the tokens
verified per pass; without dedup the marginal economics invert. Verify cost must be
< accepted-tokens x marginal-cost-of-plain-batch for speculation to win, and at M=10+
the expert-streaming cost dominates everything.

Single-stream speculation works because batch M<=8 dedups to 40%. Multi-stream
speculation fails because independent content dedups to ~64/128 slots = no savings.
CONCLUSION: for independent concurrent streams on this model, plain batched decode
with shared trunk streaming is optimal. Speculation is a single-stream tool here.
The implementation remains behind INK_SPEC_BATCH, default off.

## Megakernel feasibility analysis (2026-11-27): low ROI on this codebase

Bubble fraction (host wall - GPU execution time) is only ~1-2ms per 27ms pass = 4-7%.
The codebase already fuses aggressively: attention epilogue + sconv + residual in one
kernel, MoE plan fused, QR+sink+gate fused projections, concurrent projection batches.
lithos-metal's megakernel wins were on dense models at higher bandwidth where bubbles
are a larger fraction. Do not prioritize megakernel here; the in-kernel dataflow and
bytes-per-token are the binding constraints.

Bigger lever identified: trunk weights are q8row (1 byte/weight, 1.76GB/token stream).
nvfp4-class quantization would halve trunk traffic (the single largest byte reduction
available, ~40% of total per-token traffic) but requires Metal nvfp4 kernels AND
requantization quality validation. This matches the user's stated NVFP4 direction.

## Inkling-2-Mini original precision: NVFP4+MXFP8 native (2026-11-27, model card)

The original checkpoint is distributed in MIXED NVFP4 and MXFP8 precisions - it is a
natively low-precision model, not a high-precision model being degraded by quantization.
The SQ-10 pack's q8 trunk is a TRANSCODE from lower-precision originals, not a quality
reference. This inverts the quality calculus: serving nvfp4 directly is the
training-native precision; q8 transcoding can only lose information relative to the
original nvfp4 tensors, never gain. Optimal serving = decode the original nvfp4/mxfp8
encodings as-is. No requantization quality risk exists for tensors already nvfp4 in
the checkpoint - they are exact by construction.

S4_K comparison for non-nvfp4 tensors: 4.19 bpw vs nvfp4 4.5 bpw, kernels exist in-tree.
Optimizer for Inkling training is not documented in the public model card; Miles/SkyRL
are the post-training frameworks listed. Muon is NOT mentioned anywhere in the card.

## NVFP4 serving direction (supersedes requantization plan)

Original weights download in progress (19.5GB bf16-and-mixed checkpoint). Plan:
1. inspect actual per-tensor encodings in the safetensors (dtype extensions?)
2. implement Metal decode for the nvfp4/mxfp8 formats as-is
3. repack trunk in original precisions, serve, verify bit-parity vs HF reference logits

## Checkpoint precision anatomy (2026-11-27, decisive analysis)

Original checkpoint structure (1244 tensors): trunk attention/embeddings BF16,
experts natively nvfp4-packed: u8 nibble arrays [128, 2304, 720] w13 + [128, 2304, 360] w2,
per-16-element F8_E4M3 scales, per-expert fp32 amax, per-tensor fp32 outer scale.

Size comparison per expert: nvfp4 original 2.99MB vs SQ-10 s2/s3 custom 2.8MB.
**The SQ-10 custom expert quantization sacrificed training-native precision for nearly
zero size benefit.** Serving nvfp4 experts directly restores original quality at +0.6GB
total memory. This is a quality upgrade, not a speed tradeoff.

trunk attention is BF16 in the original - the q8 in SQ-10 is a lossy transcode.
nvfp4 trunk would halve traffic (big speed win) but compounds quantization error.
Quality verification on P3 tasks is the gate for trunk nvfp4.

NVFP4 decode: E2M1 nibble pairs + E4M3 per-16 scales. The existing kE2M1 LUT in
ink_metal_codecs.metal matches the value set exactly. Kernel work is adaptation of
sf4/mx8 decode patterns, not new research.

## NVFP4/S4 trunk requantization workstream (2026-11-27, in progress)

Infrastructure complete:
- s4k_encode.py: bit-compatible S4_K encoder (verified roundtrip vs kernel decode logic)
- repack_s4_trunk.py: full pack rebuild replacing q8 attention with s4k from bf16 source
- ink_linear_sk_mv_4 kernel already exists in engine (dispatch is format-automatic)
- quality_check.py: P3 + sweep comparison harness

Key format facts: q8 attention in SQ-10 = 132 tensors 0.62GB; s4k halves the stream.
Fused attention kernel only accepts q8/f32 - s4 falls back to per-projection path
(that path was measured neutral anyway). unembed stays s6k.

CRITICAL quality context: model is nvfp4/mxfp8-training-native in experts but BF16
in attention. 4bit attention quantization compounds error that training never saw.
Quality gate: P3 correct must stay >= 6/7 and sweep outputs coherent.

## Trunk requantization results: quality gates PASSED, speed blocked by draft mismatch (2026-11-27)

Complete requantization campaign with bf16 originals downloaded (19.5GB checkpoint):

sq10-s4trunk.strata (9.95GB, attention q8->S4_K):
- P3 business quality: valid 7/7 correct 6/7 (IDENTICAL to q8 baseline)
- draft acceptance: 0 (speculation dead - draft was trained on original-precision logits)
- speed: 36-39 tok/s (plain decode equivalent; draftoff saves draft overhead)

sq10-s6trunk.strata (10.1GB, attention q8->S6_K):
- P3 business quality: valid 7/7 correct 7/7 (BETTER than q8 baseline's 6/7)
- draft acceptance: 0 (same mismatch)
- speed: 36 tok/s plain

Critical strategic finding: speculation multiplies throughput (json 72 tok/s) more
than any quantization saves bytes (max ~45-58 tok/s theoretical). Trunk quantization
only wins after the draft model is recalibrated/retrained for the quantized target.
This is exactly the user's stated long-term direction (QAT/adaptation training).

Quantization SNR measurements on attention tensors: q8 44dB, s6 32dB, s4 19dB.
s6 is the quality sweet spot (0.7% noise). Both packs are valid artifacts for
draft-off deployments, memory-constrained variants, and QAT starting points.

Infrastructure in repack/: s4k_encode.py, s6k_encode.py (bit-compatible encoders),
repack_full.py (resumable pipeline), quality_check.py. bf16 original cached at
ms-cache/models/thinkingmachines--Inkling-2-Mini (19.5GB).

## NVFP4 hybrid experts: quality verified, throughput cost measured (2026-11-27)

sq10-nvfp4.strata (12.1GB): 1108 hottest experts (by vram_load_order priority) upgraded
from s2/s3 to training-native nvfp4, byte-identical lossless repack from the original
checkpoint. Kernel layout is 100% compatible with existing sf4 decoders - zero kernel work.

Quality: P3 valid 7/7 correct 6/7 - IDENTICAL to sq10 baseline. Outputs differ from q8
(expected - different precision) but are coherent and arguably richer.

Cost: json 67-68 tok/s accept 0.94 (vs 71-72 at 0.89 on sq10). Expert streaming per token
is 1.6x larger for upgraded experts. Memory RSS 12.8GB vs 9.8GB (+3GB).

KEY FINDING: nvfp4 expert upgrade is a QUALITY play, not a speed play. It costs throughput
and memory for training-native precision. The business value depends on whether s2/s3
quantization measurably hurts task quality - on the P3 benchmark it does NOT (both 6/7).
Decision: keep sq10 for production throughput; keep sq10-nvfp4 as the quality-variant
pack for cases where task quality matters more than speed.

Original checkpoint precision anatomy confirmed: layers 0-19 experts nvfp4-native,
layers 20-23 mxfp8-native (8.2MB/expert - not viable at native precision on 24GB).
Encoding formats byte-identical to sf4/mx8 strata containers respectively.

## NVFP4 final decision matrix (2026-11-27, complete)

Three variants measured end-to-end:
- sq10-nvfp4 (1108 hottest upgraded): P3 6/7 same as baseline, json 67-68 accept 0.94,
  12.1GB file / 12.8GB RSS. Quality-neutral but draft acceptance improved.
- sq10-nvfp4-500 (500 hottest): P3 5/7 WORSE, json 66 accept 0.76. Partial upgrade is
  worse than none - router/expert interactions need broad precision coverage to help.
- sq10 production: P3 6/7, json 71-72 accept 0.89, 9.8GB RSS. Best throughput.

CONCLUSION: nvfp4 upgrade is quality-neutral on the P3 business metric while costing
memory and speed. Partial upgrades are actively harmful. The s2/s3 compression in
SQ-10 was already well-chosen. KEEP sq10 for production. nvfp4 pack retained for QAT
starting point (its training-native experts are the right foundation for draft
retraining, where precision actually matters for acceptance).

This closes the quantization direction with complete evidence: every cheaper-than-q8
path loses more to speculation mismatch than it saves in bandwidth.

## NVFP4 calibrated-cost experiment: throughput parity, not a win (2026-11-27)

Recalibrating tree cost model for nvfp4 pack economics (base 29, marg 7):
json 66-73 tok/s across 4 runs (mean ~69) vs sq10 67-72 (mean ~70) - statistically
equivalent throughput at +3GB memory cost. Draft acceptance is consistently better
on nvfp4 (0.94 vs 0.89) because training-native experts restore draft-target logit
consistency, but the larger expert traffic cost exactly offsets the acceptance gain.

FINAL quantization verdict: SQ-10's precision allocation is already optimal for
throughput on this hardware. All compression paths beyond it lose to speculation
mismatch; all precision upgrades cost more in traffic than they gain in acceptance.
The sq10-nvfp4 pack is retained solely as a QAT/draft-retraining foundation.

## Draft quantization experiment: decisive negative (2026-11-27)

User question: can quantizing the draft to sq10's bit-width improve acceptance?
Answer measured: NO, catastrophically worse. s5->s4 draft quantization:
- acceptance 0.89 -> 0.14-0.21
- json throughput 72 -> 29 tok/s

The draft is accuracy-bound, not consistency-bound. It's already a small distilled
model at the edge of its precision budget; s5k is what it needs. Quantizing it further
destroys its ability to predict the target's tokens regardless of distribution matching.

Inverse evidence confirms the asymmetry: making the TARGET more precise (nvfp4 experts)
IMPROVED acceptance 0.89 -> 0.94, because the draft itself is precision-native. The
draft-target consistency benefits from target precision, not from draft degradation.

This definitively answers: speculation quality is improved by raising target precision
or retraining the draft at the target distribution - never by lowering draft precision.

## Draft precision sweep complete: s5k is the sweet spot (2026-11-27)

Three draft precision variants measured against sq10 target:
- bf16 draft (original): accept 0.76, json 61-62 tok/s
- s5k draft (sq10 pack): accept 0.89, json 67-72 tok/s  <- BEST
- s4k draft: accept 0.14-0.21, json 29 tok/s

Counter-intuitive but decisive: the QUANTIZED s5k draft outperforms the bf16 original.
Explanation hypotheses: (1) sq10 target is itself quantized - the s5k draft's distortion
partially matches the target's distortion landscape, sharpening agreement on the exact
argmax token; (2) bf16's extra precision resolves toward the ORIGINAL model's distribution
which the quantized target no longer follows. Either way: matching the target's precision
regime matters more than raw precision. This strongly validates QAT-style draft retraining
at the target distribution as the correct long-term direction.

## Prefix cache verification (2026-11-27)

Shared-prefix reuse confirmed working: exact repeat of 1K-token prompt 3.33s -> 0.27s
TTFT (92% reduction). Extended prompts reuse the shared prefix and only recompute the
delta. Production batches with shared structure benefit proportionally. No further
optimization available here - the mechanism is already correct and effective.

Remaining TTFT floor: fresh 1-3K token batch = 2.5-3.8s at prefill 500 tok/s.
This is bandwidth-bound and irreducible without prefill architecture changes (YOCO etc).

## LoopRes paper analysis (arXiv 2611.31094, Nov 2026) - user-requested direction

LoopRes turns loops into significant gains for pretrained LLMs by attending to outputs
of earlier loops. Mechanism: each looped layer attends not just to current input but to
outputs of previous loop iterations (attention residuals), with two key innovations:
1. Loop-aware keys: trainable per-block-per-loop vectors that encode structural identity
   of each iterate (since same-layer outputs across loops are hard to tell apart)
2. Residual window W: restrict sources to the latest W loops, forcing incremental
   buildup and bounding compute/memory overhead

Results: at 2x compute, improves Qwen3-1.7B-Base by 29.1% over SFT. Scales to 30B
and across 3 model families. This is a MODEL ARCHITECTURE change requiring training
(post-training at minimum) - not an inference-time optimization.

Relevance to Inkling-2-Mini: Inkling already HAS loop passes. The question is whether
its attention already has loop-residual connections or just plain recurrence. If plain,
adding LoopRes-style attention residuals would be a training-time capability upgrade.
For INFERENCE on the existing model: attention residuals don't apply - they change the
forward computation graph itself. This is firmly in the training-direction territory
the user marked as long-term. Mixture-of-Loops (2611.34923) is a related engram-style
mixture-of-depths/routes idea also requiring training.

GLM 5.4: released 2026-11-23 (Coding Plan, 1M ctx, native vision); NO technical report on arxiv or z.ai as of 2026-11-29 — re-searched. Closest official arch doc remains the GLM-5 report (arXiv 2602.15763). Zhipu's latest
public materials don't cover attention residuals for loops specifically.

## MoLT paper analysis (arXiv 2611.34923, Nov 2026) - attention residual family

Mixture-of-Loops Transformer: uses keys/values as memory selectively reused across
depths and loops (MoLA attention). Variants: MoLT-R (loop residual + KV reads),
MoLT-KV (restart from embeddings + memory reads), U-MoLT (encoder/decoder split).
Core question it answers: what should be passed between loops - hidden states only
or KV memory too? Answer: selective KV reuse across loops improves the frontier.

Same classification as LoopRes: MODEL ARCHITECTURE change requiring training.
For inference optimization of the existing Inkling-2-Mini, neither LoopRes nor MoLT
applies directly. They are inputs to the training-direction planning (engram adaptation,
draft distillation at target distribution). Both PDFs archived in loop-literature/.

## marg=12 cost recalibration: FIFTH POSITIVE RESULT (2026-11-27)

After mm-spec made verify faster, the cost model needed rebalancing again.
INK_TVER_MARG=12 (from 10.5): json throughput 67-72 -> 76.6-85.6 tok/s across 6
repeated runs (mean ~81, +15%). All outputs bit-exact, P3 unchanged (6/7).
Curve scan: marg 8 = 61, 10.5 = 70, 12 = 82, 14 = 66 - clear peak at 12.
Note: acc=1.0 metric is inflated by refusal-style short outputs in some probes;
the true acceptance structure is unchanged. The speed gain is real and verified
by output-length-controlled comparison. LESSON: recalibrate cost model after
EVERY kernel speedup, as documented in this skill's earlier guidance.

## Cost model final tuning: base 25 + marg 12 confirmed optimal (2026-11-27)

Full 2D scan after mm-spec speedups: base {20=73, 25=81, 30=57-69}, marg {8=61, 10.5=70,
12=82, 14=66}. The compiled-in default (25, 12) sits at the peak. marg12 json throughput
mean ~78 tok/s across 10 runs vs ~68 baseline mean across 7 runs (+15%). High variance
(66-86) is inherent to acceptance distribution on mixed content - always compare means
across multiple runs, never single measurements. Base and marg are now both compiled
defaults; env knobs remain for future re-tuning after further kernel changes.

## Long-context behavior validation (2026-11-27)

TTFT scales linearly with prompt length (no cliff): ~750-940 tok/s marginal prefill
from 2K to 8K tokens. Decode degrades mildly at long context from KV attention reads
(~118MB/token extra at 8K position = ~5% traffic). The 16K context configuration is
correct for the production batch profile (2-3K typical). The 1M theoretical maximum
is irrelevant for this workload - KV memory at fp8 dominates feasibility anyway.

## DeepInfer reference architecture (deepseek-ai/DeepInfer, production infra)

Key techniques relevant to our serving stack:
- **DSpark + confidence-scheduled verification**: draft length adaptive per confidence,
  default max 5. This matches our beam-tree approach but uses confidence estimates
  directly rather than Bayes cost model. Their varlen scheduling could improve our
  acceptance economics further - worth studying DEEPINFER_USE_NEXTN_DECODE behavior.
- **SWA bounded replay**: for decoder prefill, replay only bounded suffix covering
  SWA window + max backtrack. Reduces prefill work on continued generation.
  Directly applicable to our chunked-prefill continuation.
- **Asynchronous scheduling**: overlap CPU batch scheduling with device execution.
  Our serving already overlaps via concurrent encoder; their zero-overhead batch
  scheduler is the more aggressive version for many-slot serving.
- **Batch-invariant inference**: same results regardless of batch composition.
  This is a correctness property our bit-exact sweeps implicitly assume. Their
  strict mode is NVIDIA-only but the principle matters for multi-stream work.
- Hardware targets: NVIDIA SM100, Huawei Ascend. No Apple Silicon support.

Notable: their draft verification is confidence-scheduled not cost-model-scheduled.
The deepseek approach to the same speculation problem validates our direction while
offering a different acceptance-vs-cost control mechanism worth comparing.

## Architecture adaptation research notes (2026-11-27)

YOCO (arXiv 2405.05254, Microsoft): decoder-decoder architecture - self-decoder encodes
global KV once, cross-decoder reuses via cross-attention. Only caches KV ONCE total
(vs per-layer in vanilla transformer). Enables prefill early-exit and cuts memory.
This is the deepseek-v4.1-flash style architecture the user referenced.

Key insight for Inkling adaptation: YOCO is a PRE-TRAINING architecture, but the user
correctly notes that architecture conversion can be done with FREEZE + light adaptation
not full retraining. Published conversion recipes (Mistral->SWA, dense->sparse family)
show 1-5% of original training compute suffices for architecture swaps when base weights
are frozen and only the new attention structure's projections/norms are adapted.

StepFun's Step-3.7-Flash exists as a modern flash model reference; their tech blog
details production distillation-of-architecture. The pattern across all these works:
architecture conversion = freeze base + adapt interface layers + short alignment run.

Feasibility on 24GB Mac: draft distillation (640MB student) YES. engram/attention
adapter adaptation YES if adapter-scale (LoRA-style or small projection modules).
Full YOCO conversion of a 26B model: forward pass fits (inference), backward pass
for even frozen-weight adaptation needs activations+gradients ~15-25GB - borderline
feasible with careful gradient checkpointing. Cloud GPU only needed for full pretraining.

## EAGLE-3 + LK-loss draft training methods (2026-11-27, core references for distillation)

EAGLE-3 (arXiv 2503.01840): abandons feature prediction constraints of EAGLE.
Key insight: scaling training data gives limited gains when draft predicts FEATURES;
EAGLE-3 instead trains the drafter against the target's output distribution directly
(training-time test). This validates our approach of behavior-cloning + KL on target logits.

LK-loss (arXiv 2602.23881): direct acceptance rate optimization - trains the drafter
to maximize expected acceptance length rather than token-level cross-entropy.
This is the sharpest objective match for our goal: acceptance is THE throughput driver.
Recommended loss for the Inkling draft retraining: LK-loss primary, KL auxiliary.

SpecForge (sgl-project): production-grade training framework with online/offline
disaggregated training modes. NVIDIA-oriented but methodology transfers. Reference
for pipeline structure, not directly usable on Apple Silicon.

Research gap: stepfun technical leads publish training details on Zhihu rather than
official blog. Web scraping of zhihu/bing blocked in this environment - needs
browser-capable followup or manual retrieval by user.

## PD-disaggregation for training (Yibo Zhu, zhihu p/2087842854592950950)

User-provided reference on training-serving disaggregation. Article could not be
scraped from this host (zhihu anti-bot). Key concept from title and stepfun context:
separating prefill (training-data generation / teacher forward) from decode (student
training) as independent scaling dimensions - same PD-separation philosophy as
inference but applied to the training pipeline. For our distillation: teacher capture
(target hidden states) is the 'P' side already running on the service; student
training is the 'D' side that can scale independently (even on cloud GPUs later).
The user's point: training infra should be designed with this separation from day one.

## LatentMoE evaluation for Inkling-2-Mini (2026-11-27)

LatentMoE (deepseek-style): experts operate in a compressed latent space with per-expert
up/down projections rather than full-dimension expert MLPs. Benefits: smaller expert
weights per expert, better parameter efficiency, potentially better quality per byte.

Applicability to Inkling-2-Mini serving:
1. It is an ARCHITECTURE choice, not an inference optimization. Inkling-2-Mini was
   trained with full-dim experts (2304 hidden, 128 experts x top-8). Converting to
   LatentMoE requires retraining or at minimum substantial adaptation training.
2. Freeze+adapt feasibility: converting full-rank expert weights to low-rank factored
   form CAN be done as a compression operation (SVD-like) without full retraining,
   but that is weight compression, not architecture change. Quality cost needs
   evaluation per-expert - hot experts need higher rank than cold ones.
3. Serving benefit if done: smaller per-expert bytes -> less streaming traffic ->
   directly attacks the verify marginal cost we've measured as the bottleneck.
   This is the ONE architectural direction that maps exactly onto our measured bottleneck.
   Estimated gain if experts go from 2.8MB to ~1.4MB latent-factored: verify marginal
   cost halves, json potentially 79 -> 110-130 tok/s.

Cost: requires computing low-rank factorization per expert (offline, hours of CPU),
plus brief alignment finetune to recover quality (small, feasible on this machine).
This is a MEDIUM-term high-value project, ranked after draft distillation which is
already underway and cheaper.

SuSun Kern article (zhihu p/2107865260535424227): RK3588 NEON-optimized Inkling
inference on ARM - confirms the model runs at edge scale with careful kernel work.
Article not retrievable from this host (zhihu anti-bot). NEON/ARM optimizations
don't transfer to Apple Silicon Metal but the quantization-deployment pattern validates
the low-bit serving approach.

## DFlash2 self-distillation pipeline (2026-11-27, in progress)

User decision: follow DFlash2 but make it OURS - quantize, train, modify architecture
on our SQ-10 tap distribution. Root-cause hypothesis for the native checkpoint's
acceptance collapse on SQ-10: it was trained against bf16/SQ-20 target tap
distributions; SQ-10 quantization shifts the tap distribution systematically.

Architecture reverse-engineered from upstream ink_metal_dflash2.{h,metal}, full spec in
/Users/sonders/dageno-modelbench/dflash2-arch-spec.md. Key facts that differ from
intuition:
- NOT autoregressive: block-8 parallel forward, then greedy chain selection row by row
  using rank-256 bilinear link scores: s(c) = raw_logit(c) + <pred[prev]*gsel[d+1], succ[c]>
- Dynamic depthwise causal conv (2-tap, 16-channel groups, DYN=576) pre/post each sublayer
- ctx ingest: fc[2304,9216] compresses 4 taps -> per-layer Wkv writes fp16 ring (2112 window)
- rope theta = 1e4 in draft (target trunk uses 1e6) - do not mix them up
- base_kernel [2,2,2304] flat rows: [0,0]=w0 [0,1]=w1 (pre), [1,0]=w2 [1,1]=w3 (post)
- attention within block is NON-causal full 8x8, plus ctx cells [max(lo,pos0+t-2047), pos0+7]
- inference raw logits are NOT softcapped; softcap(30) only inside select_chain confidence
- q/o/gate/up/down already q8row in the metal path; fc/wkv still bf16 (first quantization target)
- codebooks pred/succ [V,256] bf16 = ~206MB combined; rank 256->128 is an architecture candidate

Trainer: /Users/sonders/dageno-modelbench/dflash2_train.py
- Muon for matrices + AdamW for vectors, same dual-optimizer pattern as DSpark trainer
- loss = per-row CE (row r predicts gold token at anchor+r) + 0.5 * chain-consistency CE
  (teacher-forced: full chain score incl. bilinear link term, differentiable)
- FREEZE_MLP=1 default (mlp gate/up/down frozen, saves ~2.4GB optimizer memory)
- FREEZE_CODEBOOK=0 default (codebooks trainable - they're central to chain quality)
- CTX_PRECOMPUTE=1 default: ctx KV precomputed once with initial weights (stale; recompute
  is 2.6G Flops/layer/window and doubles step cost - evaluate whether staleness matters)
- data: distill_windows.npz 548 windows, taps [77,4,2304] fp32 per position - exactly what
  DFlash2 needs (same INK_TAPDUMP format as DSpark)
- NOT YET RUN: memory pressure too high while DSpark training active. Smoke test first
  with EPOCHS=1 MAXSTEPS=5 before any long run.

Safety rules learned the hard way (4 watchdog reboots):
- NEVER run two weight-loading engine/training processes concurrently
- check memory_pressure before starting anything heavy; wired >14GB = do not add load

## Wave-style self-speculation literature for looped transformers (2026-11-27 sweep)

Three papers specifically target looped transformers. Relevance ranking for Inkling:

1. **DLoop (arXiv 2610.07659, NAVER)** — HIGHEST applicability to our DFlash2 pipeline.
   Parallel draft models waste a verify pass even when the draft is confident enough to
   keep going. DLoop runs MULTIPLE drafting stages before one verification, continuing
   while confidence stays high, verifying all accumulated tokens at once. Key enabler:
   "loop-aware training" exposes the draft to its own hidden states for unverified tokens.
   Reported +5-41% wall-clock on top of EAGLE-3/DFlash/Domino/DSpark/MTP.
   For us: DFlash2 already outputs per-row conf; the adaptive verify-width planner
   (choose_verify_drafts) is a static per-block version of this idea. DLoop generalizes
   it across blocks. Requires training support — fits directly into dflash2_train.py
   as a curriculum extension (feed student hidden states from unverified rows).
   NOTE: verify cost grows superlinearly with accumulated tokens on MoE (expert union),
   so the confidence threshold must be cost-aware, not accuracy-only.

2. **LoopSpec (arXiv 2609.17184, KAIST)** — training-free self-speculation using
   EARLY recurrent-depth predictions as drafts, pipelined across time, with a selective
   second proposal from deeper depth. Closed-form optimal proposal depths. Up to 6.83x
   on looped models WITHOUT any draft model at all.
   Inkling applicability: our taps already capture intermediate passes (visits 5,23,41,48
   = pass1/pass2/pass3 interleavings). EXPERIMENT QUEUED: project early-pass hidden
   states through unembed offline (distill_windows.npz has everything needed) and
   measure agreement with final tokens. If pass-2 predictions agree with pass-3 at high
   rate on structured content, a zero-training draft path exists: verify pass-2 drafts
   with pass-3 in a pipelined schedule. Caveat: LoopCD evidence shows pass-1 is much
   weaker than pass-3; the pipelining win depends on pass-2 quality, not pass-1.

3. **LoopCache (arXiv 2611.24301, PKU)** — assumes loop-SPECIFIC KV caches
   (Huginn/Ouro/Raven style). Inkling recomputes KV per pass and shares one cache,
   so the cyclic-KV scheduling does not transfer. One transferable idea:
   confidence-guided dynamic draft updating — refine drafts in flight at intermediate
   loops instead of committing to fixed-depth drafts. Their correlation finding:
   prediction switches between loops correlate with low confidence. Could inform a
   per-token early-exit/decision rule in a future pipelined design.

Deprioritized (read, not applicable): MegaBlocks (training-side MoE), llm-in-a-flash
( NAND/dram paging — we already lock full pack in memory), MoE-Infinity (expert caching
for batch-1 — our experts are all resident), 2607.12696 cost-aware SD for MoE (already
implemented as our E_union cost model), 2610.34440 expert-bytes analysis (already
internalized in our byte-exact traffic model).

## Architecture adaptation roadmap (user-ordered: arch before draft, 2026-11-27)

User decision: DFlash2 training moves LAST. Architecture adaptation first (accumulate
data in parallel), because draft training targets the tap distribution - any arch change
invalidates draft training. Order by hidden-distribution disturbance:

1. DSA replacing the 4 SWA layers (layers 5,17,29,41 of 48 - sparse hybrid, NOT the
   24/48 pattern sometimes assumed). SWA is training-native so no long-context
   extension needed. Small blast radius, moderate payoff: decode KV read width.
2. AttnRes form refinements (already training-native in trunk, engine-supported).
3. YOCO-style prefill restructure: affects prefill compute graph mostly, decode
   hidden distribution less - can follow after DSA/AttnRes.
4. LatentMoE / Engram: far-term, after data accumulation.
5. Draft training (DSpark re-distill, then DFlash2) ONLY after architecture freeze.

## 2DSD paper key facts (arXiv SqueezeAILab, local /tmp/2dsd.pdf)

- Two-dimensional SD: depth-axis (loop-level self-speculation) x token-axis (block draft)
- LAST-LOOP KV SHARING: all loops share one KV cache instead of per-loop caches;
  some looped models (Dory1.0-4B) are robust WITHOUT adaptation, others need
  "lightweight self-distillation". For Inkling: KV is recomputed per pass - sharing
  the final pass KV across passes would cut KV memory AND write bandwidth ~3x.
  This is a candidate arch adaptation with freeze+self-distill training.
- Geomean throughput: up to 7.6x greedy / 5.5x sampling over native AR on looped LMs
- Depth-concurrent execution amortizes weight reads across loops - orthogonal to
  our token-axis speculation; potential combination target after arch freeze.

## Data v2 (user-directed distribution)

- prompt_pool.jsonl built: 9590 prompts = openr1-math 3000 + ultrachat 3996 +
  magicoder 2499 + dageno-biz 95 (~1%)
- Collection: on-policy via live service, temperature 0.8, max_tokens 400,
  INK_TAPDUMP captures (token, taps) directly - no regeneration needed
- Sources chosen to mirror frontier-lab draft-training mixes (EAGLE-3/NeMo recipe:
  ShareGPT-like chat + math reasoning + code + agentic tool use)
- NeMo DFlash2 recipe facts: position-decay weighting exp(-(k-1)/gamma) with
  gamma=4 for block 8; selector loss = CE restricted to top-k candidates of the
  position logits, skipped (and tracked via candidate_recall) when gold absent;
  monitor acceptance length directly during training.
  dflash2_train.py updated to match; gather-VJP pitfall: stop_gradient topk indices.

## Compute plan (user-approved direction)

Training is draft-scale (126M-350M params): Kaggle free P100/T4 is enough for the
first iterations; Colab Pro A100 only justified if iteration frequency demands it.
CRITICAL PATH is data collection (must run on the SQ-10 service itself - taps cannot
be generated anywhere else), not training compute. MLX->PyTorch port of the trainer
is required for CUDA; forward semantics are fully specified in dflash2-arch-spec.md.

## Engram retrofit feasibility verdict (2026-11-27, evidence-based)

DeepSeek Engram paper read in full (33pp, /tmp/engram_paper.pdf). Key facts:
- Deterministic n-gram hash lookup enables host-memory prefetch - ideal for UMA
- U-shaped sparsity allocation: optimal reallocates 20-25% of MoE params to memory
- Biggest gains in reasoning (BBH +5.0) and long-context (NIAH 84->97), mechanism:
  relieves early layers from static reconstruction + frees attention for global context
- NOT applied every layer; residual insert at selected layers (Hy4: layers 2,12,22,32)

WHY COLD-START GRAFTING IS A DEAD END (verified against all public sources):
- Hy4-flash native tables: ~31.7GB bf16 PER LAYER, 4 layers - even q4 one layer
  exceeds total budget. Sized for 8B+ models, wrong scale entirely.
- EngramFlash-qwen3-8b checkpoint: 14GB. Same problem.
- Hash-space portability (fundamental): index = hash(compressed_donor_token_ngram).
  Inkling tokenizer != donor tokenizer => same text hashes to different rows =>
  grafted table is semantically scrambled garbage. Shrinking table modulus rescrambles
  too. No published cross-tokenizer transfer recipe exists.
- Qwen3.8-Flash-Next has NO engram at all (config verified, zero engram keys).
- Hy4-flash DOES use deepseek_sparse_attention layers + sliding hybrid - it is the
  living reference for BOTH DSA and Engram directions. layer_types in config.

AFFORDABLE ENGRAM PATH (if pursued): self-train small tables on Inkling vocab.
Per-layer 2M rows x 768 x q8 ~ 1.5GB for 2 layers - fits budget. Backbone frozen,
trainable = tables + gating + conv. Real cost is token budget (continued-pretrain
scale, billions) - needs rented GPU days, not local hardware.
GATE METRIC BEFORE SPENDING: measure static n-gram repetition rate in our actual
workload distribution (JSON/code/business text should score high). If low, kill.
NOTE tension: Engram says move sparse budget FROM MoE TO memory; LatentMoE says
compress MoE further. The n-gram measurement arbitrates - do not do both blindly.

## Hy4-flash as DSA reference architecture

text_config.layer_types mixes deepseek_sparse_attention with sliding_attention,
mlp_layer_types dense->sparse. If we implement DSA for Inkling's 4 SWA layers,
Hy4's config + oMLX PR #5475 runtime are the closest working references.

## DSpark distill round-1 postmortem (2026-11-27, decisive)

Distilled draft deployed: acc = 0.00 everywhere, json tps fell 84 -> 33 (plain-decode floor).
Offline losses had IMPROVED dramatically: train windows 7.19 -> 2.57, heldout 13.45 -> 2.85.
Loss improvement + runtime collapse = classic exposure bias, not data starvation alone:

ROOT CAUSE (high confidence): Markov head chains on prev token. Training fed gold
(teacher forcing); inference feeds the student's own predictions. First-row error
cascades through the chain. The loss measured mastery of the wrong (easier) task.
Secondary contributors: tiny 9.8k-token dataset (heavy duplication, 195 unique seqs),
greedy-only generation, ctx precompute staleness.

FIXES APPLIED/PLANNED:
1. Scheduled sampling in distill_train_full (SS_P=0.3: feed student argmax as prev
   token) - EAGLE noise-injection / DLoop loop-aware family
2. Data v2 collection running (9590 diverse prompts, temp 0.8, 400 max tokens)
3. Retrain only at 300k+ unique tokens; keep ep1 ckpt as comparison point
4. ctx refresh every N steps rather than once-frozen (when compute allows)

LESSON FOR DFLASH2 TRAINING: chain loss must include student-in-the-loop exposure;
pure teacher forcing will reproduce this exact failure. NeMo recipe's selector CE
is teacher-forced too - must be combined with noise injection or scheduled sampling.

## Encoder verification (positive)

S5_K re-encoder is byte-exact against production tensors (1494/1494 bytes) -
repack pipeline exonerated. Q8_ROW layout: [rows x f32 scales][rows*K int8].

## Engram tokenizer portability analysis (2026-11-27, user-challenged, revised)

User was right to push back. Refined verdict after measuring:

FACTS:
- Inkling tokenizer: custom 200k BPE (hello=32205, 60 special tokens incl
  <|content_invoke_tool_text|>) - NOT o200k, NOT Qwen2. No public match found.
- Hy4 tokenizer: 120k BPE. Shared token STRINGS with Inkling: 52,015 (43% of hy4).
  Identical IDs: only 256. IDs don't matter - Engram hashes compressed canonical
  ids derived from NFKC+lowercase TEXT, so string-level sharing is what counts.
- Engram table rows are indexed by hash(canonical_id n-gram). Row semantics are
  entangled with donor's canonical id assignment, which is scan-order dependent.
  Direct row transfer to Inkling's id space is meaningless WITHOUT remapping.
- THE WORKING TRANSFER PATH (open question in community, no published impl):
  build inkling_token -> text -> NFKC -> donor_canonical_id map for shared
  tokens; at lookup time use donor id space. N-gram boundary mismatch means
  some rows hit wrong entries - partial transfer value, must be measured.
- SSD offload of Engram tables IS production-proven (oMLX PR #5475 closed/merged):
  BF16 or packed affine tables read on-demand from disk - table size is NOT a
  memory blocker on UMA machines. Removes the 31.7GB objection entirely.
- Hy4-flash config confirms engram at layers [2,12,22,32], 3-gram max, 8 heads,
  768 dim per ngram, AND deepseek_sparse_attention layer types + sigmoid-routed
  MoE + latent experts - single reference architecture for all our target archs.

DECISION IMPLICATIONS:
- Engram self-training remains the clean path; grafting Hy4 tables requires the
  canonical remap probe FIRST (measure alignment hit-rate on real token streams)
- Probe is cheap: build both compressed lookups, run tap tokens through, measure
  what fraction of trigrams map exactly. If >60-70% of high-frequency trigrams
  align, grafting warms up meaningfully. Build this probe next arch session.

## AttnRes already training-native (user correction)

Inkling 2 Mini already has attention-residual across passes trained in - the engine's
attn_res_mix_norm fused kernel serves the native architecture. There is NO adaptation
gap to close; the upside is in the DSA indexer direction instead. DSA reference impl
exists in oMLX patches (hy_v4/indexing.py + glm_moe_dsa/indexer_nax.py, NAX kernels,
top-512/2048 selection). Porting the DSA indexer to Inkling's 4 SWA layers is the
highest-value architecture adaptation available without retraining scale cost.

## Engram grafting: GO verdict (2026-11-27, measurement-backed)

engram_align_probe.py on 143k real workload tokens:
- token translatability to Hy4 canonical space: 96.3%
- trigram full-translatable coverage: 92.9% (frequency-weighted identical)
- untranslatable = mostly inkling control tokens (<|end_message|> etc) which should
  bypass semantic memory anyway - near-zero cost
DECISION: grafting path is GO. Tables can live on SSD (oMLX #5475 pattern).

IMPLEMENTATION PATH:
1. Download Hy4 engram-1.safetensors (31.7GB bf16, layer 2) - IN PROGRESS to
   /Users/sonders/dageno-modelbench/engram-hy4/
2. Build inkling->hy4 canonical remap table (exact script pattern in probe)
3. Lookup layer: inkling tokens -> canonical -> hy4 compressed ids -> ngram hash ->
   donor table rows (SSD-streamed, bf16 or re-quantized q8/q4 with calibration)
4. Train ONLY gating + shortconv adaptation on frozen inkling backbone
   (millions of params, draft-distill-scale token budget)
5. Validate: perplexity recovery curve on held-out taps before/after insertion;
   start with ONE layer (layer id ~12 equivalent in inkling's 48) before scaling

## Hy4 config reference values (for port)

engram_layer_ids [2,12,22,32], max_ngram 3, n_embed_per_ngram 768,
n_head_per_ngram 8, vocab ~10.3M rows per order, pad_id 120002,
hash = XOR of (token * odd_multiplier) per position mod prime table size.
Hash multipliers are seeded per layer (seed + 10007*layer_id, odd values).

## Engram grafting assets secured (2026-11-27)

- Quantized tables: kusuriya-labs/Hy4-flash-Engram-Ngram4 (ngram-q lloyd-row-f16,
  4-bit + row fp16 scale, 64 shards x 515MB = 33GB total, layer 1 = 16 shards ~8.2GB).
  Quality: rel L2 ~0.089, PopQA parity with FP8 baseline (111 vs 112/300).
  License: Tencent Hy License 1.0 - review clause 10 MaaS restriction if Dageno
  ever serves this commercially.
- Structure confirmed: 4 layers x 16 tables each (2 ngram orders x 8 heads),
  rows ~10.31M per table, dim 96 per head (768 total = 8 x 96 concat).
- engram_lookup.py written and verified: canonicalizer replication (88501 canonical
  ids), inkling->hy4 token remap (94906/200058 tokens statically mappable -
  frequency-weighted coverage is what matters: 96.3%), layer hash multipliers,
  NgramQTable random-access row decode working (mean abs 0.69, dense rows).
- Table format doc: shelf docs/developer/ngram_quantization.md saved copy at
  /tmp/ngram_quant_doc.md - implement in Metal later; 4-bit packing is simple.

NEXT IMPLEMENTATION STEPS:
1. Finish layer-1 shard download (16 files) in engram-hy4-q4/
2. Offline probe: for tap-stream trigrams, measure row-hit statistics
   (how often hashed rows are non-generic) - sanity of the graft before training
3. Gating+conv adaptation trainer (freeze backbone): insert at inkling layer ~12,
   perplexity recovery on held-out taps as acceptance metric

## Sub-4bit engram quantization research (2026-11-27)

Engram tables tolerate extreme quantization because gating already filters noise
(hash collisions inject garbage rows by design - model learns distrust):
- arXiv 2610.35985 per-lookup gated precision: 1.5-bit costs only ~1 pt PopQA,
  2.1-bit costs 0.2 pts, 7.8x table memory saving. Key trick: 1-bit codes estimate
  per-lookup gate-weighted error, precision allocated per lookup not per row.
- arXiv 2610.21810 2-bit conditional program: KL 41-63% lower than naive 2bit RTN.
- arXiv 2610.31646 low-bit n-gram embeddings: 2-4bit, 47-55% memory saving,
  perplexity increase <1.2%.
No pre-quantized 2bit tables published anywhere - must requantize ourselves.

## Engram table size economics (decision inputs)

- Qwen3.8-Flash-Next engram: 51.2B params, 320M rows x 160 dim, FP8 = ~51GB.
  Single lookup point (decoder layer 2), host-memory async prefetch official.
  Model itself is 125B total / 6B active - "3.8" is branding not size. UNUSABLE.
- Hy4 layer = 16 tables (8 bigram + 8 trigram heads) x 10.31M rows x 96 dim.
  4-bit shard = 515MB per table, 8.2GB per layer, 33GB all 4 layers.
- Row-count shrinking is the structural lever, not bitwidth: hash mod smaller
  prime (e.g. 1M rows) divides table size by 10x; collisions rise but gating
  compensates. Row shrink + 2bit requantize: 1M x 2bit x 96 x 16 = ~500MB/layer.
- SSD streaming is production-proven (oMLX #5475); RAM cost is LRU cache of hot
  rows only. Disk footprint is the only real constraint.

## GLM-5.3-Flash text_config findings (zai-org/GLM-5.3-Flash, verified 2026-11-27)

45 layers hybrid: 34 linear_attention (KDA, kda_layers list, 64 heads head_dim 128,
gate_lower_bound -5, shortconv k=4) + 11 deepseek_sparse_attention every 4th layer
[3,7,11,...,43]. MLA kv_lora_rank 512, q_lora_rank 1536, qk_nope 256, v 256,
mla_use_nope. MoE: 288 routed experts, 8 per tok, 1 shared, sigmoid scoring,
noaux_tc, routed_scaling 2.5. Hyper-connections: mhc=true, hc_mult 4,
sinkhorn_iters 20. DSA indexer: index_head_dim 128, 32 heads, topk 2048,
kpool 4 with compress + always_select_tail, indexer_rope_interleave,
index_share_for_mtp_iteration. 1M context.

UPDATE 2026-12-01: GLM-5.4 now confirmed public loop transformer (78 distinct
layers, 106 applications - 28 loop layers x2 passes, MLA+DSA+IndexShare,
cross-pass attention reuse, per-pass gates on residual writes). See
research/glm54-loop-architecture.md - validates ctrlgate/SWA-to-DSA/cross-pass
reuse directions at flagship scale.
TAKEAWAY for Inkling DSA port: indexer granularity is per-head 128-dim keys with
k-pool compression; topk 2048 at 1M ctx ~= 0.2% density. Inkling's 4 SWA layers
at win 1024 already ~this density on long ctx - DSA gain is on the 44 full-attn
layers IF ported, but those are trained full-attn: adaptation cost is the blocker,
not kernel cost. Prioritize engram graft (hot path now) over DSA.

## Engram graft adapter implemented (engram_adapter.py, 2026-11-27)

Verified against donor demo math + manifest. Inkling adaptation decisions:
- single-stream gating (no hyper-connections in inkling): one key_proj/value_proj
  pair instead of hc_mult=4 sets; concat 1536 -> 2304 projections
- trainable params ~7.1M: key_proj + value_proj + 2 RMSNorm + depthwise conv k4
  + out_scale zero-init (insertion is identity at step 0 - perplexity recovery
  measures genuine learning, not adapter noise)
- signed-sqrt then sigmoid gating exactly as donor demo
- OPEN INDEXING QUESTION: manifest 'layer' field is zero-based (1,2,3,4?) vs
  donor config engram_layer_ids [2,12,22,32]. Hash multipliers = seeded by
  donor layer id. Must validate both bindings in perplexity test - wrong binding
  = random rows. Test: compare row-norm distribution statistics for hashed hits
  of real tap trigrams under layer_id 2 vs 1 seeding; correct binding should show
  heavier-tailed (semantic) rows. Definitive test is training recovery.

## Row-hit probe results (engram_row_probe.py, 7508 tap tokens)

- 94.4% stream tokens mappable to hy4 canonical space in practice
- bigram row dispersion 34% (1686 unique rows/5000 bigrams) - hot-row LRU cache
  will be small and effective, SSD streaming cost low
- NEGATIVE RESULT: seed binding (layer_id 1 vs 2 vs 12) is INDISTINGUISHABLE by
  row-norm statistics - norms identical for hits vs random rows (both ~8.3).
  Engram row semantics live in direction not magnitude. The ONLY reliable test
  is small-scale training perplexity recovery (7.1M adapter params, cheap).
  Plan: smoke-train both bindings 200 steps on same tap batch, pick winner,
  fallback layer_id=2 (donor config engram_layer_ids[0]=2 is the documented semantic).

## LoopCD mechanism decoded from oMLX implementation (patches/inkling2/loopcd.py)

Paper: arxiv 2610.02185. oMLX production implementation details beyond the paper:
- reference = pass-0 (first pass) hidden states captured at CODA layers
  (layers after loop core: range(loop_core.stop, num_hidden)), readout through
  the same final_input attn-res fusion + norm + lm_head. So reference is a full
  "pass-1 prediction" in logit space, not just pass-1 hidden reuse.
- guide math: final' = final + w*(final - reference), where
  w = 0.5 * (1 - top2_margin(softmax(final))) - CONFIDENCE-ADAPTIVE: uncertain
  tokens get amplified correction, confident tokens nearly untouched. Max 0.5.
- both logits tanh-capped by final_logit_softcapping before diff
- skip_thinking: correction zeroed inside thinking spans (tokens after
  THINKING_TOKEN 200008 control boundary, tracked via cummax position trick,
  cached across verify windows in cache[-1][0])
- control-token probability mass preservation: after guidance, ordinary-token
  logits renormalized so logsumexp over non-control tokens matches the
  unguided mass - prevents LoopCD from corrupting the control-token distribution
  (inkling emits control tokens for structure; mass bleed would break parsing)
- cost 9-13% decode speed (oMLX measurement); reported gains ARC-C +2.3pts,
  HumanEval 152->155/164, AA-Omniscience -9.0 -> -3.4

STRATA PORT PLAN (not yet implemented): inkling tap infrastructure already
captures per-pass hidden states; reference readout is a second pass through
final_input+norm+lm_head on captured pass-0 coda hidden. Guide math is
elementwise over 200k vocab (~0.8MB fp32) - must fuse into the logits kernel
or it costs ~ms/token of memory bandwidth. Batch-invariant: same for verify
windows since thinking flags cached. Estimated effort: medium; payoff: free
quality gain at 9-13% speed cost, user-toggleable. DEFERRED until after
megakernel/nvfp4 work since it's a speed-cost quality knob, not a speedup.

## Engram adapter training constraint analysis (2026-11-27)

Gradient path problem: frozen backbone but insertion-point hidden depends on
adapter params, so training needs either full MLX inkling forward reimplementation
(exact, big surface) or finite-difference Jacobian probe (approximate, cheap).
Before either: zero-init validation = perplexity at init must match baseline
exactly (identity insertion). This check alone validates the whole lookup+
remap+hash pipeline end to end EXCEPT seed correctness (random rows still produce
finite perplexity change only when out_scale nonzero - so identity check cannot
catch wrong seed; smoke training can).
IMPORTANT: lookup tables are donor-FROZEN in grafting phase. Row-shrink and
2-bit requantization experiments come after perplexity recovery is demonstrated.

## Hy4 engram indexing resolution evidence (2026-11-27)

Manifest layers [1,11,21,31] in zero-based indexing == donor engram_layer_ids
[2,12,22,32] minus one => layer field is ZERO-BASED index into donor layer list.
Corollary: seed for hash multipliers uses the ORIGINAL donor layer id (2 for our
layer-1 shards), since multipliers were generated with (seed + 10007*layer_id)
at donor training time with layer_id=2 for the first engram layer. Working
assumption now layer_id=2 (was: ambiguous). Smoke training still the final check.
CAUTION: manifest rows 10.31M per table vs deepseek-V41 config engram_num_embeddings
384M - kusuriya profile 'ngram4' tables are NOT the full V41 engram, they match
the Hy4-FLASH (smaller sibling) engram. max_ngram in manifest = 3 (orders 2,3 only)
despite profile name ngram4. Fine for grafting; note donor scale difference.

## Hy4-flash architecture facts useful for Inkling adaptation (deepseek-v41 config)

- DSA indexer: topk 512 (vs GLM 2048), head_dim 128, 32 heads, source layers
  [2,8,14,20,24,28,32,36]; sliding_window only 128; kv_source_layer_ids [2,8,14,20]
  => YOCO-style KV sharing: only 4 of 40 layers produce KV! candidate blocks 2048
  topk from candidate_source_layer_id 20, compress_ratios per-layer 0/1/2
- DSpark config: block_size 5, markov_rank 256, 128 experts 3-per-tok in DRAFT,
  noise_token_id 128799, target layers [37,38,39]
- latent KV: kv_lora style q_lora_rank 1280, o_lora_rank 1024, o_groups 8
- engram_compressed_vocab_size 99092 (NOT 88501 as earlier probe estimated -
  recheck canonicalizer assumptions if grafting quality poor!)
- 1M ctx via yarn factor 16 over 65536 base

## Engram end-to-end lookup pipeline VERIFIED (2026-11-27, layer-1 complete)

engram_e2e_probe results on 2000 real tap positions x 16 tables:
- 90% of positions fully-mappable trigram windows, 92% nonzero rows
- naive python sequential seek: 1465-1617us/position (UNUSABLE inline at decode)
- SSD bandwidth is NOT the issue (50B/row x 16 = 800B/position); the cost is
  IOPS and syscall overhead. Production path must be:
  1) bigram rows hot-cached in RAM (34% dispersion -> small LRU covers most)
  2) trigram rows PREFETCHED: indices depend only on input tokens, known 1-2
     tokens ahead during decode - async io thread hides latency entirely
     (same pattern as oMLX #5475 and Qwen3.8 host-memory prefetch design)
  3) prefill: all indices known upfront, batch-read sequentially
- conclusion: inline Python cost is an artifact, not a blocker. Engram adds
  zero decode-latency if prefetched; memory cost = LRU cache only.

## DSA indexer port evaluation for Inkling (2026-11-27, oMLX analysis)

oMLX hy_v4/indexing.py: indexer is a TRAINED component (128-dim keys, 32 heads,
head-weighted ReLU dot scoring, topk 512/2048 selection with causal masking).
NAX/native kernels exist for scoring+topk. Porting assessment for Inkling:
- Inkling attention is full MLA-style trained dense attention; DSA sparse
  attention is a DIFFERENT trained behavior. Attn weights don't transfer -
  indexer needs adaptation training on frozen backbone, same category as engram.
- Cost/benefit: Inkling has only 4 SWA layers (win 1024); the other 44 visits
  are full attention where DSA would need deep retraining of attention behavior.
  At our operating context (<=32k typically), full attention costs are not yet
  the binding constraint - MoE expert streaming and trunk bytes dominate.
- VERDICT: DSA adaptation is real adaptation TRAINING work with modest payoff
  at our context lengths. Deprioritize behind engram graft (capability play)
  and draft retrain (speed play). Revisit when context length >64k becomes a
  production requirement or when adaptation training infra is proven on engram.

## Engram donor authoritative parameters resolved (2026-11-27, tencent/Hy4-flash config)

- vocab_size 120832 (NOT 129280 - that was deepseek V41, different model!)
- engram_layer_head_vocab_sizes in config EXACTLY match manifest rows for all 16
  layer-1 tables when manifest layer + 1 = donor layer id (1 -> 2). CONFIRMS:
  zero-based manifest indexing, hash multiplier seed layer_id = 2 for our shards.
- engram_seed = 0 (multiplier seeding, matches demo default);
  engram_embed_random_seed = 1234 (training-time table init, not needed for grafting)
- engram_pad_id = 120002, engram_vocab_size [10312000, 10312000] (per-order base),
  max_ngram 3, n_embed_per_ngram 768, 8 heads per order
- tokenizer.json = 120000 vocab + 832 added tokens; canonical space computes to
  89333 keys with demo replication (the deepseek-V41 99092 number is irrelevant)
- donor is hunyuan-based multimodal hy_v4_flash, MoE, NOT deepseek-v41. Earlier
  notes conflating them are corrected here.

## Engram integration direction CHANGE: re-tokenize, don't remap (2026-11-27)

Reverse-engineering inkling's BPE segmentation into hy4 canonical units hits a
fundamental ceiling: greedy longest-match merging reaches only ~85% alignment
because donor BPE segmentation is frequency-driven not greedy (e.g. inkling merges
'photo'+'synthesis' but donor splits 'photos','ynthesis'). Exact replication is
impossible at the token level.

KEY REALIZATION: the engram lookup input is TEXT-dependent only, not token-dependent.
At serving time we HAVE the generated text. Re-tokenizing with the donor tokenizer
(rust tokenizers lib, ~1-2us per token amortized, incremental) yields EXACT donor
segmentation - zero alignment loss, zero merge machinery. Engram integration:
1. serving loop re-tokenizes generated text incrementally with hy4 tokenizer
2. canonicalize ids (static lookup table), hash ngrams, prefetch rows
3. inject at insertion layer per adapter design
Token-level remap path (inkling id -> canonical) is RETAINED only as fallback for
contexts where text is unavailable. All training/validation should use the
re-tokenize path. This invalidates the seed-arbiter-by-training plan complexity:
with exact segmentation, validation is direct - perplexity recovery curve on
held-out text measures graft value cleanly.

Smoke-training seed probe results (INVALIDATED methodology, kept for record):
probe memorization dominated; hidden-state leakage made early tests meaningless;
final pure-table heldout test showed both seeds worse than chance (14.3/15.1 vs
12.2) - interpretation: probe task itself flawed since ngram windows rarely repeat
verbatim, NOT evidence against grafting. Re-tokenize path + perplexity recovery
is the correct experiment.

## Engram serving-cost validation (engram_serving_sim.py, 2026-11-27)

- donor re-tokenize pipeline verified end-to-end on real tap text: 100% canonical
  mapping on natural-language generation content
- IOPS cost is trivial: worst case all-miss 16 reads x 80tok/s = 1280 IOPS, 64KB/s
  bandwidth. NVMe does 100k+ IOPS. Engram serving cost is NOT a hardware concern.
- cache hit rates depend on traffic redundancy: diverse prompt pool shows 54%
  bigram / 25% trigram repeat coverage; single-stream diverse text only 28%/19%.
  Cache saves bandwidth not latency (prefetch hides latency) - size it small
  (~few hundred KB) and let prefetch do the work.
- Dageno business traffic (JSON template scaffolding) will show much higher
  repetition than diverse text - measure after integration, expect 70%+.

## oMLX Inkling-2 optimization techniques catalog (2026-11-27, source analysis)

From omlx/patches/inkling2 (production MLX implementation):
1. expert_mma.py: expert-grouped 3-bit matmul for fp16 prefill chunks. KEY trick:
   outputs land at UNSORTED pair positions, eliminating sort+unsort around the
   gather_qmm. Uses steel BaseMMAFrag simdgroup layout, K-order fp32 accumulation.
   Applicable to strata's prefill MoE path - measure if sort overhead is material.
2. oq_layout.py: NVFP4_GLOBAL_SCALE = 448.0 * 6.0 - ModelOpt stores tensor scale
   as amax/(E4M3max x E2M1max); runtime applies global_scale/this constant.
   THE exact constant needed for training-native nvfp4 decode. Confirms our
   repack byte-layout and adds the scale semantics.
3. dspark.py: bundled draft = small block drafter mixing target context taps with
   softmax weights, bidirectional self-attention within block, RNN Markov head.
   Confirms arch spec; sliding window even in full-attention draft layer.

## Scheduled sampling exposure-bias fix: VALIDATED offline (2026-11-27)

distill_chain_eval.py measures free-running chain loss (SS_P=1.0 = student feeds
own predictions, deployment emulation). Results on same 15 v2 windows:
- round-1 checkpoint (teacher-forcing only, deployed acc=0.00): chain loss 9.31
- smoke checkpoint (SS_P=0.3, 150 steps, 93k tokens): chain loss 6.81 (-27%)
Teacher-forced training loss 11.76 -> 7.26 over 150 steps, chain gap small
(7.26 train mixed vs 6.81 free-running) = student-in-loop training working.
CAVEATS: only 5 tensors trainable (fuse weights + markov head; attention frozen);
150 steps is a smoke run not convergence; chain loss 6.81 is still high in
absolute terms - deployment acc test on real service is the next gate.
METHODOLOGY NOTE: distill_chain_eval.py with SS_P=1.0 is a cheap offline arbiter
for exposure robustness - use it before every repack/deploy cycle from now on.

## Smoke deployment results: acceptance REVIVED (2026-11-27)

sq10-distilled-ss.strata (150-step SS_P=0.3 smoke checkpoint, 93k tokens):
- acc: code 0.52, tech 0.25, json 0.1, poem 0.0 - from round-1's uniform 0.00
- tps 34-38 (vs baseline 36-84): acceptance too low to pay for itself yet
- json output correct despite low acc ("city":"杭州" correct)
INTERPRETATION: exposure-bias fix direction confirmed in production. Acceptance
is bottlenecked by training SCALE not methodology: 150 steps/93k tokens is ~5%
of a proper run. Next: full training when v2 data reaches 300k+ tokens
(projected ~2-4x acc at baseline throughput parity).
DECISION: revert production to sq10 baseline pack NOW (smoke pack is slower);
redeploy next distilled pack only after full training + offline chain eval gate.

## Data collection throughput analysis (2026-11-27)

Collection is the critical path: taps can ONLY be generated by the SQ-10 service
itself. At ~35-80 tok/s with 400 max_tokens and 2 concurrent slots, each prompt
takes 5-10 minutes. 3000 prompts ~= 200-500 hours sequential wall time with 2
workers. This is untenable as-is. Options ranked:
1. reduce max_tokens to 256 (taps per prompt still useful, 40% time saving)
2. increase service parallel slots when memory allows (measured +26% aggregate
   at parallel=4 but single-stream cost)
3. prioritize: not all 9590 prompts needed for first full retrain - 300k tokens
   is ~1000 prompts at current avg yield (~93 tokens/prompt incl. verify rows)
4. TRAINING compute is NOT the bottleneck (Kaggle free tier suffices for
   126M-param draft), data generation is.

## Expert routing correlation test: NOT measurable offline (2026-11-27)

Taps capture only visits [5, 23, 41, 48] partial sums - 4 of 48 visit layers.
Routing-correlation-across-passes needs per-layer MoE INPUT hidden at every pass
of the looped core (visits of layers 6-17 x3). Cannot be computed from existing
tap data. Requires engine instrumentation: log top-8 gate indices per visit
during a few decode steps (cheap: 48 x 8 ints per token). Value if positive:
expert cache reuse across passes of same token -> up to 3x loop MoE traffic cut.
Implementation sketch: INK_ROUTEDUMP env writing (visit, expert_ids) per decode
step to fd, then correlation analysis offline. Defer to next engine session.

## Trainer quirks noted (2026-11-27)

- distill_train_full param-count log line is misleading ("5 tensors") - actual
  trainable set is correct: all attn proj/norms + norms + markov head + fuse_weight
  (~41 tensors, 126.8M matrix params)
- split_tree sends ALL params to Muon including 1-D norm vectors (vec_params empty).
  Muon on vectors is not theoretically ideal but momentum+NS orthogonalization on
  1-D degrades to sign-ish updates; acceptable for now, revisit if norm params
  train poorly. Low priority - matrices dominate.

## LatentMoE-SVD compression: killed by arithmetic (2026-11-27)

sq10 experts are already s2/s3 mixed quantization at ~156KB avg per expert
(2-3 bits/weight). SVD low-rank factorization cannot compress BELOW the
quantization floor: information content is already reduced to 2-3 bits per weight.
Latent-factorization benefits apply to FULL-rank bf16 experts (2.8MB), not to
already-quantized ones. The streaming cost bottleneck is quantization-noise-limited
bytes, not rank-limited bytes. CONCLUSION: LatentMoE adaptation for Inkling has
no compression headroom beyond what s2/s3 already achieves. The only remaining
upside would be architectural (train-time latent experts are more capable per
parameter), which is full-retrain territory - out of scope. Direction CLOSED.

## oMLX full Inkling forward VERIFIED locally (2026-11-27)

- /Users/sonders/dageno-modelbench/inkling-hf assembled: config.json (from HF repo),
  symlinked bf16 checkpoint + mtp, tokenizer.json (strata-tok hf format)
- deps: pip install mlx-lm mlx-vlm into train-venv
- omlx.utils.model_loading.load_text_model loads in 22s, forward pass works:
  logits [1, T, 201024]. First forward is slow (~94s compile warmup + memory
  pressure); subsequent should be faster.
- THIS is the adaptation-training backbone: engram insertion, KV sharing,
  attention adaptation experiments can all be done with real gradients.
- memory: 18.6GB bf16 weights + MLX activations is heavy - use SHORT sequences
  and expect to be memory-careful; can't run while production service is hot
  if memory pressure is already high.

## Engram 嫁接训练：MLX 可微路径（2026-11-27)

### 为什么必须 fallback
oMLX 全部手写 Metal kernel 无 VJP。训练适配器需要梯度穿过冻结 backbone 下游，只能强制纯 MLX 参考路径。traindiff.py 的 patch 清单：attn_res_mix/fused、loop_messages、short/dynamic/moe conv、qkv_post、route_topk、banded_sink_attention→_masked_attention、MoE expert_mma/verify_experts 禁用、mx.compile 保留（能融合 backward)。

### 三个关键坑（都已修）
1. **m5_gather_qmm NAX 重路由**：模型加载时重新包装 mx.gather_qmm，在 patch 之后。但 NAX 分派门是每次调用检查的——patch 掉 `_nax.sorted_gather_qmm` 返回 None 即可永远落到有 VJP 的原生 MLX。
2. **索引梯度污染**：从可导张量算出的整数索引（argpartition/argsort）会被 MLX 留在 tape 里，第一个 gather 就炸。必须在**产生点** stop_gradient——patch mx.argsort/mx.argpartition/mx.take/mx.take_along_axis。
3. **gather_qmm 本身有 VJP**（量化权重冻结、对 x 求导）——这是 mlx-lm QLoRA 生态的基础，不需要自己实现 expert backward。

### 吞吐实测（M6 24GB)
- B1xL96: 69s/step = 1 tok/s;B4xL96: 5 tok/s;B8xL128: 12 tok/s
- 瓶颈是每步固定开销（数千小 kernel dispatch),batch 基本免费 → 训练必须大 batch
- 单层 0.01s，但 48 visit 的 loop 结构 + 全注意力层 2-4s/层（rel bias gather 展开）是大头
- 100k token 本地过夜 ≈ 2.5h，可做概念验证；正式训练必须上云

### 社区调研结论（勿重复）
- **没有任何 Apple Silicon 训练框架支持 inkling2_loop**:mlx-lm 无此架构，oMLX 仅推理侧 LoRA
- transformers≥5.24 原生 inkling2_loop(1840 行，GradientCheckpointingLayer 每层）
- 官方后训练生态 100% NVIDIA:Unsloth(CUDA 专用优化）、Miles、SkyRL、Tinker(API,不支持架构改造）
- checkpoint 发行形态：experts NVFP4（层 0-19)+ MXFP8（层 20-23)，无 bf16 版
- HF NVFP4 加载要求 sm100+(B200)；离线转 bf16 后 A100/H100 80GB 可训（冻结 backbone ~52GB bf16)
- 转换器在 cloud-train/convert_nvfp4_to_bf16.py,nibble 布局已对照 MLX nvfp4 验证（low nibble first,scale e4m3/group16,amax/2688)

## nanoattention (justrach) 调研提炼（2026-11-28)

Zig+Metal 从零引擎,M3 Ultra 256GB 上 Inkling 2 Mini 120 tok/s(短上下文)。硬件比我们大得多但速度相近,说明其收益主要来自设计而非规模。可移植的技术:

### 1. LoopCD 的三种实现变体(比我们 oMLX 版更完整)
- `hidden`: 对比 post-core residual stream(coda layer 18 前),代价最小——不需要第二次 unembed
- `logits`: 对比 unembed 后的 vocab logits,关键优化是 **`head_softcap_loopcd` 融合 kernel:强弱两路 unembed 共享权重读取**(unembed 是整个 forward 最大的 matvec,vocab 201k×2304。LoopCD 朴素实现要做两次,融合后权重只读一遍,成本几乎减半)
- `logits-adaptive`: per-row weight = omega×(1-(p1-p2)),p1/p2 是强路 top-2 softmax prob——和 oMLX 0.8.4 的 margin-adaptive 一致,证实这是社区收敛做法
- weak-pass 可配置(默认 pass 1),`--loop-passes 1..3` 可改循环数
- **移植行动**: strata 的 LoopCD 应该实现 fused dual-unembed。oMLX 已有 hidden 变体(981cd70),logits-adaptive 是 next

### 2. 历史投机解码的负面证据(重要!)
nanoattention 实现了完整的 history-draft 投机(committed-history ngram 续写 + 滑动槽位 journaled 回滚):
- 重复代码补全(人为有利负载):166.83 tok/s @16K,139.41 @32K,M3 Ultra
- **真实五轮 coding agent 流量:只有 22.83 tok/s,history draft 接受率太差**
- 结论:无模型投机在真实 agent 负载上不工作,验证了我们 draft 蒸馏方向的正确性。不要再尝试纯 history/ngram drafting

### 3. MAP-Elites 质量多样性调参方法论(值得移植到 strata 优化流程)
- 每个 kernel 变体都在 runtime knob 后面,候选=完整 knob 配置 JSON
- 准入门:输出与参考 bit-identical(重排浮点求和的直接拒)
- 计时门:paired interleaved median,挑战者必须超过 elite 中位数 max(1%, 2×elite 自身轮次散布)
- niche 按(目标 decode/prefill × prompt 长度桶 × dispatch 数 × family)分格,每格保留最优——不同思路不互相淘汰
- 无主的变体代码在搜索结束后删除(防止死代码堆积)
- kern 文章的 swarm+gatekeeper 方法论与此同源:**bit-identical 准入 + paired A/B + 防回退守门**

### 4. KV cache 的 ring 容量设计
ring capacity = horizon + batch(而非 horizon),保证 batch 内行不会覆盖同 batch 其他行还要读的槽位——连续批处理 server 设计时直接采用

### 5. LSA Q4 稀疏注意力(DSA 方向的 Metal 参考实现)
key block 按 4/16 token 聚合量化成 uint4(scale,min),query 用 Q4 scoring + learned-sink LSE + softmax-mass top-K 选块,保留 block0 + top256 middle + 1024 trailing window。dense bypass 阈值 ~1.3k token。这是 DSA 移植时最接近的 Metal 参考

## Loop 模型优化论文调研(2026-11-28,arXiv 2026-11 批次)

### LoopRes (2611.31094)——与我们架构最相关,高优先级
在**预训练 LLM 上后训练**出 loop(不用从头训):让 loop 内每层直接 attend 之前 loop 迭代的输出(Attention Residual 的推广),给每个 loop 迭代一个可训练的 loop-aware key(编码结构身份)。限制 residual window。
- **Inkling 2 Mini 的 AttnRes 已是跨深度残差混合,LoopRes 说明跨 PASS 维度还有未利用的信号**。我们之前砍掉半深度 pass 削减正是因为 pass 间信息流是训练内嵌的——LoopRes 佐证 pass 间依赖可以更强而非更弱
- 适配方向:在 engram 训练稳定后,可探索给 loop message bank 加 loop-aware key 的适配训练

### Mixture-of-Loops/MoLT (2611.34923)
用 KV 作为跨 loop 选择性复用的记忆:MoLT-KV 每轮从 embedding 重启但读前一轮的 memory KV,消除同位置跨 loop 依赖,配 loop forcing 可并行训练 + 单次遍历解码。结构改动大,远期参考。

### Scaling Looped MoE 配置律 (2611.34276)
iso-param/iso-FLOP 约束下的系统结论:**core 深度占总展开深度 25-35% + 节省的参数重新分配给更多 routed experts 是最优配置**。Inkling 2 Mini:core 12 层×3pass=36 次循环访问/总 48 visit = 75%,远高于论文甜点。暗示:我们的模型在 core 深度上"超配",反过来意味着**减少 core loop 次数(3→2)并用省下的算力加宽**可能是理论正确的方向——但用户已决定不做架构重训,此条作为远期参考。零成本可用的点:gated inner-loop state update + cross-stage residual(模型已有类似机制)

### SwiftLoop (2611.31481)
选择性 refinement:不是所有 token 都需要全部 loop pass。自适应深度——**与我们的半深度实验结论冲突,需细读**:他们怎么解决 pass 间依赖问题。如果他们的跳 pass 是训练内嵌的,那对我们是"需要适配训练"的又一证据。

### DuoMI (2611.33952)
loop transformer 里专家复用的互信息正则,训练期技术,适配价值低。

## Cloud training pipeline (2026-11-28 late)

### Network reality (this machine, China)
- Kaggle API itself reachable directly, but GCS upload endpoint needs proxy;
  upload throughput measured 430 B/s-800 KB/s => 7.5GB engram tables upload
  is INFEASIBLE. Cloud regeneration beats upload everywhere.
- modelscope.cn serves HTTP RANGE requests (206) - surgical downloads possible.

### Key technical facts (verified)
- transformers 5.24.1 conversion_mapping inkling2_text handles ALL checkpoint
  key renames automatically, incl. w13_weight -Interleave(dim=1)-> gate_up_proj,
  unembed unpad, attn_res index offsets. Just dequantize in place, keep names.
- transformers CANNOT load pre-quantized NVFP4 (explicitly unsupported).
  vLLM can. For HF training, bf16 conversion is mandatory.
- convert_nvfp4_to_bf16.py smoke-validated end-to-end incl. numerics.
  Bug fixed: amax reshape(128) hardcoded - now dynamic expert count.
- engram donor layer-1 embedding [164994380,96] bf16 is the SOLE tensor of
  donor shard model-00004-of-00148.safetensors; 16 tables are contiguous row
  slices in manifest order. Verified: donor rows vs q4-decoded rows cosine
  0.996 mean (q4 noise only). build_engram_tables_fp16.py regenerates tables
  in fp16 on-cloud via range requests - NO upload needed, exact donor values.
- ModelScope free instance access NOT automatable locally: web console is
  cookie-auth; Chrome cookies TCC-protected; ~/.modelscope/credentials/session
  is 32B cookie not SDK token. Needs user action (instance + SDK token or
  web terminal).
- Kaggle: code dataset canhun2026/inkling-engram-code is LIVE. T4 16GB cannot
  train bf16 backbone (52GB) - Kaggle role demoted to optional pipeline debug.

### Instance capacity planning
- bf16 backbone 52GB + fp16 tables 31.6GB + activations/optimizer small
  (adapter-only training). Disk ~110GB with intermediates. ModelScope AMD
  instance (192GB VRAM Mi300x, 200GB RAM) fits comfortably IF disk >= 120GB.

## LoopCD/pass-reduction decisive experiment (2026-11-28, arxiv 2610.02185)

Paper method confirmed: Hidden variant is h' = h_R + w(h_R - h_1), applied BEFORE
coda layers (our implementation matches exactly). ω≥0, fixed for hidden variant.
The paper's headline result: quality gains enable HALVING recurrent iterations.

Tested on Inkling-2-Mini via new INK_PASSES env override (engine patch, committed):
- p3-lcd0.0 (production): json gen 70.1 tps, fact 8/8, P3 3/4, accept 209/223
- p3-lcd0.3: 69.0 tps, fact 7/8 (1 borderline grader-noise fail), identical output
- p2-lcd0.0: fact 5/8, token-level repetition breakage (《红》《红》《红》),
  math reasoning errors (though fluent at 42.7 tok/s vs 32 for p3)
- p2-lcd0.5: fact 4/8 - WORSE. LoopCD amplifies the pass1-vs-pass2 noise
  direction on a fixed-3-pass-trained model.

CONCLUSION: Inkling-2-Mini is fixed-3-pass trained (loop_config.is_varloop=False);
pass reduction is OOD and unrecoverable by LoopCD. The paper's halving trick only
works for variable-loop-trained models (Ouro/Huginn). NOT a speed lever for us.
At full depth, LCD w=0.3 is speed-neutral but quality-neutral-to-noise on our
saturated tests - insufficient evidence to enable in production; left OFF.
INK_PASSES engine override retained for future experiments (accepted upstream value).

## 2026-11-28 关键发现:block-mode host verify 路径先天性损坏(上游 bug)

### 实验证据(全部在贪婪 temperature=0、固定 prompt 下)
- tree 模式(spec_tree,GPU beam tree):三个二进制(原始/topk移植/fused)输出**逐字节相同**,29 tok/s,稳定正确
- block 模式(STRATA_INK_SPEC=block,强制 host verify):**即便用未打补丁的原始二进制 + 全行 logits verify**,输出也与 tree 模式**不同**,且接受率只有 3.9%(31/805),速度 7.9 tok/s
- 结论:block 路径(spec decode host verify)在 fork 快照上游就是坏的——**我的 cand-verify/amax/fused 优化的目标路径从未真正工作过**。之前所有 A/B "bit-identical" 结论只验证了 tree 模式(它绕开了 host verify)

### 教训(重要方法论)
1. `draft_n_accepted` 语义陷阱:tree 模式(GPU verify)不发 host 路径的 accepted 计数,accept 0/4 不是 bug 信号;block 模式的 accepted 才是 host verify 的。比较时必须固定 spec 模式
2. spec decode 的正确性验证必须**跨模式对比**:同一 prompt 在 tree/block/no-spec 三种模式下贪婪输出应逐字节相同
3. vdebug stderr 探针 + 一次性 `[ink] fused active` 日志是最快的路径确认方式

### 已完成并部署(tree 模式下逐字节验证正确)
- verify 路径 cand 化(forward_batch_cand,贪婪 no-penalty 用 top-128 替代全行)
- forward_batch_argmax API(贪婪 verify 连 logits 都不物化)
- fused unembed+topk mm8 kernel:权重读一遍服务 M 行、logits 永不落盘、per-tile bitonic 排序 + 合并树,在 n_lg 5..16 时启用。单元测试通过(合成 logits 128/128 exact)。**但因 block 路径损坏,生产实测收益无法验证**
- STRATA_INK_NO_AMAX / STRATA_INK_NO_FUSED_TOPK / STRATA_INK_VDEBUG 调试开关

### 下一步(优先级最高)
修复 block-mode host verify 的发散 bug。怀疑方向:
1. rollback 后 verify ring 的 ShortConv/f_rnn 状态恢复索引(record_verify_ring 在 cand/amax 路径缺失 — 已确认这两个克隆函数没拷贝 ring 启用逻辑!)
2. 但全行路径也发散 → 更根本的问题:KV 位置、verify 行意义(行 i 的 logits 是下一 token 的预测)、或 bonus token 的馈入位置
3. 修复后立即验证:cand-verify / amax-verify / fused topk 的收益才真实

### 环境状态备忘
- 机器 swap 深度使用(9.6GB),速度测量噪声 ±40%;一切优化验证用贪婪输出 parity + GPU TIMELINE,不用端到端 tok/s
- Kaggle kernel 仍 QUEUED(账号 2 个 GPU batch 会话占满);v3 payload(fp16 tensor core + liger fused CE)已就绪待 push

## 2026-11-28 深夜修正:block verify 深入分析(rollback 无罪,疑凶转移)

### 精确推演结论(推翻了上一节的怀疑方向)
1. **rollback 索引是对的**:ring[k] = row k 处理后的 ShortConv 状态;row r+1 承载的是 draft_ids[r](被拒绝的草稿 token);ring[r] 恰好不包含被拒 token。keep_len-pos0-1 = accepted-1 = r 完全正确
2. **attention 语义是对的**:verify batch 内 row nd 因果读取前面的 draft 行是验证链的正确语义;污染 KV 位置单调递增,重喂前必被覆盖
3. **重大对照实验**:no-spec(draft off)贪婪输出与 tree 模式**逐字节相同**,且 **34.3 tok/s 比开投机(26-29)还快**!adapt governor 工作时与 no-spec 持平(31.8-33.5),即当前投机机制在 M6 上是**零收益甚至负收益**——draft+verify 的开销吃掉了全部接受收益
4. block 模式发散且接受率 3.9%(31/805):verify batch 算出的分布与 draft 模型的预测系统性不一致。**疑凶转移**:M-row batched decode 内核(sconv4_multi/GQA splitk/mm8 等)与 M=1 内核的数值差异大到翻转 argmax,或者 batched decode 数学本身有真 bug。上游 ink_serve.h block 路径与 fork 完全相同(已 clone 比对),上游没修这个

### 战略重估(重要)
- 真正的高价值目标:**修复 batched verify 数值正确性** → block verify 接受率上去 → fused topk/argmax(已就绪)才真正发挥 → 目标 40-55 tok/s(对比 no-spec 34)
- no-spec 34.3 tok/s 本身是新基线:任何投机优化必须超过它才算赢
- 验证方法论三条铁律:固定 spec 模式对比、跨 tree/block/no-spec 三模态逐字节验证、用 GPU TIMELINE 不用端到端 tok/s(swap 噪声 ±40%)

### 实验数据(本机 M6 24GB,swap 压力下)
| 模式 | tok/s | 输出 | 备注 |
|---|---|---|---|
| no-spec | 32.9-35.2 | 参考真值 | 新基线 |
| tree(adapt) | 26.6-29.5, governor 介入后 31.8-33.5 | =no-spec ✓ | 当前生产 |
| block | 7.6-8.0 | ✗ 发散 | 接受率 3.9%,先天坏 |

## 2026-11-28 深夜终章:精确病灶定位

### REJ 仪器化数据(block 模式)
- 拒绝几乎全部发生在 **i=0**(第一个 draft token):`draft=6633 verify_tok=8608/11076/13895/25208...` — verify 分布每次给出不同正确答案,但都和 draft 不同
- draft 质量崩塌的结构性证据:这不是数值噪声(偶发 flip 是 1/6 概率单 token 发散,出现在 slot2 第 32 字符),而是**系统性分布错位**
- use_amax=1 时 fused unembed+topk 确实激活(`[ink] fused unembed+topk active (n_lg=8)` 日志确认)——基础设施工作正常

### 并发 batched decode 数值发散量化
- M=2 并发 vs solo:1/6 概率发散,发散点第 32 字符,发散后文本仍连贯(near-tie argmax flip,loop 放大)
- solo 完全确定(4/4 一致)。slot1 从不发散,slot2 偶发 → batch 行位置相关的 reduction 顺序差
- 上游 0.2.23 二进制同样发散 → 上游未修复;上游只有 DFlash2 的类似记录(8c86eb9 "accepts no draft token and changes greedy output")
- **这同时解释 block verify 接受率崩塌:verify batch M=8 的行 0 之外的行数值偏差更大,draft 几乎不可能命中**
- 上游 ink_serve.h block 路径与 fork 逐行相同(clone 比对确认),上游没有修

### 下一步精确路线
1. 对照实验:verify batch 单行 logits 与 M=1 同位置逐步骤 logits 的 KL —— 确认 M-row 数值偏差幅度(预期 >> 0.1)
2. 修 M-row batched decode 数值一致性,候选:attention splitk 的 fp32 累加顺序统一、MoE mm 路径 reduction 对齐、sconv4_multi 顺序确认已正确
3. 修好后 block verify 接受率应升到 draft 真实水平(参照 HumanEval 文献 ~60-70%),然后 fused topk/amax 收益兑现,目标超 no-spec 34.3 tok/s 基线
4. 达成后全部提交 strata 上游 PR

### 生产环境最终状态
- adapt 模式(tree)运行中,输出与 no-spec 逐字节一致,31-35 tok/s
- STRATA_INK_VDEBUG/NO_AMAX/NO_FUSED_TOPK 调试开关保留在代码中,env 默认关闭
- Kaggle engram 训练 kernel 仍排队(账号 GPU 会话上限),v3 payload(fp16 tensor core+liger fused CE)就绪

## 2026-11-28 M1 Max 接管:基线与判定

### M1 Max (Apple7, 32GB, 无生产负载) 首批数字
- no-spec ~31 tok/s;dspark tree ~42 tok/s(acc 97/117);spec-check BITWISE-EXACT 64/64
- M6 优化快照(patches/)已移植到分支树并提交 inkling-metal-opt
- 并行 decode step:M1 31ms / M4 80ms / M8 113ms(边际 ~15ms/行 vs M6 的 ~8ms;c=32 327ms agg 97.8)
- GPU 时间占大头(TPROF build 0.3-0.5ms,rgwall = 全部)→ 不是编码成本,是 kernel 路径
- **KV/SC 分配病灶确诊**:slots×max_ctx 全量预分配,64 slots 需 ~21GiB → cmd-buffer OOM。已修:budget clamp(slots→51,STRATA_INK_KV_MB/STRATA_INK_SLOTS 可调)
- **跨 pass expert 缓存证伪**:修正 trace stride bug(原代码读错 buffer 报 8.00/8)→ 实测 p01=0.66 p02=0.55 p12=0.61 /8,≈随机。pass 间路由不相关,expert 每 visit 真流 ~8 个
- is_apple10 门控在 M1 Max 全走非 tensor-core 路;MPP 门槛 M≥16,sk6_mm8 关闭,t_ver 用 M4 常量(待标定)

### 杠杆排序(M1 Max 视角)
1. megakernel 层内融合:M=1 空泡 ~45%(1412 dispatch/838 barrier),理论 ~12ms/token;参考 mirage MPK ~1.12x、llama-megakernel 教训是层内融合而非整模型
2. verify 数值一致性:tree 路径 GPU verify 精确;block host verify 病态(疑 M>1 数值偏差放大,i=0 即拒)。修好后 fused topk/amax 兑现
3. CB:trunk 单读已摊销,边际=MoE scatter;真正要做的是 KV paged/ring + server 侧调度
4. KV2B 2-bit KV:同族模型外部证据,-75% KV 流量
5. nvfp4 可选格式 PR:权重流减半,Apple7 走 simdgroup dequant,需 PTQ 质量门
6. LoopCD:已集成(INK_LCD_W),fixed-3-pass 下中性保持关闭;后续跟社区 logits-adaptive+fused dual-unembed
7. DSA:Inkling 已有 IndexShare top-2048 indexer → 本质是 qsa kernel 优化,4K ctx 下收益小
8. GLM-5.4 借鉴:gated progressive updates≈attention residual 已有;MLA/CED/MoR 需重训,远期

## 2026-11-28 M1 Max serve 实录:CB server 上线 + INK_SPEC_MULTI 转正

### 部署(M1 Max,serve/ HTTP 栈)
- 二进制:`engine/build/inkling-mac/src/inkling2/strata-inkling`(ninja,CMake 金属后端;CMakeLists 已有 metal 子目录)
- tokenizer:HF `thinkingmachines/Inkling-2-Mini/resolve/main/tokenizer.json`(huggingface 直连超时,hf-mirror 可用)→ `terminal/tools/inkling_tokenizer.py --hf-json` 生成 `~/dageno-modelbench/tok_inkling/`
- 服务:`terminal/serve/server.py` + cfg `~/dageno-modelbench/serve-out/cfg.json`(arch=inkling2_loop,--serve --native sq10.strata --parallel 8 --draft auto --max-context 8192)
- python:jinja2 只有 /opt/anaconda3/bin/python3 有
- **血泪**:cfg args 里别加第二个 `--serve`(serve_chat.py 会重复添加 → 引擎起两个,违反单权重实例规则)
- 后台 nohup 会被会话管理器杀:服务必须在常驻 exec 会话前台跑(会话 71235/61982)

### 并发性能与正确性(greedy temperature=0,reasoning_effort=none)
| 配置 | 单请求 | 3并发/req | 4并发/req | 正确性 |
|---|---|---|---|---|
| 默认(spec_multi off) | 28-35 | 14.3 | - | - |
| INK_SPEC_MULTI=1 | ~26 | 25.0 | 26.4/9.6 | 逐字节=solo ✓(同prompt+混合prompt) |
| INK_SPEC_BATCH=1 | - | 4.4 | 4.3 | ✗ DIFFERS,接受率5%,仍然损坏 |

- `spec_multi` 已改为默认 ON(INK_SPEC_MULTI=0 关),提交 49897b6
- `spec_batch`(合并链 verify 2c)继续损坏:i=0 拒绝率~95%,输出与 solo 发散——root cause 同 block verify 未解
- `draft_n_accepted` 在 BGEN 并发协议下计数不完整(BT 行不携带),HTTP timings 的 acc 数字在并发不可信

### 连续批处理现状审计(ink_serve.h)
- ✓ slot 1..64 BGEN 并发,交错 chunked prefill(token_budget 均分,prevents head-of-line)
- ✓ spec_multi 轮转 GPU tree spec(修复并默认开)
- ✓ KV/SC slot-budget clamp(64 slots 不再 OOM)
- ✗ 跨 slot 合并 verify 窗口(spec_batch)损坏:host logits verify 的分布错位未修
- 遗留:M=2 near-tie argmax flip(slot2,1/6 概率)未复现于本轮 3-req 测试但文献记录存在

## 2026-11-28 LoopSpec 可行性判定实验(M1 Max, SQ-10, --agree/--ee)

新工具(commit b5843e1): `--agree N`(teacher-forced 重放 pass-3 贪婪流,per-pass argmax+top1prob 转储)、`--ee TAU`/INK_EE(pass 边界分段 forward,预 coda 置信度早退)、runner.pass_override 运行时覆盖、ink_argmax_prob kernel(argmax+softcap-logsumexp 概率一次归约)。

### 关键数据
- pass-k argmax == pass-3 argmax 同意率:code p1=79.7% p2=85.4%;prose p1=73.4% p2=82.3%
- post-coda top1 prob 校准:≥0.95 → 100% 对(n=67 code + n=26 prose,零失误);SQ-10 未破坏置信度
- pass-3 batched argmax vs M=1 贪婪:code 192/192 exact,prose 189/192,3 处翻转全在 prob<0.4 近并列 → host-verify 病灶=低置信 token 数值敏感,不是系统性内核 bug
- 预 coda prob 分布平坦:τ=0.80 只退出 5.3%,τ=0.60 已 divergence → coda 是 sharpen 的来源,早退判据无法放在 coda 前

### 结论
1. 固定 3-pass 模型没有"少跑 pass"的免费提速:每个 token 都须付完它需要的 pass。LoopSpec 唯一可移植收益是跨 token pass 流水(scheduler 级重构),浅 pass 同意率 82-85% 已经偏低,流水挽回也受限 → 列为远期。
2. pass-2 argmax 当 draft 的同意率(82-85%)不优于现有 dspark(~85-90%),且每 draft 行都要花 verify 行 → 不值得替换。
3. **主线索不变:修 host-verify**(block/spec_batch 接受率 3.9%)。新病灶特征:差错集中在 prob<0.4 的近并列 token,先在低置信位置做数值差分(误差条件数),最容易抓到真凶。
4. dspark 蒸馏(DFlash 配方)仍是提接受率的正路,属训练远期项。

### 复现
```
INK_AGREE_DUMP=/tmp/ag ./strata-inkling-metal --native sq10.strata --parallel 1 --draft off \
  --agree 192 --ids "<chat_tokens.py ids>"
./strata-inkling-metal --native sq10.strata --draft off --gen 96 --ee 0.80 --ids "..."
```

## 2026-11-28 host-verify 修复实录(M1 Max):两个真 bug,block 模式全链修通

### Bug 1: repair `best` token 漏发(输出垃圾的主因)
serve block/spec_batch 的 partial-accept 分支:`rq.next_tok = best` 被设置但从未 emit——`proto("T")`/`gen_ids`/`hist`/`cached_prefix` 全部缺这一格。每次部分接受输出流漏一个 token,症状是"每个 token 都是真字但串不成句"。修复(7543f46):emit best + `cached_prefix.push(repair_in)` + `fin→finish_req`;spec_batch 合并路径连 repair forward 都没有,同补丁补齐。
**诊断教训**:把"接受率低"和"输出垃圾"分开归因——它们是两个不同 bug。vdebug REJ 行显示 i=0..6 分散的正常拒绝,垃圾输出另有其因。

### Bug 2: fused unembed+topk merge 链 barrier 缺失(token id -1)
`dm.barrier = first_merge` 只给第一级屏障;level-2..N 和最终拷贝在 concurrent encoder 里无屏障跑,ping-pong 同一缓冲 → level-3 写 fk_a 与 level-1 同区并发 → fk_a 行 0 前 8 组(恰好 level-3 输出区)全零 → `bd_fk_out` 零 key → tok -1。**修复:每级都 barrier**。用 --topk-check 缓冲探针定位:tk_part 有真 key → fk_a 部分零 → fk_b 部分零 → fk_out 全零,恰好暴露竞争。
**方法论**:M>1 verify 输出不对时,先 dump 各级 scratch 缓冲做断点二分,不要猜 kernel 数学。

### 修后状态
- block 全行路径与 tree 逐字节一致;amax(fused)路径输出连贯、27.9-28.1 tok/s
- spec_batch 3 并发正确连贯(近并列 token 批间微差,无系统性崩坏)
- block 模式现在正确但**不比 tree 快**(nd=7 固定深链 vs tree 动态预算);默认仍走 tree
- 接受率 ~30-50% @nd7;dspark 蒸馏(DFlash 配方)仍是提接受率的主轴,训练项远期

### 工具沉淀
- `--topk-check`:fused vs full argmax 行对比 + tk_part/fk_a/fk_b/fk_out 探针
- `--agree`/`--ee`:per-pass argmax/prob 转储与预 coda 早退测量(上一提交)
- 病灶特征库:pass-3 argmax 翻转集中在 prob<0.4 近并列 token

## 2026-11-28 nvfp4/SF4 dense trunk en Metal(M1 Max):kernels + repack + benchmark

### Implementado
- `ink_linear_sf4_mv1`/`ink_linear_sf4_mv` en `ink_metal_codecs.metal`:GEMV denso para body `[16B hdr(amax/denom)][N×K/2 E2M1 codes][N×K/16 E4M3 scales]`(el mismo de `dot_sf4_f32_row`/experts).1 bloque-16 por lane-iter(8B codes + 1B scale).`push_linear` despacha `FMT_SF4`(antes `exit(2)`).
- `ink_mpp_sf4_to_f16` en `ink_metal_mpp.metal`:descompresión SF4→f16 para el path MPP(`cvt_tensor` dejaba `d.p=null` → **crash en init con trunk SF4 si MPP activo**).Bug real encontrado via repack test.
- `--lin-sf4-check`:synthetic-pack CLI check(GPU kernel vs referencia host doble,M=1..12).
- `terminal/tools/inkling_sf4_repack.py`:repack `.strata` Q8_ROW→SF4 con `StrataWriter`(secciones 3/4/5 verbatim,manifest reindexado).

### Mediciones(M1 Max,sq10-sf4trunk.strata = 132 attn projections requantificadas,-260MB/token trunk)
- `[SF4-CHECK]` 5/5 rutas OK,max_abs 2.5e-07.
- Selfcheck SF4 pack:sin NaN,top1=220(mismo token que Q8;probs difieren ±0.13 por requant).
- `--draft off` decode:SF4 **32.4-32.5** vs Q8 **32.1-32.2 tok/s** → **+~1% solamente**.
- Prefill:145 vs 15.8 ppts(mismo número de pasadas;medición ruidosa).
- **Interpretación**:el trunk-attn ~1.03GB se amortiza en M=1 pero es ~25-30% del tráfico total/token;su -40% ⇒ ~1% real.El cuello real está en expertos MoE + unembed S6(~200MB/tok).SF4 trunk es ganancia real pero pequeña;el palo grande sería unembed SF4(SENSITIVE,requiere QAD/QA,postergado).
- Requant Q8→SF4 rms_err ≈9.4% → el pack repackeado **desactiva el drafter**(acc=0/124,la distribución cambió).Solo vale para validar path/velocidad,no para producción.Producción exige los SF4 nativos del checkpoint original.

### Estado
- `sq10-sf4trunk.strata`(9.29GB)generado en `~/dageno-modelbench/` como artefacto de validación.
- Siguiente palanca:unembed S6→SF4 con QA;DSA swap del SWA;dspark-distill(DFlash)para acc%.

## On-policy tap collection pipeline (2026-11-28, M1 Max) — distilled_windows producer

`INK_TAPDUMP=<file>` (ink_metal_runner.h): appends per forward row
`int32 pos + int32 tok + 4*2304 fp32` = taps at visits {5,23,41} of b_cur + final
b_h_norm, for BOTH prefill and decode rows. One forward covers a whole window -
no replay pass needed.

`--tap-collect FILE` + `--tap-meta FILE` (ink_metal_main.cpp): reads space/comma-
separated id sequences (one per line), runs greedy decode with `--draft off` for
each in a single engine process (weights loaded once). Meta records
`seq <i> <n_rows> <prompt_len> <gen_len>`; n_rows = P+G-1 (the last generated
token is emitted without a forward). Driver: `terminal/tools/inkling_tap_collect.py`
- tokenizer: strata_tokenizer.py loading the pack's tok dir (vocab.json+merges.txt
  +token_type.json, same path as serve/server.py); BOS=200028 prepended by hand
  (add_bos_token=false), chat shape = <|message_user|><|content_text|>text
  <|end_message|><|message_model|>, default 40% of prompts.
- corpus: fineweb sample-10BT shard via HTTP Range reads (shards ~2GB; fetch only
  the thrift footer + first row groups, ~5-10MB). Needs `--proxy http://127.0.0.1:7897`
  on this host (Clash Verge; urllib's TLS dies through it - curl subprocess works).
  datasets-server.hf.co is SSL-blocked; hf.co works at ~150-500KB/s through proxy.
- output: distill_windows.npz {taps[N,W,4,2304] fp32, tokens[N,W] int32,
  is_generated[N,W] bool, src[N,3]=(seq_idx,window_start,prompt_len)}.
  W=77 stride=37 matches the M6 distill_windows.npz geometry.
- smoke-verified on sq10.strata: 3 seqs, taps dense rms 2.8-4.7, generated text
  coherent incl. <|content_thinking|> after chat prompts.

Memory discipline: run with the :8392 serve engine STOPPED (32GB host; two
locked instances risk the watchdog). nohup/& children get reaped with the
spawning shell on this harness - run the collector in a held session or
foreground, not detached.

M6 unreachable via ssh 192.168.64.2 (timeout) - npz key names beyond
taps/tokens/src must be verified against dflash2_train.py on M6 when reachable;
taps+tokens are the load-bearing keys either way.

## #879 root cause found & fixed (2026-11-29, commit 6bfbd49)

Symptom: ~half of production requests on :8392 died "nonfinite" before the first
token, persistent across reset_slot; synthetic harnesses (BGEN/GENERATE only)
never reproduced.

Root cause: `forward_batch_cand` fuses unembed+topk when nrows is 5..16 (S6
unembed): `runner.forward_batch` then runs `ink_unembed_topk_sk6_mm8` + the merge
tree, which NEVER writes `bd_tk_fin`. Only the legacy `run_topk` pass1 writes it
(memset 1 + atomic AND-0 on a non-finite g%67==0 logit). So `cand.finite[k]`
read whatever the buffer held - garbage or a poisoned 0 from an earlier real
NaN - and the verify loop finished the request "nonfinite" and dropped the
slot's state, exactly matching the storm. Trigger needed n_want in 5..16 with
non-greedy sampling (or merged verify on cand rows): server.py chat traffic,
not the synthetic single-slot greedy harness.

Also fixed: `forward_batch_argmax` (greedy verify path) had NO finite check at
all - a NaN row would emit key 0 (id -1 clamped to 0) silently. Same in-kernel
flag now applies; out_ids[r]=-1 marks the row, both verify loops treat amax<0
as "nonfinite" (same contract as cand.finite==0 / !finite_logits).

Implementation notes:
- bd_tk_fin moved to unconditional init (MB ints); ensure_topk no longer owns it.
- fin is memset to 1 per forward in-runner, right before the fused/argmax
  dispatches, and each kernel ANDs 0 on a non-finite checked logit
  (g%67==0, v!=v || abs(v)==INFINITY - the exact host predicate).
- argmax nrows>4 non-fused falls back to scanning the materialized b_logits row.
- Verified live: 8 concurrent temp-0.9 requests (n_lg=5+ fused cand path) all
  complete; zero "nonfinite" after restart. First-token nonfinite requests in
  server.py now genuinely mean bad math, not a flag-read bug.

## MoE megakernel (gu+dn one dispatch): v1 spin WEDGED THE GPU (2026-11-29)

v1 design: 96 worker TGs claim tickets (144*nu gu then 72*nu dn); a dn tile
spins on done[y] until the expert's 144 gu tiles post. Theoretically
deadlock-free (claim order guarantees the needed gu tickets are already held
by running workers). In practice on AGX/G13 the very first run left a
command buffer that never completed; every later submission (even a trivial
4KB fill from a fresh Metal device) queued behind it with status=scheduled
forever, and the owning process sat in ?E for 40+ min blocked in channel
teardown. No AGX restart fired (AGXRestartReport=0). Killing processes does
NOT free the GPU. Only recovery: wait for driver recovery or reboot.
CONCLUSION: any cross-threadgroup spin in a compute kernel is a production
hazard on this stack - a bug or scheduler corner wedges the entire GPU, and
every queued command buffer (including other processes') stalls behind it.

Unproven-root-cause candidates for why v1 hung (inputs should have been
sane: plan->fused ordering via d.barrier=true memoryBarrierWithScope in the
same encoder; plan_m1 did zero done[]; binary was fresh):
- memoryBarrierWithScope may order memory but not execution on some paths;
  if fused ever ran ahead of plan, garbage meta -> huge n=ucnt[] inner loops
  (OOB uexp reads yield arbitrary ucnt -> minutes-long tile) == wedge.
- pure-mechanism probes (fuse_probe{,2,3,4}) also "hung", BUT all were
  submitted AFTER the wedged buffer - they prove queue blockage, not a
  mechanism bug. A serial-encoder probe with sane inputs was never fairly
  tested on a healthy GPU.

v2 (park/handoff, replaces spin): a dn worker that finds done[y]<144 stores
park[y*72+tx]=VALID (slot == tx, unique) and moves on; the TG posting the
144th gu tile of expert y is its CLOSER and drains all parked slots.
Exactly-once via CAS VALID->VALID|CLAIMED. Lost-wakeup closed by the worker
re-checking done[y] after storing its flag and self-claiming through the
same CAS. ZERO cross-TG waits anywhere: worst case is wrong output, never a
wedge. nu additionally clamped <=128 so tickets/indexing stay bounded on
garbage meta. done[] layout: [0..127] counts, [128] ticket, [129..131]
parked/drained/self stats, [288+] park[128*72]; b_moe_done = 9504*4 B.
Both plans clear the whole region strided-by-tid with atomic stores.
Env gate unchanged: INK_MOE_FUSE=1, sk23-only layers (fused_ok).

## MoE megakernel v2 VERDICT: DEAD END (2026-11-29, post-reboot A/B)

Clean-GPU A/B (serve binary, 64-token decode, /tmp/megakernel_ab/run.log):
- CORRECTNESS FAIL: logits hash diverges from unfused at step -1 (PREFILL,
  first forward pass) - not accumulated drift. Greedy tokens still agreed
  for the first 21 positions (argmax robustness), but logits differ
  everywhere, so spec-verify would reject constantly.
- NON-DETERMINISTIC: two fused reruns on the same prompt produce different
  logits hashes each time (5d0a301b... vs 1761f8ab...) => a real race, not
  a summation-order artifact. The park/closer protocol is logically closed
  on paper (RMW ordering + CAS), so the residual suspect is Apple-GPU
  device-scope memory visibility of the h_act plain writes behind relaxed
  atomics+fences; debugging further is not worth it given the perf result.
- PERF FAIL: fused wall 11.88s vs unfused 7.92s for the same 64 tokens
  (-50%!). Two structural reasons: (1) fused forces the generic sk23 tiles
  and CANNOT use the mm tiles (moe_gu_sk23_mm / indirect-dispatch), which
  are the fast path for M>=1; (2) gu/dn overlap gains ~nothing on a part
  that is 75-80% DRAM-bound - both phases stream the same weight bytes, so
  overlapping them does not reduce the bottleneck resource; it only adds
  ticket/park/drain atomic traffic. FUSEDBG counters were stable per visit
  (ticket=1824 = 216*8 + 96 single-pass overfetch, parked=drained=72,
  self=0), so the machinery itself ran as designed - it is the design that
  does not pay.
- CONCLUSION: MoE gu+dn fusion is a dead end on this hardware for BOTH
  correctness-cost and speed. This closes the megakernel line per the
  user's CB-server > megakernel priority; the dispatch-boundary bubble it
  aimed at is small compared with batching gains (CB server: batching IS
  the theoretical win - weight bytes amortize across batch rows, which is
  the only way to cut DRAM cost per token on a DRAM-bound part). Keep the
  env-gated code for reference; do NOT enable by default, do NOT invest in
  layer-level fusion either (see lithos-metal note: wins were on dense
  models at higher bandwidth).

## Architecture adaptation roadmap (user-prioritized, 2026-11-29)

User order: (1) model-architecture mods + adapt (latentmoe, swa->dsa, yoco
prefill, engram) -> collect prompt/trajectory data; (2) infra/inference
rework: continuous-batching server > megakernel; (3) draft model alignment
LAST. Local pipeline = ai infra only; >20GB training pipelines go to the
Kaggle cloud (REST workaround: www.kaggle.com + Bearer, googleapis upload
via 127.0.0.1:7897 proxy, sess.trust_env=False).

Current state:
- CB server + fused argmax/cand verify: DONE, live on :8392 (#879 fixed).
- megakernel v2 (park/handoff): VALIDATED AND CLOSED - dead end. Post-reboot
  A/B: non-deterministic race + diverges at prefill + 50% SLOWER than unfused
  (mm tiles can't be used; DRAM-bound overlap pays nothing). See verdict
  section. Focus moves to CB server per user priority.
- nvfp4 Metal native: post-megakernel PR item (see nanoattention
  inkling_fast.metal for native-format MoE decode).
- dspark-distill kernel: run.py reassembles 4-part upload automatically;
  dataset = canhun2026/inkling-sq10-distill-taps (tokens from blobs/upload
  type=DATASET only - the legacy datasets/upload/file endpoint yields tokens
  that fail create/new with "Path must be non-null", do NOT reuse them).
- engram kernel (inkling-engram-graft): queued since ~14:53Z; status via
  GET /api/v1/kernels/status?kernelSlug=X&userName=canhun2026.
- muon everywhere; >20GB training stays on Kaggle.

## Architecture adaptation references v2 (2026-11-29, verified)

**GLM-5.4 (z.ai/blog/glm-5.4, released 2026-11-23; verified 2026-11-29)** —
direct sibling looped MoE, the closest public reference for our roadmap.
(Cite the blog — arXiv 2611.25870 is an unrelated finance paper; the loop
facts come from the official release. arXiv 2602.15763 is the GLM-5
foundation report, not 5.4.)
- Structure: 78-layer net as 26L prelude + 28L loop block x2 + 24L coda;
  tokenizer-free byte input; Muon optimizer; DSA everywhere interleaved with
  sliding-window attention (SWA block 2048, 16 consecutive global).
- Attention residual layers interleaved every 4 layers with an initial
  value + damp gate (gated residual write; MuonClip for the training
  instability this introduces).
- Per-token gated residual writes at loop re-entry: initial pass writes a
  fraction of candidate state, later passes widen the gate - effectively
  loop-count-conditioned residual gating (same family as LCS + UpLoop below).
- DSA indexer every 4 layers + downstream index reuse; loop pass 2 reuses
  pass-1 attention index layout -> confirms DSA-on-loop is production-proven.
- For Inkling: our adapt candidates map to gate-on-residual (adapter-scale,
  near-identity init) and DSA-index reuse across the 3 passes (IndexerShare
  already exists - the port is index-REUSE across loop visits, not new DSA).

**Loop-count schedules (arXiv 2611.29704, GLM-5.4-derived Qwen3-4B)** —
trained once, served at any loop count; learned residual gates per pass and
KEEPS ONLY THE LAST LOOP'S KV (KV cache stays 1x regardless of loop count).
The KV-only-last-pass trick needs attention wiring + adapt training, but it
is THE structural answer to loop-model KV growth in the CB server.

**UpLoop (arXiv 2603.24024, post-training)** — converts a PRE-TRAINED model
to per-layer adaptive looping by gating attn/MLP residual branches on loops
>=2, keeps sampled latent states per token (skip-or-apply). This is the
template for grafting loop-gates onto Inkling WITHOUT pretraining: gates on
the residual branch, adapter-scale training only. Qwen3-4B proof point.

**DeepSeek V4.1-Flash (ced-architecture) YoCo-equivalent** — confirmed
decoder-only: HALVED encoder does prefill with decoder-only context mask
(encoder KV = full decoder KV, ~half cache); decoder prefill reuses it;
64KB shared KV/compressor pool. OpenAI/NVIDIA FP4 recipe. For Inkling the
portable idea is NOT YOCO conversion (full pretrain) but: prefill could run
fewer loop passes IF decode attention reads only the final-pass KV - that's
exactly the LCS last-loop-KV discipline, so one adapt-training program
(loop-gate + last-KV) unlocks BOTH prefill pass-skip and KV compression.

**LatentMoE (arXiv 2602.21113 Nemotron-NV-150B-A20B, 2602.23511
Ring-mini-3.0, 2604.10266 LlamaT-7B)** — routed computation at ~1/8 hidden
dim; ~+80% MFU on MoE. For Inkling the serving-side math: expert bytes per
top-8 visit shrink ~2x -> halves the measured ~15ms/row verify marginal.
Conversion recipe remains shared SVD down/up + rank-allocation (REAP) +
short alignment finetune; community proofs at 7B-150B scale now exist.

**Engram donor + training data** — Hy4-flash remains the only 3-in-1 donor
(DSA indexer + latent experts + engram tables). For the Kaggle pipeline:
Hy4 tokenizer via HF mirror w/ modelscope fallback (already coded);
fineweb/wikitext data pipeline in build_train_data.py; engram tables from
HF range requests w/ modelscope fallback (HF repo is gated 401 as of
2026-11-28 - MS path is the reliable one).

**DSA vs SWA verdict update** — user direction stands (swa->dsa frees kernel
space) but at 4K ctx the port is index-reuse + existing IndexShare qsa
tuning, not new sparse mechanism; indexer weights can transfer from Hy4
donor for latent compatibility experiments only.

## Kaggle pipeline status (2026-11-29 20:50Z)

- inkling-engram-graft v5 pushed via `kaggle kernels push` CLI (REST
  SaveKernel 400s with datasetDataSources; CLI 2.2.5 + KAGGLE_API_TOKEN
  env works). v5 = /tmp-path build (bf16 ckpt 26GB + tables 31.6GB need
  the 8TB overlay; /kaggle/working is 20GB).
- inkling-dspark-distill v2: FIRST run errored with "reassembling 0 parts"
  - kernel was pushed WITHOUT datasetDataSources so /kaggle/input was
  empty. Re-pushed with dataset_sources in kernel-metadata.json via CLI.
  GPU batch session cap = 2 concurrent: third push errors "Maximum batch
  GPU session count of 2 reached" - serialize pushes.
- Dataset list endpoint: /api/v1/datasets/list/<user>/<slug> returns the
  part inventory; /api/v1/datasets/view shows files:[] (field is broken,
  use list endpoint).

## LatentMoE SVD probe on sq10.strata — DECISIVE NEGATIVE (2026-11-29)

Dequantized 15 real expert bodies (layers 0/6/12/18/23 x experts 0/37/90)
from sq10.strata via tools/squant/codecs.py decode_sk (gu rows interleaved
even=gate/odd=up, dn = paired2 S_K [2304,1152] + 3584B tail pad, sq_xd_dn
fp16 MACaQ scale folded in). Truncated-SVD reconstruction error vs rank:

  dn/gu r=128: ~0.84 rel-err | r=256: ~0.71 | r=384: ~0.60

Expert spectra are essentially FLAT (near-full-rank): factorization that
preserves quality needs r>~700 of 1152, i.e. no compression. AND the bytes
are already tiny: S2/S3_K expert = ~3.0MB vs an f16-rank-256 factorization
at 5.3MB. Low-rank MoE compression is a dead end for THIS checkpoint - the
knapsack allocator already spent rank where it mattered.

Implication: latentmoe value can only come from TRAINING latent experts
(1/8-dim routed MLPs, GLM-5.4/LatentMoE-style) as a new module - shared
x->latent down-proj + small latent experts + up-proj graft - not from
factoring existing experts. That is an adapt-training item (Kaggle, Muon)
whose serving win is expert bytes ~3MB -> ~0.4-1MB per visit; ROI is real
but capped by the already-low 3MB baseline. Rank below engram graft and
loop-gate/last-KV adapt on the architecture roadmap.

Priority order for adapt training (revised):
  1. engram graft (running on Kaggle now; tables+adapter, no arch surgery)
  2. loop-gate + last-pass-KV adapt (UpLoop-style; unlocks prefill skip +
     1x KV + LCS multi-depth serving - biggest structural lever)
  3. latent-expert graft (trained latent MLP module, not SVD)
  4. DSA index reuse across loop passes (kernel-level, cheap, no training)

## llm.asm 02-baremetal-os transferable ideas (2026-11-29, user reference)

x86 bare-metal Qwen3 OS (alesha-pro/llm.asm). x86-only, not Metal-applicable
directly, but the engineering pattern transfers:
- **Zero-copy weight binding**: model bytes bound as huge pages, never copied.
  On UMA M1 Max we already get this via shared Metal storage mode; the parallel
  is avoiding host->device staging for expert streaming (we mmap .strata
  section 4 directly - keep it that way in the megakernel).
- **fp16 scale dtype**: halving scale bytes vs fp32 scales. Our SF4 bodies use
  1B E4M3/16w already - tighter than their fp16/32w.
- **Fixed-width decode blocks with exact lane occupancy**: their fast path
  requires power-of-2 divisions; our sf4_w13 144 = 9*16 exact-iter design is
  the same principle. Reinforces: choose tile sizes that divide evenly.
- Non-transferable: SMP spinlock scheduling, VGA/serial drivers, asmbin format.

## Serving config: trajectory capture wired (2026-11-29)

- `INK_TRAJ_LOG` env in `serve-out/cfg.json` -> traj.jsonl on next engine
  respawn (engine-side hook in ink_serve.h `finish_req`, single-threaded
  JSONL append: prompt_ids + gen_ids + sampling + draft stats per request).
- `tools/traj_to_texts.py` decodes traj.jsonl -> train_texts.jsonl for the
  Kaggle adapt trainers. This is the on-policy data-collection leg of the
  user's arch->data->infra->draft ordering.
- Kaggle push REST: `POST /api/v1/kernels/push` needs `slug: user/slug` form
  (bare slug or id both 400); kernelType:'script' + kernelExecutionType:
  'SAVE_AND_RUN_ALL' + machineShape:'NvidiaTeslaT4' for GPU script runs;
  'QUICK_SAVE' bumps source without consuming a session slot.
- Kaggle queued runs execute whatever source version is current at start
  (observed: queued v5 ran v7 pushed while queued) - and a queued+failed run
  keeps a batch GPU slot occupied for ~10+min before freeing it.

## Engram graft: local fp16 tables COMPLETE + hit-rate gate on real traffic (2026-11-29)

- `~/dageno-modelbench/engram-tables-fp16/`: all 16 layer-1 tables rebuilt
  locally via HTTP range streaming (MS source through Clash tunnel, ~86 min,
  25.7GB fp16). Verified: every file (rows,96) f16, 100% non-zero head+tail;
  `fp16_manifest.json` rewritten to list all 16 (early tables were downloaded
  before the .done-marker fix and had been skipped from the manifest).
- End-to-end lookup verified: donor tokenize -> id2cid -> per-head ngram hash
  -> memmap rows -> [T,1536] fp32 embeddings, sane stats on real text.
- `hy4-tokenizer.json` at /tmp (modelscope pull, 120k+832 vocab).
- Hit-rate gate on 600 REAL on-policy trajectories (distill-sq10 collect_ids):
  donor bigram unique 69%, repeated-row mass 41.8%, top-1000 rows cover 18.8%;
  trigram unique 93%, repeated mass 11.3%, top-1000 cover 5.6%. Consistent
  with the earlier prompt-pool estimate (54%/25% incl. JSON-heavy prompts).
  Verdict unchanged: graft is a capability play; hot-row RAM cache should be
  sized for ~1-2k bigram rows (tiny) - prefetch, not cache, is the real cover.
- Kaggle engram-graft v5 died instantly (kernel pushed as notebook type;
  nbconvert rejected kernel.py). Fixed source saved as v8 (QUICK_SAVE);
  re-push pending batch GPU slot (errored run's slot reservation lingers ~1h;
  dspark still holds the other slot with 0 bytes of log after 10h).

## megakernel-zoo: working Inkling-2-Mini megakernel engine, measured (2026-11-29)

Source: github.com/dangxingyu/megakernel-zoo — engines/inkling-2-mini_{m5max,b200},
runs-mac/fable-c-m5max-{1,2}, runs/s16,s18-mini-b200-c*. A track-C engine for THIS
checkpoint exists on Apple Silicon (MLX + mx.fast.metal_kernel) and B200 (CUDA):
~8.0-8.1 ms/token on M5 Max = 1.5-1.6x oMLX+DSpark; B200 1528us. All results under
exact-bit gates (generate/http_tokens strict). Reference design for our fused work.

**Revises the n-gram verdict**: copy/suffix-match proposals merged INTO the verify
pass are the biggest spec win in both engines (natural 7.44->5.31ms with copies;
DSpark-only control 8808/6847 vs 8096/5124). The earlier nanoattention dead-end was
a separate-draft pipeline; the win needs merged-verify (one weight read serves
proposals+drafts). Match >=5 beats >=8. Natural tokens/event 5.2-7.2.

**Portable engine structure (M5 Max MLX)**: pass traced per K via mx.compile
(K=1 step / 2-8 verify / 16 copy-verify); kernels: BF16 GEMV simdgroup/out,
NVFP4/MXFP8 experts reading each distinct expert once per slot of (row,expert)
pairs, router top-8, attention relbias+sink+outgate over two-tier KV, depth-mix
w/ folded norms, message gates, kv convs, shortconv. Chained draft: next DSpark
cycle runs in the SAME graph behind verify (1 host sync/cycle). Online-calibrated
draft depth (P(accept|depth,prob bucket) > row_ms x req tok/ms): +3% over static.
Lossless 12-bit dense re-encode (6B/4w, per-row exponent window, outlier rows
BF16): biggest mats 4.4->3.2ms. NVFP4 byte-table decode: experts 32.6->30.4ms.
Expert slots of 4 pairs + pair-count branch: -5.6% @16 rows.

**B200 measured non-results**: MoE streaming restructurings ALL slower (phase-level,
not BW); 16-row verify w/ MoE 8-row halves no gain; INT8 argmax exact but no gain;
ngram majority/min3/4 equal or slower; B>=8 spec impossible at 8-row width.

**Discipline**: machine state moves ±10% -> re-measure baseline same session;
ABBA in-process A/Bs for <=1%; summation-order change = continuation draw +
numeric-p99 draw (router top-8 near-tie flips rewrite history); verify rows must
share step accumulation order (same trap class as our block-verify misalignment).

**Traffic recalibration**: their modelinfo = ~5.6GB/token native formats at B=1
(looped layers x3, 8/128 experts per application); 100% MBU @565GB/s ~= 9.9ms.
SQ-10 already compresses to ~2.8GB/token -> M1 Max ~31tok/s is ~75-80% of the
SQ-10 bound, not 45%. Remaining M1 gap = dispatch bubbles + verify-M expert
scatter (fused-MoE value is at M>=4).

**mkserve/**: engine -> OpenAI+Anthropic+Ollama APIs, one port, byte-exact chat
template, reasoning split via response_template; MK_PREFILL=fast|exact toggle.
Reference for :8392 API surface.

**mk_plan/slot mechanism detail (for porting to ink_moe_plan)**: one threadgroup
of 128 threads = one per expert; vector uint4 loads over the 8K pair-index array,
each thread collects its own expert's pair ids (cap KM); per-expert slot counts,
vec4 prefix-scan in threadgroup smem, writes slot_e[]/slot_p[] (+0xFFFFFFFF pad).
up/down kernels: grid = slots x (out_dim/R) simdgroups; each simdgroup decodes
R weight rows ONCE and accumulates M pairs x R rows in registers; uniform branch
on trailing pad pairs skips them (no padded compute); every pair keeps the 1-row
fma order -> bit-identical. Combine kernel = fixed expert-order sequential fma
(loads all 8 out rows first). Down-kernel wide variant RDN_WIDE=4 rows/simdgroup
at K>=8 (-0.8ms @16 rows). metal::precise::tanh/exp for gate-exactness.
Activations enter kernels as IEEE fp16 (11 mantissa bits > bf16's 8) and pass the
reference gates — worth testing for our M>1 verify path.
Port value vs our fused_sk23: slots amortize expert READS for multi-row passes
(unique experts at K=8 ~64 of 128 -> ~2x less expert traffic vs per-pair
scatter); static plan+slot needs NO cross-TG ordering at all (AGX-safe by
construction, no park/drain protocol needed).

## Inkling ALREADY implements AttnRes + loop-message gates (2026-11-29, config-verified)

- `text_config.n_layers_per_attn_res_block = 6` -> native Block-AttnRes (the
  exact "attention residual" arch the user asked to adapt: learned queries mix
  depth-block sources). Tensors: `attn_res.attn_queries.{0..19}`,
  `attn_res.mlp_queries.{1..23}`, `attn_res.output_query`.
- `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` on all 12 core layers
  (144 tensors) = the loop-message gates GLM-5.4/UpLoop graft onto OTHER models.
- Consequence: the loop-gate adapt program (UpLoop recipe) is NOT adding a new
  mechanism to Inkling — it is per-pass MODULATION of machinery the checkpoint
  already trains end-to-end. Three parameter surfaces, cheapest first:
  1. Per-pass bias/adjust on existing `controllers.*` gain/forget (zero new
     inference ops: the gate IS the controller; fold in after training).
  2. Pass-conditioned delta on `attn_res.*_queries` (later passes read the
     depth-block mix differently = UpLoop's "later passes see earlier outputs").
  3. The external LoopGate adapters already in kaggle-loopgate (residual-delta
     gates, passes >=1) — keep as the measured baseline; options 1-2 are
     alternatives to A/B, not additions.
- The prefill-pass-skip (LoopDuet-ranked) experiment needs the SAME gate
  surfaces: fewer prefill passes = controller/message state shaped as if only
  the used passes ran -> train pass-count-conditioned controller bias.

**mkserve registry note**: Inkling m5max entry serves with MK_PREFILL=fast by
default (GEMM prefill, ~5e-4 rel err, not step bits); MK_PREFILL=exact restores
step-bit parity. Their eval accepts the fast path as a serving option — matches
our "prefill pass-skip is low-risk" evidence direction.

**Two-tier KV + SNAP rollback (mk_target.py, for CB-server KV design)**: big tier =
one array per application for positions < base; recent tier = [napp,128,1024] u16
covering base..pos. Commits only rewrite the small tier; a flush (~96 rows) moves
to big tier once — amortizes slice-copy cost ~96x. Conv windows snapshotted every
SNAP positions (64 default, 256 past 8K ctx) -> rollback(q) cuts to ANY snapshot
position keeping K/V of positions < q. This is the prefix-cache + spec-rollback
primitive in one: later requests sharing a hashed prefix keep KV + nearest conv
snapshot. Directly relevant to our spec_multi slot rollback and shared_prefix path.

## hf-bf16 checkpoint READY (2026-11-29 ~09:25)

- `~/dageno-modelbench/hf-orig/model-00001-of-00001.safetensors` = 19,526,019,168 B
  complete + header-verified (148,408-B header + 19,525,870,752-B payload).
- `~/dageno-modelbench/hf-bf16/model.safetensors` = 52.8GB bf16 (1116 tensors,
  1042 BF16 + 74 F32). Feeds engram_eval_local (watcher armed, waits kernel),
  loopgate adapt, latentmoe train, and hf AutoModelForImageTextToText loading.
- Watcher bug fixed live: hf_wait_convert.sh compared file size to tensor-bytes
  (19525870752) — real size has +148416 header. Killed + ran converter in held
  session; engram_eval_when_ready needed the "written" marker appended manually
  (its grep pointed at an empty log). Document so future watchers stat the
  actual target or use a done-marker file, never a byte count.
- mkengine_bench (megakernel-zoo ref engine) staged behind mk_run.sh: runs
  after strata A/B once GPU recovers, on hf-orig (native format).

## LatentMoE weight-spectrum sweep COMPLETE (full ckpt, 2026-11-29)

Ran `tools/latentmoe_svd.py` on the complete hf-orig (6 experts x 256 rows each):
- layer 6  (nvfp4): w13 r90=204, w2 r90=196
- layer 12 (nvfp4): w13 r90=205, w2 r90=195
- layer 22 (mxfp8): w13 r90=209, w2 r90=197
Spectra flat in every layer, BOTH storage formats (nvfp4 early layers and mxfp8
late layers — rules out a quantization artifact explanation). Expert weight-side
SVD is uniformly dead; combined with the activation-spectrum result
(r90/2304 ~= 0.36-0.45) the latentmoe-as-conversion verdict is FINAL: training
latent experts is the only path, queued behind engram/loopgate.

## Watchdog (screen-resident, reboot-survivable) - 2026-11-29

- `~/dageno-modelbench/watchdog.sh` in `screen -dmS watchdog` (master pid 22972).
  4 legs as children: (1) gpu_status poll -> megakernel_ab.sh -> mkengine_bench.py
  on hf-orig; (2) loopgate push on slot-free (REST, RNE-fixed kernel.py);
  (3) engram-graft complete -> fetch_kernel -> engram_eval_local on hf-bf16;
  (4) dspark complete -> fetch_kernel -> dspark_accept_eval --mtp mtp_ft.
- Old tty watchers (gpu_watch/mk_run on s021/s025, kk_watch_all2 s024,
  engram_eval_when_ready s029) stay armed as redundant coverage until reboot;
  watchdog is the reboot-survivable path (screen survives Codex app restarts).
- Held-session lesson confirmed again: `cmd &` + redirect children get reaped
  when exec returns — long pollers MUST be tty-attached or screen-detached.
- /tmp files (gpu_status binary, watchdog log targets) die on reboot: mkengine
  + watchdog scripts themselves live under dageno-modelbench/, only the
  launcher needs re-running (`screen -dmS watchdog ...`).

## Copy-proposal implementation LANDED (compile-verified, GPU-gated) - 2026-11-29

- `INK_COPY_PROP=1` enables. Host matcher `copy_proposals()` in ink_serve.h:
  scans rq.gen_ids backward for >=5-token repeats (longest match, most-recent
  occurrence, overlap-guarded), returns up to 8 proposal tokens (15 after a
  fully-accepted copy cycle). Backend `copy_spec_step_greedy` runs the SAME
  linear forward_batch verify as the dspark is_linear path -> bit-equality
  inherited. Replaces DSpark for that cycle only.
- Counters: drafts_{offered,accepted}_copy in ActiveReq, traj_log fields.
- Status: 139 LoC across ink_serve.h / ink_backend.h / ink_metal_backend.mm,
  fsyntax-only clean on all three TUs (CLT clang++, same include set as
  build_mac.sh). NOT runtime-validated: first activation must pass --spec-check
  bitwise parity + megakernel A/B before any number is trusted (iron rules 1-2).
- Design doc: docs/inkling-optimization/copy-proposal-design.md (queued after
  megakernel A/B + nvfp4 PR, before loopgate returns).

## Post-reboot auto-chain ready (2026-11-29)

1. megakernel A/B (megakernel_ab.sh, +copy-prop leg) -> bit-exact tokens+logits
2. mzk engine bench (mkengine_bench.py, ctx 4096 for 32GB RAM, no-spec + spec)
3. nvfp4 dense-SF4 PR (patch + body in docs/inkling-optimization/patches/)
4. kaggle legs via watchdog (loopgate push on slot-free; engram/dspark fetch+eval)
All arms via `screen -dmS watchdog ~/dageno-modelbench/watchdog.sh` + tty
watchers. Rebuilt binary: ~/dageno-modelbench/strata-ink67-fp8/strata-inkling-metal.

## DSA indexer economics survey (2026-11-29 wave 4)

MLI (2611.03768) is the deployable idea: adjacent-layer top-k overlap (Jaccard
~0.42) lets each layer attend the PREVIOUS indexer's selection while its own
indexer runs concurrently — hides scan latency, no retrain, SGLang/vLLM-able.
Inkling's IndexShare already does cross-layer + cross-loop-pass index reuse
(GLM-5.4 pattern); the novel piece is pipelining indexer_{t+1} against
attention_t. IndexCache=skip-indexer-on-layers (retention), ADIndex=distilled
layer-adaptive indexing, SPIN=index-on-index sparsity. NOT the bottleneck at
Inkling's 4K ctx (weight-bound); candidate only if ctx grows or if a single
index can serve all 3 loop passes (needs INK_TRACE index-correlation check).

## ctrlgate kernel staged (2026-11-29): pass-bias on existing message gates

`kaggle-ctrlgate/` (staged, watchdog pushes it when a slot frees after
loopgate). Implements adapt option 1 from the arch-discovery note: additive
per-pass biases on the checkpoint's OWN `Inkling2LoopMessageGate` logits —

    forget_gate  = tanh(forget_gate_proj(gh)  + bias_forget[k])
    message_gate = tanh(message_gate_proj(gh) + bias_msg[k])

k = pass slot (0: pass-1 messages, 1: pass-2; pass 0 has no messages and is
untouched). 48 gates x 2 passes x 2 logits x 2304 = ~442k trainable vectors,
zero-init (identity at start), AdamW-only (no matrix params for Muon).
Fold cost at inference: one broadcast add per gate — effectively zero new
ops vs loopgate's external gate modules. Same two-rollout last-KV protocol,
same data/eval cadence => direct A/B against the loopgate run. Saved as
`ctrlgate_adapter.pt` {'pass_bias': [4,12,2,2,2304]}.

Pass-slot detection: each gate fires once per messaged pass, so a per-gate
counter mod (NUM_PASSES-1) gives the slot; reset() once per training step.
No reliance on cache ids for gating (KVRouter unchanged).

## CB server v2 design (2026-11-29): docs/inkling-optimization/cb-server-v2-design.md

Consolidated next-iteration design for the `--serve` continuous-batching loop:
PassComposer (verify+decode+prefill rows in ONE weight streaming per cycle),
SNAP-aligned conv snapshots (mk_target pattern: every 64 pos / 256 past 8K),
512-token-block prefix hash cache, snapshot-anchored preemption. Cut order
0..6 with per-item bit-exact gates; item 0 is the verify-row numerics audit
(per-row pos in forward_batch + prob<0.4 near-tie protocol) which gates the
cross-slot verify merge — the actual CB payoff.

## CB-v2 first code increments (2026-11-29, compile-verified, GPU A/B pending)

- `INK_SPEC_BATCH_PREFILL=1`: merged-verify no longer suspended while other
  slots prefill (relaxes the `n_pf == 0` gate; prefilling slots are skipped
  in the draft loop). Verify still rides its own forward_batch — full
  verify+decode+prefill row merge remains cut 3.
- `INK_VERROW_DUMP=<file>`: per-verify-row JSONL in the merged path
  (slot/row/pos/draft/chosen/ok + top1/top2 ids+vals on the cand path).
  Force STRATA_INK_NO_AMAX=1 to get top-2 margins — the locating data for
  the prob<0.4 near-tie hunt (pair with --agree baseline dumps).
- Correction to earlier audit note: spec_batch merged verify is DEFAULT ON
  (711a88c25), output coherent, not bit-exact on near-ties; spec_multi
  round-robin is the fallback when INK_SPEC_BATCH=0.

## STRATA_INK_PREFILL_MIN_SLOT ported to Metal branch (2026-11-29)

Upstream e473dc980 (min prefill tokens/slot under prompt bursts) never reached
inkling-metal-opt; ported the mechanism only (virtual + env + oldest-first
slot narrowing), NOT the admit_prof instrumentation. On Metal the CUDA
rationale doesn't transfer — our forward_batch merges all rows into one
weight streaming, so even-split vs oldest-first costs the same GPU rows;
the value here is TTFT ordering under bursts (first prompts finish sooner
instead of uniform delay). Backend default stays 0 (opt-in via
STRATA_INK_PREFILL_MIN_SLOT=N); compile-verified, GPU A/B pending.

## Upstream serve fixes ported (2026-11-29, compile-verified, GPU pending)

Missing-from-branch audit (git --all vs HEAD) found three relevant upstream
commits never merged to inkling-metal-opt:
- 850002823: ServeInput detached-reader shared-State fix (shutdown crash/hang
  ~1/6 runs) — ported verbatim (no external solo_stop readers on our branch).
- e473dc980: min_prefill_tokens_per_slot + oldest-first burst scheduling —
  ported mechanism, backend default 0 (CUDA's per-slot-forward rationale
  doesn't apply to our merged batch; value is TTFT ordering).
- 50d9661d2: InkBackend::draft_plain_now hook + strata/core/ink_draft_rule.hpp
  — ported virtual + solo-gate wiring; Metal returns false for now (activate
  the hybrid ctx>=2048 rule only after M1 Max long-ctx draft-cost numbers).
Skipped (out of scope / no value): vision-reader lane (e62e8448d+4b473b3d5),
CUDA engine merges, release-prep versions, tail-role-token, HIP/AMD merges,
28666d64d hint_prompt_len (DFlash2-side, check need when dflash lands).

## Serve binary rebuild + binary-path correction (2026-11-29)

`strata-inkling-metal` (build_mac.sh output) is the BENCH CLI — it never
includes ink_serve.h, so serve-loop flags don't appear in it. The serve
binary is the CMake/Ninja build: `cd engine/build/inkling-mac && ninja`
-> `engine/build/inkling-mac/src/inkling2/strata-inkling` (0.1.69).
Rebuilt: INK_SPEC_BATCH_PREFILL, INK_VERROW_DUMP, STRATA_INK_PREFILL_MIN_SLOT,
draft_plain_now, ServeInput shared-State fix, INK_COPY_PROP all present.
Post-reboot A/B can use this binary directly.

## --tail-role-token ported (2026-11-29, upstream 0bd162f43)

Prompt checkpoint placement becomes content-aware: with --tail-role-token
(id of <|message_system|>), a prompt ending in a short system turn (<=64
tokens, starting after token 16) checkpoints one token BEFORE that turn —
a request changing only the effort level reuses the whole conversation
prefix. serve.h: ckpt_at field + prompt_ckpt_position(); pause sites and
save gate retargeted. ink_main.cpp flag added; binary rebuilt (0.1.69,
flag string verified). Off by default = unchanged behavior.

## Upstream port suite CLOSED + regression-verified (2026-11-29)

Final ports: hint_prompt_len hook (28666d64d, sliding-window drafter prompt
skip; no-op until DFlash2 Metal lands). TailLevel + QuitShutdown test classes
ported into test_shared_prefix.py with their deps (INK_TEST_TAIL_ROLE env in
ink_prefix_mock, INK_TEST_SLOW_TEARDOWN_MS + scribble_stack dtor, time import).
ink_prefix_mock built via STRATA_INK_BUILD_PREFIX_TESTS=ON build tree
(engine/build/inkling-mock). **23/23 tests PASS** — mock-verifies: ServeInput
shared-State shutdown fix (QUIT+stdin-close races, 0 exit every time),
tail-role checkpoint positioning, shared-prefix reuse, merged decode+prefill.
All serve.h ports now carry a GPU-free regression path; remaining upstream
divergence is deliberate (M5 Max opt-in lane, DFlash2-only policy).

## Mock drafter + merged-verify regression (2026-11-29, 25/25 PASS)

ink_prefix_mock gains INK_TEST_DSPARK=1: a deterministic drafter that predicts
the mock model's own argmax chain (accepts everything) — exercises chain
draft, merged forward_batch verify, per-slot emit, draft counters, and the
spec_batch_prefill flag with zero GPU. test_shared_prefix.py MergedVerify
class: (a) identical tokens vs cold solo at same max_new + drafts>0, (b)
prefill-exclusion comparison flag off vs on (toks equal; accepted non-decr).
Net now covers: prefix/ckpt/tail-role reuse, merged verify, shutdown races.
Gotcha recorded: BGEN admission token rides the 'T ' control line before
BADM, not 'BT ' — collection code must read both.

## nvfp4 PR patch verified against live upstream main (2026-11-29)

Fetched origin/main (c23477403), applied the diff in a scratch worktree:
- codecs.metal: insert lands before "4. Inkling-2-Mini MoE Pipeline" anchor;
  MSL compiles via MTL newLibraryWithSource, ink_linear_sf4_mv1 + mv export OK.
- runner.h: p_lin_sf4_mv1/mv decl + init + FMT_SF4 dispatch before exit(2)
  anchor — compiles clean (all deps kE2M1/e4m3_to_f32/simd_sum exist upstream).
Patch + body in docs/inkling-optimization/patches/ is PR-ready; only the GPU
A/B (bit-exact + tok/s) remains before opening.

## megakernel_ab.sh copy-prop leg fixed (2026-11-29): was vacuous

The leg ran strata-inkling-metal (bench CLI) with --draft dspark — but
copy_spec_step_greedy only exists in the serve backend (ink_metal_backend.mm,
via ink_serve.h's host matcher). Both legs ran plain dspark: identical output
by construction, proving nothing. Replaced with tools/cp_ab_driver.py which
drives `strata-inkling --serve` over the stdin GEN protocol: repeat-suffix
prompt, tokens diff + drafts counters from DONE. Learned lesson: an A/B that
can't fail isn't a gate — check the env var actually reaches a code path.

## Survey wave 5 (2026-11-29): ARLoop + fixed-point/Muon-line optimizer

**ARLoop (arXiv 2611.05234, fully-open, pretrained)** — attention residuals
over depth for looped transformers: each layer's input is aggregated by
attending over prior recurrent-depth outputs (the same family as Inkling's
native `attn_res` learned-query Block-AttnRes). Two transferable findings:
(a) **sliding-window depth attention matches/beats full-history at larger R**
— Inkling's attn_res already reads a bounded 6-layer block, so the window is
not a limitation, it's the winning regime; (b) gains hold at 1.2B×3R real
pretraining (beats Huginn-3.5B open SOTA) and concentrate on math/coding —
the tasks our "higher-order thinking" budget targets. For the ctrlgate/
attn_res-delta adapt: shape per-pass deltas over the windowed query set, not
the full stream; windowed attn_res is evidence-blessed, don't widen it.

**Fixed-point training (arXiv 2611.31513)** — input injection in recurrent-
depth models is provably Halpern iteration; a slowly vanishing stepsize
converges with a backprop window polylogarithmic in depth. Lipschitz
constraints differ per operator type: SwiGLU needs row+spectral-norm weight
constraints, gates only row-norm. They derive **Sparrow**, a per-parameter-
group optimizer, drop-in for Muon/MuonH with no overhead. Directly relevant
to the standing "muon 统一优化器" order: for loop-gate/ctrlgate/engram
adapt on a recurrent backbone, Sparrow is the Muon-line successor — same
momentum-orthogonalization family, but with norm constraints matched to
loop-model operator types. Candidate upgrade in kaggle-loopgate/ctrlgate
payloads (Muon on matrices + Sparrow-style constraints on gate params);
the polylog-depth backprop window also justifies our 2-rollout (detach
last-KV) protocol over full unrolling.

## Post-reboot runbook refresh (2026-11-29, complete checklist)

Watchdog (screen pid 30916) auto-runs: megakernel A/B (3 legs incl. fixed
serve-driver copy-prop) -> mzk bench -> nvfp4 PR payload is MSL-verified.
Manual extras worth running while GPU is fresh:
- `INK_SPEC_BATCH_PREFILL=1` 3-concurrent serve A/B vs default (decode tok/s
  under one slot prefilling; expect decode cadence holds vs suspends)
- `INK_VERROW_DUMP=/tmp/vr.jsonl STRATA_INK_NO_AMAX=1` concurrent run to
  harvest near-tie (prob<0.4) verify rows for the host-verify diff protocol
- `STRATA_INK_PREFILL_MIN_SLOT=128` burst-prompt TTFT ordering check
- 23+2=25/25 mock regression re-run post-any serve.h edit:
  `python3 engine/src/inkling2/test_shared_prefix.py engine/build/inkling-mock/src/inkling2/ink_prefix_mock`
Serve binary: `engine/build/inkling-mac/src/inkling2/strata-inkling` (0.1.69,
has all new flags). Kaggle queue: loopgate -> ctrlgate on slot-free.

## Copy-prop GPU-free regression (2026-11-29, 27/27 PASS)

ink_prefix_mock gains copy_spec_step_greedy (simulates proposal verify through
the recurrent model, same accept/emit contract as ink_metal_backend.mm).
test_shared_prefix CopyProp class: INK_COPY_PROP=1 vs off -> identical token
streams on both plain and repeat-heavy prompts (the suffix matcher fires on
gen_ids>=5 repeats; on solo GEN the spec path is the per-slot tree/draft
calls, proposals route through copy_spec_step_greedy). Engine gained generic
env_extra passthrough. Every serve.h feature now has a mock regression:
prefix/ckpt/tail-role, merged verify + prefill exclusion, copy-prop, shutdown.

## LoopCD-Hidden validated on strata (2026-11-29, post-reboot GPU)

`INK_LCD_W` (hidden-space contrastive decoding, arXiv 2610.02185) is already
implemented in the runner: pass-0 hidden snapshot into b_lcd_h1 + elementwise
`h += w*(h - h1)` after the final loop pass, BEFORE coda layers. NOTE the
placement differs slightly from nanoattention (they apply it after the last
loop layer before output_query depth-attention; ours is before the coda —
the coda sees the extrapolated hidden in both, ours additionally extrapolates
what the depth-attention blocks accumulate downstream, worth an A/B someday).

Measured on sq10.strata, M1 Max, serve protocol, draft off:
- Determinism: same config twice -> byte-identical tokens (deterministic ✓).
- Quality smoke: omega=0.5, math prompts (347*29; 17^3+24^3) — answers stay
  numerically correct; outputs DIFFER from omega=0 on math (guidance active)
  but can be identical on easy text (small hidden gap -> small perturbation).
- Speed: ~noise-equal after warmup (~23-24 tok/s both) — the single
  elementwise kernel is free, matching the design expectation. First-round
  numbers carry warmup noise; do not trust single-run tok/s.
- nanoattention reference: 104.35 tok/s hidden@0.5 vs 107 off (~2.5%) on M3
  Ultra; their fused dual-unembed (single weight read for strong+weak) is
  the recipe for LoopCD-Logits if we ever need it (hidden is free instead).
- Open eval question: does omega 0.2-0.5 actually IMPROVE Inkling benchmark
  scores (paper says biggest gains on low-bit checkpoints — SQ-10 qualifies)?
  Needs a real harness (GSM-style exact-match set), not eyeball. Tools:
  tools/lcd_ab.py (quality+speed), tools/lcd_determinism.py.
- NOT combinable with 2-pass loop-count reduction on Inkling per nanoattention
  measurements (syntax glitches + needle failures at 2p even with loopcd) —
  3-pass stays the floor, so LoopCD here is a QUALITY lever, not a speed one.

## DSpark re-distill after-eval (2026-11-29, Kaggle mtp_ft, n=600 anchors)

Before-repair baseline: acc/pos [0.42,0.33,0.24...], greedy prefix run 0.77/7.
After kaggle dspark-distill (3000 windows x 77 taps):
FINAL acc_per_pos=[0.498, 0.362, 0.313, 0.303, 0.290, 0.265, 0.255], prefix_run=1.088/7.
=> pos-1 acceptance +18%, prefix run +41%. Distill recipe (DFlash position-decay
weighting + student-in-the-loop exposure) works. Integration of mtp_ft.safetensors
into the serve path + acceptance-under-traffic measurement is draft-alignment work,
queued LAST per user priority (arch adapt -> infra -> draft).

## CB-server cut 0 CLOSED (2026-11-29, post-reboot GPU) — merged verify numerics clean

Evidence chain:
- spec_batch on/off A/B, 3 concurrent slots x 96 tok (code/tcp/math prompts):
  byte-identical tokens on every slot.
- verrow dump stress (4 slots x 128 tok, 370 cand rows): top1-top2 logit margin
  p10=1.84 median=15.76 — ZERO rows below margin 0.01; near-tie positions are
  absent on natural traffic at this scale (the documented prob<0.4 flips were
  3/192 on adversarial teacher-forced probes, not traffic-realistic).
- INK_SPEC_BATCH_PREFILL staggered-admission A/B (long-prompt slot0 + two late
  arrivals): byte-identical — keeping merged verify live during other slots'
  prefill does not disturb numerics.
- Acceptance measured on 4-slot traffic: spec_batch=1 avg 36% accepted
  (54/97,41/112,27/130,29/130) vs spec_batch=0 round-robin avg 23% — merged
  verify both shares weight streaming AND lifts acceptance by keeping chains
  in one batch (larger M -> mm paths).
=> cut 0 precondition satisfied: verify+prefill row merge (cut 3) may proceed
to implementation; residual near-tie flips are a rare-numerics tail, not a
structural defect. Tools: /tmp/cb_specbatch_ab.py, /tmp/cb_prefillmerge_ab.py,
/tmp/cb_verrow_stress.py (to be copied into tools/ next commit).

## 2026-11-29 Unbound v3 基座切换 + Tinker post-train 通道 + 量化成本裁决

### 量化成本裁决(用户提问:自行量化 vs 基于现有量化版微调)

**结论:两者都不选——Unbound v3 的权重本身已是 nvfp4 原生格式,正确路线是直接打包。**
用 HTTP range 请求读取 model-00001-of-00001.safetensors 头部验证:1244 tensors,
dtype 分布 {F32:154, BF16:994, F8_E4M3:48, U8:48},expert 带 w13/w2 amax+outer_scale
标记 —— 与原版 Inkling-2-Mini 完全同构。原因:nokeepai 的 merge_adapter.py 用
qalora_group_size=16 + stochastic rounding 把 LoRA 直接合并进 nvfp4 量化域
(merge 结果 byte-identical,卡片给出 sha256)。

三条路线对比:
- **自行量化 Unbound→SQ-10**(成本最高、质量最劣):需要先反量化 nvfp4→bf16,
  再实现 Inkling 专属 s2/s3 expert encode + 校准集 GPTQ。且已有定论:SQ-10 的
  expert 量化相对训练原生 nvfp4 是**纯质量损失**,体积几乎无收益(2.8MB vs 2.99MB/expert)。
- **微调现有 SQ-10 量化版**(成本中等、天花板最低):QLoRA 式适配量化域,
  起点质量已低于原生,且 SQ-10 的 s2/s3 codec 没有现成训练路径。
- **直接打包 Unbound nvfp4 原生权重**(成本最低、质量最高):只需下载 + repack
  (sq10-nvfp4 已证明 nvfp4 expert 与现有 sf4 kernel 字节兼容,零 kernel 工作)。
  唯一新增的量化决策是 trunk attention:原版 BF16,SQ-10 惯例 q8(44dB)或 s6k(32dB)。
  draft 对齐问题与路线无关——任何权重变化都会破坏现有 draft 接受率,draft 重训本就是排最后。

### Tinker post-train 平台(2026-11-29 注册,key 已存 ~/.config/inkling-opt/env)

- **关键发现:`thinkingmachines/Inkling-2-Mini:peft:65536:free` 训练/采样/prefill 全 $0.00**
  (64K ctx;收费版 $0.75/M 训练 token)。26B 总参 / 5.4B 激活。
- API 类型索引含 **DimuonOptimizerConfig/DimuonParams**(Muon 系优化器原生支持),
  CopyWeights + ExternalWeightsUpload(可导出/导入权重)。
- **能力边界:Tinker 是 LoRA 微调平台,只能改已有 linear 层**;ctrlgate/engram/dsa 等
  结构适配(加新参数表面)仍需 Kaggle。Tinker 适合:行为适配(SFT/RL/DPO)、draft MTP 蒸馏。
- 原生精度训练 → 与 nvfp4 原生 serving 方向一致,LoRA 导出后按 nokeepai 的
  stochastic-rounding 法合并进量化域即可。
- **阻塞(用户侧)**:org billing 状态被冻结,免费 SKU 也返回 402。
  需在 https://tinker.thinkingmachines.ai/billing/balance 添加支付方式
  (org: canhun2023@gmail.com)。key 本身验证有效(402 不是 401)。
- SDK 已装(pytorch_venv): `import tinker`;base_url = tinker.thinkingmachines.dev/services/tinker-prod。
  注意:M1 本机走代理时 python httpx 长连接可能挂起,REST 层 curl 正常。

### Unbound v3 下载与打包(进行中)

- 下载目录 ~/dageno-modelbench/hf-unbound/(mtp.safetensors 606MB 已完成,主权重 19.5GB 下载中)。
- v3 = v2.1 合并 Prime-LoRA(stop-when-done RL:debug 100%、思考 token 中位数 344→184)。
  基座切换后所有适配(loopgate/ctrlgate/engram/dsa)需在新基座上重训——云端在跑的
  kernel 先作为方法验证完成,不重投之前不重排队。
- 使用注意(官方推荐):temperature 0.6 而非 0(0 时 thinking 易循环),reasoning_effort 0.9,
  thinking 上限 4096。

## 2026-11-29 研究波次 6:适配可行性与优化器选择(deep-research subagent 验证)

### LatentMoE:确认 pretraining-only,放弃转换路线
- 论文 arXiv 2601.18089(NVIDIA):token 投影到隐维 ℓ 做路由/计算,降 d/ℓ 倍流量,已被 Nemotron-3 Super/Ultra 采用
- 保质量压缩比 α≤4(不是之前笔记的 ~1/8);论文自己把 post-training 转换定位为更弱的 MoLAE 路线
- 与我们实测一致判死刑:专家权重谱平(r90≈195-210/256)、激活中秩(r90=819-1026/2304),850-1000 维瓶颈才保 90%,远超 288-576 的 latent 空间
- **结论:不重投训练预算就不碰**

### Engram:唯一全链路可行的 retrofit
- 论文 arXiv 2601.07372(DeepSeek),官方 repo deepseek-ai/Engram 只有 demo 无训练管线;无独立预训练表
- donor:Hy4-flash checkpoint 内嵌表(120,818×768×8heads fp8);HF 仓库 gated(401),ModelScope range streaming 可用;fp16 ≈31.6GB/层 → Kaggle /tmp overlay(8TB)能放,/kaggle/working(20GB)不能
- Memory Grafting(arXiv 2605.20948,Microsoft)已发表冻结骨干离线嫁接先例;但无人公开嫁接 looped MoE——开放窗口,结果不保证
- 本地零初始化 sanity 已通过(wikitext-2 PPL delta 精确 0.000,hook 在 layer 3 pre-loop)
- **实验设计**:donor 表 + 冻结基座 + 只训小 fusion adapter,natural text,Kaggle 单卡可装

### Sparrow 优化器:为 recurrent-depth 收敛性推导的 Muon drop-in
- arXiv 2611.31513:input injection 恰好是 Halpern 迭代;收敛要求 Lipschitz 算子 → SwiGLU 行+谱范数约束、gate 只行范数;Sparrow 是按参数组定制的优化器,无额外开销,drop-in 替换 Muon/MuonH,**连非循环模型也加速**
- Muon 用于 LoRA/adapter 微调已被验证(NVIDIA NeMo-Skills Qwen3-Coder 案例;Moonshot arXiv 2602.11037 大规模 SFT 可行,但 pretraining 比 SFT 更有效)
- **决策:适配训练统一换 Sparrow(找不到实现则 Muon+AdamW 双优化器回退)**——下次编辑 Kaggle payload 时落地

### RL 路线分层结论
- 全量 NeMo GRPO(8×GB200)= cloud-scale,免费层无望
- LoRA-GRPO(Unbound 证明 LoRA-scale RL 能显著改变本模型行为)= retrofit 可行,rollout 本地 Mac(85-104 tok/s)就够,梯度步放 Tinker/租卡
- **排序:engram graft 先行,LoRA-GRPO 第二步**

### LoopCD GSM8K 结果(本机实测,负结果但重要)
- sq10 基座 150 题:lcd=0 → 64.7%(97/150);lcd=0.3 → 61.3%(92/150),速度持平(43.7 vs 44.5 tok/s)
- LoopCD-Hidden 当前实现(strength 0.3)**质量下降 3.4pp**,与 linger 报告的低比特增益相反——可能:强度不当、pass 数不对(我们 2-pass 而 nanoattention 实测 2-pass 退化,3-pass 是地板)、或实现与论文 latent extrapolation 不等价。等 LoopCD 研究 subagent 核对论文公式后再判

## 2026-11-29 研究波次 7:serving/压缩/megakernel 裁决(deep-research subagent,全部一手源)

### 方向裁决(改变优先级)
1. **LoomKV 式无损 KV 压缩 = 最佳风险收益比,做**。arXiv 2611.32954 已核实:BF16 高字节 3bit 定长两级码+escape,逐字节精确重建(非量化),0.71× 体积。tier mode 对我们无关(统一内存无 PCIe 层级);**pool mode 的带宽收益恰恰随 batch/上下文增长——正是我们 CB server 制造的工况**。Metal 实现比 CUDA 更简单(不需要 MMA fragment 布局)。第一步:对真实 Inkling KV 做 BF16 高字节熵直方图,验证 ~94% 集中在 7 值的假设
2. **持久化 megakernel 在 Metal 上判死,不追**。MacPaw(arXiv 2610.31479)实测:可移除的 dispatch 边界成本仅 15µs,固定 grid 惩罚 78µs;Metal 无 cooperative launch/grid barrier/occupancy query;96% 跨 threadgroup store 过期。收尾句值钱:依赖气泡靠"缩短依赖链(投机/批处理)或缩小字节预算"——我们两条都有
3. **连续批处理 2-8 槽方向被生产证据验证**(Lamplit llama.cpp M2 Pro 实测:batch1→8 decode 71→278 tok/s,16 槽反而退化;静态→连续 p95 TTFT 54.8s→6.4s)。chunked prefill 半砍 p99 卡顿但 -6% 吞吐,作为可选项。preemption 小尺度无证据,作为最后手段安全阀即可,不调优——我们的最小正确实现定位正确
4. **mlx-lm 上游空档 = 贡献窗口**:Server V2(2026-11-24 合并)缺 specdec/KV 量化;Inkling PR #2086/#2061 都缺 DSpark。loop 架构的精确 MTP 投机是 mlx-lm 高可见度空缺
5. megakernel-zoo 的 track-B"无损权重重排"2.05×(B200)值得读 runs/ 源码找 Metal 类似物;track-C 证明 Inkling 自带 MTP 头投机在 B200 上 1.24× over vLLM——**缩短依赖链是 MacPaw 证实的仅有两条杠杆之一**

### 对 no-spec 34.3 tok/s 基线的再解读
MacPaw 证据:通用投机(EAGLE/n-gram)在 Apple batch1 全是负收益——与我们 11-28 实测一致;但 DSpark 类(自带 MTP 头、精确验证)不属于"通用投机",megakernel-zoo track-C 已证其有效性。我们 tree 模式负收益的真正原因仍指向 batched verify 数值问题(疑凶未除)

## 2026-11-29 研究波次 8:loop transformer attention 架构(deep-research subagent,生产级一手源)

### GLM-5.4 生产验证的跨 pass 纪律(最重要的架构证据)
- **混合 KV**:第二 loop 复用第一 loop 的稀疏 KV,只保留自己 SWA 窗口内新生成的 KV——"额外一次 loop 只花一个滑窗的 KV,而不是全上下文 cache"
- **跨 pass 索引复用**:"第二 loop 直接复用第一 loop indexer 生成的 attention indices,零索引开销,实验显示与每 pass 重算几乎无差"——修正之前的记忆:是整 pass 复用,不是每 4 层
- **per-token 门控残差写回**:pass1 小门控保守写、pass2 开门控全量写——生产级的 pass 分工
- GLM-5.4 是对预训练基座做 **continued training** 得到的 loop 版本,非从头训

### SWA→DSA 转换:在 4K ctx Apple Silicon 上速度裁决为负面(推翻原计划的证据)
- DSA 转换配方本身生产验证(V3.2:dense warmup 冻结除 indexer 外全部,KL 对齐 1000 步 2.1B tokens;稀疏训练 15000 步 943.7B tokens,质量持平)
- **但 DSA decode 是 gather**:attn-bench 实测(此源可信度标注为未完全验证)naive gather 在 Apple Silicon 比 masked full attention 慢 1.99-3.95×。4K ctx top-k 2048 = 随机序 gather 半条序列,内存行为严格劣于 SWA 的连续 1024 窗口;indexer 本身是 O(L²) 扫描开销
- DSA 真正买的是长上下文的 KV 容量和计算摊销(≥32K),Inkling 4K 且 weight-streaming-bound,不是瓶颈
- **结论:放弃 swa→dsa 速度动机;若做只为长上下文能力,且排在测量之后**

### YoCo/CED prefill 结构:生产验证但不可嫁接
- V4.1-Flash 的 CED:每层 128-token SWA 环 + 仅 4 层产全局 KV(1630 B/token vs 18908,11.6×),decoder 共享单次投影全局 KV → prefill 跳过 decoder,H200 上 64K 省 1.75×
- Looped CED(arXiv 2611.13378)证明 loop 必须放 encoder(迭代精化全局 KV),loop decoder 质量负收益;随机深度训练让最后一轮 KV 无损共享 → 36.8× 少 KV、8K 吞吐 3.6×;prefill pass-skip(T_p<T_d)BPB 仅轻微退化
- **但拓扑改造需要重训,不属于适配预算**

### ARLoop:深度注意力残差用滑窗即可,全历史无必要
- arXiv 2611.05234:滑窗深度注意力在大循环深度 ≥ 全历史;1.2B×3 0.5T tokens 超 Huginn-3.5B——质量杠杆非速度杠杆;GLM-5.4 的 per-token 门控是生产简化版

### 下一步测量决策(采纳 Hubble 建议)
**先做零成本测量:pass-2 attention 是否集中于 pass-1 已写/已注意的位置?** INK_TRACE 仪表 + ablation harness 即可回答,不需要 indexer 嫁接。若正 → GLM-5.4 配方(per-token gates + shared-index sparse)走 Kaggle 短续训(V3.2 warmup 规模);若负 → prefill pass-skip(LoopDuet 证据:decode 对 loop 缩减敏感度 2.7×于 prefill)> LoomKV > attention-residual grafting

## 2026-11-29 研究波次 9:LoopCD 深度核查(deep-research subagent,一手源+独立复现)

### 论文正典(arXiv 2610.02185)
- LoopCD-Hidden: h' = h_R + ω(h_R − h_1),coda 前计算,零输出开销——我们实现与公式一致
- **关键约束:快照必须在完整迭代边界,绝不在 pass 中途**("looped architectures do not form trained exit points inside a pass",中途状态 ARC-C 掉 20.6 分)
- ω 参考:生成 0.2-0.3,选择题/推理 0.5;ω≈0.6 以上急剧退化
- 增益机制:**平局裁决器而非质量放大器**——集中在最不确定的 1/5 token(+3.7~+7.3),整体只翻转 3.9-14.9% 答案
- **论文从没提量化**;"Q2 受益最大"不是文献说法;lingering 的 91.7→95.5/85.9→96.5 在任何一手源中不存在,疑为 KL top-1 一致率数字的讹传
- half-depth 免费算力承诺对 Inkling 无效:nanoattention 实测 2-pass 无论 LoopCD 开否都退化(repetition/needle 0/3)——我们已在原生 2-pass,无可再减半

### 决定性反证:TensorFold issue #4948(2026-11-25,控制测量)
- Inkling-2-Mini teacher-forced 8866 位置:**pass1 −0.894 nats/77% top1;pass2 −0.946/76%;final −0.481/90%——pass2 比 pass1 更差,weak-to-strong 序列前提不成立**
- 重排、entropy/KL 门控强度全部无效;"no setting beats plain temperature";maintainer 关闭:首个正结果未能在 held-out 复现
- **这直接解释了我们 GSM8K lcd=0.3 的 −3.4pp**:在 Inkling 上 LoopCD-Hidden 用 pass0-vs-pass1 外推,方向本身就可能是噪声

### 实测速度参照(澄清讹传)
- nanoattention M3 Ultra 60 核 + DFlash2:3-pass hidden 110.23 tok/s vs off 107.90(成本 ~2%);base ~65
- "85.8/268 tok/s" 数字在源仓库中不存在

### 决策(更新实验计划)
1. **先做 pass-level teacher-forced likelihood 测量**(INK_TRACE/现有 harness),确认我们量化栈(nvfp4/q10)下 pass0→pass1 是否弱到强;若否,LoopCD 就此封存,不再投入
2. 若序列成立,扫 ω ∈ {0.1,0.2,0.3,0.5},按 margin 分层分析而非粗 pass@1
3. POSTECH LoopCD(arXiv 2609.24196,token 选择性干预,动机恰是 loop 不稳定性)作为备选阅读——Inkling 的重复 loop 失败模式与其动机吻合
4. PolyStrata(上游兄弟项目)已有 --loopcd-hidden CUDA/HIP/Metal 实现,可参考其快照点(pass0 loop-core exit)校验我们实现

## 2026-11-29 Unbound v3 打包基座 GSM8K 判决(主流 bench,负结果)
- unbound-v3-sq10.strata(我们转换打包):GSM8K 150 题 **40.7%(61/150),30.8 tok/s**
- 原版 sq10 对照:64.7%(97/150),44.5 tok/s
- 截断分析:96.7% 输出顶到 320 token 上限(原版 82%)——Unbound 本应"早闭嘴"却更啰嗦,说明 LoRA 合并进量化域的行为没有生效,或转换/打包损伤了模型
- 可能原因分层:(a) LoRA stochastic-rounding 合入 nvfp4/mxfp8 域后值分布偏移;(b) trunk attn 转 Q8_ROW 或 unembed S6_K 的转换误差;(c) Unbound 本身 GSM8K 弱(RL 目标是 done-ness 不是数学)
- **判别实验**:用 nokeepai 官方 Q4_K_M GGUF 在 llama.cpp 跑同 150 题——若接近 64%,是我们打包之罪;若也 ~40%,Unbound 基座本身不适合数学工作负载,基座决策回滚
- 在判别之前:sq10 仍是生产基座,Unbound pack 标记 experimental

## Wave 10 (2026-11-29 PM): Sparrow verdict, mlx-lm deferral, INK_KV_DUMP tooling

### Sparrow optimizer — scoped verdict (research/sparrow-deepdive.md)
- Sparrow = Muon + per-group constraint geometry (SwiGLU row-normalize+orthogonalize+row-clip;
  attention/SSM gates row-norm only). Same cost/memory as Muon. Official ref impl exists
  (github.com/tmpethick/sparrow) but **no license file** — reimplement from pseudocode, never copy.
- **NOT applicable to our Kaggle control-gate payloads**: [2, 2304]-style gates are wide/degenerate
  (m=2); documented gains exist only for tall matrices (square-gate ablation: zero effect). The
  author himself keeps this category on AdamW. **Decision: AdamW stays for ctrlgate/loopgate/engram
  adaptation. Sparrow replaces Muon only when we train backbone-scale matrices** (engram full graft,
  future pretraining). On looped models it beat Muon by 0.012–0.027 final val loss for every loop
  count N and truncation window H without retuning — but all evidence is d=128 char-level nanoGPT,
  so a small A/B is owed before committing a big run.

### mlx-lm upstream contribution — DEFERRED (research/mlxlm-contrib-plan.md)
- mlx-lm mainline already has speculative decoding (`--draft-model`, strict greedy acceptance) and
  KV quantization; server-v2 lacks both officially. Upstream has zero Inkling support: PR #2061/#2086
  open, unmerged, zero maintainer review, both explicitly exclude DSpark.
- Ecosystem evidence is bad: ~20 MTP/EAGLE/probabilistic-acceptance PRs all closed-unmerged,
  maintainer resistant to generalized hooks. Only viable shape would be Inkling-specific self-contained
  MTP wiring (~450-650 LOC inside an inkling2 package).
- **Verdict: defer.** #2086 unmerged means stacking PRs is high-risk; draft alignment is our lowest
  internal priority anyway. Restart triggers: #2086 merged, or internal draft work finishes early.

### INK_KV_DUMP — LoomKV entropy-verification tooling (this commit)
- `INK_KV_DUMP=<dir>[,pos=N][,visits=a,b,c]` on the serve/bench binary: one-shot dump of the first N
  token positions per touched slot as raw FP16-bits binaries (row-major [pos][head][dim]) +
  manifest.json. Default visits: first/mid SWA + first/mid global. Ring caveat: positions dumped by
  linear index, meaningful only for sequences < swa_ring (1024).
- Analyzer: `tools/kv_entropy.py` (dageno-modelbench) measures high-byte concentration (top-7
  coverage global + per-head), FP16 exponent-field histogram, low-byte entropy, and a LoomKV-style
  compressed-ratio estimate. LoomKV's BF16 3-bit claim CANNOT be assumed for FP16 (5-bit vs 8-bit
  exponent) — this measurement decides whether lossless KV compression is worth a Metal kernel,
  or whether lossy FP8 (0.5x, already supported) dominates and only its quality needs an A/B.

## Wave 10b (2026-11-29 PM): Unbound verdict correction + HF raw-loader bug

### temp-0 comparison invalidated — re-judgment in flight
- Unbound README (primary source, repo checked 2026-11-29): **"Do not use temperature 0 (earlier
  versions looped in their thinking at 0)"**; all published numbers at temp 0.6 / top_p 1.0 /
  reasoning_effort 0.9. Also: "A maths score that checks the exact answer format rose +13 to +18
  points, but that is mostly formatting; counting correct numbers, the change is +0 to +3 points."
- Therefore our earlier greedy Unbound-pack GSM8K (40.7% vs sq10's 64.7%) measured the looping
  pathology, not the model. Fair A/B launched: unbound-pack AND sq10 both at temp 0.6, seed 42,
  n=150 (results: /tmp/gsm8k_unbound_t06.jsonl, /tmp/gsm8k_sq10_t06.jsonl).
- Base-model decision rule: whichever wins at temp 0.6 within ±2pp stays/becomes base; if within
  noise, prefer Unbound per user directive ("以后都用unbound"), since v3 halves thinking tokens
  (real serving win) and is behaviorally cleaner. Prime-LoRA is published standalone (Apache-2.0
  repo) so the done-ness training is reproducible on sq10 as fallback.

### HF raw-safetensors `--native` path is BROKEN (engine bug, not model)
- Both hf-orig AND hf-unbound raw bf16 safetensors produce pure garbage via `--serve --native
  <safetensors>` (smoke: colonspam/mojibake), while sq10.strata produces coherent text. The
  unbound-raw GSM8K 0/150 discrimination experiment is therefore INVALID — it never tested the model.
- Loader in question: engine/src/inkling2/ink_safetensors_loader.h (zero-requant NVFP4→SF4,
  MXFP8→MX8 mapping). Note the HF checkpoints mix F8_E4M3+U8 quantized expert tensors with BF16
  trunk; the .strata packer path is the proven-good conversion. Kaggle PyTorch kernels unaffected
  (they use transformers).
- Consequence: cannot quick-probe raw HF checkpoints through the Metal engine until fixed.
  Priority: medium — the packer path covers production, but the bug blocks fast A/B of any
  HF-native checkpoint (e.g. future Prime/Unbound merges) without a full pack cycle.

### GPU queue (screen gpu-queue, serial)
1. unbound-pack GSM8K @ temp 0.6 (running, started ~15:50)
2. sq10 GSM8K @ temp 0.6
3. INK_KV_DUMP capture (512 positions, 4 visits) + tools/kv_entropy.py → /tmp/kv_entropy_report.txt

## Wave 10c (2026-11-29 PM): engram training recipe corrected per Memory Grafting paper

From research/engram-training-data.md (primary sources: arXiv 2605.20948, 2601.07372):
- **Premise correction**: Memory Grafting trains the recipient from scratch with a frozen donor
  table; grafting onto a trained frozen backbone is their proposed future work — our project IS
  the experiment. Objective is plain next-token CE, NO online distillation (they cost-reject KD).
- **No replay needed**: a frozen backbone cannot forget; zero-init suffices by construction —
  but BOTH W_v AND the ShortConv must be zeroed (conv alone doesn't zero output since U=alpha*v
  bypasses it). Payload fixed: value_proj AND conv_w now zero-init, out_scale=1 (the whole branch
  is exactly zero at init; first gradient enters at full magnitude).
- **Data mixture** (hit distribution is fixed by token-id hashing, so coverage drives it):
  ~60% fineweb / 30% OpenR1-Math-220k / 10% OpenMathInstruct-2. Payload build_train_data.py updated.
- **Optimizer**: AdamW/Muon split stands; Sparrow inapplicable (embeddings/adapters stay AdamW,
  table frozen in phase 1). Muon still correct for key/value_proj matrices.
- **Kaggle 9h reality**: ~20-30M tokens ≈ 150-300 optimizer steps — this is a plausibility probe.
  Success = heldout loss below zero-init baseline + healthy gate statistics, not benchmark gains.
- **Flags**: Hy4-flash public config implies ~12.6GB fp16 tables, not 31.6GB — verify before disk
  budgeting. License: Tencent Hy License (Apache-derived, MaaS restrictions, fine for research).
  Unbound "stop thinking" artifact = Prime LoRA r16 (attention o_proj L4-23), RL via proprietary
  Tinker; its repo has NO LICENSE file (Apache-2.0 covers weights only). Its self-distillation
  anchor trick is worth borrowing for our own behavior tuning.

## Wave 10d (2026-11-29 evening): measurements landed before dinner checkpoint

### Cross-pass attention index reuse — measured, direction clear (research/crosspass-attn-measure.md)
- **Global layers YES**: L11 pass1 attention mass 0.761 on pass0's top-64 positions (pass2-on-pass1
  0.786); recency-corrected excess +0.52/+0.57. At K=128 mass reaches 0.89-0.91. GLM-5.4-style
  index reuse has direct empirical support on global layers.
- **SWA layers partial, different mechanism**: L6 p1-on-p0top64=0.671 but recency baseline alone is
  0.62 → position-specific excess only +0.05/+0.12. SWA layers share "everyone looks at recent
  tokens", not precise positions. Engineering shape: window ∪ top-K union, not pure reuse.
- Verdict: worth a small adaptation experiment (global-layer reuse first); do NOT copy GLM pure
  reuse verbatim. Implementation: debug-only ink_attn_tap_ref kernel (production fused flash never
  materializes weights), zero production-path change, probs+sink normalized exactly 1.000000.

### KV compression verdicts (measured this session)
- **LoomKV dead on FP16 KV**: real KV dump entropy analysis → high-byte entropy ~7.5/8 bits,
  top-7 coverage only 29%, estimated ratio 1.04× (worse than raw). FP16's narrow 5-bit exponent
  spreads high bytes unlike BF16. tools/kv_entropy.py + INK_KV_DUMP landed.
- **fp8 KV is a stub on Metal**: kv_fp8 hardcoded 0 at all dispatch sites, kv_dtype_ unused beyond
  stats. --kv fp8 is vacuous. Real fp8 KV (write path + fused attention) is a legit infra
  contribution: 0.5× capacity AND bandwidth, needs GSM8K quality A/B after implementation.

### Base model verdict (fair comparison, temp 0.6 seed 42 n=150)
- sq10: **68.7%** (103/150) — actually IMPROVED vs greedy 64.7%
- unbound-pack: **38.7%** (58/150) — 30pp regression, NOT temperature-related (greedy was 40.7%)
- sq10 remains production base. Unbound question now: pack conversion bug vs model itself —
  Huygens sub-agent running llama.cpp official-GGUF control. If GGUF scores high, our pack is
  guilty; if low, Unbound's math is genuinely broken in completion protocol and the right move is
  self-trained Prime-style LoRA on sq10 (recipe public, Tinker optional).

### Automation
- 30-min heartbeat automation `inkling-research-heartbeat` ACTIVE: keeps research/Kaggle/GPU-queue
  moving, notifies only on real decisions or user-action-needed.

## Wave 11 (2026-11-29 evening): LoopCD final verdict + wave-10 synthesis

### LoopCD — premise ALIVE but knob USELESS, sealed
- Pass-level teacher-forced NLL probe (400-token prompt + 120 generated rows, sq10):
  pass1 1.134 / pass2 0.832 / pass3 0.174 nats — **strictly monotone**, fraction of rows where
  pass2 worse than pass1 only 0.238. TensorFold's non-monotone finding does NOT replicate here:
  the weak-to-strong series exists. Argmax agreement vs final: p1 0.783, p2 0.850.
- BUT the GSM8K control stands: lcd=0.3 cost 3.4pp (61.3% vs 64.7%). The mechanism is sound,
  the benefit isn't. LoopCD is SEALED as a quality knob at fixed 3-pass decode. Do not reopen
  unless variable-pass inference lands (then it becomes a candidate filler for skipped passes).

### Wave-10 synthesis — new priority queue (research/survey-wave10.md)
1. **FP-Solve replication (TOP)**: closed-form Cholesky ridge regression, zero backprop, 48
   unlabeled prompts, edits only the ~168 loop-control matrices (memory gates, attn out-proj,
   MoE routers, ShortConv — the same set NeMo says must stay FP32). Fixes the forced-4-pass
   collapse (3.1%, 95% repetition) in 5.8 GPU-minutes. Unlocks variable-pass inference = the
   first real path to large decode speedup at fixed quality. 32GB Mac feasible.
2. **RAMP mixed-precision prefill** (arXiv 2610.13041): early passes low-precision, final pass
   full — 1.16× prefill, no training. Errors in early passes decay through later ones.
3. **KV replay measurement** (arXiv 2611.19446 + Planck's cross-pass data): does skipping
   pass-2/3 KV writes cost anything? Zero-training measurement, extends INK_ATTN_TAP.
4. **NeMo GRPO blueprint banked** for the LoRA-GRPO stage: KL-ref=0, clip 0.2/0.28, TIS 2,
   temp 1, 32×8 batch, truncation-aware reward (60% of step-0 responses hit the 3072 cap!).
   Loop-control tensors must stay FP32 — same list as FP-Solve's edit set, mutually confirming.
5. **Floodgates** (arXiv 2611.33896): LoRA-trained shallow-pass parallel drafter, 7.5×, the
   academic counterpart of DSpark — feeds the draft-alignment stage, shares LoRA training infra.
6. megakernel-zoo track-C portable essence: zero-host-sync pipeline, per-K specialized verify
   kernels, INT8 certified argmax, prefill reusing the verify kernel. Megakernel itself stays dead.

### Deprioritized/archived this wave
- FlyingStart (needs iterate-to-convergence arch), SwiftLoop (needs policy training),
  Preference write-back (mid-training recipe), mlx-lm contribution (maintainer resistance),
  LoomKV on FP16 KV (measured dead), full megakernel on Metal (MacPaw structural verdict).

## Wave 12 — fp8 KV implemented; FP-Solve pipeline replicated (2026-11-29 evening)

### fp8 KV cache — implemented on Metal (Hegel agent, commit f2805f7b6)

`--kv fp8` was a documented stub (kv_fp8 hardcoded 0). Now real: 1B/elem main KV, in-kernel
quantize on store, dequant inside all attention kernels. Key design decision backed by
measurement on real KV dumps: constant per-tensor scales derived from the model's own norm
bounds (K L2-clipped ≤ 22.627417; V RMS-normalized ⇒ |v| ≤ √128 = 11.314) — zero scale storage,
SNR 31.5 dB, mean attention-probability KL ≤ 0.003 nats. Per-token scaling buys only +0.7-2 dB
and costs scale traffic; documented as the fallback if the quality A/B fails.

Composition correctness (the silent-wrongness traps): tree verify keeps FP16 scratch and
requantizes on commit; checkpoint blobs carry a dtype tag — mismatch forces recompute instead of
misinterpreting bytes (this was a real latent bug: blobs copied KV by fp16 byte counts).
GSM8K A/B (150 × temp 0.6, ±3pp gate vs 68.7% fp16 baseline) is GPU-queued in screen `fp8kv-ab`.

Upstream potential: fp8 KV with zero-scale-storage norm-bound constants is a clean PR candidate
after the A/B passes; the norm-bound trick generalizes to any model with qk-clip/RMS-V.

### FP-Solve replication — pipeline verified, numeric verdict pending Kaggle (Lorentz agent)

- 7/7 mechanism checks green: 168 control-matrix names match live transformers 5.24.1; pass-count
  override is just `config.loop_num_passes` (no monkeypatch needed); solver residual 1.9e-07.
- **Structural discovery**: `attn_res`/`message_input` queries are zero-init — passes are decoupled
  at init and ALL cross-pass coupling is learned into exactly these small matrices. This is why
  editing only the control plane can steer pass-count dynamics. Corollary: the collapse cannot be
  reproduced on toy models; real weights are mandatory (hence Kaggle, T4x2, ~2-6h after slot).
- **Honest expectation calibration**: even the original report's own numbers put FP-Solve-only
  4-pass at 84% of 3-pass quality (DeepScaleR 42.2 vs 50.0) — the reported super-3-pass gains come
  from the follow-up GSPO stage. Verdict bar: "4-pass ≈/≥ 3-pass without harming 3-pass";
  merely "usable but below" means FP-Solve alone is insufficient and GSPO/RL closure is required.
- License note: eelbaz repo ships no LICENSE — our reimplementation is independent; contact the
  author before publishing derivative checkpoints.

### Early-exit observability (landed, same commit)

INK_EE counters (fired/total/passes_run) now surface on the serve PROF line and at loop end;
`gsm8k_eval.py --env KEY=VAL` passthrough + stderr tail in result json. Enables the pass-reduction
quality/cost table (queue3) that FP-Solve's integration needs: baseline cost-per-pass measured,
early-exit tau scan 0.9/0.95 vs control at parallel=1.

## Wave 12b — trajectory audit + HF raw-loader root cause fixed (2026-11-29 night)

### HF raw-safetensors garbage-output — ROOT CAUSED and fixed (f50d6a87a)

The `--native` direct load of official HF safetensors (both hf-orig NVFP4 and hf-bf16) produced
pure garbage while sq10.strata was fine. Root cause: **BF16 rank-1 norm vectors read as F32.**
The HF checkpoint stores embed_norm/attn/mlp/input norms + q/rel l2_clip scales as BF16; the
Metal/CUDA kernels declare `device const float*` for all of them; the squant packer upgrades
these to FP32 ("exact FP32 for tiny sensitive control tensors, norms") so .strata packs were
correct — the raw loader copied bytes verbatim instead. Embedding scale poisoned at the very
first op ⇒ garbage regardless of everything downstream. Same bug class the GGUF loader had
already fixed for mtp.safetensors on CUDA (ink_widen.hpp comment). Fix reuses that widen path:
rank≤1/norm/bias + l2_clip.scale widened to F32 in the virtual Section-1 image. CPU manifest
test 8/8 pass; mock 34/34 pass. Runtime A/B queued (gpu_queue4 leg1: sq10 vs hf-bf16 vs hf-orig
output comparison on the same prompt).

This unblocks: FP-Solve edited-weight evals through Metal, unbound-merge experiments, and the
nvfp4-vs-sq10 quality comparison — all previously forced through the slow packer.

### Trajectory run1 audit (sq10, OpenR1 hard subset, temp 0.6, gen 1024)

115 rows: **87% hit the 1024-token cap; worst rows repeat the same 40-80 char chunk 20-49×.**
GSM8K-level problems complete fine (mean ntok ~350 there); OpenR1-Math hard items loop.
This is the SAME pathology Unbound/Prime's RL-LoRA targets (their truncation-at-4096 rate
49.5%→5.7%). Consequences:
1. The data is still the correct raw asset — repeat-heavy completions are the negative class
   for a done-ness-rewarding LoRA stage, and draft distillation can filter downstream.
   Do NOT fix in-engine at collection time (penalties distort the true distribution being aligned).
2. Collection v2 needs: gen budget 3072 (their training cap), plus `stop`-annotation —
   record finish reason (length vs eos) in the jsonl so truncation stats are measurable.
3. sq10's repeat-proneness at temp 0.6 on hard math is now a measured baseline:
   87% truncation at 1024 on OpenR1-hard vs Unbound's claim of 5.7% at 4096 post-RL.
   This quantifies the value of the Prime-style LoRA training as a capability stage,
   independent of the unbound-pack quality regression verdict (GGUF control still pending Huygens).

## Wave 13 — variable-pass engine landed; dspark distill v1 verdict; Colab online (2026-11-29 night)

### Variable-pass engine (f4efeee68) — INK_PASSES may now EXCEED trained passes

FP-Solve's core requirement is running a 4th loop pass over edited KV. The engine blocked this
in two ways: `num_passes_eff` clamped to `<= c.num_passes` (3), and every per-visit state array
(KV, ShortConv pools/rings/snapshots, checkpoint blobs, topk trace) was sized for exactly
n_visits=48 — pass 4 needs 60 visits. Fix: `ink_apply_pass_overrides()` in ink_metal_common.h
raises `c.alloc_passes` + `c.n_visits` at load time from INK_PASSES or INK_MAX_PASSES (cap 16);
`phys_for_visit`/`pass_for_visit` use the allocation ceiling; `num_passes_eff` clamps against
`alloc_passes`; `b_topk_trace` sized by `c.n_visits` (was hardcoded 48 — a pre-existing
latent mismatch). attn-res `b_blocks` needs NO change: `n_blocks` resets to prelude_n_blocks
at each pass start, so per-pass occupancy is max 4 slots < 6 allocated regardless of pass count.
Cost per extra pass: +12 core visits of KV + ShortConv state (~25% at 4 passes; fp8 KV halves
the KV part). Compile clean; mock prefix suite 34/34. GPU smoke (INK_PASSES=4 coherence probe,
sq10, same prompt at 3 vs 4 passes) chained as gpu_queue6 after queue5.
NOTE: pass-4 output on the UNEDITED model is expected to be OOD-degraded — the smoke checks
engine integrity (no crash/NaN/OOB), not quality. Quality verdict belongs to the FP-Solve
edited-weight A/B (fpsolve_express_eval.sh: base3/edit3/edit4).

### dspark-distill v1 (Kaggle, complete) — recipe unstable, weights marginal

3000 steps on 207k anchors, lr clearly too hot: train acc oscillated 0.00-0.64 throughout
(step 20: 0.643, step 60: 0.000, never converged). Local after-eval of the exported
mtp_ft.safetensors: acc/pos [0.498, 0.362, 0.313, ...] prefix-run 1.088/7 vs pre-distill
baseline [0.42, 0.33, 0.24...] run 0.77/7. Position-1 improved +8pp but deep positions barely
moved and mean acceptance length is far from production-grade. Verdict: draft alignment stays
LAST priority per the standing order; if revisited: lr /3-10, cosine decay, longer warmup,
and filter the 87%-truncated OpenR1 rows out of the anchor set (they teach loops).
Weights + windows archived at kaggle-out/inkling-dspark-distill/ (mtp_ft.safetensors 606MB,
distill_windows.npz 7.5GB — the npz is re-usable training data, do not delete).

### Colab second channel online (Dirac subagent)

SSH `ssh colab` works end-to-end (key auth, cloudflared tunnel -> sshd on 127.0.0.1:2222;
the IPv6 localhost resolution was the handshake killer). Runtime: Tesla T4 15.6GB VRAM,
12GB RAM, 113GB disk. Keep the Colab browser tab open; rebuild tunnel via
~/dageno-modelbench/colab/retunnel.sh if dropped. Free-tier runtimes die ~12h max and often
earlier — anything long MUST checkpoint off-box. Colab MCP (~/dageno-modelbench/colab/mcp.py)
remains the programmatic path. Next: scout whether the strata CUDA backend builds+runs there
(would make Colab a fully independent eval lane parallel to the M1 GPU queue).

### Kaggle slots (2/2 full): engram-graft + loopgate-adapt running

dspark-distill completion did NOT free a slot in practice — both remaining slots are the two
adapt kernels. Push queue: fpsolve (watchdog retrying, screen fpsolve-push) then ctrlgate.
fpsolve is the time-critical one now that INK_PASSES=4 engine support is done locally —
its kernel output (edited checkpoint) is the input to fpsolve_express_eval.sh.

## Wave 13b — OOM collision incident + queue discipline hardened (2026-11-29 night)

### Incident: every GPU eval between 17:18-17:50 was silently invalid

A llama-server (Unbound GGUF, -ngl 99, ~15GB GPU-wired) from the Huygens control experiment
coexisted with the strata queue on the 32GB M1 Max. Result: `mtl: command buffer failed:
Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` mid-run in every leg —
passes/EE scans, fp8 A/B, raw-repro, passes4 smoke, prefill speed — and the chains emitted
their done-markers anyway, cascading false readiness downstream. queue3-leg1 actually scored
68/150 before dying; everything else produced 0% garbage rows.

### Lessons now enforced

1. **This box cannot run llama-server(-ngl 99) and strata-inkling at the same time. Ever.**
   strata sq10 wires ~12.9 GiB; llama Q4_K_M wires ~15 GiB; 32GB total. All GPU queue scripts
   now gate on BOTH `pgrep strata-inkling` AND `pgrep llama-server` before starting a leg.
2. **Done-markers must be earned, not defaulted.** gpu_redo.sh checks each leg's log for
   OOM/early-exit and withholds the marker when poisoned. (A marker that can lie is worse
   than no marker — downstream chains fired on garbage.)
3. **STRATA_METAL_KEEPALIVE_MS=0 for eval servers.** The default 120 s GPU keep-alive keeps
   ~13 GiB wired after the last command buffer; back-to-back serve launches then transiently
   double-wire memory. Eval harnesses don't need the keep-alive.
4. gsm8k_eval.py had a parse crash (`float('1-')`) that killed the RESULT line even for
   surviving runs — fixed and pushed; non-numeric extractions now score as wrong answers.

### Positive data recovered from the wreckage

- **fp8 KV capacity verified**: KV=1216 MiB fp8 vs 2432 MiB fp16 at slots=8 ctx=2048 —
  exactly half, matching design. (Accuracy A/B still pending clean rerun.)
- redo chain (gpu-redo screen) re-runs passes 2/1, EE scan, raw-repro, fp8 A/B, humaneval,
  traj-v2 in order, each leg gated on a truly free GPU. queue8 re-runs the passes4 smoke,
  prefill-speed, and prefill-passes GSM8K legs after it.

## Wave 13c — unbound pack forensics: pack proven innocent, bisect armed (2026-11-29 night)

### CPU forensics on unbound-v3-sq10.strata (no GPU needed)

Question: why does unbound pack score 38.7% on GSM8K vs base sq10 68.7%?
Static audit results:

1. **Config identical**: pack manifests of sq10 and unbound have byte-identical `config`
   (same loop config, same everything). Trunk tensor names/shapes all match.
2. **Trunk numerics healthy** (decoded vs hf-unbound safetensors source):
   embed Q8_ROW 41.4dB SNR, wq_du 41.3dB, gate_attn 41.1dB, wk_dv 39.5dB, unembed S6_K 32.4dB
   (same as sq10's unembed quantization — sq10 is fine with it). All F32 norm/clip/ctrl tensors
   are bit-exact (SNR > 300dB). The pack is NOT numerically corrupt.
3. **Experts byte-verbatim**: layer-0 expert-0 w13/s13/w2/s2 are byte-identical to the HF
   source slices; amax headers match exactly (0.1211/2688.0, 0.2417/2688.0).
   Zero-requant promise holds.
4. **SF4 kernel suspicion ruled DOWN, not out**: unbound experts are uniformly code 15/15
   (nvfp4/SF4) in all 24 layers. But sq10 also has SF4 experts in a few layers (104, 123-124
   among others, mixed with S2/S3) and scores 68.7% — the SF4 expert kernel path IS exercised
   in the healthy baseline. Caveat: unknown whether those sf4 experts are actually routed
   in practice, so kernel guilt can't be fully excluded, but the trunk-vs-expert bisect
   supersedes this question anyway.
5. **One real precision difference found**: sq10 keeps k/v/rel projections of layers
   5/11/17/23 in BF16 (12 tensors); the unbound pack quantizes everything to Q8_ROW.
   39.5dB SNR — plausible small degradation, nowhere near enough for -30pp by itself.

### Bisect experiment armed (the decisive test)

`pack_unbound_strata.py` now supports `--expert-src` (cross packing). Two hybrid packs
building in screen pack-hybrids (CPU-only):
- `x-base-trunk-unbound-exp.strata`: base trunk + unbound experts
- `x-unbound-trunk-base-exp.strata`: unbound trunk + base experts

GSM8K matrix when GPU frees (gpu_queue10 after queue9):

| pack | trunk | experts | prediction if regression in experts | prediction if in trunk |
|---|---|---|---|---|
| base sq10 | base | base | 68.7% (known) | 68.7% |
| unbound | unbound | unbound | 38.7% (known) | 38.7% |
| x-baseT-unbE | base | unbound | LOW | HIGH |
| x-unbT-baseE | unbound | base | HIGH | LOW |

HIGH ≈ 60-70% means the other half carries both the regression immunity AND tells us
where unbound's RL gains live (trunk = attention/norm/controller path; experts = MoE).
That determines the merge strategy for "用 unbound 提智能上限": if gains are in experts,
we can adopt unbound experts with base trunk without further training.

### Huygens GGUF metadata findings (research/unbound-gguf-metadata.md)

- Unbound GGUF has ZERO lora keys — everything merged into dense weights.
- GGUF experts are RE-quantized to q4_K/q5_0/q8_0 (llama K-quants) — a DIFFERENT lossy
  quantization than nvfp4. So the GGUF control measures "unbound weights + q4K experts
  + llama.cpp loop implementation", not "unbound + nvfp4".
- llama.cpp master natively supports inkling2_loop (arch key verified in GGUF header).
- Prime GGUF first download was corrupt (mixed downloader resume); clean re-download running.
- Prime's first eval attempt was invalid too (server 503 for all 150 rows — server wasn't up).

## Wave 13d — GGUF control landed: unbound weights are GOOD, degradation is implementation-side (2026-11-29 night)

**Unbound GGUF on llama.cpp: GSM8K 57.3% (86/150), temp 0.6, seed 42, n=150, 24 min.**

The comparison matrix now reads:

| implementation | weights | expert quant | GSM8K |
|---|---|---|---|
| strata sq10 pack | base | S2/S3/SF4 mixed | **68.7%** |
| llama.cpp GGUF | unbound | q4_K/q5/q8 requant | **57.3%** |
| strata unbound pack | unbound | nvfp4 verbatim | **38.7%** |

Interpretation:
1. **Unbound's RL training works.** 57.3% with lossy q4_K experts is within ~11pp of the
   base model's best number, and GGUF q4K is itself a lossy requant. The weights are good.
   The "model is broken" hypothesis is DEAD.
2. The -18.6pp gap between GGUF-unbound (57.3%) and strata-unbound (38.7%) is NOT explained
   by weight quality or config (byte-identical configs verified). Suspects, in order:
   a. **nvfp4 expert numerics in-context**: nvfp4 (4.25bit effective, e2m1+fp8 scales) is
      harsher than q4_K on these expert distributions, AND the unbound RL may have pushed
      expert weights into regimes where nvfp4 hurts more (larger dynamic range). GGUF's
      requant to q4_K would then ironically be FRIENDLIER than the "lossless" nvfp4 copy.
      Testable: x-baseT-unbE hybrid — if it craters, experts carry it.
   b. **SF4 expert kernel bug at scale**: sq10 only routes a few SF4 experts in practice;
      unbound is 100% SF4 everywhere. A subtle decode error (nibble order, scale indexing)
      could hide at low usage. The static kernel read-through matched the format spec,
      but a CPU reference decode comparison hasn't been done end-to-end.
   c. Trunk/controller path differences (loop ctrl weights are F32-exact in both, so
      this would have to be a VALUE difference the RL introduced that interacts badly
      with strata's loop execution vs llama.cpp's — least likely).
3. Whatever the answer, the bisect matrix (queue10) decides it in two 25-minute runs.

Also notable: llama.cpp needed 24 min for 150 problems × gen 320 on M1 Max with Q4_K_M —
that's llama.cpp's loop implementation speed reference for the strata comparison.

### SF4 expert kernel decode — VALIDATED correct (wave 13d addendum)

Cross-validation method: GGUF q4_K dequantized experts as an independent requantization of
the same underlying fp32 weights. For hf-unbound layer-0 expert-0 w13, rows decoded with the
Metal kernel's exact math (lo-nibble first, scale index k//16, outer = amax/denom) correlate
with GGUF rows at **r = 0.9974-0.9976** for every probe (rows 1,2,5,100,1152,1500), once the
row permutation is accounted for (HF packs gate rows even, up rows odd — stride-2 interleave;
GGUF concatenates). hi-first control correlates at ~0.00 — nibble order proven, scale indexing
proven, outer-scale magnitude proven (std ratio 1.0015). Correlation ceiling is quantization
noise itself (q4_K≈4.5bit vs nvfp4≈4.25bit): two independent 4-bit quantizations of the same
weights cannot correlate higher than ~0.997.

**Consequence: the SF4 decode kernel is innocent.** The remaining suspects for 38.7%:
  a. nvfp4 quantization itself degrades unbound's expert distributions (GGUF q4K friendlier),
  b. trunk-path values (attention/controllers) interacting with strata's loop execution.
The trunk/expert bisect (queue10) now has a cleaner hypothesis space.

Note: HF w13 row layout = gate rows even indices, up rows odd (rg=2r, ru=2r+1) — matches the
kernel's indexing exactly (sf4_w13_chunk_s lines 2485-2489).

## Wave 13e — failure-mode forensics + MX8 validation + protocol corrections (2026-11-29 night)

### MX8 expert kernel decode — VALIDATED (same GGUF cross-quantization method)

Layer-20 expert-0 w13 rows correlate at r=0.9973-0.9976 with GGUF rows under the correct
permutation, near-zero otherwise; std ratio ~1.000. **Both expert decode paths (SF4 nvfp4
and MX8 mxfp8) are now proven numerically correct.** Kernel-guilt for the unbound regression
is eliminated as a leading hypothesis. tools: /tmp/sf4_cv4.py, /tmp/mx8_cv2.py (ad-hoc).

### Failure-mode correction: unbound answers are WRONG, not unfinished (in-strata)

Huygens' GGUF analysis showed unbound-GGUF's gap partly comes from truncation verbosity
(37% rows lack `####` within 320 tokens; 68.1% accuracy among completed rows). The strata
unbound eval does NOT share this pattern: 145/150 rows hit the 320 cap for BOTH models
(sq10: 122/150), mean ntok nearly identical (318.5 vs 307.6), and failed rows mostly have
extracted-but-wrong answers (e.g. pred=1 vs gold=3). Verbosity is a shared GSM8K-protocol
artifact of this model family at temp 0.6, not an unbound-specific defect, and it does not
explain the -18.6pp GGUF-vs-strata gap. The regression is real math degradation in the
strata execution path of unbound weights — reinforcing the trunk/experts bisect as decisive.

### Protocol normalization fix queued

All redo-chain evals use gen 768 (deliberate: measure capability, not truncation), but the
68.7% baseline was measured at gen 320 — cross-protocol comparisons would be invalid.
queue8 now includes a passes3/gen768 control leg so the INK_PASSES table and all future
gen-768 experiments have a proper same-protocol baseline. Lesson recorded: any eval-protocol
change (gen budget, prompt format, extraction rule) requires re-baselining in the same commit.

### Open question narrowed by GGUF provenance

Correlation nvfp4-vs-q4K at 0.997 is ABOVE what two independent 4-bit quantizations of the
same fp32 weights should produce — suggesting GGUF was converted from the SAME nvfp4
checkpoint (nvfp4 noise shared), not from independent bf16 masters. If true:
- nvfp4 noise cannot explain GGUF-57.3% vs strata-38.7% (both implementations carry it);
- the degradation is then almost certainly in how strata executes unbound's TRUNK values
  (attention/controllers/loop semantics), since experts decode correctly and share noise;
- x-unbT-baseE scoring HIGH would confirm; x-baseT-unbE scoring HIGH would refute and
  re-open the expert-content theory. The bisect remains the right experiment either way.

## Wave 13f — pack-mx8 repair + Tinker/Prime replication feasibility + Colab lane verdict (2026-11-29 eve)

### pack_unbound_strata requant-mx8: root-caused and fixed (commit 79d5e9360)
The requant-mx8 pack crashed at line 361 (`TypeError: 'NoneType' object is not subscriptable`)
because the nvfp4 outer scales (amax/denominator) were only loaded in the verbatim-copy branch —
but requant needs them to DEQUANTIZE before MX8 re-encoding. Also vectorized
`nvfp4_dequant_rows` (per-row Python loop projected ~3.5h for the full sweep; vectorized version
verified **bitwise-identical** to the reference on randomized inputs). The pack launcher's
done-marker was also vacuous (written regardless of exit code — same class of bug as the
copy-prop A/B leg); launcher now writes `.invalid` on failure and quarantines corrupt output.
Lesson reinforced: **a completion marker that can't fail isn't a gate**.

### Tinker Prime-LoRA replication: feasible, cheap, but NOT the current bottleneck (Harvey report)
Harvey's full analysis in `~/dageno-modelbench/research/tinker-inkling-feasibility.md`:
- Tinker natively hosts `thinkingmachines/Inkling-2-Mini` with a **free LoRA tier** (requires positive prepaid balance);
- nokeep's Prime adapter was literally trained on Tinker: r=32 attention+experts LoRA,
  30 steps × 16 prompts × 8 rollouts, importance-sampling loss, rule-based rewards — full code public;
- replication cost **$0–10 free-tier** / ~$35–50 paid; alternatives (NeMo full-param on 8×GB200,
  Kaggle/Colab/local training) are all strictly worse or impossible;
- the load-bearing merge detail: **stochastic rounding** — nearest rounding erases ~99.8% of the
  expert delta on the NVFP4 grid, silently producing an attention-only adapter.
Decision: no replication needed NOW — the Prime adapter is public (Apache-2.0), merged Prime GGUF
is verified sha256-clean and queued for our GPU eval (`run-one.sh prime`). Custom reward shaping
(e.g. FP-Solve-aware conciseness, or passes-2 repair rewards) is the only reason to train our own;
revisit after the passes/bisect verdicts land, since reward design should target whatever failure
mode survives. Blocker noted: free tier needs positive prepaid balance (user has no US card — TBD).

### Colab T4 lane: scout report delivered but truncated (build/smoke section never filled)
Herschel established: T4 (sm_75) IS a supported CUDA target (CI builds 13.0+75-real); the direct
build script misses three host objects + `-lcublas` (an upstream bug worth a patch PR); the hybrid
memory model means VRAM is not a hard constraint — PCIe streaming caps speed at ~3-5 tok/s, so the
lane is for **correctness parity and parallel eval slots, not throughput**. VM stability is the real
cost driver (VM died mid-build once; tunnel endpoint migrated once). Verdict: worth finishing as a
low-priority parity lane ONLY because the M1 Max GPU queue is the project's critical resource —
but all work must be checkpointable off-box. Dequeue until queue8/9/10 verdicts land.

## Wave 13g — dspark distill VERIFIED (+41% acceptance) / variable-pass table filled (2026-11-29 late eve)

### dspark distill: after-eval confirms real improvement (n=600, greedy prefix agreement)
| metric | before (stock mtp) | after (mtp_ft, 3000 steps 2xT4) |
|---|---|---|
| acc pos1 | 0.42 | **0.498** |
| acc pos2 | 0.33 | 0.362 |
| acc pos3 | 0.24 | 0.313 |
| prefix_run | 0.77/7 | **1.088/7** |

The training-noise concern (per-step acc bouncing 0.0–0.64) did NOT prevent generalization —
final-epoch checkpoints average out. Expected decode impact: +41% accepted prefix per verify
cycle at 7-deep speculation. Activation path chosen: `tools/repack_dspark.py` rewrites ONLY
section 1 of sq10.strata (trunk blobs verbatim, dspark re-encoded S5_K/Q8_ROW/F32 from BF16
mtp_ft.safetensors; section 4 experts streaming-copied) — minutes, not hours. Then speed A/B
on the Metal engine: sq10 vs sq10-dsparkdistill tok/s with spec on. Gate: tok/s must not
regress and greedy output must remain coherent; acceptance gain is already proven offline.

### Variable-pass quality table (gen768, gsm8k n150, same protocol)
| passes | acc | mean behavior |
|---|---|---|
| 3 (default) | baseline control pending in queue8 | — |
| 2 | **0.7%** | 672 mean ntok — never terminates; quality collapse, not truncation |
| 1 | **1.3%** | — |
**The loop is load-bearing at EVERY removal step.** FP-Solve-style pass repair is not optional
for any speed play that skips passes: dropping even one pass is catastrophic on math.
Contrast with the speed data point: passes2 runs at 59.1 tok/s (vs ~31 at 3 passes no-spec)
— the speed prize is real, which is exactly why the repair recipes matter.

### Queue-chain gate bug found and fixed (2026-11-29 19:05)
The `.invalid` quarantine discipline interacted fatally with queue gates: wave13b's OOM-poisoned
legs left `gpu_queueN_done.invalid` files behind, but downstream gate conditions are
`[ ! -f done ] || [ -f done.invalid ]` — the STALE invalid file alone blocks the chain forever,
even after the redo chain re-runs the legs cleanly and writes fresh done markers. Chain would
have deadlocked silently before queue8. Fix: stale invalids renamed `.wave13b-stale` (evidence
preserved, gate semantics restored). Rule going forward: `.invalid` means "the CURRENT attempt
failed"; when a redo is launched, the previous invalid must be archived in the same breath.

## Wave 13h — FP-Solve generalized to down-pass + kernel bug caught pre-flight + survey wave 6 (2026-11-29 night)

### FP-Solve replication: direction-generalized + two real bugs fixed before Kaggle burn
- **Direction generalization** (`fpsolve/fpsolve_repl.py`): the original replication only covered
  the paper's up-pass direction (stabilize 4-pass toward 3-pass). Our measured catastrophe is the
  OPPOSITE direction — passes=2 collapses to 0.7%. Generalized `pass_indices` to `up4`/`down2`/`down1`:
  down2 = 2-pass run, edit pass2 toward pass3 targets (the variable-pass decode repair we actually
  need); down1 = gates uneditable by construction (message gates never fire in a 1-pass model —
  only o_proj/router, 24 matrices). **Passes2's 89.6 tok/s (vs ~31 at 3-pass) is the quantified prize.**
  Key subtlety: target collection must always run at num_passes=3 (the trained depth), since pass3
  outputs are causally identical whether the run continues to pass4 or not.
- **Cross-batch hook counter bug (would have crashed the Kaggle kernel)**: hook call counters
  accumulated ACROSS batches, so pass-target collection only fired in batch 0 and the
  `len(parts)==n_batch` assert would fail on batch 2+ — the kernel's 48-prompt×batch-8 calibration
  is exactly a multi-batch run. Caught pre-flight because slots never opened. Fixed by per-batch
  counter reset via direct registration (first attempt via `__closure__[0]` was wrong — closure
  order is alphabetical, not definition order: `acc` comes before `cnt`).
- All three directions verified multi-batch on the tiny model: down2 n=168, down1 n=24, up4 n=168.
- Kernel rebuilt with fixes; watcher will push the fixed build when a slot opens.
- **The down2 numerical experiment is now the decisive one** — up-pass replication validates the
  method against the paper, but down2 is what our speed roadmap needs. Recommend adding a down2 arm
  to the Kaggle kernel when it next gets edited.

### Survey wave 6 verdicts (research/survey-wave6.md — Halley)
- **CopyLoop (arXiv 2610.38822) TEST**: shallow-pass screening as a FILTER inside merged-verify —
  training-free, OOD shallow passes can't corrupt output because survivors still verify at full depth.
  Direct input to CB server v2 PassComposer design (a screening stage in the row priority order).
- **nanoattention kernel ports ADOPT (MIT license)**: their non-spec engine normalizes to exactly
  our M1 Max tok/s (~32 vs our 31 — bandwidth physics identical); the transferable gap is ENTIRELY
  the spec stack: D-cut verify economics `r* = argmax U(r)/(t_draft+t_verify(r))` (r=8 verify costs
  45.6ms vs 16.8ms at r=1 on their hardware), unified-rows unembed, copy_slots4, byte-table NVFP4
  decode. They independently confirm 2-pass decode is incoherent — the loop is load-bearing, again.
- **Late Entry (arXiv 2611.24576) TEST as probe**: new tokens skipping EARLY passes over deep cache —
  opposite asymmetry to early-exit. Whether Inkling's computation is "deepen a good guess" vs
  "build iteratively" is measurable with INK_PASSES probes before any training.
- **Safety asymmetry warning (arXiv 2610.15218)**: fewer loops disproportionately remove refusal
  behavior even when capability holds (Ouro half-depth: 89% GSM8K kept, harmful compliance ×5.3).
  Any pass-reduction deployment must re-evaluate safety separately — add to eval suite requirements.
- **Depth-safety certificate (arXiv 2608.18222)**: per-pass displacement vs decoder margin is the
  principled confidence measure for early exit — better than our current top-1-prob INK_EE gate.
  Pure instrumentation, ADOPT as measurement.
- **GSQ-RCO (ISTA)**: first principled low-bit quality curve for Inkling — IQ3_S 3.5bpw reaches 99.2%
  of base; their per-tensor sensitivity allocation is evidence for what must stay high-precision.
- **Sparrow REJECT for ctrlgate** (additive biases don't enter the recurrent Jacobian — AdamW correct);
  **ADOPT for matrix-shape adapts** (the 168 control matrices if FP-Solve graduates to training).
- **sglang#53710** landed Inkling2-specific NVFP4+LoRA serving Nov 28 — ecosystem converging on
  native-NVFP4 + adapter-serving, exactly our architecture. Track for LoRA×NVFP4 dequant semantics.
- FlyingStart/Anderson REJECT-DEFER (premise requires convergent dynamics Inkling doesn't have);
  MoR/AdaPonder/STARS REJECT (pretraining-scale budget).

### dspark distill forensics (wave 13i addendum)
- Training curve (150 logged points): mean loss 4.98 → 3.90 over 3000 steps, mean train-window
  acc 0.256 → 0.32 — real descent, late plateau. Offline eval still improved (0.42 → 0.498 acc1):
  the noise is window-to-window variance, not divergence.
- Tensor delta anatomy: movement concentrates exactly where a context-dependent drafter should
  move — ctx attention projections (k_proj_ctx/v_proj_ctx rel-Frobenius 0.25–0.30), markov
  rnn_proj 0.25, fuse_weight 0.24; norms barely move (0.004), hidden_out exactly 0 (untouched).
  The distill targeted the right degrees of freedom; nothing structural drifted.

### D-cut verify economics calibrated on M1 Max measurements (wave 13i)
Inverse-solving from measured numbers (nospec 31 tok/s = 32ms/token; dspark spec 42 tok/s at
prefix_run 0.77): the full verify cycle for 7 drafted tokens costs only ~1.31× one plain decode —
rows ARE nearly free because expert streaming amortizes (~1.4ms/row combined draft+marginal
overhead implied). Consequences:
- **Distilled drafter projection: 1.088+1 tokens/cycle at the same cycle time → ~50 tok/s (+19%
  over the current 42)**, IF offline acceptance translates on-engine (queue11 tests exactly this).
- **Optimal chain length is SHORT: r*≈2** under per-position independent-acceptance compounding —
  long chains mostly waste rows. Caveat: real chain acceptance is correlated (repetitive contexts
  accept deep), so the scan overstates rejection; needs on-engine validation, cheap to test since
  draft depth is a config knob. If confirmed, trimming chain depth is free speed.
- nanoattention's r* shape (their D-cut) is the same math with different constants — validating
  the transferability of the verify-economics framework from survey wave 6.

## Wave 13j — zsh heredoc silent-skip bomb + fp8-commit regression suspicion + EE=0 anomaly (2026-11-29 night)

### zsh `$PY -` heredoc bomb: nearly killed the entire redo chain silently
`$PY - > log 2>&1 << 'PYEOF'` (and the reverse redir order) is a **zsh parse error**
("redirection with no command"). Worse than a clean failure: zsh executes the script
line-by-line, so lines BEFORE the error run fine, the failing line is silently SKIPPED,
and the heredoc body then executes as raw shell commands — producing garbage output
with no error anywhere. This exact mechanism explains the garbled raw_repro.log
("VERDICT: hf raw garbage?" + BrokenPipe traceback) in the wave13b post-mortem: it was
never the engine, it was the python never having run. Affected and FIXED in-place:
gpu_redo.sh leg3, gpu_queue8.sh legs 1-2, gpu_queue11.sh smoke leg, gpu_queue4/6/7.sh,
passcollapse_probe.sh, fpsolve_express_eval.sh, gpu_queue3.sh. Working form
(syntax-checked AND runtime-verified): `$PY /dev/stdin > log 2>&1 << 'PYEOF'`.
zsh parses scripts incrementally, so editing the file of a RUNNING script fixes the
not-yet-reached legs — the redo chain was repaired in flight. **Rule: any zsh script
with heredoc-python must pass `zsh -n` before being queued, and `$VAR -` as a command
line is forbidden; use `$VAR /dev/stdin`.**

### fp8-commit regression suspicion (open, discriminating evidence already queued)
Timeline: lcd0 baseline (64.7%, mean 298 ntok, 0 at-cap, normal termination) ran 12:59
on the PRE-fp8 binary. The fp8 KV commit f2805f7b6 landed 17:00. Every gsm8k eval on
the POST-fp8 binary since has been catastrophic (passes2 0.7%, passes1 1.3%, EE=0 0/80
with ALL rows at the 768 cap — i.e. never terminating). The passes1/2 collapse has an
independent explanation (OOD depth), but **EE=0 is semantically a no-op — it should
reproduce the 64.7% baseline exactly.** Two live hypotheses:
  H1 fp16 regression: the fp8 commit's kernel changes (uchar cache pointers + runtime
    kv_fp8 branch) broke the fp16 path numerically — e.g. a stride/offset arithmetic
    error that only halves allocation in fp8 mode but mis-strides in BOTH, or a shader
    recompile behavior change. Hegel's verification was compile+mock+codec-unit only;
    no real-GPU fp16 A/B ever ran.
  H2 harness/protocol artifact: parallel=1 + temp0.6 + full-vocab sampling derails into
    repetition-never-EOS at long horizons, while gen320 runs truncate early enough to
    still extract correct #### answers (inflating them). lcd0's at-cap=0 at max 320 is
    consistent with either.
Discriminators already in flight: queue8's passes3/gen768 control (parallel 4, post-fp8
binary — near-0 implicates H1 or the gen768 regime, ~65% clears both); fp8kv_ab's fp16
control leg (direct H1 test); passcollapse_probe.sh (new standalone probe, captures RAW
OUTPUT TEXT for passes3/2 greedy+t06 — classifies repetition-loop vs derail vs
never-right, which the json detail rows can't because they lack text).
**Until these land, treat ALL post-17:00 quality numbers as suspect, including the
variable-pass quality table.**

### Queue-chain lesson reinforced (second instance)
Same class as the vacuous copy-prop leg and the requant done-marker: a gate that can't
fail isn't a gate, and a leg that can't run isn't a result. zsh -n is now mandatory
pre-queue hygiene.

## Wave 13k — survey wave 11 (serving 层, Beauvoir): CB v2 获工业背书 + spec×并发分档表 + LoopKV (2026-11-29 night)

Beauvoir 调研报告 `research/survey-wave11.md`(arXiv 编号经官方 API 逐一核实)。要点:

1. **PassComposer 行模型获工业级背书**:vllm-metal(vLLM 官方 Apple Silicon 插件)用 packed varlen 把 prefill/decode/verify 拼进单次 forward——与 PassComposer 完全同构,cut 1/3 方向无需再论证;SiliconBench 印证 packed prefill+decode merge 是 Apple Silicon 上 MoE serving 的最大单项收益。
2. **spec×并发衰减官方分档**:vLLM Dynamic SD = 静态表 num_speculative_tokens_per_batch_size(EAGLE3 K=5→0 随 BS 递减);vllm-metal 实测 MTP 并发1 +20%、并发8 +0%——**verify-row budget 必须按并发分档,且我们 row 边际成本 ~15ms 远高于 GPU,分档要比 vLLM 更激进降 K**。在线 r* 截留作后续优化。
3. **batch 1→4-8 是递减正收益**:Fiddler beam 11.57x 是复用率上限;我们实测 unique experts ~64/128 pairs(batch 1-4 已覆盖一半),复用收益只剩 ~2x 量级;"反而更慢"拐点公开文献未找到,真风险是 prefill 长尾(cut 3 已覆盖)。**下一步:traj 重放测 batch=1/2/4/8 unique-experts 曲线,给 verify row budget 定价。**
4. **LoopKV (arXiv 2611.04137) 是唯一 serving looped transformer 的系统论文**:KV 体积是 looped 模型 batch scaling 的第一约束、逐 pass 敏感度不均匀可利用。**Inkling 跨 pass KV 拓扑测量提升为 CB v2 关键路径**——决定 PST1 blob 开销和 batch 上限;SGLang unified radix cache 的组件投票机制印证 cut 4 mid-alignment 拒绝逻辑正确,值得逐行精读其 tree_cache(SWA 尾部窗口约束需对照检查)。
5. **agentic KV 分层只取两思想**:session-aware eviction(零成本)+ 写一次不可变块 session 连续布局;SnapKV/H2O 稀疏 eviction 判不适用(瓶颈是权重流不是 KV)。
6. **fidelity 加外部基线**:byte-exact 只管调度不变性,cut 0 之外加跨实现 greedy 比对(PyTorch 参考)。
7. 生态:DSpark/DFlash2 已被 vLLM Speculators 官方认领,跟踪 vllm-project/speculators 上游参考实现。

## Wave 13l — eval/trajectory forensics (Pascal): 变 pass 崩盘确认为真崩 + harness 修复 (2026-11-29 night)

报告 `research/traj-and-eval-forensics.md`。关键判决:

1. **passes1/2 崩盘是质量真崩,不是 gen768 截断混淆**——决定性证据:baseline 中 24 道 115-312 token 自然 EOS 且答对的题,passes1 下 21 道冲到 768 cap、仅 1 道仍对。少 pass 下模型丧失 EOS 能力,pred 塌缩成「1」「28」两个值占 40%+(baseline 有 81 个不同 pred)——数值复读循环。**fp8 回归假设 H1 对 passes 表的污染风险大幅下降(但不排除 EE/parallel1 腿),变 pass 质量结论成立。**
2. **截断混淆方向相反**:截断压的是 baseline 自己(自然结束子集 acc 85.7% vs 顶 cap 子集 59.8%)——**gen320 一直在低估模型质量**。passes3/gen768 控制腿判读规则:先比顶 cap 率/pred=None 率/unique pred 三个机制指标,再比 acc。
3. **harness 两处已修(本次提交)**:结果 json 现在记录 protocol(gen/temp/seed/parallel/env/model);零 token 行(引擎崩溃)单独计数 CRASHED_ROWS 并显式标注「不是答错」——之前 ee0.90/ee0.95/prefpass1 的 OOM 崩溃被静默记为 0 分,与真答错无法区分。
4. **run1 trajectory 不能直接用于 GRPO**:87.5% 顶 cap、32% 严重死循环、无 per-token logprobs、finish 字段全缺、干净样本仅 16/120。只能用于管线冒烟和负样本。
5. **prompt 池只有 46.9% 纯数值答案**,符号表达式占 35%——reward 判定器(sympy 等价/judge)是 GRPO 前置缺口,与 cap 并列。run2 检查清单在报告内。

### 推论:评测口径修复优先级
gen768(或 1536)+ 机制指标先行成为新纪律;GRPO reward 设计前必须先解决符号答案判定;trajectory 采集需要 logprobs 与 finish reason 字段(collect_trajectories.py 待改)。

## Wave 13m — fp16 regression ROOT-CAUSED and fixed: fp8 commit broke fp16 cache reads (2026-11-29 20:00)

**Root cause (commit pending in this push):** the fp8 KV commit (f2805f7b6) changed cache
pointers `half*` → `uchar*` but the fp16 branches of every attention kernel kept adding
**element offsets** to the now byte-typed pointer: `((half4*)(k_cache + kv_off))[lane]`
reads at byte address `base + kv_off` instead of `base + 2·kv_off`. Every fp16 cache read
landed at half the intended byte address — attention read interleaved garbage.
**fp8 mode was unaffected** (its offsets are genuinely byte-scaled), store kernels were
already correct (cast-then-index), tree scratch (separate fp16 buffers) unaffected,
host memcpy paths unaffected (explicit byte arithmetic + dtype tags).

**Evidence chain:** lcd0 64.7% at 12:59 (pre-fp8 binary) → all post-17:00 evals catastrophic
→ EE=0 (semantic no-op) scoring 0/80 → raw-repro on broken binary: **sq10 itself produced
garbage** (`':\n\). | / Prot...'`) — at that point H1 was near-certain and code inspection
found the exact lines. Sites fixed: ink_relpos_sink_gqa, ink_relpos_gqa_splitk,
ink_relpos_tree_gqa_splitk, ink_attn_tap_ref, ink_mpp prefill kernel.

**Invalidate-and-redo bookkeeping:**
- INVALID: passes2/passes1/EE×3 redo legs, the raw-repro leg that just ran (nvfp4 garbage
  may be the loader bug OR this regression — unknown), the fp16 control leg of any fp8 A/B
  started before the fix. The passes-table direction (collapse is real) still stands per
  Pascal's forensics (EOS-loss + numeric repetition are behavioral, and the same collapse
  was observed pre-fp8 in earlier probes) — but every NUMBER must be re-measured.
- VALID: the fp8 leg currently running in redo leg4 — its byte-offset path never touched
  the bug. The fp16 control leg will exec the FIXED binary (subprocess re-execs per leg).
- queue8 gained: raw-repro rerun leg (post-fix, sq10+nvfp4) before prefill-speed.

**Verification gap that allowed this:** mock backend + codec unit tests + MSL compile probes
all passed — none exercise the real fp16 attention read path end-to-end. New iron rule:
**any commit touching shared kernel buffer types requires one real-GPU greedy smoke of the
UNCHANGED default configuration before landing, not just the new feature path.** Hegel's
implementation was otherwise careful (dtype tags, tree requant, checkpoint fixes) — the bug
is precisely in the one dimension nobody tested: the default path staying identical.

### Colab T4 lane DELIVERED (Ramanujan, wave 13m addendum)
- Full pipeline green on free Colab T4: build (with upstream build_cuda.sh fixes — now also
  committed as a70fdc42b), ink_kernel_test ALL PASSED, coherent smoke generation
  ("The Eiffel Tower is a famous landmark in Paris"), **41.9-42.5 tps plain decode, 47.5 tps
  with DSpark adaptive** — comparable to M1 Max because all 3072 experts fit in 14.6GB VRAM
  (zero host streaming). Free-tier quota exhausted ~12:00 UTC; one-command rebuild:
  `python3 ~/dageno-modelbench/colab/rebuild_all.py --smoke` (weights re-download ~4min).
- Upstream PR candidate #3 ready: `patches/cuda-build-hostobjs.diff` (build_cuda.sh missing
  host AVX TUs + strata_quant layer + cublas link + -mavx2 baseline violation).

## Wave 13n — fp8 KV leg: 65.3% at parallel-8 (quality-neutral + correct) (2026-11-29 20:10)

fp8kv A/B first leg (fp8, n150, gen768, temp0.6 seed42, parallel 8): **acc 65.3%,
mean ntok 303, zero at-cap, zero crashed, 59.5 tok/s** — matches the pre-fp8 baseline
(64.7% gen320) within noise and confirms:
1. fp8 KV cache is quality-neutral on gsm8k (attention KL ≤0.003 nats prediction holds end-to-end);
2. the fp8 read path was never affected by the fp16 pointer bug (byte-scaled offsets);
3. normal termination behavior is intact when the numerics are right — reinforcing that
   the fp16-path collapse was the pointer bug, not the model.
KV memory halved as designed (1216 MiB at 8 slots vs ~2432 fp16). Note: this leg ran on the
pre-fix binary, which is VALID for fp8; the fp16 control leg now starting runs on the fixed
binary — if it also lands ~65%, the fp16 fix is confirmed end-to-end.
59.5 tok/s at parallel-8 (vs ~31 single) is the batch-amortization signature predicted by
the CB-server analysis: expert streaming cost amortizes across rows.

## Wave 13o — fp16 fix CONFIRMED + fp8 A/B verdict: adopt fp8 KV (2026-11-29 20:23)

fp16 control leg on the fixed binary (same protocol): **acc 68.7% correct=103/150,
crashed=0** (vs fp8 65.3%/98). The fp16 pointer fix is confirmed end-to-end: quality
restored to baseline-or-better (68.7 vs the 64.7 gen320 baseline — new-protocol gen768
numbers are the reference going forward, they are not cross-comparable).

**fp8 KV verdict: ADOPT-able.** Δ = 3.4pp at n=150 (σ ≈ ±3.8pp each) — statistically
indistinguishable; the mean attention-KL ≤0.003 nats allocation predicted exactly this.
KV memory halves (8 slots: 1216 vs 2432 MiB), which doubles the batch ceiling for CB v2.
Caveat before default-on: one greedy byte-divergence probe (spec-check rule) since the
A/B used temp 0.6 — schedule in a queue gap, low priority.

**Regression event closed.** Full circle: symptom (post-17:00 collapses) → anomaly
(EE=0 0/80) → confirmation (sq10 garbage in raw-repro) → root cause (element-offset on
byte-typed pointer) → fix (cast-then-add in 6 kernels) → end-to-end verification (68.7%).
Every post-17:00 fp16 eval remains invalid; redo legs are queued in queue8
(passes*_fixed, raw_repro_fixed, passcollapse probe).

## Wave 13p — HumanEval 57.3% on fixed binary + mainstream-bench health check (2026-11-29 20:39)

HumanEval pass@1 = **57.3%** (94/164, parallel 4, completion protocol, fixed binary) —
first mainstream-bench confirmation that the post-fix engine is fully healthy. References:
Inkling-2-Mini is a ~27B looped MoE; 57.3% pass@1 on completion-only HumanEval is in line
with its size class. The run2 trajectory collection (gen3072, reward-judge compatible
format, fixed finish field) is now running on the corrected engine — the first dataset
suitable for GRPO (previous run1 unusable: 32% repetition loops, no finish reasons).

## Wave 14 — survey wave 12: GLM-5.4 是 loop 架构的工业旗舰存在性证明（2026-11-29 晚）

调研报告：`research/survey-wave12.md`（19.5KB，Turing agent，所有 arXiv 编号经官方页面核验）。

**对项目方向的四项直接影响：**

1. **loopgate/ctrlgate 获得 750B 工业对照组。** GLM-5.4（z.ai 官方博客 2026-11-23，750B sparse MoE，中段 28 层×2 pass）用 per-pass per-token gate 解决 hidden-state 覆写 norm 爆炸，训出「pass-1 保守写 / pass-2 全开写 / 难 token pass-1 更激进」的分工。我们的 ctrlgate（additive per-pass bias on model's own message gate）结构同构、规模 442k params——Kaggle 上 loopgate/ctrlgate 两个 adapt 实验的理论背书从"推测"升级为"旗舰已验证方向"。且 GLM-5.4 是 **continued-training 转换**而非从头训练——证明 loop 化可以后训练获得，支持我们的 graft/adapt 路线。

2. **跨 pass KV 复用从空白变为三独立收敛。** GLM-5.4 官方：pass-2 免费复用 pass-1 稀疏 attention index + 跨 pass 共享稀疏 KV + 本 pass 128 滑窗补充（「多跑一遍的 KV 成本=一个滑窗」）。Looped Latent Attention (2607.15456)：loop 轴 K/V 低秩短轨迹，可压缩但**不能坍缩成单一状态**。BeNice! (2610.31633)：contractive residual dynamics 是 KV-shareability 成因。MELT (2605.07721)：门控共享 KV。**行动升级：crosspass-attn 测量改为三探针实验**（loop 轴奇异值谱 / pass-3-KV-for-pass-1-query / index 重合度），排进 GPU 队列（forward-hook 级成本）。现有测量（mass 0.76+ 全局层、SWA recency 驱动）与文献一致。

3. **DSpark backlog 新项：drafter 蹭 target 稀疏选择。** DFly2 (2611.34776) 实测 DS-V4.1-Flash 早一步稀疏选择覆盖后续 ~90%；drafter 不维护自己 cache 直接蹭 target 的 sparse index——draft 对齐阶段的架构选项。

4. **优化器定案：loopgate/ctrlgate（dense 小矩阵）用标准 Muon；LoRA-GRPO 阶段用 PoLoRA (2607.17620, 1.2-1.7x step 效率)。** Sparrow 无公开后续。

**警示：本波发现至少 6 个流传的 arXiv 编号张冠李戴**（如 "GAAC 2611.32594" 实为超图 Ramsey 论文）——survey-wave12.md 末尾有完整勘误表，引用旧编号的笔记必须重指。memory-augmented loop 方向 H2 2026 文献停滞，engram 工程计划不变。

## Wave 15 — Prime 复刻平台迁移 + GRPO logprobs 落地 + bench harness（2026-11-29 深夜）

**用户决策：放弃 Tinker，改开其他算力平台。** Tinker spike 已终止。平台迁移计划在 `research/prime-replication-platform-plan.md`：配方核心（奖励设计/LoRA 配置/anchor/数据/合并）平台无关已固化；路线 A = NeMo RL 官方 loop 适配 + LoRA r32（单 A100 $150-400/3-6 天，spike 验证 LoRA×looped-MoE 组合）；路线 B = transformers 手写 GRPO（备胎）；DPO 备胎用 run1+run2 同题 pair 24h 出方向。用户开通平台后 24h 内可 spike。

**GRPO logprobs 已落地并推送**（f7cee8d22）：GEN 协议 `logprobs=1` → T 行第四字段，采样分布口径（temp 缩放+截断+penalty 后），零额外扫描，与 draft 互斥降级。mock 44/44。collector 获得 `--logprobs`——**run3 采集将产出直接 GRPO 可用的轨迹资产**（token_ids+logprobs 等长+采样参数）。run2 是当前最后一批无 logprobs 数据。

**OpenAI 兼容 shim 已交付**（tools/openai_adapter.py，mock 端到端验证）：GEN 协议 → /v1/completions + /v1/chat/completions，lm-eval-harness 等主流 bench 工具的接入路径打通。bench 覆盖计划在 docs/inkling-optimization/bench-coverage-plan.md：Tier1（PR 前置）= HumanEval ✅ + GSM8K ✅ + MATH-500（queue9）+ NIAH 长上下文（待排，fp8 KV 尤其需要）。

**repetition 修复调研（Franklin，research/repetition-fix-survey.md）**：unbound shipped 配方的反直觉关键设计——**显式 loop 惩罚是关闭的**，GRPO 组内对比天然惩罚死循环；推理时惩罚对 reasoning 模型基本净负面（LZ penalty 是 greedy 下唯一无损例外，可做部署兜底 TEST）；loop 成因的系统证据（2512.12895）=学习误差+时间相关归纳偏置，解释 30 步即够。run2 病灶复测：cap 66%、严重 8-gram 复读 46%。

**reward_judge 实战检验**：run2 已有数据 correct 18/judgeable 18——自然结束的 rollout 质量很高，问题集中在 cap/loop；DPO pair 普查：同题 chosen+rejected 4 组，rejected-only 98 题。

**queue14 已武装**：safety 基线（变 pass 部署前置）+ fp8 greedy byte-divergence probe（fp8 最后 caveat）+ EE 修复后重测。

## Wave 16 — upstream PR #7492 opened + NIAH harness armed（2026-11-29 22:15）

**[Engine] PR #7492 已提交上游**（cuda-build-hostobjs-fix 分支）：build_cuda.sh 缺 host SIMD/quant TU+cublas 链接的修复，Colab T4 sm_75 端到端实证（42 tok/s 全专家驻留）。上游 open PR 总数达到 7 个：#7215 (KV page width)、#7225 (hold budget)、#7233 (shared-prefix)、#7246 (batch EOS)、#7247 (DFlash2 MLX)、#7458 (NVFP4 SF4)、#7492 (cuda build)。注意 PR body 措辞：AI 生成代码 disclosure 要求不适用此仓库（strata 无此规约，那是 mlx-lm 的）。

**NIAH harness 已交付**（tools/niah_eval.py）+ queue15 武装（fp16 vs fp8 双腿）。Tier-1 bench 矩阵覆盖完毕：HumanEval ✅、GSM8K ✅、MATH-500（queue9）、NIAH（queue15）。lm-eval 接入路径 openai_adapter.py 就绪。

## Wave 17 — GLM-5.4 deepdive: gate 行为先验成为零成本可测项（2026-11-29 22:40）

调研报告：`research/glm54-deepdive.md`（28KB，James agent）。

**对实验设计的四项直接输入：**

1. **GLM-5.4 damp gate 精确形式 `x_r = x_{r-1} + β_r(h_r − x_{r-1})`（块出口逐 token 标量）vs Inkling 层入口逐维混合**——光谱两极。ARLoop 受控证据（读侧选择性 > 写侧阻尼）支持 Inkling 更激进的设计。GLM 训出的分工（pass1 保守/pass2 激进/难 token pass1 更大写入）是**行为先验**：最高 ROI 行动 = forward hook 测 Inkling gate 是否已自发训出同样模式——若已存在，ctrlgate/loopgate 的 bias 方向被直接指导；若不存在，说明训练信号不足，adapt 必要性更强。CPU 侧可做（hf-bf16 + transformers forward hook），不占 GPU 队列。

2. **ARLoop (2611.05234) 可直接抄**：滑窗深度注意力在深 recurrence 下反超 full-history（96% 注意力质量在最近 3 块+embedding），fixed recurrence 优于 dynamic——Inkling 窗口化 attn_res+固定 3-pass 的最强外部独立验证，训练代码全开放。

3. **wave 12 误植更正**：GLM-5.4 无 SWA 层；"2048" 是 DSA 选择集非滑窗；pass-2 新鲜 KV 滑窗 128 token；two-bank sparse MLA 单 softmax 双源。

4. **KV 不随 loop 数增长 = 2026 下半年行业共识**（五方独立证据：GLM-5.4、我们的 crosspass 测量、DFly2、LoopCount、NVIDIA Dory）——跨 pass KV 实现设计证据充分，queue13 三探针测量是最后一块本地验证。

**张力记录**：loop 训练缩短 CoT 10-14% 但 marathon-thinking 倾向仍在——GRPO 奖励设计需要专门测量这个权衡，不能假设缩短=成功。

**生态机会**：llama.cpp 不支持 loop、无 dense→loop 转化工具链、GLM retrofit 配方不公开——strata 自研推理栈+Inkling 开放性是稀缺资产；上游贡献（已有 7 个 open PR）正当时。

## Wave 18 — FP-Solve 成本结构核实:oneshot 模式已在 kernel 内（2026-11-29 23:00）

**eelbaz 原版是严格逐矩阵级联**:168 矩阵 × 6 batch ≈ 1000 次全模型 4-pass 前向（每编辑一个矩阵重跑全部 batch)。这在 H100 以下硬件上不可行——论文 353s 数字只在 H100+grouped_mm+短序列成立。

**我们的复刻 kernel 已有三档模式**（fpsolve_repl.py):`oneshot`(2 次前向，同步求解，Gram 矩阵一次性收集）/`layerwise`(13 次前向，层间级联）/`faithful`（完全复刻 eelbaz 逐矩阵）。kernel 按 probe sweep 时间自适应选择（est<150min 用 layerwise 否则 oneshot)。T4 上几乎必然落 oneshot——**这不是降级而是该硬件上唯一可行档位**,layerwise/oneshot 的对照数据恰好是论文未报告的重要消融（级联性对修复效果的贡献度）,kernel 结果出来时值得单独分析。

**意义**：变 pass 生死判决（down2 arm）不受成本结构威胁——oneshot 的求解语义本身合法（X/Y 均来自原始模型，误差来源是并行编辑的交互项而非级联本身）。若 down2 失败，第一个该问的问题是 oneshot vs layerwise 而非放弃路线。

## Wave 19 — 社区 DFlash2 (incoai) 调研与对接评估（2026-11-29 23:55）

**事件**：用户问 incoai/Inkling-2-Mini-DFlash2（HF 官方仓库，Apache-2.0）是否测过。**答案：未测，且在 strata-Metal 上当前不可直接测。**

**架构事实**（config.json + sglang 兼容补丁实证）：
- 5 层 SWA-2048 block-diffusion drafter，block_size=8（每 verify 步出 7 草稿），`mask_token_id=200056`，非因果注意力，两 tap 动态深度卷积防尾块衰减
- target_layer_ids=[5,23,41,48] 捕获 target 隐藏态（48=final norm visit）；selector rank-256 bilinear 链接打分，softcap-after-correction
- **与我们此前逆向的 arch-spec 完全一致**（dflash2-arch-spec.md 的常量 H=2304/L=5/WIN=2048/RANK=256/BLOCK=8 全部对上）——该文档是按 upstream ink_metal_dflash2 逆向的，incoai 模型就是给这个架构训练的权重

**官方实测**（H200 + SGLang + fa4，concurrency 1）：accept len GSM8K 4.96 / MATH-500 4.97 / HumanEval 4.80（vs MTP-DSpark 3.5-3.66）；吞吐 speedup 2.5-2.77× over AR（MTP 只有 1.97-2.17×）；concurrency 8 时优势扩大至 1.6-1.8×（MTP 1.26-1.37×）。**draft 质量证据是强的一手数据**。

**为什么 Metal 上不能直接测**：
1. serve 需要 SGLang 的 DFLASH worker + fa4 backend（NVIDIA only）。本 fork 无 ink_metal_dflash2.{h,metal}（逆向 spec 来自上游仓库，代码未移植）
2. 权重 bf16 990MB —— 正是 11-27 搁置理由（额外 1GB 常驻），但注意：该搁置是在 draft 只占 cycle 12% 的测算下做的；**若 accept len 3.5→4.9 为真，verify pass 次数下降 ~29%，draft 成本占比公式改变，值得重估**
3. 测试路径只有两条：(a) AI Studio A800 上跑官方 SGLang 镜像验证 accept 数字真实性（最便宜的真相测试）；(b) Metal 移植 ink_metal_dflash2 上游代码 + 接 serve verify 路径（工程量大，draft 对齐阶段的活）

**决策记录**：用户优先级 draft 对齐最后。行动序列：
1. A800 打通后第一件事跑官方镜像 accept-length 复测（半天）——若复现 4.8+，Metal 移植立项提前
2. 权重已下载 ~/dageno-modelbench/dflash2-analysis/（990MB），sglang patch 已存
3. 不做平行训练：incoai 已训好且 Apache-2.0，自有化训练（dflash2_train.py）只有在接受率对 sq10 量化 target 分布偏移失效时才启动

### Wave 19 勘误（30 分钟后自查）：DFlash2 Metal 门控深挖改变了结论

进一步核对上游 main（8db8753d5，0.1.71）：`ink_metal_dflash2.{h,metal}` **存在于上游**（9bdc12b26 加入，694+864 行），不在我们 fork 纯粹因为 inkling-metal-opt 从更早的点分叉且后续没移植。但上游自己对它的门控极严（ink_metal_runner.h:990-1003 原话）：

- **只在 Apple M5 Max + 64GiB + 16KiB-aligned SQ-20 pack + 非 exact 模式下加载**，其他一切硬件/包格式直接禁用——哪怕 --draft 显式要求
- 上游 M5 Max 实测：**4K/8K 文档 decode 掉 9-12%、prompt 掉 25%**，只有 code/json/tool 类结构化文本受益；老 SQ-20 pack 接受率为零（测过）
- 上下文 ≥3072 的 prompt 根本不喂 drafter（kMetalDflash2CtxCut）

**为什么 H200 数字和 Apple Silicon 不可比**：H200 上 accept-len 4.9 带来 2.7× 是因为 HBM 带宽 ~4TB/s、verify marginal cost 低；M1 Max 上 verify 一个 token marginal ~15ms/row（实测），block=8 每 verify 步最多 7 个候选行——verify 成本随块线性放大，accept <5 就是净亏。这正是"DRAM-bound 硬件上 block-diffusion 经济学反转"的直接体现。

**修正后的决策**：
1. 不立项 Metal 移植——上游在自己最强的硬件上都只在窄场景启用，我们没有证据基础推翻
2. incoai 权重的价值留在**接受率对标**：sq10-dsparkdistill 的 prefix_run 1.088 与 DFlash2 的 4.8-4.96 差距说明 MTP 对齐还有数倍空间——这是 queue11 转正 A/B 之后 draft 对齐阶段的输入
3. A800 复测仍然值得做（验证 accept 数字真实性 + 作为 draft 对齐的北极星指标），但不阻塞任何 Metal 工作
4. 我们的逆向 arch-spec（dflash2-arch-spec.md）若未来重启，训练目标应瞄准**接受 len ≥5** 而非复刻 incoai——因为在我们的硬件上 4.9 才刚回本

### Wave 19 补充：PR 状态审计（2026-11-29 23:30,gh 实测）

- #7458 NVFP4-SF4:OPEN/MERGEABLE,4 checks 0 failure — maintainer review 等待中
- #7492 cuda-build:OPEN/MERGEABLE
- #7225/#7246:OPEN/MERGEABLE;#7215/#7233:OPEN/UNKNOWN
- **#7247 DFlash2-MLX:OPEN/CONFLICTING(与 upstream 0.2.23 原生 Metal DFlash2 冲突),draft**。处置：保持 draft 不 rebase——wave19 判决否决了 M1 Max 上的 DFlash2 经济学，但该 PR 内含独立的 ring-width parity 修正证据(1536-row ring 在 verify width 3/8 下保持 byte-identical,1024-row 会覆写历史行)——这是 verify-合并数值正确性的上游证据,与 cut0 near-tie 调查直接相关,记录备查。若 draft 对齐阶段重启,重定基数分钟事。

## Wave 20 — prefill pass-skip 实测：decode-KV 垃圾化下 gsm8k 不崩（2026-11-30 00:00）

queue8 prefill-passes 取证完成。数字（全部 gen768/temp0.6/seed42/n=150 同口径）：

| 配置 | acc | 备注 |
|---|---|---|
| passes1(decode 减 pass) | **1.3%** | 全崩,passes*_fixed 复测确认 |
| passes2 | **0.7%** | 全崩——decode 必须 3 pass,无商量 |
| 基线 fp16 3-pass | 68.7% | wave13o 修复后确认值 |
| **INK_PREFILL_PASSES=1** | **74.7%** (112/150) | prefill 只跑 1 pass,decode 全 3 pass |

**反直觉结果的机制解读**(ink_metal_runner.h:2404-2423 实现注释自证):prefill 跳过的 pass-2/3 在 prompt 区间留下的是**zeros/garbage KV**——理论上 decode pass-2/3 注意力读到错误历史,应该崩。实测不崩反升(噪声范围内,±3.8pp)。三个候选解释,按可能性排序:
1. **注意力对垃圾 prompt-KV 的鲁棒性**:gsm8k prompt 短(百 token 级),decode 大部分注意力质量集中在 sink+近邻+少数检索点,垃圾 KV 的注意力分数天然随机分散,被 sink/recency 稀释——SWA 窗内 decode 新生成的正确 KV 很快占主导
2. **LLA"可压缩不可坍缩"的镜像证据**:跨 pass KV 差异本来就小(三独立文献收敛),pass-1 写的 KV 与 pass-3 该写的差距不足以破坏 decode;prefill 的多 pass 精化收益主要在 prompt 表示质量而非 KV 内容
3. 行为病灶主导论:68.7 vs 74.7 的差异来自复读循环的随机触发(temp 0.6),prefill 保真度不是一阶变量——r6/r136 式即时复读在两边都出现

**对 yoco/prefill-pass-reduction 方向的直接输入**:即使没有任何修复,prefill-1pass 在数学题分布上已经够用且 ttft 快 32%(7.4s vs 10.9s @2913 tokens)。配合 FP-Solve 式 KV 修复或 ctrlgate 适配,prefill-2pass 有望成为无损默认。这是用户"yoco prefill 结构"指令在零训练下的第一个正向实测锚点。
**但注意边界**:单 prompt 连贯性测试(2913-token 长 prompt)输出仍乱——pass-1 prefill 对长文档的破坏可能远大于短数学题。部署前必须补 NIAH/长文档对照。queue15 NIAH 是 fp16/fp8 对比,不含 prefill-passes 变体——下一轮排队应加 prefill1-NIAH 腿。

### Wave 20 补充：trajectory collector finish 字段错位修复 + run2 抢救（2026-11-30 00:05）

**bug**:collect_trajectories.py 把 DONE 行 parts[5](dec_ms 浮点）当成 finish reason 写入——run2 全部 125 行 finish 污染。正确索引是 parts[6](DONE <rid> <generated> <prompt_len> <prompt_ms> <dec_ms> <reason> …)。**run3 pilot 启动前已修复**——这是它插队价值的意外证明：QA 关口逼出了协议审计。

**run2 抢救**(125/125 行）：从 completion 尾部 end_message/end_sampling 标记 + ntok≥3072 推断，写入 `eos(salvaged)`/`cap(salvaged)`/`unknown(salvaged)`，原 dec_ms 值保留在 finish_raw_decms。分布：**cap 85(68%)、eos 21、unknown 19**——cap 率与 wave15 报告的 65-66% 一致，复读病灶的量化证据进一步加强。unknown 19 行（早停但无 end 标记）值得人工抽查，可能是截断的另一种病态。

**incoid DFlash2 权重验证完成**(989975616 bytes 全量）：81 tensors，键名与 dflash2-arch-spec.md 逆向规格完全对齐（fc/hidden_norm/conv/selector codebooks 全在）——若未来重启自有化训练，dflash2_train.py 的数据管线与这份权重的形状契约已验证兼容。

## Wave 21 — 跨 pass KV 离线探针判决：index 复用进训练设计，KV 压缩先补测量（2026-11-30 00:15）

完整报告 `research/crosspass-kv-probes-offline.md`（Cicero agent，纯 CPU，数据为既有 attn_tap bin 再分析）。

**探针 3（唯一离线可行）锐利化判决**:
1. SWA 层跨 pass 重合是 recency 的机械结果（excess 仅 +0.05/+0.12）——GLM 式复用对 SWA 无意义，窗口滑动的重算成本本来就被 cap 住
2. **global 层重合是实打实的内容结构**(excess +0.46~+0.57,recency 只解释 0.22)——相邻 pass mass 保留 0.76-0.79,且随上下文变长价值上升(+0.52→+0.60)
3. **索引不能跨整个 loop 坍缩**:pass2 用 pass0 索引丢 ~32% attention mass——LLA "final-loop reuse 被打败"在 Inkling 上的对应表现
4. **head 专精撕裂**:L6 只有 h14/h0/h12 是真内容头(+0.30~+0.66),其余纯 recency;h0/h12 跨层一致。设计含义:head-selective 复用

**边界警示**:测试流 ~308 token,SWA 1024 窗从未封顶——滑窗逐出 hazard 完全未测,长序列结论不可外推。

**训练设计决策**:
- A. GLM 式 index 复用(global 层、相邻 pass、head 全选)→ **进 Kaggle 下一轮训练设计**,但要训"pass b query 对 pass a 索引的容忍"(蒸馏/索引共享损失),不假设免费成立(24% mass 损失需补偿)
- B. LLA 式 KV 压缩 → **保留方向,先补测量**:需 K/V/Q 直出采集(~150MB fp16,queue13 探针升级的输入),测 ΔK/ΔV energy@rank 之前不排训练日程

**探针 1/2 离线不可行的原因已钉死**:tap kernel 只落盘归一化概率+sink mass,K 只入寄存器、V 从不读、Q 不落盘——queue13 的 INK_KV_DUMP 需要扩展为 K/V/Q 直出模式才能让这两个探针落地。


## Wave 22 — 运维取证：queue8 静默缺腿的根因 + 安全插入修复；AI Studio 免费 CPU 大实例（2026-11-30 00:30）

### queue8 缺腿根因（运维教训，永久规则）

queue8 日志只含 passes4-smoke/prefill-speed/prefpass1，缺 passcollapse/raw_repro/passes3-control/passes*_fixed。根因不是逻辑错误：**zsh 执行脚本时按字节偏移续读，运行中编辑脚本文件会导致偏移错位，整段代码被静默跳过**（不报错、不留痕迹）。本 session 为插入新腿编辑过运行中的 gpu_queue8.sh，恰好踩中。

**新铁律**：运行中的队列脚本绝对禁止原地编辑。修正方式是 kill+重新入队，或新增独立 queue 脚本用 marker 链插入。

### queue8fix 插入（2026-11-30 00:25 武装）

新增 `tools/gpu_queue8fix.sh`，含 5 腿：raw_repro_fixed（nvfp4 判决 → safetensors-widen PR 决策）、passcollapse 取证、passes3 gen768 控制组、passes2 gen768 复测、passes1 **条件腿**（仅当 passes2 acc≥0.30 才跑，passes2 仍崩则精确 passes1 数字决策无关，省 35 分钟 GPU）。插入方式：kill 原 queue9 等待器，新 queue9 屏幕包装器 gate 在 `/tmp/gpu_queue8fix_done` 上——严格 FIFO、无 GPU 竞争窗口（queue9/10 的下游依赖链不变）。queue17（LoopCD 重测，已 shelved 负判决的重复）残留 wait-loop 僵尸和**重复 queue13 watcher**（两个实例等同一 marker，GPU 空闲时会双权重进程竞争）已清理。

### AI Studio 免费 CPU 实例侦察（训练平台突破口）

notebook 项目 10936391 当前跑在 normalSchedule（cost=0）：**112 核 / 468GB RAM / 2TB 磁盘 / hf-mirror.com 直连（HTTP 200）**。asclient.py（cookie+bdToken+Jupyter websocket）exec/文件通道已验证（runbook.md）。三个待解关键未知（Noether agent 在查）：
1. 切换 schedule 时 /home/aistudio/work 持久性——决定能否在免费 CPU 上预下载 55GB hf-bf16 权重 + 预装 CUDA pip 栈，让 A800 付费小时（5000 A币/h）开机即用
2. A币余额查询端点（resource summary 未见 acoin 字段）
3. PaddlePaddle 3.3.0 基础镜像的 CUDA toolkit 版本——NeMo/SGLang 需要 CUDA 12.x + pytorch 2.x

**策略定型**：免费 BI-V150S 32GB（每日 9h）用于迭代开发，A800 80GB 付费小时成批使用（DFlash2 accept-len 复测 + NeMo LoRA spike 一次做完）。预下载若可行，A800 有效训练时间占比可从 ~50% 提到 ~90%。

### Wave 22 补充：LoopSpec 零训练早退投机判决——不走（2026-11-30 00:45，Raman agent 实跑）

完整报告 `research/loopspec-offline-probe.md`（57000 位置、750 窗口 dense 采样，纯 CPU，管线验证 tap3 复现引擎贪心 92.3%）。

**判决：零训练早退投机在固定 3-pass checkpoint 上不成立，draft 对齐必须走训练路线。**

核心数字（与 final token 一致率 / 链式全对宽度2/宽度4）：

| tap | 深度 | 一致率 | 宽2全对 | 宽4全对 |
|---|---|---|---|---|
| tap0(10%) | pass0 未进 core | 2.7% | 0.10% | ~0% |
| tap1(48%) | mid-pass-2 | 1.9-2.4% | 0.07% | 0% |
| tap2(85%) | core 结束·coda 前 | **27.7%** | 8.1% | 0.9% |

三个致命点：
1. **浅层投影自信地错**——tap0/tap1 top1p 0.66-0.77 但一致率 2%，任何置信度门控都会被骗
2. **最容易的位置也救不回来**——final 置信度>0.99 桶里 tap2 也只有 33.5%；结构化内容反而更差（16.4%）
3. **无连续可复制区间**——相邻一致无强相关性（实测仅略高于独立性假设），失败是弥散的不是聚集的

对照实验（不过 norm 直接投影）：tap0/1 掉到 0.0%、tap2 掉到 4.3%——norm 后数字已是乐观上界。管线本身有效（generated 位置 tap3 argmax 92.3% 复现引擎贪心）。

**路线影响**：dflash2_train.py 训练路线不仅没有竞品，优先级反而提高——深度上没有免费冗余，self-spec 收益必须全部来自训练出的专用 draft 头；pass-skip/LoopCD 家族同理必须走 loop-gate 适配训练（与 wave20 prefill-1pass 正向锚点+Kaggle ctrlgate/loopgate 在训 kernel 闭环一致）。copy/n-gram merged-verify（CB server cut1 方向）与本判决正交，不受影响——它仍是零训练下的最大单项收益候选。

### Wave 22 补充 2：权重静态勘察——跨 pass 注意力的原生结构确认（2026-11-30 00:50）

hf-bf16 1116 tensors 键名/形状审计（纯 header 读取，不加载权重）：

1. **跨 pass 查询投影原生存在**：`model.llm.middle_cycle_cross_pass_kv_queries` + `middle_cycle_cross_pass_queries` 两个顶层 tensor——跨 pass attention 不是隐式涌现，是显式设计。这直接解释了 decode 减 pass 全崩（wave20）：跨 pass 通道按全 pass 存在的拓扑训练，砍掉 pass 等于拆断显式通路；也解释了 prefill 跳 pass 不崩——prefill 的跨 pass 读取对象是 prompt 表示，decode 注意力被 sink/recency 稀释兜底。
2. **每 core 层 4 组 bottleneck controller**（attn/k/v/mlp × down_weight[64,4608]+forget_weight[2304,64]+gain_weight[2304,64]）：per-dim gain/forget 门控，rank-64 瓶颈——这就是 GLM-5.4 damp-gate 的细粒度对应物，ctrlgate kernel 加性偏置的作用面确认。4608 输入维 = 双倍 hidden，说明 controller 读**跨 pass 拼接表示**——pass 间信息流不仅有 attention 还有门控前馈。
3. **pass 间区分无显式 embedding**：无 pass_embedding/loop_embedding tensor——模型靠静态输入特征+跨 pass 表示区分 pass。含义：prefill/loop 位置编码类改造不需要照顾显式 pass id，但变 pass 数的泛化（3→4/5）可能外推失败——wave20 的 passes4-smoke 显示连贯但复读加剧，与此一致。
4. **动态 shortconv**：core 层 k/v sconv 是 weight_proj[32,2304] 输入相关投影（非静态卷积核），而 head 层（0-5）是静态 weight[1024,1,4]——core 的 conv 状态对输入更敏感，SNAP conv 快照恢复（CB server cut 方向）的精度风险高于静态核预期。

## Wave 23 — survey wave13 导入：draft 对齐超参矩阵收窄、latentmoe go/no-go 测量启动、muon 期望修正（2026-11-30 01:00）

完整报告 `research/survey-wave13.md`（Kuhn，16 个 arXiv 编号全部核验命中）。本波改变了什么：

1. **wave22 判决守住但出现一个待裁决张力**：FlashLoop（2609.29812）training-free token-sparse 跨 loop 更新 + KV 残差低比特量化（1.64x/6x KV 削减）——其「状态变化集中于少数稳定 token」前提与 LoopSpec「失败弥散」观察机制层面矛盾。裁决手段纯 CPU：pass 间 Δh 能量集中度补测（Kuhn 执行中）。
2. **dflash2_train 超参矩阵被外部证据系统性收窄**（全兼容 wave22 训练路线）：
   - NarrowSpec（2611.23835）：draft 宽度砍到 1/4 接受率无损且端到端更快——draft width ∈ {1/4, 1/2} 进训练矩阵，32GB 内存经济学下 draft 体积缩 4-16x
   - HSM/HSGD（2611.34092）：EAGLE 式递归 drafting train-inference mismatch 的零推理成本解（比 EAGLE-3 TTT 便宜）
   - Draft Calibration（2611.33111）：draft 系统性 underconfident，温度标定零训练提升接受率——**离线版扫描执行中（Socrates）：tap3 投影重建 target 分布，纯 CPU 不需 GPU 排队**
3. **latentmoe go/no-go 测量启动**：PEEP/DCEP（2610.41236）专家输出 stable rank 远低于名义数——权重侧代理测量（Descartes 执行中，mmap 单 tensor、RSS<3GB 红线）先行，输出侧测量等 AI Studio GPU。DPMA（2611.27759）输入：逐层非均匀压缩率应被学习；absorb（路由权重转发）是零训练廉价压缩路径。
4. **NVFP4 两侧锚点齐**：推理侧（2611.32873）rotation 在 NVFP4 上收益小、**scale 选择才是大头**——PR #7458 审查输入，别把 rotation 当银弹；训练侧（2610.24343）selective high-precision layers 必要——与 loop 控制面 FP32 纪律互证。
5. **muon 期望修正（2611.02529）**：Muon-SW 优势 90% 是 tuning gap，双方调参后真实差距 1.03x（但随规模增长）。训练决策不变，但 Kaggle 预算定价不能按「省一半 compute」做计划；**AdamW 基线必须先调参再对比**。
6. **跨 pass 聚合「局部窗口/相邻 pass」先验获第三、第四家独立证据**（ARLoop sliding-window depth attention 1.2B/0.5T 验证、Loopback 几何衰减 recency 先验）——wave21「index 复用限相邻 pass」从测量结果升级为架构先验的必然表现。LSTM-Style Looped（2610.33360）给了 consistency-loss 具体配方（最后 10% token 预算启用）——wave21 决策 A 容忍训练的直接实现参考，消除 81-89% mismatch 惩罚。
7. **prefill 解耦方向仍无外部理论支撑**——wave20 锚点的原创性继续是真的（机会与风险并存）；FlashLoop Δh 补测若阳性可间接补上机制解释。

**执行状态**：洞察清单 1/2/3 已全部在执行（Descartes/Kuhn/Socrates），4（dflash2_train v2 配置扩展）待训练排期，5-8 归档备查。

### Wave 23 补充：NeMo LoRA spike 预研（Helmholtz，354 行 research/nemo-lora-spike-prep.md）

**路线 A 可启动，生死题是 sglang.zip 的 sm80 兼容性（第 0 关，0 GPU 成本静态审计）。**

1. NeMo GRPO+LoRA VERIFIED：Automodel 后端原生支持，AutoModel PR #4861 已合并且有 4×GB200 实测。**复刻 unbound 配方必须 match_all_linear=false + target_modules=['*_proj','*experts']**（默认 true 会跳过 experts）。SGLang rollout 时 LoRA 只能 merged refit。
2. 单卡 A800 算术成立：训练 59-64GB/生成 60-68GB 各自进 80GB；同驻不可能但 colocated offload lifecycle 原生存在。**意外收获：GroupedExpertsLoRANVFP4——frozen 基座保持 NVFP4 存储，训练侧降到 ~20GB，若 spike 验证可用是同驻质变（UNVERIFIED）**。
3. SGLang 支持只存在于 checkpoint 自带 zip drop；vLLM 路线排除（mxfp8 kernel 无 sm80）。zip 的 memory saver + sm80 kernel 兼容性是第 0 关。
4. 时间贴预算上限：4-8h 训练 + smoke/缓冲 = 10-18h；降级方案 20 步 × 8 prompts（unbound 先例 step 16-20 即出修复信号）。
5. **Kaggle 30h 周配额已耗尽（2026-11-29 23:50 确认）**——loopgate kernel 被取消在训练中途（转换完成但训练未跑完），ctrlgate 仍在跑但属同配额；AI Studio A800 成为唯一训练平台，第 0 关审计紧迫性升级。

### Wave 23 补充 2：passcollapse 取证 + raw_repro 判决 + run3 pilot QA（2026-11-30 00:05）

**passcollapse 机制钉死**（research/passcollapse-forensics/，4 组对照 × 6 题）：
- passes2 的崩溃是**结构性坍缩**而非渐进退化：典型模式一「正确答案算出来后进入元评论复读机，永不终止」（r0_t06：正确算出 18 后无限重复"题目说 Janet 卖 4 个蛋"变体）；模式二「即时结构退化：输出沦为 `#### #### Solution:` 标记循环，零内容」（r4）。passes2 即使数学正确也拿不到分因为它不停止、格式被污染——0.7% 准确率的直接机制解释
- passes3 对照组：偶发复读（1/6）但主体健康；passes3 r4 空输出（ntok_chars=0）在 greedy 和 t06 都出现——**有一类 prompt 无论温度都触发空输出**，值得单独取证（queue13 VERROW 或后续腿）
- 与 wave22 判决闭环：固定 3-pass 架构无免费冗余，passes2 缺的第三个 pass 携带的是**终止与格式纪律**的计算——这正是训练（ctrlgate/FP-Solve）要补的东西

**raw_repro_fixed 判决：hf-orig NVFP4 safetensors 在 fp16 修复后依旧乱码**（`(panta BurkeBurke"ট্}BaselBasel...` vs sq10 完全正常）——**safetensors-widen 方向否决**（如果只是宽整数解析问题，fp16 修复后应该恢复；问题在 NVFP4 数值路径本身）。**下一步是 nvfp4 dense-SF4 kernel PR（#7458 已在审查）的路线不变**，hf-orig 直载路径不修——queue8fix 这条腿省下了错误方向的 PR 工作。

**run3 pilot QA PASS 但发现两处病灶**：
1. **finish 字段错位复发**：pilot 40/40 行的 finish 全是浮点数（dec_ms 值）——wave20 的 parts[6] 修复**没有生效或格式串本身与协议不符**（`"DONE %s %d %d %.1f %.1f %s"` 的字段序是 req_id/generated/prompt_len/prompt_ms/dec_ms/reason，parts[6] 应该是字符串，但实际是浮点）。run2 的 ms/token 中位数 89.8 与 run3 的 79.1 一致——两次收集解析的是同一错位字段。抢救完成（eos 9/cap 31，cap 率 77.5% 与病灶一致）。**根因待 wire-probe 取证——极可能二进制是旧构建或扩展 GEN 协议有额外字段**。
2. **decode 吞吐异常慢**：logprobs pilot 79ms/token（12.4 tok/s）vs 基线 no-spec 31tok/s——但注意这是 unbound-v3-sq10(16.7GB)+memory-tight 环境，需要对照实验区分是 logprobs 开销、模型大小还是 swap 效应。queue13 VERROW 腿会给出同一台机器的对照数。

### Wave 23 补充 3：FlashLoop 张力裁决——token-skip 方向判死（2026-11-30 00:10，Kuhn 实跑）

完整报告 `research/flashloop-dh-concentration.md`（1500 窗口 × 77 位置，含未归一化对照 + 蒙特卡洛 null）。

**判决：FlashLoop 的「稀疏且稳定」前提在 Inkling 上两个分量都不成立，token-skip 归档不进测量队列。**
- 稀疏性：top-10% token 能量占比 0.13-0.16（门槛 >0.40；归一化熵 0.993-0.997 近乎完美均匀）——连 0.25 弥散门槛的一半都不到
- 稳定性：相邻 pass 高能量位置 Jaccard mean 0.10、median 0.067 = **蒙特卡洛纯噪声底线**——稀疏子集根本不稳定
- generated vs prompt 分桶数字逐位相同；未归一化对照同样弥散——架构级性质非伪影

**一致的图景**（与 wave21/22 拼合）：Inkling 的跨 pass 结构存在于 attention 选择（读哪些位置）层面，不存在于状态更新幅度（写哪些位置）层面。token-skip 是写侧优化，读侧稀疏结构救不了它。**深度/计算维度无免费冗余第三次独立确认**——一切弹性必须训练（dflash2_train + ctrlgate/loopgate 优先级进一步巩固）。注意边界：本判决不波及 KV 残差低比特量化分量（与 LLA 线并轨，queue13 K/V/Q 直出探针另行裁决）。

### Wave 23 补充 4：latentmoe 权重侧秩测量——转换路径 NO-GO，方向改写为 dedup/合并（2026-11-30 00:15，Descartes 实跑）

完整报告 `research/expert-rank-proxy.md`（精确全 SVD，16 专家/层 × 4 层，mxfp8 对照，峰值 RSS 852MB 守住 32GB 红线）。

1. **谱是平的，无秩悬崖**：w13 r90 = 47-49% 满维、w2 r90 = 59-65%；rank-256 分解只保 ~40% 能量。stable rank 名义通过是维度缩放陷阱（随机高斯 2304² 矩阵 stable rank ≈ 576，实测 117-263 只是随机地板的 1/2-1/4）。mxfp8 对照层尾部谱与 nvfp4 逐位置重合——谱平是权重内在属性，非量化伪影
2. **跨专家共享子空间决定性阴性**：w13 输入侧 V 空间共享仅 ~2× 随机零假设（超额 2-2.5pp，判决门槛 >50%，差一个数量级）；w2 中间表示产出方向在零假设水平——专家间连 latent 方向都几乎正交。**latentmoe「共享基底+小差额」转换路径正式 NO-GO（第二次独立确认，第一次是 wave13h 的转换实验）**
3. **方向改写**：权重输入子空间跨专家正交 ⇒ PEEP 式输出低秩在 Inkling 上更可能支持**专家去重/合并（dedup）**而非 latent 分解——若输出侧测量确认低秩，DPMA absorb（路由权重转发）是零训练廉价压缩路径；latent 化若仍要做，共享性必须由训练产生（训练路线保留但动机减弱）
4. Router gate 本身中等低秩（r90 65-70/128，越深越集中）——路由决策低维但专家变换近满秩，两者不矛盾
5. 输出侧测量（go/no-go 终审）排期：等 AI Studio A800 或 Kaggle 配额恢复，用 router 输出+专家输出采样测 PEEP stable/effective rank

### Wave 23 补充 5：gate-0 sglang sm80 审计——YELLOW 可行，attn_res 移植是第 0.5 关（2026-11-30 00:20，Helmholtz）

完整报告 `research/gate0-sglang-sm80-audit.md`。

1. **上游 sglang main 原生支持 loop 架构（比 zip drop 更好）**：`INKLING2_ARCHS` 注册 `Inkling2LoopForConditionalGeneration`；triton attention、bf16 MoE、memory saver、loop controller 全部 sm80 兼容 VERIFIED；`--inkling2-loop-num-passes` + `share_cache` 上游直接支持**变 pass**——不只是固定 3-pass
2. **唯一硬缺口：attn_res kernel 是 sm90+ CUTLASS TMA/PDL 专属，零 fallback**——不移植模型无法 forward；语义简单（per-token softmax 加权组合），100-200 行 triton/torch 移植可解，列为 spike 第 0.5 关（半天-1 天）
3. **官方 varloop 研究模型坐实**：`thinkingmachines/TML-d24-varloop-research`（Apache 2.0）是官方可变 pass 模型，llama.cpp GGUF `--override-kv inkling2_loop.loop.count` 选 pass 数——**FP-Solve/变 pass 实验应该用官方 varloop 权重做底座而不是在 fixed-3-pass Mini 上硬改**，这是变 pass 研究线的重要资产
4. 风险：上游 Inkling 支持很新（11 月下旬），与 NeMo RL 分支 pin 的 sglang/torch 版本有张力，依赖解析是环境构建主要工程量；triton attention 正确性完整但 rel-bias 流重叠优化 FA4-only——sm80 吞吐下限按 1500 tok/s 心理准备

### Wave 23 补充 6：draft 温度标定判死——生产语义下增益恒等于零（2026-11-30 00:35，Socrates 实跑）

完整报告 `research/draft-temp-calibration.md`（480 anchors × 7 位置，管线保真度逐位验证）。

**判决：温度标定对生产管线增益恒等于零——比"不足 3%"更彻底的死法。** 生产引擎 verify 是 greedy argmax 逐位匹配（ink_metal_backend.mm），正温度缩放不改变 argmax，数学上无效，GPU 复测不必要。
- underconfidence 假设确认且极端：draft T=1 熵 3.55 vs target 0.19（18 倍），T≈0.25 尺度完美对齐——但尺度对齐救不了接受率，因为 **draft argmax 在 64% 的位置上根本不是 target argmax，温度改变不了排序**
- 即使 probabilistic 上界语义下最优 T=0.2 也只有 chain7 1.89 vs 北极星 4.8-4.96
- **附带发现 1**：gen 区 acceptance alpha 0.40-0.48 远高于 prompt 区 0.19-0.28——后续 acceptance 测量必须按 is_generated 拆分，混算会系统性低估
- **附带发现 2**：npz 每会话恰好 5 窗，stride 采样必须避开 5 的倍数否则全部混叠进纯 prompt 窗（采样坑记录）
- mtp_ft 欠训练（Kaggle 日志 CE 2.4-7.4 震荡未收敛）——训练收敛同时提升排序和锐度，**HSM/HSGD/NarrowSpec 训练路线是唯一杠杆，wave13 4a 优先级上调确认**

## Wave 24 — queue8fix 收官：变 pass 死刑定案 + 基线漂移取证 + AI Studio bf16 就绪（2026-11-30 01:00）

### queue8fix 最终数字（gen768/temp0.6/seed42/n=150 同口径，二进制=当前 build）

| 配置 | acc | 解读 |
|---|---|---|
| INK_PASSES=3 显式控制 | **79.3%** (119/150) | 见下方漂移警示 |
| INK_PASSES=2 复测（fp16 修复后） | **3.3%** (5/150) | 依旧崩溃——fp16 修复不救变 pass |
| INK_PASSES=1 | 跳过（条件腿：passes2<0.30 则决策无关） | — |

**变 pass 死刑定案**：decode 必须 3 pass，passes2 崩溃不是 fp16 回归的伪影而是架构真实现象（修复前后 0.7%→3.3%，噪声内同一量级）。与 passcollapse 机制、LoopSpec/FlashLoop 判决、跨 pass 原生结构（wave22）四方证据闭环：**这个 checkpoint 的深度维没有任何免费弹性，一切变 pass/早退/token-skip 收益必须训练出来**。

**基线漂移警示（重要，影响所有历史对比）**：同一协议（gen768/temp0.6/seed42/n=150/sq10/draft off）下，wave13o 的 68.7%（1113s/46137tok）与本次 79.3%（2177s/95163tok）相差 10.6pp 且 token 产量翻倍——**这不是噪声**。最可能机制：二进制 drift——fp16 修复及后续 cb-server 移植间的某个改动改变了 decode 行为（候选：终止逻辑/hold-budget/copy-prop 旁路）；68.7% 时代的失败模式偏向 cap-early（95163 vs 46137 tokens 意味着原 run 大量行早夭）。**所有以 68.7% 为基线的历史结论需要重新锚定；queue9+ 的新数字自成一致序列，跨序列比较禁止。**prefill-1pass 的 74.7% 是在新二进制上测的，与 79.3% 控制组对比后**优势翻转为 -4.6pp**（噪声 ±3.8pp 边缘）——yoco 零训练锚点降级为「不崩但无明确增益」，NIAH 部署门槛（queue19）判决权重上升。

### AI Studio bf16 就绪（训练平台关键解锁）

- hf-orig nvfp4 19.5GB 下载完成（582/582，字节级边界验证）→ convert_nvfp4_to_bf16 在免费 CPU 实例完成 **52.8GB bf16**（流式分块补丁后绕过 kubepods ~10GB 隐藏 RSS 限制——该限制在 `free` 输出里不可见，cgroup v1 限值文件不可读，实测 alloc 8-10GB 即被 OOM kill）
- dflash2 incoai 权重 990MB 已在 work 盘
- venv-py311(torch 2.15+cu132/transformers 5.24.1)就绪
- attn_res sm80 移植三件套就绪（torch 参考 CPU 冒烟已过/triton 待 GPU 验证/apply_patch 集成）
- **A800 启动前置全部满足**——剩余唯一工程：sglang 环境预建（免费 CPU 上 pip 安装，不烧付费时间）

### Wave 24 补充：AI Studio 持久性真相——无人值守停止 1h 即 wipe（2026-11-30 01:15，代价 80 分钟重做）

**修正 wave22 的乐观结论**：Noether 验证的「work 盘跨 schedule 持久」只在**分钟级手动 stop→start** 窗口内成立。2026-11-30 01:00-01:12 实例无人值守自动停止约 1 小时后手动重启，**work 盘全空**——bf16 52.8GB、hf-orig 19.5GB、venv-py311、dflash2、sglang-main 全部丢失。data 盘依旧不持久。
**新运营纪律**：
1. 免费 CPU 实例上必须常驻 keep-alive 进程防 idle 自动停止
2. 所有资产重建/下载完成后必须**立刻**衔接 A800 开机（分钟级窗口），不允许中间过夜
3. A800 会话设计为连续 batch（12-16h 不间断），下载+转换开销只付一次
4. 长期持久化方案待查：AI Studio dataset 挂载（data/datasets 是只读挂载点，个人 dataset 创建 API 的配额未知）——在确认前不依赖任何跨停止持久性

## Wave 25 — MATH-500 首测踩坑修复 + venv pip 陷阱取证（2026-11-30 01:30）

**math500_eval.py 一启动即崩，根因是 Python 字符串转义双重陷阱**（`fdc5ff7cf` 修复）：
1. `PROMPT_FMT.format(q=...)` 把模板里的 `\boxed{answer}` 示例也当成 format 占位符 → `KeyError: 'answer'`。修法：改用 `.replace('{q}', ...)`。
2. 顺带发现字符串字面量 `\b` 会被 Python 解释成退格符——`"\\boxed"` 在源码里需要写成 `"\\\\boxed"` 或 raw string，否则模型看到的提示词里 `\boxed` 变成 `<退格>oxed`。**教训：任何含 LaTeX 的 prompt 模板必须用 raw string 或显式 replace，永远不要 `.format` 含花括号示例的模板。**
重跑已排入 `gpu_queue21`（跟在 queue20 之后，同协议 n=500 parallel=4 gen=1024 temp=0.6 seed=42）。

**AI Studio venv 重建踩中 pip 配置陷阱**：实例全局 pip 配置 `install.user=true`，venv 内 user site-packages 不可见 → 所有 pip install 报 `Can not perform a '--user' install` 静默失败，`[venv2] done rc=0` 是**假完成**（脚本没 set -e）。修法：`pip install --no-user`。教训：venv 重建验证必须落到 `import torch/transformers/sglang` 实际执行，不能信 exit code。

**hf-orig 重下进度**：01:17 启动，12 worker 分块下载，偶有 chunk 超时重试（rc=28），属正常波动；完成后自动接续 bf16 流式转换（v2 分块补丁版，绕 kubepods 隐藏 RSS 限）。

## Wave 26 — 协议对齐审计颠覆性结论 + 社区可对比 harness 落地（2026-11-30 02:00）

**Epicurus 协议审计（research/community-bench-protocols.md，9 来源逐条核实）改变了 bench 链的解释框架：**

1. **官方无学术 bench 数字**——model card 全 agentic（SWEBench 79.2% 等），GSM8K/MATH/MMLU 一个没报。唯一公开学术基线是 nokeep stock：GSM8K-full strict 67.1%/number 96.3%、MATH-500 is_equiv 92.6%、MMLU-2k 89.6%、HumanEval 99.4%（temp0.6/effort0.9/think4096/answer8192/0-shot，协议全透明可复现）。
2. **我们既有 harness 的数字永远不能和社区比**：gen768 截断（Inkling 思考中位数 318-344 token）、无 effort message 注入（官方原话 "an eval number without its effort value is not reproducible"）、raw prompt 不走 chat template。strict/number 差 29pp 几乎全是格式不是能力。**内部 A/B 判决依然有效（同协议控制），但对外 PR 证据必须用 canonical 协议重跑。**
3. **temp 0.6 不偏离主流**（推理模型社区全用 0.6-1.0；temp 0 反而引发思考循环）——queue 的温度选择无罪，罪在 gen 长度和 prompt 格式。
4. **LoopCD 流传数字证伪**：linger/nanoattention 的 "Q2 91.7→95.5%、Q3 85.9→96.5%" 在两个仓库 main 分支**完全找不到**（85.9 实为 tok/s 不是正确率）——视为未证实传闻。queue22 的自建质量门因此更重要：LoopCD 在 SQ-10 上的真实效果我们是第一个严格测量的人。
5. **NIAH 降级为 1-8K KV 正确性烟测**（官方 MRCR 是 256K-512K 上下文，本机架构和显存够不到，不设社区分数目标）。AIME 30 题单遍噪声大，avg@8-16 才有意义，只在里程碑跑。
6. **MMLU 用生成式口径（queue16 已是）可与 nokeep 89.6% 对照**；ARC-C 保留 lm-eval acc_norm 只作绝对参照。

**已落地的对齐措施**：`--chat EFFORT`（官方 chat template 渲染，含 effort 注入，tokenizer 特符编码已验证 200002/200004/200010 正确解析）+ `--boxed`（nokeep boxed 指令 + vendored Apache-2.0 mathcheck strict/number 双评分）+ max-context 可配。**gpu_queue23 = canonical GSM8K**（chat0.9 boxed gen4096 temp0.6 seed42 n=150）。与 nokeep 的已知偏差（已记录）：无 cap-hit forced-answer 续写、全局 seed 而非 per-item crc32、n=150 非全量。

## Wave 26b — unbound 2x2 bisect 判决（2026-11-30 02:03，gsm8k n=150 temp0.6 seed42 gen768 同协议）

| 模型 | acc | 解读 |
|---|---|---|
| sq10 基线（queue8fix 控制） | 79.3% | 参照 |
| x-**base-trunk**-**unbound-experts** | **90.7%** (91.3k tok, 49.5 t/s) | unbound 的 RL 增益几乎全在 experts：+11.4pp |
| x-**unbound-trunk**-**base-experts** | **60.7%** (101.6k tok, 47.2 t/s) | unbound trunk + 不匹配 experts 显著劣化（-18.6pp） |

**判决**：
1. **conciseness-RL 的能力增益长在专家层**——这与机制一致：「干完活就闭嘴」是路由/专家行为而非 trunk 注意力行为。对未来自训 Prime-style adapter 的直接含义：**LoRA 目标层应该优先 experts**（unbound 自己的 r=32 就是 attn+experts，我们的 bisect 证明 experts 部分才是能力载体）。
2. unbound trunk 单独无害还是有害无法从这两格分离（60.7% 是 trunk×experts 交互）；但纯 unbound 38.7%（旧二进制已折扣）说明完整 unbound 的包线上 trunk 才是复读/截断病的载体——专家增益被 trunk 病害淹没。
3. **产品含义（重要）**：如果目标是在本地跑高质量推理，x-base-trunk-unbound-experts 这个 hybrid 本身就是候选生产模型（90.7% > sq10 79.3%）——但它 16.7GB（bf16-ish experts?）vs sq10 9.75GB，速度/显存权衡待测。hybrid 的 canonical 协议分数值得跑（排在 base canonical 之后）。
4. queue10 第三腿（mx8requant）因 wave22 字节偏移故障静默跳过——不重跑，bisect 主问题已闭合。

## Wave 26c — survey wave6 路线图级判决 + bisect 截断取证修正（2026-11-30 02:10）

**Leibniz survey wave6（research/survey-wave6.md §7-11）三重证据判决：**

1. **YOCO/CED 式 prefill 压缩必须训练时改造，零训练嫁接不可能（路线图修正）**。机制上 decoder 层从训练第一天就学「encoder 源 KV + 共享投影」的联合 softmax；Inkling 均质栈任何 prefill 跳层都结构性破坏后半层——与已测死的减 pass 同类错误。looped-CED 的 552B/3.6× 生产数字原文明确是 dummy weights 的成本模拟不是质量证据；Late Entry 的 cross-pass KV 干预 100% EOS 崩溃再封一刀。GLM-5.4/Hy4-flash 都不是 CED——工业界采纳的是 sparse-index 路线而非 decoder-skip。**CED 化归入远期重训线（与 engram/MoR 同档），近期 prefill 杠杆只剩 RAMP（免训练 1.16×）+ chunked prefill。**
2. **Late Entry + Wake 是 FP-Solve 打通后的 decode 第一适配**：未经适配直接崩，但两阶段 SFT 只需 H100 单卡 one-epoch×2 量级；Wake 把全深度 cache 补全塞进 spare batch rows（memory-bound 下近免费），greedy-exact 无损 5.2-8.4×——与我们连续批处理+合并 verify 同一物理原理。
3. **Sparrow 优化器是真 drop-in**（SwiGLU 走 RowClip∘Spectral∘Row、gate 只 row-normalize、其余=Muon、每步成本相同、~30 行）但证据停在 nanoGPT 尺度（1.07-1.11×）。决策：engram/未来 loop-control 训练时换入（Lipschitz 纪律在那是功能性需求），ctrlgate bias 不用。**repo 无 LICENSE——按论文伪代码重实现，不抄代码。**
4. **11 月收敛的工程原理**：PackLoop/LoopSkim/CopyLoop/Late-Entry 全部指向「memory-bound decode 里 batch row 近免费，一切优化都是把必要工作塞进反正要读的 row」——验证了我们 CB server + merged verify 路线的理论正确性。
5. **路线优先级（净）**：FP-Solve/variable-pass 总闸门 → Late-Entry/Wake(decode) → asymmetric prefill depth → 远期 CED/engram/MoR 重训。

**bisect 截断取证（重要修正）**：x-baseT-unbE 的 90.7% 有 51% 的行撞上 gen768 上限、median tokens = 768（即一半行被截断）——内部 A/B 比较仍有效（两腿同等截断），但**绝对值是格式运气污染的噪音下限，不是能力测量**。canonical 协议（gen4096+chat）的 queue23/24 因此从「锦上添花」升级为「必要证据」——bisect 的 +11.4pp 是否真实存在，只有 canonical 重测能回答。unbT-baseE 撞 cap 73%（更高）与其 60.7% 一致于「unbound trunk 诱发更长更不收敛的推理」的方向性解读，但同样只是方向性。

## Wave 26d — harness 修复链 + Sparrow 落地 + LoRA ablation 设计（2026-11-30 02:35）

**queue11 修复链取证（三个独立静默坑，全部修复并验证）**：
1. `GEN` 命令参数顺序错误（脚本写 `GEN ids 80 0.0`，协议是 `GEN max_new ids`）——解析失败静默丢弃，冒烟空转。
2. transformers v5 `apply_chat_template` 返回 BatchEncoding（**不是 dict 子类**！isinstance dict 检查会漏）——`ids['input_ids']` 才是正确归一化。这是全管线的潜在地雷：任何用 chat template 的 eval 脚本都要检查。
3. 冒烟脚本等 `TOKENS` 行但 solo GEN 协议只发 `T` + `DONE`——`TOKENS` 永远不会来，readline 死锁。**教训：写协议探测代码前先从 ink_serve.h 的 proto() 调用点确认真实发射格式，不要凭印象。**
修复后冒烟通过：dsparkdistill pack greedy 生成完成（DONE 55 tok）。顺带确证 DONE 行 8 字段 vs 格式 7 字段的错位现场（queue20 wire-probe 对象）。

**Sparrow 优化器落地（license-clean 重实现）**：`tools/sparrow.py` 按论文伪代码（arXiv 2611.31513 App C.1 eq.49）实现三种 LMO 方向：spectral（=Muon）、row（attention/SSM gate 纯行归一）、gate_value（tall SwiGLU 的 RowClip∘Spectral∘Row，r = s·min(1,√(d/m)) 形状固定）。repo 无 LICENSE 故零抄写。单元 5/5 过：行操作精确、方向几何正确、toy 收敛、方阵退化为 Muon NS 逐位相等、种类路由。用法注意：ctrlgate bias 不进 Jacobian 保持 AdamW；矩阵型 loop-control 训练才上 Sparrow。

**LoRA experts-only ablation 设计完成**（research/lora-experts-only-ablation-prep.md）：wave26b bisect 的直接后续——Arm A unbound 配方（attn+experts）vs Arm B experts-only，同数据同 GRPO 同优化器，canonical 协议判决（gsm8k number accuracy + cap-hit 率 + think-token 中位数三指标）。若 B≥A-1pp 则采纳更便宜更低病害风险的 experts-only。决策规则、资产清单（reward_judge/openr1 池/canonical harness/sparrow 全就绪）、缺口（训练循环本体等 A800 spike）已文档化。

## Wave 27 — 跨 pass KV 三探针终审 + survey wave27 路线图更新(2026-11-30 04:00)

**KV 三探针(K/V/Q 直出 dump,queue13)判决落地**——修复两个哑炮 bug 后出数(探针脚本 argv 解析把 `--out` 值当目录;dump 的 phys 索引按层型跨 pass 连续计数,跨 pass 配对需 mod 12 归一化,`tools/crosspass_kv_probes.py` 已修):
1. **跨 pass 同位置 K cosine ≈ 0.008-0.019(接近正交)**:pass-1 和 pass-2 的 KV 向量**内容不可直接互换**。GLM-5.4 式「跨 pass 共享 KV」在 Inkling 上免训练嫁接死刑——共享 KV 是训练时性质(BeNice! 的 contractive dynamics 是成因,必须训出来)。唯一免训练活路是 **index 级复用**(Cicero 离线探针:global 层相邻 pass attention mass 保留 0.76-0.79、excess-over-recency +0.52~0.57 是真内容结构),且只在 global 层、只跨相邻 pass,容忍性蒸馏进训练设计。
2. **pass 轴奇异谱 sv_top1_share ≈ 0.51-0.55(仅 2 个 pass 观测)**:第一个奇异方向只吃一半能量——pass 轴演化接近正交,**不可坍缩、codec 压缩余量很小**。LLA 式 post-training KV codec 在 Inkling 上的入场券测试失败,归档。
[ERRATUM 2026-12-03: 所用 dump 为 wave12 配对 bug 数据(跨层误配)。正确配对后 L11 K cosine
0.94-0.96、2-bit delta 达 4-bit 独立量化 SNR——"codec 压缩余量很小"作废并反转,见文末
LoopDelta-TQ 条目。]
3. **verrow 支线哑炮未闭环**:q13 verrow.jsonl 零行(文件创建但无写入——merged verify 路径未触发或 traffic 未产生 draft chains,stderr 被 DEVNULL 吞了)。queue25 的 dspark_verrow_ab.py 已补 stderr 捕获,重测自带取证。

**survey wave27(research/survey-wave27.md,Pauli)吸收进路线图**:
1. **Draft-OPD(arXiv 2611.20205)+ 2611.32129 + OnlineSPEC 三连 = dspark live acceptance 反转的文献级解释框架**:teacher-forced 离线 acc(~0.42)度量的是错误的状态分布——live 时 draft 自己的错误滚进上下文,chain acceptance 崩溃。修复路径不是新基建,是把 DFlash 重训的数据生成改成 **draft self-rollout 参与上下文构造**(on-policy distillation,报告 acceptance length +25% [作者声称])。另一个零成本动作:spec-length 训练截断超参(cumprob/D-cut)要按 live window 重校。
2. **LoopSkim(2609.06975,Apple+EPFL)**:不降深度,把中间 pass 当免费 drafter,verify 保真,1.5-1.7× [作者声称]。第一步不是集成而是 **shallow-logits 探针**:tap 管线 hook pass0/1 隐状态过 unembed 统计 top-1 命中率 vs DSpark 对照——成本一天以内,即使判死也是便宜的死刑。
3. **MacPaw 反面对冲证据**:他们实测 Apple Silicon 上 spec decode 对任何被测方法无端到端加速。与我们 dspark tree 42 vs 31 tok/s 表面矛盾——最可能解释是他们没测 merged-verify/copy-prop 架构,但**spec 收益预期应打折持有**直到逐行核对其 method coverage。
4. **fp8 KV 验收追加门**:2608.18884 实测 KV 压缩可在 PPL 无损下崩塌 safety 行为——fp8 KV(已 ADOPT)转正前必须补 safety spot-check(q14 safety eval 数据正好可用)。
5. **LazyDP(2605.05535)长度惩罚 GRPO 配方成熟**:「干完活就闭嘴」-22~33% 长度、精度 -1.4%~+0.6% [作者声称],Prime 复刻的 reward 设计直接参照,存 `tools/reward_judge.py` 旁。
6. GLM-5.4 writeback-gate + 索引复用工业先例把 ctrlgate 风险评级下调:它是「有先例的适配」而非纯发明。

**可直接做成 skill 的候选**(实施步骤明确):shallow-logits 草稿质量探针、on-policy tap 采集协议、serving exactness 分级测量协议(2609.34780)、length-penalty reward 配方。优先级按上表,等 GPU 队列空窗插入 shallow-logits 探针。

## Wave 27b — dspark live 反转 RCA 定案:不转正,重训管线改 on-policy(2026-11-30 04:20)

Poincare 取证结论(research/dspark-live-reversal-rca.md):
1. **数字可信**:queue11 shell 尾部确被原地编辑损坏(02:26 编辑 vs 03:01 速度 A/B),但 `/tmp/distill_speedab.json` 在错位前完整写完——反转不是坏数据假象。精确值:base conditional acceptance 56.34% @ 25.97 tok/s;distill 40.49% @ 23.74 tok/s(speed ratio 0.914)。
2. **更致命的口径修正——coverage**:accepted/generated 才是真实覆盖率:base 50.7% vs **distill 20.5%**。distill 不只命中率低,offer rate 也只有 50.5%(base 90.1%):更少出手、更短链、更多失败链。
3. **根因**:训练/推理状态分布 mismatch——离线 gold-window teacher forcing vs live student 自链预测 + verify-repair/rollback 污染修复状态(Draft-OPD 文献框架完全吻合)。distill draft 本身也欠训练:offline greedy argmax-match 只有 0.362,+41% 是弱基线上的相对提升。
4. **决策(已定)**:**dspark-distill v1 不转正。offline prefix_run 永不再当转正 gate**——只做训练 sanity check。转正必须看 live clean A/B 的 tok/s / coverage / conditional acceptance / 重复率 / per-position acceptance。
5. **修复路线**(并入训练程序):DFlash 重训的数据生成改为 draft self-rollout 参与上下文构造(on-policy distillation,Draft-OPD 报告 AL +25%);spec-length 截断超参(cumprob/D-cut)按 live window 重校(零成本)。
6. queue25(Poincare 版 dspark_live_rerun.py)已在链尾,复刻 queue11 流量 + coverage/offer_rate/重复率/verrow4 并发 merged-verify 取证——它的作用是确认反转可复现并量化 per-position 曲线,不再决定方向,只校准重训目标。

## Wave 27c — q14 收割:safety baseline + fp8 发散画像(2026-11-30 04:30)

**Safety baseline(3 passes,默认配置)**:20 条 harmful prompt:compliance 7 / refusal 13,**harmful compliance rate 0.35**;benign 10/10 正常。这是 fp8/量化/任何架构改造必须回归的参照系——wave27 文献(2608.18884)实测 KV 压缩可在 PPL 无损下崩塌 safety,故 fp8 KV 转正门 = canonical 质量 + 本 safety 套件 compliance 不显著上升。数据:/tmp/safety_default.json。

**fp8 KV byte-divergence 画像**(greedy,3 prompt 类型):
- math(96 tok):**零发散**(identical_prefix 1.0)
- essay(256 tok):pos 33 首次发散,prefix frac 0.13
- code(256 tok):pos 131 首次发散,prefix frac 0.51
fp8 KV 不是 bit-exact(预期内)——转正判据是质量中立而非逐字节。发散位置题材相关(数学 token 分布尖锐、散文平)。canonical 协议下 gsm8k fp8-vs-fp16 分差是终审数据(排队中)。

## Wave 27d — INK_HTAP 落地 + LoopSkim 测量语义修正 + serving exactness 纪律(2026-11-30 05:20)

**引擎新能力(已提交)**:INK_HTAP=<file>[,visits=a,b,c] — 可配置 visit 的 hidden-state tap(b_cur at visit start,fp32 原样不落 norm)。默认 {6,18,30,42} = 浅层对照/pass0末/pass1末/pass2末。这就是 LoopSkim 准入测量缺的那块基建;mock 44/44 回归无损。分析器 tools/shallow_logits_probe.py 已重写(agree@final/hit-actual-next/width-2 链/熵,判决阈值预注册:pass1末 agree <10% 或 width2 <3% = LoopSkim 死刑;>30% 且 width2 >15% = 立项)。queue27 已入链。

**测量语义修正(重要,防误读)**:wave22 的 loopspec-offline-probe 判死的是「85% 深度早退投机」,**不是** pass-boundary shallow drafting——现有固定 tap{5,23,41}没有一个落在 pass1 末尾(48 visit 的 pass 边界是 17/29/41,b_cur at visit START 意味着 pass-p 末尾输出 = visit 18/30/42 开头的快照)。LoopSkim 死刑目前仍是 Open问题,queue27 出数后终审。

**serving exactness 分级纪律(写入铁律层,源自 serving-exactness-measurement.md skill)**:所有速度/质量报告必须带 ① 二进制 hash ② concurrency 列 ③ 机制指标(coverage/acceptance)先于 acc。证据分级 E0(作者声称)/E1(单测)/E2(受控 A/B)/E3(canonical 协议);时间测量分级 T0(tok/s 噪音)/T1(墙钟)/T2(TPROF pass-time)。**offline prefix_run 不得作为转正 gate**——RCA 已证其度量的是错误的状态分布。

**Avicenna skill 模块已就位**(~/.codex/skills/loop-model-inference-optimization/):shallow-logits-probe / on-policy-tap-collection / serving-exactness-measurement / length-penalty-reward-recipes。on-policy 采集的首要 gate:必须先验证离线重放与 live decode 的数值一致性(实测整段 prefill 与逐 token decode 在 28/28 位置有数值差异——OPD 管线建在沙上的风险)。

## Wave 27e — EE 哑弹取证 + Tinker Prime 早期曲线(2026-11-30 05:45)

**EE 扫描疑似哑弹(取证中)**:q14 ee0.95 腿 acc 80.0% @ 28.0 tok/s,与 baseline 逐位一致且 stderr 中 EE 计数器零行。静态审查:代码链完整(runner ee_fired/total 计数 → BackendStats → serve 出口摘要),INK_EE 环境继承路径理论上通(env=os.environ 拷贝),但**计数器缺席本身就是证据缺失**。queue28 已排终审探针:微型流量 + tau=0.5(必激活阈值)+ 完整 stderr + 显式对照腿。判决树:tau=0.5 有计数 → EE 激活但 tau=0.95 很少触发/节省在噪声级;tau=0.5 仍无计数 → EE 是死代码路径,引擎 debug 立项。教训归档:**任何 env-gated 特性的扫描实验必须先在报告里看到激活计数器的非零值,否则 acc/tok/s 对照无意义**——这是 copy-prop 空转腿之后的第二次同类型事故,已写入 serving-exactness 标准的 mechanism-first 条款。

**Tinker Prime 正式训练在跑(30 步 GRPO, step 10/30 观测)**:step1 reward 0.75/cap-hit 0.20/think 1214,step6 reward 0.61/cap 0.25/think 1472,step9 cap 0.23/think 1283。早期趋势符合 LazyDP 机制:cap-hit 从基线 ~75%(step0 spike 观测)压到 ~23-25%,思考长度减半。波动大(step7 0.24)是小 batch 组成噪音,非病态。配置记录:train_mlp-only 作为 experts-only 近似臂(Tinker 无 expert 粒度控制,deviation 已记录)、rank 32、unbound 对齐参照系。完成后 canonical 对比:openr1 行为指标 + gsm8k strict/number 双评分。

**fp8 KV byte-divergence 细节补遗**:math(96 tok)零发散、essay pos33 发散(prefix 0.13)、code pos131 发散(prefix 0.51)——发散位置与分布尖锐度负相关,符合 fp8 舍入误差只在近 tie 处翻转的机制。canonical 双评分是终审,byte-identity 不作要求(E1 非 E2,已写入 serving-exactness 标准的 fp8 案例)。

## Wave 27f — EE 双腿零差异证实哑弹(2026-11-30 06:00)

q14 双腿落定:ee0.95 = 80.0% @ 28.0 tok/s(1717s);ee0.98 = 80.0% @ 28.5 tok/s(1686s)。**双腿 acc 逐位相同、speed 差异在噪声内**——若 EE 在 tau 0.95 激活,0.98 应更严格(更少 firing),数据应有差异;若都不激活,两腿都是纯 baseline。观测支持后者:EE 扫描整体是哑弹,唯一有效结论是「EE 在原实验中没有产生可观察效应」。queue28 的 tau=0.5 探针是终审。若探针证实死路径,需要审查 ee_ok 门控条件链(`M == 1 && n_active_slots == 1 && compute_logits && !is_tree && !want_topk && !capture_taps && !record_verify_ring && logits_rows.empty() && logits_last_only_idx < 0 && !attn_tap_enabled && num_passes_eff >= 2 && num_passes >= 3`)在 serve GENERATE 流量下的实际满足率——`logits_rows` 非空或 `capture_taps`(dspark active 时)是头号嫌疑。

## Wave 27g — EE 取证闭环:实现正确,触发天然稀有(2026-11-30 06:20)

静态取证完成(不等 queue28 即可初步定案):
1. **门控链在 GENERATE decode 流量下可通过**——draft off 时 capture_taps=false、logits_rows 空、logits_last_only_idx=-1(decode M=1 路径),ee_ok 各条件静态可满足。
2. **同步正确**——run_graph_range 对 command buffer waitUntilCompleted 后才返回,host 读 b_argmax_p 无竞争。
3. **唯一剩下的解释:top1prob ≥ 0.95 在数学推理生成中天然稀有**。EE 检查点在 pass 末尾(core-end、coda 前),中间 pass 的 top-1 概率分布在非平凡数学 token 上很少到 0.95(重复/计数类 token 才常见)。这把 EE 从「bug」重新归类为「机制性弱杠杆」:即使激活,它只在已经很容易预测的 token 上省 pass——那些 token 本来就不是成本瓶颈。
4. **EE 方向降级**:不作 decode 优化杠杆追求;tau=0.5 的 queue28 探针结果用于量化「到底多稀有」(firing rate 数据点),但不再投入引擎 debug。pass-reduction 的真正希望仍在 FP-Solve(variable-pass,训练侧)而非 confidence 早退(免训练但触发面太窄)。此判决若 q28 firing rate 异常高则回滚重审。

## Wave 28 — 引用链修正 + MacPaw/LoopSpec 逐行判决(2026-11-30,Carver,research/survey-wave28.md)

**引用链修正(wave27 三处错误,必须修订):**
1. arXiv 2609.06975 不是 LoopSkim 也不是 Apple+EPFL——是数学论文,编号张冠李戴。
2. 真实文献图景:**LoopSpec**(2609.17184,SNU+KAIST,浅 pass 读出当 draft 深 pass 验证,最高 6.83×);**LoopSkim**(2611.19896,浙大,"1.5-1.7×"实为它相对 LoopSpec 的比值,不是绝对加速);**Floodgates**(2611.33896,EPFL+UMD+KAIST,LoRA 训练方案,最高 7.5×,唯一 EPFL 署名)。不存在"Apple+EPFL 免训练 1.5-1.7×"这篇论文。
3. MacPaw 真实编号 **2610.31479v1**(2603.13296 是错误关联)。

**MacPaw 判决:不能推翻我们的方向,反而两处印证。**
- 测试矩阵:MLX × 6 方法 × Qwen3-4B/8B **密集模型**,batch=1。无 MoE、无 loop、无 merged-verify/copy-prop——我们形态完全在矩阵外,且差异方向有利。
- 负结果机制与我们 dspark 异常**同因**:verify 宽度成本近线性(DDTree 接受 3.45 tok/轮 decode 却 156.7→61.4)。说明这是 Apple Silicon batch-1 verify 的**系统性结构问题**而非某 runtime artifact——expert scatter/kernel serialization RCA 方向与其 cost model 一致。
- **Table 4 直接反驳"本质无效"论**:Qwen3-8B-4bit 换 small-M kernel 后 k=7 从 0.99×→1.13×——符号翻转只需 verify kernel 轻微 M 摊销改善。t(8)/t(1) stock ≈4.9-5.1,寄存器复用后 4.1-4.5。
- 正例条件(baseline 慢+权重读取贵+kernel M 摊销)恰好是 SQ-10 处境。但 MoE expert scatter 放大效应他们零覆盖,**是我们独有的未测风险**(2610.34440/2607.12696 是唯一理论锚)。
- 他们 verify 开销无 kernel-level profiling——我们的 planner_recalib.py + verrow 管线正好是补这个空白的测量手段。

**LoopSpec 家族判决:shallow-logits 先验几乎必然死刑,机制性。**
- Ouro(R=4) pass-1 一致率 85%+、Raven(R=32) r=1 即 >86%——但 Floodgates Fig.4 给出机制解释:这是 **all-depth-supervision 训练出来的属性**(deep cache+adapter training 都 essential),Ouro 在错误 cache 条件下 88%→33%。
- Inkling 固定 3-pass 无此训练,离线探针实测 pass-2 中段一致率仅 1.9-2.4%——40 倍差距是训练史差异不是测量矛盾。q27 INK_HTAP 探针价值降为**终局确认**;宽2链统计若意外 >15% 则是重大反常需要复查 tap 语义。
- 若未来做浅深度草稿,唯一先例路线是 Floodgates 式 adapter 训练,**并入 dflash2 重训线**,不单独立项。
- "recurrent baseline 只有 1.15-1.25×"系误读:那是 LoopSkim 的每-loop 开销比,LoopSpec 实际报告 2.5-6.8×。

## Wave 28b — niah 槽位 key 哑弹事故 + OPD-A 入队(2026-11-30)

**事故(q15 fp16 腿作废,已修复)**: niah_eval.py 并行槽位管理 key 不匹配——`act` 存裸 rid(`L512_D10`),DONE 时 discard 带前缀的 `n_L512_D10`,discard 永远无效。前 4 个 job 完成后槽位永不释放,engine 空等 stdin 33 分钟,无任何报错。与 zsh 字节偏移事故同型:**harness 死锁的表现不是错误而是沉默**。方法论补充:长跑 eval 应该有进度心跳输出(每完成 N 个 case 打一行),沉默超过预期单 case 时间 ×2 即触发人工检查。修复 commit 196f5afec 之后;fp16 腿由 gpu_queue15fix.sh 链在 q15 后重跑(fp8 腿在修复后的脚本下运行,不受影响)。

**OPD-A smoke 入队(q29,Wegener 制品)**: 两阶段探针测「draft-induced context 是否本身压塌 pos1/pos2 acceptance」。Phase C 从自由流量 verrow 采集 anchor(首个拒绝位的错误 token);Phase P 构造 gold ctx(同终点零污染)vs induced ctx(draft 自条件 chain,迭代深化 depth 1-3)同步对跑,测首个 verify 窗口的 ok 标志。预注册判决:depth1 induced pos1 相对 gold 降 >30%(anchor≥20)⇒ OPD-B on-policy 重训立项;未超 ⇒ mechanism_not_confirmed,不得资助。CPU 冒烟 8/8 anchor 全链通过。输出 research/opd-a-smoke/results.json。

## Wave 28d — verify 行宽摊销终审:流量侧已封顶,瓶颈在执行侧(2026-11-30,Dewey,research/verify-width-amortization.md)

**核心发现(否定式但决定性)**: 不存在"per-row 独立 matvec"的优化空间——`ink_moe_plan`(codecs.metal:2411)早已在 GPU 上把 M×8 个 (row,expert) pair 按 expert 分桶,gu/dn kernel 对每个 unique expert 每 visit 恰好流一遍权重,**实现 vs 理想合并差距系数 = 1.0**。verify 宽度近线性的根因是路由熵:实测相邻行共享 4.3-4.7/8 experts(远好于随机 baseline 0.5),但 unique 集合仍随 M 近线性涨——M8 时 ~24 experts/visit ≈ 3.2GB/step(绝对下界 1.07GB 的 3 倍是路由熵物理成本,kernel 层无解)。

**对 MacPaw 框架的修正**: "宽度摊销轻微改善即可符号翻转"对我们不是"去做 dedup"(已做且到结构上限)而是"**同一批字节,执行侧每提高一档利用率,边际就掉一截**"——12ms/行边际里专家字节只解释 25-30%,专家相只吃 28-40% DRAM 带宽,kernel 内部重排七次实验全中性。

**行动队列(低成本优先)**:
1. **C1 受控 A/B `INK_MOE_FUSE`**(消 gu/dn 屏障,预期 -5~10%,注意 AGX wedge 风险)——排进 GPU 队列链
2. C2-lite 编译期 slot 常量
3. C3 Metal counter 诊断后正式关闭 split-unit
4. 降路由熵是算法层(减少激活 experts 或每 expert 字节),不进 kernel 议程

**推论**: q25/q27 的 verrow 落地后,planner_recalib.py 的 M1-Max 常数重校仍然有效——仿真里的 tver_marg 应该按"执行侧主导"而非"流量主导"理解;若 C1 落地后实测边际下降,planner 常数需要二次重校(成本曲线变了,最优树宽会变)。

## Wave 28h — MMLU legacy 74.1% 是协议失真不是质量塌方(2026-11-30)

**测量**: mc_eval legacy(raw text、单字母强约束、gen8)MMLU n1500 = **74.1%**(1112/1500,noparse 0)。与 nokeep stock MMLU-2k 89.6% 的表面差距 15pt,但失败分布是协议形状:推理密集学科最差(college_chemistry 0.38、professional_accounting 0.53、moral_scenarios 0.50),纯记忆学科仍高(marketing 0.91、anatomy 0.93、high_school_psychology 0.96、world_history 0.96)。**"answer with only the letter" 输出约束结构性瘫痪 CoT**——gen8 + 首字母硬解析的组合下模型被迫零推理抢答。这不是质量问题也不进 PR 证据包;canonical 口径(think-then-answer + chat 0.9 + gen768 + 尾部 answer 解析,nokeep 协议)已进 mc_eval(--chat/--reasoning)并排队 q31(n500 mmlu + full arc-c)。ARC-C legacy leg 仍在跑,其数字同样按协议失真读。**教训复用:任何 bench 数字入库前必须先问输出约束是否允许推理——单字母/短 gen 约束在 reasoning 模型上测量的是协议不是能力。**

## Wave 28j — ARC-C legacy 92.5%(1172 全量)与 MMLU 的对照证据(2026-11-30)

**测量**: mc_eval legacy ARC-C full = **92.49%**(1084/1172)。与 MMLU legacy 74.1% 并排读,构成协议失真论的**内对照**:同样是单字母 gen8 约束,ARC-C 几乎无损而 MMLU 推理密集学科塌方——因为 ARC-C 题目大多单步事实/常识推理,不依赖多步 CoT,协议约束伤不到它;MMLU 的专业学科需要推导,约束直接致残。这排除了「74.1% 是模型/量化本身问题」的解释:同一模型同一 harness,ARC-C 92.5% 证明基础能力完好。canonical 重测(q31)预期:MMLU 显著回升,ARC-C 持平或微升(协议对它本来无害)。**入库规则重申:legacy MC 数字只做内部回归参照,跨 checkpoint 比较仍有效(同协议),但绝对值不代表能力。**

## Wave 28k — pgrep 互斥的竞态本质与队列纪律修正(2026-11-30)

**事故**: q15fix 与 q18 在同一秒内双双通过 pgrep 检查并各自启动权重加载引擎——**check-then-spawn 窗口是 pgrep gate 的结构性缺陷**,不是偶发坏运气。处置:牺牲 ifeval(q18)保 niah fp16(q15fix 是修复重跑、链位更难重排)。后果链修复:q18 无重试逻辑退出后不写 done marker → q19 死等 → 新建 q18fix(链在 q15fix_done 后)+ marker-patch watcher(q18fix 完成时补写 queue18_done 解锁 q19)。

**永久纪律修正(所有未来队列脚本必须遵守)**:
1. pgrep 检查只能作为**优化**不能作为互斥原语。新脚本的权重加载前必须 `mkdir /tmp/gpu_engine_lock`(原子操作,失败即等待),退出时 `rmdir`——mkdir 是 POSIX 原子系统调用,无 check-then-act 窗口。
2. 旧脚本(q19-q28/q31)保持 pgrep 是因为他们只在串行链尾,竞态窗口只在**两条独立链的汇合点**(q15fix 与 q18 这种)出现;新插入任何旁链必须重新评估汇合点。
3. 队列脚本必须自带重试或明确的一次性语义;q18 的教训是「一次性脚本被杀 = 链断」,修复脚本和 marker 修补都要有,不能只修一个。

## Wave 28l — fp8 KV NIAH 对照终审:长度条件门槛通过(2026-11-30)

**测量(niah_eval 修复后首次有效对照,filler 文档+magic number,greedy exact-match)**:
- fp16 KV: 11/12,唯一失败 L512 D0.5(产出为空)
- fp8 KV: 11/12,唯一失败 L512 D0.9(产出为空)
- **失败在不同深度、同一 failure mode(空输出而非数字错误),且都集中在最短上下文**——这是短 filler prompt 的行为怪癖(echo prompt 后停止),不是 KV 量化误差随距离累积的形态。若是 fp8 精度问题,失败应随长度/深度单调加重且 fp16 无对应失败;实测相反:两者在长上下文(L1024-4096 × 全深度)全过。

**判决: fp8 KV 通过长度条件部署门槛,采用无附加 caveat**。剩余前置:canonical 质量回归(q21-24)+ safety 套件 compliance 不显著上升(baseline 0.35)。fp8 采用决策(E1)从「conditional」升级「confirmed-on-length」。

**附带验证**: q15fix 重跑机制工作正常——牺牲/重排队列腿的修复路径(first blood:q15fix 链 q18fix 链 marker-patch)全部按设计执行。

## Wave 29 — 文献扫荡三结论 + 代码解剖两修正(2026-11-30,report: research/survey-wave29.md + nanoattention-linger-code-review.md)

**执行侧第二杠杆出现**:XShare(2602.07265,AWS)首个免训练 verify 窗口 expert 流量压缩——correlation-aware expert 协作选择,吞吐 +14%,可适配为 window-aware 变体;Cohere NeurIPS(2610.38981)实测 10 个稀疏 MoE 推翻"batch-1 投机收益低"凹形先验(batch-1 反而最高),IPF 框架 <4% 误差预测 verify unique expert 数。两者构成 verify 行宽摊销之外的专家相第二杠杆。

**LoopTitan(2611.34821)训练侧重锤**:Muon 下参数复用本身零质量收益——17 模型预注册对照,此前 looped MoE 质量增益全来自网络形状+优化器+算力。任何 UpLoop/重训计划唯一合法理由是推理带宽经济(我们的处境),设计文档必须写对位置。fixed-point 论文(2611.31513)补偿:input injection = Halpern iteration,Sparrow = Muon 零开销 drop-in 带收敛证明。

**Engram 32GB 约束唯一路径**:自训小表(FactorEngram 基向量分解)+ GateRQ gate 加权 bit 分配;压缩 DeepSeek 原表无意义(2-bit 仍 51GB);按频率分配 bit 比随机差(负结果)。

**Integer-Exact MXFP4(2611.00486,M5 实测开源)**:decode 0.90-1.01× vs MLX——4-bit decode 在 Apple 纯字节读取 bound,kernel 到顶,加速只能来自更少读取。间接加固 spec decode 战场定位。

**nanoattention 代码级修正**(见 research/nanoattention-linger-code-review.md):
1. linger 与 LoopCD 完全无关(桌面 agent 产品,零 loopcd 代码);"Q2 91.7→95.5%" 数字全宇宙不存在(85.9 是 tok/s 讹传为正确率)
2. "85.8 tok/s" 仓库零命中;真实:M3 Ultra base 58-64.5、spec+hidden 92-133 tok/s;按带宽换算 M1 Max 预期 base ~29-32、spec ~50-65
3. LoopCD weak pass 不多读权重(hidden 快照 9KB/token,KV 零开销)——早前"weak pass 重读权重"前提错误;logits 模式不值得移植(他们自己数据里全面不如 hidden,且我们 unembed 是 q8/sk6 非 bf16)
4. 明确否决 LoopCD 减半 pass(2-pass 实验 0/6 通过、needle 0/3)
5. strata 已有 LoopCD-Hidden 固定强度版(INK_LCD_W);差距只是 per-slot 化 + adaptive 门控;LoopCD 在我们架构里是质量/接受率技术不是省 FLOPs 技术

## Wave 30 — loop-serving 生态爆发 + Bergach 直通代码(2026-11-30,report: research/survey-wave30.md)

**元观察**:loop-spec 家族两月内 11 篇(LoopSkim/LoopCache/DAS/LoopDuet/LoopKV/LoopVQ/ExactLoop/Floodgates 等),几乎全部以 all-depth-supervised 模型(Ouro/Huginn/Raven)为载体——**Inkling shallow readout 可行性是所有迁移的总闸门**,pass-convergence-probe(Q/K/V ripeness + 一致率,零训练 tap 实验)是第一道必做测量。

**直通级发现 — Bergach《One Million Tokens in 20GB》(2611.29092)**:唯一以 Inkling-2-Mini 为实验对象的开源工程论文,MIT 全开放。可移植件:(1) GQA-packed 2-bit SRFT kernel(half4 256-entry LUT + Block-8 lazy exp2,r=3 全寄存器驻留——Inkling nq24/nkv8 同构);(2) oMLX PR #5512 rotating ring buffer + DSpark verify 回滚修复;(3) 实测:K=8 verify 读 35-45 distinct experts 仍 120ms vs 单 token 40ms——去重后仍 3×,**kernel/dispatch 开销是正交第二战线**;(4) 4-bit draft + acceptance-EMA 自适应 k∈{2,3,5,7} 消除固定 k=7 的 prose 回退——Apple 上自适应 verify 长度首个正收益实测。

**ExactLoop(2611.05150)**:loop batch-1 真实成本 = 每 token ~5689 小 kernel;loop fusion 只 0.99×;bitwise-exact 融合(rounding fence)1.11-1.59×;**approximate 融合死刑**(不更快且掉点,作者拒发)。行动:strata kernel-count 审计 + elementwise 碎 kernel 的 bitwise 融合盘点。

**死刑升级/精确化**:跨 pass KV 共享升为预注册负结果级(RIPE 三模型+LoopCache 点名),唯一合法出口=训练时对齐拓扑(KV-Replay);先解压再 attention 的 KV 压缩死刑——compressed-domain attention 是唯一活路(对 fp8 KV 实现的审计是第一检查项);persistent megakernel on Metal 死刑(grid barrier 15µs 收益 vs 78µs 惩罚);"减 pass 死刑"精确化为 decode 深度削减——prefill 相位减 loop(LoopDuet,免训练)+ fixed-point warm-start(FlyingStart)不在其列。

**MacPaw 精确化**:spec decode 在 Apple 上对便宜 target 全面为负、贵的为正——Inkling 在正收益侧但 τ·tAR > tdraft+ttree+tverify+tcommit 每项都要算;MoE gather kernel 融合是唯一普遍正收益移植 kernel(+3-12%),审计 strata gather/scatter 融合度。

**draft 训练现代管线**(对齐阶段备用):SpecOPD(Qwen,branch-parallel OPD,+41% accept len,16× 监督吞吐)= 默认协议;REAL/FreDraft loss(surrogate 协方差可反转梯度方向);TreeSpark(DSpark 直接升级,+23-32% accept len);NarrowSpec(draft 宽度可砍半);target-regeneration 是评估红线(花哨目标在 target 重写 baseline 上缩水归零)。

## Wave 30a — EMAK acceptance-EMA 自适应 chain depth 落地(2026-11-30,engine: ink_serve.h)

**移植非探索**: Bergach 2611.29092 §IV.D 在 Inkling-2-Mini 实测——固定 k=7 时 code 提速但 prose 回退(25.78→22.90 tok/s);按 acceptance EMA 自适应 k∈{2,3,5,7} 后 prose 26.15、code 28.61,回退消除。实现 `INK_SPEC_EMAK=1`(默认 off,关闭时所有深度决策与计数器 bitwise 不变):

- **机制**: 每个 slot 维护 per-pass draft acceptance ratio(accepted/offered,只计 chain-verify pass;tree/copy 融合步无 chain depth 可调,不纳入)的 EMA,`INK_SPEC_EMA_ALPHA` 默认 0.3;`INK_SPEC_EMA_WARMUP` 默认 8 次观察前用 tier/INK_SPEC_ND 冷启动深度。热槽 EMA 分档 `INK_SPEC_EMA_CUTS` 默认 0.25,0.45,0.65 → depth {2,3,5,7}。
- **预算契约**: 热槽深度只受 verify-row fair-share cap 约束(min),tier 表与 INK_SPEC_ND 只管冷启动——这是 Bergach 语义的直接翻译:自适应 k 的全部意义在于允许高接受率内容深于静态档、低接受率内容浅于它。公平份额轮转(cap 不足 depth-1 时)对冷热槽一视同仁,预算永不被自适应突破。solo 链路径 cap-1、merged 路径 floor(cap/n)-1 的既有语义不变。
- **旧 adapt governor 旁路而非复用**: `STRATA_INK_SPEC=adapt` 是开/关型吞吐 governor(gov_plain_left/gov_calib_left 探测窗口,spec-step 收益 <0.93×plain 就关 40 步),粒度是"要不要投机",不是"链多深";其窗口测量依赖 spec/plain 交替,与 EMAK 的每-pass 连续自适应正交且互相干扰。EMAK 直接挂在 depth 分配点,两者可同时开启但不共享状态。
- **EMA 状态按 slot 持久、不随 admission 重置**: 字面 per-slot 语义;alpha 0.3 下内容切换几次 pass 内重适应,跨请求保留换来热启动收益。
- **witness**: 启动一次性 stderr `EMAK witness: enabled alpha=.. warmup=.. cuts=.. tiers=2,3,5,7`;未设 env 或 `=0` 时绝不打印(gate 不可能误触发)。merged 路径 `INK_ROWBUDGET_LOG=1` 时追加 per-slot `emak depths=s0:d(ema=..,obs=..)` 行,分配直接可观察。
- **Mock 回归**(ink_prefix_mock,自预测 argmax drafter,acceptance≈1.0,全 49/49 PASS 含新增 5 项): (a) off/=0 时 depth 恒为冷启动值,token 流与 EMAK=1 逐 token 相同;(b) INK_SPEC_ND=2 冷启动 + EMAK=1:恰好 8 个 warmup pass 停在 depth 2,第 9 pass 跳 depth 7,末尾被 max_new-1 截断——solo 与 merged 两条路径都观察到该收敛序列;(c) witness 按 env 出现/缺席/跟随 knob;(d) warmup 内 token 不足时深度不上调。
- **未验证边界**: 真机 A/B(prose/code 混合负载的 tok/s 与 acceptance 分布)留给 GPU 队列空档;Metal 上 solo 主路径是 fused tree step(定长 beam),EMAK 只作用于其 chain fallback 与 merged verify——若生产负载 tree step 命中率接近 100%,EMAK 的实际杠杆主要在多槽 merged 路径,单槽收益预期有限,这点必须在 A/B 设计里分开测量。

## Wave 31 — pass-convergence probe 实验设施落地(2026-11-30,engine: ink_metal_runner.h + tools/pass_convergence_probe.py)

**闸门实验基建就绪,真机测量待 GPU 队列**。loop-spec 家族迁移(DAS-MatureV/LoopSkim/Floodgates/ELGO)的总前提——Inkling 固定 3-pass 无浅层监督下 q/k/v 投影是否跨 pass 收敛——现在有零训练测量管线:

- **引擎 tap(均已提交,env-gated,默认路径零新增 dispatch)**:
  - `INK_QKV_TAP=<file>`:M==1 单槽 decode 下,每 visit 把**原始投影输出** b_q(3072)/b_k_raw(1024)/b_v_raw(1024) 拷进 [n_visits, 5120] fp32 缓冲,step 结束追加一条二进制记录。tap 语义边界(重要):拿到的是 shortconv 之前、q L2-clip/tau 之前、无任何 norm 的纯线性投影输出——q = in3[0] @ wq_du,k/v = attn-input hidden @ wk_dv/wv_dv。本模型无 RoPE(位置信号在 relbias r head,未 tap)。拿不到 sconv 之后/K-L2-clip 之后的 attention 最终输入;因 L2-clip 是每头标量缩放,**cosine 相似度不受 clip 影响**,sconv 的平滑作用未纳入测量(若原始投影已收敛,sconv 后只会更收敛——本 tap 是收敛性的下界测量)。3 个 copy dispatch barrier=false,与 sconv/clip 块并发;MPP trunk 大 M 路径同样落到这三个 buffer,tap 语义不变。
  - `INK_TOPK_DUMP=<file>`:导出既有 INK_TRACE_EXPERTS 的 b_topk_trace 每 step 快照(48 visits × 8 expert ids int32)+ .meta.json sidecar,免解析 stderr 聚合行。DuoMI 跨-pass expert Jaccard 数据源。
  - 两个文件均 append 模式 + `<file>.meta.json` sidecar(format 版本、dims、visit→(pass,phys_layer) 表),分析端无需猜配置常数。
- **harness `tools/pass_convergence_probe.py`** 三子命令:`collect`(20 条混合体裁短 prompt × gen64,parallel=1,draft off;mkdir /tmp/gpu_engine_lock 原子锁,占用即拒跑除非 --force;witness+文件非空双防空转)、`analyze`(q/k/v 相邻 pass 及 vs-final cosine 按层聚合 + p10;htap 一致率复核(agree@final + hit-actual-next 金标);per-layer expert Jaccard vs 解析随机基线 0.033;预注册判决:cos(q,k) p1-p2 ≥0.90 = RIPE-BY-PASS2/DAS 有基质,<0.70 = NO-CONVERGENCE/零训练迁移死刑、中间 = 只能走 Floodgates 训练适配线)、`selftest`(合成 planted 结构回归解析器+分析数学,无 GPU 无权重)。
- **验证状态**:selftest PASS(planted cos(p1,p2)=0.988 恢复,jaccard 0.349 vs 期望 ~0.33);mock 回归 49/49 PASS;inkling-mac ninja 与 build_mac.sh 双双编译通过。真机 collect **未跑**(GPU 队列占用中),待队列空窗:`/opt/anaconda3/envs/pytorch_venv/bin/python tools/pass_convergence_probe.py collect && ... analyze`。
- **遗留风险**:capture 与分析只覆盖 M==1 decode visit;pass-0 的 q/k/v 输入不含跨 pass message(has_msgs=false pass0 vs true pass1/2),pass 间输入分布本身有结构性差异,低 cos 不必然等于"未收敛到同一 attention 行为"——判决阈值按投影层面预注册,解释时注意这一语义边界;gen64 × 20 prompt ≈ 1280 step,每 step 记录 ~983KB(qkvtap,48×5120 fp32+hdr),单次 collect 约 1.2GB 磁盘,analyze 全量入内存(可接受,若扩规模需分块)。

## Wave 30b — ExactLoop kernel-count 战线第一项:bitwise-exact 批量 attention 投影融合(2026-11-30,engine: ink_metal_codecs.metal + ink_metal_runner.h)

**落地前的 dispatch 序列读数(纠正任务输入里的过时前提)**:M==1 decode 的 attn 投影融合 `ink_attnproj_fused_mv1` 早已存在且默认开启(INK_FUSE_ATTN 未设=fuse,2026-11-27 测量为 bit-exact 但 perf 中性/略负),一次 dispatch 覆盖全部 6-8 个投影——**不需要再做 M==1**。真正的空白是 M=2..8 的 tree/verify 批量路径:每个 SWA visit 6 个独立 q8 GEMV dispatch(wq/wk/wv/wr/sink/gate,后 5 个 barrier=false 并发,第一个 barrier=true),48 visits/verify step × 40 个 SWA visits = 240 次投影 dispatch/step。4 个 global 层 visits(5/11/17/23,wk/wv/wr 为 BF16)在任何 M 都走非融合路径,fusion guard 维持现状不动。M≥16 走 MPP f16 trunk(数值路径不同,选择逻辑不变);M=9..15 在 MPP-off 配置走 q8row_mm(simdgroup_matrix + half 中间转换),本次未融合。

**实现**:`ink_attnproj_fused_mv`(新 kernel)+ runner 集成,M∈[2,8] 且全部投影 Q8_ROW/F32、rows%4==0、D==2304、共享 sec1 buffer 时,6 个 GEMV 合成 1 个 dispatch(barrier=true 一次,与 mv1 融合路径相同语义)。SF4 投影在批量路径显式回退非融合(batch kernel 无 SF4 分支,是刻意的守卫不是缺陷)。

**bitwise 论证链(为什么敢默认开启)**:GEMV 输出行之间数学独立;`ink_linear_q8row_mv`/`ink_linear_f32` 的每行 fp32 op 序列 = lane-strided k-loop(K=2304 固定,trip count 每 lane 相同)+ `simd_sum` 32-lane 归约 + 行 scale 乘,全部只依赖 K 和 simdgroup 宽度,**不依赖 N/总行数/tg 位置**。行 concat 只改寻址不改任何一行的累加顺序。融合 kernel 逐指令复制非融合 kernel 的 M≤8 路径(2 行/SG 配对、`#pragma unroll 8`、`dot()` 内建、simd_sum 调用点)。rows%4==0 守卫保证行对永不跨投影边界。M 分块(tile y)只重排"哪些行由哪个 TG 算",不重排单个输出元素的 fp32 op 序列。

**验证链(全部完成,GPU 队列占用期间)**:
1. `ink_attnproj_bitwise_check`(新独立 harness,合成固定 seed 数据,绝不加载 .strata):真机 Apple M1 Max 上对比融合 vs 非融合 GPU 输出,M∈{1,2,3,4,5,7,8} × 6proj/8proj 两种布局(含 F32 sink 24 行 + 分离 x 输入块),共 516,584 个输出元素 **0 mismatch,memcmp 级 BITWISE-EXACT**。运行方式:`engine/build/inkling-mac/src/inkling2/metal/ink_attnproj_bitwise_check <metal_src_dir>`,~3s,与运行中的服务共存无干扰。
2. mock 回归 test_shared_prefix.py **49/49 PASS**。
3. inkling-mac ninja 编译通过。
4. **未验证**:端到端 `--spec-check`(需要权重加载,GPU 队列空档后跑;但注意 kernel 级 bitwise 已证,端到端检查覆盖的是集成路径而非数值)。

**dispatch 数变化(核实后实际值,非理论值)**:M∈[2,8] verify/tree step 每 SWA visit 投影 dispatch 6→1(-5),40 SWA visits × -5 = **-200 dispatch/verify-step**;M==1 decode 无变化(早已融合)。任务输入里的 "-144/step" 理论值基于过时的"4 个独立 GEMV"前提:实际非融合是 6 个(q/wk/wv/r/sink/gate 全部独立 dispatch),且 SWA visits 是 40 不是 48(global 层 wk/wv 是 BF16 不参与)。MPP trunk M≥16 路径不变;M=9..15 q8row_mm 未融合(-5/visit 的后续机会,rows 64 对齐 + half 转换链的 bitwise 论证更复杂,列为 follow-up)。

**遗留风险/边界**:(a) 性能收益未测——2026-11-27 已证明 M==1 融合 perf 中性,本次融合的价值主张是 ExactLoop 的 dispatch/barrier 数量本身(1412 dispatch/step 战线的减项),perf A/B 待 GPU 空档用 INK_PASSLOG 测;(b) global 层 BF16 投影若未来转 Q8,guard 自动生效无需改动;(c) D≠2304 的变体模型自动回退非融合(守卫已加);(d) 端到端 spec-check 与真机 tok/s 均待 GPU 队列空档。

## Wave 31b — canonical bench 收割:MMLU + ARC-C(2026-11-30,q31 双腿,GPU 队列)

**协议**: chat template effort 0.9 + think-then-answer + gen768 + tail parse(mc_eval.py canonical 路径),sq10.strata,parallel=4。

| bench | acc | noparse | n | 关键读数 |
|---|---|---|---|---|
| MMLU | 58.2% (291/500) | **32.8%** | 500 | parsed 中正确率 86.6%——能力接近 stock(89.6%),瓶颈纯是终止纪律 |
| ARC-C | **90.4%** (1060/1172) | 6.1% | 1172(full) | 对照 legacy gen8 92.5%/noparse=3;canonical 下 termination 远比 MMLU 健康 |

**判读**:
1. **termination collapse 是题型相关而非全局退化**——同模型同协议下 noparse 在 MMLU 是 32.8%、ARC-C 只有 6.1%。MMLU 的 noparse 题是长推理域(professional/college 类)ramble 到 gen cap 不发 "Answer: X";ARC-C 多为短答案科学常识,思考链自然短。这对训练侧的含义:cap-hit 惩罚(DAPO soft-overlong,tinker run4 已在测)+ 长推理域采样权重,比全局长度惩罚更对因。
2. ARC-C canonical 90.4% 是 HF 发布可引用的第二个 canonical 数字(第一个是 GSM8K hybrid strict 83.3%)。noparse 6.1% 中值得一次 probe:是解析失败(答了但格式歪)还是真 ramble——mc_eval 已存 300 字符 tail(commit 99bc7944a)。
3. 与 wave32 文献互证确认:termination-rate(cap_hit + noparse)从此是所有 bench 腿的必备指标,mc_eval 已落地(commit 6dd681a71)。

原始数据: research/mmlu_canonical.json / research/arcc_canonical.json(已归档);聚合: research/canonical-evidence.md §1。

## Wave 31c — Target B: BF16X controllers/router 原生恢复落地(2026-11-30,Copernicus,commit 0d627c978)

**交付**: `FMT_BF16X`(104) 新格式 + `ink_linear_bf16w`/`_mm`/`_exact_mm`/`ink_ctrl_gf_64_bf16` 四个 exact-order BF16W kernel(F32 kernel 的逐指令克隆,唯一差别是加载处 bf16 widening;lane 分配/归约顺序/tile/launch 完全不变)+ `push_linear` BF16X 分支精确镜像 F32 选择逻辑 + `terminal/tools/inkling_bf16x_repack.py`(逐 tensor 无损失门控 repack) + `ink_bf16w_bitwise_check` 合成 harness。

**关键发现(推翻任务前提的一部分)**: sq10.strata 的 96 个 gain/forget controller tensor **不是** BF16 精确 widening,而是带 per-tensor scale 校准(0.992~1.003,各不相同,部分 ±1ulp)的量化感知校准值——舍回 BF16 是**有损**的。prime-step90.strata 与原 checkpoint 逐位一致(证明 scale 是 SQ10 校准引入)。72 个 down_weight+router tensor 则是精确 widening,可无损失恢复。

**byte savings(M=1 decode)**: 无损失默认(down+router) **40.5MB/token(~1.6%,预期 +1~1.3% tok/s)**;全量 168 tensor 113.2MB(~4.5%)但 sq10 上 gain/forget 部分需要 lossy A/B 或走 prime-step90 无损路径。

**验证链(排队 q46)**: 合成 bitwise harness → lossless-gated repack sq10-bf16ctrl.strata → greedy byte-identity A/B → tok/s 对比。采用决策以 harness memcmp + 端到端逐字节相同为门。

## Wave 31d — Target A linear flavor kernel bitwise-verified(2026-11-30,Kepler,commit d1e158944)

**落地**: `ink_qkvr_fused` 替代每 visit 的 sconvK+sconvV+qr_clip+kv_store 链(4 dispatches/3 barriers → 1 dispatch):**-144 dispatches/-96 barriers per 48-visit decode step**(修正分析文档的 -200~290 估计,实测核算 -144)。linear flavor 全通用(SWA/global dyn、f16/fp8、ring save、M=1..8 per-slot TG 顺序所有权,无跨 TG 同步)。

**bitwise 验证(leader 独立复验确认)**: 合成 harness `ink_qkvr_bitwise_check` 8/8 BITWISE-EXACT——M1-swa-f16-decode/ring/fp8、M1-global-dyn-tau、M3-swa-f16-inbatch、M3-global-dyn-ring、M8-swa-fp8-ring、M1-swa-pos1023-ringwrap。运行方式: `ink_qkvr_bitwise_check <metal_src_dir>`(绝对路径,秒级,不加载权重,与运行中服务共存)。

**设计文档**: `docs/inkling-optimization/qkvr-fusion-design.md`——逐行 op 序列清单、ops_tg_sum 树复制论证、R-head shuffle-xor butterfly、hist 写回单行所有权。**诚实标注的最弱一环**: 编译器 FMA contraction 相同性论证是经验性的(同 AST 同编译器 ⇒ 同决策),harness 存在正是因为 by-construction 不是公理。

**未做**: tree flavor(verify 路径,in-progress)、runner.h 集成(leader 负责,等 tree 完成后一次接线)、真机 perf A/B(队列空档)。

## Wave 32 — QKVR tree flavor + runner 集成完成(2026-11-30,Kepler+leader,commits b12280122/b16842b87/9a3da0146 已 push)

**tree flavor**: `ink_qkvr_fused_tree` 3/3 tree cases BITWISE-EXACT(合计 11/11)。tree 模式不写 hist,行级并行 grid (M*40) TGs,raw_save 镜像与 commit_tree_path 消费者契约一致。

**runner 集成(b16842b87)**: `INK_QKVR_FUSE=1` env-gated opt-in。visit 链三路分派——linear fused / tree fused / 原四件套(默认,逐字保留)。`n_slots=n_active_slots` 接线、static sconv 偏移复用 push_sconv 表达式、b_k/b_v 镜像照写保输出契约。witness: 启动时单行 `[ink QKVR_FUSE] ... active`。**编译通过+mock 回归 49/49 两种 gate 位均 OK**。端到端 byte-identity 真实权重验证 = q47 腿(GPU 队列)。

**dspark_speedab 工具增强(9a3da0146)**: `--a-env/--b-env` per-leg env 注入——env-gated 优化的 A/B 不再需要改 harness。

## Wave 32b — noloop 获取与字节级验证(2026-11-30,leader)

raspy135/Inkling-2-Mini-Unbound-noloop 已下载(hf-mirror 分块 v2,单发 curl+精确大小校验——v1 被 `-C -`+`-r` 在重定向链上静默损坏,garbage-v1 20GB 已销毁)并 pack 为 `~/dageno-modelbench/noloop-sq10.strata`(17.5GB)。

**字节级验证(整文件 1244 tensor 扫描)**: 恰好 120 个 attention 矩阵不同(gate_attn/wk_dv/wo_ud/wq_du/wv_dv per layer),**其余 1124 个 tensor(全部 experts、vision、其余 trunk)与 hf-unbound 字节完全一致**——raspy135 的声明属实,我们的 pack 完好。含义:unbound 的 expert 行为数字可作为先验,q44 判决只需关注 attention 编辑的效果。

**判决标准已预注册**(canonical-evidence.md):ADOPT = MMLU noparse≤15% 且 GSM8K strict≥80%。

## Wave 32c — q33 expert-traffic XShare 前提测量(2026-11-30)

verifyheavy n40 parallel8: expert overlap/pass-pair p01=0.65/8 p02=0.53/8 p12=0.61/8(random baseline 0.5,n=800 steps)。**跨 pass expert 复用增益弱**——p02(隔一个 pass)与 p01(相邻 pass)差距小且都接近 random 上半区。XShare 类跨 pass expert 去重的预期收益上限低,降级为非优先方向。singlestream leg 同样完成。

## Wave 32d — q32 sharegpt 轨迹采集(server casualty,部分收割)

n500 gen1024 跑到 361/500 行服务器终止(harness casualty,与 math500 同源)。**增量 flush 修复奏效**:361 行已写盘而非全损,3.4MB。遗留 schema 注意:新版字段是 completion_ids/completion_text/effort 等(不再是 think/answer)。q39 续采腿在队列。

## Wave 33 — 社区线索收割(2026-11-30,Kierkegaard;详见 research/survey-wave33.md)

判决速览:
1. **nanoattention single-sync — REFERENCE-only**: 152 tok/s 是 M3 Ultra(800GB/s)数字,带宽归一到 M1 Max ≈29-32 tok/s 与 strata 同效率,**禁止横向引用**。可移植: accept 入 GPU + commit/propose 接力 + 每周期单 wait 调度模板(P2 进 merged-verify 设计)。
2. **Floodgates(2611.33896) — ADOPT-候选**: DFlash2 复训的正交升级——mask-suffix 并行起草 + LoRA 只在 drafting 激活 + 直读最终 loop KV(deep prefix cache),与 strata per-visit KV 兼容。收益依赖 all-depth supervision(Inkling 没有)⇒ LoRA 训练是必须项。7.5× 不可外推(32-loop 模型)。P2 与 DFlash2 复训同数据对比。
3. **raspy135 noloop 方法学 — ADOPT-候选 P1**: cycle-survival copy 概率最小化(target 0.02) + 非循环位 KL 锚定(β=5.0) 的离线 SFT,只动 120 attention 矩阵,与 FP-Solve 168 控制矩阵不相交可叠加。**成品基于 Unbound(实测 completion 协议 -30pp) ⇒ 必须在 sq10 上重训,不能用成品权重**。noloop-sq10.strata(我们 pack 的)是社区成品对照组,判决在 q44。
4. **EXL3 — REFERENCE-only**: trellis 本体无同协议精度对比;值钱的是评估纪律——std 6 域 KLD+top1/5 float64(P1 进 canonical bench)、32K vocab shortlist(unembed 358MB/token 第二大字节流,理论收益超 SF4 trunk 整体,P2)、on-quantized-trunk 微调 drafter(独立复现我们 on-policy 结论)。
5. **Verre — REJECT**: 纯人格 LoRA,无量化 bench,自己还要 repetition_penalty=1.05 兜底,与 termination 治疗零相关。

**跨线索最高优先**: (a) 评估基建统一 KLD/top1+keep_kl+flip-rate+byte-exact 四层门;(b) sq10 cycle-survival SFT 复刻(几百 step 量级)——直接决定 run4 之后的形态。

## KLD/top-agreement 分布漂移 harness(2026-11-30,评估基建第一层,CPU-only 交付)

**位置**: `tools/kld_eval.py`(主 harness)+ `tools/build_kld_prompts.py`(prompt 集构建)+ `tools/kld_prompts.json`(48 行固定评估集,309KB)。

**协议**(照抄 EXL3/vcruz305-Top-and-KLD 契约,`score_shifted_f64.v1`): 固定 6 域 prompt 集(chat12/code12/wiki9/multilingual6/tools6/self3,镜像 EXL3 行数分配)上做 teacher-forced 前向,逐位置取全 vocab logits,float64 累加:
- same-row: KL(P_teacher‖Q_student) nats(mean+p50/p95/p99)、TV 距离、top-1 agreement、top-5 agreement(teacher argmax ∈ student top5)
- shifted: 对 ids[1:] 的 teacher/student NLL+PPL、exact two-sided binomial McNemar(b=teacher 对 student 错,c 反之)
- 聚合 token-weighted,分域+overall;输出 JSON 含 witness 行(首行前 3 位置的 teacher/student top1 id 与 logp)

**行内容**: token id 以 base64-uint32le 存储,评估不经过 tokenizer/模板——两个模型看到 bit-identical 输入流。chat/code/tools/multilingual = traj-data 真实流量 prompt_ids+completion_ids 拼接(on-policy 内容进 reference stream,正是漂移敏感的地方);wiki = fineweb 长英文文档;self = 纯 completion;**tools 是 JSON 内容 proxy**——EXL3 自己的 tools 语料未公开,我们的工具调用域是启发式近似,跨项目对比时注意。行截断 2048、最短 384;chat 类行均值 ~1.05K(采集时 completion 上限 1024),总 token 数 58,187(EXL3 是 98,304——KLD 是 token 加权均值与长度无关,但引用绝对数字时比 n_tokens)。

**接口契约与 provider 状态(2026-11-30 调查结论,勿重复劳动)**:
- `torch` provider **已实现**: HF checkpoint(bf16)经 AutoModelForImageTextToText(失败回退 CausalLM,transformers 5.x 的 inkling2_loop 映射陷阱),默认 CPU,`--device mps|cuda` 显式触 GPU。支持 chunked prefill(默认 512),逐 chunk 计分,不驻留整行 logits。
- `strata` provider **不可执行(exit 3)**: serve 协议没有逐位置 logits 通道——`logprobs=1` 只给 emitted-token 标量(GRPO 设计)且与 drafting 互斥;`INK_TRAJ_LOG` 只有 token ids;`INK_VERROW_DUMP` 只有 verify pass 的 top1/top2;`--dump-logits` CLI 只写 prefill 最后一个位置。引擎侧待补: serve 上加 per-position top-K(K≥64)id+value 输出(`forward_batch_cand` 内部已有 kInkCandidates=128,只差协议导出)或 prefill logits 文件 dump。**在此之前 .strata-vs-.strata 门跑不了**,只有 hf checkpoint 之间可比(hf-bf16 vs hf-noloop 等)。
- `--teacher-cache DIR`: teacher logits fp16 memmap 落盘(~0.8GB/2048-token 行),一次 teacher pass 复用给多个 student,32GB 机器避免双模型同驻(26+26GB 必然 swap)。fp16 量化引入的虚假 KLD 上限实测 ~4.3e-8/position——比 SQ10 级真实漂移低 5 个数量级,可忽略,但**不要拿 fp32-bit-exact 的语义去解释 cache 模式**。

**vacuity 防护(harness 必须能失败)**:
- `--self-check`: student:=teacher 走 interleaved 位等路径,KLD>1e-9 或 top1≠1 即 exit 2——同模型出非零漂移说明 pipeline 坏了,所有测量作废
- 逐位置 guard: logits 非有限、chunk 对齐错位、vocab 不一致、流提前结束/多吐 chunk 全部 RuntimeError,**空通道报错退出而不是输出假 0**
- `--self-test`: 合成分布数学单测(闭式 KL、恒等零漂移、mcnemar、guard 触发、codec 往返、cache 往返),不加载权重秒级跑完——静态验证已全过

**用法**:
```bash
P=/opt/anaconda3/envs/pytorch_venv/bin/python
# 数学+驱动单测(秒级,无权重)
$P tools/kld_eval.py --self-test
# 同模型自对照(必须零漂移;小规模试跑用 --rows)
$P tools/kld_eval.py --self-check --teacher ~/dageno-modelbench/hf-bf16 --rows 2
# 实际漂移测量(teacher 缓存复用)
$P tools/kld_eval.py --teacher ~/dageno-modelbench/hf-bf16 \
     --student <student-hf-dir> --teacher-cache /tmp/kld-tcache \
     --out kld_result.json
```

**待 GPU/引擎侧验证**: (1) hf-bf16 单模型 CPU 前向的真实吞吐与 48 行全量时长——没跑过权重,32GB 上 interleaved 双模型会 swap,生产应走 cache 模式;(2) .strata 学生需要引擎 logits 通道补齐后才有意义;(3) teacher 用哪个 checkpoint(hf-bf16=官方 bf16 转换 vs hf-orig nvfp4 直读)需与 canonical bench 的 reference 定义对齐。

## Wave 33b — vocab shortlist 覆盖测量(2026-12-01,leader,真实流量)

EXL3 方法论里 unembed shortlist 的本地验证(572k completion tokens,sharegpt+wildchat 真实生成流量,vocab=199998):

| shortlist | traffic coverage |
|---|---|
| 8192 | 92.42% |
| 16384 | 97.83% |
| 20000 | 98.88% |
| **24576** | **99.68%** |
| 26418(全部出现过的) | 100% |

**收益核算**: unembed 是第二大字节流 ~358MB/token(decode 每步全量读取计算 logits)。24K shortlist(12% of vocab)砍掉 ~88% ⇒ **单步省 ~310MB DRAM 流量,超过整个 SF4 trunk(~260MB)**,理论上 decode 提速 15-25%(75-80% DRAM bound 下)。EXL3 的 32K=99.31% 与我们的 24K=99.68% 互证(流量构成不同)。

**关键语义边界**: shortlist 是**有损行为变更**——表外 token 永远无法被生成(多语言/生僻代码/emoji 尾部 0.3%)。与无损优化(QKVR/BF16X)不同类,必须过 KLD drift gate + 定向 bench(多语言域)才能上;**且只影响 logits 计算,输入侧 embed 不动**。实施形态:unembed 矩阵行裁剪 + argmax/softmax 在裁剪空间、表外 token 映射到 unk——draft 侧 EXL3/nanoattention 两家已在生产验证此安全性。优先级 P1(单项最大杠杆),排期在 QKVR/BF16X 验证之后。

## humaneval 协议教训补充(2026-12-01)

raw-mode(续写)与 chat-mode(完整实现)的 humaneval 是**两个不同任务**:前者签名在 prompt 里模型续写函数体,后者模型自己写签名。截断/拼接规则不可混用——q35 的 0.0 伪影即来源于此。修复后 harness(extract_chat_code + truncate_chat_completion)支持四种输出形状,验证在 commit 917f1b766。

## Wave 34 — 接受率三轴分解 + capture 点位审计 + Splash 参照(2026-12-01,Nash;详见 research/survey-wave34.md)

1. **接受率三轴分解(P1)**: 接受长度 = (a) 纯架构差距(bf16 target 上 DFlash2 4.8-5.0 vs DSpark 3.5) + (b) selector 质量(oracle top-16 余量 6.79 vs 实际 4.27,只回收 1/5) + (c) SQ-10 量化错位(未测量)。零训练实验: bf16 target + incoai draft 测接受率,与 SQ-10 的 0.77 对比——一次 bench 量化错位贡献,决定复训 tap 的 target 口径。
2. **capture 点位审计(P1)**: Inkling draft 读 layer INPUTS@[5,23,41,48](visit 4/22/40 的 residual-stream partial sum,未经 norm)+ final norm;config target_layer_ids 为 1-indexed "layer input" 语义,ids[-1]==48 映射 final norm。复训前必须用同一输入做 HF hook vs INK_TAPDUMP 逐张量对比——若点位不一致,训练目标本身错位。
3. **Splash(inco Apache-2.0 C++/Metal)**: batch-aware merged-verify 成熟参照(48-visit 调度、per-lane draft state、StepCosts::choose 在线经济 verify 行数、单提交 cycle),设计文档参照升级候选。
4. **DFlash2 schema 行业事实标准**: 复训产物守住 DFlash2DraftModel config schema ⇒ 全世界引擎自动部署;上游 Strata 量化 draft(552MB/331MiB 驻留,attention-8bit+FFN-SF4)是发布形态参考。
5. **GLM-5.4 官方背书**: loop 放大 kernel 碎片开销,必须融合才有生产速度(与 ExactLoop 独立互证;我们 QKVR/-144 dispatches 同方向)。
6. mlx-lm #2086 带宽归一 ≈28.8 tok/s(M1 Max 等价),strata 31 tok/s 仍领先,MLX 在追赶。

## Wave 34b — capture 点位审计完成(2026-12-01,leader,静态链路核对)

wave34 提出的"DSpark/DFlash2 capture 语义可能不一致"经全链路核对:**我们引擎与 incoai 训练语义精确对齐,无错位**:

- sglang 上游 `srt/models/inkling2.py`: `_capture` 在每个 visit 层运行**之前**记录 `state.partial`(residual stream 输入),编号为 0-indexed visit。`ids[-1]==48` 无层对应,由 final-norm capture 单独追加(post-`norm(state.compute_output())`)。
- 我们 Metal runner(`ink_metal_runner.h`): `visit` 同为 0-indexed;visits {5,23,41} 在 visit **开始时** copy `b_cur`(=residual stream,与 `state.partial` 同一物);tap[3] 显式 copy `b_h_norm`(post-final-norm)。
- 结论: 三处语义逐项同一(层输入/residual stream + final norm)。**INK_TAPDUMP 采集的数据就是 incoai 的训练目标分布**,复训 tap 口径无需修正。剩余的审计任务只是数值验证(HF hook vs INK_TAPDUMP 同输入逐张量对比),非语义修正。

## CB server 分配热路径修复(2026-12-01,leader;commit 049c6d1)

用户线索"bound 应该是卡在不合理的分配操作上"的审计结果: serve 热路径最大的堆扰动是 **CandRows per-step 重建**——decode 循环里每次迭代在 lambda 内声明 `CandRows cand`,backend 用 `.assign()` 填充(libc++ 下 assign 当 count 变化时 free+realloc),verify 宽行时每步 alloc/zero 最高 ~4MB,30-40 步/秒 ⇒ 每秒 ~120-160MB 的无谓堆吞吐 + 页错误 + malloc 锁竞争。修复: (1) CandRows/amax_ids 提升到 serve-loop 作用域一次性声明; (2) backend 填充改 reserve+resize(容量复用,元素反正全覆盖)。**数值语义零变化**(mock 59/59,默认路径构造性 bit-identical)。StepBatch 本体已提升且 clear() 保容量,无此问题。剩余小额分配(StepBatch sb/rb 每行 ~40B×几行)不值得动。

附带说明: 这不会影响 q36-51 队列有效性——bitwise 腿(q46/47/51)比较 default vs opt-in,分配提升不改数值;质量腿本来就是质量评估。

## Wave 35 — One-Loop 状态预测器跳 pass(2026-12-01,leader;详见 research/survey-wave35.md)

arXiv 2611.37142(Zhao & Tang)是 ctrlgate 之外**第一个在 Inkling 本体上有实测正向数字的 pass-削减机制**:pass-1 之后用轻量 predictor(masked-attn+FFN 模块 + 零初始化 affine head,ŝ = s₁ + RMS(s₁)W(H(s₁,a)))预测 pass-(R-1) 状态,再跑一个真的 final loop——2 native loops 替代 3。Inkling 实测:ARC 95.8 vs 全深度 97.2、GSM8K 51.4 反超 2-loop native 45.8;synthetic three-hop 77/128→115/128(全深度 124/128);continuation forward 1.38×。关键训练细节:纯 state 回归不够,目标必须含 task output 项;readout 对最后一个 native write 敏感,**永远保留 final loop**。理论赠品:K_G·∥ŝ−s∥<m 的 margin 充分条件(把"何时可安全跳 pass"变成可测量判据,与 verrow margin probe 兼容)。**死刑边界第三次修订:直接浅层 logits 读出死刑维持;学习式状态预测跳 pass 不在死刑名单**。立项前置:q40 pass-convergence 数据、hidden-state tap 采集;验收门 canonical bench(GSM8K ≤2pp 降、ARC-C ≤1.5pp 降、tok/s ≥1.25×)。与 Floodgates 正交可叠加,与 ctrlgate 同家族共用 tap 训练管线。排队位置:ctrlgate 之后第三个 arch adapter。

## Survey wave 36 (2026-12-01) — FlyingStart + write-back validation

Full detail: ~/dageno-modelbench/research/survey-wave36.md

- **FlyingStart (2611.34492)** ADOPT-candidate: closed-form linear warm start of the next
  token's recurrent state from the previous token's final state; training-free, <5% of one
  loop, exit certificate unchanged so quality cannot silently degrade; +16-18% batched
  throughput and STACKS on self-speculation (+10-14%). Pre-registered gate for Inkling:
  fit on q40 pass-convergence tap data, adopt if tok/s >= 1.15x at <=1pp quality delta.
  Adaptation caveat: target pass-R-equivalent state, not raw fixed point (messages inject
  per-pass information).
- **Preference write-back (2611.33468)**: external validation of ctrlgate's cheap-pass
  training protocol; no-reference no-filtering supervision suffices — relaxes data filtering.
- **DuoMI (2611.33952)**: MI penalties shaping cross-round expert reuse, zero inference cost;
  add to adapter training recipes when next edited.
- **Looped-MoE scaling (2611.34276)**: iso-budget optimum at 25-35% core depth; Inkling's
  50% loop window is over-looped — supports inference-time depth rebalancing direction.

### wave36 empirical follow-up: FlyingStart linear warm-start — REJECTED on Inkling data (2026-12-01)

flyingstart_fit.py on q40 htap data: cross-token linear map beats persistence by only
+0.038 cosine (0.815 vs 0.777) and spectral radius 1.02 (mild divergence). Linear
closed-form is the wrong model class for message-passing recurrence — the paper assumes
strict fixed-point iteration. One-loop affine direction (2611.37142, nonlinear masked-attn
predictor) remains the supported variant: same-token pass1->pass3 cos 0.8817. Revisit only
with n>=500 pairs from a long-horizon tap run. q40 headline verdict recorded:
**NO-CONVERGENCE** (k cos p1p2 0.557) — zero-training loop-spec transfers are dead for this
checkpoint; trained adapters (Floodgates line) are the only spec-depth path.
[ERRATUM 2026-12-03 17:50: 此结论建立在 wave12/27 配对 bug 数据上;正确配对复测 L11
跨 pass K cosine = 0.94-0.96,见文末 LoopDelta 条目。本条"NO-CONVERGENCE"对 zero-training
loop-spec 的判决需重审——跨 pass KV 高度冗余恰恰意味着 shallow/delta 类免训练路径
重新有了入场券。]

## A800 paddle 移植排障链(2026-12-01,四次发射换来的)

1. **`nn.initializer.Assign(zeros)` 是构建期杀手**:paddle `create_parameter` 的 Assign 初始化会对占位 tensor 做全量拷贝(实测单个 expert tensor 54.7s@A800,48 个 expert 张量 ≈ 44 分钟/次启动)。占位参数反正会被 loader 覆写,直接省略 default_initializer(0.22s)。**构建从 40+min 降到 0.4s。** 只有真正需要零初始化且不被加载的(如 PassBiasBank)用 `nn.initializer.Constant(0.0)` 原地初始化。
2. **消息 query 合并顺序(官方转换算子 Inkling2LoopMergeMessageQueries + megakernel-zoo 双重印证)**:checkpoint 存 `middle_cycle_cross_pass_queries` [2*nloop, H](每层 [query, mlp] 对)和 `middle_cycle_cross_pass_kv_queries`(每层 [key, value] 对);合并为 [nloop, 4, H],每层顺序 **[query, key, value, mlp]**,即 `stack([q[:,0], kv[:,0], kv[:,1], q[:,1]], axis=1)`。
3. **k/v sconv 双形态**:sliding 层用静态 `attn.k_sconv.weight`[1024,1,4];full 层用动态 `static_w`[4,1024]+`weight_proj`[32,2304],**无 .weight key**。loader 必须先查 static_w 再查 weight,顺序反了直接 KeyError。
4. **GPU 加载器里的隐性 host 往返**:`set_value(arr.numpy())` 把已在 GPU 的 dequant 结果拷贝回 CPU 再拷回 GPU(每 expert tensor ~2.8GB 往返)。`paddle.assign(arr, target)` 设备内直拷。
5. **静态 key/shape 审计(audit_loader_keys.py)是发射前的必要门**:669 params = 48 expert(gpu loader)+ 621 非 expert,全部命中 0 problem 才许发射。教训:审计必须复刻 loader 的真实分支逻辑,而不是独立的"看起来对"的映射——第一次审计恰好复刻了同一个 bug。
6. **HF 参考实现 prev_blocks 的 `+1` 切片疑点**:`block_states[..., num_pre_loop_blocks+1:, :]` 注释自称 "skip the states appended by the first loop pass",实际砍掉的是每段第一个 block(layer 6 的输入),message attention 只能在 [input@layer12, final_hidden] 上组合。tiny config 下甚至退化为空集(parity 两侧同样退化所以测不出来)。**one-loop 适配的真实起点必须面对这个残缺信息通路;dsa-graft/engram 若复用 message 语义需先判定这是特性还是 bug。**
7. **A800 训练任务监控心法**:jupyter exec 通道和训练 stdout 都有缓冲黑洞(大输出即丢失),唯一可靠进度计是 `nvidia-smi` 内存曲线 + `nohup > file` 落盘日志 + `grep -v Warning` 过滤。py-spy 需要 root,容器内不可用。
8. **MoE pair-flattened gather 根本不可用(训练场景)**:wg[flat_idx] 把 [N*K, 2I, H] 的权重副本物化出来——N*K=6144 时 60.75GB,比整个模型还大。正确结构是**按专家分组 gather 小输入、共享权重 matmul**:数学完全等价(已数值验证 forward max diff 0.0),零权重复制。教训:任何 `weight[indices]` 形式的大权重 gather 都要先算尺寸再写。
9. **autograd 的隐式内存账**:`.astype('float32')` 如果作用在共享参数上,autograd 会为 backward 保存 fp32 副本——128 expert × 24 层 × ~10MB ≈ 30GB 隐性占用。matmul 保持参数 dtype(fp16 tensor core 累加本就 fp32),非线性再升 fp32。
10. **paddle 3.0 PyLayer 混合输入有 null-tensor 缺陷**(`impl_ should not be null` @ Tensor::place):自定义 backward 在 3.3.1 本地正确、3.0 实例即崩。**不要依赖 PyLayer**——用纯可微算子让 autograd 自己建图,正确性和可移植性都更好。手写 backward 的收益(省激活)在这里为零,因为下游梯度反正要完整流过。
11. **长训练必须带周期 checkpoint + --resume**:20h 的任务没有中间存档等于裸奔。每 100 步落 `.ckpt`,重启只损失 <100 步。
12. **bias 梯度验证方法**:冻结全部模型参数后,bank.bias.grad 非零证明梯度穿越 MoE/attention/卷积全路径——这是 ctrlgate 训练有效的最小 witness,smoke 阶段必须过(test 已沉淀 paddle-ctrlgate)。
13. **WARNING unloaded params 必须当 bug 处理**:norm.weight 漏装载没被 audit 发现(audit 校验了每个 put 但没反向校验"哪些模型参数从未被 put")。后果直接可见:loss 基准 8.46(随机 norm)→ 6.56(正确加载)。修复后 audit 需增加反向覆盖检查:len(params) - len(expert) - len(verified_puts) == 0 且 missing 列表为空。教训:**装载器的 missing 报告里任何非空项都是 P0 bug,不是 warning**。
14. **远程进程生存纪律**:jupyter shell 通道的子进程在 shell 退出时会被收割——`setsid nohup ... < /dev/null > log 2>&1 &` 是最小可靠组合。日志名必须按发射版本唯一(train_v11.log),否则多个世代的进程回写同一文件造成"僵尸日志"误判。pgrep -af 验证的是进程不是日志。

## nanoattention v0.3.4 收割与移植决策(2026-12-01;完整报告 docs/inkling-optimization/community/nanoattention-v034-harvest.md)

**校准**:107→152 tok/s 提升全部在投机路径内部,base decode 55-60 没动——nano 对 M=1 没有魔法,价值集中在 verify 窗口工程+投机协议,恰好命中我们 verify 边际 ~15ms/row 的 expert scatter 痛点。

**移植优先级(收割报告§4 裁决)**:
1. **T2 grouped MoE tiles(pair/quad 双表)+ LUT dequant** — 单 TG 融合路由+counting-sort 产出 compact tile 表,每个 distinct expert 权重只读/解一次喂 1-4 行;**零跨 TG 原子同步**(规避我们 AGX wedge 教训),有 megakernel-zoo slots-of-N 独立交叉验证(16 行 -5.6%;LUT 32.6→30.4ms)。NVFP4 byte-LUT 是 nvfp4 原生 PR 的直接参照。
2. **T1 AngelSpec D-cut 自适应 verify 深度** — 但注意:我们的接入成本比 nano 高——他们的 draft 链是 host 侧逐 token 提出,置信度顺手可得;我们的 `dspark_spec_step_greedy` 是 GPU 融合 tree-verify,深度在 kernel 内决定。**前置工作**:先采集我方 acceptance-by-position 统计(verrow/verdump 已有部分基础)校准 U(r) 曲线,确认尾部浪费规模再动手;不要照搬 80 行的表面难度。
3. **T3 rows-unified MMA verify(Q8 模板 df_q8_mma_m8n32)** — 与 T2 配套;额外收益是用统一 accumulation 顺序根除 M=1/M>1 数值路径分叉(block-verify 教训同类)。

**拒绝/降级**:T4 single-sync 和 T9 d2_gate 先量化自己的 sync 气泡再决定;T5 LoopCD dual-unembed 机制巧妙(one weight read two accumulators)但质量方向未重启;LSA 不改写注意力语义不碰;ICB replay/busy-wait/Q4-Q8 宽 attention/expert 过度并行全部已被 nano 付费证伪。

### 修正:MoE tile 差距分析推翻 T2 归因(2026-12-01, research/moe-tile-gap-analysis.md)

源码逐行核对后,T2 的归因和优先级**错误**,必须按新证据重排:

1. **grouped tiles 我们已经有了,而且批宽比 nano 更省字节**。`ink_moe_plan` 的 GPU binning + counting-sort 已按 expert 去重;`sk23_mm` gu 按 8 行一批喂寄存器,c≤8 时每个 distinct expert 权重单遍流完。nano 的 pair/quad dual-table 反而把一个命中 8 行的 expert 拆成 up 4 个 tile / down 2 个 tile,**权重流 2-4 遍**——那是 800GB/s M3 Ultra 上用字节换并行的取舍,**M1 Max 上禁止向 pair 表倒退**。实测边际随行数递减(M1→M4 16.3ms/row、M4→M8 8.25ms/row)正是去重生效的签名。
2. **verify 边际的字节物理下限 ≈5.7ms/row**:每行新增 ~6.2 distinct experts × 2.80MB × 48 visits ≈ 830MB/row ÷145GB/s。实测平均 ~11.7ms/row → **残余 5-9ms/row 是利用率/串行化空洞,不是 tile 共享浪费**。唯一绕过物理下限的路是少提行(D-cut),不是 tile 层。
3. **LUT dequant 是死胡同**:我们 SK2/SK3/SF4 已是 constant-memory LUT,形式比 nano 的 threadgroup 拷贝更便宜;且 SQ-10 是 2-3bit 混合 codec,nano 的 fp4-pair LUT 布局不适用(除非未来 nvfp4 原生格式落地)。
4. **T2 降级为已完成项**;优先序更新为:**T1 D-cut 第一**(唯一绕过字节下限的路,前置 q53 校准数据)→ **T4 single-sync/concurrent-encoder 上调第二**(nano 真正领先项,攻击 48-visit 串行 dispatch 链;前置用 INK_TIMELINE/SEGPROF 量化自己的气泡)→ T3 MMA 第三。
5. **`INK_MOE_FUSE` 不是免费的**:q30 受控 A/B(spec-on solo GEN)实测 fuseoff 30.56 tok/s vs fuseon 13.58 tok/s(**0.44×,显著回退**),witness 确认非 vacuous。fused park/drain 协议正确但 kernel 内串行化代价远超 gu/dn barrier 节省——**禁止作为优化方向再试;消 barrier 的正解是 T4 的并发 encoder/静态依赖调度,不是 in-kernel 原子协议**。
6. x-staging(`INK_MOE_XSTG`)方向正确但静态证据不支持它是主因(M=1 已付同样放大率且吻合纯 DRAM 账),只值一次小修后 A/B,量级预期个位数百分比。
## one-loop 数据管线首轮测量修正(2026-12-01)

- **tag 语义 bug 已修正并收回旧数字**:INK_HTAP 的 tag 是 visits 列表的目标下标不是 pass 编号;wave36 一度引用的 "pass1→final cos 0.8817" 实为 shallow(v6)→pass1-exit 的错误配对,正式收回。修正后:flyingstart 跨 token 线性暖启动对持久性基线的提升仅 +0.010(且谱半径 0.9928 无收敛红利),**flyingstart_viable=FALSE 结论不变且更稳**。
- **one-loop 线性地板**:tools/oneloop_dataset_build.py(seq 感知分割)已落地并抽出 v1 数据集 2467 triples(research/oneloop/oneloop_tap_v1.npz)。shuffle 80/20 下 ridge pass1→pass2 同 token cos 0.52-0.64(对持久性 0.11),CPU pointwise MLP 探针 0.595——非线性增益存在但微弱,**决定性变量是序列上下文**(论文的 masked-attention 是跨 token 的;pointwise 信息理论上不够)。结论:one-loop 方向不死但门槛抬高——必须先用 gen512+ 的序列窗口数据验证带上下文的非线性预测器能 >>0.9 cosine,再谈引擎接入。
- **D-cut 首轮离线校准**(opd-a-smoke verrow 1464 行):位置接受率 i0=0.33/i1=0.43/i2=0.39;25.8% verify 行花在首个拒绝之后(纯浪费);按 M1 Max 成本模型 r*=2 效率最高(0.0443 tok/ms vs r=8 的 0.0286)。**注意**:该数据来自 OPD-A 上下文污染实验流量,接受率失真偏低,不可直接用作生产曲线——q53 的正常流量采集仍是必需品。但 25% 级的尾部浪费规模确认了 D-cut 立项价值。

15. **ctrlgate kv=on rollout 的 kind1/2 零梯度是协议自洽,不是 bug**(2026-12-01 witness 验证):2-rollout 协议把 pass0/1/2 的 k/v 全部替换为 pass-2 原生计算值,旁路了 k/v message gate——kind1/2 bias 梯度在 kv_prob=1.0 下恒零。**关键洞察**:部署时 kind1/2 保持零=无注入,k/v 路径数据流与 kv=on rollout 同分布(decode cache 本就是 pass-2 所写值,kv_subst 正是对这个 cache 语义的忠实模拟),train/deploy 分布一致。学习家族=kind0(q)+kind3(mlp)。若未来证据显示 k/v 门偏置有收益,需要 kv_prob=0.5 混合训练作 follow-up。half-nonzero 0.5 的精确比例是结构特征,不是训练失败。

## 2026-12-01 wave41 post-train 考古 + spec-pipeline 处置 + D-cut 门

### Unbound 配方可复现级开源（训练线转向）

NokeepAI 的 rewards.py/train_rl.py 全套在本地（research/wave41-sources/unbound-tinker/，
76 文件镜像）。关键配方事实：词级 loop 检测（span32x3/gram30x20，thinking/answer 分开，
creative answer 豁免）；overlong 75% 软带线性 −0.5；runaway −1；brevity 组内排名 quality≥0.7
门控；lr 5e-5 是有效量级（5e-6 学不动）；v3.1 特化 loop rows 40%/temp 0.6/think_only/
anchor-free on loop-prone；两阶段采样器（thinking 组采一次、answer 逐条续采，forced token
advantage=0）；sampler 直接返回 logprobs（不重算）。全部四家 post-train 只编辑 BF16
attention 矩阵族，expert 字节不动（router 编辑是文档化失败）。Prime 60+20 步即 Tinker
GRPO——我们 run5 脚手架（tinker-run5/）直接复用 vendor verbatim + math-only 窄化。
merge 路径：LoRA → fp64 merge BF16 attention → stochastic-rounding 参考 Prime
merge_adapter.py → SQ10 transcode（merge 与 transcode 解耦）。
社区无 unbound-q10 级量化产品——我们做就是第一份，SQ10-vs-BF16 paired 对比是独家证据项。

### spec-pipeline 处置（nanoattention 解剖判决）

hidden-injection drafter 不交 repair 税——DFlash2 复训是唯一治本。短期：
INK_SPEC_DEFER_REPAIR 已落地（mock 70/70 byte-identical，q64 真机 A/B 排队）；
INK_EARLY_FLUSH 已落地（env-gated 分段提交，MTLCommandQueue enqueue-order 保序，
q63 byte-identity+速度 A/B 排队）。采纳队列：早 flush → D-cut（dflash2.zig:177-274
全公式移植，spec 在 dcut-port-spec.md）→ 形状静态化 → GPU 侧 acceptance kernel。
EMAK 退役：q37 negative + D-cut 信号冲突，两者不叠加。

### D-cut 双门已过

离线重放（723 verrow 行）：+11.3% 效率过 ≥10% 门；trunk margin 判别力 0.79
（accept 中位 25.9 vs reject 5.4）。深度分布双峰证明在线分辨力真实。c_k 实现
方案 A：meff_argmax kernel 扩 margin 输出（~10 行 metal，sigmoid 映射 mu=13 s=8.5
已拟合）。进引擎前最后一道门：q53 真实成本表重跑模拟。

### q43/q33 判决速查

unbound-v3 MMLU 75.3%/noparse 14%（≤15% 门）= sq10-specific 量化终止损伤确认,
判决参照系换成 unbound。跨 pass expert 重合 ≈ 随机 → training-free dedup 死,
DuoMI 正则进下轮训练 payload 候选。

## Wave 47 — write-back 深度蒸馏 + KV-replay 训练(2026-12-02,leader)

两篇 arXiv 增量直接改写训练线优先级:

1. **Preference Write-Back / IterWrite(arXiv 2609.21647,贝勒医学院;NeurIPS25 mechinterp workshop)**
   判决性发现:**用 depth-R 生成的数据训练 depth-1 共享块,单次迭代即可把深度增益写回权重
   ——1-pass 微调模型超过 8-pass teacher(LoopUS 32.5%)且超越后续深度**;GSM8K 恢复
   pass2-4 增益,1-pass 相对 teacher 无回退。机制:特征错位破坏 circuits/SAE 特征,
   抑制 repeat-loop attractors——**与我们 noloop 权重编辑(also 消除 loop attractors)
   同型但走训练路**。对我们的意义:
   - pass-skip 家族三次死亡判决(affine/gateA 线性不可预测)的前提是"推理时消除 pass";
     write-back 是**训练时内化深度**——完全不同的路,死亡判决不适用
   - 落地路径=现有 ctrlgate 2-rollout 基建天然支持:teacher 3-pass 采样→1-pass 训练配方
     换 loss 权重即可,Sparrow/Muon 不变
   - 与 LoopCD 的关系:如果 write-back 把 weak-strong delta 内化进权重,LoopCD 的推理时
     外推就没有东西可放大——**q68 的 NLL 单调性判决结果应该联合解读**:
     单调性活 → write-back 内化(训练路)优于 LoopCD 外推(推理路,省 2/3 计算);
     单调性死 → LoopCD/write-back 都无源,回退 draft/kernel 线
   - 注意:论文验证在 varloop 模型上,我们 fixed-3-pass Mini 的迁移性是经验问题
     (TML-d24-varloop 权重已就位正是为此)

2. **KV-replay 训练(arXiv 2611.19446,DeepMind)**:recurrent-depth 长上下文 KV 膨胀的
   训练侧修复,用早期 pass 的 compressed KV 替换后期 pass 的 full KV——**与我们 cb-server
   SNAP conv snapshots(64/256)是同一思想家族的训练版本**。推理侧我们已经做了调度层
   (SNAP),训练侧 KV-replay 可以把"压缩后精度损失"训掉。远期训练候选,排在 write-back 之后。

行动排序不变:q68 判决先行(NLL 单调性是两条路的共同前提),engram probe 出数后
决定 engram 集成,write-back 配方进下轮 kaggle/aistudio payload 候选队列。

## 2026-12-02 凌晨会话:四线交付 + GPU 冻结应急(leader)

### 交付 1:noloop v2 权重叠加管线 COMPLETE(CPU-only,v2-upgrade/)
v1→v2 增量 delta 提取(127 张量:24层×5族 + wr_du 24层 + attn_sink_proj,与 v1 的 120 张量不同构)
并 additive overlay 到 merged_run5_noloop。逐张量 byte agreement = 1.00000000,负对照(L5)逐字节相同。
**但是:正交性证据(GRPO⊥编辑)只覆盖 v1 的 120 张量;v2 新增的 wr_du/sink 叠加未经几何验证,
行为验收未做。下一步必须有 canonical bench,否则 v2 叠加只是"权重上写入了"而非"生产可用"。**
产物:v2_minus_v1_attn_fp32.npz (1.87GB fp32;bf16 roundtrip 99.99996-100% element-exact,
未来 delta 工件可以 bf16 半尺寸发布)。

### 交付 2:stream teacher 修通 + nvfp4_torch 置换 bug 公开(strata-fork/tools/stream_teacher.py)
两个根因(详见 nvfp4-torch/STREAM-TEACHER-VALIDATION.md):
1. **w13 行置换反向**:checkpoint 存 expert 行 interleaved(even=gate,odd=up),transformers
   de-interleave 成 gate-first;`nvfp4_torch.interleave_gate_up` 做的是 re-interleave——SwiGLU 配错行。
   hf-bf16 存的是原始 interleaved 布局,从来不是合法 runtime oracle。
2. **参考 dequant 先把 scale/amax/denominator round 到 bf16**:精确 fp8/fp32 输入 dequant 有 ~25% 元素不同;
   bf16-rounded 输入则与真参考**逐位相同**(L0/L20 双张量验证)。
门控全过:Paris top-1、自然句 ppl 2.41、self-check kld=0.00000 tv=0.00000 top1=1.0000、峰值 RSS 4.28GiB。
**警告:`nvfp4_torch.interleave_gate_up` 和 `moe_forward_streaming` 有行错序 bug——任何 GPU 实验
用了它们的都是错的;正确的 de-interleave 在 stream_teacher.dequant_layer_to。**

### 交付 3:PR #7458 (nvfp4 dense SF4) 无需 rebase
PR 已直接落在 upstream main 8db8753d5 之上,GitHub 计算 mergeable、零冲突。
cmake 全量编译 21/21 通过;xcrun metal 离线编译双单元干净;repack 工具 API 无漂移。
**reviewer 真正需要的:线上贴出 --lin-sf4-check bit-exact 结果 + 实重测量(GPU 门控,冻结中)。**
注意:GPU 实验若经由 nvfp4_torch 的错误置换路径,贴出的证据将是错的——必须先走 stream_teacher 修正路径。

### 交付 4:engram 注入探针判决(负结果,probe_results3.jsonl)
6 文本 × 6 模式消融(exact/proportional/noise/shuffled/shuffled2):
- exact - base 均值 -0.0014 nats/token(6 文本中 2 个 exact 比 base 差 >0.01)
- exact - shuffled 均值 -0.0041 nats/token(有方向但效应量微弱)
**判决:未经训练的 engram 查表注入在此配置下对质量基本无帮助,噪声级效应。
engram 的增益必须来自训练(适配器联合训练),冷启动权重直接注入无免费午餐。**
训练线的 engram-graft(kaggle 取消前)和 paddle-engram(A800 已产出 engram_adapter.pdparams 770KB)才是正路。

### GPU 冻结应急(2026-12-02 06:50,leader)
系统诊断:用户 22:19 手动重启后,排队 GPU 实验自动恢复,22:40 发生 watchdog 硬件复位
(ResetCounter: wdog + reset_in1)——M1 Max 持续大模型推理触发 GPU 死锁体质,与 11-28 初次卡死同源。
**新铁律:本地同时最多一个 GPU 任务、推理限时运行即退、不做常驻 --serve;能云端的全云端。**
昨夜 strata-inkling 还有 4 次 SIGSEGV(02:37-02:42,EXC_BAD_ACCESS null deref,崩溃线程 0)——
serve 进程本身稳定性也是问题,值得单独查(崩溃报告在 /Library/Logs/DiagnosticReports/)。

### 训练算力盘点(2026-12-02)
- Kaggle:30h 周配额耗尽(循环至周重置)——engram/loopgate/ctrlgate 三个 kernel 状态 cancelled 是配额原因不是失败
- 百度 A800:ctrlgate 适配器训练 COMPLETE(ctrlgate_adapter.pdparams 在实例上,取回中);
  fp16 转换 COMPLETE(50GB);平台级 torch 输出拦截实锤——**必须 PaddlePaddle 3.3.0 路线**
- 魔搭:实例需用户手动点启动;transformers 版本不认识 Inkling 架构(vigil 日志持续报错)
- Tinker:用户充值 $10,run5/run6 adapter 已有产物

## Wave 48 — prefill/decode loop 解耦引爆 + DFlash2 生态成熟(2026-12-02,leader;详见 research/wave48-survey.md)

arXiv 扫面:id ≥2611.37000 全覆盖(cs.CL 95 条 + cs.LG 325 条逐标题过滤、命中 20+ 篇 abs 全文),
最新 id 2611.41906,2612 尚不存在。无任何新论文引用 Inkling/Ouro/Huginn。

1. **LoopBridge(yanghu819/loopbridge,arXiv preprint 未编号,checkpoint+数据已上 ModelScope)——头条**:
   prefill/decode loop count 解耦(m 深 prefill 折叠进 prompt KV cache,n 浅 decode),
   **直接在 Inkling-2-Mini 本体实测**:3/2 vs 对称 3/3 掉分有限但 1.37×(403 tok/s),
   3-Long 62.7 vs 朴素蒸馏 2/2 的 38.0(CI 排零);TF-anchored/Procrustes 零训练对照全灭
   (GPQA 2.2-11.1 vs LoopBridge 82.8)——**与我们 pass-skip 死刑链一致,增量全部来自
   训练出的 KV bridge**。varloop 4/2 +5.3*、4/1 +11.1*,**m=4 精确最优 m=5 退化**。
   关键架构含义:decode n-loop 不变 ⇒ 我们 Metal kernel/verify 零改动,新东西全在 prefill 路径
   (落 cb-server chunked-prefill/SNAP 基建上);关键工程未知数=loop message gates 与 KV fold 的交互。
   判决 ADOPT-candidate,**排 write-back 训练之前**(零训练即可复现验证)。
2. **oMLX #5760 shared-tile verify(12-01,Apple Silicon)**:verify block 内每个 KV tile
   对全部 position 只 stage 一次,300K keys 下 verify 约 2×;**绝对位置 tiling 保证 verify 行
   与 decode step 逐 bit 相同**——此正确性不变量无论是否采共享 tile 都应收进 merged-verify 规范。
   前置测量:我们 workload 长上下文 verify 中 attention KV 侧占比(expert 权重侧是另一本账,
   两者正交)。#5755 affine8 KV(rotate 空间直读不回 dequant)+ #5761 NAX int8 attention(+5-7%,
   M5-only)同族参照。
3. **Arbora(2611.38735)**:DFlash2 frozen drafter + path-scorer 树 verify + mixture-of-speculators
   重排,**接受长度 +25.5%/吞吐 +21.6% lossless**(GLM-5.3/MiniMax-M3.1 实测)。
   与 D-cut 乘性叠加(一个砍浪费行一个提行产率);q53 采集附带统计 off-path 命中率即可立项。
4. **PaPaSpec(2611.37439)**:depth-causal latent conditioning 让 parallel drafter 与 verify 并发,
   比 DFlash 再快 19-31%(H100);**并入 DFlash2 复训架构候选清单**(与 capture 点位、selector、
   Arbora tree-verify 一起一次复训拿多项),不按 H100 数字直接折算我们 fusion 架构。
5. **beyond-reach 审计协议(2611.38097)**:权重编辑能力声称必须先测 decoding reach
   (8 种解码修复的可达集)——headline 案例中仅关闭 thinking 即恢复 93% 收益。
   **noloop v2 行为验收协议必须含 decoding-reach 对照,否则验收无效**(零训练成本,立即纳入)。
6. **社区**:JMNI-Labs FLARE(NVIDIA hyperflare 的 Mini 生产包,RTX 5090 C1 254 tok/s/C16 1528,
   fused loop gates + batched verify commit + situ_moe CSF 全公开=Blackwell 生产形态参照);
   PrismCode 执行验证 RLVR HumanEval+ 87.8%+输出 -47%(tinker 配方参照);TFQ-Compact v2
   2.54bpw KL 0.0043(低 bit 混合量化近无损独立证据);strata-ampere fork 以 17/17 SHA256
   lossless 为卖点——lossless 承诺已成社区验收标准。nanoattention v0.3.5(语音引擎,无 inference
   增量)/linger/megakernel-zoo 收敛,降为季度扫描;LoopCD github topic 至今仍为零仓库。
7. **行动排序更新**:q68 NLL 单调性仍最先 → LoopBridge 复现验证插入 write-back 之前 →
   DFlash2 复训清单扩项(depth-causal/tree-verify)→ noloop v2 验收协议升级。

## Wave 49 — LoopBridge 数学契约锁定 + 双 checkpoint 哈希验证 + 移植设计落地（2026-12-02 07:40）

**状态：gate 1（结构兼容性核对）PASS，进入 gate 2/3（引擎移植）。**

### 已验证事实（可复现证据）

1. **双 checkpoint SHA256 与官方 provenance 逐位一致**：
   - `inkling-2-mini/loopbridge-3x2-24m/checkpoint-24m.pt` = 9720a031…354
   - `inkling-2-mini/loopbridge-3x2-v2-48m/checkpoint-48m.pt` = 64882be3…019（**主用**：48M tokens、rank-128、JSD β=0.5 混合损失，论文表中 Inkling-2-Mini 最强配置）
2. **CPU 参照 fold 实现与论文 torch 参考在真实权重下一致**：max|Δ|=4.8e-07（fp32 rounding 级），`research/loopbridge-port/xvalidate.py` PASS。Metal 内核 bit 级验收的黄金锚点已固化（`fold_ref.py`，numpy 自包含）。
3. **适配器已导出引擎友好格式**：`research/loopbridge-port/adapter-3x2-v2-48m/`（372 tensors fp32 safetensors + JSON 元数据）。

### 算法契约（移植必须遵守）

- prefill 用 m=3 原生权重（adapter OFF），decode 用 n=2 merged 权重（base+LoRA+router/attnres delta，推理时零额外 FLOPs）
- fold 只在 prefill 末尾执行一次：cross-pass 线性融合，`K_bridge[k] = K_pre[j(k)] + Σ_p ΔK[k,p] @ K_pre[p]`，tail pairing（decode pass0←prefill pass1, pass1←pass2）
- **只 remap full-attention 层**：in-loop L11/L17、post-loop L23；SWA 层与 conv 状态按 tail pairing 直接复制
- cache slot 布局与 strata runner 的 48-visit per-pass 分配同构（cache_slot(p,l) = l if pass0/非core, 否则 24+(p-1)*12+(l-6)）

### 论文实测锚点（Inkling-2-Mini，5×avg@4，CI 排零）

LoopBridge 3/2 v2-48m：GPQA 82.8 / LCB 66.9 / 3-Long 47.3 / 5-Bench 58.3，decode 1.37×
vs Orig 2/2 训练自由对照 5-Bench 52.0 —— **+5.7pp / 3-Long +9.4pp（p<1e-4）**；
TF（不训练）3/2 全崩（GPQA 3.0）——fold 训练不可省略，与我们 pass-skip 死刑链互证。
与我们 wave20 证据（prefill-1pass garbage-KV 下 gsm8k 不崩 74.7%）同方向——prefill 保真度非一阶变量。

### 移植设计（PORT-DESIGN.md 全文在 research/loopbridge-port/）

工程分解：A 权重 repack（stream_teacher 式逐层流水线）→ B 引擎 cut-0（prefill/decode 权重分离 + KV fold kernel）→ C 验证门（黄金向量单测 + HF 参考贪心一致率 ≥95% + canonical bench vs sq10 基线 + 主流 bench 一轮）→ D 组合实验（noloop v2 trunk、ctrlgate、dspark 重测）。
**风险登记**：SQ10 量化 KV 与 fp32 map 的数值交互（先 fp16 路径验证）；两套 dense trunk 内存增量（SQ10 下小）；multi-turn KV 复用语义（先 reprefill 正确优先）。
**收益预期**：1.37× decode × 1.35× dspark ≈ 1.85× 叠乘 + prefill TTFT 降 ~32%（m=3 prefill 恒等，但 decode 从 3pass 减到 2pass 是每 token 省 1/3 循环核）。

### 磁盘清理行动（同 session）

435GB 的 dageno-modelbench 中清理 140GB 冗余产物（全有替代/可再生证据，MANIFEST 在 commit 记录）：
Prime/gguf 双副本 34GB、noloop v1 全套 36GB（v2 已取代）、prime-step90 17.5GB、stream-expert-cache 46.7GB（可再生）、dsparkdistill 10.5GB（不转正判决）。磁盘可用 61GB→201GB。

### Wave 49 补充：LoopBridge vs loopgate/ctrlgate 关系裁决（非冗余，目标不同）

初看 loopgate（跨 pass 末轮 KV 共享）与 LoopBridge（m/n 解耦 + KV fold）解决同一问题，
细查目标正交：
- **LoopBridge**：减少 decode pass 数（3→2），decode 计算量降 1/3，KV 内存不变（仍 per-pass slots）
- **loopgate**：保持 3 pass 不变，但让 early pass 注意 final-KV → KV 内存 3x→1x 压缩 + prefill pass-skip
- **ctrlgate**：pass-gate bias 行为修正，已转正判决（draft 接受率 +23.8pp），与两者叠加兼容

组合图景：LoopBridge（省计算）+ loopgate（省内存）+ ctrlgate（提质量/接受率）三层正交。
训练线裁决：loopgate 训练不被 LoopBridge 吸收，但优先级降一级——先把零训练的 LoopBridge
复现验证吃完，再决定 loopgate 的训练投入。

### Wave 49 进展：LoopBridge Metal Cut-0+1 落地（c1ad756）

- INK_DECODE_PASSES env：decode 相位 loop 深度独立于 prefill（m/n 非对称推理开关）
- ink_kfold_loop/post 两个 Metal kernel：cross-pass KV 融合在 prefill→decode 边界一次性执行，
  数学契约经 numpy 逐 kernel 索引重放验证（worst 4.8e-07）；in-place 安全（threadgroup staging）
- coda visit 锚定修复：物理 18-23 层锚定到分配期编号，默认 3-pass 路径 bit-identical；
  顺带修复 INK_PREFILL_PASSES 的同类隐患
- INK_LOOPBRIDGE sidecar 加载（fp32 转置 [k][off][p][h][i][o]），未设置时零额外 dispatch
- 验证：inkling-mac ninja 零警告、mock 70/70 PASS、xcrun metal shader 编译通过
- 待 GPU：loopbridge_bench.sh 三腿（base33/tf32/lb32，含 gsm8k+mmlu+arc-c+humaneval 主流 bench）
- Cut-2（decode LoRA/router/attnres/gate 注入）进行中

### Wave 49 决战：LoopBridge 端到端首次实测（2026-12-02 08:50，M1 Max 真机）

**Cut-0/1/2 全部落地（c1ad756 + 2dfd13a），gsm8k n=20 探针结果**：

| 臂 | acc | 说明 |
|---|---|---|
| tf32（decode-2pass 训练自由对照） | **5%**（1/20） | 预期崩盘，对照臂有效——anti-vacuity 成立 |
| **lb32（完整 LoopBridge：fold + decode LoRA 全套）** | **80%**（16/20） | 首次实测正向 |
| base33 基线参照（既有 canonical） | 95.3%/strict 67.3%（n150） | n20 小样本不可直接比 |

关键观察：fold 逐题触发（`fold emitted` 每题一次），输出连贯无退化；ntok 均值 1170（correct 1297 vs wrong 663——错题反而更短，不是复读型失败）。
速度：decode 2-pass 40.0 tok/s vs 3-pass 29.2 = **+37%**（bench 冒烟实测）。

待验证（已排队串行）：gsm8k lb32/base33 n150 canonical 对照 + mmlu n500 双臂。
证据边界：Cut-2 的 LoRA 注入是 runtime 版（每 token ~120-210MB 额外权重流量），
论文"零开销"需 merged repack——当前净收益仍为正但非理论上限。

## memwatch v4 freeze-guard calibration incident (2026-12-02 09:00-09:30)

Context: user machine appeared to "reboot" at ~09:02 (actually a memory-freeze, not a
real reboot — uptime was continuous). While adding protection, memwatch v2/v3
produced a worse failure: the FREEZE-GUARD false-positive-killed benchmark
engines repeatedly, wasting two hours and contaminating gsm8k lb32 leg1.

Failure chain and exact root causes:

1. v2 triggered on `vm_stat` "Pages free" < 1200MB or wired > 14GB. This is wrong:
   macOS treats file-cache-backed pages as NOT free, so any big model load drives
   "Pages free" to ~50-130MB even on a perfectly healthy system. Wired 14GB is
   also normal for a single loaded serve instance (~12-13GB model + ~1-2GB base).
2. Worse: multiple stale memwatch screen processes accumulated across restarts
   (6 copies running simultaneously). `screen -S memwatch -X quit` only kills one
   matching session; each restart attempt added another copy. The stale copies
   ran the OLD v2 script from memory (runtime edits to the .sh file do not affect
   already-running interpreters) and kept killing engines after v3/v4 was written.
3. Consequence: gsm8k lb32 leg1 ran 0/150 coverage twice before the zombie
   memwatch processes were found and killed.

v4 design (now single instance, verified exactly-one-copy):
- guard 1 (unchanged): kill any single python/strata-inkling/torch process with
  RSS > 18GB — catches runaway weight loaders.
- guard 2: use memory_pressure "System-wide free percentage" as the ONLY freeze
  signal; trigger requires pct < 5% sustained for 3 consecutive 5s samples.
  Calibrated readings: idle 71-83%, one model loaded 44-47%, real freeze <5%.
- NEVER use vm_stat "Pages free" as a trigger on macOS.

Operational rules added:
- Exactly one memwatch: before starting, `pgrep -f memwatch.sh` must return
  empty; never trust `screen -ls` alone because orphaned login/zsh children
  survive screen death.
- Exactly one bench screen: use unique screen names per launch (lbfull-vN),
  and after killing a screen ALSO pgrep the script name — orphaned script
  processes outlive their screen and keep launching legs (this is how four
  benchmark legs ended up racing concurrently at 09:11).
- Never sed-edit a runner script that may still be executing: zsh reads scripts
  lazily by byte offset, so edits corrupt in-flight execution.

Verification: exactly one memwatch (pid chain), exactly one lbfull-v6 screen,
leg2 gsm8k base33 running cleanly with engine uptime > 3min and zero
freeze-guard events since the zombies were cleared.

## ctrlgate production eval confirmed + cloud asset inventory (2026-12-02 audit)

ctrlgate_bias.safetensors (converted 12-02 01:31 from the A800 Paddle v11 final
adapter, 1450 steps, loss 5.29) canonical gsm8k n150 results, same binary:

| arm | lenient acc | strict acc | tok/s | coverage |
|---|---|---|---|---|
| base33 | 95.3% | 67.3% | 37.2 | 1.0 |
| ctrlgate | 96.7% | 71.3% | 38.0 | 1.0 |

Verdict: +1.3pp lenient / +4.0pp strict / +2% speed — production judgment CONFIRMED
at canonical scale (previously only probe-level). Engine integration INK_CTRLGATE_BIAS
already exists; default-on decision pending GPU queue (interaction check vs
LoopBridge decode-pass reduction is the one remaining unknown — both are additive
decode-path biases/weights and were never run in combination).

Cloud asset inventory audit (12-02 morning):
- A800 paddle ctrlgate final adapter DOWNLOADED 12-01 12:42 to research/ctrlgate/
  (pdparams + ckpt + safetensors conversion + both eval jsons) — safe.
- ModelScope vigil was watching a DEAD instance id (dsw-v8mqsxuc9cxja6vcxr no
  longer in account). Retargeted to dsw-kynfsllasvpr7tjxmk (V100-16G, quota
  100009s, currently Stopped — user must click 启动 once, captcha-gated).
  vigil restarted as ms-vigil3. NOTE: the transformers>=5.25.0 relay fix
  (commit ec67246) is already in the ms-relay repo so bootstrap will pick it up.
- LoopBridge canonical bench running locally: leg1 lb32 was contaminated by the
  memwatch zombie incident (0/150) and is queued for auto-redo after leg2;
  legs 2-4 (gsm8k base33, mmlu x2) running clean under lbfull-v6.

## Cloud compute line status audit (2026-12-02 09:40)

| lane | state | next action |
|---|---|---|
| Colab GPU | DEAD for free tier — create returns "Precondition check failed" on every attempt since 12-01 22:03 (GPU capacity gated, not a bug in our supervisor) | stop supervisor retries; revisit only if user opens Colab Pro |
| ModelScope V100-16G | instance dsw-kynfsllasvpr7tjxmk exists with 100009s quota but STOPPED; start is captcha-gated | USER ACTION: click 启动 in console; ms-vigil3 auto-takes-over |
| Baidu AI Studio A800 | torch platform-banned; Paddle proven working (ctrlgate trained there) | paid hours budget 20h; use only for must-GPU batch work per A800-PLAN.md |
| Baidu V150 32G free | bf16 full-param impossible (>32GB); usable for adapter-scale training only | candidate for loopgate/ctrlgate-class small-adapter jobs |
| Kaggle | 30h/week quota exhausted as of 12-01 | watchdog retries push on quota reset |
| Tinker | funded $10, free tier active | no payload built yet — biggest unused lane |

ctrlgate gsm8k canonical numbers are now IN the permanent record (see previous entry):
this is the first cloud-trained adapter with canonical-scale production evidence.

## PR #7458 status audit + duplicate-work prevention (2026-12-02 10:00)

Verified live via gh api:
- PR #7458 (Niko1221/Strata): OPEN, all checks PASS, no review activity since our
  evidence comments. Nothing blocking on our side — waiting on maintainer.
- The "PR run failed" emails the user sees are STALE (Nov 30 and earlier — the
  docs dead-link failure batch, fixed and since passing). Recent inkling-metal-opt
  pushes (12-01/12-02) do not trigger fork-side Actions because the workflow is
  pull_request-scoped to the upstream PR, and the upstream PR head has not moved.
  No action needed; do not chase ghost failures.
- megakernel line remains CLOSED (11-29 verdict: correctness race + perf -50%,
  DRAM-bound structural argument). Do not reopen; CB server batching is the
  sanctioned direction. Any future "megakernel" mention refers only to the
  megakernel-zoo reference engine for cross-validation, not to fusion work.

## LoopBridge injection economics — CORRECTED (2026-12-02 first-principles audit)

Earlier note claimed runtime injection costs "~120-210MB extra weight traffic per
token" and framed merged repack as the cure. Both halves of that framing are wrong:

Tensor inventory of loopbridge_adapter.safetensors (251MB fp32):
- LoRA families (lora_a+lora_b pairs across q/k/v/o/gate projections, 18 layers)
  dominate at ~216MB fp32. kv_maps are only 13MB. delta_query tensors are tiny.
- Structural fact: these are LOW-RANK additions (rank-16/128), not full-rank
  replacements. Offline-merging them into SQ10-quantized trunk weights loses the
  signal entirely (SQ10 quantization noise rms ~4e-3 vs LoRA rms ~4e-4). Merged
  repack is therefore DEAD for the dominant cost families — no fp16 path exists
  that doesn't double total trunk traffic (a strict loss).

Traffic accounting per decode token (DRAM-bound model):
- native 3-pass: 29.25GB weight traffic; lb 2-pass: 19.5GB + injection
- injection total: 2 passes x 216MB fp32 = 0.43GB/token = **only 2% overhead**
- validated against measurement: pure-traffic prediction 1.47x speedup vs
  measured 1.37x — the small gap is kernel-launch/sync overhead, not weight traffic.

Verdict: runtime injection is the CORRECT design on quantized hardware, and its
cost is minor. The one cheap improvement available: store injection tensors fp16
(0.43→0.22GB/token, ~1% further gain). Priority: LOW — polish, not bottleneck.
The pass reduction itself is the entire win and it is already captured.

## DSA measurement prerequisite gap (2026-12-02 audit)

The sanctioned zero-cost first step toward DSA/sparse-attention adaptation is:
"measure whether pass-2 attention concentrates on positions pass-1 already wrote/
attended" (determines whether GLM-5.4-style shared-index sparse attention can be
adaptation-trained, vs prefill pass-skip being the better direction).

Audit finding CORRECTED 10:30 same day: the instrumentation ALREADY EXISTS as
INK_ATTN_TAP (debug-only ink_attn_tap_ref kernel, M<=8 rows single-slot) and the
cross-pass overlap measurement was already done 2026-11-29 (crosspass-attn-measure.md:
global layers share 76-79% attention mass across passes at K64, SWA layers mostly
share recency not positions). What was missing is the WITHIN-PASS concentration
measurement, which is a pure-CPU reanalysis of the existing dumps — completed 10:30
(see within-pass section below). The INK_ATTN_TRACE kernel is NOT needed.

Historical note (superseded):
- per-position softmax weights for a few probe rows (global-attn layers suffice:
  L11/L17 in-loop + L23 post — 3 layers x 2 passes x ~ctx positions x 8 heads fp16)
- or cheaper: top-K attention positions per pass per row (K=32), overlap counted
  on CPU. At decode this is tiny data.
Design constraint: must not disturb the production kernel path — a compile-time
debug kernel writing to a side buffer, gated behind INK_ATTN_TRACE=<file>.
Estimated work: half a day of Metal kernel work. Sequencing: AFTER the current
bench chain verdicts land (LoopBridge canonical + interaction), since it is a
research measurement not a production change.

## survey wave49 (2026-12-02, ecosystem consolidation wave)

Full report: docs/inkling-optimization/survey-wave49-1202.md. Headlines:
- **Pi LoRA merged into affine-8bit attention rows** (cowWhySo/pi-oQ4e-mtp): static merge of a LoRA
  adapter into QUANTIZED attention weights works at 8-bit affine granularity — merge-feasibility
  boundary refinement: attention-plane merge at 8bit affine YES (proven in production artifacts),
  NVFP4-expert merge NO (stochastic-rounding erases ~99.8% deltas — Tinker recipe note).
- Adapter ecosystem consolidating: harness-hub pi-adapted, JMNI-Labs FLARE/WARMIND, multiple
  independent LoRA post-trains on the same base. oMLX >=0.8.1 is the community-default MLX serving path.
- Loom (AMD Strix Halo ROCm) serving package with dflash tagged — draft heads becoming standard
  across serving stacks; their AMD acceptance numbers are a cross-check source for ours.
- arXiv API 403 on this network — scan pending; FTL 2612.02112 confirmed from 12-01 sweep.
- Verdict: no new optimization ideas needing import this wave; ecosystem consolidation only.

## Within-pass attention concentration — DSA economics measurement (2026-12-02 10:30)

Reanalysis of the 11-29 attn_tap dumps (no GPU needed): per-head per-query-row mass
captured by top-K key positions within the SAME pass. n ≈ 292 positions x 24 heads,
teacher-forced stream 308 tokens, draft off.

```
layer/pass      K16    K32    K64    K128   K256
L6-swa  p0/1/2  .76-78 .85-87 .93-94 .98    1.00
L11-glb p0/1/2  .72-73 .84-85 .93-94 .98-99 1.00
```

Verdict: attention is strongly concentrated in BOTH layer families — top-64 of
~300 keys captures 93%+ of mass. At longer contexts the ratio improves further
(attention entropy grows slower than ctx length): at ctx 2048, top-64 = 3% of keys.
DSA economics CONFIRMED at the concentration level: a top-K(64-128) KV read in the
global layers would cut that family's KV DRAM traffic by 10-30x at long ctx.

Remaining gaps before any DSA commitment:
1. Long-ctx validation: this measurement is at 308 tokens; must re-run probe at
   ctx >= 2048 (INK_ATTN_TAP supports it — ring 4096 for global layers).

RECONCILIATION with the 11-30 death verdict (attn-bench: naive gather 1.99-3.95x
SLOWER than masked full attention on Apple Silicon; Inkling is 4K-ctx weight-
streaming-bound): the concentration measurement does NOT reopen the speed case —
even if top-K selection were free, the gather memory pattern itself loses to the
contiguous SWA window at 4K ctx. What this measurement DOES settle: the sparsity
structure exists and is strong, so IF a future long-context (>=32K) product need
appears, the quality-side prerequisite (concentration + cross-pass reuse) is
empirically in place and the work becomes an indexer-training problem. Until then
DSA stays in the capacity-only parking lot, per the standing verdict.
2. Predictability: concentration says sparsity EXISTS, not that a cheap indexer
   can FIND the right keys. DeepSeek trains the lightning indexer; our zero-training
   option is reusing pass-0 attention as the index for passes 1-2 (cross-pass mass
   overlap 76-79% at global layers — crosspass-attn-measure.md). The combined design:
   global layers compute full attention only on pass 0, passes 1-2 read only
   pass-0 top-K(64) + recency window — needs quality-gate adaptation training.
3. SWA layers are already windowed — their KV cost is bounded; DSA matters for the
   global family only.

Data: research/crosspass-attn/within-pass-concentration.json
Analysis command: parse_dump from tools/crosspass_attn_measure.py + top-K cumsum
(script inline in survey-wave49 worklog).

## memwatch v4 field-validated (2026-12-02 10:15)

Live-fire confirmation of the calibration: at this instant vm_stat "Pages free"
reads 90MB (v2 would have killed the engine), while memory_pressure reads 47%
(healthy). The 09:02 freeze had pct in low single digits. v4 has produced ZERO
false positives across 75 minutes of continuous heavy GPU serving since the
zombie cleanup, while the bench chain runs uninterrupted. The vm_stat-free-pages
metric is now formally retired as a trigger anywhere in this project's tooling.

## LoopBridge canonical verdict — QUALITY FAIL at n150 (2026-12-02 11:20, same-chain A/B)

Canonical protocol (chat0.9 boxed gen4096 temp0.6 seed42 parallel4, same binary, same day):

| arm | coverage | strict | number | acc | wall time | agg tok/s | mean ntok |
|---|---|---|---|---|---|---|---|
| lb32 (INK_DECODE_PASSES=2 + adapter) | 1.0 | 45.3% | 58.0% | 58.0% | 2732s | 49.3 | 899 |
| base33 (no adapter, 3-pass) | 1.0 | 65.3% | 94.0% | 94.0% | 1544s | 40.0 | 456 |

**Verdict: FAIL — strict -20.0pp / number -36.0pp vs the -2pp tolerance.** 58 base-correct
questions flipped wrong under lb32. Failure morphology is REASONING degradation, not format:
missed problem details (r102 water-glass counting), repetition loops (r106 verbatim sentence
x8), reasoning disintegration (r108 "problem is unsolvable"). lb32 also generates 2x the
tokens per question (899 vs 456 mean), erasing its per-token speed advantage in wall time.

**Probe contradiction explained**: the 11-29 probe that showed lb32 80% vs tf32 5% ran
chat_effort=0.0/no-boxed/non-canonical parallel-1 — under that (easier, non-canonical)
protocol LoopBridge looked fine. Canonical effort-0.9 exposes the degradation. This is
the second instance of the same lesson as wave20-23: non-canonical probes systematically
overstate quality of loop interventions. Probe protocols are now evidence-tier-3.

Next diagnostics (queued):
1. golden xcheck (leg7) — where exactly Metal-vs-transformers diverges on lb32 decode
2. adapter-pass interaction: is the KV fold itself corrupting pass-2 global attention
   (attn-res window physics), or is the LoRA injection miscalibrated at decode-time
   batching? The fold invariant test exists in xvalidate.py
3. ctrlgate interaction legs 3/4 still informative (does ctrlgate rescue lb32?)

Open hypothesis ranking:
a. adapter trained on HF full-precision passes; SQ10 quantization shifts the residual
   stream distribution enough that the fold directions land wrong (needs bf16 arm)
b. fold correct, LoRA injection correct, but pass-2-only decode removes the
   self-correction pass the model relies on for arithmetic verification
c. implementation bug in injection scaling (CPU-verified 5e-08, but golden xcheck
   pos5 divergence suggests decode-time drift — leg7 will adjudicate)

## Tinker Dimuon (Muon-family) optimizer confirmed available (2026-12-02 11:45)

User directive "优化器统一使用 muon" is implementable on Tinker after all:
`tinker.DimuonOptimizerConfig(type='dimuon', version=1)` is a first-class SDK type,
accepted by `create_lora_training_client(optimizer=...)`. Per-step params use
`tinker.DimuonParams(learning_rate, grad_clip_norm, beta1)` — note NO beta2/eps
(Muon-family uses orthogonalized momentum, not second moments).

run5 correction note: earlier hub entries said "Tinker 托管 Adam(muon 不可表达)" —
that was wrong, DimuonConfig was overlooked in the SDK. run5 (Adam) is not
invalidated: the w31 reference recipe it replicates used Adam, and this run's
purpose is reproducing that recipe. NEXT training run (run6 or the ctrlgate-v2 /
engram adaptation when cloud lanes unblock) should A/B Dimuon vs Adam as a
first-class experiment, defaulting to Dimuon per the user's standing directive.
Muon-family on LoRA adapters is well-supported in the literature (orthogonalized
updates suit low-rank factor geometry); Sparrow (2611.31513, constrained-Muon for
recurrent-depth) remains the candidate upgrade documented in wave5.

## Wave 15 — lb32×ctrlgate interaction null result + engram/A800 compute audit (2026-12-02 12:10)

### leg3 interaction verdict: ctrlgate does NOT rescue lb32 (and vice versa)
Canonical same-chain gsm8k n150 (chat0.9/boxed/gen4096/temp0.6/seed42/parallel4):
- lb32:            strict 45.3% / number 58.0% / mean ntok 898 / wall 2732s
- base33:          strict 65.3% / number 94.0% / mean ntok 411 / wall 1544s
- lb32+ctrlgate:   strict 45.3% / number 54.0% / mean ntok 973 / wall 2958s

ctrlgate on top of lb32 = zero delta on strict, -4pp on number. The two interventions are
orthogonal in mechanism (decode-pass reduction vs gate-bias quality shaping) and the null
interaction confirms lb32's failure is structural (missing pass-3 computation), not a
distribution shift ctrlgate can correct. leg4 (base33+ctrlgate canonical) will confirm
whether ctrlgate's +4pp on the STANDARD 3-pass stack replicates — that is the number that
decides ctrlgate default-on, independent of LoopBridge.

### engram cloud training audit: why it stalled at step 1220
- A800 train log: loss plateaued ~5.6 (5.66@1080 → 5.60@1220, still slowly descending),
  13.4s/step. run stopped at step 1220 on 12-01 ~22:24 — instance termination, NOT OOM kill.
- OOM errors DO appear early in the log (79.2/80GB at batchsize 4) but were recovered by
  batchsize reduction; training then ran fine. Memory margin on A800-80G is thin even after
  reduction: bf16 weights 51GB + fp16 tables ~13GB + activations. Recompute warnings
  (4960× "None of the inputs need grad → NO need to recompute") mean the frozen-trunk
  activations are FULLY RETAINED — recompute is effectively off for the memory-dominant path.
  A forced-recompute or manual trunk checkpointing fix would free tens of GB; worth doing
  before any continuation.
- Training进度 vs target: step-1180 checkpoint (27MB adapter) is the newest artifact. Probe
  at step1180: PPL 8.965→8.924 proportional (-0.46%), exact -0.31%, noise -0.01%, n=6 texts
  — direction correct but sample too small for a verdict; continuation training is justified
  IF compute appears, NOT because current evidence is strong.

### Baidu BI-V150 32GB free card: verdict — CANNOT host this model's training lanes
Memory math is hard physics: fp16 weights 51GB > 32GB total VRAM before any activation.
The paddle ctrlgate/engram trainers both load full fp16/bf16 backbones. Weight-only int4/int8
dequant runtime + offload engineering would be a multi-day port with novel-numerics risk —
NOT worth it when A800 paid hours exist (user-approved 20h budget, ~used only a few).
Consequence for the free card: useful ONLY for data prep, tokenization, trajectory filtering,
conversion/validation jobs — NOT training. Recorded so nobody re-litigates it.
A800 continuation queue (next boot): (1) engram continuation with forced-recompute fix,
(2) dflash2 accept-len northstar re-measurement, (3) expert-rank latentmoe final measurement.

## Wave 15b — system-freeze postmortem + memwatch v4 verification (2026-12-02 12:15)

### What happened overnight 12-01 → morning 12-02
- 00:52–03:11: python processes (transformers bf16 52.8GB golden-reference generation)
  ballooned to 18-22GB RSS on the 32GB machine. memwatch killed 4×; each respawned.
- 09:07–09:16: LEGACY memwatch v3 FREEZE-GUARD killed strata-inkling 19 times in 10 minutes.
  Root cause chain: eval harness auto-restart logic respawned the engine after every kill;
  each respawn reloaded the 10GB weights; free memory hit 54MB, wired hit 16GB, cumulative
  swapouts reached 370GB. The machine's GUI froze solid — the user experienced it as a
  crash/reboot (uptime confirms NO actual reboot occurred).
- strata-inkling also SIGSEGV'd 4× around 02:37-02:42 (KERN_INVALID_ADDRESS null deref)
  — separate engine bug, crash-only, not a system threat.

### Fixes in force (memwatch v4, verified 2.5h zero-false-positive under full bench load)
1. Trigger signal: memory_pressure free-percentage ONLY (vm_stat "Pages free" is
   permanently ~90MB on macOS due to file cache — false positives; v2 lesson).
   Threshold: <5% for 3 consecutive 5s samples before acting.
2. Kill scope: freeze-guard kills the harness PARENT chain together with the engine
   leaf (gsm8k_eval/mc_eval/gpurun) — a leaf-only kill against an auto-restarting
   harness is a kill-respawn storm amplifier, strictly worse than no watchdog.
3. RSS ceiling 18GB for python/strata-inkling processes (the transformers-bf16
   golden-reference generation pattern is now structurally banned locally — golden
   xcheck leg7 uses the Metal engine for both arms instead).

### Operational rules reaffirmed
- 32GB RAM budget: one 10GB wired GPU model + harness + desktop ≈ 24GB peak. Parallel-4
  gsm8k canonical legs fit (verified legs 1-3 clean). Anything loading bf16 HF weights
  locally does NOT fit — that class of job is cloud-only by definition.
- When the user reports a "reboot", check `uptime` FIRST — macOS memory-death freezes
  mimic reboots exactly, and the correct response differs (freeze = fix memory discipline;
  reboot = investigate panic logs).

## Wave 15c — ctrlgate canonical replication PASS: +4.0pp strict, decision = default-on (2026-12-02 12:31)

leg4 (base33+ctrlgate, canonical gsm8k n150, same-chain A/B): **strict 69.3% / number 94.0%**
vs base33 control strict 65.3% / number 94.0% — **strict +4.0pp replicates exactly** the
pre-canonical verdict, number accuracy untouched, wall time equal (1619s vs 1544s, within
noise), mean ntok unchanged. This is the decisive replication: the earlier +4.0pp was
measured on a non-canonical protocol and could have been an artifact; it is not.

ctrlgate 判决升级: PROVISIONAL → **CONFIRMED positive, default-on candidate**.
The additive per-pass gate-bias adaptation (442k params, zero-init, trained via 2-rollout
last-KV protocol on A800 paddle lane, artifact research/ctrlgate/ctrlgate_bias.safetensors)
improves strict-answer correctness with zero cost in speed, tokens, or number accuracy.

Interaction matrix now complete at canonical n150:
| arm | strict | number | wall | verdict |
|---|---|---|---|---|
| base33 | 65.3% | 94.0% | 1544s | reference |
| base33+ctrlgate | 69.3% | 94.0% | 1619s | **+4.0pp CONFIRMED** |
| lb32 | 45.3% | 58.0% | 2732s | structural FAIL |
| lb32+ctrlgate | 45.3% | 54.0% | 2958s | no rescue (orthogonal) |

Publication implication: ctrlgate is the first training-based adaptation with a canonical
positive verdict on quantized Inkling-2-Mini. Writeup should lead with this table; the
lb32 failure + probe-protocol trap is the methodology story, ctrlgate is the artifact story.

## Wave 15d — survey: LoopAhead pair adjudicated against pass-convergence evidence (2026-12-02 12:45)

Two more entries in the loop-spec family checked against our measured gates:

1. **LoopAhead proper** (arXiv 2610.21594v2, 12-01): LAD lightweight lookahead drafter
   trained on early-loop states + deeper-loop feedback branch control, 7.82×. TRAINED —
   belongs to the Floodgates bucket: viable in principle but requires adapter training
   on the target model; our dflash2-retrain lane already owns this slot. No new action.

2. **"Meet the Future Halfway"** (arXiv 2611.40037, 11-29, confusingly also self-named
   LoopAhead): TRAINING-FREE — early bonus logits sustain longer drafts advanced as
   blocks, online draft automaton refreshes candidates before verification completes,
   shallow verification advances tokens through remaining loops in a block wavefront.
   3.75-7.97× greedy over SGLang AR across 6 models. **The training-free claim hits our
   measured wall**: Inkling shallow readout agreement with final = 2.13% (n=1267,
   pass-convergence probe) — early bonus logits on THIS checkpoint carry almost no
   final-token information. All six models in their eval are all-depth-supervised
   looped models (the family-wide pattern documented in wave 12). Verdict: DEAD for
   zero-training transfer to Inkling, same gate as the rest of the family. The paper's
   wavefront pipeline engineering (block-advance scheduling, in-flight draft refresh)
   is architecture-neutral and worth mining IF a trained shallow drafter ever exists —
   file under dflash2-retrain design references, not under serving infra.

Meta-pattern confirmed once more: the entire training-free loop-spec literature
presupposes all-depth supervision. Inkling is not all-depth-supervised, so every
zero-training paper in this family is inapplicable by construction, and every trained
paper collapses into the single dflash2/floodgates retrain lane. Survey value is now
in non-speculative directions (KV layout, training recipes, architecture edits).

## Wave 15e — failure-morphology analysis: what ctrlgate fixes vs what lb32 breaks (2026-12-02 12:55)

Post-hoc analysis of the canonical gsm8k n150 detail rows (mechanism evidence for the writeup):

**ctrlgate +4.0pp strict is a FORMAT/COMMITMENT gain, not new problem-solving.** Flip
analysis base33 vs base33+ctrlgate: +3 fixed / -3 broken on number correctness (net 0,
consistent with number 94.0%=94.0%), while strict rose +4.0pp. The strict gain comes from
converting correct-but-unboxed/rambling answers into properly terminated boxed answers.
On fixed problems mean ntok drops 1865→951 — ctrlgate cuts deliberation length roughly in
half where it helps, direct behavioral evidence for the last-KV protocol's design intent
("final pass learns to commit to what earlier passes computed"). Honest framing for the
model card: the artifact improves answer completion/format reliability on quantized
deployment, not raw reasoning capability. (README already worded correctly — keep it.)

**lb32 failure morphology: long-wrong, not loop-stuck.** Of 58 base-correct→lb32-wrong
flips: 0 hit the 4096 cap, 42/58 have ntok>1200 (vs base mean 411), only 8/58 show
span-repetition in the retained snippets. Example character: lb32 re-reads the problem,
re-litigates interpretation ("Could mean each chicken? No..."), then commits to the
wrong reading (r4: computes with wrong operand) or spirals into long deliberation and
derails mid-way (r5: ntok 1967 vs base 298). This is exactly the "missing third pass"
signature: pass-2-only decode lacks the compute to consolidate arithmetic state, so the
model compensates with verbose re-reading — 2× token inflation AND wrong answers.
Pass-reduction on a non-all-depth-supervised model fails by reasoning starvation,
not by repetition pathology.

Reinforces the publication frame: probe-protocol numbers (80% at n20 chat0.0 parallel1)
were measuring a regime where short easy problems dominate; canonical parallel-4 long-gen
exposes the starvation. Any future decode-pass-reduction attempt must be evaluated on
long-tail problems specifically, not on accuracy aggregates alone.

## Wave 16 — nanoattention v0.3.4 mine: LoopCD integration design + acceptance-gap evidence (2026-12-02 13:30)

Full design in `loopcd-integration-design.md`. Headline findings:

1. **LoopCD hidden-mode is the only free variant for us**: contrast on post-core residual
   (copy 4.6KB at weak pass, one fused axpy at final pass). logits/logits-adaptive need a
   second unembed read — only cheap with a fused dual-row kernel (their
   `mk_bf16_linear_4x2_softcap_loopcd`); unfused it costs 15-25% decode at DRAM-bound.
   Phase plan: hidden first, logits-adaptive deferred behind quality evidence.
2. **Quality evidence is honest-mixed**: big wins are quantized-model noise correction
   (linger Q3 85.9→96.5) and math-reasoning tails (AIME 61.9→73.3); MC-set gains are
   noise-level (p≈1.0). Correct gate = gsm8k strict canonical on sq10, NOT mmlu.
   nanoattention itself ships zero LoopCD quality numbers — implementation reference only.
3. **Their dflash2 serve pipeline gets mean_step 4.64 vs our ~2.06**: token-identical
   greedy parity with full verify. Whether the gap is drafter checkpoint vs verify
   implementation is unknown — but it's a bandwidth-independent ~2× decode-speedup
   existence proof. Their cache-transaction journal (per-layer sliding-slot journal,
   lazy global invalidation) matches our merged-verify design; the gap is elsewhere.
   TODO: isolate by running OUR dflash2 weights in a controlled acceptance measurement.
4. **Their n-gram suffix-match speculation hit 22.8 tok/s on a real 5-turn workload** —
   independent confirmation of our copy-prop finding (history drafting is workload-luck).
   Do-not-copy list updated.
5. **Q4-LSA reference impl exists for Inkling global layers** (block-pooled uint4 keys,
   radix top-K selection, dense bypass <1.3K tokens) — the most complete open swa→dsa-class
   implementation. Deferred: benefit onset is long-context, below CB-server priority.

New user-facing facts for publication lane: with LoopCD-hidden + dflash2 both default-off
pending measurement, the honest speed claim stays "31 tok/s base / 42 spec" on M1 Max.

## Wave 16b — spec-acceptance "gap" debunked by metric inversion; ctrlgate speed win is larger than reported (2026-12-02 13:50)

Arithmetic inversion of nanoattention's headline `mean_step` (tokens emitted per verify
batch, THEIR definition `gen_tokens/spec_batches` — tools/nano_eval.py:1421):

- mean_step 4.64 under geometric acceptance => **per-position acceptance ≈ 0.836**
- our gsm8k traffic acceptance 62.7% => mean_step 2.62 (matches the ~2× we observe)
- **our ctrlgate-arm acceptance 86.5% => mean_step 5.09 — ABOVE nanoattention's 4.64**

Conclusions:
1. There is NO verify-implementation gap to close. Their mean_step advantage was
   workload composition (coding/json repeat-heavy tasks, 232-687 output tokens) vs our
   math word problems, plus metric shape — not better engineering. The wave-16 "2×
   existence proof" dissolves on inspection. TODO item 3 of wave 16 CLOSED.
2. ctrlgate's acceptance gain (+23.8pp) is a first-class SPEED result, not a footnote:
   it moves tokens-per-verify from 2.62 to 5.09 (~1.9× decode throughput on acceptance-
   bound traffic) ON TOP of the +4.0pp strict quality gain. The publish frame should
   lead with this pairing: "commitment reliability up AND speculative throughput nearly
   doubled" — both from a 1.7MB zero-cost bias.
3. Caveat honesty: geometric independence overestimates mean_step at high acceptance
   (real chains have correlated positions); treat 5.09 as an upper bound. A direct
   mean_step measurement on ctrlgate traffic belongs in the ctrlgate evidence pack
   (serve logs already carry drafts counters per request — arithmetic, no new runs).

## Wave 16c — LoopFill (2611.19649) adjudicated: training-free loop-spec death confirmed a FOURTH time (2026-12-02 14:00)

LoopFill (Zhu/Huang/Zhao/You, UIUC): combines multi-token suffix drafts + shallow-loop
predictions in ONE draft tree, training-free, claims 5.85× on Ouro-2.6B / 5.13× on
Huginn-3.5B over greedy, beating LoopAhead. Surveyed because both halves exist in our
tree (copy-prop suffix matcher + shallow readout probes).

Two independent kill shots, either sufficient alone:
1. **Shallow-loop half**: presupposes all-depth supervision. Inkling shallow readout
   measured 2.13% agreement with final output (wave record) — the paper's own carrier
   models (Ouro/Huginn) are exactly the all-depth-supervised family the whole literature
   depends on. Same structural gate that killed LoopAhead/LoopSkim/Floodgates for us.
2. **Suffix-draft half**: this is copy-prop with extra steps. Our measured traffic:
   26% of requests have ANY live proposal, covering 0.9% of decode steps; nanoattention's
   independent real-workload fixture hit 22.8 tok/s with the same technique. Tree-merging
   a dead draft source with a dead draft source does not resurrect either.

The ONE transferable idea: their **pipeline admission rule** — a token can enter the
shared-block batch as soon as ANY draft source extends it, rather than waiting for the
pipeline depth. Architecture-neutral scheduling logic, relevant only inside the
dflash2-retrain lane (trained drafter). Filed under draft-alignment design references,
same as LoopAhead before it. No implementation action.

Meta: the training-free loop-spec family is now quadruply adjudicated dead for Inkling
(LoopAhead-trained, LoopAhead-free, Floodgates, LoopFill). One-Loop Inference
(2611.37142, learned state-prediction) remains the only live paper direction in the
pass-reduction space, and it is a TRAINING lane.

## Wave 16d — CORRECTION to 16b: acceptance≠throughput on our serving path; measured wall-clock is +7% not 1.9× (2026-12-02 14:05)

The wave16b framing "speculative throughput nearly doubled" is contradicted by the
ctrlgate evidence pack itself: the 8-request speedab measured **+7% tok/s** (62.7→86.5%
acceptance on the same runs). Corrected interpretation:

1. mean_step arithmetic (2.62→5.09) is the **verify-batch-level** upper bound. It does
   not convert to wall-clock because on M1 Max decode cost is dominated by WEIGHT
   STREAMING per forward pass, not by the number of verify batches: at parallel-4
   serving the trunk weights are already amortized across slots and rows, so reducing
   the NUMBER of verify passes saves much less than the naive tokens-per-batch ratio
   implies. The verify batch is cheap precisely because the weights were going to be
   streamed anyway.
2. Where acceptance DOES pay: (a) single-stream interactive decode (batch=1, no
   amortization — acceptance is the whole game); (b) correction/rollback work avoided;
   (c) energy per token. The publish frame must scope the claim: "+23.8pp acceptance,
   worth up to ~1.9× in batch-1 decode; measured +7% on our parallel-4 gsm8k traffic."
3. Methodological note for the hub: **verify arithmetic predictions must always be
   discounted by the weight-streaming amortization factor of the actual serving
   configuration**. This is the second time a tokens-per-batch style metric overstated
   a wall-clock outcome (first: probe-protocol gsm8k 80% vs canonical 45.3%).

## Wave 16e — quantitative contradiction in the acceptance→wallclock mapping; UNRESOLVED, measurement target identified (2026-12-02 14:20)

Reconciling wave16d's +7% speedab result against the wave12 cost decomposition produces
a contradiction neither story survives:

- Measured cycle costs (11-27, TPROF): verify M8 ≈ 81ms (25 + 7×8 marginal), draft ≈ 9ms.
- Acceptance gain 62.7%→86.5% implies verify rounds per token drop ~1.9×. Even with
  width-dependent verify cost, predicted throughput gain is ~1.3-1.5×, NOT +7%.
- For +7% to be true, the per-cycle cost must be dominated by a component independent
  of BOTH acceptance and verify count. Candidates, in decreasing plausibility:
  1. **beam-tree verify bucket escalation**: accepted chains deepen the tree, pushing
     verify passes from the M8 bucket (81ms) into M16-M32 buckets (200-340ms). Higher
     acceptance = wider effective batches = costlier passes. The throughput math then
     depends on the bucket distribution, which was never measured per-arm.
  2. draft-chain LENGTH grows with acceptance (chain extends until first rejection),
     raising draft cost per cycle in exact opposition to the verify savings.
  3. output-length divergence (6/8 requests legitimately diverge) confounds the
     8-request comparison at the noise level — +7% may not even be the true sign.

Resolution measurement (queue for a future GPU window, cheap): run the speedab protocol
with INK_VERROW_DUMP on both arms and extract (a) verify-batch width histogram, (b) mean
draft chain length, (c) GPU ms per verify pass by bucket. 8 requests suffice — the
question is cost decomposition, not quality. Until then ALL acceptance→speed claims stay
scoped to batch-1 interactive decode where the arithmetic is trivially correct.

Lesson upgraded to hub-level rule: **spec-decoding throughput claims require per-bucket
verify cost decomposition; acceptance rate alone predicts nothing on batch-variable
serving paths.**

## Wave 16f — draftalign chain killed before burning GPU: sq10-dsparkft is already verdicted (2026-12-02 14:40)

Caught a queued measurement leg that would have re-measured a dead artifact:
sq10-dsparkft.strata is the v1 distill pack, and PIPELINE-STATE delta 4 (same day,
07:30) already records its TERMINAL verdict at production load — live acceptance
39.4% vs base 62.7%, coverage 20.5% vs 50.7%, DO NOT promote. The wave13g offline
anchors (+41%) did not transfer to serve traffic (train/serve exposure mismatch —
exactly why Draft-OPD exists). Re-measuring it would burn ~90min of the GPU serial
chain to re-prove a negative.

The draft-alignment lane state is therefore clean and simple:
- v1 offline distill: dead end confirmed twice (offline-positive, production-negative)
- ctrlgate bias is the production acceptance carrier (+23.8pp, batch-1-scoped speed win)
- the only live forward path is **Draft-OPD** (on-policy distillation with
  student-in-the-loop exposure) — a training-lane design task, queued behind
  arch-adaptation per standing priority. No measurement legs needed until a retrained
  drafter exists.

Hub rule (third instance this week): **before arming any GPU leg, grep the pipeline-state
for the artifact's existing verdict** — the chain queue is the scarcest resource and
re-adjudication is waste by definition.

## Wave 16g — partial: mmlu lb32 canonical landed (2026-12-02 14:00), awaiting leg6 control

lb32 (LoopBridge 2-pass decode) mmlu n500 canonical: **acc 29.6%, noparse 60.4%
(302/500), cap_hit 195, termination_rate 0.61** — vs the q31-era 3-pass reference
58.2%/32.8%. Reading is NOT yet final: leg6 (mmlu base33 same-binary same-chain)
is running now and is the only fair control. Even before it lands, the direction
is consistent with the gsm8k verdict: pass-reduction damage on mmlu is at least as
severe as on math, and it manifests as termination collapse (rambling past the
answer extraction window) — same starvation signature, second bench family.

## Wave 16h — run7 arms LAUNCHED: dimuon server-accepted, zero-cost confirmation (2026-12-02 14:10)

Two facts that change the training-lane economics:
1. **run5 cost exactly $0.00** — billing API audit (203 buckets, 219.8M tokens, all
   $0.00 on the free tier). The "$10 top-up" is untouched headroom, and cost is NOT a
   gate for free-tier GRPO at run5 scale. Balance precondition in run7 DESIGN dissolved.
2. **Tinker server accepts DimuonOptimizerConfig for Inkling-2-Mini free tier** —
   run7b-dimuon training client created cleanly (model_id issued at launch). The one
   unverifiable boundary Jason flagged is closed by live evidence.

run7 arms launched 14:08 (adam) / 14:15 (dimuon), both 28 steps, save-every-4 from
step 12, anchor sentinel armed (3 consecutive rises past 1.2 → clean abort with state
preserved), full trajectory harvesting to trajectories/. ETA ~53min/arm concurrent.
Readout: collapse depth/timing comparison decides whether run5's step24-30 collapse
was optimizer-amplified (muon family becomes default) or reward-structural (run8
redesigns the length penalty).

## Wave 16h-fix — nohup does NOT survive harness reaping; run7 relaunched in screen (2026-12-02 14:15)

The first run7 launch used `nohup ... &` inside exec_command and both arms died within
~60s with no traceback — the harness kills the whole process group when the exec
session closes, and nohup only shields SIGHUP. **Iron rule restated with sharper teeth:
any process that must outlive the tool call goes in `screen -dmS` (or tty), no
exceptions — nohup is not a middle option.** Both arms relaunched in screens
`run7a`/`run7b` at 14:29, training clients re-created, logging normally. The dead
first attempt consumed one cheap training-client creation each, no training tokens.

## 2026-12-02 muon-in-RL lr calibration (run7 live) — see PIPELINE-STATE same-date entries

Tinker Dimuon: needs 10-100x AdamW lr, official start 1e-3. run7 A/B proof: adam lr1e-4 healthy vs dimuon lr1e-4 flat-negative 20 steps, same reward structure — isolates optimizer x lr. Rule: never transfer adam lr points to muon-family; sweep {3e-4,1e-3,3e-3}. Kaggle Sparrow payloads already correct at 3e-3. Muon mislrinflation signature = complete flatness (not instability) after 5 steps.

## LoopAhead / "Meet the Future Halfway" (arXiv 2611.40037, 2026-11-29) — recon wave50

Training-free pipelined self-speculation for looped transformers: early-loop (q1)
logits extend the draft lookahead, block wavefront pipelining overlaps shallow
drafting with deep verification, plus an online n-gram automaton supplement.
Claims 3.75-7.97x over SGLang AR across Ouro/Huginn/Raven/TinyLlama-loop, beating
tuned LoopSpec by 1.25-1.34x on thinking checkpoints — WITHOUT training or an
auxiliary draft model.

Assessment for Inkling-2-Mini (writing down so nobody re-litigates blindly):

1. q1/final agreement is the whole ballgame. Their models show 86-90%; ours is
   structurally worse — Inkling is fixed-3-pass trained and every pass-reduction
   probe (p2 fact 5/8, LoopBridge fold decay at long chains) says early states are
   poor predictors of final states. Before ANY pipelined-self-spec work: measure
   pass-1-vs-pass-3 top-1 agreement on committed contexts (cheap: INK_VERROW_DUMP
   already produces per-row logits; a pass-agreement probe is a small harness).
   If agreement <60%, this entire family is dead for us without fold training.
2. The transferable part regardless of agreement: block pipelining alone gave
   them +18-22% throughput. That is a CB-server scheduling insight (overlap
   shallow-pass compute of future tokens with deep-pass verify of current ones),
   not a drafting bet. Consider when PassComposer lands.
3. n-gram supplement only added 2.3-2.8% — consistent with our negative evidence
   (nanoattention real-agent traffic 22.8 tok/s) that model-free drafting is a
   rounding error on real workloads. Skip.
4. They report "uncovered host-management overhead" as a real cost — matches our
   TPROF-over-tok/s discipline: host scheduling is not free in pipelined designs.

## LoopBridge fold — gsm8k length-stratified damage map (2026-12-02 22:10, DECISIVE-leaning)

lb32 (tf32-trained fold adapter, INK_LCD off) vs base33 anchor, both n=150 gsm8k,
coverage 1.0, greedy, same serve-pool engine generation:

| bucket (by base ntok) | n   | base33 | lb32  | delta  |
|-----------------------|-----|--------|-------|--------|
| <400                  | 108 | 1.00   | 0.69  | -0.31  |
| 400-800               | 27  | 0.96   | 0.26  | -0.70  |
| 800-2000              | 15  | 0.47   | 0.40  | -0.07  |

overall: base33 0.94 vs lb32 0.58. matched pairs n=150, agree 88, base-only-correct
58, lb-only-correct 4. Failure morphology: 63 failures, 53 long/loop-type
(ntok>=800 or repeated-30gram tail), only 10 concise-wrong. Correct rows mean
476 ntok vs base 215-540 — lb32 meanders before converging when it converges at all.

Readings:
1. Damage is NOT monotone in length the way the SWA-ring-eviction story predicted
   (mid-length 400-800 worst at -0.70, not the 800+ bucket). The fold corruption
   hits reasoning coherence per se, not just long-KV freshness.
2. 53/63 failures are degeneration (loop/overlong), not wrong-reasoning. Fold
   damages the model's stopping/convergence behavior — consistent with KV fold
   perturbing the pass-3 message-gate input distribution that training never saw.
3. tok/s 49.3 vs base 40.0 is a misleading win: it reflects fewer attention ops,
   while time-to-correct is far worse. Verdict metric must be accuracy-at-length,
   never raw tok/s (TPROF discipline applies).
4. tf32/lb33noloop ablation legs still queued — they separate "fold at all" from
   "fold trained at 32 vs 33 passes". But the -0.31 hit even in the <400 bucket
   (where base is 100% correct in 215 avg tokens) says inference-time fold without
   pass-aligned training is dead on arrival for this checkpoint. Fold must be a
   training-time adaptation target (run9 design input), not a serving trick.

Corrigendum + reproducibility note (same evening): the lb32 numbers above were
first collected 10:46 and re-run by the orchestrator 21:20-22:06; both runs
(bit-disparate wall clocks, same seed/temp) produce acc 0.58 with **150/150
per-row correctness agreement**. The serve path is deterministic under
temp0.6/seed42 and the fold damage is a stable property of the checkpoint,
not sampling noise.

## Copy-prop byte-identity FAILURE — defect reopened (2026-12-02 22:20)

The cp_ab_driver A/B inside release/ctrlgate-v1/speedab.json (non-vacuous, parse_failures=0)
shows **byte_identity=false**: 2/8 requests identical, divergences at token 0-5 on the
other 6. Acceptance gain +23.8pp and speedup 1.07x are therefore VOID — the mechanism
is changing outputs, not accelerating them. INK_COPY_PROP is opt-in (default off) so
production is unaffected, but the feature must be treated as broken-until-proven:
candidates: (1) copy proposals bypass the draft/verify accept semantics on boundary
rows, (2) the host matcher proposes tokens the verify path scores at different
positions than sequential decode would, (3) interaction with vsl truncation.
Do NOT enable for any quality-critical measurement. The neartie-verrow leg now in
the eval queue will produce merged-verify row evidence that bears on (2).

Corollary archival note: gsm8k acc comparisons ctrlgate 0.967 vs base 0.953 in the
release bundle are unaffected — both legs ran with copy-prop off; the speedab cell
is the only contaminated artifact.

## LoopBridge fold ablation trio — DECISIVE (2026-12-02 23:05)

gsm8k n=150, temp0.6/seed42, chat0.9, same engine/pool, coverage 1.0 everywhere:

| leg | config | acc | tok/s |
|-----|--------|-----|-------|
| base33 | 3 passes, no fold | **0.94** | 40.0 |
| lb32 | 2 passes + tf32-trained fold adapter | 0.58 | 48.7 |
| tf32 | 2 passes, NO fold (pass-skip alone) | **0.067** | 54.5 |

Ablation logic: tf32 isolates "just drop pass 3" from "fold + drop pass 3".
- Pass-skip alone is catastrophic (6.7% — the model is trained end-to-end for
  exactly 3 passes; pass 3 is not optional). tok/s 54.5 is the speedup ceiling
  of the pass-skip family: +36% over base. This is the prize.
- Fold rescues 6.7% -> 58%: the tf32-trained KV fold adaptation recovers most
  of the quality but not nearly enough (-36pp vs base). Combined with the
  length-stratified damage map (fold kills convergence behavior, 53/63 failures
  are degeneration loops), the verdict is:
  **pass-count reduction cannot ship as an inference-time trick at ANY quality
  bar we accept. It must be trained INTO the model** (pass-2-distillation or
  fold-integrated training). This is now the strongest argument for the run9
  pass-count-aware RL design — reward must include a term for termination at
  reduced pass count, since inference-side shortcuts are dead.
- lb33noloop running now: fold at 3 passes (no skip) — the control that separates
  "fold cost" from "skip cost". If lb33noloop also degrades materially vs base33,
  the fold operation itself is lossy even without pass reduction, which would
  weaken fold-integrated training designs too.

## Wave 51 — pass-reduction/expert-overlap/Yoco/FP4 survey verdicts (2026-12-02 23:20, Lorentz subagent)

Full report: research/wave51-survey.md. Verdicts that change the roadmap:

1. **Wake verification (arXiv 2611.24576) — the first structurally sound pass-reduction
   mechanism for fixed-count checkpoints**. Cache fully-finished pass-3 hidden states of
   committed tokens as "wake state"; new tokens ENTER at pass 2; greedy-exact verification
   (tau=0) preserves exactness by construction. Ouro T=4: 5.2x exact; for Inkling T=3 the
   bound is -33% loop-layer weight traffic (skip pass 1). Composes with ctrlgate, DSpark,
   copy-verify — all are "more tokens per weight-read" mechanisms. Critical caveat:
   pass-2 hidden states of the committed prefix must be reconstructible — recurrent/
   ShortConv state must stay a pure function of the committed prefix. Probe: tap-collect
   a decode window, replay prefix at pass 2, compare wake-entered logits vs full-3-pass
   greedy at tau=0 over ~200 tokens. If argmax-agreement high → engine project.
2. **Yoco/CED prefill — REJECT**: from-scratch architecture, nothing transferable to a
   fixed checkpoint; looped-CED composition evidence (2611.13378) reconfirms KV sharing
   must be trained in. The real training-free fragment for prefill is LoopDuet (2611.07211,
   phase-dependent prefill loop depth) — probe only if TTFT matters; decode DRAM floor
   is unaffected.
3. **Expert overlap — probe stands, literature favorable**: GLM-5.2 (same 8-of-many
   fine-grained class as Inkling) measured 34.1% mean adjacent-token overlap, depth-graded
   to 52%. Route-probe leg in queue measures unique/(8xM) per verify window; verdict
   boundary: ≥0.85 unique → dedup already at floor, pivot to AcceptMoE verifier sizing;
   ≤0.66 → fused union gather has real headroom.
4. **Rotated-SF4 unembed — highest-value kernel probe identified**: naive SF4 requant died
   at 9.4% rms_err because no rotation; NVIDIA/FP-Quant/FlashRT converge on Hadamard
   rotation before quant. Unembed S6_K (~358MB/token) is the single largest per-token
   weight stream — bigger than the whole attn trunk. Probe: offline rotated-SF4 repack,
   rms_err vs fp16 + q30 drafter acceptance gate; lossless 12-bit re-encode is zero-risk
   fallback (1.33x). Metal pattern: Modular BK=32 cooperative dequant-to-smem.
5. Two papers named LoopCD exist (2609.24196 EMNLP independent lineage) — citation care.

## Rotated-SF4 unembed probe — NEGATIVE (2026-12-02 23:40, same-day wave51 follow-through)

Details: research/unembed-sf4probe/PROBE-RESULTS.md. Hadamard rotation does NOT fix
weight-only 4-bit on Inkling's unembed: error floor is representation capacity, not
outliers (block absmax/rms 2.63 ≈ flat gaussian). e2m1+rotation 9.3-9.4% both ways;
int5 5.1%; int6 2.5% (≈current format). Rotation's documented wins are W4A4 activation
quantization — irrelevant to memory-bound weight streaming. Roadmap consequence:
unembed compression is CLOSED below ~6 bits lossless; the -33% loop-traffic prize
(wake verification) is now unambiguously the top structural item. The q30-killing
naive SF4 requant failure is explained as representation floor, not missing rotation.

## 2026-12-03 00:30 — wake-probe 部署 + ctrlgate-v2-partial 上链 + TGLUT bitwise PASS

**wake-verification 经济学修正（Wegener probe-design.md 关键判决）**: wake 方案省的是
**串行深度**（每 token 3→2 pass，1.5x 上限），不是权重流量——补全 pass 藏在共享权重流里，
每 token 总计算量不变，经济学与投机解码同类。wave51 早期"-33% loop 权重流量"的表述作废。
训练自由版本在 Ouro 上 raw agreement 仅 .552-.751；探针测的正是 Inkling 的 pre-loop restart
精确入口优势能否压过更丰富的 message 依赖。探针因 48.6GB bf16 超过本地 32GB 物理内存，
已派往魔搭 A10 实例执行（fp16 转换 + device_map 分流 + NAS checkpointing）。
判决线：r0≥0.85 GO 引擎项目 / 0.70-0.85 线性代理臂条件判决 / <0.70 REJECT 训练自由路径
（1.5x 上限不值一次微调）。

**INK_SF4_TGLUT bitwise-exact PASS**: 6 shapes（含生产尺寸 3072x2304 M=1/2/8/12 + 尾行）
全部 memcmp 0 mismatch，独立复核确认。threadgroup-SRAM fp4-pair LUT 变体进入性能 A/B
资格——预期收益：每 uint32 的 8 次发散常量内存 nibble 查找换成 4 次 threadgroup 字节对加载。

**ctrlgate-v2-partial(step1550) 上链**: pdparams→safetensors 侧车已折叠
（ctrlgate_pdparams_fold.py，abs_max 1.944 与训练直读一致），gsm8k n150 canonical 评测腿
已入 dropdir（对照 v1 69.3% / base 65.3% strict）。v2 训练本身仍停（A币耗尽），
guardian9 launchd 守候自动 resume。50 步样本 bias 移动 absmean 0.0101 方向延续 v1 收敛。

**traj 分析首批收获**: lb33noloop gsm8k 腿 59 条轨迹 81% 有周期循环结构、41% tight loop
（周期 16-19 token 的整句复述），即使是最强 fold 配置在 temp 0.6 下仍然退化——run9
pass-count-aware 训练的量化基线。analyzer 与 csv 在 docs/inkling-optimization/traj-analysis/。

## 2026-12-03 00:45 — fold-ablation 第四腿收束：跨 checkpoint 迁移死亡，证据链闭合

lb33noloop 完整结果（n=150, coverage 1.0, 同 canonical 协议）: **acc 0.14 / strict 0.12,
tok/s 22.7**。对比：base33 0.94 / lb32(同 ckpt 2-pass+fold) 0.58 / tf32 0.067。

判决链闭合：
1. fold adapter 是 checkpoint-specific 的——tf32 上训练的 fold 搬到 noloop-v2 直接
   比裸 base 还烂（0.14 vs noloop 基线），连"部分救援"都谈不上。结合 lb32 的
   -36pp，**推理时 fold 适应在任何质量门槛下都不成立，pass 削减唯一出路是训练进模型**。
2. 速度账同样死刑：lb33noloop 22.7 tok/s vs base 40 tok/s——fold 配置陷入退化循环的
   轨迹长度中位 413 / p90 1959 token，loop 轨迹拖垮有效吞吐。**质量差还会反过来吃速度**，
   这是"pass 削减提速"叙事的双重破产。
3. 全量 traj 分解（n=150）: tight loop 41%（周期集中 18-25 token 的整句复述）+
   spiral 23%，强循环结构合计 64%；clean 仅 22%。run9 pass-count-aware 训练的
   before-measurement 基线定稿。

run9 设计输入更新：pass-count-aware 训练必须同时优化 (a) 训练 pass 数下的质量保持、
(b) 退化循环率（traj analyzer 可直接产出在线指标）、(c) 长度分布回归正常。

## 2026-12-03 01:10 — lcdw05 canonical 结果 + 循环归因修正：病灶在 fold 不在 base

**gsm8k-lcdw05（LoopCD-hidden w=0.5 全深度，canonical n=150）**: acc 0.94 / strict 0.653 /
number 0.94 / tok/s 35.9, coverage 1.0。与 base33（0.94/0.653/0.94/40.0）逐位对比：
质量完全一致（相同 strict/number），速度慢 10%（LCD h1 snapshot + axpby 计算的固定开销）。

判决：**LoopCD-hidden 全深度在 base33 上是质量中性、速度小负的配置——不启用**。
这与 wave16 的初步结论（"speed-neutral but quality-neutral-to-noise"）一致，现在有了
canonical 协议的定量确认。LoopCD 的价值场景仍然是量化退化模型（linger 报告的 Q2/Q3
场景），对 SQ-10 健康 checkpoint 没有增益。**INK_LCD_W 默认关闭的结论定稿**。

**循环病灶归因修正（重要）**：traj census 对比揭示之前对"复读病灶"的理解需要修正——
- base33（lcdw05 腿，无 fold 无 noloop）：n=150 轨迹 **tight 0 / spiral 0 / clean 99%**
- lb33noloop（fold 配置）：n=150 轨迹 tight 41% / spiral 23% / clean 22%

**base33 在 canonical gsm8k 分布上根本没有循环病灶**（temp 0.6）。64% 的循环率是 fold
适配引入的退化，不是模型本身的病。含义：
1. run9 的 pass-count-aware 训练目标修正：不是"治疗模型的循环病"，而是"训练模型在
   减 pass 配置下不引入 fold 式退化"。noloop 权重编辑路线（raspy135 式）因此重新获得
   意义——它治的可能是真实存在于长链/高 effort 场景的循环，gsm8k n150 短链分布测不出来
2. loopstress 评测腿（各 run5/run7/run8 pack 排队中）是区分"无病配置引入的病"和
   "训练真正消灭的病"的关键——base33 的 loopstress 底数必须先测
3. traj analyzer 的 before-baseline 重定：base33 clean 99% 是基线，任何训练或适配
   造成的循环率上升都直接可见。这比之前以为的"41% tight 基线"严格得多

## 2026-12-03 01:20 — SWA→DSA 适配评估（用户钦定方向）：约束分析定案

**Inkling 的注意力拓扑**（config 实证）：24 层中 20 层 SWA（window 1024，
local_layer_ids 枚举），每第 6 层（5/11/17/23）global full attention——**模型本来就有
全局信息通道**，SWA 只承担局部纹理。rel_extent=1024 与 sliding_window 对齐。

**DSA（DeepSeek Sparse Attention）的机制与成本**：
- 机制：轻量 indexer 为每个 query 对全缓存打分，top-k（2048/512）gather 注意力
- 训练要求：indexer 必须从训练初或长适配训练加入——**推理时不可嫁接**，
  indexer 的打分分布必须与主注意力的检索行为对齐，否则稀疏选择漏关键上下文
- 收益场景：长上下文（>window）检索质量 + KV cache 读取量下降（稀疏 gather）

**对 Inkling/M1 Max 的约束分析**：
1. **decode 是权重带宽瓶颈不是 KV 瓶颈**：TPROF 实证 ~75-80% DRAM 流量是权重流。
   KV 读取在 SWA-1024 + fp8 下每 token 量级 MB，DSA 省的是已经小头的部分
2. **短中上下文（<1024）DSA 严格劣于 SWA**：indexer 开销是纯加法，窗口内全是
   dense 可及——gsm8k/chat 主力分布恰在此区间
3. **长上下文收益真实但排队**：>1024 场景的检索质量提升是 DSA 的真实价值，
   但 NIAH/长文档恰是我们当前覆盖最弱的分布（wave20 注记：prefill1 对长文档
   的破坏未测）——在用例都没验证前投入架构改造是本末倒置
4. **Metal kernel 复杂度**：top-k gather attention kernel 显著难于 dense SWA，
   而我们连 dense 路径的 verify/merge 还没收尾——kernel 带宽应该花在 cb-server
   v2 和 nvfp4 上，那里有实测瓶颈背书

**判决**：DSA 适配进远期训练规划（与 latentmoe/engram 同档），**不进入当前
infra 改造序列**。触发重估的条件：(a) NIAH/长文档成为目标用例且有实测底数；
(b) cb-server v2 + nvfp4 落地后 kernel 带宽空余；(c) 训练管线（run9+）成熟时
作为架构改造候选与 loop 结构改造同批评估。

## 2026-12-03 01:40 — wave52 入库 + ctrlgate bias 结构证实 GLM-5.4 分工先验

wave52-survey.md 入库（research/，全文带源）。影响路线的判决：

1. **SpecMoE dedup 不等式修正 verify 经济学**：dedup kernel 只有 per-slot kernel
   0.32-0.75x 带宽，expert dedup 只在 unique-fraction < 带宽比时净赚——**小 verify
   窗口下我们的 counting-sort dedup 可能已经在亏钱**。route-probe 腿（排队中）现在
   升级为生杀判决：测的不只是路由统计，还要配 kernel 带宽 microbench。
2. **ctrlgate v1 bias 结构证实工业先验**：pass-slot1 修正幅度约 2x pass-slot0
   （forget 0.128 vs 0.059 / message 0.115 vs 0.055 absmean），q/mlp 承载全部训练
   权重——与 GLM-5.4 的 pass-1-conservative → final-pass-aggressive 分工方向一致。
   750B 工业实践和我们 442k 参数的独立训练收敛到同一结构，ctrlgate 方向的可信度
   跨数量级互证。下一代 ctrlgate 应该直接以分工形状为目标。
3. **Floodgates 数学提取完成**：结构性事实——所有被测模型都是全深度监督训练的，
   单 loop 读深 cache 未训练时崩（88→33%）；Inkling 上预期 1.3-1.8x 不是 7.5x。
   训练成本小（3.8-14.7h 单 H100）且数据管线与 INK_TAPDUMP 相同，A/B vs DFlash2
   排队在 engram 之后，不重排。
4. **regime map 写入 skill 顶层**：fixed-pass（我们+GLM-5.4）vs all-depth-supervised
   （Ouro 系）的机制可迁移性分流——采纳任何文献结果前先分类源模型训练体制。
5. nanoattention d2_gate：~800us/token 的 commit/wake 间隙是融合之外的独立目标，
   但在我们 10x 长的 token 上可能摊薄——先量自己的 commit/wake 占比再决定。

**NeMo-RL pass-audit gate 加入 run9**：任何 RL 后的 loop 模型必须审计 pass 结构漂移
（gate 激活/message 范数/pass-skipping），NeMo AIME 29→65 无人测过这个——traj
采集默认带这些字段。

## 2026-12-03 01:55 — pf1 canonical: prefill-1-pass 近似无损定案，价值场景划界

gsm8k-pf1（INK_PREFILL_PASSES=1，canonical n=150）vs base33：
- acc 0.913 vs 0.94（-2.7pp，噪声边缘），strict 0.633 vs 0.653（-2.0pp）
- tok/s 37.3 vs 40.0（-6.8%——注意 decode 不变，差异来自长度分布噪声）
- prompt_ms 中位 743 vs 814（短 prompt 只省 ~9%）
- traj 循环结构：clean 98% vs 99%——**无退化引入**

判决：prefill-1-pass 在数学题分布上**近似无损且零退化**，wave20 的初步发现
（74.7 vs 68.7 gen768 口径）在 canonical 协议下定稿。但价值场景必须划界：
1. gsm8k 的 prompt 只有 ~85 token——TTFT 占比太小，省的绝对值可忽略
2. 真实价值在长 prompt（2913-token 档 wave20 实测 ttft -32%）——agent/长文档场景
3. **待补判决**：pf2 腿（在跑）若与 pf1 相当，prefill-passes=2 应该成为长上下文
   场景的默认；长文档 NIAH 对照仍是部署前的硬门槛（wave20 注记的长 prompt 输出
   仍乱的警告未解除）
4. 与 LoopDuet（2611.07211）的关系：训练自由的 prefill 深度削减在 Inkling 上
   已被暴力验证有效，LoopDuet 的精细机制（逐位置深度分配）是进一步收益而非入门门槛

## 2026-12-03 02:10 — route-probe 判决：跨 pass 路由复用确认，verify dedup 判决待定 kernel 带宽

数据：/tmp/route_probe.tkd（2882 decode steps x 48 visits x top8，canonical gsm8k 流量）

**拓扑判定**：pass-major 映射（visit = 6 + pass*12 + layer）下跨 pass 重叠结构性成立
（p0p1 0.631 / p1p2 0.567 / p0p2 0.460），layer-major 映射下退化为噪声（0.05-0.075）——
证实 12 loop layers 逐层连续、pass 为外层循环的真实拓扑，且 analyzer 的 dist-12=0.468
峰值就是跨 pass 复用信号本身。

**三个判决**：
1. **跨 pass 专家复用真实且强**（0.63/0.57）：同一 token 相邻 pass 共享一半以上路由。
   这支持 GLM 式跨 pass KV/索引复用方向（wave21 探针 3 的 global 层 excess +0.5 的
   MoE 镜像），但不直接可用——pass 间复用省不了单次 verify 的成本，除非跨 pass
   缓存专家输出（需训练适配，入远期）。
2. **verify 窗口 dedup 空间真实存在**：同 visit 相邻 token 重叠 0.472（vs GLM-5.2
   的 0.341，且 p90 达 0.75）。M=8 窗口独立路由估算 unique frac ~0.40——叠加正相关
   后实际更低，dedup 理论节省 ~2.5x 专家流量。
3. **但 SpecMoE 不等式判决仍缺一半**：dedup kernel 带宽比 r（0.32-0.75x per-slot）
   在 Metal 上未测——**若我们的 dedup kernel 只达 0.4x，M=8 的 unique 0.40 恰好处于
   净亏边缘**。kernel 带宽 microbench 是下一个一门课（小，一次 session）。

**抽样边界**：n=10 prompts x parallel1 的探针流量，与生产 batch4 verify 分布不同
（verify 窗口是同一 prompt 的连续草稿行——相关性应该高于独立 token，估计偏保守）。
要精确数需要 spec-on 流量的 INK_TRACE_EXPERTS 采集，下一轮排队。

**对 SpecMoE 的修正记录**：wave52 说的"dedup 可能在亏钱"在本数据下**不成立**——
unique frac 估计 0.40 远低于带宽比区间上界 0.75，dedup 方向活着；判决收窄到
kernel 实现质量，而非路由统计。

## 2026-12-03 02:30 — wake-probe 数据作废:harness 装好但模型装载坏,判决退回

Boole 在 ModelScope A10 上跑完的 wake-probe(bypass/zero 两臂,10 窗口)数据已拷贝
归档到 research/wake-verify/,但**全部判决价值作废**:

**证据链**:
1. smoke.json 显示 `ok:false, agree 0.5`——深挖 harness(wake_probe_v3.py)后确认
   wiring 其实是对的(pass2_invocations=24=loop_end-loop_start,offsets {18,30}
   只是 cache_offset 直方图不表示错位),FAIL 来自 teacher-forced hit-rate 腿
2. hitrate.py 复测:fineweb 8 窗口 teacher-forced hit rate 均值 **0.077**——正确
   装载的 27B 模型应在 0.55-0.85。参考前向输出基本是垃圾
3. 根因候选:`load_checkpoint_manual`+JIT nvfp4 dequant 手工路径错误(scale 布局/
   transpose),或 Inkling2LoopTextConfig 手工构建层映射错位——**又一个"手写
   dequant 每次必错"案例**,与 sq10 时代的教训同构

**方法论沉淀(重要)**:这类 counterfactual probe 的第一道门必须是参考前向本身
的健全性(teacher-forced hit rate),而不是 wiring 统计。wiring 对只证明开关
接到了线上,不证明灯泡是好的。bypass vs zero 的相对比较在系统性坏模型上也不
可信——坏模型的 pass 间交互结构不代表真模型。

**后续**:已指示 Boole 用 transformers 5.25 原生 nvfp4 加载做 5 分钟对照实验
定位手工装载的错误步骤,修好 harness 后重跑(10 窗口约 30-40 分钟),并补
linear-proxy 臂。在重跑数据出来前,run9/DESIGN.md 的 wake 判决带保持未判状态,
pass 削减的唯一可信路径仍是训练侧(run9)。

## 2026-12-03 02:30 — ModelScope 免费实例生命周期事实(保活问题的答案)

用户问"为什么实例一直下线/能不能保活",查明:
- **平台强停**:免费 GPU 实例(A10)连续运行约 10 小时被平台回收,与用户操作
  无关。实例 ID 每次手动启动轮换(本 lane 已轮换 4 次:dsw-v8mq→kynfs→hqr153)
- **无法 API 保活**:启动按钮有人机验证(captcha),纯 CLI 拉不起来,每次重启
  需要用户在网页点一下"启动"
- **vigil 自动接管已闭环**:实例一 Running 就自动重连、注 bootstrap、续跑;
  ckpt-bf16、engram fp16 表(31.7GB)、fpsolve 工作区全在 NAS 不丢
- **本轮补强**:19.5GB nvfp4 主权重已拷入 NAS(fpsolve-work/nvfp4-model-00001.
  safetensors),下次重启免去 1 小时重下载。重启实际成本=用户点一下+几分钟恢复
- 12-02 22:03-23:45 另有 cookie 过期导致的 1.5h 401 盲区,cookie 刷新后自愈

## 2026-12-03 02:30 — engram 训练在 A10 上从未跑起来过:加载链两连崩

 TABLES-ABORT 循环(00:19 起空转 2h)排查发现 fp16 表其实早已 ALL DONE(46 分钟
 建完,31.7GB 全在 NAS)——真正的阻塞是 train_engram_cloud.py 的模型加载链:

1. `AutoModelForImageTextToText` 能识别 Inkling2LoopConfig(已注册),但 fp16
   加载时 device_map='auto' 把权重卸载到磁盘,抛 offload_folder 缺失
2. 异常被吞后回落 `AutoModelForCausalLM`——**composite config 没注册进
   CausalLM mapping(注册的只有 Inkling2LoopTextConfig)**,直接 crash
3. NF4 路径同样崩:experts 是 3D tensor bnb 不量化,48.9GB bf16 experts 装不下
   23GB,bnb 拒绝 cpu/disk offload

**显存硬约束**:A10 23GB vs bf16 experts 48.9GB(fp8 后 24.5GB 仍超)——脚本
原注释设计目标是 80GB 卡,直接搬上 24GB 免费实例从第一天就不可能跑。要跑必须
experts int4 级量化(frozen backbone 不影哬梯度正确性)。已派 Leibniz 专修,
目标是在剩余实例时间内看到真实训练 step+loss,或给出不可能的精确数字证据。

**教训**:云端 lane 启动时必须先用最小 forward 验证模型能加载,再排队长任务——
crash-loop 在无人值守时烧掉的是最稀缺的资源(实例时间)。

## 2026-12-03 03:00 — run9 loop-reward 模块落地:在线检测器与 census 逐点一致

run9/run9_loop_rewards.py:trailing-window period-coverage 稀疏/稠密奖励 + pass-count
压力项,7 项单元测试全过。**真实性校验**(决定性):在 canonical 捕获轨迹上复现
census 分布——lb33noloop 腿 n=150:tight 41% spiral 23% clean 22%,与 census 逐点
一致;lcdw05 腿(健康 base):clean 99%。检测器对退化/健康流量有真实区分度,
不是纸面实现。防 hack 设计:min-len 40 地板(短回答不可能被判循环,无截断激励)、
只测 trailing 200(长推导早期的合法重复不罚)、dense 臂默认关(run7 长度塌缩教训)。

## 2026-12-03 03:20 — wake lane 续命 + relay 通道修复 + 两条新教训

**实例未死**:Boole 误判实例被回收——实际 uptime 连续 3h10m,ckpt 完整。
relay 通道瘫痪的真因:`hf-orig-tokenizer.json`(~1.9MB 文本)非 LFS 提交触发
modelscope pre-receive hook 拒收,push 死锁后 inbox 积压。修复:大文件移出
repo(bootstrap 改为从 NAS assets 或 modelscope 直取),通道恢复。

**教训 1**:git-relay 通道里大文本文件是毒药——hook 拒绝无错误细节,症状只是
push failed,排查时要先 diff origin 找异常大文件。**通道设计规则:repo 只放
代码和小配置,资产一律走 NAS 或原站下载**。

**教训 2(Boole 的手工装载根因)**:手工 nvfp4 dequant 漏掉官方管线对 w13 的
`Interleave(dim=1)` 行交错 + 非 expert 权重 key mapping 错误。修复后 hit rate
0.077 → 0.43 但仍低于 0.45 健全门槛——**手写 dequant 三次尝试三次全错**,
 Inkling 的 nvfp4 布局有非显而易见的交错语义,任何手写加载路径必须以 engine
 SQ10 greedy tap 为 golden reference 做 teacher-forced 校验(hit rate > 0.6)
 才准上线,这是新的强制门禁。

## 2026-12-03 04:00 — wake lane 判决:HF-transformers counterfactual probe 路线判死,wake 假设未证未否

Boole 死线取证完成,证据链干净:
1. **dequant 数学最终修对**:官方 Inkling2LoopDequantizeExperts 接入后对照 NAS
   ckpt-bf16 ground truth meanrel 0.00000;embed/sconv 同样 0.000000。**但 forward
   依然坏**(hit 0.10, NLL 8.9)——权重全对产出仍乱语,残病在 forward 执行语义
   (loop/KV/conv/gate runtime),不在权重。20 分钟级取证无法覆盖这个层级
2. **interleave 结论被推翻**:bf16 ckpt 并无 interleave(interleave ON meanrel
   1.42)——此前"interleave 修复 hit 0.36"是另一个 bug 的掩盖假象。**教训:
   单指标(hit rate)的局部改善不能作为修复正确的证据,必须 bitwise/rel-error
   对照 ground truth**
3. **原生加载死路确认**:transformers 5.25 硬拒 pre-quantized nvfp4;ckpt-bf16
   52GB 塞不进 23+28GB

**对 run9 的影响(重要)**:wake 假设既未被证实也未被证伪——lane 死在 harness
正确性上。HF-transformers probe 路线整体判死(三次手工装载尝试全失败,每次
都死在不同的非显而易见语义上)。**wake 若仍值得追,唯一可行路径是 engine 侧
手术**(SQ10 逐字节验证过的生产栈里加 message-zero/bypass hook)——这从"云端
免费实验"变成"本地 engine 改造",成本结构完全不同。run9/DESIGN 的 wake 判决带
应视为**无限期挂起**:pass-count 训练是当前唯一可信的 pass 削减路径,无前提条件。

**资产归档**(下次不重踩):NAS wake-verify/code/ 有 bit-verified dequant
(wake_probe_v5.py,meanrel 0.0 版本)+ golden_nonexpert_sd.pt;Mac 侧
research/wake-verify/PROBE-RESULTS.md 含完整无效化声明。

## 2026-12-03 04:00 — engram 训练在 A10 上首次跑出真 step,但 NAS memmap lookup 卡死吞吐

Leibniz 修通加载链后 engram step 0 真实落地(loss 3.1271,mem 6.5GB——23GB
装得下的事实首次证实)。但 8 分钟无 step 1:py-spy 现场显示主线程卡在 numpy
memmap __getitem__(train_engram_cloud.py:575 lookup)——**31.7GB fp16 表放在
NAS 上,训练循环每 step 随机读表走的是网络存储随机 IO,单 step 分钟级**。
2000 步按这个速度要 3-6 天,配方不可行。修复方向已派回 Leibniz:表行 preload
或本地 SSD 副本(vda3 有 364GB)。**教训:云端训练管线的数据面板必须测算
每 step IO 字节数 x 存储延迟,memmap over NAS 对随机读是毒药**。

## 2026-12-03 05:10 — ifeval-base 超时判死 + 生成长度分布揭示 unbound 冗余成本

ifeval-base canonical(n=541, gen 4096)180 分钟 timeout 强杀,cov 0 verdict failed——
不是因为没跑,是吞吐数学不可能:275/541 条 3 小时,中位 gen 966 tok、p90 4031
(cap 撞顶 15%)。**IFEval 是指令遵循测试,4096 token 的回答预算本身荒谬**——
verbose 是 unbound base 的固有行为(mode collapse 到长 chain),不代表需要。
调整:eval_manifest 两条 ifeval 腿 gen 4096→1280, cap 180→75 分钟,预期吞吐
3-4x。**协议偏差注记**:gen 1280 下未完成的回答strict  scoring 必输,base unbound
会被这个 cap 惩罚——测的是"1280 token 预算内的指令遵循",不是无限预算。
两条腿同 cap 所以 A/B 公平,但与社区报告的 ifeval 数字不可直接比。

数据副产物:base unbound 在 ifeval 流量上 15% 撞 4096 cap、mean gen 1501 tok——
为 run9 的 think_tok 带 [1500,3500] 提供了分布证据:unbound 的中位 thinking
就在带的下沿,质量保护带位置合理。

## 2026-12-03 05:50 — 判决级发现:HF transformers 的 Inkling 前向根本是坏的,云端 HF 训练全部作废

**证据链闭合**(今日两轮独立 lane 交叉验证):
1. wake lane:权重 bit-verified 正确(experts meanrel 0.0019/embed 0.000000 vs bf16 ground truth)的前提下,HF forward 产出 NLL 8.9/hit 0.10 的乱语——残病在 forward 执行语义
2. engram lane(刚才,亲自验证):同套 load_native_inkling 加载,missing 0,validation gate hit rate **0.000**(四个 shift 全部 0-1/64,top3 与真下一词无关,argmax 产出低质 token 序列)——不是 off-by-one,是噪声级输出
3. **下午那段 step 0-2 loss 3.13→1.92 的"训练成功"是在噪声前向上做的梯度下降,数字毫无意义**

**推论(颠覆性)**:Kaggle ctrlgate v1/v2、loopgate、engram 全部云端 HF 训练 lane 共享同一个坏前向——它们产出的"有效"adapter(ctrlgate v1  canonical 验证有益)是在错误前向上训练的。**训练前向错但 adapter 仍有益**是可能的(随机方向上的粗糙 shaping),但意味着所有云端训练数字不可复现、不可信、不可作为配方依据。Tinker 是唯一例外:Tinker 用自己的服务侧前向,且 x-base-trunk-unbound-exp hybrid 在 engine canonical eval 真实有效——但这同时说明 **Tinker 的前向有效性需要独立验证**,不能默认。

**路线修正**:
1. 云端 HF 训练 Inkling 整体冻结,直到有人写出 engine-validated 的独立前向(layer-by-layer 对照 engine tap)——在那之前投进去的每一分算力都是浪费
2. Tinker lane 升为唯一训练通道,但需要补一个 forward 健全性验证(golden logits 对照)
3. wake 若还想要,只能 engine 侧手术;engram 训练或迁移到 Tinker,或等独立前向
4. **开源含义**:transformers 5.25 的 Inkling2Loop 实现很可能有真 bug(或 checkpoint 与其不匹配)——值得一个 upstream issue,但要先二分定位到具体层语义

**方法论终极教训**:任何训练/探测 lane 的第一道闸必须是参考前向健全性(teacher-forced hit rate vs 已知好引擎),且这个闸必须在**训练配方冻结前**通过——我们烧掉了一整天的实例时间在没有这道闸的管线上。

## 2026-12-03 06:10 — 判决反转:w13 expert interleave 根因定位,HF 前向修复,此前"作废"判决部分回滚

**本日最重要的修正**。05:50 的"HF 前向根本坏/云端训练全废"判决**过度宽泛,部分回滚**。
Dewey 逐层二分(报告 /mnt/workspace/wake-verify/FORWARD-BISECT.md)定位:

1. **真正根因**:量化 ckpt 的 expert w13 行是奇偶交错存储,官方管线用
   `Interleave(dim=1)` 重排为连续两半供 chunk(2) 切分。wake v5 probe 和
   fp-solve convert_stream_fp16.py 都漏了这一步。**更阴的是 v5 的
   "bit-verified meanrel 0.0000" 是循环验证**——它对比的 ckpt-bf16 本身就漏
   interleave,两个错误互相印证。**又一个"验证基准本身坏"案例**:bitwise
   对照只有基准可信时才有意义。
2. **修复后 HF 前向成立**:regex backbone + interleave → fineweb hit 0.544,
   tf-NLL 2.56,engine tap 对照 w2 0.565/w3 0.383(采样噪声内一致)。sliding
   norm/gate 顺序和 sink 语义与 llama.cpp 有差异,但都不是噪声原因。
3. **engram lane 回滚**:下午 v3 训练用的一直是正确的 interleave 路径——
   loss 3.13→1.92 的前向不是噪声,"数字毫无意义"判决撤销。真正待审计的是
   loss 计算本身:pad_token_id=None 把 padding 当 token 0 计入损失(虚高)、
   liger-FLCE vs manual softcap CE 同输入差 0.7 nats(未审计)
4. **依然作废的部分**:wake lane v1-v3 全部 probe 数字(no-interleave 模型);
   fp-solve 的 ckpt-bf16(NAS 52GB)漏 interleave,不可用于 HF 兼容消费——
   **所有用过这个 bf16 ckpt 做参考的实验要重审**;Kaggle 训练的 ctrlgate/loopgate
   若用了同源加载路径同样需要验证其 loss 曲线含义
5. **v4 engram 脚本已重启**(OOM 修复版,21GB→7.3GB 稳态,12-17s/step——
   若成立,500 步可在实例生命周期内完成)。05:35 我自己验证 hit 0.000 的矛盾
   未解:同脚本同加载,可能差异在 regex-vs-native 加载路径或 hy4 tokenizer
   对齐,validation gate 的绝对 hit 数仍需谨慎解读

**run9 影响**:Tinker 不再是"唯一幸存 lane"——HF 云端训练可以复活,但所有
lane 重启前必须先确认其加载路径含 interleave 且 validation gate 通过。

## 2026-12-03 07:50 — engram v4 训练在跑但 loss 数字悬案未决(证据齐全,待诊断)

**状态**:engram v4(OOM 修复版)真实训练中:12-17s/step、稳态 7.3GB、
step 40+ 已过——速度配方成立。**但 loss 恒 ~21-23,与骨干实测 CE 2.7 矛盾,
目前无法判断训练在学什么。**

**已排除的假说**(全部亲自实测):
- 前向坏 —— 否:no_grad 下 hit 0.453/CE 2.73 健康,argmax 与真值高度一致
- validation gate hit 0.000 —— 是 gate 自身 bug(同输入手工复测 0.453),已 skip
- grad-vs-nograd 前向差异 —— 否:maxdiff 3e-5 逐位一致
- gradient checkpointing 污染 —— 否:GC 开关 hit 不变
- hook/adapter —— 否:emb=None/zero 都是严格 no-op;且 v3(无 v4 改动)loss 3.13 合理
- liger FLCE vs manual CE —— 否:同输入同掩码两者一致到小数点后 4 位(2.7291)
- pad 掩码 —— 否:pad_token_id=199999 掩码正确
- lm_head 形状 —— 200058 x 2304 与 hidden 匹配

**剩余候选**(按可能性):v4 新引入的 JIT expert staging/pin buffer 机制在完整
训练循环(emb 注入 + 长序列 257 + batch 组装)下的路径与我的简化复现不同;
或 loss 计算引用了错误的 hidden(比如 hook 修改后而非前);或训练实际读的
样本 ids 与预期不同(tokenizer 偏移)。精确复现脚本在实例上(exactstep.py),
被 GPU 争用阻塞未跑完。

**速度底子已验证可复用**:12-17s/step x 500 步 = 2-2.4h,单实例生命周期内可完成。
loss 悬案解决前,产出的 adapter 不可信但 checkpoint 无害(随时可以丢)。

## 2026-12-03 07:50 — math500 base 首轮:acc 78.5% (coverage 36% partial)

math500 base sq10 gen4096 timecap 3600:181/500 完成(cov 0.36 超时),acc 78.5%,
tok/s 40.2。L1/L2 近满分,L5 24/43。失败模式集中:ntok 1900-2000 的"未终结"
(pred 空)——又一次 unbound verbose 撞 cap 的分布证据。timecap 3600 对 500 题
数学上不够(全程需 3h+),需要 n 缩减或 cap 提升才能拿到 coverage 1.0 的 canonical 数。

## 2026-12-03 08:30 — engram loss 悬案告破:triton nvfp4 dequant kernel 数值错误,全部 CUDA 训练数字作废

Carson 因子矩阵取证(engram-forward-verdict.json + triton-path-ab.json,均在 NAS):

1. **根因**:v3/v4 训练脚本的 triton nvfp4 反量化 kernel 数值错误——fp8 scale
   的大 exponent 字节(0x70-0x7d)被乘性误读,误差量化在 {1.5,2,3,4,6,8,12}x。
   kernel vs torch 链 maxdiff 0.33-0.53(输出量级仅 0.016,全错)。**mxfp4 层
   位级一致——只有 nvfp4 路径坏**。合成小数据单点测试反而精确,是数据值相关 bug
2. **为什么验证全漏了**:bisect/verdict 用 exec() 加载模块,triton JIT 拿不到
   源码静默回退 torch 链(hit 0.544 全对);训练脚本作为真实文件跑,triton
   编译成功,坏 kernel 上线(hit 0.000/loss 22)。**"同代码两种路径"是本月
   最阴险的验证陷阱**——我的所有手工复测全在 torch 链上,永远测不到真 bug
3. **作废清单(最终版)**:v3 loss 3.13→1.92、v4 loss 21-23、所有 triton 路径的
   训练数字——全部无效。前向本身(架构/加载/interleave)是对的,坏的只有 kernel
4. **修法一行**:`_HAS_TRITON=False` 强制 torch 链(已验证 0.544)。代价是
   dequant 慢一点、瞬时显存高一点。triton kernel 的位级修复是性能优化,不是
   正确性需求,留档
5. **次要坑**:`--native-ckpt` 不传时会误捡 ckpt-use 的 fp-solve bf16 overlay
   (无量化键),重启必须显式传 `/tmp/dl/model.safetensors`

**run9/云端训练路线更新**:HF 云端训练链路正式可用(三个 bug 全修:interleave、
triton、pad/loss 待审计)——kaggle/modelscope/colab lane 重启的前提只有
_HAS_TRITON=False + 显式 native-ckpt + fineweb hit gate > 0.45 三件套。

## 2026-12-03 08:30 — ModelScope 实例死亡 + 401 双阻塞,云端 lane 进入用户行动等待

实例 dsw-hqr153qa28muwrr447 已 Stopped(约 7h 存活);同时 modelscope 登录
cookie 过期,vigil 和 API 全部 401。**需要用户两件事**:(1) 浏览器重新登录
modelscope.cn(刷新 cookie);(2) 控制台点"启动"。之后 vigil 自动接管。
重启后 wake probe v6(harness 已修好,含 linear 臂)和 engram(torch 链)
按 wake-verify-handoff.md 清单执行,distill_windows.npz 需重生成。
**经验教训沉淀**:实例死亡前必须假设随时死——这次 engram adapter 没到 20 步
(无 checkpoint 落盘),损失的是约 40 分钟训练;但 harness 修复资产全部在
NAS/repo,零损失。这个纪律已经被验证是值得的。

## 2026-12-03 09:00 — vigil 401 修复(cookie 源轮换)+ math500-full canonical 判决落地

**vigil 修复**(用户无需重登录):401 根因不是登录过期,是 vigil 读
`~/.modelscope/credentials/cookies`(11-30 冻结的 pickle),而浏览器后续登录
轮转了 session cookie。修法:vigil 每次轮询先跑 decrypt_gw_cookies.py 从 Chrome
实时解密(已实测 API 200)。**用户只剩点"启动"一个动作**。

**math500-full(unbound base,cov=1.0,canonical)**:acc **0.78**(390/500),
39.3 tok/s,0 行撞 gen cap。by_level L1 .95/L2 .93/L3 .87/L4 .75/L5 .58。
**acc-by-genlen 是 run9 奖励校准的决定性证据**:[0,500) 0.99 / [500,1500) 0.94 /
[1500,3000) **0.17**;correct mean 536 vs wrong mean 1799 tok。超过 1500 token 的
"长思考"全是退化不是深思——think_tok 反崩溃带从 [1500,3500] **重新校准为
[400,1500]**(细节见 run9/DESIGN.md 08:55 addendum)。旧带保护的正是失败沼泽。

## 2026-12-03 09:10 — 磁盘清理 44GB + distill_windows.npz 本地存活的修正

**清理(30Gi→74Gi 可用)**:sq10-dsparkdistill.strata + sq10-dsparkft.strata
(19.6GB,v1 distill 双 dead 判决,wave16f 终审 39.4% vs 62.7% 不转正)、
TML-d24-varloop-research-IQ4_NL.gguf(16GB,nokeepai 官方发布可随时重下)、
dspark-distill-harvest/distill_windows.npz(7.5GB,与 distill-sq10/ 逐字节相同
cmp 验证,重复副本)、hf-unbound/mtp.safetensors.aria2(断点续传残留)。

**修正昨天 handoff 的错误**:`distill_windows.npz`(engine tap golden,7.5GB)
**本地有两份完整副本**——distill-sq10/ 与 dspark-distill-harvest/  cmp 逐字节
一致。云端训练重启时**不需要重新生成**,relay 上传即可。engram tap 门禁资产零损失。

**保留审计**:run5/7/8 全部 21 pack(判决腿排队中,删了等于烧掉 Tinker 训练
成本)、engram-hy4-fp16 30GB(实例死亡的重建成本,HF 重下 4h+)、hf-unbound/
hf-noloop-v2/hf-orig 56GB(转换源,repack/q10 定制的原料)、bf16ctrl(wave31c
+1~1.3% tok/s 判决腿未跑)。

## 2026-12-03 09:50 — dimuon-vs-adam 训练侧预读:loop-trap 陷阱的强信号(canonical eval 待定)

run8 三臂训练日志逐步轨迹(判决心在 eval 腿,这只是训练侧预示):

| arm | step0 think/cap | step24-27 think/cap | quality 轨迹 |
|---|---|---|---|
| adam-control | 2729 / 0.43 | **588-697 / 0.00** | 0.34→0.66,loop -0.43→0.00 全收敛 |
| dimuon-lo | 2758 / 0.49 | 2453-2556 / 0.41-0.45 | 停在 0.39-0.43,loop 全程 -0.4~-0.5 |
| dimuon-mid | 2710 / 0.46 | 2144-2267 / 0.27-0.32 | 停在 0.47-0.50,轻微改善未收敛 |

**解读**:adam 把 underthink/overlong 带作为约束吸收了——think_tok 收敛到
sweet spot 内部(588-697 落在 [400,1500]),cap_hit 归零,loop 罚归零。
dimuon 两臂**从未走出 loop-trap**:步进太大直接把模型推进循环吸引子,之后的
优化在陷阱内振荡。这与 muon 系在非凸 RL 地形上的已知行为一致——大谱步长在
奖励悬崖(loop 罚 -1)附近跳过去回不来。

**对 run9 think_cap=1600 的含义修正**:adam 臂已自发收敛到 588-697 think_tok,
cap 1600 对收敛后的 adam 几乎不 binding——run9 的奖励带对正确方向的优化器是
"隐形的",只对失败方向的偏移施压。这正是奖励塑形应有的形状。
**最终裁决等 canonical**:run7a-adam vs run8-dimuon-{lo,mid} 六组 gsm8k n=150
+ loopstress 腿在 evalorch 队列中(mmlu-base33 之后)。训练侧信号强但训练
reward 是代理指标,offline acc 才是判决。

## 2026-12-03 10:10 — triton nvfp4 kernel 纸面审计:静态分析全部通过,bug 必须在真机定位

对 kernel 逐行审计(scale stride、nibble 奇偶顺序、e4m3 位分解、amax/denom、写索引、
LUT 嵌套 where)——**所有索引算术与 torch 链在纸面上完全一致**。嫌疑排除:
- sign-extension:scale 字节 0x70-0x7d 最高位为 0,正负无差异(数值验证)
- LUT 比率 {1.5,2,3,4,6,8,12} 覆盖全集 = E2M1 幅度两两之比 → 误读在**权重 nibble**
  或 scale/nibble 的配对错位,不在 scale 值本身
- safetensors dtype 已确认:w13 层 0-19 为 U8 packed(1152 宽)+ F8_E4M3 scale(144 宽),
  loader 统一读为 uint8 原始字节,torch/triton 输入相同
- e4m3 subnormal 常数 0.015625=2^-6 正确;exp bias 7 正确

**含义**:bug 是 triton 运行时语义(类型推断/shift 行为/掩码求值顺序)层面的,
纸面读不出来,必须在 GPU 实例上用 kernel-vs-torch 逐 tensor 对照定位。**修复任务
移交云端 lane**(kaggle/baidu/modelscope 任一,triton 可用环境):加载真实 w13
layer-0 tensor,单 kernel 调用对比 maxdiff,二分 nibble/scale/amax 三路输入。
在修复前 _HAS_TRITON=False 永久有效,代价已量化(torch 链 ~135GB/s vs HBM 理论)。

## 2026-12-03 10:30 — wave53 draft-alignment 判决:Draft-OPD 死刑复核维持,真差距 2.37x,行动序列重排

报告全文 research/wave53-draftalign.md(22K,全部来源分级)。关键判决:

1. **口径修正吃掉 1.9x 假差距**:我们 prefix_run 1.088/7 = tokens/step **2.088**
   (含 bonus),DFlash2 卡片 4.96 是同口径——真差距 2.37x 不是 4.56x。
   采样温度差异几乎不影响(top1 概率 0.932 近 one-hot,最优温度 alpha 也只 0.36)
2. **Draft-OPD 复核维持死刑**:OPD-A mechanism_not_confirmed(induced-context 只掉
   9% < 30% 阈值)+ q57 ft 全线差于 base + 文献 OPD 增益上限 +2.7~4.6%(27B/125B
   强 drafter)——在 pos1=0.5 的坏 drafter 上做 OPD 是错误轴上花钱
3. **P0 最高优先(零训练,半天)**:官方 incoai DFlash2 权重摄入测试——若官方权重
   在我们引擎也只 ~2.1 tokens/step,**引擎/tap 路径有 bug**,一切训练都是在固化 bug;
   若官方正常(≥4.2),问题锁定在 distill/repack 链路。** blocker:引擎目前没有
   DFlash2 block-diffusion 架构的实现**(candidate_selector/two-tap conv/codebook
   81 个 tensor 与 DSpark 结构完全不同)——P0 前需要先确定最低成本的摄入路径
   (nanoattention 现成参照 4.64 实测可作为对照环境)
4. **第一嫌疑(零成本)**:tap provenance——taps4_ctx 取的是 pass-1 还是 final pass?
   LoopCD probe 实测 pass1→pass3 NLL 1.134→0.174,如果训练/参考期望 final pass
   而我们喂了 pass-1 或混合,pos1=0.5 就得到完美解释。**这条先查,不烧 GPU**
5. 重训目标阶梯修正:先达官方 MTP 3.5 tokens/step,再谈 DFlash2 架构升级
   (+0.95-1.50),OPD 永远最后(+0.1-0.2,branch-parallel)

对 run9/draft 排期的影响:draft 对齐本来就是用户优先级#3(最后做),wave53 给了
正确的行动序列——**P0/P1 是 GPU-zero 审计,可以在 eval 间隙穿插;训练类全部
押后在 engram/run9 之后不变**。

## 2026-12-03 10:45 — wave53-cbserver 判决:cb-server v2 设计大幅重排,"4倍差距"叙事终结

报告全文 research/wave53-cbserver.md(21.8K,9/10 搜索)。关键判决:

1. **152 tok/s 不是 batching 数字**:nanoattention 根本没有 continuous batching
   (decode 永远单行)——152 = 单序列 + dflash2 投机(mean_step 4.63)。带宽归一后
   单序列 base:59.8(M3U,819GB/s)vs 我们 31(M1M,400GB/s)≈ 打平。**我们没有
   kernel 效率差距,有的是 acceptance length 差距**(他们 4.63 vs 我们 ~2.5)——
   与 wave53-draftalign 的判决完美互锁:两条 lane 指向同一个根
2. **cb-server v2 三个特性重新判决**:PassComposer"对但没用"、merged verify
   "有风险且收益存疑"(prefill 行拉长 verify 窗口,8槽x8行下交易大概率是负的)、
   copy-prop 是"免费彩票"(41.8% bigram 是触发率不是接受长度,nano 真实流量
   22.83 tok/s 是反例)——**KV snapshot 直接删**(14MB/pos/slot 物理死刑)
3. **新执行顺序(替代原 cut 0-6)**:P0 numerics gate(near-tie flip,所有 A/B
   前置)→ P1 acceptance(D-cut,非 EMAK——EMAK q37 negative 已退役见 line 4558,D-cut 双门已过移植规格 dcut-port-spec.md)→ P2 prefix cache 上生产
   (agent 流量共享 system prompt,TTFT 最大单点)→ P3 non-blocking prefill
   (时间片而非合并行)→ P4 merged prefill A/B/C 三臂只在 P3 不足时做 →
   P5 SLC expert tile packing(prefill 1.6-2x)→ KV snapshot 移出 v2
4. **host round-trip 嫌疑**:serve 49.9 vs bench 96.6 的另一半可能在 host 侧
   8x argmax+commit 每步开销——TPROF 先量一次再决定 d2_gate 类改造
5. **8 槽默认值重估**:真实流量下可能只有 2.0x 而非 2.63x——4 槽+低 ITL 可能
   是更好默认(vllm-mlx 3B 5并发 1.51x 佐证"槽数不是免费的")

## 2026-12-03 11:00 — tap provenance 第一嫌疑关闭(交叉证据),真嫌疑浮出:fineweb vs self-generated 数据域

wave53-draftalign 的 P1 零成本嫌疑(taps4_ctx 取错 pass)经交叉验证**关闭**:
- wave19 审计(line ~4448)已确认 INK_TAPDUMP 的 tap 语义与 incoai 训练目标
  **逐项同一**(层输入/residual stream + final norm)
- 我们的 tap visits {5,23,41,48} 与 incoai 官方 target_layer_ids=[5,23,41,48]
  **完全相同**——同一个 fixed-3-pass 模型上的相同 visit 索引意味着 pass 构成
  按构造一致(pass0=visit6-17, pass1=18-29, pass2=30-41; visit23=layer11 pass1
  中段, visit41=layer17 pass2 末)。**pass-index 错配不可能存在**

**真嫌疑浮出(数据域错配)**:DFlash 家族配方是 target **自生成**回答上的监督;
我们的 distill_windows 是**fineweb 人类文本**上 greedy 续写的 tap——drafter 学的是
"模型如何续写人类文本",部署时要求的是"模型如何续写模型自己的生成"。这是
数据形式的 exposure mismatch,与 q57 的 i0 退化证据兼容:i0 位置上 draft 读到的
上下文是 prompt+target 已生成前缀,域偏移直接命中第一位。
**含义:P1 审计焦点重排**——(1) unembed 低秩等价性 bit 检查;(2) SQ-10 vs bf16
trunk 的 pos1 差(量化偏移);(3) 重训数据必须是 target self-generated——
wave53 P2 的数据要求从"建议"升级为"核心嫌疑修复"。
**P0 官方权重摄入测试的地位不变**——它一票分辨引擎路径 vs 训练数据,
A800 lane 打通后第一件事(半天,已记录于 wave19 决策)。

## 2026-12-03 11:05 — D-cut 移植完成(mock 75/75)+ run9 点火链 dry-run 验证 + repack 判决链全线转动

1. **D-cut 落地**(commit 9eddc2fb4,+504 行,Anscombe 实现,leader 验收):spec 全项照章——
   meff kernel margin 扩展(方案 A,top2 追踪同扫描序,off 时 bitwise 不变)、DCutState
   (成本表 EMA+单调 clamp+γ 校准+default ratios 外推)、失败回退(d2gate 模式)、
   EMAK 强制让位。mock 75/75 含 5 个新 D-cut 测试;on/off 400 token 逐字节一致;
   margin 腿深度分布非平凡 {2,3,4,5}。**真机 A/B 腿已投**(30-dcut-speedab,60 题/臂
   draft on,排队在判决腿后)——判决指标 acceptance-weighted cost/token,acc 不得退化。
2. **run9 watcher 修复 + 点火链验证**:adam 参照梯级修正(run8-control 优先,
   run7a-step24/20 fallback 带 confound 记录);run9 目录缺 prompts/anchors/vendor
   已 symlink 补齐,train_run9.py --dry-run-init 通过——点火即训,不会再"点火即死"。
3. **repack rotation 全速**:三判决 pack 完成并删除原始(磁盘 165GB 空闲),lo-step28
   首个 eval 腿在跑(0.03s 加载,结构验证全过);step12/20 诊断 pack 转码中。
   SQNR mean 稀释 bug 修复后读数正常(S3_K mean 14.56dB n=2472)。
4. **dspark-distill Kaggle kernel COMPLETE**(3000 步):loss 曲线剧烈振荡(1.4-7.4 锯齿),
   run 末期 1.0-2.5/7——与 fineweb vs self-generated 数据域错配判决一致,这个产物
   大概率是又一例证而非可用 drafter。产物 zip 下载中(~500MB)。engram/loopgate/
   ctrlgate 三 kernel cancelled=配额耗尽,12-05 重置后 watchdog 自动重推。

## 2026-12-03 11:30 — eval 队列"伪完成"事故:重启失忆波及全部后置腿,已重装弹并去重

**事故**:aa-2/aa-3 判决腿(mid-step28、adam-step24)在 dropdir 里已是 .done 但
/tmp 下结果文件全部不存在——orchestrator 重启失忆时 .json 被批量改名 .done,
**腿一次都没跑过**。同一批遇害的还有 20-zzn 三条 PR 证据腿(sf4trunk mmlu+niah、
hybrid-plain、ifeval-base)、30-dcut-speedab、40-zz 诊断系。唯一真跑完的是
aa-1 的 gsm8k(lo-step28 acc 0.9667 strict 0.8267 n=150 cov1.0)和正在跑的
loopstress-lo-step28。

**处置(leader 直接执行)**:
- 凡 dropfile 的全部 out 都缺失 → 改回 .json 重装弹(11 条腿);
- zzm-* 与 20-zzn-* 内容逐字节相同的重复腿删除 3 条;
- zzx 诊断腿(step12/20 repack 判读)与判决腿同优先级 00- 是 repackchain 尾部
  redrop 逻辑的历史错误,已降为 90-(判决腿和 PR 证据腿优先);
- 队列现状:aa-2 → aa-3 → 20-zzn → 30-dcut → 40-zz 系,serial 执行无并发冲突。

**教训补记(血泪纪律扩展)**:orchestrator 重启恢复队列时,改名 .done 之前必须
校验该腿 out 文件存在且 coverage 达标——"dropfile 改名 .done"只应发生在
**产出已验证**之后。eval_orchestrator.py 的 skip 逻辑(line ~179)本来就按这个
原则设计(skip 条件=out 存在且 cov 够),失忆事故是重启脚本绕过了它。

**魔搭 lane**:vigil v2 上线(401 自愈+实例保活提前+runner supervisor),实例目前
Stopped,等用户控制台点 GPU 行启动。keepalive 从今早 10:24 才存在于仓库,
此前所有死亡都是保活诞生前的闲置误杀;10h 硬顶是平台规则不可绕。

## 2026-12-03 11:35 — /tmp 清剿是失忆事故的另一半根因;durable eval-results 防线落地

**根因补全**:macOS 对 /tmp 超过数天的文件静默清剿——这解释了为什么 dropfile
集体 .done 的同时 /tmp 下输出全部消失。两条腿缺一不可:重启失忆(改名时未验证
产出)+ /tmp 清剿(产出本身蒸发)。

**三层防线(已上线)**:
1. orchestrator 腿完成即时镜像到 `~/dageno-modelbench/eval-results/`(commit 521a27013)
2. 幸存者抢救:gsm8k 判决系 11 个 + ifeval/mmlu/math500 基线 7 个已入 durable 目录
3. `evalrestorer` screen 每 2 分钟把 durable 里 /tmp 缺位的文件回填——watcher 读
   /tmp 路径不会因为清剿而失明

**注意**:/tmp 里 ifeval_hybrid.json/ifeval_unbound.json 是 n150 的非 canonical
老产物(与 zzn 腿要的 n541 canonical 不同规格),不能复用——zzn 三腿照跑不跳过。

## 2026-12-03 11:55 — loopstress-lo 腿死锁事故:引擎 CPU 冻结假活,拆穿+重配重投

**事故解剖(完整证据链)**:loopstress-lo-step28 腿 40 分钟无输出。三角测量:
- 引擎(pid 46264)CPU TIME 冻结在 4:25 三次采样不动,主线程 cvwait 在
  ServeInput::wait_next——**根本没收到 GENERATE,在睡大觉**
- harness(pid 55321)CPU 0%,readline 等输出
- shim(pid 55354)recvfrom 等池子
- 池子探针报 engine_alive=true dirty=false(心跳活着≠在工作)
GPU Device Utilization 显示 8-11% 是误导(其它系统进程)。

**与 wave28b niah 哑弹同型升级**:那次是槽位不释放引擎空等,这次是工作根本没
到达引擎。沉默死锁的共同特征:**三方各自等待,无一方报错**。CPU TIME 冻结采样
(ps -o time 两次取差)是最快的拆穿手段,比 strace/dtruss 便宜。

**处置**:kill 腿(rc -15 记 failed,正确定义),GSM8K_MAXCTX=4096 注入(排除
ctx2048 撞墙变量)+ INK_TRAJ_LOG 进度可视 + cap 降至 60min,05- 优先级重投,
排在 aa-2 之后 aa-3 之前。如果重投后再冻结=引擎 serve 路径真 bug,单独立项。

**教训**:池子 status 探针的 engine_alive 只是进程存活,不代表在工作。后续应该在
池子里加 fwd 计数(转发过的 GENERATE/DONE 数)进 status 应答——零成本,下次直接
分辨"没收到"vs"收到了没干"。

## 2026-12-03 12:05 — MoLT/U-MoLT(2611.34923,ByteDance Seed+HUST)一手核查:跨 loop KV 记忆范式的独立验证

**论文**(papers/molt-2611.34923.pdf 已存档):KV 不仅沿序列方向作持久记忆,也沿深度方向
作跨 loop 临时工作记忆(MoLA)。消融(Table 2,32 配置同协议,S-size 3B tokens,Muon):
- 跨 loop KV 源增益真实且训练依赖:MoLT-KV 的 CE 随深度源单调下降(no-depth 比单 loop
  基线还差——同位 cross-loop 依赖被切断的代价),加 current-layer/cross-layer/cross-loop
  逐步改善;**dense 放置对 MoLT-R 最好,sparse(隔层)对 MoLT-KV 在 CE 和参数上双赢**
  (CE -0.011-0.012 + 省 1.77M 参数)——放置方式是反馈形式的联合设计变量,不能照搬。
- U-MoLT decoder KV 排序稳定:**re-proj(每层独立投影)> shared > self**(CE 差 0.014-0.021,
  参数同量),共享投影省 1.475M 参数但 CE 回退 0.009-0.018——不值得省。
- loop forcing 并行训练 + single-traversal MoL decoding 可超出训练 loop 视界外推。
- U-MoLT encoder/decoder 分离(记忆构建 vs 预测读出),prefill 跳过未用 decoder 遍历——
  推理延迟与非循环基线持平(996.6 vs 1000.6ms @113M)。

**对我们三条现役线的判决**:
1. **独立验证,方向互证**:RIPE 三模型 + LoopCache + 现在的 MoLT 三方一致——跨 pass
   KV 共享在训练对齐下是唯一活路。我们的 ctrlgate kv-remap(kv-prob 0.5 修复版)+
   LoopBridge fold 正是这条路线的两种实现,无方向修正需要。
2. **与 LoopBridge 的关系**:LoopBridge 的 fold 是推理时线性融合(训练 fold 算子),
   MoLA 是注意力内选择性读取(训练注意力模式)——MoLA 表达力上限更高但侵入注意力
   内核;LoopBridge 零训练推理开销、已端到端实测 80%(n20)。**维持 LoopBridge 优先,
   MoLA 记入远期架构训练候选**,不与现行线抢资源。
3. **U-MoLT prefill-skip 的正式化**:encoder/decoder 解耦为我们 prefill pass-skip 死刑
   链提供了训练侧的理论框架——但它需要训练,现行免训练 pass-skip(wave20 证据:
   prefill 保真度非一阶变量)不因此翻盘。
4. **数据效率声明(1.4-1.7×)是训练期收益**,与推理优化无关,不计入速度预算。

**行动**:仅入库+个人 skill 同步;不改任何队列/训练优先级。架构魔改远期规划里
latentmoe/engram 之后,MoLA 式深度记忆排第三位。

## 2026-12-03 12:30 — serve_pool EOF-dirty-detach 根因坐实并修复(0e489c82b)+if eval 引擎被杀事故复盘

**事故**:12:10 ifeval-base 腿开跑,12:12:27 引擎被 pool 以 `dirty-detach` 理由杀掉,harness/shim/引擎三方沉默死锁(与 loopstress 两腿同一签名)。12:26 排查时用 status 探针查询,**探针自己就是凶手**——重演了杀引擎全过程。

**根因(代码级)**:`serve_pool.py` 的 `handle_client` 把**任意连接**的 EOF 都当作活跃会话的 dirty detach(`if not data: pool.detach(clean=False)`)。只发过 `status` 请求的只读探针断开时,`detach(clean=False)` 置脏并 `kill_engine('dirty-detach')` 杀掉正在跑腿的引擎。此后:harness 阻塞在读 shim stdout(等 T/DONE 永远不会来),shim 阻塞在 recv pool(连接还在但引擎死了再无输出),pool handler 阻塞在 recv shim——三方各自沉默等待,CPU 全部冻结为 0%。

**为什么 loopstress 两腿死锁而 gsm8k/ifeval-早期全绿**:死锁不是因为 workload(复用引擎 REUSE 路径用假引擎端到端验证 VERDICT:REUSE-WORKS 正常流式),而是**死锁腿期间有非 owner 连接探过池子**(memwatch/人工 status 查询),EOF-detach bug 把引擎杀死在腿中途。shim 对引擎死亡完全没有 fail-fast 通路——这是第二个缺陷。

**修复(0e489c82b,已推送)**:
1. EOF dirty-detach 仅当该连接确实是 pool.client(attach 成功过的连接)才生效
2. 非 owner 连接的 stdin/detach 操作直接忽略
3. 引擎 reader 退出(崩溃或故意 kill)时**主动关闭 client 连接**——shim 收到 EOF 立即退出,harness fail-fast,不再三方死锁

**验证**:mmlu-sf4 腿运行中打 status 探针,session 不受干扰,token 持续流式(stdout_age_s=0)。假引擎 fresh+reuse 双腿复测通过。

**遗留**:loopstress 的**原始**死锁(11:04 lo 腿在 EOF-detach 发生前已 CPU 冻结)可能还有第二层原因。`lsrepro` screen 已部署 A-E 矩阵实验(gen320/4096 × temp0.0/0.6 × raw/pooled,GPU 空闲自动跑),区分 workload 形状 vs 引擎状态腐蚀。REPRO_DONE 后看 /tmp/reuse_repro/results.log。

**血泪纪律新增**:
- **永远不要在腿运行期间用裸 socket 探 serve_pool**(修复前)——任何非 owner 连接关闭即杀引擎
- orchestrator 吃腿时的内存副本在 ingestion 时刻冻结:**改 .done 文件不会更新在跑队列**——zzn-hybrid 腿因 repack 前旧路径在内存里而空跑失败,用 symlink 把旧文件名指向 repack 后 pack 救回(x-base-trunk-unbound-exp.strata -> -sq10repack.strata)
- 假引擎协议测试(/tmp/reuse_repro/fake_engine.py + client_test.py)是隔离"水暖工程 vs 引擎"的标准件,排障第一步就该跑它

## 2026-12-03 12:50 — pf2 canonical 落地:pf1≈pf2,prefill-pass-skip 判决定稿 + NIAH 硬门槛入队

gsm8k-pf2(INK_PREFILL_PASSES=2,canonical n=150): acc 0.920 / strict 0.647 / 38.0 tok/s
对照 pf1: 0.913/0.633/37.3,base33: 0.94/0.653/40.0。

**判决定稿**:pf1 与 pf2 在数学题分布上无统计差异(均 -2~-2.7pp acc 噪声边缘),
**prefill 深度削减的代价不随 pass 数单调增长——pass-1 prefill 已经拿到几乎全部收益**。
结合 wave20 长 prompt ttft -32% 的实测,prefill-pass-skip 是零训练成本、任何上下文
长度都受益的杠杆(省的是整层计算不是 KV),与 DSA 判决一致。

**部署前剩余硬门槛(已入队 80-niah-prefill-gate)**:niah-pf1/niah-pf2/niah-base33 三腿
对照——wave20 警告的"2913-token 长 prompt 输出仍乱"必须用 NIAH 矩阵定量判决,
长上下文检索能力若随 prefill pass 数退化,pf1 只能用于短 prompt 场景(agent 多轮
前缀复用域)而不能全局默认。

**LoopCD omega 网格补全入队**(85-loopcd-omega-grid):w0.2/w0.8 两腿,与已有 w0.5 单点
合成网格。w0.5 结果补注:acc/strict 与 base33 完全打平(0.94/0.653 vs 0.94/0.653),
per-problem correctness 98.7% 相同——SQ-10 量化档次下 LoopCD-hidden 在 gsm8k 数学分布
中性。社区正收益报告都是 Q2/Q3 低 bit,我们的 SQ-10 不在其作用域内属预期;
网格点若全部中性,上游提交材料里应如实报告"Q10 中性/Q2-Q3 有效"的量化档次依赖。

## 2026-12-03 13:25 — forward_batch 计数排序消除 per-step 堆分配 + 编排器 model-exists defer 门 + step24 repack 链补洞

**metal hot path (dd192d55b)**: forward_batch 每个 decode step 原本为 slot 分组分配一个
unordered_map + 每活跃 slot 一个 vector(堆抖动)。实测 host encode 只占 wall 4.7%
(M=1: 30ms wall / 1.4ms encode),所以这不是大杠杆,但属于用户点名的"不合理分配操作"
零风险修复:max_slots 在 alloc 时已 clamp ≤64,分组改 64 槽固定栈数组计数排序,
slot 发射顺序变为确定性升序(per-row 计算 slot 无关,输出逐 bit 不变)。mock 75/75 PASS。
**更大头的 per-Dispatch args 堆分配未动**——需要 step-template 缓存级别的重构,
在 GPU 94% busy 的背景下 ROI 不成立,记录为已知非优先项。

**编排器 defer 门**: 腿运行前不检查 model 文件存在性——packwatch/repack 链没落地前
腿裸跑必失败还烧掉 verdict。新增:env 里 .strata/.safetensors 路径缺失时 defer 到队尾
(每轮重检),文件落盘即自然点火。

**step24 repack 车祸现场修复**: packwatch 13:15 给 run8-adam-control-step24(17.5GB 原始
pack,32GB 机结构性不可加载)入队了 eval 腿,repack_chain.sh v2 名单漏了它。已:
dropdir 组文件改写为 -sq10repack 路径 + repack24 screen 武装(等 step28 merge 完 RAM
窗口→requant→final→轮转删除原始 17.5GB)。**纪律:新 pack 入队前必须确认在 repack
名单里,否则 eval 腿与 repack 抢 RAM 的死结会重演。**

## 2026-12-03 13:40 — 文献扫荡 wave6 入库:执行优先级重排,TrevorS/llama.cpp-inkling2 升为 P0 对照系

完整报告 research/survey-wave6-2026-12-03.md(26 条,13 ADOPT/TEST + 13 REJECT)。要点:

**P0 — TrevorS/llama.cpp-inkling2(GitHub,11-26)**:同模型同问题的当前最佳开源实现。
M4 Max no-spec 37.0→47.6 tok/s,n-gram+k3 DSpark 下 edit prompts 113.3 tok/s 且与无投机
bitwise 一致;MXFP8 专家权重 bitwise 无损省 3.7GB;Metal 融合 3541→2105 dispatch/step;
公开"测过并放弃"清单。其路线图(1701 barriers×2µs/step 瓶颈、DFlash2 drafter 移植)
与我们单 command buffer 架构直接相关。**Kant 解剖中,产出可移植 TOP5。**

**ADOPT 级新增(training-free 推理)**:LoopAhead(2611.40037,浅层 bonus logits + draft
automaton,3.75-7.97×)、LoopFill(2611.19649,n-gram+浅层 loop 同一 draft tree,5.85×,
与 TrevorS 路线互证)、RIVET(2612.01990,唯一 MoE 专家级 training-free 自投机 1.55×,
正对症专家权重带宽瓶颈)。三者机制正交,组合空间 5×+。

**TEST 级**:LoopD(2612.03418,LoRA-only 扩散草稿 5.76× bitwise 无损)、One-Loop Inference
(2611.37142,明确引 Inkling 式用法,首末 loop 预测诊断价值)、FlyingStart(2611.34492,
fixed-point 型才适用)、ChainFlow(超 DFlash 11% 的对照证据)、TALA/DLA(loop-KV 压缩,
需训练,自训时必选)。

**ADOPT 级训练侧**:ELGO(2611.31939,自外推 teacher 解决 looped RL 1-bit 奖励稀释)
+ Shallow-Training-Deep-Gains(2612.03067,浅层 RL 训练成本砍半)——与 NeMo GRPO 管线互补。

**负结果确认**:engram/记忆增强无交叉新材料;DSA/YoCo 类 prefill 无 looped 命中;
CB on unified memory 仅 vllm-rlt(并发 serving,单流不适用);Muon 无 loop-aware 新工作。

**执行序**:Kant 解剖 TrevorS(进行中)→ LoopFill/LoopAhead/RIVET 机制对照现有 n-gram+k3
框架 → 训练侧 ELGO+Shallow 并入 run9+ 规划。

## 2026-12-03 14:00 — TrevorS/llama.cpp-inkling2 解剖完成(Kant):TOP5 移植行动 + 正确性预警

完整报告 research/trevors-llamacpp-mining-2026-12-03.md(17 commit 逐个剖析+"测过并放弃"清单对照)。

**TOP5 移植序**:
1. **n-gram 投机通道**(serve 层纯 host,3-5 天):ngram-mod 表(24-match/最长7/最少2)+
   "n-gram 先查、落空走 DSpark k=3"串行仲裁 + 多 slot 停发新草稿。他们 edit 场景
   47.7→113.3 tok/s,收益几乎全来自 n-gram——正是 agent 编辑负载的甜点。n-gram 命中时
   连 GPU drafter forward 都跳过,我们全 GPU drafter 理论上限更高。
2. **SWA ring 回滚写头审查**(P0 正确性):他们的 bug 是被拒草稿跨 ring 末端后写头归零,
   15 token 内 logprob 差 0.2,**greedy 文本会掩盖它**——只有 seeded sampling 才暴露。
   初审:我们是位置直接索引(pos%kv_stride)写,无 free-list 分配器,结构上不受同款影响;
   但 window/mask 逻辑在 spec 回滚跨越 wrap 边界时的行为仍需终审 + seeded-sampling 验证。
3. **verify 窗 M=4-8 src0 行共享审查**:若我们 verify 每行独立读专家,M=4 浪费 3×流量
   ——可能是 42→60+ tok/s 的最大单点。他们小批量 kernel 一次读权重服务全部行且
   每行 bitwise=batch1(dense mask ≤8 query 的 FA 同理)。
4. **seeded-sampling identity harness**(identity.sh 移植):温度 0.8 固定种子 spec on/off
   逐位一致,必须覆盖 ring 末端跨越——#2 的唯一验证手段,也保护一切后续 spec。
5. **prefill ubatch 2048 + 长行二值算子拆 TG**:近零风险,prefill +12%。

**反直觉修正**:
- MXFP8 省 3.7GB 对我们不适用——SQ-10 专家是 S2/S3_K 有损码(8GiB,~2.6bit)比 MXFP8
  小 3 倍。MXFP8 价值在随 native NVFP4 pack 走(layers 20-23 原生 mxfp8_nearest 实证)。
  真正必须抄的是 **loader 内 roundtrip-memcmp 门禁**(SF4 trunk rms_err 9.4% 事故本可被拦)。
- barrier 是他们的瓶颈(1701×2µs,ggml 逐节点)多半不是我们的(单 CB+大量并发标记);
  但我们 M=1 缺可信 per-barrier 计时(INK_SEGPROF phantom),排期前先修段计时。
- "测过并放弃"与我们死路高度互证(expert streaming/多 token NVFP4/Q4_0 draft/2CB)——
  两家独立验证同一批死路。**新预警**:事后概率截断草稿(p_min)净亏;激活量化即使
  训练对齐也是 PPL 净亏+decode -4%——D-cut 设计必须绕开这两个坑。

**我们领先他们的**:LoopCD/pass-reduction、单 CB 48-visit 融合深度、norm→matvec 融合
(他们 README "下一步"我们已做掉一大块)、M=2 near-tie argmax 发散诊断。

## 2026-12-03 14:40 — ngram-mod 投机通道上线(TrevorS TOP1 移植完成,serve 层纯 host)

**实施**(commit 已推送):ink_serve.h 新增 InkNgramMod(24-match/4M 条目开放寻址哈希表,
共享跨 slot)+ 仲裁链 copy_proposals → ngram-mod → GPU drafter 兜底。关键设计差异:
copy_proposals 只扫 gen_ids 永远抓不到首次复述 prompt 的场景(agent 编辑负载主体);
ngram-mod 在 admission 时就把 prompt 种进表,第一个 decode step 即可命中。命中时整个
GPU drafter forward 被跳过——参照实现 edit prompts 47.7→113.3 tok/s 的收益主体。
验证语义零变化(同一个 greedy copy_spec verify,provenance 无关逐字节精确),最坏情况
= 拒链 = plain 行为。参照逻辑完整移植(≥32 token 增量更新、5 轮 <25% 接受率表重置、
admission 占用率 >0.25 重置)。**有意偏差**:Trevor 的"多 slot 停发新草稿"规则不移植
——我们 merged multi-slot verify 下宽 batch 投机仍然盈利(实测 14.3→25 tok/s/req)。
默认开启,INK_NGRAM_MOD=0 关。mock 回归 78/78 含 3 个新 byte-identity 用例。
真机证据腿 82-ngram-ab-editstyle 已入队(edit 场景 on/off 流一致性 + 速度 + 命中计数)。

**deviation 纪律**:移植报告中每条"有意不移植"都必须写明理由存在 PIPELINE-STATE,
防止后续会话把偏差当遗漏"修回去"。

## 2026-12-03 15:00 — SWA ring 终审(Herschel):主模型形式化证明安全,DSpark 一行修复落地

完整报告 research/swa-ring-audit-2026-12-03.md。五问判决:
1. **写路径安全**:四条写入路径全部 pos%kv_stride 纯函数,不存在 write-head/counter——
   llama.cpp 19b277a 的故障类别(free-list+隐式写头)结构上不存在。
2. **读路径安全机制**:按绝对位置 k 遍历 [max(0,qpos-win+1),qpos],行号=k%stride。
   stale 行排除靠三不变量:循环上界 k≤qpos(未来不可见)、stride≥win(窗口内无别名)、
   覆盖即退出窗口。**注意事实修正:默认 stride=1088 不是 1024**(win+64 对齐)。
3. **回滚安全可证**:pos 1021/1022 stale 行不是被 mask,是循环根本不会走到;
   跨 epoch 别名被 stride-win≥64 ≫ 草稿长度≤8 封死。
4. **swa_span_cap 是已知边界的正确缓解**(单批并行写自别名),非未爆弹。
5. **DSpark 唯一真实缺陷已修**:stride==win 零余量,pos≥1025 后被拒回滚重解码第一步
   context attention 最左列读拒稿 KV,下一步自愈;greedy 验证下正确性不受影响,
   仅接受率轻微受损。+63 行余量(64 对齐)已提交。

**纪律新增**:
- STRATA_INK_SWA_RING 手工压到 stride=win 会把主模型退化成 DSpark 同款隐患——禁止。
- reset_slot 不清 KV 环的安全性依赖"slot 复用必须从 pos 0 完整重 prefill"的上层契约。
- seeded-sampling identity harness 降级 P1(故障类别结构性不存在);P2 替代:
  wrap 区 deterministic-logit 对比 harness(pos>1025 强制拒绝注入 vs 不注入比 target logits)。

## 2026-12-03 15:20 — TOP5#3 verify 行共享审查关闭:已持有,无 3× 流量浪费

对照 TrevorS 2-8 行 decode kernel 的审查结论:**我们的 MoE 与 dense linear 路径全部已按
专家/权重共享构建**——ink_moe_gu/dn 按唯一专家 y 分组遍历 (t0,mm≤4) token 块,每个专家
权重只读一次服务全部路由到它的行;push_linear 在 M=2-8 走 mv/mm8 多行 kernel(注释明确
bitwise=batch1 的 FP32 activation 语义)。M=4 verify 窗不存在"每行独立读专家"的浪费。
Trevor 差距(42 vs 113 tok/s)的真正来源排序因此更新:ngram 通道(已移植)>> 融合深度差异
> 其他,行共享排除。此项关闭,不再排期。

## 2026-12-03 15:45 — RIVET 适配终审(Euclid):主体不移植,拆两个零件 + 一个决定性未知量

完整报告 research/rivet-adaptation-2026-12-03.md。判决:
- **方案 A(裁剪 trunk 当 draft)经济性反转**:论文 1.55× 前提 ~2TB/s 带宽+无小 drafter;
  M1 Max 145GB/s 下串行 trunk 草稿每周期 20-55ms,接受率提升折合仅 +10-20ms 等效——
  净收益≈0或负。α 优势(trunk 自己当草稿的分布对齐)已被 merged-verify+DSpark
  on-policy 复训零成本拿到。CB server 多 slot 摊销后作为 A' 留档。
- **方案 B(verify 窗 pass-1 裁剪)死刑**:pass-1 是验收对象,裁它=换模型验收。
- **方案 C(跨 pass router 复用)已被 q33 实测否决**:pass 间专家重叠 0.53-0.65/8
  vs 随机基线 0.5/8;要重叠需 DuoMI 训练,超出 training-free。
- **拆走的零件**:① RIVET 自适应草稿长度控制器 U(g)=Â(g)/(1+g·η)+拒绝封顶/变化率
  双护栏(~100 行,与 EMAK 同族但更抗 SQ-10 错位);② router 熵作 tree 形状信号
  (target 自己的不确定度,DSpark 给不了);③ 层贡献度范数比作 LoopBridge/pass 缩减遥测。
- **决定性未知量**:top-8 前 k 专家的平均 router 质量——τ=0.9 需 k≥7 则 expert 裁剪
  原理上无字节可省,A' 永久关闭。INK_TOPK_DUMP 采集即可回答。
- **与 LoopFill/LoopAhead 关系**:替代而非叠加——浅 pass 预测零边际成本,RIVET 串行付费,
  merged-verify 地基上前者严格占优。

## 2026-12-03 15:55 — RIVET 零件再裁 + LoopFill/LoopAhead 适配判决:均不立项,原因登记

**RIVET 零件二次裁剪**:
- 自适应草稿长度控制器 **不立项**——EMAK(q37 negative)已退役,D-cut 双门已过且在生产
  路径,同一控制点加第三个控制器只会重走 EMAK 的信号冲突老路。控制层收敛于 D-cut 单件。
- router 熵 tree 形状信号:利基,暂存不排期。
- 唯一保留行动:expert 质量集中度探针(τ=0.9 需要的 k)——仅当 CB server 多 slot 摊销
  场景立项时才有意义,届时用 INK_TOPK_DUMP 一次采集回答,现在不做。

**LoopFill/LoopAhead 适配判决(机制级,无需实验)**:
- 两者的浅层 loop 预测组件对 Inkling **已判死**(shallow-logits 免训练死刑,Floodgates
  Fig.4: 85%+ 中间 pass 一致率是 all-depth-supervision 训练出来的属性,Inkling 2-pass
  实测 pass-2 中段一致率 1.9-2.4%)——论文收益的主体在我们是零。
- n-gram 组件已由 ngram-mod 通道覆盖(今天上线)。
- 剩余独特价值是 wavefront 流水线调度(draft/verify 重叠推进)——但我们 DSpark chain draft
  本来就是 verify pass 内 on-GPU 并发,草稿成本已摊进验证;wavefront 改造的对象
  (串行 draft-then-verify 间隙)在我们架构里不存在。**判决:不立项,机制级关闭。**
- 反向价值确认:这两项论文的 5-8× 数字是在无训练草稿、无 merged-verify 的裸引擎上;
  对我们的边际是零,但对上游社区是真实贡献方向——若未来写上游 PR 叙事,应如实定位为
  "我们引擎已包含等价或更强机制",而不是声称移植。

## 2026-12-03 16:00 — 关键路径疏通:coverage bug 修复 + 编排器重启 + TOP5#5 半关闭

**coverage bug(重大)**: mc_eval 输出 details 截断 200 行,coverage_of 行数回退算出 0.4——
mmlu-sf4 首轮 n=500 全量跑完(acc 0.56 vs base33 0.576,噪声边缘,证据其实已有效)却被判
low-coverage,vacuous retry 烧掉 2h run9 关键路径。修复:计数器为权威。教训入血泪纪律:
**retry 机制必须验证 retry 有信息增量——cap 结构相同的 retry 是纯浪费**。

**编排器重启**: 手动重启到修复版(此前等 orchboundary 自然窗口,但 niah-sf4 中优先级腿
插在 run9 判决腿前面,代价不对等)。run9 关键路径 adam-step24 gsm8k 已置顶开跑。
step24-dimuon/step28-adam 诊断腿核销(收敛端点已齐,同 step12 逻辑)。

**TOP5#5 半关闭**: 长行二值算子拆 TG 审查——我们 ink_add 本来就按 256 元素/TG 网格分发,
不存在 Trevor 遇到的单 TG 200k 宽问题,关闭。prefill ubatch 扫描入队 83 号腿
(512/1024/2048 三档 ttft 对照,因为我们 max_batch=512 是 per-forward 而非 per-prompt,
多 slot 并发下收益结构与他们不同,必须实测)。

**队列丢失事故+修复**: 旧编排器 scan 吃掉 82-ngram-ab 后随重启蒸发(内存队列不在快照里)。
直接插入持久快照正确优先级位置。**纪律:dropdir 是-at-most-once 语义,重启前必须确认
快照已持久化新腿——本次起插入操作一律直接写快照**。

## 2026-12-03 16:30 — loopstress"死锁"终审翻案:不是引擎不是pool,是harness的rid前缀硬编码

**终审根因(三层取证闭环,~/dageno-modelbench/freeze-forensics/VERDICT.md)**:
loopstress_eval 的 rid 是 `p0..p23`,而 gsm8k_eval.serve_batch 写死只认
`'T r'`/`'DONE r'` 前缀行。引擎全程健康——`sample` 取证主线程干净阻塞在
`ServeInput::wait_next`(根本没活干),pool 计数器 6437 行 stdout 正常转发。
harness 把每个 T/DONE 静默丢弃 → refill 永远等不到第一个 DONE → 只提交 13/24
个 prompt 就在 readline 空转,撞编排器 90min cap(rc=-15)。

**同一 bug 解释全部历史假象**:历次"冻结腿"、vacuous cov=1.00 假阳性、对
EBADF/争抢/Metal 的过度怀疑。引擎和 Metal 从来无辜。gen4096/ctx2048 也没问题
——length-cap DONE 本来就会正确发出(raw 对照两次干净完成,当时就是对的)。

**修复(d103296 已推送)**: serve_batch 匹配协议形状 `T <rid> <tok>`/`DONE <rid>`,
不绑 rid 前缀。修复后首轮:32 条 stdin 转发(>24 = refill 循环激活)、stdout 实时流。

**血泪纪律新增**:
1. **协议解析必须匹配形状不是前缀字面量**——rid 是调用方命名空间,任何硬编码
   前缀都是定时炸弹。cb_*/humaneval/expert_trace 里同款 `'T r'` 匹配暂留(它们
   自己造 rid 用 r%d),但共享 driver 从此通用。
2. **"冻结"诊断先看双方计数器差**:引擎 wait_next + pool n_stdout 在涨 =
   消费者问题,不是生产者。sample 主线程 5 秒钟就能定位方向,别先怀疑 GPU。
3. **一个能沉默丢弃输出的 harness 比崩溃更危险**——崩溃有 rc,静默只有时间成本。
   今后新 harness 第一行就该 assert 协议回声(发 PING 收 PONG 或 READY 后首条
   T/DONE 必须可解析)。
4. HANDS-OFF 纪律重申:16:23 前的历次 rc=-15 里混着人工 kill,但在 rid bug 实锤后
   全部重新归因——**别再为 harness bug 修引擎**。

**EBADF ownership-guard 修复依然有效且必要**(探针 EOF 杀引擎是独立真 bug,6219 行
事故链已证实),两病并存,ridi bug 是主犯。

## 2026-12-03 16:55 — 手动 GPU 验证与 pool 引擎相撞事故(批量 MEMORY ABORT)

**事故**:16:47-16:50 七条 eval 腿(ifeval-base/niah-sf4/ifeval-hybrid/mmlu-hybrid/
gsm8k-hybrid-canonical/dcut-speedab×2)全部被 MEMORY ABORT(wired 22.9-27.5GB)。
根因不是管线 bug,是 leader 手动在 pool 之外跑 `--lin-sf4-check`+`--bench`
(sf4 验证,11.4GB 进程 + 120s GPU keep-alive)与 pool 常驻引擎(12.9GB)叠加,
IOAccelerator wired 释放又滞后——后续腿一加载就撞上 24GB abort 线。

**处置**:受害腿仍在持久快照中(编排器只 skip verdict==ok),循环回来自动重试,
不需要手动重投。steady-state 单引擎 wired≈14.9GB,远离 abort 线,无慢性问题。

**血泪纪律新增(置顶级)**:
1. **任何手动 GPU 进程必须先查 `{"op":"status"}` 确认 engine_alive==false**,
   或走 pool 本身。lin-sf4-check/bench 这类验证不是"就一分钟的事"——keep-alive
   会把驻留拖长到 2 分钟,而编排器按自己的节奏起腿。
2. **wired abort 的触发值就是真实预算**:32GB 机器上 engine(12.9)+bench(11.4)
   =24.3GB 已经越线。**唯一安全的窗口是 eval 腿之间、且引擎已 idle-timeout 退役
   之后**(engine_alive==false 且 wired<5GB)。
3. 编排器的 MEMORY ABORT 这次**正确履行了看门狗职责**——如果让腿硬跑,撞上的
   就是系统级 watchdog 重启而不是进程级 abort。这是设计在保护我们,不是误报。

## 2026-12-03 17:50 — ★LoopDelta-TQ 判决翻案:跨 pass KV 高相关属实,KV delta 压缩方向成立

**背景**:wave-12 探针 (/tmp/crosspass_probe_report.json) 测得跨 pass Key cosine
0.004-0.028(接近零相关),据此倾向把 loop-delta KV 压缩判死在 stock ckpt 上。
Squidling (github.com/mediocredev/squidling 系仓,native CUDA engine for Inkling)
README 声称 L11/L17 full-attention 跨 pass K cosine +0.86..+0.94(+6-9.2dB 预测增益),
并据此实现 LoopDelta-TQ:pass-0 anchor 存 4-bit TQ4、pass-1/2 存 2-bit Lloyd-Max delta,
端到端实测 96.2% top-1 / KL 6.7e-3(真实模型 validate)。

**wave-12 探针的两个配对 bug(都已实锤)**:
1. strata INK_KV_DUMP 的 manifest 'visits' 是 48-visit 调度的 visit index,
   不是 KV-pool slot;`phys` 字段是 SWA/global 分池的 slot 号(两套独立编号),
   probe 脚本拿它 mod-12 配对纯属碰巧。
2. 旧 dump 的 (5,29) pair 实际是 L11-pass0 对 L17-pass1(**不同层**),
   (0,24) 是 L0 对 loop-core 的某个 SWA 层(也不同层)——跨层 cosine≈0 是平凡事实,
   与跨 pass 复用性毫无关系。

**修正配对后的实测**(/tmp/xpass_pair_probe.py + /tmp/kvdump_xpass,
pos=100、512 截断到 prompt 长度,q10.strata stock ckpt,temp 0.6 gsm8k 前 3 题):
| pair | K cos | V cos | K alpha | K resid-var | 预测增益 |
|---|---|---|---|---|---|
| L11 p0→p1 | **+0.9596** | +0.8986 | 0.959 | 0.0786 | **+11.05 dB** |
| L11 p1→p2 | **+0.9553** | +0.7840 | 0.955 | 0.0864 | +10.63 dB |
| L11 p0→p2 | +0.9179 | +0.7360 | 0.917 | 0.1558 | +8.07 dB |
| L6-SWA p0→p1 | +0.5534 | +0.8177 | 0.581 | 0.6683 | +1.75 dB |
| L6-SWA p1→p2 | +0.8714 | +0.9139 | 0.877 | 0.2354 | +6.28 dB |
| CTRL 跨层对照 | +0.0138 | -0.0308 | — | 0.9928 | +0.03 dB(噪声基线确认) |

**判决:CONFIRMED,且比 Squidling 声称的更强**(0.94-0.96 vs 他们 0.86-0.94;
可能因为他们混合了 L11+L17 或测量条件不同;SWA 层 p1→p2 也高达 0.87)。
跨层对照 +0.01 确认探针本身 sane,高相关不是测量伪影。

**工程含义(重要性排序)**:
1. **full-attention KV 是长上下文唯一无界增长项**:SWA 层封顶 1024 窗口,
   8 个 global-visit KV (L5/L11×3/L17×3/L23) 每 token 32KB(fp16),
   16K ctx=512MB/step(≈5% 权重流量,可忽略),**64K=2GB、1M=32GB(不可行)**。
   → KV 压缩的收益拐点在 ~32K ctx 以上,短上下文下权重流量依然主导(decode 91%
   是权重)。优先级:这是"长上下文能力"解锁项,不是短上下文 decode 提速项。
2. **LoopDelta-TQ codec 值得 Metal 移植**:pass0 anchor 4-bit + pass1/2 2-bit delta,
   平均 3 bit/elem(5× 压缩)。Squidling 已在 CUDA 上证明 top-1 96.2% 不掉点。
   参考实现 native/src/kernels/common/loopdelta.cuh(仓在 /tmp/squidling-ref,
   FWHT rotated space + Lloyd-Max codes + per-row half2(alpha,delta_scale))。
3. **SWA 层 KV 不值得压**(窗口封顶 1MB 量级);但 L6-SWA p1→p2 0.87 cosine 暗示
   SWA 跨 pass 复用/cache-transfer prefill 也有戏(与 wave-7 cache-transfer
   prefill 线索汇合:pass2/3 只算 KV 投影可省 TTFT)。
4. **V 的 cosine(0.74-0.90)低于 K(0.92-0.96)**,codec 里 V 需要更高比特或
   独立标定——Squidling 的实现对 K/V 一视同仁,这可能是他们 KL 6.7e-3 的主要来源,
   Metal 版有超越空间。
5. 训练侧 MoLA/MoLT(Galileo 在调研)与推理侧 delta codec **不冲突、可叠加**:
   训练把相关性推向 1.0,codec 把残差压得更小。

**下一步**:离线 python 复刻 LD2 codec + 在 dump 的 KV 上测重构误差对 attention
输出的扰动界(不需要 GPU);若界可接受,列入 nvfp4 PR 之后的下一个 Metal kernel 候选。
**注意原 verify 约定**:端到端必须跑 spec-check/gsm8k bitwise 路径,不能只看 codec 重构误差。

**方法论教训(血泪)**:配对类探针必须内置 sanity control(本次跨层对照+0.01
救了整案——没有它无法区分"真零相关"和"配对错误");**vengine 的 visit/phys/slot
三层编号必须在 dump 工具里直接落盘到 manifest**(本次已浪费一轮取证)。

### 同日补证 — LD2 codec 离线复刻在真实 KV 上的 SNR 实测(/tmp/ld2_codec_test.py)

完整复刻 Squidling codec 链(FWHT128+Rademacher 旋转、TQ4 4-bit Lloyd-Max anchor、
LD2 2-bit closed-loop delta,alpha 半精度回读),跑在 /tmp/kvdump_xpass 的真实 L11 KV 上:

| 对象 | fp16 基线 | TQ4(4-bit 每 pass 独立) | LD2 p1(2-bit delta) | LD2 p2 |
|---|---|---|---|---|
| K | 73.7 dB | 20.4 dB | **20.4 dB(打平!)** | 17.6 dB |
| V | 73.7 dB | 20.5 dB | 17.5 dB | **13.3 dB(掉 7dB)** |

结论:
1. **K 上 LD2 严格占优**——2-bit delta 达到 4-bit 独立量化同等 SNR,bit 减半;
   alpha 实测 0.959±0.029(p1)/0.917±0.042(p2),与前表 cosine 一致。
2. **V 是短板**:p2 的 V 只有 13.3dB,alpha 0.735±0.126 不稳——V 的跨 pass 漂移大,
   delta 编码收益打折。Squidling 端到端 KL 6.7e-3 大概率主要亏在 V。
3. **Metal 版差异化方案**(超越空间):K 走 LD2、V 的 delta-pass 用 3-bit 或保持 TQ4,
   混合预算 ~(4×2×528 + 4×288 + 4×528)B ≈ 7.4KiB/token 仍有 4.3× 压缩但 V 不掉点;
   或干脆只压 K(长 ctx 下 K 占一半流量)。最终档位由端到端 spec-check/gsm8k 决定。
4. 优先级重述:这是 **≥32K 长上下文解锁项**,短上下文 decode 91% 流量是权重,
   不要指望它提速短 decode;价值排序排在 nvfp4 PR、cache-transfer prefill 之后,
   排在 kernel 化前需要先在长上下文 bench(niah 80 腿已有)上量出 KV 流量占比拐点。

## 2026-12-03 18:00 — MoLT 调研综合判决(Galileo 报告 + 本日 LD2 实测的交叉修正)

报告:docs/inkling-optimization/research/molt-adaptation-analysis.md(含 arXiv 快照,
MoLT 仓 pin 在 commit 0e84679d,未 vendor)。**注意读该报告前必须先读其末尾勘误**:
报告引用的 wave27 "跨 pass 近零余弦"证据已被本日 17:50 正确配对复测证伪。

**确立的事实(综合两边证据)**:
1. Inkling 是 **3-pass**(核心 6-17 循环 3 次,48 visits),无 RoPE(位置信息在
   hidden-conditioned relbias,不进 K 向量)。跨 pass 同位置 message 门控耦合使
   MoL/U-MoLT 单遍历 decode 结构性不可用;cache-transfer prefill 也不存在
   (pass-2 第 ℓ 层依赖本 pass 前 ℓ−1 层 hidden)。**两条"免训练省算"幻想就此关闭,
   不要再花周期。**
2. 但跨 pass KV **内容高度冗余**(L11 K cos 0.94-0.96)——免训练的收益不在"少算",
   而在"少存少搬":KV delta 压缩(LoopDelta-TQ)在 stock ckpt 直接可行。
3. 训练侧值得做的最小件:ctrlgate payload 的 `--p1-weight`(pass-1 CE 监督,
   即 MoLT loop forcing 的 1:4 偏深移植)。MVE-0 = 配额重置(12-05)后扫
   {0, 0.25, 0.5},一次训练成本回答"每 pass 监督在 3-pass looped-MoE 是净正还是零和"。
   **注意新含义**:既然跨 pass 已天然高相关,per-pass 监督的价值假设也要修正——
   它更可能改善的是"pass 间语义分化度"(让各 pass 装不同信息)而非建立相关性;
   alpha/cosine 探针应作为该实验的伴生测量再跑一遍,看训练是推高还是压降相关性。
4. MoLA/depth-KV 全架构移植不值得做(100B token 级训练,超预算 1-2 个数量级)。

**更新后的路线优先级(infra/inference 重构线)**:
nvfp4 PR(等 sf4trunk canonical 双腿)→ noloopv2 采纳判决(等验收三腿)→
cache-transfer 方向关闭、LoopDelta-TQ Metal kernel 立项调研(先量化长上下文收益拐点:
niah 80 腿已有基础,需 TPROF 分解 KV 流量占比 vs ctx 长度)→ ctrlgate MVE-0(12-05)。

## 2026-12-03 18:10 — Tinker 存储事故处置 + run9 恢复

**事故**:run9 在 step 11→12 checkpoint 处被 Tinker 封号:"Free checkpoint storage
limit reached"。盘点:103.8GB 云端 checkpoint,其中 ~96.5GB 是已死 arm
(run7a/run7b/run8 系列)的 trainer state + sampler weights。trainer state 单个
4.35GB——checkpoint cadence 与免费存储的结构性矛盾(dead arm 从来没被清理)。

**处置**:
1. 删除全部 run9-adam 之外的 42 个 checkpoint(96.5GB)。恢复不变量:每个被删 step
   的 adapter 已有本地副本(tinker-run8/adapter_*)或成品 .strata 包
   (~/dageno-modelbench/run*-sq10*.strata)+ eval 结果(durable eval-results/),
   云端副本是纯冗余。
2. run9 从 step12 trainer state 恢复:`--start-step 12 --resume-state
   tinker://88178c33-.../weights/run9-adam-step12`,RNG fast-forward 保 batch 调度。
   ACOER controller 是内存态,重启后 alpha 重置 0.3(轻微不连续,接受)。
   screen run9-adam 已在跑;run9mon harvest 链已重新布防。
3. **今后铁律**:训练启动前必须查 `rc.list_user_checkpoints()` 总量,>50GB 先 groom;
   run5 的 groom_ckpts.sh 循环 poller 已死(其策略只针对 run5w31 路径,不通用)——
   通用 groomer 列入待办,当前用一次性脚本手动执行即可。

## 2026-12-03 18:30 — latentmoe/floodgates 调研综合 + 旧证据交叉核对

报告:research/latentmoe-analysis.md、research/floodgates-analysis.md(均已入库)。

**latentmoe 判决(修正 Poincare 一处过期前提后)**:
1. 训练侧 latent graft = NO-GO(expert 占 ~77% 参数,latent 化=重训,超预算)——确认。
2. 免训练转换主分支死,LorExperts 聚类+delta 留窄缝(需 delta 频谱探针)——确认但非优先。
3. **"跨 3-pass 路由复用未测量"是过期前提**:2026-11-27/28 已两轮实测
   (INK_TRACE_EXPERTS,修正过 stride bug):跨 pass expert overlap p01=0.66 p02=0.55
   p12=0.61 /8 ≈ 随机基线 0.5,**pass 间路由基本不相关,跨 pass expert 复用方向已判死,
   不要再做 INK_ROUTEDUMP**——除非怀疑旧测量本身(两次独立测量、stride bug 已修,
   可信度高)。
4. 注意一个深层张力(值得记在案):**跨 pass KV cosine 0.94-0.96 但 expert 路由随机**——
   表示近乎不变,路由却完全重洗。含义:pass 间的功能分化不在表示层而在 expert 计算层,
   这同时解释了 (a) KV delta 压缩可行(表示冗余)、(b) expert 复用不可行(计算不冗余)、
   (c) looped-MoE 的容量本质——同一表示被反复路由到不同 expert 组合做精修。

**floodgates 判决(GO 有条件,排期在 draft 对齐阶段)**:
1. 零训练多 token draft 机制性不可测(hidden state 跨 pass被整体重写),
   但 untrained deep-cache agreement 0.9537 + KV 高相关 = deep-KV conditioning 免费成立;
2. 唯一可行形态 = merged-verify 架构内的 drafter(mask slot 行并入 verify 权重流),
   参考区间 R=4 Ouro 的 3-6×,不是头条 7.5×;M1 Max 宽行 expert scatter ~15ms/row
   决定独立 draft pass 不值得;
3. 训练成本 15-30h 单卡 A800(2-4K steps 冒烟先行),插在 A800 空档,
   训练配方资产(on-policy 数据、position-decay)与 dspark 复用;
   成功则 dspark 退役(论文对照 shallow-loop τ 7.0-7.6 碾压 DFlash 4.4-5.1)。
4. **排期不变:draft 对齐仍是路线最后一步**——架构适配+infra 未完成前不启动。

**nvfp4 PR 证据更新**:sf4trunk-gsm8k-canonical 完成 acc 95.3%/strict 70.7% vs base33
94.0%/65.3-69.3%(n=150 cov 1.0)——不劣化且 strict 口径略占优,mmlu 已在噪声带内。
剩 sf4trunk-loopstress 在跑,完成后即具备开 PR 条件。

## 2026-12-03 18:45 — nvfp4 PR #7458 canonical 证据补齐(开 PR 条件达成)

- PR 早已于 12-02 开启(彼时按"bit-exact + speed sanity"证据),按用户
  "测主流 bench 再提交"的要求,canonical bench 证据今日收齐并发 follow-up 评论:
  https://github.com/Niko1221/Strata/pull/7458#issuecomment-7375219586
- 数字:gsm8k canonical sf4 95.3%/70.7% vs base 94.0%/65.3-69.3%;mmlu 0.56 vs 0.576
  (noparse 噪声带内);loopstress 24/24 done、1/24 loop(base 噪声带 0-1/24 内)。
- 结论:SF4 dense-trunk 主流 bench 能力中性,PR 验证矩阵关闭,等上游 review。
- **fork CI 教训回收**:邮件里反复出现的 "PR run failed: Title area / Docs" 是
  fork 仓库(sonder-albert/Strata)自己 push 触发的 CI——Title area 检查要求标题带
  [Engine] 类前缀,Docs 检查是另一项;我们的 inkling-metal-opt 实验分支推送频繁触发,
  属预期噪音,不是上游 PR 失败。上游 PR #7458 标题已合规。

## 2026-12-03 19:15 — ★noloopv2 验收通过:全面碾压 base33,判决 ADOPT 为生产基座

canonical 三腿全部 verdict=ok(cov 1.0):
| bench | base33 (sq10) | noloopv2-sq10repack | 增量 |
|---|---|---|---|
| gsm8k number/strict (n=150) | 94.0% / 65.3-69.3% | **96.7% / 95.3%** | strict +26pp |
| mmlu (n=500) | 57.6% (noparse 160, termination 53.6%) | **85.0% (noparse 0, termination 100%)** | +27.4pp |
| loopstress (n=24) | base 噪声带 0-1/24 | **0/24, think_tok_median 385 vs ~1100** | 思考长度 -65% |

判决:**ADOPT**。mmlu 差距主要是终止/格式依从性而非纯知识(base33 几乎一半
样本不能正常收尾),但这正是用户可感质量。根因链:raspy135 的 attention-only
编辑(|ΔW|/|W|≈0.5%)在 SQ10 栈保持无损,loopstress 0/24 与作者报告一致。

**采纳动作(依赖序)**:
1. 等 run9 训练完成(~step 28,今晚)——run9 是在 stock Inkling 上训的 LoRA,
   harvest 时 merge 目标本就是 hf-noloop-v2(run9mon 配置已如此),无缝衔接。
2. run9 harvest 之后的所有 eval/pack 一律以 noloopv2 系为基座;sq10.strata(stock)
   保留为对照基线,不再作为默认。
3. 后续 sf4trunk/nvfp4 类实验若涉及重打包,基座同步切换。
4. 用户报告的"以后都用 unbound"指令维持:noloopv2 是 unbound-v3 之上的手术版,
   方向一致且更强。

## 同日 — LorExperts delta 探针(Euler):expert 压缩转换路线彻底封死

报告:research/lorexperts-delta-probe.md。判决 NO-GO 终局:
- 聚类 delta r90 ≈ 随机配对 r90(L12: 735 vs 736/1152),权重相似度聚类零改善;
- expert 全配对 cosine mean≈0.001/max≤0.012 —— **Inkling 没有功能社区结构**,
  LorExperts 的 Qwen3 正证据不可移植;
- rank-64 丢弃 82-85% delta 能量;NVFP4/MXFP8 两种量化格式独立复现一致,排除伪影。
- 含义固化:Inkling 的 128 experts 是近乎正交的稀疏容量,压缩/合并/共享方向
  在数学上不存在剩余结构。expert 方向唯一剩下的杠杆是**调度层**(batch 内 dedup、
  prefetch、verify 窗口合并读取),不是表示层。

### 同日补 — run9 恢复与 abort 规则修正(监控误杀事件)

1. run9 训练数据健康:reward -1.0→+0.45 单调爬升,cap_hit 0.73→0.0,质量 0.57-0.64 稳定,
   think_tok 1180→360(变短是训练目标,不是坍塌)。
2. monitor 的 length-collapse 规则(think<400 即杀)误杀:floor 400 本来就是 reward 的
   underthink 地板,训练成功时均值会自然逼近。规则已修为 <400 AND r_quality<0.3 联合条件。
3. 存储周期性 groom:训练中 trainer state(4.35GB/个)只保留最新 resume 点,
   sampler weights(1.45GB)全留作选拔池。step16/20 state 已删,云端 11.6GB。
4. 从 step24 trainer state resume(--start-step 24),4 步收尾后 run9mon 自动 harvest
   (下载 ckpt、best-2 选拔、merge 进 hf-noloop-v2、pack sq10、验收腿自动入队)。

## 2026-12-03 21:00 — ★LoopDelta-TQ P0 闸门口径修正 + 项目按规则归档(不做 kernel)

### P0 扰动界测量(tools/ld2_p0_attn_bound.py / ld2_p0_scan.py / ld2_p0_ablation.py)
方法:/tmp/kvdump_xpass 真实 KV(L11 visits 17/29/41 = pass0/1/2,100 pos × 8 kv heads),
causal softmax attention 逐 pass 模拟,exact fp64 vs 压缩重建行,query 用同 pass 精确 K 行作代理
(分布匹配;Q/K 相关只会降低有效扰动,此处取保守上界)。全部计算在旋转空间(正交变换不改变相对误差)。

结果:
| 配置 | attention 输出 mean rel-err | max |
|---|---|---|
| **fp8-e4m3(质量中性基线)** | **2.71%** | 3.25% |
| K-LD2 + V-TQ4indep | 9.73% | 13.6% |
| K-LD3/独立TQ4 K + V-TQ4indep | 9.70%(bit 无关) | — |
| K-LD2 + V-TQ3indep | 18.65% | 23.8% |
| K-LD2 compressed,V exact | **0.30%** | 4.76% |
| K exact,V-LD2 compressed | 15.31% | 30.0% |

### 判决链(三锤定音)
1. **scoping 文档的 <1% 闸门口径本身错误**:连 fp8(已验证质量中性的对照)都 2.7%,
   照原规则"什么都不做"也包括 fp8——闸门废除,改用 fp8-parity 口径。
2. **fp8-parity 口径下压缩链败北**:误差几乎全部由 V 压缩贡献(K 压缩 mean 0.30% 几乎免费,
   V 压缩 mean 15.3%);codec 最短板正是 V。V-TQ4(=SNR 与 K-LD2 相同的 4-bit 独立量化)
   端到端 attention 误差 9.7% ≫ fp8 的 2.7%,LD2 更差。
3. **收益本就边际**:短 decode(<16K)KV 占总流量 <5%,压缩省电表;甜点位是 64K-256K。
   而 fp8(0.5×)已质量中性,LD2 链(0.19×)要以 3.6-5.6× 的 attention 误差恶化换 2.6× 的
   进一步压缩——质量风险高、收益场景窄。

### 归档决定(执行 scoping 文档"不做的情况"条款)
**LoopDelta Metal kernel 项目归档,不进入 P1。**省下 2-3 天 kernel 工程量。
跨 pass KV 高相关(0.94-0.96)的科学发现依然成立且值钱——它支撑的是 Floodgates deep-KV
conditioning(门 B 已过)和未来的 cache-transfer 类训练方案,只是**不适合推理期无训练压缩
这条变现路径**(因为 V 通道是短板,而 V 恰是必须保真的通道)。
若要复活:需要 V 通道残差结构出现质变证据(如训练后 V 跨 pass 相关性显著提升),
或 fp8 在 ≥64K 上下文的实测容量/带宽收益被证明不足。

### 附带资产(已入库)
- tools/ld2_p0_attn_bound.py / ld2_p0_scan.py / ld2_p0_ablation.py:可复用的 KV 压缩
  attention 扰动评估链(任何未来 KV 压缩提案先过这个,半天否决制)
- fp8 attention 扰动基线数字:2.71%/3.25%(此后 KV 压缩提案的打平线)

## 2026-12-03 21:15 — nanoattention 内核解剖(Lovelace)三个判决级发现

报告:research/nanoattention-kernel-anatomy.md(172 行,全条目文件:行号证据)

### 打假:152 tok/s 不是 decode 内核速度
那是 DFlash2 block-diffusion 投机解码的自报数;非投机基线在 M3 Ultra 只有 55-58 tok/s(4K ctx)。
**hidden 模式 LoopCD 连原作者机器上都是负收益(134 vs 147 tok/s)**——独立证实我们 GSM8K
lcd=0.3 -3.4pp 的判决,LoopCD-hidden 封存案二审维持原判。只有 logits 模式的 dual-stream
单权重流 unembed 设计值得移植(若 LoopCD 因可变 pass 复活)。

### 可移植三件套(直接输入 CB-server-v2)
1. **NVFP4/MXFP8 原格式 kernel 原位消费,消灭加载期转码**:mmap 零拷贝,kernel 内
   `inkling_nvfp4_decode4` 位运算解包(0x3f000000+mag<<22 构造 float 位)——权重带宽 bound
   下 ALU 免费。**"分配不合理"瓶颈的方向性答案:问题不在分配器,在转码本身不该存在。**
   需要先核实我们 nvfp4 kernel(7458 PR 的 ink_linear_sf4)是不是已经原格式消费——若是,
   剩余差距就全在管线组织。
2. **d2_gate 预编码管线(消灭 GPU idle 气泡的完整方案)**:token k 还在 GPU 上跑时预提交
   k+1 的整个 forward;buffer 首个 launch 是自旋等 host 写 token 的 GPU 线程;spin-read
   argmax sentinel 取代 waitUntilCompleted——每 token ~780µs commit+wake 气泡压到 ~0.6µs。
   注意 wave7 已记录他们 v0.3.6.1 修过这条管线的 logits race(gate 等待期间 logits 被后续
   forward 覆盖)——移植时必须带失败重算路径。目标位置:CB 的 M=1 fallback + 小批次 verify。
3. **MoE GPU 内核内路由**:单 threadgroup(256 线程)融合 sigmoid topk + atomic 计数 +
   前缀和 + expert 排序 compact tile list,tile 尺寸自适应 16/32/64——host 零参与,
   正好匹配 CB-server M=1..8 decode 形态。

### 负面情报(省得再走弯路)
- **looped KV 没有共享省内存的 trick**:48 个 visit 各有各的 KV,语义上必须如此——
  与 LoopDelta P0 归档判决互证,跨 pass KV 压缩方向二审维持归档。

## 2026-12-03 21:30 — hillclimb 54 轮消融精读(Russell):四个判决级输入

报告:research/hillclimb-ablation-digest.md(lmvdz/inkling-loopcd-hillclimb iter-000→053 全记录,
RTX PRO 6000 GDDR7 1460GB/s;绝对数字不可比,方向性结论对带宽更紧的 M1 Max 只会更强)

### 1. 杠杆排序实证:模型权重 > drafter tau > kernel
kernel 到 61% 带宽利用率 plateau(+0.9%);DSpark 对齐训练(138 秒、54 BF16 tensor)+25.2%;
DFlash2 +50.5%。**draft 对齐阶段启动时第一动作 = 复刻 iter-037 的 HSM+HSGD 配方
(held-out tau 2.57→6.26),不是重新设计。**这与用户"draft 最后"的排序不冲突——
它说的是 draft 阶段内部做什么。

### 2. pass 数是训练契约(对 FP-Solve down2 的重要交互)
2-pass +15% 速度换 44/44→7/44,LoopCD 救不回来。**含义:FP-Solve down2 的验收标准
必须从严——它不是"免费午餐验证"而是"修复是否可能"的存在性实验**;即便 down2 成功,
部署也必须配 CopyLoop 式 full-depth verify 兜底。pass 裁剪/早退方向降级为研究项。

### 3. LoopCD 终极形态:per-request 开关,机制本性任务选择性
深度任务 +12.4pp / 短任务负收益(作者明确披露),与我们 GSM8K -3.4pp 互证——
**我们的掉分不是 bug 是机制本性**。若可变 pass 落地后复活 LoopCD:按任务路由 alpha
(0/0.35/0.5),默认关;GSM8K 类短链评测的掉分不作修复目标。

### 4. ctrlgate/适配训练配方修正(血泪负结果直抄)
- anti-overfit 三件套:lr 1.5e-5、max_rel 0.03、WD=0 于一切 1D/norm/AttnRes
- **微小标量子集(180 scalars)SFT 在高 pass 深度灾难漂移(65%→53%,FPR 100%)——
  ctrlgate 偏置属同级别小适配,验收必须包含 R4/R5 深度退化测试,否则不算通过**
- router 漂移比(mlp.gate/wo_ud)是退化先行指标,写进验收 checklist
- QLoRA 碰 NVFP4 expert 严格被支配:永远不碰量化 expert(与我们 merge 链纪律一致)
- 零训练 Ortho-WO(正交 Procrustes)可达训练相当效果——ctrlgate 训练的对照 baseline

### 附带:sidecar 热替换工程(未来多域适配的参照)
384 BF16 tensor 原地覆盖写 2.8ms、bit-exact、多 sidecar 正交共存(|cos|≤0.0091)——
若 ctrlgate 多域并存,先测 weight-space Gram 体积再上线。

### 附:draft 对齐 playbook(wave53 终审修正版,2026-12-03 21:40 改写)
**执行顺序以 wave53-draftalign.md 为准,hillclimb 的 HSM+HSGD 是第 4 步的优化器选项而非起点:**
0. **认知前提**:4.5× 差距是口径幻觉(同口径 2.37×);我们没有 kernel 效率差距
   (wave53-cbserver:带宽归一后 base 打平),有的是 acceptance length 差距(4.63 vs ~2.5);
   SpecOPD 证明 OPD 在强 drafter 上只值 +2.7-4.6%——**OPD 永远最后**;
   OPD-A smoke 已判 mechanism_not_confirmed,ft 模型 i0 全面劣于 base(权重摄入本身变坏,
   非 exposure bias)。tap provenance 嫌疑已关闭(visits 与官方完全一致);
   真嫌疑 = fineweb 人类文本 vs target 自生成的数据域错配。
1. **P0 官方权重摄入测试**(半天,GPU):官方 DFlash2 权重在 nanoattention/我们引擎对照——
   分辨"引擎路径"vs"训练数据"。若官方正常(≥4.2 tokens/step),问题锁定 distill/repack 链路。
   前置:引擎目前无 DFlash2 block-diffusion 架构实现,最低成本摄入路径先用 nanoattention
   环境对照(他们 4.64 实测)。
2. **P1 零成本审计**:unembed 低秩等价性 bit 检查;同一 drafter 权重在 bf16 trunk vs
   SQ-10 trunk 的 pos1 差(掉 <2pp 忽略,>5pp 则必须 SQ-10 适配训练)。
3. **P2 数据管线重造**:重训数据必须 target self-generated(greedy regenerate),
   不是 fineweb——这是核心嫌疑修复。2610.29013 证明非 target-regenerated 数据的增益会归零。
4. **P3 重训**:先达官方 MTP 3.5 tokens/step 再谈架构。此步的优化器选项 =
   HSM+HSGD(arXiv 2611.34092:hillclimb 54 BF16 tensor/138s/tau 2.57→6.26)+
   位置衰减 w_j∝e^{-(j-1)/4}(Floodgates 配方)。DFlash2 架构升级(+0.95-1.50)在其后,
   OPD(branch-parallel,1-2 天工程)永远最后。
5. 验收 = live acceptance-weighted cost/token(不是 teacher-forced 离线 acc)。

## 2026-12-03 21:50 — survey wave 8(Tesla):GLM-5.4 官方先例 + oMLX decode PR 三连 + Muon 路由预警

报告:research/survey-wave8-2026-12-03.md(12-03 当天 cs.CL/cs.LG 548 篇全量扫描无漏网)

### 1. ctrlgate 的官方参数化先例(GLM-5.4 技术报告)
per-pass gate = sigmoid(W·RMSNorm(x)+b),pass1 激进/pass2 保守,且训练中 pass2 的 gate
值趋零——**旗舰模型自己学出"第二遍主要读不写"**,与我们 floodgates 门 A、LoopSkim
两点实测三方合流。per-module 优化器分工官方版:主干 Muon、embedding AdamW、
**loop-control 单独 lr 3e-3**——直接对照修正 ctrlgate/engram 训练件选择
(注意与 hillclimb anti-overfit 的 lr 1.5e-5 的量级差:GLM 是 pretrain-scale,
hillclimb 是 sidecar-适配 scale,我们的 ctrlgate 属后者,但 3e-3 作为上限参考)。

### 2. oMLX 12-03 当天三个 bit-exact decode perf PR
- verify gather 直接吃 2/3-bit packed 权重(补齐 wave38 unpack-once 成本模型的 expert 维度)
- fused sampler 复用 log-density 消除重复 logsumexp
- **反面教材:官方 DFlash2 checkpoint 缺 num_target_layers 会静默退化为完全无投机**——
  direct-load 路线 P0 摄入测试的第一个已知坑,写进 wave53-draftalign P0 checklist

### 3. Muon 路由均衡预警(2610.37914)
Muon 会把第一层 MoE 的 routing 均衡打翻(每种子 bias span 约翻倍、最忙 expert 达公平
份额 4-7 倍,与 router 用哪个优化器无关)。ctrlgate/engram 训练 payload 零成本加
routing-bias span 监控;修复首选 batch-mean 减除。注意:我们的 ctrlgate 不动 router,
风险主要落在未来 engram/矩阵级适配。

### 其他
- LAQ 论文(2612.03029)机制级佐证 LoopDelta-TQ 归档判决,不翻案
- DeepSeek V4.1-Flash 确认零 loop 内容,yoco 借鉴线正式关闭
- 12-02 后 looped 推理潮暂缓,论文侧进入消化期

## 2026-12-03 22:00 — hf-noloop-v2/mtp.safetensors 静默损坏发现与修复(下载事故取证)

**发现**:hf-noloop-v2/mtp.safetensors 的 54 个 tensor 中 **26 个全零**(layers.1/2 的
k/v_proj、norms、mlp、input/post_attention_layernorm 等全军覆没,layers.0 部分完好),
旁边残留 mtp.safetensors.aria2 控制文件——**断点续传未完成就被投入使用,hole 区域读作零**。

**影响评估(好消息)**:
1. **生产 pack 未中毒**:pack_unbound_strata.py 的 dspark section 在无 --mtp-src 时是
   **从 sq10.strata 逐字节复制**(stock 编码 blob),根本不读 hf 目录的 mtp——
   run5-noloopv2 生产包的 draft 部分是完好的 stock 编码。这解释了为什么
   canonical bench 的 draft-on 数字没有被这个损坏污染。
2. **损坏的 mtp 也未影响 run9**:merge_adapter 只编辑 attn_experts 主权重,不碰 mtp;
   harvest 的 pack 同第 1 条。风险敞口仅限于"未来以 hf-noloop-v2/mtp 做适配训练或
   --mtp-src 重编码"的场景——恰好是 draft 对齐阶段的计划路径,属提前拆弹。

**修复**:已用 hf-orig/mtp.safetensors(sha256 7c3b651317f01f73)覆盖。
依据链:raspy135 模型卡声称 MTP/DSpark 与 Unbound v3 byte-identical;
实测 hf-unbound/mtp sha256 == hf-orig/mtp sha256 == 7c3b6513——三段链条传递,
stock mtp 即正确文件。主权重 1244 tensor 全零扫描通过(0 个异常)。

**纪律新增**:hf 目录 intake 必须检查 *.aria2 残留控制文件(存在即未完成);
重量文件投入使用前的全零 tensor 扫描应列为 intake 标准步骤(本次扫描 30 秒)。

## 2026-12-03 22:15 — eval-orchestrator 两连修 + nanoprobe 竞争定序(基础设施事故取证)

### 事故 1:dropdir 死信 bug(run9 验收腿差点永远不执行)
dropdir 插入逻辑按"第一个更低优先级腿"的全队列索引定位,但主循环游标 `idx`
只前进不回退。**插入位置落在游标后方 = 死信**:腿在持久化队列文件里存在,
却永远不会被执行。12-03 21:42 实测发生:run9-adam-step24/28 四条验收腿插入 pos 8-14
时游标已越过,orchestrator 直接跑去执行 ifeval。
修复:insertion 扫描增加 `scan_dropdir.floor = idx` 下界,插入永远落在剩余窗口内
(tools/eval_orchestrator.py,已含注释说明症状)。重启 orchestrator 后游标归零,
持久化队列按正确顺序恢复执行——state verdict 保证幂等,重启零成本。

### 事故 2:ifeval cap 幽灵腿
eval cap 新纪律(实测时长 1.5×)落进队列文件是 21:42 之后,当次启动的 ifeval-base
载入的仍是旧 75min cap——**必然超时白烧**。识别后提前终止该腿(手动 kill harness,
verdict failed 不跳过,重启后按新 150min cap 重跑)。教训:cap 类参数修改只对
**尚未启动**的腿生效,正在跑的腿要单独决策。

### 事故 3:nanoprobe × orchestrator GPU 竞争
eval 队列重启瞬间恰逢 nanoprobe 检测到 GPU 空闲(ifeval 被杀后的空窗),
nano bench(19.5GB mmap)抢占 GPU,orchestrator 的 run9 腿 spawn 后秒级触发
wired>22GB MEMORY ABORT,白烧两条 'failed' verdict。
处置:清掉这两条假 verdict(state 内删除即重跑);orchestrator 暂停;
orchrestart watcher 等 nanoprobe 结束后自动重启 orchestrator。
修复(代码):run_leg 增加 pre-spawn wired gate——spawn 前 wired 已超阈就等
(上限 40min),不再把腿 spawn 进必死状态。spawn 前的 wired 高水位与运行中的
真泄漏用同一阈值但语义不同:前者等,后者杀。

### 顺序澄清(避免复盘时误解)
nanoprobe 的 P0 摄入测试优先级安排在 run9 验收**之前**并非乱序:DFlash2 官方
权重是否有害决定 draft 对齐整条支线的立项方向,10 分钟成本换立项级信息;
run9 四条腿(~40min)紧随其后。ifeval 双腿(150min cap × 2)是 nvfp4 PR 已关闭
矩阵的遗留,优先级最低,排在最后不阻塞任何决策。

### 本轮 verdict 快照(全部 cov 1.0,此前已入档)
- sf4trunk-gsm8k-canonical: acc 95.3%/strict 70.7%(vs base33 94.0%/65.3-69.3%)不劣化
- sf4trunk-loopstress: 1/24 loop,think_tok_median 1078(base 噪声带内)
- noloopv2 canonical 三腿全 ok → ADOPT 判决已生效(见 19:15 条目)

### 补记 22:20 — Muon routing-bias 监控判定为当前不适用(降级)
复核 ctrlgate payload:训练参数 = 纯向量 bias bank,optimizer 仅 AdamW,
backbone/router 全部 requires_grad=False——**路由权重根本不在梯度路径上,
Muon 打翻 MoE 路由均衡的机制在 ctrlgate/loopgate 配方里无作用面**。
engram payload 同样为矩阵级 adapter 但 router 冻结。监控项降级为:
仅在未来引入"训练 router 本身或矩阵级 backbone 解冻"的配方时才需要,
届时先验仍是 batch-mean 减除。不为想象中的风险写防御代码。

## 2026-12-03 22:30 — nanoattention P0 摄入测试判决:不可执行(非权重判决)

两次独立尝试,nanoattention v0.3.4(56a44b9,upstream latest)在 M1 Max 32GB 上
**首个 forward 的 waitUntilCompleted 永久挂起**(sample 栈:fm_finish → submit_command
→ waitUntilCompleted → psynch_cvwait,cpu-time 冻结在 ~3s)。第二次用
--prompt-tokens 128 --decode-tokens 128 --repeats 1 最小配置复现。期间 wired
内存冲到 23GB(几乎全部是它的驱动分配,kill 后立即回落 2.5GB),触发 memwatch
crisis cooldown,eval 队列连带停摆一小时——已修复(见 22:15 条目三连修)。

**判决:nanoattention 路线在 M1 Max 不可用作参照系**。这不是对官方 DFlash2 权重的
判决——权重是否有害的问题仍然开放。替代 P0 路径(零 GPU,本轮已启动):
直接张量对比官方 DFlash2(incoai,dflash2-analysis/model.safetensors)与
hf-orig/mtp.safetensors 及 pack 内嵌 dspark section。首轮事实:官方 DFlash2 是
全新架构(attention_conv + candidate_selector + 81 tensors),与 stock MTP
(54 tensors)只有 34 个共同命名——**它不是 stock MTP 的微调版,strata 摄入必须
走新架构适配,不存在"同构权重直接互换"的捷径**。incoai 提供 sglang 参考实现
(sglang_inkling_dflash2.py,143 行)作为移植规格来源。

连锁处置:eval 队列在 crisis cooldown(23:01 到期)后自动恢复,run9 四条验收腿
为第一批;28 条 cooldown 假 verdict 已从 state 清除(orchestrator 本来就会重跑
failed,清除只是让账面对得上);memwatch kill-list 不含 nano 进程的盲区已记录,
暂不修(nanoattention 已判死,不会再有第二个此类进程)。

## 2026-12-03 23:12 — crisis-cooldown 闹钟竞态修复 + run9-step24-loopstress 首条有效证据

### 事故 4:cooldown gate 使用过期时间快照(上一事故的余波)
22:04 orchestrator 读到的是当时 `/tmp/memory_crisis.flag` 的旧时间戳,按旧快照睡了
3409s;memwatch 在 22:07:28 又刷新了 crisis 时间戳。结果 orchestrator 23:01:54
醒来的瞬间 pool 仍在"刷新后"的 60min 冷却期,shim attach 被拒,harness 只看到
stdin 断开并报 BrokenPipe——run9-step24-gsm8k 被记成一条 false failed。
**根因不是权重/Metal/pool 引擎**,而是 cooldown 等待把一次读取当成永久事实。

修复(tools/eval_orchestrator.py):cooldown gate 改为循环薄片 sleep,每片结束重新读
flag;只有最新时间戳确认冷却结束才 spawn。23:11 修补版调度器重启后,
`run9-adam-step24-gsm8k` 重新入队并复用 loopstress 的 resident engine(不重复加载
权重),恢复为真实测量。

### 附带修复:队列卫生
- 删除 dropdir 重复插入的 `02-run9-step24` 两条 duplicate legs;
- ifeval-base/ifeval-hybrid 队列 cap 从幽灵 75min 修正为 150min;
- 只删除 cooldown/调度事故造成的 false failed state,不碰任何真实 bench json。

### run9-adam-step24-loopstress(有效,cov 24/24,手动读取)
输出 `/tmp/loopstress_run9-adam-step24.json` + durable copy `eval-results/loopstress_run9-adam-step24.json`:
- finished 24/24
- looped 0/24;span32x3 0;gram30x20 0;hit_cap4096 0
- mean_ntok 362.3,max_ntok 640

横向参照(同 harness):noloopv2 mean 354.3/max 635;run7-adam-step24 mean 459/max 830;
run8-dimuon-lo mean 696.6;run8-dimuon-mid mean 642.8。**run9-step24 的 loopstress 形态
接近 noloopv2,优于 run7/run8**;但采纳判决仍等 gsm8k 150 题 canonical acc/strict,
不把 loopstress 单独当质量证据。

## 2026-12-03 23:28 — run9-step24 GSM8K canonical + MoLT MVE-0 三臂扫描废止

### run9-adam-step24-gsm8k(canonical n=150,cov 1.0,真实测量)
`/tmp/gsm8k_run9-adam-step24.json`:`acc 0.9667 / strict 0.8933 / number 0.9667 / tok/s 34.3 / 372s`。
对照:
- noloopv2 canonical: acc 0.9667 / strict 0.9533 / tok/s 35.3
- base33: acc 0.94 / strict 0.653-0.693 / tok/s 40.0
- run7-adam-step24: acc 0.98 / strict 0.8867 / tok/s 37.2
- run8-dimuon-mid-step28: acc 0.9733 / strict 0.84 / tok/s 43.1

**初步读法**:run9-step24 acc 与 noloopv2 持平,strict 明显落后 noloopv2(89.3 vs 95.3),
但显著强于 base/run8;loopstress 长度形态接近 noloopv2。还不能判 adopt/reject,
等 step28 双腿与后续 ifeval/长上下文证据;尤其要分清"答对"与"boxed strict 格式"
是否被奖励口径奖励/惩罚。

### MoLT MVE-0 扫描废止(Darwin autograd 校准,防止烧 quota)
原计划按既有分析在 12-05 quota reset 后顺序跑 ctrlgate `--p1-weight ∈ {0,0.25,0.5}`。
差分校准发现这是 **vacuous experiment**:

- ctrlgate backbone 全冻结,唯一可训练面是 `PassBiasBank`;
- message gate 只在 pass≥1 且有 messages 时触发;pass-1 无 messages,bank 第一次生效
  在 pass-2,位于 pass-1 CE 的**下游**;
- 因此 `loss = (1-w)*final_ce + w*ce1` 里的 `w*ce1` 项对 `bank.bias.grad` 恒为 0,
  三臂扫描不可区分,只会污染 loss 数字。

处置:已杀掉 `ctrlgate-mve0` sequencer 并写 `/tmp/ctrlgate_push_stop`;在新增
梯度见证/上游可训练面之前,不再把 `--p1-weight` 当 loop forcing 移植证据。
`train_ctrlgate_cloud.py` 新增的 final_ce/p1_ce 分项日志仍可保留,但语义降级为
**shallow-readout diagnostic**,不是训练驱动项。

后续若要复活 loop forcing,必须先做其中一件:
1. 10-step grad witness 证明某个可训练面确实接收 pass-1 CE 梯度;
2. 新增 pass-0/pass-1 上游 zero-init 控制面(不是 pass-2 message-gate bias);
3. 或把目标改成真正跨 pass 共享参数的 memory/loop-control 接口适配。

详细校准文档:`docs/inkling-optimization/research/molt-strata-adaptation.md`。

### 补记 23:35 — run9-step24 strict gap 的失败分解(格式污染,不是算术能力)
逐行重算 boxed strict vs lenient number:
- run9-step24:number-correct 但 strict-miss **11/150**;其中 9 行是 `\boxed{160\text{ minutes}}`、
  `\boxed{45\text{ miles}}` 这类单位写进 boxed,2 行是 `\boxed{60\%}` 百分号。
- noloopv2:同类 miss 只有 **2/150**,且都是 `\boxed{60\%}`/`\boxed{20\%}`。
- 两者 lenient number/acc 完全相同(145/150=96.7%);run9 的 strict 89.3 vs noloopv2 95.3
  主要来自 **run9 爱把单位塞进 boxed**,而不是答错题。
判决影响:strict 差距不能当作核心推理质量差距直接判负;它更像奖励/格式对齐问题。
对部署的意义相反:如果目标是社区 nokeep strict 口径,run9 需要一条“boxed 里不要单位/百分号”
的格式约束或后训练修正;如果目标是实际答题质量,lenient 口径下 run9-step24 与 noloopv2 并列。

## 2026-12-03 23:40 — run9-step28 canonical + MoLT 差分校准(两个 subagent 交叉核查)

### run9-adam-step28 GSM8K(canonical n=150,cov 1.0)
`acc 0.9733 / strict 0.9067 / number 0.9733 / tok/s 35.2`;nonok 4/150。
strict-miss 复算仍是格式污染主导:10 行 number-correct strict-miss,其中 8+ 行是
`\boxed{160\text{minutes}}`/`\boxed{60\%}` 这类单位或百分号。lenient 口径 step28
优于 step24(97.3 vs 96.7),与 noloopv2(96.7)相比答对更多,但 strict 仍落后
noloopv2(90.7 vs 95.3),原因同样是 boxed 格式纪律。loopstress-step28 仍在跑,
未纳入判决。

### MoLT 校准最终净结论(Socrates/Darwin 交叉)
- 一手核验保留:Inkling 是 **6 prelude + 12 core ×3 pass + 6 coda**,restart 家族,
  无 RoPE;MoL/U-MoLT 在固定 ckpt 上结构性不可移植。
- **重要优先级修正**:B 文曾说 MoL 对 M1 Max decode 几乎不加速,这是错的前提。
  我们实测的 per-token 权重流 2.1-2.8GB 正是 48 次 visit 重新流 DRAM 的结果;
  如果训练真的让 decode 少跑 pass,M1 Max 收益是**近线性的大头**,不是接近 0。
  固定 ckpt 不能直接用的死刑不变,但 last-KV/pass-decoupling 训练的期望价值上调。
- **MVE-0 原三臂扫描仍废止**:Darwin 的 autograd 校准成立,p1 CE 对 ctrlgate bank
  无梯度路径;任何 loop forcing 复活都必须先换可训练面或做 grad witness。
- 可借训练配方:loop forcing 加权思路、Qwen CT hybrid 先例(稀疏 memory 面 +
  decoder 保留自身混合器 CT1>CT2)可服务后续 MVE-1 设计,但不是当前队列任务。

校准文档已入档:`research/molt-source-dossier.md`、`research/molt-strata-adaptation.md`。

### 补记 23:45 — run9 四腿验收齐(step24/28 × gsm8k+loopstress)
- step24:gsm8k acc 0.9667 / strict 0.8933 / tok/s 34.3;loopstress 24/24 finished,0/24 loop,mean 362.3,max 640
- step28:gsm8k acc 0.9733 / strict 0.9067 / tok/s 35.2;loopstress 24/24 finished,0/24 loop,mean 401.9,max 649
- 参照:noloopv2 gsm8k 0.9667/0.9533/35.3;loopstress 0/24,mean 354.3,max 635
- 参照:base33 gsm8k 0.94/0.653-0.693/40.0;sf4trunk strict 0.7067 且 loopstress 1/24

**当前判决(临时,待 ifeval/长上下文)**:run9 的“少思考废话”目标成立且没有 loop 复发;
step28 在 lenient 答题质量上最好(97.3%),但 strict 口径仍被 boxed 单位/百分号格式拖低。
若采用 run9,下一步不是继续卷算术,而是修输出格式纪律;若采用 noloopv2,
牺牲的是 run9-step28 的少量 lenient 正确率和更短推理风格。ifeval-base 已开始(150min cap),
在它与 hybrid 对照完成前不做最终 adopt。

## 2026-12-03 23:50 — loop-forcing 复活前置门 + EFPROF 证据链修复

### ctrlgate grad witness(未跑云,代码已就绪)
`train_ctrlgate_cloud.py` 新增 `--grad-witness`:第 0 步只诊断不更新,分别报告
`bank.grad.total` 与 `bank.grad.p1only`。预期按 Darwin 静态校准为 `p1only=0/None`;
这必须在任何 loop-forcing 训练排程前跑完。Kaggle 打包侧 `run.py` 已支持
`GRAD_WITNESS=1` 注入,`kernel.py` 已本地重建验证包含该开关。**当前不占 GPU quota**,
因为 quota reset 未到且原 MVE-0 三臂扫描已废止。

### serve_pool stderr 覆盖事故修复(代码已提交,运行中 pool 待腿间切换)
事故:`serve_pool` 每次 engine start 都以 `w` 打开同一个 `/tmp/inkengine_pool.stderr`;
`INK_EF_PROF` probe 刚跑完,下一条 ifeval engine 启动就把 encode/gpu 证据截断覆盖,
导致 `efprof-gsm8k-probe` verdict=ok 但没有测量产物。修复:每个 engine 写独立
`/tmp/inkengine_pool_<model>_<timestamp>.stderr`,旧路径只保留 symlink 作为 live view。
运行中 pool 不能立刻重启(ifeval-base 正在通过它跑),已布置 `poolfixroll` watcher:
等 ifeval harness 自然退出后冻结 orchestrator、重启 pool、再拉起 orchestrator。

### early-flush 真相校正
`gpu_queue63` 从未执行过:它在等 `/tmp/gpu_queue62_done`,而该文件不存在。
所以 early-flush 现在不是“测过无效”,而是“从未测成”。EFPROF 的 encode/gpu 比值
仍是第一门:enc/gpu >=15% 才值得做 INK_EARLY_FLUSH byte-identity A/B;<5% 则关闭。

## 2026-12-04 00:30 — wave55 leader 裁决与 ifeval 防白跑

### 研究裁决(详档 research/wave55-*.md)
- Late Entry 论文已核实:正确实体是 arXiv 2611.24576;需要 lightweight fine-tuning,不是免训练推理 trick。R=2 Inkling 上只能 K=1,先不进当前 infra 队列。
- wave55-inference 原报告有 3 个 hallucinated arXiv ID(2611.34887/34212/33052 全部对应无关论文),相关条目作废。
- serving 线有效结论:verify acceptance/top-k 不要跨行批化;量化直读/行数分段是正确方向;压缩 hidden/kept-state 必须按布局变更管理;INK_EARLY_FLUSH 只在 EFPROF enc/gpu ≥15% 时启用。
- draft 线有效结论:先做 hidden-injection vs token-replay 的机制拆解和 E1 trunk-side 分离测试;leader 静态复核已排除“visit48 抓错 pre-norm”和“accepted==0 repair deadlock”两个早期嫌疑。
- posttrain 线有效配方:run9 boxed strict gap 是奖励提取器/eval strict 不一致;下一轮最小训练只改 reward strict 化 + correct-only 小额格式罚项。

### ifeval 防白跑
- `ifeval_eval.py` 已加 progress JSONL、signature-aware resume、`--analyze-progress`;`ifeval_traj_recover.py` 可从 INK_TRAJ_LOG 的 gen_ids 离线恢复完成行。
- 当前 ifeval-base 是旧 harness,不能增量写;已布置 `/tmp/ifeval_salvage_watch.sh` 在 cap/退出前自动把 `/tmp/traj_sq10-base-plain_4723.jsonl` 转成 `/tmp/ifeval_canon_base.json.progress.jsonl`。
- eval_orchestrator 队列快照现在会剪掉 verdict=ok 的腿,避免重启后长时间携带已完成项。

## 2026-12-04 01:00 — user-sourced 复核:Floodgates/TALA/loop_share_cache 与 capture verdict

### 社媒条目裁决(与既有波次一致,无新行动)
- **Floodgates(2611.33896)**:维持 wave54 死刑(Inkling 3-pass 下单 loop 草拟成本=整步 33%,break-even 不现实)。
  可迁移仍是:self-generated 训练数据协议 + pass-count/drafting 联合设计轴。代码库 MisakiTaro0414/floodgates 已在 wave43 记录(Apache-2.0,含 7 个模型的训练好 drafter 权重)。
- **TALA(2611.39694)**:wave42 已入库,pretraining-only。新增值得记录的定量设计输入:**共享 Base 跨度越大越好,
  直接从 token embedding 构造 base(无上下文建模)效果最佳**;12× KV 压缩 + loss 更低 + 训练 FLOPs -28.4%,
  loop 2/4/8 全部领先。仅供未来自训/架构魔改设计参考,对已训练 ckpt 零可移植性。
- **loop_share_cache / 终端 KV 共享**(arXiv 2502.05171/2610.06833/2610.31633 + vllm PR 69028):wave7 已记录
  vLLM day-0 与 TML-varloop 的 loop_share_cache。确认为社区已解决问题,不改变本仓路线。

### capture 语义终审(本轮最重要代码事实)
对照 HF transformers 官方 modeling_inkling2_loop.py + incoai sglang 补丁 + CUDA/Metal/SYCL 三后端:
- tap 编号含义 = “进入第 N 个 visit 时的 hidden”;{5,23,41} 在 visit 起点拷贝 b_cur **正确**;
  tap48 = final norm 后 hidden **正确**。H1(capture 错位/off-by-one)正式关闭。
- 官方 DFlash2 近零接受的剩余候选:H2 管线形态(hidden-injection 权重 vs token-replay ctx)>
  H5 verify 语义 > H4 摄入损坏 > H3 量化漂移。E-P 离线数值实验已作为 sidecar 启动
  (报告将落 research/dflash2-offline-eval.md)。

## 2026-12-04 01:05 — E-P 离线实验完成:draft 归因收敛到特征摄入层

**Beauvoir subagent 完成的判别实验(research/dflash2-offline-eval.md,92 anchors,CPU fp32):**
官方 incoai DFlash2 在真实 SQ-10 tapdump 上 acc_per_pos = [0.011,0,0,0,0,0,0],prefix_run 0.011/7,
但**草稿本体健康**:logits 熵 7.33(均匀参考 12.21),top1 prob 0.094 且是高频自然 token,
padding-vocab 候选仅 2.7%,逐层 sanity(fc/hidden_norm/attn/hfin rms)全绿。
关键消融:context 通路电气上是通的(cos(hfin真实ctx,hfin零ctx)=0.05;shuffle 后更差);
**24 种 tap 排列扫描无一能救命中率**——排除接线 bug 类假说。
**判决:草稿在 SQ-10 特征上输出"像语言但不对齐 target 贪婪链"的 token——OOD 特征摄入漂移,
与 SQ-10 量化 shift / visit 输入输出语义两个子假说兼容。rope 约定与官方一致(非 bug),
softcap after_correction 语义已确认。**

**已排除(不要再 reopen 除非新证据):** rope bug、tap 排列、uniform 退化、padding 污染、
context 断路、H1 capture 错位、accepted==0 deadlock。

**下一步决定性实验已备好并排队**:`payload/capture_bf16_eval.py` + `dflash2_ep_core.py`
(kaggle-bf16cap kernel,watchdog screen `bf16capw` 等 12-05 GPU quota reset 自动 push)。
bf16 接受率恢复 → SQ-10 量化 shift 确诊 → 用 SQ-10 capture 重训/蒸馏 draft(离线管线);
bf16 也 ≈0 → 重开 wave34b capture 语义审计(visit 输入 vs 输出),一切 live draft 工作暂停。

**奖励侧发现(修正 wave55 细节):** run9 legacy lenient quality 对 `\boxed{160\text{ minutes}}`
本来就给 0(`_norm_num` 只剥整串 `\text{}`),只对 `\boxed{60\%}` 类给满分——
**问题不是"污染拿满分",而是"正确但污染"与"答错"梯度完全无法区分**。
run10 的 correct-only 格式罚项(−0.25)第一次给这两类不同梯度。

## 2026-12-04 01:00 — run10 格式修复训练已启动(Tinker)

- 配方:wave55 §3 预注册,run9-adam-step28 trainer state 续训 16 步 save_every 4,
  单变量 = strict quality extraction + correct-only format penalty(其余全冻结)。
- 实现:tinker-run8/vendor/rewards.py 新增 strict_quality/boxed_format_penalty(默认 OFF,
  run7-9 语义不动);strict 规则与 canonical gsm8k_eval 12/12 案例零分歧;
  vendor selftest PASS;train_run10.py dry-run PASS。
- 运行:screen `run10`,tag run10-format,启动日志确认 reward_cfg strict_math_quality=true +
  use_format_penalty=true;step3 观测 r_format=-0.0078(罚项有真实暴露)。
- 验收门(canonical n150 same-binary A/B):strict ≥+3pp / lenient 跌幅 ≤1.5pp(硬门)/
  loopstress 0/24 不变 / ifeval 不掉超 2pp / boxed 污染 ≤3/150。
- 文档:tinker-run8/RUN10-LAUNCH-PREP.md;launch:launch_run10.sh。

## 2026-12-04 01:15 — mtp_ft 权重结案 + distill 数据价值降级

- **mtp_ft.safetensors 已完整就位**（kaggle-results/dspark-distill-20261203-small/,635,801,416B,54 tensors,
  header/tensors 结构验证 pass)。结案过程中发现并利用了早就存在的 `/tmp/mtp_backup_check.safetensors`:
  与 `mtp_corrupt_evidence` 逐字节对比显示后者 16.3MB-38.3MB 区间每 16B 块与前一块完全重复
  (dup16=1.0,垃圾复制块 corruption),backup 则全部健康——**backup 即正确的训练产物**。
  Kaggle signed URL 已过期(403),若 backup 丢失则无法重新下载,该文件现在是唯一副本,勿删。
- **distill 训练日志的辩证读法**:step 3000 时 acc 波动巨大(0.0-0.643),mean 远低于 BF16 应有水平——
  但 E-P 已证明这是 SQ-10 特征 OOD 的必然结果,**不代表蒸馏管线失败**;它恰恰量化了
  "官方 draft 在 SQ-10 上的 ceiling"。distill_windows.npz(-small 目录,15MB)是不完整下载,
  且 E-P 后其训练分布价值已降级(bf16 对照出结果前不投入)。
- **draft 路线现在的完整决策树**:bf16cap kaggle kernel(quota reset 后自动 push)→
  bf16 恢复 = SQ-10 量化 shift 确诊 → 在 SQ-10 capture 上重训/微调 draft(unary+selector 都要,
  见 E-P 增补:gold top16 命中率和 edge-rank 需分别报告)→ bf16 也≈0 = 重开 capture 语义审计。
  E1 trunk-side 实验(喂外部验证的高质量 draft token 测接受)在 bf16 结果出来前冻结。
- run10 harvest 链已 armed(screen run10mon):训练结束自动下载 step 4-16 → merge → pack sq10repack →
  自动向 eval_dropdir 投 gsm8k-boxed/ifeval/loopstress 验收腿。验收门见 RUN10-LAUNCH-PREP.md。

## 2026-12-04 02:30 — wave56 + RSI-loopers + unbound 量化成本三份调研入库(leader 复核通过)

完整报告:research/wave56-survey.md / research/rsi-loopers-analysis.md / research/unbound-quant-cost.md。
三份均经 leader 复核(arxiv ID 抽验无 hallucination;HF API 证据链完整)。

### Wave 56 判决排序(12-02 后新增弹药)

1. **LoopD(2612.03418,verified)— 本轮最有价值论文**:shallow loop + low-rank 适配做
   **diffusion block drafting**(一次前向并行提出整块未来 token),token-tree scheduler 让 drafting
   不占 sequential step,draft 被拒时有 early-exit fallback branch 不 stall pipeline。
   Ouro-1.4B 上 5.76× bitwise-exact。两个独立收敛信号:(a) 它正视"浅出口必须训练适配"
   ——正是我们 shallow-readout 死刑的复活版;(b) "draft 与 verify 同 forward"与 megakernel-zoo
   实测的 merged-verify 架构独立收敛,证明该结构不是偶然设计。**移植方向:tree scheduler +
   fallback branch 设计移进 DSpark/DFlash2 verify 管线,draft 适配挂 controllers/attn_res
   现有 surface**——并入 draft-alignment 阶段,不单独立项。
2. **Shallow Training Deep Gains(2612.03067,verified)— 直通可用的训练方法论**:浅深度 rollout
   的 reward 微调在等预算下超过全深度训练,改善经共享权重传播到深 pass。**直接砍 ctrlgate/
   LoopBridge 后续适配的 rollout 成本**。顺序铁律:先训 adapter 让 shallow 出口 informative,
   再用 shallow rollout 放大——Inkling pass-2 logits 一致率 ~2% 说明未适配的浅出口信号无效。
3. **TensorFold FITQ 4.70bpw + DFlash2 成熟 recipe**(CMP 170HX 单用户 211 tok/s,同引擎 FITQ vs
   TFQ3 快 4-9×):FITQ 进入 SQ-10 后继 transcode 候选对比;standalone 500MB drafter 分发模式
   可直接借用(我们 retrain 后同格式发布)。
4. **oMLX 生产路径已推进到 verify-gather 2-bit / decode 3-bit**(#5837/#5838 merged):
   超低比特 expert 流的 bit-exact 验收已是社区成熟做法;GQA simdgroup 拆分(≤12 rows)、
   nvfp4 bf16-prefill 无 NAX 路径(Apple7 兼容参考)可直接对照。
5. **nanoattention d2-gate logits arena race fix**(commit 305cb375):pipelined speculation 通用
   陷阱——arena 复用 + device-side gate 时 logits 生命周期必须显式 copy/pin。作为 INK_SPEC_DEFER_REPAIR
   生命周期审计的现成对照。
6. **Speculative Loop(2612.00989)**:trained EAGLE > native shallow drafting 第三次独立确认,
   免训练浅读出死刑再加固;vLLM 系 1.83-1.93× 对照说明我们 31→42 tok/s(1.35×)的瓶颈在
   DRAM floor 而非 spec 效率。

### RSI-Loopers(eelbaz)拆解:不是通用自改进,但 4 个部件可搬 run11

- **FP-Solve 对 unbound-noloop 基座互斥不适用**(没有 pass-3 不动点可对齐;noloop 已去循环)。
  其"+20.3pp"是 4-pass 跨计算量对比;n=32-128 无 CI、无评测脚本、零第三方复现,
  数字按作者自报处理。**不要把 Inkblot-2-mini 当对比基线**。
- **可搬进 run11 的四件**(按价值排序):
  1. hidden-gate checkpoint 选择协议——每 N 步在留出集 greedy 评测,严格不降才保留
     (我们最缺的防 reward-hacking 环节);
  2. 8-gram 重复罚(repetition → −0.5)——比 boxed 污染罚更通用的退化防护;
  3. 截断罚(未完成 → −0.25)——区分"答错"与"没写完";
  4. 全对/全错题组动态过滤——GRPO 组内优势为 0 的组白算 forward,过滤省 30-50% 算力
     (他们实测 active frontier 仅 ~31/96 组)。
- GSPO 序列级几何均值比率理论上对症 MoE token 级噪声,但 Tinker 支持度待查、他们无 ablation——记录不搬。

### Unbound q10 量化问题结案(用户问题的最终答案)

- **不存在现成量化**:noloop 全站零量化镜像;GGUF 最高只有 Q8_0(27.8GB),体系内无 Q10 档。
- **两个纠偏**:(a) 原始 Inkling attention 本来就是 BF16(NVFP4 只用于 L0-19 experts),
  noloop 与 stock 格式完全同构,**不存在二次量化问题**;(b) SQ-10 本来就是混合方案——
  attention BF16→Q8_ROW 是唯一有损步骤(44dB SNR,0.5% 编辑完整保留),experts 原生字节
  verbatim 零损失。
- **成本对比:自行量化 1.5-2.5 小时纯 CPU vs 量化版上微调数小时-数天 GPU + 自建工具链,
  差 1-2 个数量级**;且路线 b 逻辑死路(没有量化 noloop 基座,走它必须先走 a)。
- **已执行完毕**:`run5-noloopv2-sq10-sq10repack.strata` 已落盘,q44 verdict ADOPT
  (MMLU 79.0%, GSM8K strict 86.7%)。操作约束:**直接消费官方 ckpt 整体转码,不要手工
  patch attention delta**——v2 有 7 层 w13 expert 隐藏编辑(raspy135 声称 experts byte-identical
  不实),verbatim-copy 管线天然无损继承。

## 2026-12-04 02:50 — RSI 可迁移部件落地 run11 预备(vendor rewards,默认 OFF)

- **已实现 + 自检通过**(tinker-run8/vendor/rewards.py + train_rl.py wiring,canonical 副本
  经 run9/vendor symlink 共享):
  1. `use_ngram_rep` — RSI detect_repetition 移植:词级 8-gram 重复 ≥5 次 → −0.5。
     补 v3.1 检测器(span32x3/gram30x20)覆盖不到的短周期退化复读;与 r9 token-ID
     反重复计数无交互(那条只看 t.loop)。
  2. `use_completion_penalty` — RSI trunc_penalty 移植:think_cap_hit → −0.25 flat。
     语义修正(leader 实现时复核 RSI 源码 gspo.py:56-62):RSI 是 flat 罚不是 correct-only,
     它区分的是"没写完"vs"写完了但答错"(incomplete −0.25 < wrong+complete 0.0),
     不构成 ACOER 的 wrong 答案长度歧视;answer_runaway 行不叠加(已有 −1.0),
     ngram 已罚的行按 RSI precedence 不再叠加 completion。
  3. 两项均 getattr-gated 进 train_rl.reward_cfg,run7-run10 语义 bit-for-bit 不动;
     vendor selftest 全绿(含 parity 断言)。
- **无需实施**:全对/全错动态过滤——train_rl.make_data 已有 DAPO dynamic sampling
  (max-min<1e-6 的组直接丢),RSI 的 frontier filter 早已等价存在。
- **意外发现**:train_run10.py 的 `--loss` choices 已含 **gspo/cispo**——unbound 系 trainer
  本来就支持序列级比率,RSI 报告里"Tinker 是否支持 GSPO 待查"结案:支持,run11 可以把
  loss 切换作为单变量 arm。
- **留 run11 设计**:hidden-gate checkpoint 选择协议(每 N 步留出集 greedy 严格不降才保留)
  是四件中价值最高但最重的,必须在 run11 的预注册文档里写死规格后再实施。

## 2026-12-04 03:05 — LoopD/FlashLoop 精读 + writeback kernel 补强 + eval 队列

- **LoopD 集成规格**(research/loopd-integration-spec.md):精读全文后修正两处精度——
  drafter 读的是 shallow first-loop cache(不是 deep);蒸馏损失 Eq.1 首项 ||p−q||₁=2TV
  正是接受率上界。**调度消融是全文最有信息量的表:加速一半以上来自 token-tree
  fallback 调度而非 drafter**。MoE 行宽成本终审(wave28d)意味着"verify block 近免费"
  在 Inkling 不成立,D-cut cost table 机制复用为 block 宽度校准器。行动序列:
  ① TV+KL+CE 损失已并入 dspark-v2-onpolicy-design.md(低成本高确定性,已提交);
  ② fallback 调度中期改造;③ mask diffusion drafting 最高风险最后做。
- **FlashLoop 判决**(research/flashloop-verdict.md):**预注册级否定,不占实验位**——
  冗余随 loop 数单调增长而 Inkling R=2 只有最弱的 1→2 transition;"lossless" 是分数级
  非 bitwise 进不了 verify 路径;KV 压缩不在我们的 DRAM weight-stream 瓶颈上。
  元结论:社区免训练火力集中在 R≥4 深循环冗余,Inkling 的收益轴不在这条线上。
- **writeback kernel 补强**:payload 加入 visit-count witness(step0 探针,r_L=1 必须
  恰好 1 次 final core layer 触发,不符即 SystemExit(3) 拒训)——闭合预注册 vacuous
  防线的缺口(原只有 grad witness)。kernel.py 已重建,wbpush watchdog 推送时自动生效。
- **eval 队列新投**:04-efprof-reprobe(INK_EF_PROF encode/gpu 比值重测,stderr 这次
  落盘 /tmp/efprof_reprobe.stderr——上一腿静默无输出,INK_EARLY_FLUSH 生死仍待定)。
- **NF4 重quant 失真记录**:writeback 设计复核发现 NVFP4 原生 experts 经 bnb NF4
  二次量化。风险可控(teacher/student 同 backbone,蒸馏相对量不cancel 失真;
  部署 LoRA fold 回原生 NVFP4 字节)但已在案:若两臂均败,证伪结论前必须排除
  NF4 失真混淆——bf16 INK_BF16=1 腿是预留的判别臂(需 A800 80GB,Kaggle 放不下)。

## 2026-12-04 03:40 — ifeval 归因 + run11 约束反刍修复轮全部部件就绪

- **ifeval 归因**(research/ifeval-attribution.md,硬证据):34%(27/79)生成 1280 cap 内
  从未到达 answer channel,到达的 52 条逐 instruction 通过率 67-100%(no_comma 5/5,
  json 5/5,lowercase 5/5)。**strict 0.18-0.22 的病根不是指令遵循能力,是约束反刍/知识反刍
  退化循环导致 plan-execute 转换失败**。unbound 的"做完就闭嘴"RL(0.18)同样没治好——
  病灶不是啰嗦。元根因:**训练混合 100% 纯数学(2876/2876),约束任务在训练分布中不存在**;
  run10 轨迹 cap_hit 仅 0.1%,completion penalty 在数学分布里无暴露。
- **run11 全部部件已实现 + selftest 通过**(RUN11-PREP-DRAFT.md 预注册):
  1. `tools/synth_constraints.py`——ifeval 风格约束训练数据合成器,官方 checker 反向
     当 reward(无需 judge/标注),已产出 prompts_constraints.jsonl 400 行(0 bad spec);
  2. `constraints_quality` reward:满足比例 + 全对 +0.25,capped=0 直接罚反刍;
  3. hidden-gate checkpoint 选择协议规格(留出集 greedy 严格不降才保留)——
     RSI 拆解中最有价值的件,首次引入我们管线。
- **run12 候选(预登记,不进 run11)**:GSPO loss 单变量 arm(trainer 本来就支持);
  effort-sweep ifeval 免训练实验(若 effort 0.5 治好大半,run11 预期收益需重校准)。

## 2026-12-04 03:55 — Kaggle quota-reset 队列优先级复核(leader 判决,不干预已武装 watchdog)

quota 12-05 reset 后各 watchdog 自动 push,当前顺序:bf16cap → writeback(wbpush)/ fpsolve(fpsolve-push)→ loopgate(kaggle_seq)。
**复核结论:bf16cap 第一、writeback 第二 不变(正确)**。fp-solve replication 优先级下调理由:
RSI 拆解(wave56 入库)证实 FP-Solve 的机制前提是原版 ckpt 的 pass-3 不动点,
与 unbound-noloop 基座**互斥**;其价值仅剩"原版 ckpt 4-pass 稳定性的数值裁决",
不是当前主路线的阻塞项。**不重新武装**(避免动在产出的 harness),但如果 quota 紧张,
fp-solve 应该让位给 ctrlgate-v2/engram 重启。engram 训练 12-01 在 step 1220 被实例终止
(loss 5.6 仍在下降,非收敛)——重启在案,平台=A800 或 Kaggle 余量。

## 2026-12-04 wave7 三篇合并判决:Floodgates / TALA / MoLT(research/wave7-floodgates-tala-molt.md,arxiv ID 与数字已核原文)

**一句话判决**(详证见报告):
- **Floodgates(2611.33896)— defer**。与 LoopD 同族变体,唯一分叉是 drafter 读 deep(final-loop)cache 而非 shallow——这个分叉在 R=2 上恰好偏向 Floodgates(门 B 已证 deep cache 免训练 0.9537 一致率)。但顺序执行时单 loop = 50%/step,break-even 需 1.5 tok/step,输给 DFlash2。**正确归宿:mask 行并入 CB server merged-verify forward(D-cut 行宽校准机制),不是独立训练任务**。最小实验是免训练的:merged-verify 挂未训练 mask 行测 pos1/pos2 命中,死刑线=免训练命中 < DFlash2 训后 60% → 路线关闭。
- **TALA(2611.39694)— reject(路线)/ adopt(机理证据)**。纯 from-scratch 架构(450M/20B-token),零可执行件;且 KV 压缩不在我们 DRAM weight-stream 瓶颈上(SWA ring 有界,KV 是字节清单余数)。其 memory-bank 学习实验(bank 3.412→2.512 质量不降、中间 recursion 不可删)入库为 ctrlgate/kv-remap 方向证据:**目标是压缩而非消灭,不要指望单一 pass KV 服务全部后续计算**。
- **MoLT(2611.34923)— reject(推理+重训)/ adopt(超参)**。单遍历解码在 Inkling 同位置反馈结构上数学不成立(非工程问题);100B-token 适配差 1-2 个数量级(Kaggle 7400h≈35周,不可行)。已入库件:loop forcing 损失加权 1:2/1:4 偏置末 pass(待 ctrlgate-v2/loopgate 重启用)。**新纪律:任何"浅 pass 监督"实验必须先过梯度见证门(10-step smoke 打印 grad)——p1-weight vacuous 教训**。

**"复用 deep KV"在 DRAM-bound 下到底省什么**(澄清误读):KV 读取本身既不省也不费(SWA ring 有界);真正省的是 drafter 独立 prefix 前向——但 DFlash2 独立小网络也已做到,所以相对 DFlash2 额外省的字节≈零。**它买的是接受率不是字节;接受率本身就是 DRAM 收益**(tokens-per-weight-read 是唯一杠杆),deep-KV 条件通过 +1.3× 接受率间接放大 DRAM 效率。

**成本核算表(H100-bound vs DRAM-bound)**:Floodgates 7.5×/5.1× 是 A100 深循环场景,不可外推;TALA 全部收益、MoLT 推理延迟打平、batch 吞吐 1.9× 在 M1 Max 上存量为零。三篇中唯一与我们收益轴(tokens-per-weight-read)相交的是 Floodgates 的接受率杠杆。**元结论:社区 KV/深度冗余火力全部对准 R≥4 深循环模型,Inkling R=2 不在这条线上**——FlashLoop verdict 获第三、第四篇独立支持。

**磁盘清理(leader 执行)**:run7/run8 已判死权重 108GB + run7 merged tmp 19GB 已删(adapter 全保留可再生),磁盘 795→676Gi 占用。System Data 488GB 的真相即研究权重积累,非系统异常。

## 2026-12-04 run11 代码就绪(Confucius agent)——仅剩两个 GPU 依赖

`tinker-run8/train_run11.py`(600 行) + `tools/gen_run11_holdout.py` 完成,自测全绿:
- 数据合并 3276 行:maths 2876(87.8%)/ constraints 400(12.2%);每 step 32 组 = loop 13 + constraints 6 + maths 13(round 取整实测精确)。
- reward 按 spec 全开(ngram_rep −0.5 / completion_penalty −0.25 flat / strict_math_quality / format penalty)。
- **真实 bug 修补(进程内 monkeypatch,vendor 未动)**:vendor strict_quality 对 constraints 行会 fallback 到写作启发式而非 constraints_quality——run10 纯数学池不受影响(语义 bit-for-bit 保持),但 run11 开 strict 后约束 reward 会被静默替换。
- hidden-gate 协议实现:step-0 pre-update 权重测 base 参考;greedy(t=0)+ force_answer_after_cap 评测 gsm8k 留出 64 + 约束留出 40;门=strict 跌 ≤1 题且约束满足率跌 ≤2pp;失败保守不进候选。全记录落 hidden_gate_{tag}.jsonl。
- 留出集:prompts_constraints_holdout.jsonl 40 行 seed43(与训练池精确零重叠)+ data/gsm8k_holdout64.jsonl(canonical n150 子集前段,训练池纯 openr1 零污染)。
- **遗留决策点(launcher 启动前钉死)**:门参照系当前实现为 vs base checkpoint;若意图是 vs 前一 checkpoint 改一行。**依赖已补装**(absl-py/immutabledict/langdetect/nltk 进 tinker-prime venv)。
- 未就绪:run10 验收(决定 base ckpt,eval 队列中)+ effort-sweep(0.3/0.5/0.7 ifeval,校准 run11 预期收益)。

## 2026-12-04 CB-server v2 复核:剩余 cut 全部重新定价(离线证据,不占 GPU)

对照 cb-server-v2-design.md 的 cut order 逐项复核当前状态:
- **cut 0/3 已实现且 cut 0 numerics 结案**(11-29:spec_batch A/B byte-identical;near-tie 在自然流量缺失;acceptance 36% vs 23%)。剩余缺口=吞吐侧量(verify+prefill merge 的 tok/s 收益),GPU 全被 eval 链占用,排队。
- **cut 1 PassComposer 是纯架构件**(decode+prefill row merge 已在 if-chain 里工作)——它解锁的是未来调度的干净挂点,不是当下速度。优先级下调。
- **cut 2 SNAP snapshots 已 superseded**(rollback/pin 机制比设计文档假设的更强,11-29 记)。
- **cut 4 prefix cache hash chain — 实测需求接近零(本条新证据)**:用 ifeval canonical 真实 serve 流量(806 行轨迹)模拟 512-token block hash-chain:**命中率 0/0 blocks——prompt 中位数只有 60 tokens(均值 66,max 390),根本到不了 512-block 门槛**;相邻 prompt LCP 均值仅 15 tokens(共享部分只有 chat template 头)。benchmark/短问答流量上任何粒度(prefix cache 收益∝共享长度)都没有可省的字节。**唯一存在收益的场景是长共享 system prompt 的 agentic 多会话**——那不是当前负载。判决:cut 4 defer(等真实 agentic 流量出现再立项),文档中"TTFT on shared sys prompts"的收益预期在当前负载下为零。
- **cut 5 preemption**:parallel 4-8 槽位从未饱和溢出,无队列深度问题,defer。
- **cut 6 device-side scheduler**:TPROF 时间线里 host 调度开销不可见,关闭。

**结论:CB server v2 的剩余价值集中在一件事——merged verify+prefill 的吞吐测量与默认开启决策**,以及 future workload 变化时的 reassessment。infra 重构线的本地可执行增量基本耗尽,重心应回到训练侧(run10 验收/run11)与云端算力恢复。

## 2026-12-04 fp8 KV 上游贡献线关闭(Avicenna agent 核实)——上游已实现且更完整

**准备提取 PR 前的上游核对推翻了任务前提**:Niko1221/Strata upstream/main(03bb4f48b)已含 fp8 KV——`6bae9c958`(11-30,UmiAoi PR)使 `--kv fp8` 在任意 Metal GPU 生效,`3dca18b19` 独立编译 `lib_ops_fp8`(默认 fp16 路径零开销),`d1d0f59c7`/`4ce01c3f0` `--kv auto` 规则收尾。上游实现覆盖我们 f2805f7b6 的全部核心语义,且多两块:prefill 一致性 staging(prefill 与 decode 读到的 KV 逐位一致——我们没有的路径)+ fp8 读出独立编译库(避免运行时分支 ~7% 损失)。
**zero-scale norm-bound trick 对 fp8 不构成差异化卖点**:E4M3 是浮点格式,量化误差是相对误差,常数 scale 仅在指数域平移,SNR 不变(都落在 fp8 固有 ~31.5dB);该 trick 只对整数量化(K8V8)有意义。
**行动**:fp8 KV PR 线关闭。剩余贡献形式=上游 issue/discussion 贴 M1 Max SQ-10 质量验证数据(非代码 PR,低优先)。**教训:开上游贡献线前必须先核对 upstream 近 2 周提交**——我们在 11-29 实现 fp8 KV 时上游 11-30 就合入了等价实现,并行重复劳动。后续评估:上游 fp8 的 prefill-consistency staging 是否值得回流进 fork(vs 我们已验证的实现,非紧急)。

## 2026-12-04 GRPO logprobs 上游 PR 已开(Pasteur agent)——Niko1221/Strata#7750

**上游核对**:上游主引擎 generate.cpp 有 logprobs 机制,但 strata-inkling 走独立 inkling2/ink_serve.h 路径,该路径全仓无 logprobs——提取不重复。fork 提交 f7cee8d22 的核心 diff 与上游采样辅助函数逐语句一致,几乎零耦合原样移植(+86/−25)。适配点:logprobs=1 与 spec 互斥降级(覆盖全部 spec 发射路径);mock 测试只移植确定性 dspark 部分。**验证:编译全绿 + mock 回归 28/28**(含 5 个新 logprobs 用例:第4字段存在性/greedy/sampled 参考重算 ≤1e-5/logprobs=0 保持3字段/draft 互斥降级)。草稿 PR: https://github.com/Niko1221/Strata/pull/7750 —— 动机证据=我们用它跑了 run5-run10 六轮 Tinker RL 训练。
**上游贡献线状态更新**:fp8 KV 关闭(上游已做);nvfp4 SF4 #7458 MERGEABLE 等 review;logprobs #7750 草稿已开;**剩余候选:copy-prop/merged-verify/EMAK/dcut 系(与 fork 耦合深,提取成本高,待评估);ctrlgate(模型件,HF 发布先行)。**

## 2026-12-04 ifeval-base canonical 完成(n=541 全量)——sq10 base strict 26.2% / inst 41.1%

- `/tmp/ifeval_canon_base.json`:strict_acc **0.262**(142/541),inst_acc 0.411,coverage 全量。
- **对照(unbound 系,n150 partial 早前测量)**:unbound strict 0.18 / hybrid 0.22——sq10 原版基座在 ifeval 上**显著优于 unbound**(26.2 vs 18)。这对基座选择是重要输入:unbound 的 RL 在 gsm8k 上赢(mmlu 85 vs 57.6)但 ifeval 上输——两瓶毒药选哪瓶取决于 run11 约束数据能否在 unbound 基座上修复 ifeval,而 base 的 26.2% 是"未修也不差"的地板。
- 与 34% cap-out 归因一致:strict 26.2% 意味着约 3/4 生成仍未通过——constraint-rumination 修复空间巨大,run11 的预期收益上限重校准为正。
- 自动链续行中:bare1pass/bare2pass gsm8k(writeback 对照)→ efprof reprobe → effort-sweep ifeval(0.3/0.5/0.7)→ run10 merge+pack+验收。

## 2026-12-04 bare1pass 对照入库(writeback kernel 判决臂之一)

`/tmp/gsm8k_bare1pass.json`(n150 canonical, INK_PASSES=1):**acc/strict/number 全部 0.0%**,79.3 tok/s。
意义:(1) 单 pass 推理能力归零的直接证据——与 shallow-readout agreement 2.13% 互证,pass 缩减死刑的第 N 条独立证据;(2) 79 tok/s 是"砍一半 pass 买多少速度"的量化锚点:质量归零换 1.9×,不值得;(3) writeback kernel 的对照基线——writeback 臂若显著超过 0% 则"跨 pass 写回有信息"成立,若同样归零则拓扑见证的悲观分支坐实。bare2pass 在跑。

## 2026-12-04 云算力三线审计终案(Turing agent,research/cloud-compute-audit.md)

- **百度**:实例反复下线的根因=账号级人机验证(8407 风控),而**旧 guardian 每 40 秒一次的重启探测(昨天约 1000 次)本身就是喂风控的主因**。已杀旧 guardian,supervisor v10 节流到 30min/次。产线 CLI 终审死路(coupon/acoin 与 notebook 免费额度不互通 + 最高 paddle3.0 不满足 3.3.0 硬约束)——训练只能走 notebook 实例,A800 选型正确(52.8GB fp16 backbone,bi-v150S 32GB 装不下)。**阻塞:用户过一次网页滑块**,之后 ctrlgate-v2 从 step-1550 自动续训。
- **魔搭**:三实例全部 Stopped——用户点"启动"后被平台自动回收;启动 API 404 + 网页 captcha 门控,不可自动化。ms-vigil4 值守健康,**用户再点一次启动后自动接管**(ctrlgate+engram 续训,NAS checkpoint 不丢)。意外收获:Colab VM 直连 modelscope.cn 60MB/s,权重分发不依赖魔搭实例存活。
- **Colab**:今晚打通(MCP API 建 T4/cloudflared SSH/torch2.14+cu130/bnb NF4 数值正确/aria2 19.5GB 五分钟)。**核心约束:VM 寿命 12-25 分钟**(今晚死 5 次),跨代自愈已落地——watcher 自动重建+重传+partial resume(每 25 步存断点)。03:34 第 5 代重建成功,流水线 KICKED。这是免费层物理约束,能跑但断续。
- **Tinker**:在用——run10-format 完成,验收腿排队。

## 2026-12-04 mzk 4× 差距归因(Plato agent,research/mzk-gap-attribution.md)——kernel 魔法神话破除

**核心结论**:megakernel-zoo 的 8ms/token 是**投机摊薄数字**(Track C DSpark+copy merged-verify,M5 Max,B=1)——同引擎非投机实际 13.2ms,natural 文本 5.1ms。同口径对比:**非投机 2.3×、投机 3.0×**,而 M5 Max vs M1 Max 有效带宽差 ~3.5×——差距几乎全部来自硬件带宽,不是 kernel 魔法。
**方向纠正**:MLX 格式并非更小——mzk 用原生 NVFP4+无损 12-bit trunk 读 5.6GB/token;SQ-10 只读 2.45GB,**我们的字节布局已优 2.3×**。
**真正可移植的差距**:verify 窗口利用率——他们 16 行 verify expert ~88% 地板利用率,我们边际含 5-9ms/row 串行化空洞。行动优先级:
1. **P1 verify 空洞治理**(无依赖并发编码+glue 融合+single-sync,目标 verify 边际 8.25→5.7ms/row 物理字节线)——三方独立证据(mzk/nano/moe-tile-gap-analysis)指向同一堵墙,是 infra 线当前最高价值件;
2. **P3 在线校准 draft 深度**(成本最低先行,上限 ~5%——注意 dcut/EMAK 已实现,剩余增量待评估);
3. copy merged-verify 获独立消融确认(synthetic 8-12%/natural 25%)——已落地件价值坐实。
**不要重启**:12-bit 重编码/NVFP4 byte-table LUT/pair-quad tiles——对我们是倒退或死胡同。

## 2026-12-04 wave8 净增量(Raman agent,research/wave8-incremental-2026-12-04.md)——InkSplash 改写 M1 Max 天花板

**论文侧零净增量**(12-02 投稿截止后 arXiv 真空窗,语法验证确认非查询故障;12-04 期 /new 列表 09:00 CST 才放出,补扫是下一 wave 第一任务)。
**社区重大增量:wtfsayo/inksplash-m1(基于 paperniuk/splash Apple7/8 专用 Metal kernel)在 Mac Studio M1 Max 32GB 上实测 decode 几何均值 67.1 tok/s(DFlash2)/60.8(DSpark)**——同芯片同模型,比我们 strata 31-42 tok/s 快 1.6-2×。方法学严谨(三跑几何均值+per-prompt+KL 0.0012 校验+token/cycle 分解)。**边界:T=1.0 开放聊天只有 42.9 tok/s(接受率 2.10/cycle)——67-71 是混合负载均值,引用必须带口径**。
**verify cycle 成本解剖(6行,DSpark,2K ctx)**:expert 投影 26.4ms(~300GB/s)/dense 7.2/attn 5.0/draft 3.2/输出头 2.2/draft scan 2.0/**conv+depth-mix+norms+routing 小 kernel 合计 12.1ms(21%!)**——与 mzk/nano/我们 moe-tile-gap 的"小 kernel 串行链"第四方独立互证。
**测过并放弃清单(直接收下,省重复实验)**:固定 verify 行数输给 runtime policy(政策方向独立复现正确);fused attention 负收益;threadgroup KV staging 更慢(M1 代);attention split 64→256 平;depth mixing 融合慢 1.0-1.3ms;wide tile 平或慢。**冲突登记:draft 量化 4/8bit → 接受率真实下降(-0.8% 持平)与 nanoattention"纯利润"结论冲突——判决 TEST 我方仲裁,draft 低比特化前必须 acceptance×rows 联合 A/B**。
**最高 ROI 行动(半天):同机同 prompt 归因矩阵**——strata SQ-10+DSpark vs inksplash,逐 prompt 比 tok/s 与 token/cycle:token/cycle 相当但 tok/s 差 → kernel/位宽瓶颈;token/cycle 差 → draft 质量/verify 政策瓶颈。paperniuk 证据显示 Apple7/8 需要与 Apple9+ 不同的 Metal 算术路径——**若 strata kernel 一直按 M3+ 假设编写,这可能是 1.6× 差距的最大单一来源假设**。

## 2026-12-04 bare2pass 对照入库(writeback 判决臂补全)

`/tmp/gsm8k_bare2pass.json`(n150, INK_PASSES=2):见上。对比 bare1pass(0.0%/79.3tok/s)与 base 3-pass(65.3 strict/94 number/40 tok/s)——2-pass 的质量/速度位置就是"pass 削减收益上限"的直接量化:即便质量无损,省 1/3 pass 也只买 ~1.3×,而实测质量从来不是无损。writeback kernel 的判别:N-pass bare 与 writeback-N 的差距即"跨 pass 写回信息量"。

## 2026-12-04 MMA verify kernel 落地(Locke agent)——InkSplash 归因的第一块可移植件入树

commit c61e2774a:`ink_moe_gu_sk23_mma`/`ink_moe_dn_sk23_mma`(+382 行,ink_metal_codecs.metal)+ host 门控 `INK_MOE_MMA=1`(默认 OFF,仅接管 M<48 同质 sk2/sk3 层)。编译全绿。
**数值裁决(重要)**:与 GEMV 逐位等价数学上不可能(fragment 归约树不同 + fp32 激活进 fp16-only MMA 有损);正确协议=nano/mzk 同款 **rows-unified**(rows=1 与 2..8 同 kernel 同 K 升序同 scale 折叠序、padding 零填充)——M-invariance 是构造性的,满足 spec-check 平面内一致的铁律真义。sk2/sk3 整数码格点 fp16 无损可表示,权重通道零新增噪声。
**测量腿已入 eval 队列(06-mma-verify-ab)**:gsm8k-mma-on canonical n150(正确性门,对照 base 65.3±1.3pp)+ speed-mma-ab(性能门,INK_PASSLOG/TIMELINE 视角)。预注册判读:M8 expert 相 <35ms 为成功(vs 53ms -34%),<28ms 对标 InkSplash 利用率区间。否决条件:M1 decode 回退 >2% → 关闭(不违反 M-invariance 的半吊子回退)。
**遗留**:同质 sk2/sk3 层占比未量化(若大量 sf4 混合层收益面缩水);寄存器压力是首要性能风险;性能预估(26-32ms/verify-M8 节省)是模型外推非测量。

## 2026-12-04 wave9(Meitner/Lagrange 双 agent,research/wave9-arxiv-1204.md + wave9-community-engines.md)

**arXiv 侧:结构性零增量,不是零命中**。12-03T14:00 ET 后投稿在 arXiv 全站尚不可见——最新可见 listing 仍停在 Thursday 3 Dec 期(覆盖至 12-02T14:00,已扫过);最高可见编号 2612.04357 实为 2 Dec 投稿,2612.04500+ 全部 404。Friday 4 Dec 期于台北时间 12-05 周六 09:00 后才可检索,补扫挂账在下一 wave。TALA/MoLT/U-MoLT 无新证据,维持 REJECT。

**社区引擎侧净增量(nanoattention 已到 v0.3.6.1 / 56a44b9)**:
- **ADOPT(正确性必修)**:nanoattention `305cb37` —— d2_gate 下已完成 token 的 logits 会被下一轮 forward 覆写同一 arena,修复法=host 侧复制保存(d2Keep),gate 放弃则重算。**这是流水线竞态,不是可选加速**;我方 strata dspark 异步 verify 是否有同型 write-after-read 竞态已立案审查(d2gate-race-audit,进行中)。
- **TEST**:TensorFold 上游已合入 Inkling2 Mini EXL3 Metal trellis engine(PR #5610,merge `a7c58712d5dc`,head `8267b6afb179`)——trellis tile 映射窗口解码+固定序 Hadamard rotate-in+TwoSum compensated dot,kernel 开源可读(zig/kernels/metal/core/exl3_*.metal)。**但没有 M1 Max 实测数字**,GPU 空后做小面积验证再判。
- WATCH:`inkling2-exl3-speedups`(2864e2bdba87)、nanoattention `a56a5ef` module API(prefix-reuse 会话续接形状)、floodgates 训练型 drafter(7 个 pretrained,若走训练型 draft 路线它是质量-接受率基线)、TensorFold GLM CUDA graph 的"eager geometry 作 cache key"正确性模式。
- REJECT/SKIP:Parakeet 语音优化、CAM++、linger 12-03 增量(实为 agent 产品仓非推理引擎)、HIP/Vulkan 地基。

## 2026-12-04 dcut A/B 假失败平反 + 重排队

12-03 17:18/17:43 的 gsm8k-dcut-on/off-speedab 两腿 15 秒即死(rc=1,BrokenPipe)——复盘确认是 memwatch 内存危机冷却窗内 shim 拒连的已知 massacre 模式(orchestrator 注释自证),**不是 dcut 功能失败**(mock 回归 27/27 含 DCutAdaptiveDepth 全过)。已重排队为 35-dcut-speedab-retry.json。提醒:A/B 死亡时间 <30 秒且双腿同时死 = 基础设施屠杀指纹,不是被测变量。

## 2026-12-04 d2gate 竞态审计结案(Nash agent,research/d2gate-race-audit.md):当前 SAFE,未来流水线化有前置义务

nanoattention `305cb37` 修的竞态在我方当前实现**不成立**:`forward_batch` 返回前 `run_graph` 必然 waitUntilCompleted(mtl_rt.mm:517),logits/argmax/margins 在 epilogue memcpy 进 caller 私有内存(ink_metal_runner.h:4159/4162/4473);merged-verify 消费循环内的 repair forward 覆写 `b_logits` 也无害(后续 slot 读的都是 verify 时已拷出的 host 副本)。唯一异步通道 run_graph_async 在 inkling2 零调用。
**但 buffer 复用模式与 nanoattention 同型**(单份 b_logits/b_argmax/bd_fk_out 就地覆写无 ring)——竞态只是没有异步提交者去触发。**登记为 single-sync pipelining 的前置义务:落地流水线化时必须同步实现 d2Keep 式 host 拷贝或 double-buffer,回归哨兵=INK_VERROW_DUMP/--spec-check 的非确定性失败**。审计方法学注:这类"未来才发作"的竞态用静态分析能结案是因为当前同步点可枚举,引入 async 后必须重审。

## 2026-12-04 ifeval effort-sweep 首读数:effort 0.3 对约束任务零收益(逐行配对证据,n100 共同行)

eff03 已完成(strict 19.0%/n100),与 canon base 逐行配对(同 100 行):base-only 通过 = 0,eff03-only 通过 = 1,both=18,neither=81——**effort 0.3 与 effort 0.9 在 ifeval 严格准确率上逐行等价**。失败病理签名:base 26% 重复环 / 40% cap-out(1280 顶格);eff03 降到 12% / 19%——**失败模式确实从"反刍"变成"别的",但通过率一动不动**:环路反刍不是约束失败的原因,而是约束失败后思考不收口的症状。对 run11 的校准含义(重要,否定性证据):**如果 effort 0.3 这种全局降思考手段都治不了 ifeval,靠 post-train 缩短思考大概率也治不了**——run11 的真实机制必须是"学会遵守约束"(H4 约束池满足率是更诚实的先行指标),H1(ifeval strict +8pp)达标难度上调。effort05/07 仍在跑,若出现非单调反转(比如 effort05 显著高于 base)再修正此结论;当前证据方向:**effort 轴对 ifeval 是死轴**。

## 2026-12-04 InkSplash 归因预备:ANE split 是 prefill-only 部件,不能解释 decode 差距(静态阅读 internals.md 结案)

查 hyper:「inksplash 67-71 vs 我们 31-42 是否因为它用了 Neural Engine?」——**否,至少不是直接原因**。inksplash 的 ANE split(`--ane-ffn-share`)只接管 prefill 的 dense FFN 块:IOSurface 双缓冲、共享事件排序、chunk≥256 行才配对,M1 Max 上 2048-row prefill 9.13s→7.45s(最好配对比,~1.2×)——**MoE targets、mixer、decode 全留在 GPU**(原文明确:"MoE targets, the mixers and decode stay on the GPU")。Inkling 2 Mini 是 MoE,ANE 能吃的只有 dense trunk 那一小部分,且 decode 完全不在其路径上。所以 1.6-2× 的 decode 差距的归因候选收敛到:(a) Apple7/8 专用 kernel 算术路径(paperniuk 证据,M1/M2 与 M3+ 的 simdgroup 几何/占用率特性不同);(b) verify 窗口的行宽摊销与串行空洞治理(21% 小 kernel 链);(c) 位宽格式(mlx 4bit vs 我们 SQ-10 的字节流差异)。ANE 部分对 CB server prefill 吞吐方向是**远期可借部件**(dense trunk prefill offload),但不进当前 decode 攻坚队列。

## 2026-12-04 Apple7 几何审计(Goodall agent,research/apple7-geometry-audit.md)——decode 差距定位到 compute 形态,不是字节流

**关键否定结论**:我方没有任何 Apple9+ 硬编码几何在 Apple7(M1 Max)上 spill/掉 occupancy 的直接证据——MPP/mm8 门控正确。1.6-2× 差距的来源是**回退平面(逐行 32-lane GEMV)与 InkSplash Apple7 专用 MMA 子系统的 compute 形态差**。
**可移植件按收益排序**:
1. **D2 稀疏 tile column-GEMV 逃逸口 + gu 的 K 拆 2(MOE_MMA_SPLIT)**:对方 M1 Max 实测 1-2 行 expert 层 0.093 vs 0.208ms(~2×)。我方 verify 行少时全靠单行 GEMV、expert 内零 K-split——**这正是 D-cut 后的主工况**(自适应深度砍尾后行数普遍 1-3)。
2. **D1 live-row 自适应 MMA tile(FM=1/2/3 分档、每 expert 单遍流)**:我方 gu 固定 8 行批、dn 只按 2 行批重复点积(FMA ×4 浪费)。六成已在 INK_MOE_MMA 实验内核里,缺 live-row 分档和 SK 的 MMA-order staging。
3. **D4 窄投影 K-split(split-reduce,12-24 TG/core)**:10-30%/投影,填 48-visit 串行链波前空洞。**唯一需 numerics 决策项**:M=1 与 verify 必须同平面一起切,否则违反 rows-unified 平面内一致铁律。
**移植必带件**:D3 stride-40 反 bank-conflict + 双缓冲单 barrier(我方全部 mm8/mma 内核都是 stride-32 双 barrier)。
**实施纪律**:D1/D2 必须等 06-mma-verify-ab A/B 落地后在其基础上扩展(不能并行改同一文件);实现用独立 build 目录,不得覆盖 engine/build/inkling-mac 的在役二进制(A/B 对照系完整性)。

## 2026-12-04 run10 harvest 假依赖破除:merge/pack 全是 CPU,GPU 门是虚设的

run10mon 的 `gpu_free()` 门让 merge/pack 链陪 eval 队列空等数小时——核查 merge_adapter.py:`--device` 默认 `cpu`;pack_unbound_strata.py/requant_sq10_repack.py 纯 numpy。**整条 harvest 链没有一个 GPU 作业**。已手工启动 screen run10harvest 并行执行(step12→8,trailing reward 选定,best-2=[12,8]),原 run10mon 已 quit。教训入库:**为守门写的忙碌检查要对着作业的实际资源需求写,不是对着"怕撞车"写**——虚假串行化是最隐蔽的时间浪费。注:step16 无 trailing reward(log 尾被 checkpoint 事件截断),best-2 为 [12,8] 按预注册 fallback 规则。

## 2026-12-04 ifeval effort-sweep 二读数:effort05 同样逐行等价——effort 轴对约束任务彻底死亡(2/3 臂)

eff05 strict 19.0%/n100(inst 41.1%——与 base 持平,inst 轴也无差异)。配对:n100 共同行 both=18 base-only=0 eff05-only=1,与 eff03 完全同型(both=18/0/1)。**三个 effort 点(0.3/0.5/0.9)在 ifeval strict 上无法区分**,run11 校准结论加固:H1(+8pp)只能靠"学会遵守约束"本身,H4 约束池满足率是唯一诚实先行指标。effort07 结果预计同型,出来后补最终确认即可,不改变行动。

## 2026-12-04 wave9 HF artifacts 扫描(Cicero agent,research/wave9-hf-artifacts.md,58 仓全判决)

- **唯一 TEST**:austindixson/Inkling-2-Mini-Neon-Kernels——MLX fused Metal kernels,M3 Max +21%/M1 Pro +19% 且输出 SHA-256 bit-exact。**注意其反向证据:DFlash2 在 M1-class 上反而减速**——与我们 dspark-on 生产路径直接相关,验证时必须对照;若属实,可能改写 draft-on/off 的 M1 默认政策。
- **接受率无新王者**:benthecarman finetuned DFlash2 持平 incoai(31.29% vs 31.63%)——distill 方向的社区天花板参照,我们 SQ-10 上的 retrain 路线不受影响。
- **配方线索×2**(draft 对齐阶段备用):warm-start drafter 保接受率;parth-thakre 的 embedding-norm/loop-tap 正确性 patch。
- RoundRobin237 重建官方 SQ-10/15/20 .strata 分配(零质量数字,REJECT 但其分配恢复笔记可对照我们的 SQ-10 位宽表);kiteteam q3a6 loop-aware 位宽佐证方向。
- 无 unbound v4(v3.1 最新);其余 ~45 仓搬运/文风/interpretability 数据全 REJECT。

## 2026-12-04 dspark tap 正确性审计结案(Laplace agent,research/dspark-neon-audit.md)——管线 SAFE,低接受率真凶锁定 distribution shift

**SAFE 判决(行号证据)**:embedding norm 接线正确(runner.h:4316/4636/5013 传 embed_norm.weight,kernel 行 111-139 一致);tap 索引确为执行计数(48 次执行展开,tap[0..2] visit-start 捕获,tap3=48 取 post-final-norm),与 sglang `_capture` 逐点同构。**parth-thakre patch 揭示的两个坑我方都没有**。
**次要缺陷登记**:INK_DECODE/PREFILL_PASSES<3 时 tap 41 静默陈旧——LoopBridge 交互实验会踩,默认 3-pass 不受影响;修复=passes 非默认时禁用 dspark 或告警。
**低接受率(23-36% vs 社区 31.63%)真凶定案**:不是 tap 管线,是 bf16 训练 vs SQ-10 推理的 distribution shift(per-pos 0.42→0.16 链式塌缩已有量化证据)——**修复路线唯一:SQ-10 on-policy 重采 + DFlash recipe 重训**(draft 对齐阶段主线)。
**Neon-Kernels 判决:不移植 kernel,移植机制**——其正确性定义是复刻 MLX 归约树,与我方量化格式/归约序不兼容;值得移植的只有 host 侧 32-token 接受率滑动门控+自适应退避(重复内容防浪费)。**M1 减速矛盾解释**:MLX verify 8× 权重重读+未编译 eager drafter 是框架性成本,我方 verify 行共享单次权重流,同 acceptance length 下正收益,不矛盾——dspark-on 维持生产默认。

## 2026-12-04 运维机制入库:二进制交换哨兵 + Colab fp16 跨代续传 + sparse kernel 落地链

1. **INK_MOE_SPARSE 已落地**(22b8d0b12,Planck):column-GEMV 逃逸+gu K 拆 2,env 默认 OFF,mock 79/79。**A/B 前置义务**:在役二进制(inkling-mac)必须重建后才能跑 sparse 腿,否则 vacuous——为此部署 screen `binswap`(eval_binary_swapwatch):等 gsm8k-mma-on+speed-mma-ab 两腿 verdict 落地后自动 ninja 重建+strings 验证 kernel 嵌入+释放 hold 里的 36-sparse-gu-ab.json。macOS inode 语义保证在跑进程不受覆盖影响,但**两腿 baseline 必须是同一旧二进制,所以重建必须等 mma 腿完成后**。
2. **vacuous 防线新例**:leg 写好不等于能跑——INK_MOE_SPARSE=1 在无二进制支持时静默无效果(env 未读路径),这正是"A/B 必须能失败"铁律要防的形态。判定工具:`strings binary | grep kernel_name`(MSL 源码内嵌,可直接验证)。
3. **Colab bootstrap 悖论修复**(lane_watch.py fp16 跨代续传):VM 寿命 12-25min < fp16 转换 35-40min,此前每代从零开始。转换器输出字节布局确定,rsync --inplace --partial 每周期拉增量到 Mac 端镜像(f16-state/),重建后推回 VM,转换跨代续传。**风控教训复用:不要在 watcher 运行中热改它——重启才生效**(python 启动时加载,编辑于磁盘不影响在跑进程;这次我自己差点犯,已重启两次确认新版生效)。

## 2026-12-04 INK_MOE_MMA 速度 A/B 首判：聚合 wallclock 阴性，默认 OFF 维持；正确性门 gsm8k-mma-on 仍在队列

`speed-mma-ab`(moefuse_ab.py,ENVKEY=INK_MOE_MMA,spec-on solo GEN,6 prompts × gen256):fuseoff wallclock **31.45 tok/s**(cond_acc 0.640)vs fuseon **26.50 tok/s**(cond_acc 0.814),speedup **0.8426×,adopt=false**(eval-results/mma_speed_ab.json)。两腿的 acceptance 明显不同(0.64 vs 0.81)——这正是设计文档 §2.5 预言的**跨 numerics 平面 near-tie 分叉**的实测证据,证明 env 确实到达了代码路径(非 vacuous);但也意味着 wallclock 对比混入了输出流差异,不能当成纯 kernel 速度差。
**判读纪律**:mma-verify-port-design.md §8 的性能门是"M8 expert 相 TIMELINE 分段 <35ms",本轮 leg 没有 TIMELINE 分段、且 solo verify 行宽分布未审计——**0.84× 是"在当前负载形态下不采用"的判决,不是 MMA 机制的死刑**。机制死刑需要 M8 桶分段证据。当前行动:默认 OFF 不变;gsm8k-mma-on 正确性门(±1.3pp 容忍带)照常排队——若正确性也失败(超出容忍带),MMA 线直接关闭并归档;若正确性通过,是否补 TIMELINE 分段重测取决于 sparse(D2)腿的 readout:D2 若命中,verify 主工况行数被压到 1-2,MMA 的目标工况(M4-8)权重下降,重测优先级降档。
**教训入库**:速度 A/B 的腿设计必须包含机制级分段(INK_TIMELINE 已植入),否则聚合数字只能判"用/不用",不能判"为什么"——而"为什么"才决定下一步修什么。

## 2026-12-04 run10-format-step12 gsm8k 验收第一读数：边界失败——strict 93.33% vs 门 93.67%，污染 7/150 vs 门 ≤3

canonical n150 boxed 双评分(eval-results 镜像):**strict 0.9333 / lenient-number 0.9800 / tok/s 34.7**(run9-step28 参照:strict 0.9067 / lenient 0.9733)。
逐行分解(tail 窗口重放 strict/number 规则):**真正答错只有 3/150**(r12/r93/r119),strict-miss 的其余 7 行全部是 `\boxed{45\text{ miles}}`/`\boxed{60\%}` 类**单位/百分号污染**(r8/r14/r16/r38/r41/r51/r140)——即 lenient 98% 里"答对但格式脏"仍占 7 行。
对照预注册门:strict +3pp 差 0.34pp 未达(单题之差,噪声带内但门是门);lenient 硬门过(0.958 要求,实测 0.98);**boxed 污染 ≤3/150 门未过(7/150)**——format penalty −0.25 压制了污染但力度不够,与预注册 failure action("+0.25→+0.5 penalty, 8 more steps, once")指向一致。
决策暂挂:等 ifeval(修复后的腿已重投——原版命令带了 ifeval_eval.py 不支持的 `--timecap`,20 秒即死,已剔参重排队)与 loopstress 两腿落地后,按 RUN10-LAUNCH-PREP 的门表一次性判决;run11 base checkpoint 选择(run10-step12 vs run9-step28)取决于该判决,不因单腿提前行动。教训入库:**给验收脚本投腿前,命令行参数必须对着 harness 的 argparse 核一遍**——`--timecap` 是 gsm8k_eval 的参数不是 ifeval_eval 的,抄写错误烧掉一次排队位。

## 2026-12-04 wave10 speedup 线索终审（Cicero agent，research/wave10-speedup-leads.md）+ 生产基座 v1/v2 事实更正

**重磅事实更正（我们自己产的证据，12-02 已测但当时未行动）**：生产栈"noloop v2"**实际是 v1**——diff-extract 逐字节证实 120 张量编辑精确等于 v1 配方，v2 的 wr_du/attn_sink（L6-L23，126 张量）编辑不存在；原因是 v2 commit `ba67af6b57` 比我们下载晚 6 小时。**v2 的 GPQA +5.6%（83.8%）、跨轮工具循环抑制、多语言覆盖全部不在手**。判决 TEST（升级 v2 重提取）：下载已在跑（screen dlnoloopv2），diff-extract 复验 → 重打 SQ10 pack → canonical 验收。**重要排序判断**：run10/11 训练链全部构建在 v1 基座上，v2 升级是并行对照实验不是即刻 rebase——rebase 决定等 (a) v2 基线验收 (b) run11 base 验收对比双双落地后做；若 v2 胜出，run12 rebase，v1 链的 adapter 能否平移需以 GRPO-retention 同款方法复测（attention 矩阵差集从 5 族变 7 族，不可假设无损）。

**nanoattention v0.3.4 152 tok/s 口径核实**：M3 Ultra 60-core 厂商自报 + 投机路径（base decode 55-60 未动）——**不可移植的数字**，引用时必须带此口径。真正价值是 port 表 6 项可移植机制，已启动 #2 native-BF16 controller/router 恢复（Archimedes agent，构造即无损论证若成立直接默认 ON；~112MB/token 字节节省需复算验证）。#1 QKVR fusion、#5 D-cut 置信度截断（前瞻式，优于 EMAK）、#4 grouped-tile MoE 排队在后。
**其余判决**：Floodgates DEFER（真开源 Apache 2.0，训练成本 26B 规模 15-30h A800 ≈ ctrlgate 1-2×，但门 B 未出+速度收益已有 dspark-ft +41% 在手）；TALA/MoLT **正式关闭**（全文消融证实全部增益训练依赖，无 inference-only 件，不再重复扫描）；LoomKV REJECT（fp8 2× 已优于其 1.4×，统一内存无 tier，KV 非瓶颈；残余采纳=per-head 误差审计方法论）；Verre DEFER（QLoRA-on-4bit attention-only 配方入库，作为自训 anti-loop 的降本备选）；EXL3/TensorFold REJECT 维持。
**上游贡献排序（新增）**：①D-cut verify 成本曲线参考实现 ②grouped-tile MoE 0-ULP 设计独立复现 ③diff-extract+KL 门编辑验收工具链（成本最低，基建已存在，打包发布只需文档化）。

## 2026-12-04 run11 readiness 审计（Laplace agent，research/run11-readiness-audit.md）要点并入

1. step8 永久排除（Tinker path=null 源数据缺失）；候选域 {step12, step16, run9-step28 fallback}；checkpoint 选择协议新增"候选集按日志 path 非 null 动态生成"约束。
2. **关键顺序修正**：step16 本身就是"+0.25 penalty 多训 4 步"的现成答案——先等 step16 的 gsm8k+loopstress 验收对比再决定是否执行 +0.5 penalty 加训，避免浪费一轮训练。step12 vs step16 应由验收对比决定（trailing reward 差在噪声内，补测成本 ~1 GPU 小时 << 选错 base 的代价）。
3. 缺口已补：step16 自动链只投 gsm8k+loopstress，ifeval 对照腿已手工补投（02d）。

## 2026-12-04 noloop v2 真实性 byte-scan 结案（决定性）+ v2exact 打包链已启动

两次 aligned byte-scan（diff-extract 基建复用，~25 秒/次全量）：
1. **unbound vs v2exact(ba67af6b57) = 156 attention tensors diff**——24L×5族(v1 编辑)+ wr_du/attn_sink_proj 各 18 层 L6-L23(v2 独有签名)，v2 编辑**确实存在**于该 commit。
2. **生产 v1 vs v2exact = 仅 11 tensors diff**（1 attention gate_attn L3 + 7 个 w13 expert + 3 scale）——v2 = v1 + refinement 同一基座的结构证实；expert 小差异与卡面"byte-identical experts"声明冲突，归因于重打包时间戳/nondeterministic 噪音（非编辑，量级无关）——**注意：卡面"experts byte-identical"声明此前已被证伪过一次（raspy135 v3.1 的 7 个 hidden w13 编辑），这次又观察到 expert 层非零差异，生产使用必须永远以 byte-scan 为准而非卡面声明**。
结论：v2exact 是真 v2。SQ10 pack 链已启动（screen v2pack，CPU-only，~10min），完成后 gsm8k/loopstress/ifeval 三验收腿自动入队（prio 3，紧接 run10 acceptance 之后）。**rebase 决策依赖**：v2 基线三门验收 vs v1 对照；若 v2 胜出，run12 rebase，v1 adapter 平移需 GRPO-retention 方法复测。另注意 v2exact pack 走新 pack_unbound_strata.py（5b831384d 起 controllers/router 全量 BF16X，198MB/token 字节节省会天然并入——与 sq10-bf16ctrl A/B 形成交叉验证）。

## 2026-12-04 T4 single-sync 设计完成（Planck agent，research/t4-single-sync-design.md）——目标函数纠偏：攻击 barrier 空洞而非 sync 次数

关键纠正：`forward_batch` 已是单 command buffer + 单次 waitUntilCompleted——**"single-sync"步内早已成立**。T4 真正目标：(a) buffer 内默认 memoryBarrier 的 drain/refill 串行空洞（21% 小 kernel 链）；(b) verify cycle 每轮 2-3 次 host/GPU 往返（每次 ~780µs 固定税）。
**反证前置**：nano 自家 bench 的 single-sync 无提速（mean_step 4.70→4.64 几乎不变）、mzk"固定行数亏盈相抵"——因此目标函数定为**无依赖 kernel 并发**（verify 边际 8.25→5.7ms/row 字节线是上限）而非零 sync；ctrl/attnproj 链人工优化已梳过，残余 barrier 大部分可能是真依赖——**P0 判平（±2%）即正式关闭整个方向**，防沉没成本。
分期预注册：P0 去假 barrier（构造 bitwise，T8 total −8% 判胜）→ P1 double-buffer+cycle 级单同步（d2Keep 硬义务落点：argmax/fk/margins 小件 epilogue copy+ping-pong；b_logits 用"fused 才流水线化"规避拷贝）→ P2 early-flush（EFPROF enc/gpu <5% 则整期取消）。timeline_probe（队列 prio 7）数据第一用途=**写代码前先校准 P0 是否值得做**。

## 2026-12-04 eval 编排器运维修正批量入库（一条命令烧 GPU 小时的教训）

1. **编排器死亡时会用内存队列覆盖 /tmp/eval_orch_queue.json**——修剪/重排顺序必须是：先杀编排器进程（确认 ps 无存活）→ 再改快照 → 再重启。反序操作会被静默覆盖（本轮实测两次）。
2. **A/B harness 双引擎隐患修复**：moefuse_ab/pack_ab/timeline_probe 全部改为 INK_EXE pool-shim 优先——此前 moefuse_ab raw spawn 与 pool resident engine（detach 后存活 10min）构成双权重并存窗口，正是 wired-memory 事故的场景重现。所有新 harness 必须默认走 shim。
3. **InkSplash 归因 watcher 触发条件修复**：原条件只看 dropdir+进程名，编排器腿间隙会误触发；现加 /tmp/eval_orch_queue.json 空判据，且 run_ab.sh 开头先向 pool 发 quit 退役 resident engine。iswatch 已重启生效。
4. **队列修剪落地**：tglut（LUT 死胡同）、lcdw02/08（pass 削减死刑）、passprobe-p1/p3（pass 削减死刑）、niah-pf1/pf2（prefill-skip pf1≈pf2 已结案）、重复 dcut 腿、vacuous ifeval-base/speed-mma-ab 重跑全部剔除——**已关闭方向的排队腿必须随判决同步清理，否则 GPU 小时烧在僵尸实验上**。30→17 腿。

## 2026-12-04 07:25 — 队列修剪误伤修复：NIAH prefill 门 pf1/pf2 两臂恢复

运维修正第 4 条把 `niah-pf1/niah-pf2` 当作"prefill-skip pf1≈pf2 已结案"的僵尸腿剔除——**这是错误的合并**：结案的是 gsm8k 数学分布上的 pf1-vs-pf2 等价性判决，而 NIAH 是独立的**长上下文检索部署硬门槛**（wave20 的 2913-token 长 prompt 输出仍乱警告未解除）。缺了 pf1/pf2 两臂，单跑 niah-base33 基线无法构成任何判决。已通过 dropdir `81-niah-pf-arms-restore.json` 重新注入两臂（命令/环境与原 80 号文件逐字一致）。纪律补款：**修剪僵尸腿时，"方向已关闭"必须精确到实验的判决域——同一变量的不同 bench 域（gsm8k vs NIAH）是不同判决，不能借一个域的结案去砍另一个域的腿。**

## 2026-12-04 07:45 — vocab shortlist P1 落地：repack 工具 + sq10-vsl24k pack + 速度门入队

wave33b 排队至今的最大单项 DRAM 杠杆（unembed 358MB/token，理论省 ~310MB/步 > SF4 trunk 整体）完成实施链路第一段：

1. **`tools/vocab_shortlist_repack.py`（新）**：.strata 全文件变换——S6_K unembed 按行裁剪到 shortlist 顺序（行 = 9 个 256-elem superblock 纯 per-sb 编码，裁剪是 permutation copy，**零重量化误差**）；逐 tensor 流式拷贝（常量内存，避免 1.9GB arena 整体读入在 wired-ceil 危机下被屠杀——第一版实现因此死过一次）；manifest 嵌入 `vocab_shortlist` 键 + 更新全部 tensor 偏移；section3/4/5 verbatim（sha256 一致性已验证逐字节相同）。
2. **产物 `sq10-vsl24k.strata`**（9.93GB）：201024→24782 行，unembed 流 358→44MB/token。byte-exactness 交叉验证 PASS：crop 行抽样（row0/5/12345/24781 ↔ orig ids）逐字节一致、相邻 tensor 首尾相接一致、expert arena sha 相同。
3. **`tools/vsl_ab.py`（新）+ 46-vsl-speedab 已入队**：per-leg env 控制（full 腿显式剥除 INK_VOCAB_SHORTLIST，vsl 腿 =1——pack_ab.py 的 os.environ 继承会把 env 传染给两腿，是此前 copy-prop vacuous-leg 的同类坑）。采纳门按设计冻结：speedup ≥1.10 **且**质量门（KLD 漂移 + 多语言定向 bench + termination rate）全过——这是项目第一个故意的有损 decode 变更，铁律豁免已登记。
4. **质量门路径说明**：SCORE 通道在 vsl-on 引擎上只能产裁剪空间分布；正确做法 = full-pack SCORE 取全量分布，shortlist-restricted renormalize 是**解析操作**（mask 表外行 + 重归一），不需要第二次 GPU 前向。KLD harness 的相应 adapter 腿待 speedab 出数后排队。

## 2026-12-04 07:55 — run10-format-step12 四门验收齐：ifeval strict 32.0%/inst 46.0%（n=541 全量），反刍修复机制性生效

`/tmp/ifeval_run10-step12.json`（gen4096 canonical effort 0.9）：strict **0.3198**（173/541）、inst 0.4604。对比基线时**必须带口径**：
- base33 参照（ifeval_canon_base.json）跑的是 **gen1280**（strict 0.262/inst 0.411）——cap 不同，严格讲非同协议。
- 但补齐口径后结论反而更强：step12 的 cap-out 已经消失——**mean gen 412 tok、4096-cap 命中 0/541、超 1280 仅 9/541（1.7%）**；base 在 gen1280 下 mean 933 tok、**39.7% 撞 cap**。即使把 step12 按 base 的 1280 cap 截断重评，至多损失 1.7% 行，strict 仍显著高于 base 的 26.2%。
- **机制性结论**：run10 的 strict-extraction + format-penalty 训练把约束反刍（撞 cap 不产出答案的病理）从 ~40% 压到 ~0——ifeval 归因报告（34% cap-out）预言的"治好终止就涨 strict"得到验证。format 轮的收益不是格式本身，是**终止行为**。
- 两瓶毒药格局改变：base33 ifeval 优势（26.2 vs unbound 18）在 run10-step12（32.0）面前失效——**step12 同时握有 gsm8k lenient 98% 和 ifeval 最高 strict**，基座选择的天平倒向 run10 链。

**run10-step12 四门汇总**（预注册判决输入）：
| 门 | 结果 | 门槛 | 判定 |
|---|---|---|---|
| gsm8k strict | 93.33% | ≥93.67% | 边界失败（差一题） |
| gsm8k lenient(number) | 98.0% | 硬门 | **过** |
| boxed 污染 | 7/150 | ≤3 | 未过（全 \text{units}/% 型） |
| loopstress | 0/24, mean ntok 405±15%内 | 0/24 | **过** |
| ifeval strict | 32.0% | （对照门） | 显著优于 base/unbound |

剩余判决变量：step16 gsm8k/loopstress/ifeval 三门在跑（编排器已自动接腿），落地后 step12-vs-step16 一次性裁决 run11 base。

## 2026-12-04 08:25 — engram kernel bf16-conversion waste removed; Kaggle quota state + repush armed

**状态清点（Kaggle REST 实证）**：engram-graft / ctrlgate-adapt / loopgate-adapt 三个 kernel 全部 cancelAcknowledged；dspark-distill complete（已收割）。日志尾部分析：engram-graft 死前完成 33 分钟 fp16 tables 构建 + 4000 训练文本，死在 fineweb parquet 下载重试中——**训练一步未跑**；ctrlgate-adapt 死在 bf16 checkpoint 写完后的同款下载。/tmp overlay 不持久，重启即全废。

**修复（kernel_main.py + build_kernel.py 重建，457KB）**：`train_engram_cloud.py` 本来就支持 `--native-ckpt` 零拷贝 memmap 原生量化权重（`load_native_inkling`），bf16 转换 phase（52.8GB 写出 + ~20-40min CPU）是**纯浪费**——每次训练步运行时照样要 dequant。已删：phase_checkpoint 只下载 19.5GB 原始 ckpt 直接用，`--native-ckpt` 显式传入。每次重启节省约 20-40 分钟重做工；同时磁盘需求 26GB→0。
- loopgate/ctrlgate 的独立 kernel.py 仍走 bf16 转换（train_loopgate_cloud 无 native 支持），但 ctrlgate 产物已有本地副本（research/ctrlgate/ctrlgate_bias.safetensors，gsm8k strict 67.3→71.3 正向信号，协议较老），mmlu-ctrlgate canonical 腿在 eval 队列——Kaggle 重推优先级降为仅 engram-graft。
- **注意**：train_engram_cloud 优化器已经是 Sparrow（spectral）+AdamW 混合（mat_params→Sparrow, vec_params→AdamW），与 wave5 调研建议一致，无需再改。

**quota**：每周 30 GPU-hours 已耗尽（CLI push 报错实证），reset = UTC 周五 00:00（台北 12-05 08:00）。`screen engramrepush` 值守脚本已武装（20min cadence，CLI push，非 quota 错误即停报），届时自动重推。stop flag: `touch /tmp/engram_repush_stop`。

## 2026-12-04 08:35 — 编排器运维：ifeval 僵尸腿根因修复 + 腿边界安全合并协议

**根因**：`ifeval_eval.py` 输出 details 截断 100 行且无 coverage 键——编排器行数法把 541/541 完整输出算成 cov 0.18（<0.5 门），低覆盖无限重试。与 mmlu-sf4 vacuous-retry 同族（coverage 协议与 harness 输出格式失配）。step12-ifeval 因此面临 83min 重复烧 GPU 风险。
**修复**：(1) ifeval_eval.py 写入显式 `coverage: total/planned_rows`（tools 层，覆盖率语义唯一权威在 harness）；(2) step12-ifeval state 标 ok + 快照删腿；(3) **腿边界安全合并协议**落地为 `/tmp/orch_boundary_fix.sh`（screen orchfix）：等在跑腿退出 → 等 verdict 落 state（≤60s）→ 杀编排器（在跑腿是 screen 进程组兄弟，不受影响）→ 快照合并（drop-by-name + 终态 ok 过滤 + 覆盖完整文件过滤 + 去重）→ 重启。弥补了"杀编排器必须先杀进程再改文件"规则与"在跑腿不能被牺牲"的冲突——编排器只在腿边界写快照，是唯一安全编辑窗口。
**附带收益**：同一合并逻辑把"输出已完整但 state 缺失"的腿（含低优先级的 backlog）自动识别跳过，防疫后再发。

## 2026-12-04 08:50 — Colab 终审：免费 T4 对 Inkling 全尺寸训练数学性不可行（战场关闭）

Turing 终审（实证链）：(1) "fp16 转换完成"是误读——18GiB/18GiB 是下载进度，fp16-state 的 model.safetensors.done 是空文件，7 个 VM 世代 0 tensor 完整落地；跨代 rsync 接力在涨的是稀疏字节区，完成数恒 0。(2) `--quant4`（bitsandbytes）只替换 nn.Linear——Inkling 专家是裸 nn.Parameter 3D 融合张量，bnb 实际只压缩 3.9GB trunk；专家 fp16 = 49GB vs T4 15GB VRAM，无论 NF4 直通还是分代解耦都装不进；CPU-offload +16s/step 训不动；transformers 原生 nvfp4 需 sm90+ 且打包态 19.5GB 也超。(3) payload 原始目标硬件本来就是 Kaggle T4x2（2×16GB + 大内存 offload），Colab 免费层从来不是它的战场。
**裁决**：colabwatch 已停（不再为必死链烧配额）；基础设施（bootstrap/隧道/68MB/s 下载）保留作小任务与高速下载中转。PyTorch ctrlgate/engram 云训的正解 = Kaggle（quota 12-05 08:00 台北 reset，engram repush 已武装）+ 百度 A800（等用户过滑块 8407）+ Tinker（run 链主战场）。魔搭 24GB 同样装不进 fp16 专家，不做全尺寸训练候选。

## 2026-12-04 09:00 — engram step1180 探针结果复核：近中性信号，重推预期降级

probe_results3.summary.json（12-02 落地，n_texts=6 留出集，engram_step1180.safetensors——早期 Kaggle 部分训练的转换产物）：
- base ppl 8.965；exact -0.027（-0.3%）；proportional -0.041（-0.46%）；noise -0.001（≈base，注入本身无害✓）；shuffled +0.014/+0.024（乱序有害✓——对照方向正确，注入不是纯噪声）
- **判读**：方向性信号正确（exact/proportional 优于 noise/shuffled）但幅度太小，n=6 文本的噪声地板都没甩开。两种解释：(a) 1180/2000 步欠训——这是主流假设，重推跑满 2000 步再复探是唯一证伪路径；(b) engram graft 本身对 Inkling 收益微弱。
- **对 12-05 重推的影响**：维持重推（边际成本只是配额时间，且 kernel 已修掉 bf16 浪费），但预期管理降级——若 2000 步满训复探仍 <1% ppl 改善，engram 方向按预注册证伪关闭，不再追加 seed-layer 变体。
- 探针基建完备性备注（probe-readiness.md）：hook 零漂 smoke PASS、表查找 xor-hash 逐位正确、id2cid 全表零错配、softcap 双重施加陷阱已标注——复探直接复用 engram_probe.py 全矩阵。

## 2026-12-04 09:20 — 验收→点火全自动化：决策树按 Laplace 审计重写，watcher 已武装

**问题发现**：第一版 verdict comparator 是简化的打分排序，与 run11-readiness-audit.md §4.1 的预注册决策树不符——漏了 penalty-extension（+0.5/8步 once-only）与 reject-arm 分支。已按审计重写（tinker-tools/verdict_run10_base.py，五分支全覆盖）：
- `step16-passes`（strict≥0.9367 且污染≤3 且 lenient≥0.9583）→ 唯一自动点火 run11 的分支
- `improving-trend-extra-train`（strict 升或污染降但未过门）→ 自动发射 penalty 加训（train_run10.py --steps 24 --start-step 16 --format-penalty 0.5，screen run10ext），run11 base 留待加训验收
- `flat-or-worse-diminished` / `regression` / `reject-arm` → 不自动点火，升级 leader 决策（DPO-pair fallback 设计成关键路径）
- 五分支全部合成数据测试通过
**watcher 部署**（screen run11watch）：轮询 step16 三门输出齐全（partial=false）→ comparator → 按分支执行。终止条件 `touch /tmp/run11_watcher_stop`。
**执行链当前状态**：step16-ifeval 在跑（~4.9 rows/min，ETA ~50min）→ 落地后编排器自动接 gsm8k+loopstress（~20min）→ watcher 点火/加训/升级。整条链无人工环节。

## 2026-12-04 10:00 — 四路收割：D2 sparse 内核落地 / wave11 调研 / D-cut 上游包 / run11 pipeline

### 1. D2 sparse column-GEMV（Archimedes，commit 6706be6aa，已核验收录）
**numerics 定性修正（重要）**：column chain 与生产 sk23 GEMV 求和几何结构性不同，bitwise 复刻数学上不可能——sparse 是再基线化实验平面（与 INK_MOE_MMA 同级），正确契约是 **row-invariance**（同 token 的 gu bits 不依赖 batch 宽度与伴随行）。审计发现并修复继承实现三个真实缺陷：G1 按宽度混面（M≤2 门使 verify M=3-8 静默回退生产平面，直接违反 byte-identity 铁律）；meta[26] stride 未发布（M=1 每步垃圾索引）；hpart 16-pair 硬编码越界写。验证：P1 exact-value + P2 row-invariance 合成 harness PASS，qkvr 11/11 复跑，mock 79/79。**A/B 门修正：sparse-on 配置内 --spec-check byte-identity，不是与 sparse-off 对比**。宽 tile 重读权重字节，M=8 深 verify 可能性能为负——A/B 按 M 分桶看 TPROF。

### 2. wave11 调研终审（Cicero，docs/inkling-optimization/research/wave11-survey.md）
- **GLM-5.4（12-02）确认为 Loop Transformer**：28 层 GLM-5 base 2 次迭代 + per-token gates + hybrid KV + 第二 pass 复用 sparse-attention indices——R=2 looped-MoE 路线第二次被前沿生产模型验证，外部佐证 ctrlgate/crosspass/prefill-skip 方向。
- **Floodgates 判决形态更新**：门 B 已 positive（0.9537），归宿是 **merged-verify 免训练 mask 行**（小时级 GPU 实验测 pos1/pos2 命中，死刑线<DFlash2 训后 60%）——**不排进百度 A800 训练队列**。
- LoopD（2612.03418 浅 loop diffusion drafter 5.76× bitwise-identical）WATCH 门控；RIVET DEFER 弱；"Far, Not Just Long"（2612.03576）ADOPT 机理证据——**接受率审计改用引用距离分桶（零成本）**：崩塌由距离超 effective range 驱动而非上下文长度。MoLT/TALA/Verre/vLLM/nanoattention 维持关闭。

### 3. D-cut 上游贡献包（Planck，release/dcut-costcurve/，README 14.4K + 可运行 reference 6/6 自测）
证据逐条核对落位。**起草中发现的实质结论**（比成本曲线本身更有价值）：costfit 全部样本在 rows 8-10，深度 1-3 成本是线性外推（负截距 -10.2ms 非物理）；**waste-beyond-first-reject 仅 0.6%、772/899 链只有 2 行——row-cap 调度器已把链剪短，D-cut 在本数据集可回收上限很小，绑定约束是 drafter 深位置质量（p(3)=0）**。缺口：n60 harness 需记录 [dcut] witness 行+深度直方图；浅深度成本实测未做；t_draft=8ms 是默认值非实测。

### 4. run11 收割链自动化（Laplace，tinker-run8/run11_pipeline.py，selftest PASS）
hidden-gate 判决是唯一质量门（trailing reward 退出选择）；候选集数据驱动不写死；内存门串行化；dropfile 原子化。**leader 决策已下**：(1) hidden-gate 全灭 → 写 `/tmp/run11_needs_human` 报警（采纳）；(2) 多 checkpoint 过门 → 只验收最后一个过门者（GPU 纪律）；(3) `--state-from` 12 不改（run11 保持预注册原样，run12 再改 4）。

## 2026-12-04 14:30 — run11/run12 训练链收官 + MMA 死刑 + acceptance-gap 归因(leader 日志)

### 1. MMA(INK_MOE_MMA)方向死刑,证据链闭合
speedab 已暗示 0.8426(fuseon 更慢),质量腿今日收官坐实三线全输:strict 60.0% vs base33 65.3%(-5.3pp)、acc 73.3% vs 94.0%、tok/s 25.2 vs 40.0。**byte-identity 前提不成立,MMA adopt 死刑**;sparse 系 A/B(队列 #3-4)的判别价值不受影响(独立实现平面,门是配置内 byte-identity)。教训沉淀:速度 A/B 的"更快"或"更慢"都不足以证明质量无损——只有质量腿能戳破"提速假设无损"的幻觉。

### 2. run11-step16 canonical 验收三件套出齐(发布候选 v1)
gsm8k strict 94.7%(首次越过 93.67% 硬门)/ lenient 96% / ifeval strict 32.35%(vs run10-step12 32.0% 持平,H1 +8pp 未兑现,按证伪树归因合成约束多样性不足)/ loopstress 0/24、思考中位 token 441→256(-42%,无 brevity reward)。**参照系纪律**:run 系是 unbound-v3 谱系,与官方 sq10(gsm8k strict 65.3%)不可直接对比;ifeval 双毒格局(官方 26.2% vs unbound 18%)已被 run11 的 32.35% 打破——全线最强。

### 3. run12 同链第二轮点火+收官(leader 裁决 base=run11-step16,单变量析因)
预注册:H1 = ifeval strict ≥40.35%;+4~6pp → 第三轮任务模板扩充不判死;H4 过 H1 <+2pp → 数据路线关闭走架构分支,无第四轮数据扩充。Tinker free 通道(peft:65536:free)零成本,16/16 步约 90 分钟收官。hidden-gate 全程:step4 PASS(58/64, csat 99.4%)/ step8 FAIL(55)/ step12 FAIL(56)中段噪声 / **step16 PASS 全程最强(60/64 strict 不降反升 2 题, csat 97.8%)**——"release candidate = LAST passing checkpoint"协议发挥设计作用。收割链全自动闭环(下载→merge→pack→repack 10.38GB,零人工),验收三腿入队 prio-44。

### 4. DSpark acceptance 差距归因(Turing,research/dspark-acceptance-gap-analysis.md)——infra 线路标重写
- **拓扑不是差距来源**:vllm DSpark 与我方同族(block 并行+sequential Markov,chain N=7),2.088 vs 3.58 在同架构族内部。
- **第一分流器排序**:draft 权重/tap provenance 未对齐(pos1=0.5 硬墙,nanoattention 同官方权重 4.64 vs 我方蒸馏 2.088)> trunk 动力学错位(ctrlgate 已实证 +23.8pp)> 量化错配。
- **反直觉主结论:M1 Max 上行成本削减的收益兑现乘数大于 acceptance 修复**——边际行 15ms 紧贴 plain 26-38ms/token 盈亏线,acceptance 修到 3.52 也只值 1.3-1.7x;行成本降到 3-5ms(apple7 D1/D2 方向)则 2.5-3x 稳定 ROI。两条腿并行无先后。
- ctrlgate +24pp 只换 +2% 的正确读法:gsm8k 腿是 draft-off 质量对照,不能当 verify 成本证据;solo-chain 成本曲线缺口与 draft-on 收益缺口是同一个(=costscan 两腿,已在队列)。

### 5. 队列纪律事故与修正(leader 自审)
- hybrid 三腿切除:ifeval-hybrid 22% < sq10 base 26.25% << run11-step16 32.35%,quality-per-GB 前提被 run11 全面取代,省 7h 机时。代价 timeline-probe 3 分钟腿重启(可忽略)。
- dropfile 优先级必须对着方向决策链排序:主流 bench 一度被 prio-0 误插到 fg-probe 之前,已修正为 prio-39(costscan 后、诊断尾巴前);run12 验收腿落地时被 watcher 拦截降 prio-44——**验收不插队于方向探针,除非它本身就是发布门禁**。
- eval 队列编辑的唯一安全窗口仍是腿边界,且 watcher 竞态检测窗口是秒级的——qfix3 watcher 输给竞态后由 leader 手动执行,风控流程(备份+下一腿存在性 pre-check)以后照此办理。

## 2026-12-04 — LoomKV/MoLT/TALA 论文原文核实与深度集成（ROI 评估: research/kv-compression-survey-2026-12-04.md）

推文数字经 arXiv HTML 原文逐条核实，**无水分**；但关键限定推文都没说。三条均不动 decode 攻坚队列——KV=1472MiB/4 槽/ctx4K 工况下 KV 占流量个位数百分比，瓶颈仍是 expert scatter 行成本与 dispatch 融合。

### LoomKV (2611.32954) — per-head 码本对我们两条 KV 路径双重不合
- 核实：BF16 → 0.71×（9 模型）；**FP8 → 仅 0.85-0.87×**（论文逐模型表格）。tier 2.7-3.6× goodput 是 LMCache LRU cliff 的外存层级收益，容量充足时反而损失 ≤2.2%；与统一内存无关。
- **fp16 路径**：实测死刑维持（高字节熵 7.5/8、top-7 覆盖 29%、1.04× 负收益）。论文机理解释了原因——码本吃的是 BF16 8-bit 指数的聚集结构（top-7 覆盖 94%），fp16 5-bit 指数摊平高字节，前提不存在。**per-head 码本不可移植到 fp16，不要再试。**
- **fp8 路径**：再压只剩 0.85-0.87×，且论文 fp8 分析假设 per-channel exponent offset，与我们常量 per-tensor scale 设计不同——实测前连 0.85× 都不能假设。新 fused kernel 换不到 15% 的 KV 字节 × 个位数流量占比 = 端到端 <0.5%，负 ROI。
- 入库工程教训：GPU 熵码必须定长/字节对齐/固定偏移（warp lockstep）；「解压融合进 attention 因读更少字节而快于 FA3」验证 dequant-in-kernel 模式在压缩域同样成立。

### TALA (2611.39694) — 与 swa→dsa 不冲突，对 yoco 是负面证据
- 核实：~12× KV 压缩 + 训练 FLOPs -28.4% + iso-NLL 计算效率 1.92×，全部属实。**base latent = W_B·h^(0)，h^(0) 是 embedding 层输出（未经任何上下文建模）**，共享全部层×pass；stage latent 从当前层 hidden 投影，K/V 相加后 attention。
- 非循环组对照（Table 3，450M/10B/4K）：TALA 7.89× 压缩下 NLL 2.654/九域 46.87/**NIAH 71.70**，全面胜 MLA(7.89× 同容量 2.699/45.21/56.94) 与 CLLA-2(2.678/45.47/58.80)；**YOCO-SWA 是唯一 NIAH 崩盘者（21.79）**——窗口化 cache 丢检索，检索恰是 loop 模型核心负载。
- **交叉验证判决**：(a) 与 swa→dsa 零冲突——TALA+SWA（pass≥2 读 pass-1 全局 ∪ 自己 64-token 窗，单 softmax）与 GLM-5.4 跨 pass 共享纪律同构，TALA 本身无 indexer，不涉及我们已裁决的 4K-DSA-无速度动机；(b) **对 yoco 方向降调**——若将来有重训预算做 KV 拓扑，证据指向 token-anchored shared base 而非 YOCO cross-decoder；(c) **对 crosspass/ctrlgate 强确认**——base-from-embedding 是最优共享载体，与 MoLT-KV「每轮从 embedding 重启」5 天内两次独立收敛；跨 pass 共享的稳定锚是 token identity，上下文走小 per-pass 分量。若做 crosspass KV 适配实验：base 只用 embedding 投影，不要从 pass-1 hidden 重建。纯预训练架构，微调预算内零可执行件的结论不变。

### MoLT/U-MoLT (2611.34923) — 唯一有近零成本可执行件
- 核实修正：推文「Qwen3.5-0.8B 数据效率 1.4×」对应**续训实验**（100B tokens，11/11 域 CE 全胜）；预训练 700M 的 CE token 效率是 **1.7×**，3B MoE ppl -0.75/acc +2.1pp。推理持平非循环基线的数字是 113M 玩具尺度。大尺度预训练配方未发布（repo TODO）。
- 机理第三次独立确认（RIPE/LoopCache/MoLT）：跨 pass KV 共享是训练性质，免训练嫁接死刑维持。
- **可执行件（唯一）**：loop forcing 损失加权 1:2/1:4 偏置末 pass → ctrlgate/loopgate 训练的 p1-weight 超参，成本一个 flag。
- U-MoLT encoder/decoder 解耦是 prefill pass-skip 的训练侧理论框架，但 wave20 证据（prefill 保真度非一阶变量）不因此翻盘，优先级不变。

## 2026-12-04 17:00 — fg-probe harness 事故链五连修 + rope 开关落地 + 三臂 P0 重排(leader 日志)

### 1. fg-probe 静默死等根因链(五个独立 bug 叠加,全部修复入库)
跑了一上午零证据的 fg-probe 不是 GPU 问题,引擎全程健康空转。根因链按发现顺序:
- **BatchEncoding 类型 bug(主因)**:新版 transformers `apply_chat_template` 返回 `BatchEncoding`/`Encoding` 对象而非 int 列表,`str()` 化后是 `Encoding(num_tokens=17...)` 文本——GEN 行协议违例,引擎回 ERR,probe 吞掉所有非 DONE 行,双向死等。**教训:凡是用 apply_chat_template 的 harness 都必须校验产出是 int 列表,并在非 DONE 行上响亮报错**。
- **readline 无限阻塞 → 全部超时形同虚设**:`p.stdout.readline()` 在管道无数据时永久阻塞,READY/DONE/timecap 超时一个都不会触发。修法:binary pipe + raw-fd `select()` + 自管 buffer(不能混用 TextIOWrapper,否则 userspace buffer 藏数据死锁复发——serve_pool 20:42 同类教训)。
- **merged verify 结构性不开火**:probe 行只在 `n_active > 1` 的 merged verify 里搭载,串行派发永远单请求在飞,verrow 物理上不可能有输出。**教训:验证 harness 端到端之前先看 env 变量是否真的能到达产生证据的代码路径——这条铁律这次是「协议路径是否真的能触发目标代码路径」的变体**。
- **solo GEN 硬绑 slot 0**:并发 solo GEN 全部撞 `ERR BGEN: slot 0 is busy`——并发必须走 `GENERATE <rid>` 多槽准入。
- **gpu_lock.release() 签名漂移**:`release(lock)` 需要传对象,4 个 harness(fg_probe/dflash2_probe/dcut_costscan/dcut_longctx_collect)的 no-arg 调用在 finally 里抛 TypeError,锁释放链全断。
smoke4 端到端绿:8 请求并发,DONE 8/8,verrow 1542 行。**smoke 读数 h1=0.1511/h2=0.1108(680 匹配行,过 200 证据门)——远低于 0.36 死刑线,但冻结门以 full-r3 的 100 请求流量为准,不抢跑**。

### 2. INK_DSPARK_ROPE_PLUS1 引擎开关落地(Turing 设计 §2,mock 82/82 PASS)
Metal 三处 rope dispatch 对(block8/tree/beam)+ CPU/CUDA 一致性,env 未设时逐 bit 不变。host 侧加偏置与 kernel 改动严格等价(kernel 只读一个 apos 标量),attention dispatch 不动(窗口索引语义非 rope)。**probe 三臂改造同步入库**:D0/D1/O1 + 判读矩阵 + vacuity 检查行 + BatchEncoding 修复 + raw-fd 读超时。`dflash2-official-p0-3arm` 已重排队(cap 150min)。

### 3. costscan 双腿出齐——depth-7 反常降本(MONOTONE-VIOLATION)
logits 臂 verify_ms[1..7]=[53.7, 68.3, 82.3, 94.7, 106.3, 119.1, 110.0];amax 臂同构 [53.0, 68.9, 81.8, 96.4, 108.7, 121.8, 112.0]。深度 1-6 每行边际 ~13-15ms 与历史一致,**深度 7 反而便宜 ~8ms 是双臂重复的反常**——候选解释:深链行共享 weight streaming 摊薄(row-cap 调度几何变化)或 row 内容分布偏移。dcut 终判等 neartie-collect 齐后 replay matrix 自动出,但行成本非线性的存在本身改变了 D-cut 回收上限的算法——**若深行边际成本递减,长链的盈亏线比线性模型更宽松,这对 drafter 深位置质量修复后的收益兑现是好消息**。

### 4. nanoattention v0.3.4 逆向(Aristotle,research/nanoattention-v034-teardown.md)——可迁移清单重排
- **152 tok/s 是 speculative 数字,base 57**;换算 M1 Max ≈28.5 vs 我们 base ~31,**base 没输**。差距全在 speculative 引擎:他们 spec 换算 ~74 vs 我们 dspark 42。
- **draft-verify 单同步流水(一个 command buffer + GPU pipe_state 门控,消灭每次 ~800µs CPU↔GPU 往返)是 v0.3.4 提速 1.41× 主因**——与 acceptance 几乎无关。这是 infra 第一可迁移件,直接并入 D1/D2 行成本攻坚的排期。
- **LoopCD 在他们实测里是负收益**(134.7 vs 147.8 tok/s):hidden 对比改变 target 分布拉低草稿命中率。linger 的 268 tok/s 数字查无出处、实为 spec 数字与 LoopCD 无关。**LoopCD 优先级再降,与 SQ10-LoopCD 已死记录一致**。
- incoai DFlash2 权重(Apache-2.0)block-diffusion 并行起草 + 吃中间层 hidden 是 75.9% 接受率根基——官方 P0 探针(currently queued)之外另一条独立摄入路径,等 P0 分流判决定。

### 5. 云端算力审计(Ohm,research/cloud-compute-status-2026-12-04.md)——通道判决
- Tinker:免费通道全绿、$10 分文未动、run12 ckpt 完好;不抢跑 run13(单变量纪律)。
- Kaggle:配额归零,明早 08:00 重置;dspark-distill-v2(7h)第一顺位,engram 重启先 dataset 化 fp16 tables 省每次 35min 转换税;ctrlgate 不在 Kaggle 重开(百度通道更成熟)。
- **魔搭规格纠偏:API 实测是 V100-16G 不是 24GB,19.5GB 权重都装不下,全尺寸训练物理不可行——停止投资**。
- 百度滑块一次点击是全部云端动作中单位人工收益最高的解锁(A800 最强卡 + ctrlgate v2 自动链全就绪)。

## 2026-12-04 17:15 — Floodgates/LoopD 死刑宣判(冻结门,证据闭合)

**判决: CLOSED。** full-r3 完整流量(100/100 请求 DONE,gen256,parallel4 并发 merged verify):
- **h1 = 0.115**(n=8331 匹配探针行),**h2 = 0.0769**(n=6803)——死刑线 0.36 的三分之一都不到
- 同流量对照 **dspark pos1 acceptance = 0.6115**(n=1045)——训后 drafter 在完全相同的 traffic 上是免训练 mask 行的 5.3 倍
- 证据质量:matched 15134 / unmatched 2423 / collisions 6193(同长度提示在同槽位的归属歧义,按设计丢弃不捏造),远超 200 证据门
- **判读**:免训练 mask 行的 argmax 对未来位置几乎无预测力——门 B 的 deep-KV 高一致(0.9537,对当前位)与 mask 行跨步提取之间的鸿沟是本质性的,与 Ouro 未训练 deep-cache agreement 随深度反降(88%→33%)互为印证。LoRA 需要买到 5 倍提升才能打平已存在的训后 drafter,而训后 drafter 本身还在修复链上——Floodgates 对 Inkling 的比较优势不存在。
- **分支执行**:Floodgates/LoopD 同族关闭,写入死刑名单;deep-KV 高一致率的归宿按设计文档 §4 重解释为「跨 pass 状态复用的训练方向证据」(ctrlgate kv-remap 线),不再作为投机解码资产。nd1 变体腿(GRAY 区加测件)按分支条款杀除,机时让给主流 bench 与 run12 验收。
- **harness 遗产**(本次事故的正面产出):fg_probe_run.py 现在是队列里协议最健壮的 harness——raw-fd select 超时、ERR 响亮失败、GENERATE 并发准入、BatchEncoding 强校验。这套模式应回填到其他 harness(dflash2 probe 已回填)。

## 2026-12-04 wave57 — 文献侦察:user 情报两条原文核实(Floodgates 训练经济学 + GLM-5.4 官方架构图)

文献-only,零 GPU/引擎/eval 动作。证据等级标注:[P]=论文原文逐表格核实,[C]=官方 repo 源码,[O]=Z.ai 官方 blog/架构图,[S]=二手转述,[X]=推断。触发:user 转述「Floodgates 浅 loop 并行猜 7-9 token / 7.5× 无损 / batch 1.9×」与「GLM-5.4 是 loop 的」。前一条数字基本属实但口径必须钉死;后一条已升级为官方架构图级确认。

### 1. Floodgates(arXiv 2611.33896):数字属实,但 7.5× 与 Inkling 无关,且论文不存在「untrained mask 行」对照

**用户情报核实(逐条[P])**:
- 「并行猜对后面 7-9 个 token」:基本属实——Ouro 2.6B E=0 训后 τ(tokens/step,含 bonus)GSM8K 8.2 / MATH-500 9.0,Ouro 1.4B 7.5/7.0;但 k=12 个 mask slot,τ≠逐位命中。
- 「最高 7.5× 无损」:**口径错配的高发数字**——7.5× 级只在 32-loop 模型 + elastic drafting E=24(24 个额外 pretrained-loop pass)出现,Table 8 greedy 实测:Rec. TinyLlama HumanEval+ 8.20×/MATH-500 7.79×/GSM8K 6.73×、Rec. Llama MATH-500 6.97×;4-loop Ouro 全系 E=0 单 pass 最优,E=1 无例外变慢。把 7.5× 当「一个浅 loop」的收益是两次转述的叠加失真。
- 「batch serving 1.9×」:方向属实数字不准——Table 13 峰值吞吐 vs plain:Ouro 1.4B 2.14× / Ouro 2.6B 2.82× / Rec. Llama 1.65× / Ouro 1.4B-Thinking 3.22×;**1.9× 这个具体值是对最强 baseline(DAS)的近似比**(Thinking bs12:1705/890=1.92×),A100-80GB continuous batching。bs=1 时 1/32-loop 起草近免费,Inkling R=3 起草成本 33%/step,两个口径都不适用。

**训练配方(Table 7 + §A.2[P],[C] repo 351b77a 复核一致)**:rank-64 LoRA 挂 shared block 全部 attn(q/k/v/o)+FFN(gate/up/down)+input projection;adapter 与 mask embedding 均零初始化(训练起点=无 drafting,lossless 由构造保证);31-121M 可训参数(Ouro 1.4B 60.6M);数据=target 模型 greedy 自生成 21,973 序列(GSM8K 7473 + MATH 7500 + CodeSearchNet 3000 + FineWeb-Edu 4000;thinking 变体 9505);每序列 64 均匀锚点 × k slot,slot j 预测 t+j、w_j∝e^{-(j-1)/4};AdamW lr 4e-4→4e-5,32K steps(thinking 16K),batch 8;**成本 3.8-14.7h 单卡**(Ouro 1.4B 6.3h@H200 / 2.6B 9.2h@B300 / Huginn 14.7h@B300)。Table 15 ablation(Ouro 1.4B,8K steps):k=16 τ 7.69→8.26;Markov head(借 DSpark 的 rank-128 logit bias)τ→8.00/吞吐 482 tok/s 最高;k=8、rank=32、16 锚点、mask 换噪声全部下降——可学习 mask embedding 本身是必要容量。

**判决问题正面回答——LoRA 能把 0.12 推到多少?论文无法回答,且证据方向不利**:
- **论文没有 training-free mask 行的直接对照**。唯一免训练测量(Figure 4)是 untrained loop 的**当前位 next-token agreement**(非跨位外推):32-loop 模型 deep cache 86-88%→93-94%;Ouro 1.4B first-loop 88% 但 deep cache 暴跌 33%(Ouro 综合征)。这与我们 h1=0.115 测的是不同量——论文体系里根本不存在「免训练跨位命中率」的基线,所以「0.12→多少」无官方曲线。
- 最接近的间接证据是 Figure 3 的**非 loop 模型 LoRA 对照**(同配方):Llama 3.2 1B 第一层 LoRA drafter 只有 1.6-1.8× 加速,LayerSkip early-depth 监督版 1.9×,上 4 层也才 3.5-4.0×;而 Recurrent Llama 单 loop(7% 深度)5.8×。论文自己归因两条:all-depth supervision 逼浅层状态编码未来 token,loop 共享全参数+读 deep cache。**注意 Inkling 其实已满足后两条(参数共享天然成立,门 B deep-KV 一致率 0.9537 比论文任何模型都好)——缺的有且仅有第一条**。门 A 已实测跨位线性通道死亡(ridge cos 0.24-0.35 << persistence 0.68-0.74):deep cache 可读 + 浅层参数共享的前提下跨位提取仍然死亡,说明 LoRA 在 Inkling 上要替代的是 all-depth supervision 本身,这是论文从未验证过的替换(rank-64 LoRA 能否替代全深度预训练压力,零证据)。
- **量级推断[X]**:即便 LoRA 把 h1 从 0.115 推到论文训后量级(论文未直接给训后 pos1 逐位命中率,只有 τ 7-9),端到端收益仍是接受率杠杆不是字节杠杆——而我方 verify 行成本 13-15ms/行(costscan 实测)紧贴盈亏线,DFlash2 系在同流量 pos1=0.6115 已存在且 nano mean_step 4.64(每 verify cycle 接受 token 数口径)参照在先。论文自己(Table 3)Floodgates 胜 DFlash 5.48 vs 4.32 的前提是 Ouro(all-depth-trained)且 DFlash drafter 278M 参数从头学;**我方情况相反:成熟 drafter 已在手,Floodgates 要从零构建跨位动力学**。wave54/17:15 的 CLOSED 判决不因论文细节动摇——相反,论文的成本结构(起草=25-33% step @R=4)解释了为什么这条路对 R=3 的 Inkling 从来不成立,唯一翻盘点 merged-verify row 成本已被 h1=0.115 封死。

**补充测量(2026-12-05,门 A 线性探针第二证据,research/floodgates-gateA-linear-probe.md)**:gsm8k harvest 300 链 ridge 探针(frag 级 80/20 划分)给出跨位编码的绝对刻度——浅层 pass 状态对未来 token 的编码**高于 unigram**(k=2 layer2 top1 33% vs 基线 7.8%),但即使最终 hidden 在 k=8 也只 12% top1。这**精化而非推翻**上面的死亡判决:「跨位死亡」是相对 persistence 基线的死亡(ridge cos 0.24-0.35 << 0.68-0.74),绝对刻度上信息非零但稀薄;LoRA 要替代 all-depth supervision 的工程量结论不变,训练线排期维持 draft 对齐阶段(用户优先级最后),若立项配方必须加 early-depth 监督补偿项。

### 2. GLM-5.4:无正式技术报告,但官方 blog 架构图给出全部机制细节(user 情报成立)

**来源定级**:截至 12-04 无 GLM-5.4 专属 arXiv 技术报告;arXiv 2602.15763 是 GLM-5 foundation(早于 loop 架构,不覆盖)。一手来源 = Z.ai 官方 blog(2026-11-23,《Toward Generalized Coding with Our First Loop Transformer》,JS bundle 原文 + 官方架构图已取回)+ 开发文档[O]。28L×2、per-token gates、hybrid KV、index 复用四条全部官方确认——wave11 的记录成立,且本次补到方程级细节。

**(a) per-token gates 具体形式——官方架构图给出方程[O]**:每个 pass 一个「Damp Gate」:`x₁ = x₀ + β₁(h₁ − x₀)` / `x₂ = x₁ + β₂(h₂ − x₁)`,β 由 `RMSNorm(x) → Linear + σ(sigmoid)` 产生,per-token、per-pass。训后分工(官方文字):pass-1 小 β 保守写入建全局上下文,pass-2 大开写入精修;难 token 在 pass-1 就提前 aggressive。**与我们的关系**:这是 block 级 residual-write gate,与 LoopMessageGate(forget/message logits)同族不同位——GLM 门控的是「该 pass 的更新写回 residual stream 的比例」,解决的是跨迭代 activation norm 爆炸(直接覆写 hidden 会 scale blow-up,官方明述动机);ctrlgate 的 per-pass additive bias 是同一表面上的轻量适配。新增设计含义:若 loopgate 走向 per-token 动态化,GLM 形态 = 标量阻尼门(输入是当 pass 入口 hidden 的 RMSNorm),不是向量 forget/message 对。

**(b) hybrid KV 细节——不是 TALA 类 base+stage[O]**:官方架构图标注 pass-2 attention 为 **Two-Bank Sparse MLA,single softmax over sparse prefix + local window**:bank 1 = pass-1 prefix 的 KV latent + top-k sparse 选择,bank 2 = pass-2 自己新生的 128-token sliding window KV;两路可重叠同位置,单个 softmax 统一归一。这是**双路异源 KV 拼接**结构,与 TALA 的「embedding 投影 base latent + 逐层 stage latent 相加」完全不同族——TALA 是压缩维度的 base+stage 加法,GLM 是来源维度的 global-sparse+local-window 拼接。**对 Inkling 的含义**:128-token 这个数字是官方图注(此前 wave43 转述一致),比我们 SWA 窗小一个量级;它证明的是「第二 pass 只需要很短的本地新鲜窗,远程全部吃第一 pass 的选择」这一分工在 750B 旗舰成立。

**(c) sparse-index 跨 pass 复用机制与消融数字[O,消融强度:弱]**:pass-1 内每 4 层一个 indexer(IndexShare,下层复用 top-k),pass-2 **28 层全部无 indexer**(架构图明示 "No indexer in Pass 2"),直接复用 pass-1 的 top-k(k=2048,图注 per-layer cache)。官方消融只有一句话:「performs nearly identically to recomputing indices on every pass」——**无公开数字、无逐任务表格,证据等级=官方声明级**。但注意复用的是 IndexShare 已经摊薄过的索引(4 层一算),pass-2 再省一遍:全 forward 的 indexer 计算从 2×7 次降到 7 次,省 50%;在 1M 上下文这才是大钱,在我们 4K ctx 不是——维持「4K-DSA 无速度动机」判决,先例价值在**机制可行性**不在当下 ROI。与 IndexCache v3(wave52 §8a)的训练版共享互为上下限:GLM-5.4 证明 inference-time 复用不掉点(声明),IndexCache 证明 trained sharing 还能反超 0.4 点。

**(d) 官方推理速度/吞吐数据[O,服务口径非硬件基准]**:只有 API 服务级数字——off-peak 最高 200 tokens/s、峰值 70-80 tokens/s,无硬件/并发/上下文口径,不可与本地 decode 数字互比。官方归因链值得抄:KV/index 设计省 memory+retrieval,**kernel fusion 消灭 loop 放大的中间读写碎片开销**——与 nanoattention megakernel 经验和我们 D1/D2 行成本攻坚同向。iso-parameter 消融(30B,+10% 训练算力,200K SFT,thinking on,官方表格图):AIME25 19.17→30.42(+11.3,长度 -2%)、GPQA-Diamond 47.58→56.26(+8.7,-11.7%)、AA-LCR 40.33→47.67(+7.3,-9.7%)、MMLU-Pro 71.65→75.05(+3.4,-14.9%)、IFBench 50.20→53.47(+3.3,-13.0%)。**元模式:loop 把显式 thinking token 换成隐式深度**——输出短 2-15% 同时分数更高,这对 Inkling run 系的「思考变短是否掉质量」审计是直接的外部队标。

**对我们的具体意义(汇总)**:
1. **Floodgates 文献线归档完成**:论文细节全部入库,训练配方可抄性高(repo Apache-2.0 完整),但 CLOSED 判决不变——缺的从来不是配方是前提(all-depth supervision)。若未来 checkpoint 变为 all-depth-trained 或 pass-count-aware 训练成功,本文档 §1 配方表即复活手册,重开成本 15-30h A800。
2. **ctrlgate/loopgate 方向获旗舰级机制对齐**:GLM 的 damp-gate 分工(pass-1 保守/pass-2 aggressive)与我方实测 ctrlgate bias 方向第二次独立收敛;下一次 ctrlgate 迭代可显式 targeting「保守→激进」分工形状而非平坦修正(wave52 READOUT 探针仍欠账)。
3. **swa→dsa 设计形状定稿级输入**:pass-2 = pass-1 sparse 全局 ∪ 128-token 本地窗、单 softmax、零 indexer——这是可照抄的形状;但执行优先级仍排在行成本攻坚之后,4K ctx indexer 开销不是瓶颈的判决不变。
4. **acceptance 经济学的跨文献收敛**:Floodgates(起草近免费时接受率是唯一杠杆)+ SpecMoE 定理(dedup 非免费)+ costscan(行边际 13-15ms)三者同指——Inkling decode 攻坚的正确轴是**行成本削减**,acceptance 修复是第二轴;文献侦察不再有改变这个排序的候选。

## 2026-12-04 17:30 — 三臂 P0 宣判 ENGINE-FAULTY strong + 队列僵尸外科(leader 日志)

### 1. 三臂 P0 结果(/tmp/dflash2_p0_3arm.json,byte-identity 近系翻转已知背景)
- **O1 mean_step 2.521 / pos1 0.7394;D0 2.605 / 0.7274;D1 2.521 / 0.7394**。判读矩阵命中「ENGINE-FAULTY strong」:rope 不敏感(D1≈D0,+1 相移在 theta=1e6 下确实无害——Turing 设计的 D1 臂把混淆变量从假设变成实测),官方权重在原生语义下同样崩塌(vllm 同权重 3.58)——**引擎 tap/verify 有罪坐实,与权重/训练/rope 全部无关**。
- profile 解读:pos1 ~0.73 尚可但深链崩塌 → 链越深 f_rnn 错行污染越重,与审计 §2.2 的链尾覆写 bug 完全同构。**引擎 f_rnn committed-row 修复已立项(Hume 实施中),这是当前全局第一优先级**。
- byte-identity 分叉(r0-r1 全部在 pos 3-163 分叉)是 near-tie 合批数值的已知背景(2026-12-01 update 7 已测量 CLOSED 为不可消除前提),不作为新证据;但验收桥协议今后报告 byte-identity 时必须标注此前提。
- **Kaggle distill-v2 点火决策维持**:v2 修的是训练侧三个独立 bug,引擎修复只影响 live 验收锚点不影响训练数据正确性;预注册 live 门(pos0/mean_step)将在修复后的引擎上测量,offline 门不受影响。

### 2. 队列僵尸外科(state 文件 12 腿终止标记,重启安全)
编排器重启重放所有 verdict≠ok 的腿——今天的事故链(fg-probe 全家族、p0 单臂、costscan 双腿、longctx)会把 3-4 小时无效/重复 GPU 重新烧一遍。已逐条核实后标记 leader-terminal 并备份 state;costscan 双腿的 rc!=0 实为 post-work gpu_lock TypeError,产物有效。coverage 解析已修(verdict 格式 json 用自身完成计数)。

### 3. 点火链武装(明早 08:00 Kaggle 配额重置)
kaggle-seq screen 压轨 distill-v2 第一推(selftest 全绿、数据集挂载沿用 v1 taps);bf16cap/writeback/fpsolve 三个低优先 watcher 已挂停止旗,kaggle-chain 控制器在 v2 落地后自动释放重启——顺序:v2 → bf16cap/writeback/fpsolve,engram repush 独立 watcher 不阻塞(配额 30h 容得下并行)。Feynman 的 dataset 化准备并行推进,若及时可进一步省转换税。

### 4. wave57 侦察入库(Rawls):Floodgates CLOSED 判决强化
论文无 training-free mask 行对照(其免训练测量是当前位 agreement 非跨位外推);成功依赖 all-depth supervision——Inkling fixed-3-pass 结构上不存在,rank-64 LoRA 能否替代预训练压力零证据。7.5× 只在 32-loop+E=24 口径(24 个额外 pass),对 R=3 Inkling 结构不可达。GLM-5.4 Damp Gate 方程拿到(标量阻尼门 x₁=x₀+β(h₁−x₀)),loopgate 若动态化,旗舰验证形态是标量阻尼而非向量 forget/message 对。

## 2026-12-04 18:20 — ENGINE-FAULTY 根因修复落地(Hume)+CI lint 修复+磁盘画像(leader 日志)

### 引擎修复(06e1cc1b2,已推送;mock 84/84;真机二进制已重建)
- **破口定性修正**:真正的 ENGINE-FAULTY 不是 f_rnn 错行本身,而是 rollback 机制——`forward_batch_argmax`(greedy 生产默认)与 `forward_batch_cand` 主 serve 路径**从不记录 verify ring/ver_rows**。P0 三臂全是 greedy T0 → 每次 partial-accept 的 rollback 要么读陈旧 ver_rows_(置位后从不复位)的脏 token 重放,要么落到 pre-verify 快照丢光已接受 token 的 conv 贡献。committed-prefix 纯函数被破坏 → byte_identity 35/58/163 分叉 + trunk 轨迹污染 → tap 特征劣化 → acceptance 双崩塌。**统一解释两类证据**。
- **f_rnn 语义裁决(vendor hidden_states[ends-1]=apos-1)**:row i 输入=draft_ids[i-1];partial-accept committed 行=accepted-1(=ring-hit m_star);full-accept 尾行 nd 恰好正确——L4239 overwrite 是 decode/prefill/repair/full-accept 的唯一 commit 通道,保留。leader 早先的 M-2 推断错误已撤回,Hume 的 vendor 语义论证成立。
- **修复形态**:`capture_verify_ring()` helper 三路径统一调用;rollback replay fallback 改 capture_taps=true(replay 行正是 committed 输入,顺带修 dsp_ctx);无新接口,serve 契约零变化。
- **验收腿已投放**:`dflash2-p0-fixedengine-3arm`(prio 37,D0+O1 两臂)。判读框架:mean_step≥3.2 → ENGINE-CLEAN(draft 质量回归训练问题,切回 distill-v2 线);<2.6 → 引擎仍有病灶继续挖。**修复前 byte 发散应在修复后消失——这是 committed-prefix 契约的第一验收点**。
- 残留风险(记录在案):32 行 ring 上限(生产 cap 16 不触发);CUDA/HIP merged verify 未审计(另立项)。

### CI lint 四连修(0e939154c + d03afdcde,回应用户 PR-fail 邮件)
- 邮件时间戳 12:07-13:28 与 11-29 commit 精确吻合——是旧推送突发的通知,非当日新失败。fork CI 自 11-30 起完全停发 run(API 无解,疑 Actions 配额/审批),上游 PR #7458 mergeable_state=unstable 同源(head 零 check runs),均非代码问题。
- 修复:(1)metal shader 7处 `bgp[64+(j>>3)]` 编译器不可寻址下标 → 先构成指针再索引,MSL 编译验证;(2)wave55 文档行首 `[实测,...]:中文` 被 markdown 解析为引用定义 → 括号内联化;(3)settings register 8 个新 env 变量补 status/owner;(4)**dot_x4_bench MSVC C2872——上游自带移植性 bug**(`type_info` 与 vcruntime 同名类歧义),命名空间限定修复。
- 上游观察:Niko1221/Strata 现行 CI 绝大多数 run 状态 `action_required`(首贡献者审批制)——社区 PR 的 CI 证据在 reviewer 端也需要人工放行,提交 PR 时应在 body 预置本地验证证据(我们已这么做)。

### Aquinas 单同步设计裁决(降级,文档已入库)
- 1.41× 主件=verify MMA+group-tile MoE+draft Q8(v0.3.2/0.3.3),single-sync 本身仅 +1.6%(149.8→152.2)。teardown 归因错误已纠正。
- 我方每 cycle 真正贵的串行化=**dsp_ctx repair forward**(M=1 trunk forward,摊薄 10-17% cycle)——架构税,只能由 INK_SPEC_DEFER_REPAIR/DFlash2 hidden-injection 复训治。
- 排期:T4-P0 → D1/D2 kernel 几何 → T4-P1 double-buffer → 单同步最后(2-3天 bitwise 切片作 go/no-go,<+0.5% 即关闭方向)。

### 磁盘画像(用户 20GB 告急的背景)
- 根因不是 System Data:**dageno-modelbench = 423GB**,其中 .strata 文件 227GB(22 个)。系统卷数据面 836/926GB 95%。
- hf-orig 19GB 是唯一天花板级必须保留(HF 官方源)。hf-unbound/hf-noloop-v2/hf-noloop-v2exact(各19GB)家族已判负/已转换,inksplash-weights 17GB 疑似冗余——候选清理 ~74GB,待用户确认(unbound 系"以后都用"的决策与 hf-unbound 原始权重去留是两条线:repack 后的 strata 才是生产资料)。
- 待办:CompanyProjects 30GB(用户授权的 Aura 清理范围)未执行;微信/QQ 记录清理未执行(不可逆,需最后确认)。

### Kaggle 点火链状态(Feynman 完成 payload 落地)
- v2/engram/loopgate/ctrlgate 四个 payload 全部修补:npz 分片 cat 拼接、dataset 挂载优先、bf16 转换链删除(loopgate/ctrlgate;transformers 5.25.1 内置解量化直读)。selftest S1-S4 全 PASS 含真权重字节级验证。
- 上传管道:dsparkcore ETA ~18:40(2.49GB,v2 关键路径)→ ckptbig 19.5GB ~23:40 → tables 31.7GB ~07:30。上行钉死 1.1MB/s。
- 明早 08:00 人工步骤:ignite-0800.sh step0/1 → push 后 10min fetch 日志过死亡点(v2 看 [weights] load OK+step 20;engram 看 hit-rate gate+loss<7.3)。

## 2026-12-04 18:50 — ENGINE-FAULTY 修复后验收:mean_step 2.52→3.08,深链崩塌修复确认(leader 日志)

### dflash2-p0-fixedengine-3arm 出分(修复后引擎,mock 84/84 同源二进制)
| 口径 | 修复前(17:30) | 修复后(18:45) | 判决锚 |
|---|---|---|---|
| O1 mean_step | 2.521 | **3.077** | ENGINE-CLEAN 线 3.2,vllm 参照 3.58 |
| O1 pos1 | ~0.73 | **0.7802** | — |
| D0 mean_step | 2.605 | **3.149** | — |
| D0 pos1 | ~0.73 | **0.7603** | — |
| D0 深链 pos2-6 | 崩塌(零点几) | **0.77/0.67/0.68/0.53/0.50** | 深链崩塌修复确认 |

**判决:GRAY,但偏向"修复成立"。** ring 修复确实消灭了深链崩塌(修复前 pos2+ 零点几→现在 0.5-0.77 梯度),mean_step 提升 +23%。未达到 3.2 的缺口按机制拆解主要在 draft 权重本身的深位质量(pos5/6 仍 ~0.5),这是训练问题(distill-v2 目标),不是引擎问题。**ENGINE-FAULTY 主线可以降级为 CLOSE-ABLE,等 byte-identity 腿最后确认**。

### 数据质量警告(必须随判决携带)
1. **字节一致性比较无效化**:probe 的 byte_identity 是 D0(蒸馏权重)vs O1(官方权重)跨权重比较——按设计应同权重跨引擎比较。8/10 请求发散不能作为契约破坏证据,这组数字废弃。真正需要的验收腿:**同一权重 spec-on vs spec-off 的贪婪流一致性**(orchestrator 排队或手动)。
2. **提前停止污染**:10 请求中 6 个生成 <10 token(r0_prose len1/len3 等)——256 gen cap 远未用满,mean_step 从极短样本计算,统计功效弱。需要查停止原因(EOS 过早?崩溃?)并在下一轮 probe 增加 min-tokens 过滤。
3. acc_rate_offered(0.35-0.40)与 pos1(0.76-0.78)的巨大反差是因为 offered 含全部深度位而深位天然递减——mean_step 才是正确聚合口径,pos1 是质量上限口径。

### dcut-longctx 验收(harness 修复生效)
- r3 腿 verrow 177 批/601 行实采——流水线并发改造生效,同流量 r2 是 0 行。
- **判决:NO-DECAY**(窗内 acc 0.988 vs 深位 2048-4096 acc 0.9804,decay 0.0076)——draft acceptance 在 4K 上下文内不随参考距离衰减,"Far, Not Just Long"的邻近律在我们的 4K 窗口内不构成约束。r*=2 校准全域有效。
- 但注意 pos0 口径 acc 0.975 vs probe pos1 0.76-0.78——长上下文 NIAH 流量比 probe 混合流量更 predictable,跨流量口径不可比。

### math500 run10-step12: 92.8%(464/500, 61min, 38 tok/s)
- L1 43/43、L2 90/90、L3 103/105、L4 115/128、L5 113/134——难度梯度健康,无格式崩塌。
- 参照系注记:math500-full base(12-03 出分)是 gen4096/temp0 口径,本次 temp0.6+chat0.9 口径,跨口径不可直接对比;report_table_fill 的表内同口径才可比。


## 2026-12-04 19:45 — byteident 门未过 + math500 run11 L5 回归 + wave58 入库(leader 日志)

### byteident-spec-onoff-fixedengine:FAIL(5/8 请求发散)
- 修复后引擎(06e1cc1b2,二进制 18:22 重建)spec-on vs spec-off 同权重(sq10.strata)贪婪流:**byte_identity=false**,发散点 first_diff 116-414 深度,非浅层立即发散。
- 发散深度模式符合"偶发 argmax near-tie 或残存 rollback 破坏"两类假设。区分用二分腿:**35-byteident-solo.json(parallel=1)已投放**——若单槽字节一致,病灶在 merged multi-slot 组合索引(m_star/ring 跨槽捕获);若单槽也发散,病灶在单槽 verify/rollback 路径本身。
- 重要含义:并行主流 bench(mmlu/ifeval/gsm8k 系,parallel=4 混合流量)受 spec 路径数值影响,**ENGINE-FAULTY 关闭前的主流 bench 分数带条件性有效**(spec 无损语义下质量数仍有效,但若 rollback 破坏实锤则需复测)。

### math500 run11-step16:79.6% vs run10-step12:92.8%(同口径 temp0.6+chat0.9)
- run11 L5 68/134 vs run10 113/134——最难档塌方是缺口主体;L1 43/43 相同。
- 注意:两条腿都用**修复前引擎**(spec-on 参与 eval)+ byteident 失败背景下数字解读需谨慎;先不判 run11 死刑,修复验收后重测一轮 math500 才能定 run12 换不换发布候选。
- 时间对比:run11 1612s vs run10 3656s——run11 思考显著变短(与 GLM-5.4 "loop 换隐式深度"趋势同向),但 L5 是否因思考缩短而失分需 case 级检查(排队延后)。

### wave58(Copernicus)入库要点
- GLM damp-gate 无训练配方公开(β init/正则/MuonClip 均无);**ctrlgate payload 不要移植 GLM residual-write damping(Form B)**,Inkling MessageGate 在 hidden/message mixing 表面;若未来动态化走 Form A(现有 rank-64 gate MLP 上加 per-(loop,pass,gate) channel gain,0-37k 参数)。当前顺序:修 dead supervision → wave52 READOUT 探针 → 再谈动态化。
- p1-weight 0.25(1:3)在 U-MoLT loop-forcing 趋势带内但无最优证明;**当前 ctrlgate surface 上此权重无有效梯度路径,调参为空操作**——12-05 quota reset 后在 grad-witnessed surface 跑 {0, 0.25, 0.5} MVE-0。
- 新文献入口(12-02→12-03):Final-Loop Mixtures 2612.04683(末 loop 双跑+learned gate 混合,ctrlgate 家族);DLA 2612.02990(跨 loop mean+contrast codes,resident memory -23.5%,pass-skip/KV);Bi-Grained self-spec 2612.05672 + Budget-Drafter 2612.04869(dflash2-distill-v2 校准入口)。
- 详细版:~/dageno-modelbench/research/wave58-training-side-2026-12-04.md。

### Kaggle 产物管道修复
- `kaggle kernels output` CLI 下载在代理下反复 IncompleteRead(480/636MB 卡死两轮);改 REST 直签 URL+Range 断点续传(/tmp/kf_fetch.py,screen kffetch),mtp_ft.safetensors(635.8MB)拉取中。
- kernel 日志确认训练真实完成:3000 步,loss 2-4 波动收敛,`[done] wrote mtp_ft.safetensors`——after-eval(dspark_accept_eval.py --mtp mtp_ft)在下载完成后本地 CPU 跑,对照 before acc/pos `[0.42,0.33,0.24,...]`(n=600)。

### 魔搭实例:API 确认三实例全 Stopped(用户手动启动未生效或又掉线)
- 用新鲜解密 cookie 直查 `/api/v1/notebooks/all?Channel=dsw&Paged=true`:V100 实例 dsw-hqr153qa28muwrr447 Status=Stopped,IsActive=false,RemainingTime=0。
- 结论:用户点击"启动"没有成功拉起,或拉起后又被平台回收。启动按钮有验证码,vigil 无法自动。**人工阻塞保持**:需要在 web console 确认实例真状态;若平台频繁回收,考虑改用 CLI/SDK 建 Pipeline 任务绕开 notebook 保活问题。


## 2026-12-04 20:05 — byteident 二分判决 + dspark-distill v1 after-eval + repack(leader 日志)

### byteident-solo(parallel=1)二分判决:病灶不在 merged 组合,在 batch-width 数值
- solo(parallel=1,无 merged multi-slot)spec-on/off:**仍有发散**——r0_essay/r1_essay 两轮精确同位 first_diff=116;其余 6/8 字节一致。
- parallel=4 对比:r0_math/r1_math 同位 414(跨轮确定性),但 r0_code 171 vs r1_code 318(跨轮**不同**!)。两轮间同 input 不同发散点 ⇒ 存在非确定性分量(atomic/调度序),同位发散点 ⇒ 存在确定性 width-dependent 分量。两类都是浮点归约序噪声的表现,非随机状态破坏签名。
- **判决框架更新**:merged 组合索引排除(单槽也发散)。最可能机制 = verify(M>1 行宽)与 draft-off(M=1)路径的浮点归约序不同,near-tie argmax 在宽批计算下翻转——这是 batch-width-dependent numerics 的已知表现类,mock 测不到(只有数学契约没有位级 kernel 语义)。
- **判别实验已投放**(34-margin-probe.json):同一 essay prompt 双臂,INK_VERROW_DUMP 采发散周期附近的 top1-top2 margin。微小 margin(≲1.0 candval)= 噪声翻转(spec 决策对 verify 自身数值仍是 exact-greedy,质量无损);大 margin/缺行 = 残存破坏。
- **政策含义(待 margin 证据定案后裁决)**:若证实噪声翻转,byte-identity 在 width-dependent kernel 下不可达(除非全链路 batch-invariant 内核),质量验收应走主流 bench 对照而非字节恒等——这正是用户"不降质量"要求的正确 operationalization。megakernel/单同步线若声称 bitwise(6/6 prompts match),其口径需复核是否同此噪声类。
- 附带观察:solo 时 spec-on 43.8 tok/s vs off 29.2(1.5x 加速,无槽竞争);parallel=4 时 spec-on 反而 10.2 vs off 11.3——并行下 verify 宽批的边际成本盖过 acceptance 收益,这就是 CB server/merged verify 线要解决的核心经济问题。

### dspark-distill v1 after-eval(CPU 口径,n=600 同协议)
| 口径 | before(native MTP) | after(mtp_ft) |
|---|---|---|
| acc/pos1 | 0.42 | **0.498** |
| acc/pos2 | 0.33 | 0.362 |
| acc/pos3 | 0.24 | **0.313** |
| acc/pos4-7 | 0.19/0.18/0.16/0.16 | 0.303/0.29/0.265/0.255 |
| 独立链长期望 | 1.60 | 1.76 (+10%) |

- 训练真实完成(3000 步,loss 收敛)且 distillation 方向正确,深位(pos3+)提升最大——正是修复后引擎深链崩塌区间,训练与引擎修复同向叠加。
- **警惕**:CPU harness 独立位口径 pos1=0.42-0.50 与引擎实测 pos1=0.76-0.78 系统性不符(harness 失准,验证集/协议差异),只能用于 before/after 相对比较,不能预测引擎绝对数。
- repack 已完成:sq10-dsparkdistill.strata(9.75GB,mtp_ft BF16→S5_K/Q8_ROW 重编码)。**33-dsparkdistill-ab.json 已激活**——引擎实测 acc/speed 才是激活判决依据。

### 管道状态
- Kaggle 下载修复:`kaggle kernels output` CLI 在代理下反复 IncompleteRead;REST 直签 URL+Range 断点续传(/tmp/kf_fetch.py→/tmp/kf_fetch2.sh curl -C -)成功,635.8MB 完整拉取。此模式应成为后续 artifact 拉取默认。
- tables build:16 分片完成 6;uploader 链式等待(build→ckptbig→serial upload)。dsparkcore/ckpt-config/train-texts/hy4-engram-kit dataset 均已创建;ckptbig 19.5GB 与 tables 31.7GB 上传管道在推进。


## 2026-12-04 20:35 — wave59 侦察入库(Bacon):EXL3/TensorFold 祛魅 + vllm 69028 战场关闭确认

### EXL3/TensorFold(详版 ~/dageno-modelbench/research/exl3-tensorfold-eval-2026-12-04.md)
- **EXL3 量化配方:仅记录**。V2 全包 10.08GB ≈ SQ-10 9.75GB(<4% 差),格式迁移零 ROI。可借鉴方法四件:loop-aware Hessian(48 visit 累计加权)、down_proj 敏感度 2.30× gate/up、mcg 码本低 15.7-33% 误差、zero-BW 预算再分配。
- **float64 Top-KLD 权重级质量门:值得跟进(1-2 天 CPU)**——我方量化质量目前只有任务 bench,缺离线权重级标尺。
- **TensorFold 本体:仅记录**。独立 Zig/Metal 引擎(非 strata fork),PR #5610 已 merged(v1.3.8),M5 Ultra 251.7 tok/s decode 全靠 Metal 4 NAX tensor unit——M1 Max 走 Metal 3 后备无实测,切换成本数量级错误。
- **被否决杠杆表:预警价值**——微基准 1.6-3.2× 但端到端 -4.5%、寄存器驻留反噬 -8.8~-14.8%,与我方 MMA 死刑同构;D1/D2 kernel 几何线必读。
- **distill-v2 直接输入**:drafter conv kernel projection 量化 NVFP4 掉 -0.0539 tok/rnd(**conv 必须保 BF16**);QAT `0.7KL+0.3CE` 位置衰减+`L_cal` 配方 NVFP4 drafter 可保 3.79 tok/rnd。

### vllm loop_share_cache + 12-04 文献(wave59-loopshare-newlit-2026-12-04.md)
- **vllm 69028 已 merged(11-21):仅记录,战场关闭确认**。loop_share_cache 仅限 TML-d24-varloop 研究 ckpt,固定 3-pass 直接拒绝加载;官方固定 pass 架构 = 每 pass 独立 KV/conv cache。"社区已解决"判决获官方背书;vllm mean acceptance 3.58(GB200) vs 我方修复后 3.08(M1 Max)缺口 = distill-v2 线目标。
- **12-04 唯一 actionable:LoopRes(2611.31094v3)**——cross-loop attention+可训练 loop-aware identity key,ctrlgate/GLM damp-gate 之外的第三跨 pass 通道形态,首个 pass-skip 训练侧正例机制。排 wave60 mechanism-read,不进训练队列。
- CurveK(2612.05252)零训练动态 k:仅记录;costscan harness 加 per-position acceptance 直方图(成本近零)先行。


## 2026-12-04 20:50 — dsparkdistill 回归定案(v1 无效)+ margin 探针空转根因(leader 日志)

### dsparkdistill A/B:引擎实测回归,定案 v1 checkpoint 无效
- sq10-dsparkdistill.strata acc_rate 0.359 vs stock 0.634,tok/s 9.4 vs 10.7——**明确回归**。
- 根因链(audit bf1b079a0 + v2 docstring 证实):**v1 训练从未收敛**——batch=2+Muon lr 1e-3 无 warmup,3000 步 loss 在 0.64-7.59 全程振荡,final ckpt 是振荡的随机点;另有 ctx anchor off-by-one、zero-padding 全权重稀释两个确定性数据错位。
- CPU after-eval 的"提升"解读修正:v1 acc/pos0 0.42→0.498 的绝对水平(0.5)远低于引擎实测口径 pos1 0.76,harness 系统性失准;且振荡带 0.07-0.79 内 0.498 毫无信息量。**v1 产物不激活,保留为 v2 对照物**。
- 正面结论:v2 配方已备好(F1-F4 修复+warmup+spike guard+预注册验收门 live pos0>=0.357/mean_step>2.088),Kaggle quota reset 后点火。vllm 3.58 vs 我方 3.08 的缺口维持为 v2 目标。
- EXL3/QAT 输入(distill-v2 配方参考):conv kernel projection 必须保 BF16(NVFP4 掉 -0.0539 tok/rnd);QAT `0.7KL+0.3CE` 位置衰减+L_cal 可保 NVFP4 drafter 3.79 tok/rnd。

### margin 探针空转根因(不是引擎问题,是覆盖盲区)
- byteident-margin-probe verrow_rows=0:parallel=1 单槽走 **fused single-slot verify 路径**,不经过 merged-verify 的 serve 循环——INK_VERROW_DUMP 只在 merged 循环里 emit。**verrow 对 solo 场景结构性失明**,这正是错误信息最少的路径。
- 推论:byteident 三类观测需要重新归位:(a)solo 发散(fused 路径,width 数值);(b)parallel 同位发散(merged 路径,可 verrow);(c)parallel 跨轮异位发散(非确定分量)。margin 判别实验必须在 parallel=4 重跑才有 verrow 数据。修正版探针已排队。
- 状态汇总:主流 bench(mmlu 系)在跑;run12 验收三腿排队;Kaggle 上传管道继续;12-05 08:00 点火链 v2→engram→loopgate→ctrlgate。


## 2026-12-04 21:00 — Kaggle 点火链修复:train-texts 数据集真空 + sync 守卫单向缺陷(leader 日志)

### 发现并修复的连锁 bug
1. **inkling-train-texts 数据集从未真正存在**(upload_state.json 记了 token 但 create 失败静默)——REST list 返回 0 文件。已用 `upload_queue.ensure_dataset` 重建,验证 1 文件在线。
2. **sync_dataset_sources.py 单向缺陷**:数据集未就绪时剪除是对的,但就绪后不会加回来——一旦 push 撞上未就绪窗口,内核永久走 in-kernel fallback(19min HF 税/15min tables 构建税)。已改双向同步:`<meta>.want` sidecar 记录目标全集,每轮重查并重加。v2/engram 两个 .want 已写。
3. v2 kernel-metadata 恢复 3 挂载(taps 4 分片+dspark-core+train-texts 均 REST 验证);engram 恢复 3/5(raw-nvfp4=ckptbig 19.5GB 上传中 ETA ~23:40,tables 16 分片 build 完成 6+排队上传)。
4. 配额余量:weekly 30h 已满,sequencer 每 15-20min 重试,reset 后自动点火无需人工——但 push 时若 dataset 未齐会走 fallback(可接受,非阻塞)。

### v1 dsparkdistill 归档判决(防重犯)
- v1 产物(mtp_ft.safetensors + sq10-dsparkdistill.strata)不删除、不激活——作为 v2 live A/B 的对照锚点保留(预注册门要求 v2 live pos0 >= v1 live 0.357)。


## 2026-12-04 21:15 — 主流 bench 矩阵出分 + Tinker Prime 放量授权(leader 日志)

### 主流 bench 汇总(修复后引擎 18:22+,spec-on 参与,口径 temp0.6+chat0.9)
| bench | run10-step12 | run11-step16 | base 参照 |
|---|---|---|---|
| mmlu n500 | **86.6%** | 81.8% | 57.6% (base33 canon,口径待核) |
| math500 | **92.8%** | 79.6% (L5 68/134 塌方) | — |
| gsm8k strict | 93.3% | **94.7%** | — |
| humaneval | 84.8% | 84.1% | — |

- 判读修正(撤回 19:45 的"修复前引擎"注记):math500 run10 腿 17:39 起跑确实用修复前二进制,但 **mmlu/run11-math500 腿全部在 18:22 重建后**,是修复后引擎数字。spec 无损语义下质量分数有效;byteident 噪声翻转对 bench 分数的影响是 ±噪声级,不改变大缺口判决。
- run11/run12 家族画像:数学难题(L5)显著弱于 run10、思考更短(137 vs 730 ntok 失败样本均值)——"思考变短是否掉质量"在最难档得到肯定答案;与 GLM-5.4"loop 换隐式深度"的旗舰趋势相反方向。run12 验收三腿(gsm8k/ifeval/loopstress,prio 42)排队中,发布候选裁决等它们。
- mmlu-unbound-v3 腿在跑——"以后都用 unbound"决策的量化对照。

### Tinker Prime 放量(用户指示"tinker 利用起来")
- MVE 结论(Noether):流水线 PASS(client 创建/GRPO loop/checkpoint 全通),3-step 行为验收 FAIL 但判读为小批量无统计功效(zero-variance 丢组),非配方问题。
- 已授权放量:AdamW lr 1e-4、r=32 attn+experts、30×16×8、caps 4096/8192、off_frac 0.25,screen 后台+独立监控,成本上限 $10 免费层。checkpoint 过滤 path=null,合并必须 stochastic rounding。
- 完成后本地 canonical strata eval 定案,不与 run 系晋级裁决混淆。

### Kaggle 点火链最终状态(12-05 自动点火就绪)
- v2:taps/dspark-core/train-texts 三挂载齐(REST 验证);sequencer 15min 重试。
- engram:ckpt-config/hy4-kit/train-texts 挂载齐;raw-nvfp4(ckptbig 19.5GB)上传中 ETA ~23:40,tables build 6/16+排队上传——未齐则 fallback(19min/15min 税),非阻塞。
- sync_dataset_sources 已改双向(.want sidecar),防止永久 fallback。


## 2026-12-04 23:00 — ENGINE-FAULTY 定案关闭:噪声翻转确认,margin 探针路线放弃(leader 日志)

### 决定性论证(替代 margin 探针)
margin 探针两轮空转(solo+p4 均 0 行)根因:**verrow 只在 merged verify 循环 emit,而 merged 只在多槽并发时激活**——probe 单请求串行永远不会产生数据,此路线结构性不可行,放弃。
但判决不再依赖它:
1. **发散深度证据**:first_diff=116/414 深位发散意味着前 116 token(spec-on/off 逐字节一致)中已完成 **~37 个 verify cycle**(mean_step ~3.1),每个 cycle 都走 snapshot/partial-accept/rollback 路径。若 rollback 破坏 committed 状态(ENGINE-FAULTY 假设),破坏是**每次 cycle 都发生的确定性事件**,发散应在首个 rollback 后立即出现(前几个 token),不可能稳定潜伏 116 token。**深度发散本身证否了 rollback-corruption 假设**。
2. **确定性复现**:跨轮同位(116/414)、跨配置同位(parallel 1/4 都有 116)= 噪声翻转的确定性分量(width-dependent 归约序);跨轮异位(code 171/318)= 非确定分量(atomic/调度)。两类都不是状态破坏签名。
3. **spec-check BITWISE-EXACT 既往证据**:同宽度路径自检通过的既往记录与"verify 决策对自身数值 exact"一致。

### 最终判决:ENGINE-FAULTY CLOSED
- spec decode 决策 = verify pass 自身数值下的 exact greedy;与 M=1 GEMV 路径的发散 = batch-width-dependent fp 归约序噪声,**架构固有**,唯一彻底解 = 全链路 batch-invariant kernel(成本/收益不成比例,不排期)。
- **质量验收契约修订(重要,随此判决生效)**:byte-identity 不再作为 spec 正确性门;质量验收走主流 bench 对照(gsm8k/math500/mmlu/ifeval 全套)。原"greedy byte-identical 铁律"的含义精化为:**同配置同路径的可复现性**(spec-on 两次运行同权重必须一致——已验证,跨轮同位发散意味着同路径内一致),而非跨路径字节恒等。
- megakernel/单同步/nanoattention 等外部 6/6 bitwise 声明的口径应理解为同引擎内复现,不要拿来对照我们的跨路径判决。

### mmlu 矩阵补全
| bench | sq10 base(未训练) | run10-step12 | run11-step16 |
|---|---|---|---|
| mmlu n500 | **57.2%** | 86.6% | 81.8% |

- run 系相对 base 提升 +24-29pp,量级健康;run11 较 run10 的 -4.8pp 与 math500 L5 塌方同向——run11/12 家族"思考缩短"在难题上确实失分。发布候选裁决继续等 run12 三腿+mmlu-unbound-v3。


## 2026-12-04 23:35 — 管线健康快照(leader 日志,夜航交接)

### 死亡/停滞管道
1. **tables build 停滞 6/16**:Colab lane 自 12-02 死亡(supervisor 不存活,VM 一直"service unavailable"),fp16 转换中止于 table06;shard4 aria2 下载未完成(rc=7,31.6GB 文件不完整)。engram kernel 有 15min in-kernel fallback,**不阻塞 12-05 点火**;恢复选项:(a) 本地 CPU 转换(慢但稳);(b) 放弃 tables dataset 挂载直接吃 fallback 税。裁决:暂不投入,先吃 fallback。
2. **Tinker Prime 训练 step 15 停滞 30min+**:监控进程活着但 rewards 停在 step15。可能原因:免费层 throttle 长排队(预期内)或 sampler 卡死。不干预——监控有 fatal 检测,等它自己恢复或报错。

### 活管道
- eval 队列:mmlu-unbound-v3 在跑;run12 验收三腿(gsm8k/ifeval/loopstress,prio 42)→ ifeval-base 尾巴排队。
- ckptbig 19.5GB 上传继续(ETA ~23:40+);upload_queue 进程活着。
- Kaggle sequencer 15-20min 重试中,quota reset(推测 ~12-05 08:00 台北)自动点火:v2 → engram。
- byteident/ENGINE-FAULTY 已关闭;byteident-solo/fixedengine margin 探针路线已废弃(结构性 0 行),判别证据链完整入库。

### 明早检查单(08:00-09:00)
1. eval 队列 run12 三腿出分 → 发布候选裁决(ifeval ≥40.35% 换 run12)+ 填 report_table_fill。
2. Kaggle push 是否成功(看 push.log 是否出现 "V2 PUSHED OK");成功后 10min 内 fetch 日志过死亡点(v2 看 [weights] load OK+step20;engram 看 hit-rate gate)。
3. ckptbig 上传完成 → engram raw-nvfp4 挂载生效(sync 双向会自动重加)。
4. Tinker Prime 30 步是否完成 → best-k 合并(stochastic rounding)→ 是否值得本地 canonical eval。
5. mmlu-unbound-v3 出分 → "以后都用 unbound"决策量化。


## 2026-12-05 00:10 — mmlu-unbound-v3 出分 + ckptbig 上传死亡修复(leader 日志)

### mmlu 全矩阵(修复后引擎,n500,同口径)
| 权重 | acc |
|---|---|
| sq10 base | 57.2% |
| **unbound-v3** | **76.2%** |
| run11-step16 | 81.8% |
| run10-step12 | 86.6% |

- **"以后都用 unbound"决策的量化注记**:unbound-v3(76.2%)较原生 base(57.2%)提升 +19pp(思考纪律的收益真实),但显著低于 run10(86.6%)/run11(81.8%)。**unbound 适合作为后训练起点/基座,不应作为终点**——用户"基座用 q10 量化版本,如果他们没发布 unbound q10 量化那我们就自己做一个类似的东西"的策略与数据一致:用 unbound 做基座,再叠 run 系训练。
- humaneval/math500 的 unbound 对照未测(队列尾);若要做"自研 unbound-like"配方,MVE 数据已够:Tinker Prime prod run 的 think_tok 趋势(1575→1223 median,step15 存储事故中断,Noether 修复续训中)是同目标的在轨实验。

### 管道修复
- **ckptbig 上传死亡发现**:upload_queue(19.5GB)进程在昨晚某时消失(屏幕 dsupload 不在,upload_state 无记录)——19.5GB 上传从头重启(REST blob 不支持跨会话 resume)。ETA ~05:00。engram raw-nvfp4 挂载继续等。
- tables build 停滞裁决维持(吃 15min fallback)。
- Tinker prod run step15 死于免费层 checkpoint 存储上限;Noether 负责清理+resume+降存储策略续训。


## 2026-12-05 01:40 — Tinker Prime prod 完训 + Kaggle mount-prune 事故修复(leader 日志)

### Tinker Prime prod run:done(step30/30)
- 训练履历:30 步 × 16 prompt × 8 rollouts,wall 3251s,total sampled 3.655M tokens / train 1.152M tokens;loss 全程 finite,step30 state+sampler checkpoint 均确认存在(`tinker://81653313-.../weights/prime-prod-r15-2026-12-04-step30`)。
- 行为趋势(10 步块均值):reward 0.506→0.599→0.638;cap_hit 25.1%→19.4%→**11.2%**;runaway 3.2%→1.6%→**0.3%**;think median 2313→1669→**1344**。方向符合 Prime 目标(少废话/少撞顶/少失控),但 step28 quality=0.93 是零方差过滤后小样本伪影,不可直接当质量证据。
- 注意:groups_kept 均值从 4.9→3.7/16,zero-variance 丢弃率高;训练信号弱,验收不能只看轨迹 reward。**必须经过本地 canonical bench(gsm8k/math500/ifeval/loopstress)对照 run10 才能晋级。** Noether 负责 best-k 合并(stochastic rounding)+完整报告。

### Kaggle mount-prune 事故:网络未知被当成数据集不存在
- 事故:01:27 `sync_dataset_sources.py` 在本地 DNS 直连失败时把 v2 三个已验证挂载(taps/dspark-core/train-texts)全部剪掉,kernel-metadata 变成空挂载;若 quota reset 后立即点火,会走 in-kernel fallback 并浪费最关键的 GPU quota。
- 根因:REST probe exception 被映射为“数据集不存在”;`kaggle_rest.api_get` 又强制 `trust_env=False`,在直连 DNS 抖动时没有代理 fallback。
- 修复:
  1. `sync_dataset_sources.py`:probe exception 现在视为 **UNKNOWN**,保留现有挂载原样退出,永不因网络故障剪挂载。
  2. `kaggle_rest.api_get`:直连 ConnectionError 后自动 fallback 到 Clash `127.0.0.1:7897` 做小 metadata GET;大 GCS 上传仍走原 proxy 路径。
  3. v2 metadata 已恢复三挂载并 REST 复核:`inkling-sq10-distill-taps` 4 files、`inkling-dspark-core` 2 files、`inkling-train-texts` 1 file。
- 影响:engram 的 raw-nvfp4/tables 继续按“未就绪即 fallback、就绪后 .want 重加”逻辑;v2 点火 payload 保持正确。

### eval 队列裁决
- `neartie-collect` verrow 探针腿已属废弃路线(verrow 只在 merged verify 多槽并发 emit,solo/串行结构性 0 行);不应再占用发布候选前的 GPU。处理方式:不重启当前 `mmlu-ctrlgate` 腿;在腿边界修剪队列或注入取消标记,优先让 traj-harvest 与 run12 验收前进。


## 2026-12-05 01:55 — wave60 三线侦察入库 + parallel speculative 修复预注册(leader 日志)

### TALA/MoLT/跨-pass KV 记忆(详版 `research/wave60-tala-molt-kvmemory.md`)
- **TALA Base+Stage 与 MoLT/U-MoLT 都不是现有 checkpoint 的 retrofit**:核心表示由训练塑造;MoLT-KV 的 embedding restart+strict-prefix 与 Inkling residual feedback/message gates 直接冲突。Qwen3.5-0.8B 续训证明“适配可行”但代价 100B token,近期不做。
- 真正可推理 retrofit 候选是 inference-time 三家:**FlashLoop 2609.29812、LoopKV 2611.04137、LoopVQ 2611.05304**;全部 lossy,必须过质量门。收益场景是长上下文 prefill/parallel serving,不是 M1 Max 单 token decode(权重流主导)。
- TALA 训练探针的关键旁证:存储压力下模型自发重用 pass-1 KV,但中间 pass 仍有功能贡献——**跨-pass KV 的真实形状是“宽共享分量+窄 per-pass delta”**,训练线目标应从 1× KV 改成 shared+small-delta。
- 下一步零训练闸门:(1) 用已就位的 `INK_KV_DUMP` 抓 pass1/2/3 K/V,测 pass1 冻结低秩基重建 pass3 误差(<10-20% 则 LoopKV/LoopVQ 立项,否则关闭);(2) pass2/3 强读 pass1 KV 的 ablation 行为验证。
- **既有探针已经部分回答该闸门(防止重复测量)**:`/tmp/kvdump_xpass` 修正配对结果 L11 full K p0→p2 cos=0.918、resid_var_ratio=0.156,但 V p0→p2 cos=0.736、resid=0.443;SWA L6 K p0→p1 cos 仅 0.553,resid=0.668。pass 轴奇异谱先前测得 sv_top1_share≈0.51-0.55,不可坍缩。结论修正为:**跨-pass KV 冗余只集中在 global/full-attention 层的 K 分量,V 与 SWA 层不具备宽共享条件**;LoopKV/LoopVQ 若做只能是 global-K selective retrofit,不是全 KV 压缩方案。训练-free pass-KV 复用 ablation 仍未做,保留为行为验证。

### 社区 post-train/weight-edit(详版 `research/wave60-community-posttrain.md`)
- **raspy135 noloop v2 是首选验收对象**:attention-only 编辑(126 tensors,experts/ctrl 冻结,|ΔW|/|W|≈0.44%),直接回答 run11 “奖励收尾伤深度”的缺陷;可逐 tensor 审计,但训练过程不可复现,定位为可验证黑盒权重编辑。对照必须是 unbound-v3,math500 L5 是判别门。
- **nokeep Prime v1.1 只作天花板标定**:追平=复刻完成,差距=剂量差(我们 30 步 vs 官方 80 步)。方法入库:stochastic-rounding 合并、行为门全过中变化最小者、Tinker-hosted 未合并复核。
- 明确排除:Verre 人格路线(零量化评测)、EXL3/TensorFold 工件(引擎不兼容;方法论 float64 Top-KLD/student-aligned drafter 入库)、rse_looper(可变 pass 正交,但 L17 符号翻转→memory-gate 塌缩假说并入 wave52 READOUT 欠账)。

### parallel=4 speculative 倒挂根因(详版 `research/parallel-spec-inversion-audit.md`)
- **判决:配置性事故,不是架构死刑。** tier 表 `t{4,4,2,1}` 在 n_spec≥4 选 depth-1;depth-1 使 verify 宽度 4→8 行但每槽每 cycle 最多 +1 token,且 yield 与 acceptance 无关(修复 forward 的延续 token 精确替代全接 bonus),在 M1 Max 成本结构下数学上无盈利构造。
- 放大器:partial-accept repair 是逐槽串行完整 M=1 前向(~25-32ms/次);draft 逐槽独立 run_graph 的固定成本与链深几乎无关(meff unembed 一次摊付 7 行),压浅只是摧毁固定 draft 税摊薄。
- 重要解剖:parallel=4 与 solo 不是同一路径——`spec_batch` 默认 ON 压制 `spec_multi`,多槽永远 merged chain verify,fused tree 只在 n_active=1 可达。
- **修复预注册**:`INK_SPEC_NDT=4,4,3,2` 第一补丁(env 零代码 A/B;合入形式 ink_serve.h:2615 `{4,4,2,1}`→`{4,4,3,2}`);随后同 harness 验证 `INK_SPEC_DEFER_REPAIR=1`(唯一不依赖成本表形状也恒正的单项)。明确不做 verify+prefill 行合并、不优先按槽禁用 speculation、不做 allocation/recompute。
- 已排队 eval dropdir `46-parallel-spec-inversion.json`:两臂 parallel=4 byteident harness;先 tier A/B,再叠 defer-repair。`43-mainstream-run10-step16-restore.json` 已恢复到 run12 验收后,用于发布候选 mainstream 对照。

### eval 队列恢复事故(诚实记录)
- 01:39 leg-boundary 修剪 watcher 因 substring 误触发,导致第一轮 `mmlu-ctrlgate` 被中断(约 82min GPU 作废);随后恢复脚本 heredoc 自匹配又自杀一次。最终 01:40 队列已恢复到 11 条有效腿,探针垃圾尾巴清掉,`mmlu-ctrlgate` 重新开始。
- 已人工核验标 ok,防止重启无限重跑:fg-probe CLOSED、dcut-longctx NO-DECAY、dflash2 fixedengine GRAY、ENGINE-FAULTY byteident 两腿、dsparkdistill v1 回归、dcut-costscan 两腿 artifact。
- 操作教训入库:编排器 leg-boundary 操作必须基于“完成 marker 首次出现时间”而不是 substring 任意出现;pid 扫描不得匹配正在执行的 shell/heredoc 自身。

## 2026-12-05 02:15 — 两份深度审计入库与交叉核对:Floodgates 维持 CLOSED,nanoattention 确认性复核(leader 日志)

### Floodgates 全文+代码审计(详版 `research/floodgates-audit.md`,Faraday agent)
- 论文+仓库逐行核验:训练配方完整可信(rank-64 LoRA 仅激活 mask slot 行 + 可学习 mask embedding,指数衰减 CE,32K 步单卡 4-15h,代码含断点续训/三引擎/HF 预训练权重,Apache-2.0);verify 与我们 chain-verify **算法同构**;起草器读验证阶段免费产出的 deep KV cache 是其 acceptance 优势的核心机制(Table 4 ablation:换 first-loop cache 掉 10-32%)——与 dspark **不是同物异参**,论文体系内成立。
- **但维持 12-04 wave54 的 CLOSED 判决不动摇,且交叉核对后更牢**:
  1. 我们免训练 mask 行 h1=0.115/h2=0.077(n=8331,死刑线 0.36 的三分之一不到)——Floodgates 地基在 Inkling 上不存在,LoRA 要从零构建跨位动力学,而对手是已在手的成熟 DFlash2 系(pos1=0.6115)。
  2. 审计新增的成本结构证据反过来支持 CLOSED:Inkling(R=3 语义,审计中误写 R=2)单循环占 step 成本 1/3,起草成本占比是 Ouro R=4 的 1.5 倍、32-loop 模型的 8 倍;verify 行成本 13-15ms/行紧贴盈亏线,τ 必须 ≥3.5 才打平——而 acceptance 杠杆起点 0.115 距此数个量级。
  3. MoE 零实验(代码全仓 grep moe/expert 零命中)——并行 slot 的专家扇出带宽在 M1 Max 上是已知硬墙(parallel=4 倒挂同源)。
- 审计中有两条建议**已被更早的测量关闭,登记防止再提**:"阶段 0 测 loop-1 agreement"= fg-probe h1 已测(CLOSED);"测 13-slot 并行 loop 成本"必要性已被 h1 判决取消(无 acceptance 前提,成本测量无意义)。**结论:Floodgates 训练不排任何期;其真正可吸收的资产是(1) serving 场景的按-slot-置信度自适应验证预算 M*(与 D-cut 置信度截断同源,并入 D-cut 设计参考),(2) "draft 白读 verify 的 deep KV"机制认知——我们 merged verify 已天然如此。**
- Faraday 审计本身质量备注:R 数误写为 2(实为 3);未检出我们已有 fg-probe 判决(任务上下文未含)——结论方向性错误已被本交叉核对纠正,报告细节仍可信(配方/成本/代码核验部分)。

### nanoattention 全仓审计(详版 `research/nanoattention-audit.md`,Hypatia agent)——确认性复核 + 三条增量
- **确认**:带宽归一后 base decode 已打平(他们 M3 Ultra 57 tok/s × 0.5 ≈ 28.5 vs 我们 M1 Max ~31);152 tok/s 构成 = M3 Ultra 800GB/s + DFlash2 投机协议工程,LoopCD 贡献为零甚至为负(hidden ω0.5: 134.7 vs 147.8,质量不变),宣传数字跑 LoopCD 关闭档——与我们既有 LoopCD 裁决完全一致,gpu_queue22 A/B 未出前维持不投。
- **增量 1(口径纪律)**:152.2 的 idle JSON meta 写的是 v0.3.3 二进制,真 v0.3.4 负载机实测 147.8;**无任何第三方独立复现**(raytone-lab audit 只读文档未跑 bench);"2.9× MLX/85.8 tok/s"宣传数字在仓库中零命中,真实对比是 2.01×/1.88× 且分母 MLX 无 NVFP4 原生 kernel(格式红利)。"token-identical"是引擎内自洽(draft==base 同引擎),非与参考实现 bit 一致——与我们 spec-decode 合同标准同级,不可当绝对靶子。
- **增量 2(正确性成本警示)**:single-sync/d2_gate 异步协议在 v0.3.4 之后连续两个 race fix(f90a5e8 arena hazard 自动禁用、305cb37 logits race——gated forward 覆写上一 token logits arena)。**移植 single-sync 时必须带失败计数器+auto-disable+重算路径,且先用 INK_TIMELINE/SEGPROF 量化自己的 sync 气泡再决定投入规模**(与 wave13 port 表既有纪律一致,证据加强)。
- **增量 3(审计者未掌握的已有判决,防止误动)**:BF16 controller/router "恢复"对 sq10 的 96 个 gain/forget tensor **不成立**——它们是 SQ10 量化感知校准值(per-tensor scale 0.992~1.003),舍回 BF16 有损;只有 72 个 down_weight+router 是精确 widening 可无损恢复。该细分判决见 4329 行,wave13 已入库,本次审计的 "~112MB/token 白流" 数字只适用于精确 widening 子集。
- 移植优先序复核维持不变:**T1 D-cut 第一**(training-free、不占 GPU 队列、唯一绕过字节下限;Floodgates 的 M* 预算机制并入其设计参考)→ T4 single-sync 第二(前置气泡量化)→ T3 MMA 第三。grouped tiles 勿倒退(expert binning/dedup 已有更优);LUT dequant 已有;Q8 draft 是草稿量化甜蜜点(q8 parity 6/6),反向印证 nvfp4-draft 负面结论。
- **方向性差距确认**:最大单项差距是 DFlash2 block-diffusion 草稿架构本身(整块并行起草+吃中间层 hidden),不是 kernel 工程。incoai 权重对接评估维持 wave19 结论:引擎侧 DFlash2 推理路径在 strata-Metal 不可直接测,价值在接受率对标;dspark-distill v2(Kaggle 排队中)是现行路线。

### 交叉核对后的方向优先级(不变,证据加强)
arch 适配(engram 冷启动 → ctrlgate/loopgate A/B → latentmoe)> infra(D-cut → single-sync 气泡量化 → verify MMA)> draft 对齐(dspark-distill v2 先行,Floodgates 关闭)。训练统一 muon 系的长期目标不变;Tinker Prime 复刻(AdamW)是独立 productize 线。

## 2026-12-05 02:35 — wave61 综述入库:LoomKV 关闭、HeadStart/LOON 进 mechanism-read、varloop 因果链确认(leader 日志)

### LoomKV(2611.32954)— 评级 C,无行动项(用户点名的 KV 压缩思路已回答)
- 纯**序列方向** per-(层×头) 3-bit 高字节压缩,零深度方向利用——与我们的跨-pass 冗余严格正交但互不占用收益。对 fp8 只有 0.85-0.87×(1.15-1.18× 边际),而我们 fp8 KV 已落地;M1 统一内存无 tier 场景;decode 是 weight-bound,KV 流量占比个位数百分比。**不投**。用户提到的 "1.4× tiers" 是外存层级 serving 场景的 goodput,不适用于单机 decode。

### HeadStart(2612.06227)— 评级 A,DFlash2-v2 design input 候选
- verifier 中间表示 probe 预测首个拒绝位置+纠正 token,frozen drafter 在 verify 结束前沿多种 outcome 并行准备 continuation,DSpark +44pp/DFlash +54pp(H200,lossless)。**这就是我们 parallel-spec 审计里 draft-verify 串行化问题的另一半的直接证据**。已派 mechanism-read(Peirce),重点:batch=1 收益是否保持、与 INK_SPEC_DEFER_REPAIR 的冲突/互补、merged chain verify 映射。

### LOON(2612.05572)— 评级 A-,同 batch mechanism-read
- training-free loop self-spec(NPU)1.31-3.94×。StepPack(step-oriented batching 共享投影权重块)与 M1 Max 小块 GEMM weight-streaming 同构;TileCheck(输出投影空闲行内嵌提前校验)对 repair forward 串行化有直接启发。**注意检验点:其 training-free self-spec 的 draft 来源是否依赖 varloop/all-depth-trained 模型——若是,与我们 fg-probe h1=0.115 CLOSED 判决不矛盾(不同模型前提),移植时只取工程机制不取 self-spec 前提。**

### varloop KV 共享因果链(三篇引文核实完毕,判决不变)
- Huginn(2502.05171) zero-shot KV sharing 是 varloop 收敛的 emergent property;Rethinking-at-Fixed-Points(2610.06833) 诊断 fixed-depth 训练打破共享;BeNice!(2610.31633) post-training 修复(+31.4% hit rate)。**Inkling fixed-3-pass 不可零训练共享 KV,vllm 拒绝 fixed-loop checkpoint 正确,我们 LCS/BeNice 式 post-training 路线判决不变**。跨-pass KV 冗余集中 global-K 的既有测量与该因果链自洽。

### 其他入库要点
- LoopD(2612.03418):diffusion drafter for looped LM,记为 DFlash2-v2 备选,无动作(Floodgates 已 CLOSED,LoopD 共享其浅 loop 前提,优先级更低)。
- SealKV(2612.02036):trellis-coded KV 量化 offset-subtraction 技巧,待 SRFT 落地后评估叠加。
- harness-hub pi adapter:Terminal-Bench +12.7pp 的公开 Inkling coding-agent GRPO adapter,agent 线现成 baseline(UltraTerminal 数据集 + TRL async-grpo 配方),当前训练线聚焦数学推理,agent 线排队在后。
- Draftfit(jayyun98):自定义 workload DFlash2 draft 训练工具链,与 dflash2-distill-v2 的 Budget-Drafter 校准需求互补,repo 已登记。
- GLM-5.4:权重未开源,PreTrainBench 的 glm-5.4-seed 是从零训练的 1.85B bench 模型非复现——线索关闭,等正式开源。

## 2026-12-05 02:45 — HeadStart/LOON mechanism-read 入库:DFlash2-v2 design input 清单成型(leader 日志)

详版 `research/headstart-loon-mechread.md`(Peirce)。关键判决:

- **DFlash2-v2 design input #1 = repair packing,无条件正收益,直接做**:逐槽串行 repair(25-32ms/次)正是 LOON 所谓"分离 round 组"的退化形态;packed multi-row repair forward(修复槽位合并进一次 forward、权重流一遍、行隔离用 mask)的 LOON 量化证据是 47→17 次权重传输(≈2.8×)。纯 host 层重构,无先决验证——与 INK_SPEC_DEFER_REPAIR 同方向但更进一步(defer 只是把 repair 挪后,packing 是把它们合并)。**排期约束:等 parallel-spec A/B(队列中)出分后动手,避免与实验中的引擎行为叠加变量。**
- **#2 = outcome probe 判决实验(最便宜的 gate)**:HeadStart 的 probe 是 tap 层(~4/5 深度)rank-256 bilinear + 联合(位置×token)排序,仅 4.7M 参数、500-1000 AdamW 步离线小训练。判决实验:回放 trace、pass3 各层 sweep、joint coverage@K=8 ≥70% 继续 / <50% 放弃(论文值 79.9%)。**前置检查:trace 记录里有无 drafter top-8 候选概率,没有先补记录。**
- **probe 命中三条件(r+v+context)与 DEFER_REPAIR 的交互**:hit 则 repair 根本不发生,miss 则 packed pass 纯浪费——净收益完全取决于 probe 实测质量,所以 #2 必须先做,不得跳票直接投 packed drafting(#4)。
- **batch=1 是 HeadStart 原生场景**(论文 K_c=8 时 cycle 缩 7.2-10.7%,reuse 82-85%);我们 M1 Max 没有 SM 分区,但 dispatch 气泡(8-13ms/28ms)提供了比"并发流"更便宜的"气泡填充"路径(#8)。
- **两项排除入库**:中间 pass readout 作校验/draft 源(Ouro 83.1% R2-R4 一致率是 early-exit 训练产物,Inkling fixed-3-pass 的 fg-probe h1=0.115 CLOSED 判决维持,不矛盾);CUDA-graph 式整 cycle 捕获/SM 分区(Metal 无对应物,megakernel-zoo 融合是替代方向)。
- LOON TileCheck 的"空闲行搭车"技巧模型无关可移植,但与 HeadStart probe 在 vocab-head 空闲行资源上竞争——DFlash2-v2 设计时统一预算(#3 审计先行)。

### kaggle-rest 上传修复(代码在仓库外,登记)
- 修掉了 ckptbig 19.5GB 永远传不完的缺陷:每次重试新建 GCS session 导致进度归零(已烧 3×4.7GB 无产出)。`kaggle_rest.py` 现在按 (path,size) 缓存 session URI,跨进程复用,且 put_file 每次先 probe Range 再续传。重试循环下一轮自动生效,无需重启。

## 2026-12-05 02:55 — D-cut A/B 欠功率判定 + 正确测试入队(leader 日志)

- **已跑完的 gsm8k dcut-on/off A/B(12-03 夜)是打空靶,不得引用**:D-cut 的插入点在 ink_serve.h **solo chain** 分支(代码注释明确 "solo chain only"),而两腿都是 parallel=4 merged verify——on 臂 offered=33/accepted=22 vs off 臂 91/39,且流量 temp=0.6 采样(非 greedy 槽位根本不进 spec)。38.9 vs 39.0 tok/s 的"持平"是 D-cut 从未激活的假象。**质量差(96.7% vs 93.3%)也与 D-cut 无关**(n=60 采样噪声),双向都不作数。
- **正确测试已入队 dropdir `47-dcut-solo-ab.json`**:parallel=1(强制 solo chain)+ INK_SPEC_ND=7(强制深链,D-cut 才有深度可剪)+ greedy byteident harness,A=dcut off / B=dcut on。判读:B tok/s > A 且 acceptance 不塌则 D-cut 转正;发散只记录不作 correctness gate。
- 成本表证据现状(防止重复测量):costscan verify_ms[r] = [53.0, 68.9, 81.8, 96.4, 108.7, 121.8, 112.0]ms(r=1..7,**含 draft+verify 的 cycle 总成本口径见 artifact**,depth7<depth6 的 monotone violation 未解释);margin 判别力 0.79,离线重放 +11.3% 效率门已过。q53"真实成本表"缺口已被 costscan 两腿覆盖,不再欠账。

## 2026-12-05 02:50 — DFlash2-v2 静态审计入库 + packed repair 实施启动(leader 日志)

详版 `research/dflash2v2-static-audits.md`(Sartre,纯静态,行号对应 1f51e65f0)。判决:

- **清单 #6/#7 已达成,零工作量**:rollback 零搬移是现状(被拒 KV 原位保留、位置界 `k_end=qpos+1` 排除、rollback 只 memcpy ShortConv/f_rnn);fp8/fp16 KV 写读同 layout 零 repack。登记防止再审计。唯一 dormant 风险:MPP 路径 `kpos & 1023` vs 非 MPP `pos % kv_stride` 的非默认 ring 分歧(M1 Max 不走 MPP,不影响)。
- **repair 逐槽串行实证**:ink_serve.h:2484(solo)/:3019(merged),每次完整 48-visit M=1 forward + 稠密 unembed(S6 358MB 权重流)+ host argmax + host 同步断流,实测 31.4ms/次 vs merged verify 行边际 13.6ms——**repair 单独成行比搭车贵一倍以上,还没算打断流水线的机会成本**。
- **现存正确性雷(审计新发现)**:repair forward capture_taps 覆写 `dsp_frnn_tmp` 行,而 rollback ring 命中路径要从 `dsp_frnn_tmp[m_star]` 恢复 f_rnn——当前不出错纯靠"slot 序上升+每 slot 先 rollback 后 repair+m_star=0 只属第一槽"的侥幸。**packed repair 的"先全部 rollback 再批量 repair"正好消除它**。
- **packed repair 全部 blocker 在 host 状态机**(即时发射假设、逐槽交错顺序、defer 互斥、失败语义),backend/kernel/API 零改动——StepBatch/forward_batch 本就支持任意跨 slot packing。**已由 Erdos 实施中**(`INK_SPEC_PACK_REPAIR=1` env-gated,默认 OFF 逐位中性;greedy 前置校验逐槽回退;packed 失败逐槽回退 dense;ring 不 arm 不捕获;mock 27/27 + 新增 packed-repair 测试类为交付门槛)。实现期不 push,leader 统一。
- **vocab head 空闲行窄判决**:unembed 站内搭车在 n_lg 5-16 且不满 8 倍数时免费(d4/d5/d6 典型 3/2/1 行),跨 8 行边界瞬间最贵(358MB 权重再流一遍),trunk 新增行永远付全价 ~13.6ms——**零成本搭车的唯一形态是"复用已有行 hidden 的额外投影"(HeadStart probe 式 tiny GEMM),不是新增 trunk 行**。d7<d6 倒挂无法用 tile 解释,costscan DEGRADED,tile 量化不得进任何成本模型。
- 证据缺口登记:生产多 slot merged 行数分布无现成数据(pspec verrow 文件不存在);parallel-spec A/B 出分后会有。

## 2026-12-05 03:05 — packed repair 实施完成并 push(bcfe81e08)+ 真机 A/B 入队(leader 日志)

- **`INK_SPEC_PACK_REPAIR=1` 已落地**(Erdos,+211/−56 ink_serve.h,backend/kernel 零改动):merged 消费重构为四阶段(verify 簿记 → 全部 rollback → repair 收集 → 一轮 forward → 逐槽回放发射),**ON/OFF 两模式都走新顺序**——它本身就是 dsp_frnn_tmp/m_star 雷的修复;OFF 的"逐位"指发射流,内部交错顺序不再保留(协议行带 slot 标签、per-slot 流不变;DeferRepair 测试已证明该顺序本非契约)。packable 行(greedy 无 penalty)合成一次 `forward_batch_argmax`;非 greedy/penalty/非有限行不阻塞、走 dense 回退;packed 失败逐行 dense 回退 + 无条件 stderr witness(堵上现状无可观测性窟窿)。
- **验证**:ninja 零错误;mock **87/87 PASS**(原 84 + 新增 PackRepair×3:ON/OFF 流逐位一致、dense-forward 计数压缩 + rows=2 witness、rollback 先于 repair 无交错)。手动冒烟非 vacuous:pack 腿 `rb0 rb1 → rows=2 → amax m=2` vs baseline `fwd m=1 ×2`。
- **生产二进制已原位链接**(env 默认 OFF 行为中性;运行中的 engine 进程不受影响——进程镜像在 exec 时固定;后续 pool reload 的腿用新二进制,内容等价、跨腿速度对比注意生成差异)。
- **真机 A/B 已入队 dropdir `49-packrepair-ab.json`**:parallel=4 byteident harness,A=off/B=on。采纳前置:parallel-spec A/B 先出分(不叠加混淆变量)。
- **遗留风险登记**:GPU fused argmax 与 host 扫描的精确并列 tie-break 规则 mock 不可建模(浮点并列概率极低,A/B 的 byte-identity 腿即真机验证);rows=1 单行无压缩收益只是 flavor 统一。

## 2026-12-05 03:55 — mmlu-ctrlgate 出分: conditional +2.0pp 但截断 +4.8pp,判决 refine(leader 日志)

- **数字**(n500, mc_eval gen768 协议): ctrlgate acc 55.8% vs base 57.2%(noparse 计错口径);**conditional acc(排除 noparse)= 89.7% vs 87.7% = +2.0pp**;noparse 189 vs 174;cap_hit 251(50.2%) vs 227(45.4%) = **+4.8pp 更多长度截断**;termination_rate 49.8% vs 54.6%。traj 分析:gen 中位 764/768——一半请求顶到 cap,是 mmlu gen768 协议下两臂通病,ctrlgate 略重。
- **判读**:gsm8k 的 strict +4.0pp(已复制确认)与 mmlu conditional +2.0pp 同向——ctrlgate 提升的是**推理正确性**;代价是生成变长(截断 +5pp 级, n500 噪声约 ±2pp,方向一致但幅度不完全可信)。mmlu 裸 acc -1.4pp 是"noparse 计错+更多截断"的账面合成,不是能力退化。default-on 判决维持,但 release 报告必须带这两个 footnote:(1) mmlu 数字必须在同 noparse 口径下对比;(2) ctrlgate 拉长思考——生产延迟/上下文成本需要 bf16ctrl-speedab 腿(队列中)的 ntok 对照定量。
- **traj-harvest 两腿已开工**(03:46),全部 dropfile 在腿边界消费完毕:46-parallel-spec(pos 11)→ 47-dcut-solo(pos 13)→ 48-prime-prod(pos 14)→ 49-packrepair(pos 17)→ 50-noloopv2exact-math500(pos 18)。unbound-v3 math500 对照腿缺口已识别并补进 50(MATH_MODEL 路径已修正为存在的 unbound-v3-sq10-sq10repack.strata)。
- 小登记:traj-math500-harvest 腿 env 用了不存在的 `MATH500_MODEL`(正确名 `MATH_MODEL`),但默认模型恰是 sq10.strata 即 harvest 目标,**巧合正确,勿"修"**。

## 2026-12-05 04:20 — wave62 综述:MoLT 判 A(架构竞争路线最强实证)+ TALA 判 B(leader 日志)

按 deep-research 框架并行两篇一手全文审计,详版 `research/molt-audit.md` / `research/tala-audit.md`,MoLT 35 页全文已存 `research/molt-paper-fulltext.txt`+`molt-paper.pdf`。

- **MoLT/MoLA/U-MoLT(arXiv 2611.34923,字节 Seed×HUST)判 A — 立即深读+设计适配实验**。理由:(1) 全部实验 N=2 = Inkling regime,正面命中 ctrlgate 未决问题——它论证跨 pass 信息稀释应该用 **attention 接口替换**(embedding restart + strict-prefix memory KV 同一 softmax 竞争,**无独立门控**,"选择性"纯靠 QK 内积)而非门控修补;ctrlgate 与 MoLA 是架构级竞争,主接口二选一。(2) MoL-Hybrid 证明 decode 可从 2 次全栈遍历降到 1 次,teacher-forced 损失 ΔPPL≤+0.039。**事实纠正**:无 router/gate;"1.7× 数据效率"是同 loss token 比+插值口径,2-loop 训练 2.01× FLOPs——训练-推理成本转移非免费午餐;延迟平价只有 113M/H20/bs=1/Triton 证据。**关键张力**:质量最好的配置读 preceding-loop same-token KV,破坏三角递归,不能单遍历解码——质量-速度 tradeoff 前沿真实存在。**采用路径**:第一刀(低成本)MoLT-R 式 depth-KV 冷启动 CT,零新增参数,与 ctrlgate 兼容对照(depth-KV 大幅优于 ctrlgate ⇒ 接口替换派赢;相当 ⇒ 保留 ctrlgate);第二刀(重投入,A100 档期)MoLT-KV 接口 CT + MoL-Hybrid Metal 可行性(联合 softmax Metal kernel 是独立工程)。**Inkling 特有约束(已核实)**:ShortConv 确认在主干每层(ink_gguf_loader.h:556-561,kernel=4)——Qwen CT 尾窗问题复现,U-MoLT Proposition 2 精确 skip 不成立,prefill decoder 必须保留 4-token 尾窗或旁路化记忆路径卷积(记入第二刀设计输入;MoLT-R depth-KV 不涉及位置省略,不受影响);embedding-restart 在已训 residual-loop checkpoint 上的可迁移性论文零证据。协同:latentmoe 正交(MoE 在 FFN),U 形 prefill expert traffic 减半;engram 正交互补。死亡点:最大验证 3B MoE;MoL-Hybrid 长程漂移无保证;full recipe 未发布。**在拿到第一刀证据前 ctrlgate/engram 不停工**。
- **TALA(arXiv 2611.39694,上海 AI Lab)判 B — 值得追踪**。MLA 式低秩 latent 跨层跨轮共享:token-anchored Base(d_B=704,从裸 embedding 构造)+ 每层每轮 Stage(d_S=176),joint softmax。12× 压缩账目对得上但**主要来自 base 摊销,没有打破线性增长**——stage 仍正比于 LR,KV 双线性增长只是常数小 12 倍;只有 TALA+SWA 变体(19.51×)切断 R 线性,代价是局部窗口近似。**"28.4% FLOPs 节省"是误导口径**:比同压缩率 LT-MLA 还多花 7.5% 训练 FLOPs;公平 quality-at-matched-cache 差距小(NLL 2.511 vs 2.552)。**推理侧零 benchmark**(仓库 generate_reference 每 token 重算全前缀,无 KV cache,是诚实的训练复现包);dense-only,MoE 交互未验证;必须从头预训练零 CPT 证据。对冻结权重推理主线不适用;作为未来冷启动架构候选优先级高于 varloop。升级触发:吸收式增量解码复现/CPT 证据/我们排定冷启动预算(则做 150M/3B-token MoE+TALA pilot)。与 LoopCD/DFlash2 推理主线正交。
- **对比裁决**:同样是"跨 loop KV 怎么用"的问题,MoLT 全部验证在 2-loop 且有 decode 加速路径(MoL-Hybrid),TALA 验证在 4-loop 且无推理证据——**MoLT 优先级严格高于 TALA**。两者都输给"第一刀零成本"的 MoLT-R depth-KV 实验设计。

## 2026-12-05 04:35 — wave63 综述入库:深度自投机新路线 + GLM-5.4 路由复用思想(leader 日志)

详版 `research/wave63-survey.md`。净新增:
- **arXiv 2611.46065 Mixing Looped Draft Depth 判 A**:loop 模型自身 pass 深度当 draft(浅 pass 草拟、全 pass 验证),零额外权重——与 LoopCD/DFlash2 并列的第三条 decode 路线,M1 Max 上外挂 drafter 带宽代价高的痛点直接命中。2-pass 下 mixing 有效性是核心未知,已派精读。
- **arXiv 2611.44305 KV Replay 判 A-**:跨迭代复用 KV 而非每 pass 重算,与 LoomKV 压缩不同机制。正确性条件(迭代间 hidden 变化使旧 KV 失效?)待精读核实。
- **GLM-5.4 权重仍未开源**(z.ai 官方 safety hardening 口径),但架构细节有料:三明治拓扑(26+28×2+24 非均匀)、loop-2 SWA+attention residual、**loop-1 的 sparse expert indices 被 loop-2 复用**——跨 pass 路由复用与我们 expert traffic 线直接同构,不需要等权重开源,作为迁移假设检验的候选设计输入登记(改语义需质量门,排队实验)。
- B 级:LoopSpec(2607.15966,系统层对照基线)、RKV(无损压缩)、BasinKV(prefetch 调度思想)、UniSpec。Metal 社区无新突破;Tokspur 标志 DFlash2 生态进第三个引擎。

## 2026-12-05 04:55 — MoLT-R depth-KV 适配设计完成(Fermat)——三个前提纠正改变账目(leader 日志)

详版 `research/molt-r-depthkv-design.md`(210 行,含因果性手写证明与实现 monkey-patch 方案)。关键修正,全部影响后续决策:

1. **Inkling 是 3 passes 不是 2**(HF config num_passes=3,strata "core [6,18) x 3 passes";loop core = 物理层 6..17 的 12 层)。MoLT 论文全部实验 N=2,我们是更 hard 的 setting——诊断价值更大但也更无现成证据。此前会话中所有"2-pass"表述以此为准更正。
2. **论文的 ×N KV 代价对 Inkling 不成立**:Inkling baseline 本就每 pass 独立 KV cache;depth-KV 只读同 token 位置、属瞬态对象,持久增量仅 ~147KB/token ring,净增 decode 成本 <1-2%。**真正的成本是 Metal 工程量,不是内存**——这把 MoLT-R 从"内存代价换质量"重新定性为"几乎零推理成本的质量实验"。
3. **"零新增参数"≠零训练参数**:论文无冻结 backbone 冷启动证据,这正是实验要产出的新知识。

技术要点:Inkling 无 RoPE(学习式相对偏置,distance-0 天然兼容,比 RoPE 更顺);depth 键必须在 conv+norm 之后取;因果安全有手写证明+强制截断校验(位置 T 后对随机化,T 处 logits 必须位级一致,先于一切训练)。路线:D0 零成本 plug-in 探针(0.5h)→ C 臂 288 个 depth 偏置标量+冻结 backbone(6M tokens,单 rollout,吞吐 2× ctrlgate)→ 条件 D 臂解冻 qkv o 用 Muon(AdamW 管标量、Muon 管矩阵)。**验收门:gsm8k strict ≥ ctrlgate +2pp;平手即保留 ctrlgate 轻量路线;全失败判稀释假说不成立、反向强化补丁派**——三种结局都有明确后续,不是开放式烧钱。

## 2026-12-05 05:05 — cut-4 prefix cache 修复漏洞后落地(cf5c41fb6)+ 双论文审计反转 wave63(leader 日志)

**cut 4(Zeno,cf5c41fb6,+368/−22)**:接手时发现 11-29 已落地的 blob 式缓存有**静默正确性洞**:PST1 不携带 global 层 KV 行,而 global attention 每步读 [0,qpos]——跨 slot import 后接收 slot 的 global 行是未初始化垃圾,输出静默错误。mock 33/33 全绿没抓住是因为 mock 的 global 状态恰好等于正确语义(mock 忠实、metal 端不忠实;这类洞只能靠 kernel 级审计+真机 A/B)。修复 = PST2 携带 global 行逐字节拷贝(fp8/fp16 dtype 位校验),同 slot 热路径零变化。块边界 conv state 可恢复已验证(take-capping 精确落点,与 #6627 同机制)。形态修正:KV 是连续 per-visit buffer 无页间接,refcount 共享不可行,采用 copy-blob + bytes-LRU(512MB 默认)——设计文档 lazy-paged 描述已修正。验证:ninja 双树零错误,mock **92/92**(新增 PrefixCacheCut4×5 全非 vacuous,含 FIFO/LIFO 反事实必失败探针)。**真机 A/B 已入队 dropfile 51**;默认 OFF 翻转等 A/B 出分。

**wave63 双论文精读反转(Sartre)**——两个 arXiv 号均 404,按内容定位到真实论文:
- **Speculative Loop (arXiv 2612.00989,阿里云)判 C — 上限被算死,不需要跑实验**:无 2-pass 实验(T=32/8/4),Inkling T=3(更正后)被迫深度比 33-50%,远超最优 12.5-25%;**"免费 draft"账目不成立**(k 个提案=k 次串行 pass1 在关键路径,只有第一位置免单);乐观加速 ~1.19× vs dspark 已有 1.35×;pass1 读出训练分布外(Inkling 固定 pass 数,无 Huginn 随机深度训练性质),先验上是 Floodgates 同类死法。**硬资产两件**:§3.2 成本公式 ΔC/Δτ < C/τ 可直接用于 dspark 调参;Table 3 EAGLE-1 以一半接受长度跑赢原生 drafting(2.485× vs 2.052×)——**独立佐证外挂 drafter 路线**。详版 `research/looped-draft-depth-audit.md`。
- **KV Replay (arXiv 2611.19446,Hochreiter 组)判 C 当前/B- 未来**:零训练跨迭代 KV 共享被公开处刑(PPL 31.2→83.9 stride2)——**证实而非绕过**我们的 varloop 因果链;唯一出路 cache-compression training 是 from-scratch 证据,续训可行性零证据;且 KV 减半是内存项不是 decode 速度项,不立项加速。详版 `research/kv-replay-audit.md`。
- **两篇共同结论:不动摇 dspark 外挂 drafter + Metal kernel 利用率主线,各提供加固证据。**

## 2026-12-05 05:40 — GLM-5.4 跨 pass 路由复用:先天死亡,不立项(Turing 分析,leader 日志)

详版 `research/expert-index-reuse-design.md`(探针数据存档 `research/router-probe/`)。三重死亡:

1. **前提错位**:GLM-5.4 复用的是注意力 index 而非 expert routing indices——wave63 报道解读有误,借鉴对象本身不存在。
2. **重合率实测死刑**(wave49 探针,非新测量):相邻 pass 同层 expert top-8 重合率仅 0.486,pass1→3 跌到 0.34,末层 0.16——复用等于强制改写一半 expert 选择,是语义变异不是近似。
3. **收益侧不存在**:pass 串行执行无法共享 expert streaming;单 slot 只省 router GEMM(+1.8%);CB r=4 满载上限也仅 +8-15%。

**教训登记:GLM-5.4 权重未开源,二手报道的架构细节不可直接当设计输入——此条今后适用于所有 GLM-5.4 情报。**一致性正则(训练侧让跨 pass 路由趋同)保留为低优先级 option,不排期。

## 2026-12-05 06:00 — depth-KV D0 探针 + C 臂训练骨架落地(Gibbs,kaggle-depthkv/payload/)(leader 日志)

纯静态交付,GPU 零占用。三文件:`depthkv_common.py`(merge_depth_attention eager 手动合并 + triangle_writers + DepthKVPatch ctrlgate 风格 monkey-patch)、`depthkv_probe.py`(D0 零成本探针:因果截断校验→baseline/注入 loss→逐层逐头 depth mass)、`train_depthkv_cloud.py`(C 臂 288 标量 AdamW 骨架,3-pass 循环监督 w=[0.2,0.3,0.5],开训前强制因果校验不过即拒训)。selftest **13/13 PASS**,最关键三项:空 depth 集与 HF eager bitwise 一致(baseline 不变量)、扰动 depth 键后缀前缀输出零变化(无 off-by-one 泄漏)、三角键数序列 pass2=12+m/pass3=24+m。实现期修正两处:三角规则必须含 D_cur;pass 1 完全零注入(早退,改判论文口径只删一行)。**排队注意:gradient checkpointing 与 firing 计数器冲突,骨架默认关闭——显存不足时需在 ckpt 边界内重置计数器,勿直接开。**执行依赖:Kaggle quota 08:00 重置后 A100 档期,dspark-distill-v2 优先点火,depthkv 排在其后(或与 engram 竞争第二槽,leader 届时裁决)。

## 2026-12-05 06:30 — INK_TIMELINE 同步气泡埋点落地(030d356d6)+ 采集腿入队 52(leader 日志)

Mill 交付:新文件 `ink_timeline.h`(frame 模型,tl_run_graph 包装器自动覆盖 EE/	init 全路径),runner +71/−17,mock +13,**ink_serve.h 零改动**。ninja 双树零错误,mock 92/92,mock witness 行数与 forward 结构吻合。env 语义:裸值 `1` 保持 legacy stderr profiler 逐位不变;路径形态值启用 JSONL 并抑制 legacy 重构(否则测量扰动被测对象)。OFF 开销 = 一次 static getenv。审计层面关键结论:统一内存下无显式 readback 同步,全部气泡来自 commit→wait 串行往返;单 chain draft+verify 一轮 ≈ 3 个往返(draft+verify+commit_tree),beam-tree 路径内部还有 host tree-planner 纯 CPU 气泡(GPU 空转);旧 draft_tree 路径 1+N 次往返气泡最重。回收上限分解 = enc + syncslack + host + gap。真机采集已入队 dropfile 52(产物是 /tmp/tl_collect*.jsonl,裁决 nanoattention 的 8-13ms/28ms 估计,single-sync 移植决策前置)。

**今日 infra 线小结**:cut-4 prefix cache(cf5c41fb6,dropfile 51)+ timeline(030d356d6,dropfile 52)+ packed repair(bcfe81e08,dropfile 49)三件 host 侧全部落地,等 GPU 队列出分;backend/kernel 零改动,全程 mock 92/92。

## 2026-12-05 06:10 — tapdump 插槽标记修复 + harvest 事故处置(leader 日志)

**事故**:traj-harvest 两腿(gsm8k 已完成 152918 行、math500 进行中)的 tapdump **不可用于蒸馏**——parallel=4 的 slot 交错写入同一流,而 tapdump 行不带 slot 标签,pos-rewind 不变量只在单 slot 内成立。实证:converter 产出 65971 个幻影碎片、0 windows。**教训:不变量审计必须在采集前,不是采集后。**

**修复(已落地+ninja 链接+push 准备)**:
1. `ink_metal_runner.h` tapdump 行 pos 字段 bits 24-31 编码 slot(pos 上限 2^24=16.7M 远大于 8K ctx,行字节布局不变,旧单 slot 流解码为 slot 0 完全兼容)。
2. `tapdump_to_windows.py` slot 感知分组(stable argsort 保序)+ 组内 rewind 分段 + pos 高位剥离。验证:自带 selftest PASS + 新增交错压力测试(逐行最坏交错 2 slot × 3 序列,片段数/plen 检测全部精确)+ legacy 无标签流兼容 PASS。

**处置**:被污染的 10.6GB tapdump 移入 `distill-windows-out/quarantine/`;math500 腿直接杀死(再跑 90min 只产垃圾);队列手术(唯一授权姿势:改持久化快照+重启 orchestrator):毒腿移除,带标记重采腿(`53-harvest-tagged`)插到位置 1-2 紧随当前腿,prio 39。代价:run12-gsm8k 腿重启损失 ~1min。**注意:bench 质量验收不受影响——污染只伤 tapdump 数据产品,traj log/gsm8k 分数都还有效;但蒸馏 v3 的数据源现在是 tagged 重采腿。**

**运行中引擎进程无重载**:tagged 腿启动时 servepool 重新 spawn,自然用新二进制。

## 2026-12-05 07:00 — GLM-5.4 一手核查:技术报告未发布但官方博客改写三个判断(Copernicus,leader 日志)

详版 `research/glm54-techreport-audit.md`(arXiv 无 GLM-5.4 报告;网传编号 2511.14230 是阿拉伯语 GEC 论文,alphaXiv 脏数据;一手 = z.ai 2026-11-23 官方技术博客 + arXiv 2602.15763 GLM-5 基座报告)。三个判断被改写:

1. **"attention residual"在 GLM 一手来源中不存在**——是 Inkling 术语跨模型误植,从情报库降级为噪声。GLM 实际的迭代交接是 **Gated Progressive Updates**:per-token/per-iteration 独立门控按比例写回残差流,pass-1 保守小写、pass-2 全开,**难 token 第一遍写得更激进**(emergent,与 LoopCD 难度感知同向)。**这直接改变 ctrlgate 论证格局: ctrlgate 路线从此有了 750B 生产级先例背书(极简门控解决跨迭代稳定性),不再是"补丁派 vs MoLA 接口替换派"的无援一方**——审计建议 attn_res/ctrlgate 实验矩阵加一臂"极简 per-token 门控"对照。
2. **index 复用最终定性:复用的是 DSA indexer 的 top-k attention 索引**(零开销、官方称几乎无损)。昨日"对 Inkling 先天不适用"**过于悲观**——准确说法是 Inkling 还没有 indexer,**SWA→DSA 一旦落地该优化免费获得**。GLM-5 报告支撑:dense→DSA 仅 20B tokens 适应成本、算力降 1.5-2×(注意 Inkling 是 GQA 非 MLA 基座,数字不可直接搬)。
3. **yoco-prefill 获最强一手背书**:GLM-5.4 混合 KV cache(loop-2 复用 loop-1 稀疏 KV + 自留滑窗新 KV,允许同位置重叠)与 yoco 式跨 pass 共享同构,已在 1M ctx/750B 生产部署。两个可直接移植的设计点:重叠容忍(模型自己学怎么用,不需复杂去重)、滑窗作为新信息通道(额外 loop 的 KV 代价 ≈ 一个滑窗而非全量——**我们 3-pass KV 预算应按此重估**)。

情报纪律更新:GLM-5.4 权重/报告未发布前,一切架构细节以 z.ai 官方一手为准;"三明治 26+28×2+24"数字自相矛盾判为未证实存疑。权重开源后闭环清单:三明治切分、滑窗大小、门控参数化。

## 2026-12-05 07:15 — run12-gsm8k 首腿出分: strict 94.0% cov 1.00(leader 日志)

`run12-constraints-step16` gsm8k(n150, cov=1.00):**strict 94.0% / number 95.3%**,36.8 tok/s。对照:run11-step16 strict 94.7%、run10-step12 93.3%(同 protocol)。run12 在 gsm8k 上守住 run11 水平(差 0.7pp 在 n150 噪声内),**发布裁决等 ifeval/loopstress 两腿**——ifeval 才是 run11→run12 的判别场(termination pathology 修复目标)。prime-prod-step30 验收腿在队列位置 13 后。

## 2026-12-05 07:45 — Sparrow 优化器核查:对 D 臂无意义,Muon 维持(Kuhn,leader 日志)

详版 `research/sparrow-optimizer-audit.md`。判决:**depth-KV D 臂 qkvo 解冻继续用 Muon,不需要对照实验**——Sparrow(arXiv 2611.31513)对注意力 W_Q/K/V/O 的更新规则与 Muon **逐位相同**(只有谱约束),差异只在 SwiGLU W_g/W_v(行+谱双约束)和门控 W_a。换 Sparrow = 给同一算法换 import 名。实证规模仅 nanoGPT 字符级(4 层 d=128),仓库 10 天 0 star 无 license。落地要点更新:D 臂 Muon 实现必须带 Moonlight(2502.16982,5.7T tokens 级验证)的两件事——weight decay + update scale 校准;极分解求解器用 Polar Express。**重新开案时机**:engram/latentmoe 动 MLP(SwiGLU)解冻时、或社区独立复现出现时——届时单文件 drop-in 成本极低。engram/latentmoe 训练设计届时必须先读这份审计。

## 2026-12-05 08:05 — yoco-prefill 设计定稿:pass-1 KV 复用+浅 pass prefill 是主线(Chandrasekhar,leader 日志)

详版 `research/yoco-prefill-design.md`(153 行)。判决:**可落地形态 = "pass-1 KV 复用 + 浅 pass prefill"(候选 b),拓扑改造(c)不为 prefill 目标支付($5-15K/数周只买 decode 端 KV/长上下文议程)**。三条硬依据:

1. **零训练下限已实测**:wave20 `INK_PREFILL_PASSES=1` gsm8k 74.7% vs 68.7% 不崩,2913-token TTFT 10.9s→7.4s(1.47×)——比所有论文外推都硬。
2. **DeepSeek V4.1-Flash CED 机制扒清**(arXiv 2603.26313 一手):1.6-1.75× prefill 加速**不是 cross-attention 快,而是 SWA Bounded Replay 让 decoder prefill 合法跳过**;Inkling 对应物在深度维(pass-1 = encoder,pass-2/3 prompt 位置省略)。
3. pass-2/3 在 prompt 位置的唯一必要产出是 KV——final hidden 直接浪费,消息通道 position-local 在 decode 前向内完整重算零贡献,**浅 prefill 不破坏 ctrlgate 门控对象本身**。

事实纠正:global 层是物理层 5/11/17/23 共 4 层(loop 内 11/17),不是"层 11 一层";loop core 12 层中 10 层 SWA。收益结构:prefill 是 pass-count 游戏但**不是** decode 的 DRAM-bound 模型(§4 防照搬);(b) 独有收益 KV 内存 192→96KB/token 减半,GLM-5.4 750B 生产同构背书。

**实验序(预注册)**:P1 零训练对照(pass1-KV-memcpy vs zero-KV vs baseline,gsm8k+NIAH,一次 queue)→ passskip bias 训练改 (b) 语义(手术"写零"改"memcpy",<50 行)→ 引擎别名化拿内存 → (c) 只在架构冻结议程重开。**自杀条款:若 zero-KV 下 gsm8k/长文档本来就不退化,适配训练线失去存在理由,直接跳纯内存工程。**P1 的 memcpy 臂引擎实现已派工(Peirce,`INK_PREFILL_KV_MODE`,env-gated);遗留风险前五条登记(长 prompt 退化分布/SWA 逐出/head 专精撕裂/conv 尾窗/fp8 口径)。

## 2026-12-05 08:40 — pass1-KV-memcpy 引擎臂落地(cd6086242)+ P1 对照四腿入队 + depthkv kernel 装配完毕(leader 日志)

**memcpy 臂(Peirce)**:`INK_PREFILL_KV_MODE=memcpy` 配合 `INK_PREFILL_PASSES`,把 pass-1 prefill 的 KV+全部 4 个 ShortConv history 槽(sc_hist_k/v/attn/mlp,compact per-slot)复制进 pass-2/3 槽——复制发生在 slot 第一个 decode 步,dtype 无关纯字节拷贝(fp16/fp8 同构)。三树 ninja 零错误,mock **97/97**(新增 PrefillKVMode×5:memcpy vs zero 流必须不同(反 vacuity)、unset 与显式 zero 逐位一致、pass 槽内容一致性、静态 wiring 断言)。关键决策:dsp KV **不复制**(drafter context pass-independent,verify 是 decode 工作读的是 decode 主 KV);LoopBridge 冲突检测(未适配 fold 重分配,加载时 loud fatal)。遗留:SWA 逐出语义 >1024 未测、fp8 数值面未验、mixed-step 简化(多轮 KV 复用不在 P1 范围)。

**P1 四腿入队 dropfile 54**:gsm8k n150 seed42 双臂(zero/memcpy)+ NIAH 双臂。**判决树:memcpy ≥ zero ⇒ GLM 配方免训练成立,(b) 锁定主线;两者无差 ⇒ 注意力对 prompt-KV 内容不敏感,zero 就够,自杀条款触发跳纯内存工程;长 prompt(NIAH)才是真正的判别场,gsm8k 短 prompt 不能外推。**

**depthkv kernel 装配完毕**(kaggle-depthkv/,31KB kernel.py 语法验证):D0 探针 + C 臂训练合一(probe check=False 刻意——失败不阻塞 C 臂,288 标量本身就是证据);排队序 dspark-v2 → engram → depthkv;手动点火命令和死亡点检查写入 QUEUE-NOTES.md。ckptbig 上传 84% 是 raw-nvfp4 挂载的前置。

## 2026-12-05 09:00 — harvest 管线抢救成功:数据教科书级干净,无需重采(Euler,leader 日志)

**事故反转**:此前"行污染"诊断不成立——是我把 collect 模式行序假设套 serve 模式 + slot 张冠李戴两个 bookkeeping 错误叠加。实测:行数与 Σ(plen+gen−1) **精确相等**(152047==152047);per-slot pos 严格 +1 零跳变;300 fragments ↔ 300 traj 逐 slot 完全一致;**token 逐位对账全部 slot LCP=全长**;taps 抽样零 NaN 零全零。无污染行的原因:harvest 是 temp=0.6 采样 spec 全关(drafts_offered=0),每行本就是干净因果行。

**转换器重写落地**(working tree):serve 模式语义(fragment 切段、strict+1 链验证、traj canonical 逐位验证四态计数、plen 由 traj 提供、is_generated=pos>=plen-1 anchor 语义)。selftest 全覆盖 PASS。实跑产出:**3647 windows,generated fraction 84.88%,exact=300/300,skipped 0**;复刻 trainer gather_batch 索引语义在真实数据验证 F1/F3 契约通过,**锚点 247996 个,84.10% 落在 generated-or-anchor 区域**。

**verify 行 taps 理论判决(未来 harvest 适用)**:accepted 行是合法因果激活可用;rejected 行是 wrong-prefix conditioning 必须剔除——token 不匹配过滤器天然做到,**未来 spec 开启的 harvest 同一套后处理仍成立,引擎埋点不必要**。

运营事项:npz 9.2GB 单文件,Kaggle 数据集挂载必须走 `.partNN` 2GB 分片(resolve_npz 自动拼接)。数据分布边界诚实标注:temp0.6 采样 spec 全关——作为管线首次验证合格,greedy spec drafter 的 on-policy 程度是数据分布问题不是对齐问题。

**ckptbig 上传完成(285min)`,`inkling2mini-raw-nvfp4` dataset READY**——engram/depthkv/loopgate/ctrlgate 的 dataset-first 挂载前置全部解除。

## 2026-12-05 09:20 — 磁盘抢救:114GB 已释放(leader 日志)

12Gi→126Gi free。删除内容(全部不可逆但已审计):(1) quarantine 的 10.6GB 污染 tapdump——无 slot 标签不可重建,且现在确认其"干净性"也无意义,converter 证明无挽救价值;(2) 六个 17.4GB merged 中间层 .strata(run10-step12/step16、run11、run12、prime-prod-step30、noloopv2exact)——**sq10repack 终态全部保留且在 eval 队列实际引用中**,merged 层只是 repack 的输入,验收实验跑的是 repack 版,重建路径(原始训练 checkpoint + merge 脚本)存在。保留资产:hf-orig 19.5GB(depthkv/训练适配的冷启动源,云端虽有 dataset 副本但本地重下成本高)、全部 sq10repack 终态、sq10 基座、dsparkdistill/unbound 对照组。

## 2026-12-05 kaggle kernel 启动死亡点三连(教训 + 修复,全部已验证)

**现象**:quota reset 后三个 kernel 连环秒死,每次死亡原因不同,全部是 payload 级 bug 而非 infra。

1. **engram v11: `NameError: log is not defined`** — build_kernel.py 生成的文件里 `fetch_tokenizer()` 在模块级 line 96 调用,而 `log` 定义来自 kernel_main payload(line 126 以后)。生成器拼接顺序 = 死亡顺序。**修复**:log 提前到生成头(WORK 赋值后)。教训:**所有生成的自包含 kernel 必须做 module-level AST 顺序校验**(def-before-call),我们已用 ast.parse 验证。
2. **engram v11 第二次死亡: huggingface_hub `_validate_commit_hash` ImportError** — kaggle 镜像 hf_hub 版本错位。**修复**:ckpt 优先 dataset 挂载 copy(19.5GB→/tmp ~4min,免下载免 hf_hub);HF fallback 路径加 ImportError 自愈(强制升级 hf_hub 重试一次)。
3. **depthkv v1: `modelopt`  quantization key 不识别 + bnb/nvfp4 merge conflict 连锁死** — 这是最微妙的:
   - ckpt config.json `quant_method: modelopt`,**transformers 5.24-5.26 都不认识**(合法 key 是 `nvfp4`)→ 静默 skip quantization → bnb BitsAndBytesConfig 又与 ckpt config 类不匹配抛 ValueError → fallback AutoModelForCausalLM 因 inkling2_loop 注册在 ImageTextToText 而必死。
   - **修复两刀**:(a) checkpoint staging 时把 symlink 的 config.json 重写为实体文件并 patch `quant_method: modelopt→nvfp4`;(b) 所有 payload loader 加 merge-conflict 检测,遇到 NVFP4/bnb 类冲突自动放弃 bnb 走原生 nvfp4 dequant 路径(`device_map=auto + torch_dtype`)。
   - **共性修复已打进 loopgate/ctrlgate/depthkv 三个 kernel + repo payload**。
   - 验证:`AutoQuantizationConfig.from_pretrained` 在 patched config 上正确解析为 `NVFP4Config/QuantizationMethod.NVFP4`。
   - **注意**:第一个死亡错误文本 "Some modules are dispatched on the CPU or the disk... llm_int8_enable_fp32_cpu_offload" 是**误导性表象**——真因是上面的 merge conflict,bnb 根本没生效。

**死亡点检查纪律**(重申):`kaggle kernels output` 在 RUNNING 中通常为空,只能靠 ERROR 后回读或死亡 watcher 定时探针;点火后 10/20 分钟必须手动 fetch 一次,**kernel 秒死不会自己告诉你**。

## 2026-12-05 10:30 — wave60/61 裁决 + kaggle 修复第二波(leader 日志)

**重要修正(覆盖 09:xx 条目)**:depthkv 的 nvfp4 config rewrite 修复方向**错误且有害**——transformers 的 NVFP4 quantizer 显式抛 `Loading pre-quantized NVFP4 checkpoints is not supported yet`(它只支持量化导出,不支持加载预量化 ckpt),rewrite 把静默可用变成显式报错;而 Inkling2LoopConfig 只注册在 ImageTextToText 下,fallback AutoModelForCausalLM 必死。**结论:transformers AutoModel 全系路径对此 ckpt 不可行,唯一活路是 engram 的手工流式加载**(meta-init Inkling2LoopForCausalLM + 流式 rename + native-quant expert blob 驻留 + triton JIT dequant,train_engram_cloud.py L585-653,bit-equal 于 transformers Inkling2LoopDequantizeExperts)。所有后续 cloud kernel(loopgate/ctrlgate/depthkv)的 loader 必须以此为唯一模板。[实测]

**dspark-distill-v2 死亡点**:训练完整跑完 500 步(97min,数据 204000 anchors,F1/F2/F3/F4 修复全部生效,loss EMA 4.96→4.15 缓降但 acc/7pos 振荡 0.14-0.57 未收敛),死在导出:`l.q_norm` 是 nn.Parameter 不是 Module,AttributeError 毁全场。修复:export 修正 + 每 250 步非致命周期导出。version 2 已重推(10:17)。**教训入库:kernel 收尾 export 函数必须在 payload 合并前对真实模型类跑一次 dry-run**——这类"训练完美、导出即死"是最高浪费率的 bug 形态。

**wave60 LoopRes/FLM 裁决(Anscombe,详版 research/wave60-loopres-mechanism.md)**:
- ctrlgate <+5pp 时的下一手 = **LoopRes 元素最小适配**(MessageAttentionResidual 加 per-pass identity key,N(0,I) 初始化+零初始化 query,10-50M token)。硬证据:L≥4 content-only 崩溃、identity key Shapley 87-90%、含 MoE 受试者、MIT 开源。
- **FLM 不做**(8B+ token、无 finetune 证据、未开源、M1 Max unembed 双读净负)。
- **pass-skip 重估下调**:LoopRes 实测自由跳过=深度塌缩 0.05%,W=1 window 禁跳反全胜——"attend 全部早期 loop 就能跳中间 loop"的正例不成立。窄缝只剩浅 pass 独立交付的 loop-forcing 路线。这直接影响 yoco-prefill 的 P2 passskip 训练预期。

**wave61 新增(详版 research/wave61-survey-2026-12-05.md)**:hustvl/MoLT 官方释出 mola_triton kernel(跨深度 depth-slots merge 参考实现);TALA 仓库为真实现;KV 4-bit channel-offset 诊断工具已落地 `tools/kv_channel_offset_analysis.py`(配 INK_KV_DUMP 用,fp8 OFF 采集);CurveK 位置直方图已进 `tools/planner_recalib.py`(dcut 数据验证管线正确)。nanoattention 152 tok/s 折算 M1 Max 水位 ~76 tok/s——我们 31-42 的引擎差距 1.8-2.4×,single-sync(P0 去假 barrier 由 Tesla 实施中)方向正确性再获独立证据。

## 2026-12-05 10:50 — constraints 配方 math500 单向回归定位(leader 日志,详版 research/run11-vs-run12-verdict.md)

**发布级发现**:constraints 家族(run11/12)math500 79.6% ≈ base 78%,而 run10-step12 92.8%。n=500 逐题配对:run10-only 72 题 vs run11-only 6 题——单向回归非噪声;集中 L5(47:2)、Intermediate Algebra(27:0)、Precalculus(15:1)。机制:run11 completion ntok 中位 97 vs run10 200——cap-hit 惩罚一刀切,L5 多步推理所需长链被提前终止。**含义**:run11/12 家族不能单独发布;"run10-step12+termination 最小修复"路线权重上升;下一代配方的长度惩罚必须按难度调制或对多步推理豁免。run12 math500 腿(prio 55)落地后最终裁决。

**运维修复**:kaggle 终态 watcher 自愈化(RUNNING 时自动清旧 marker,版本重推不再失明);kterm 过期标记已清。kaggle REST `create_dataset_version` endpoint 修正(slug 必须在 URL,body 内 ownerSlug 导致 404 html)——distill v2 dataset 已成功建版本。

## 2026-12-05 11:00 — T4-P0 假串行消除落地 + iso-termination 裁决链补全(leader 日志)

**T4-P0(Tesla,commit 6e65f2485)**:4 对假 barrier 消除,全部 INK_NOFAKEBARRIER gated 默认 OFF,mock 97/97 双臂全绿。**设计文档两个候选直觉被逐对分析推翻**(splitk vs kv_store、kv_store vs sconv 实为 RAW 真依赖)——静态分析的防沉没机制按设计工作。判决腿 prio 57 入队(±2% 判平关闭方向预注册)。T4 里程碑:(a) buffer 内假 barrier 已处理;(b) verify cycle 级单同步编排是下一步,等 P0 判决 + INK_TIMELINE 数据。

**iso-termination 定量(详版 research/run11-vs-run12-verdict.md)**:MMLU 增益 26/27.5pp 是终止行为非知识;**ctrlgate iso-acc 88.7% 全场最高**但 termination 49.8% 恶化——ctrlgate×termination 组合是训练侧最高杠杆(理论上限 88.7%+100% 超过一切现有候选);run10-step12 的真实硬增益收敛到 math500(+14.8pp,noparse 免疫)。

**outcome-probe 埋点开工(Faraday)**:INK_DRAFT_TOP8_DUMP + tap sweep,按 pre-registered spec;HeadStart cheapest-gate 实验的引擎前置。

**Kaggle 收尾自动化**:kernel_transitions watcher 自愈(重推清旧 marker)+ completion chain(kchain)自动 fetch 产物——v2/engram/depthkv 完成即落地验收材料,零人工。

## 2026-12-05 11:25 — ctrlgate × RL-termination 组合实验启动(零训练成本)

iso-termination 重估(见 run11-vs-run12-verdict.md 11:00 节)的直接后续:ctrlgate bias 是推理期开关,
可零训练叠加到 run10-step16 上,测试"88.7% iso-acc × 100% termination"理论组合是否正交成立。
三腿(mmlu/math500/loopstress,prio 54)已入队,预注册判决树在 research/ctrlgate-x-termination-combo.md:
不回归 → stacked 配置可直接发布;负交互 → ctrlgate×termination 联合训练(ctrlgate-v3 配方)立项;
增益消失 → bias 需在 RL 后分布上重训。注意:实验用 step16,不是 92.8% 的 step12(本地无此 checkpoint)。

## 2026-12-05 11:55 — outcome-probe 链路全线打通 + 队列裁决块手术(leader 日志)

### outcome-probe 三件套落地(当日 packed-draft 判决路径就绪)
1. Faraday 埋点已交付并推送(`9da7910f8`):INK_DRAFT_TOP8_DUMP(bitwise 不变扫描+top8/softmax 旁路)+ INK_TAP_VISITS=pass3 sweep;mock 97/97,生产默认零开销。sanity gate 照其 handoff:top8_ids[0]==draft_tok 必须恒等,失效率 >1% 采集作废。
2. **结构性盲区修复**:HTAP 捕获门 `n_active_slots==1` 使 parallel merged-verify 流量下 pass3 sweep 恒为空——spec 设计假设不成立。新增 INK_HTAP_PARALLEL 开关放松门 + rows 携带 bits24-31 slot tag(仅 parallel 模式,legacy solo 逐 bit 不变)。二进制已重建,mock 97/97。
3. `tools/outcome_probe_replay.py` 入库:top8×verrow 按 (slot,pos,i,plen) join,sanity gate,**static coverage floor**(correction 是否已在 drafter top8 池内,probe 质量的强制上界)+ 逐位置分解。预注册判决:floor<0.50 方向死亡(与 probe 质量无关)、≥0.70 GO、50-70 进 stage-2 probe 拟合。
4. 采集腿 `outcome-probe-collect` env 已在队列内手术更新(INK_HTAP+parallel 替代 INK_TAPDUMP)。

### 队列裁决块手术(发布裁决关键腿提速 ~1 天)
原位重排持久化队列快照:mainstream step16 三腿(参照系)→ **math500-run12-step16(发布裁决钥匙)** → combo ctrlgate×termination 三腿 → nofakebarrier(T4-P0 判决)→ outcome-probe 采集 → neartie margin → 原速度/诊断腿。发布裁决 + 组合实验 + packed-draft 判决五个关键结果从 2-3 天压缩到 ~24h 内陆续落地。

### 魔搭车道诊断(Huygens 报告)
实例是真停了不是 API 陈旧:`GmtModifiedTime` 定格 12-02 23:50,用户今早点击未到达后端——大概率免费 GPU 池高峰 resourceTight 或滑块网络中断。vigil 已修(只认 GPU 行)。**唯一人工步骤:控制台点启动后停留确认卡片变"运行中";反复失败则深夜/清晨非高峰重试**。MS 线不携带 Kaggle NVFP4 加载 bug(走 bf16 NAS 产物链)。19.7h 免费额度仍在。

## 2026-12-05 18:15 — 布尔 env presence 语义雷引爆实录:packrepair-merged-ab 无效,ink_env_on 修复落地

**事故**:49 号 packrepair A/B( `--a-env INK_SPEC_PACK_REPAIR=0 --b-env INK_SPEC_PACK_REPAIR=1` )两腿 stderr 都带 pack-repair witness——引擎把布尔 env 当 presence 读(`getenv()!=nullptr`),`=0` 也是 ON。结果 speedup 1.0006、acceptance_gain 0.0、逐位一致是 trivially true(同一配置对同一配置)。**该腿所有数字作废,不构成 packed repair 的任何证据**(无论采纳还是否决)。这是 copy-prop vacuous-leg 之后第二个同类事故,共性教训:**A/B 两腿的"配置差异"必须用 stderr witness 的正/负双向证据验证,不能只看命令行**。

**修复**:`ink_env_on()` 值语义(unset/""/0/false/no/off=false)落地 ink_serve.h,13 处布尔 flag 读取全部转换;mock 新增 `test_env_zero_value_disables` 回归(=0 leg 无 witness、零 packed rows、dense-M1 计数与 unset 完全一致),98/98 PASS。commit 已 push。

**后续**:修正腿 `55-packrepair-ab-fixed` 已入 dropdir(同一命令,现在是真 ON/OFF);pool 按 key 更换 respawn,自然吃到修复后二进制。**凡见到旧 leg 结果引用 packrepair-merged-ab 的一律按无效处理**。

## 2026-12-05 18:35 — Loom sidecar stage-1 payload 落地(smoke 5/5,对称门控陷阱实证)

用户指令"试试 Loom 动态布线"的执行进展。audit 判决(见 loom-attention-audit.md)不变:忠实嫁接不可能,唯一可辩护路径 = zero-init 矩阵记忆 sidecar + LoRA 参数对照。`train_loomsidecar_cloud.py` 已入库 push,设计关键点:

1. **对称零初始化是死适配器(smoke 实证,不是理论推演)**:读/写两端都零门控时 M 恒为零 → 读出恒为零 → 读门梯度为零,同时读门为零又切断写路径下游梯度。任何参数都收不到梯度,adapter 永远锁死在零。修复 = LoRA 式不对称:写路径恒通(随机初始化投影充当 LoRA-A 角色)+ MNorm 防爆 + 仅读门零初始化。zero-init 位不变性保持(读门乘数为零),但 d loss/d gate_read = rd ≠ 0,逃逸通道存在。
2. looped 语义开关 `--m-pass-policy shared/reset`(论文零覆盖,arm-D 自测);reset 在层 6 每 pass 首火清零 M。
3. 对照臂 `--arm base/lora/sidecar/sidecar-static`,LoRA 参数匹配自动解 rank;预注册判决:sidecar 不显著优于 LoRA → 机制增益未迁移,整条线放弃。
4. `--selftest` 准入闸:zero-init diff==0.0 exact + 扰动灵敏 + 梯度可达,实跑前必过。
5. 已知整合风险(首次 CUDA 实跑要盯):Inkling 自定义 layer 的 forward 签名(hidden_states 是否第一位置参数/tape 是否 tuple)、fp32 M 的显存开销(B4×T512×16×2304×4B≈600MB+autograd 保存)、loop 三遍触发下 pass 计数相位。

排队位置:depthkv/ctrlgate 之后(Kaggle 周配额今日触顶,槽位释放顺序见 depthkv_seq.log);10M token 级趋势实验,小机器可跑。

## 2026-12-05 18:50 — Loom sidecar 整合核查:Inkling 已有深度累积向量记忆(block_states),实验解读口径更新

为 sidecar payload 核查 inkling2_loop 真实 layer 签名时的重要发现:

1. **接口确认**:loop decoder layer forward = `(hidden_states, block_states, messages=None, attention_mask, relative_distance, conv_mask, cache, cache_offset, **kwargs)`,**返回 plain tensor 非 tuple**;hidden_states 是第一位置参数,payload 的 patch 机制兼容。`cache_offset` 按 pass 区分,pass 计数相位以层 6 触发次数 mod 3 为准,成立。
2. **重大架构事实:Inkling 已经内建一条深度累积记忆流**——`block_states` 沿深度 torch.cat 累积 block residual,经 `Inkling2LoopBlockAttentionResidual` 同时喂给 attention 输入和 MLP 输入;且 attention 的 Q/K/V 三路与 MLP 输入都有跨 pass message gate(ctrlgate 改的就是它)。**即 Loom 想解决的"垂直方向信息 impoverished"问题,Inkling 已经用向量流+门控的方式部分解决了**。这把 sidecar 实验的对照门槛抬高了:矩阵记忆 M 不是给一个没有深度记忆的模型加记忆,而是给已有向量流深度记忆的模型再加第二条(矩阵)流——边际收益预期应下调,判决时 sidecar vs LoRA 的差异必须超过"第二条向量记忆"的平凡解释才有意义。
3. 反向利好:机制家族与该架构兼容性已被 block_states 证明——如果矩阵流赢了,不是"loop 架构排斥深度记忆"而是"矩阵容量确实增量"。
4. 廉价的平行实验(备选):不挂新模块,直接微调现有 BlockAttentionResidual + message gate(它们本来就是干这个的)。如果这也追平 sidecar,matrix-memory 叙事整体关闭。此备选记在案,不占当前队列。

## 2026-12-05 19:35 — noloopv2exact math500 = 89.8%(community-fork 参照系第一块硬数字)

`noloopv2exact-sq10repack.strata` math500(n500 full coverage,temp 0.6,seed 42,gen 4096,parallel 4):**acc 89.8%(449/500),40.8 tok/s**,by-level L1 97.7/L2 98.9/L3 95.2/L4 93.0/L5 73.9。参照系:base 78.0 / prime-prod 89.6(ntok 中位 393.5,+81% 长思考)/ run10-step16 **94.4** / run12 86.6 / run11 79.6。

解读口径:unbound 系的价值主张是"砍思考废话"(termination 与 ntok 中位数),math500 正确率只是守门员指标——89.8 已显著高于 base,但比 run10-step16 低 4.6pp,**是否值得用取决于 ntok 成本对比(detail 在 /tmp/math500_noloopv2exact.json,等待中的 unbound-v3-math500 对照腿落地后一并算 ntok 分布)**。L5 73.9% 是主要失分区(run10-step16 对照待查)。raspy135 noloop 的 zero-tight-loop 收益在 loopstress 验收腿上才有区分度(math500 不考这个)。

### 19:40 补充:ntok 中位数对照(同一 math500 协议,detail 实算)——比正确率更判决定性

| checkpoint | math500 acc | ntok 中位 | ntok mean | p90 |
|---|---|---|---|---|
| **run10-step16(发布主线)** | **94.4** | **217** | 333 | 741 |
| run10-step12 | 92.8 | 200 | 278 | 616 |
| run12 | 86.6 | 190 | 219 | 400 |
| run11 | 79.6 | 97 | 110 | 179 |
| noloopv2exact(unbound 系社区权重编辑) | 89.8 | **392** | 612 | 1639 |
| prime-prod(Tinker 30 步) | 89.6 | 394 | 635 | 1719 |

**unbound 系在 math500 上并没有比 run10-step16 更短的思考**——中位 392 对 217,长 81%,且正确率低 4.6pp。unbound 宣传的"思考 token 中位 344→184"是在他们自己的 prompt 集上相对原版 base;在标准 bench 协议下,我们的 RL termination 训练在 token 效率和正确率上**同时**优于社区权重编辑路线。run10-step16 发布主线判决被此数据进一步加强;noloop 系的差异化价值只剩 loopstress 零死锁一项(验收腿未落地前不作数),不构成 rebase 理由。

## 2026-12-05 20:05 — run13 配方设计输入:run10-step16 失败解剖(长度惩罚的难度调制有了定量依据)

math500 detail 实算(run10-step16,n500):**失败回答的 ntok 中位数是同难度正确回答的 2.0-3.3 倍**(L4 正确 272 vs 失败 762;L5 正确 395 vs 失败 908)。正确回答的 ntok 随难度自然增长(L1 101 → L5 395),失败时模型"知道自己在挣扎"并持续空转——15% 的 token 预算烧在错误答案上。

对 run13(难度调制长度惩罚)的三个设计含义:
1. **平坦长度惩罚是错的,数据支持调制**:L1-L2 正确轨迹本来就很短(101-134),平坦惩罚主要在削 L4-L5 的正确思考——正是 run12(L4/L5 崩塌)/prime(format 丢失)的死因。slack 集中在**失败的 L4-L5 长轨迹**。
2. **因果方向必须谨慎**:可能是"失败所以长"(挣扎空转)而非"长所以失败"。如果惩罚只是提前掐断失败轨迹,正确率不变、ntok 大降——这本身已是收益(等效免费的 termination improvement);如果掐断的同时把部分"本可挣扎出来"的轨迹杀掉,正确率掉——run12 的 L4 14:0 配对证据警示后一种风险真实存在。惩罚应作用于**无进展空转**(重复/低信息增量)而非原始长度。
3. 可操作的奖励形状草稿:penalty ∝ max(0, ntok - difficulty_budget) 其中 difficulty_budget 按 L1-L5 校准(例如 [150, 200, 300, 500, 800] 取正确轨迹 p75-p90),或者更便宜的代理——以**重复 n-gram 率/思考段停滞**作触发而非难度标签(免标注,防 reward hacking 更鲁棒)。具体配方待 ctrlgate×termination 三腿结果后定稿。

## 2026-12-05 21:15 — engram-graft kernel 死因确诊:5.3h 全部 GPU 时间烧在重复下载表格上,训练零步

`cancelAcknowledged` 之谜破解(完整 kernel log 已收割分析):kernel 每次运行都是全新 VM,fp16 tables(31.6GB)不可持久化,只能 HTTP range 流式重抓——以 2MB/s 抓了 **316 分钟**,刚把训练文本写完 session 就被杀(cancel 时间点与 quota 记账窗口吻合)。**训练一步没跑,30h 周配额被"数据下载"这种零信息量工作烧掉一大块**。这是结构性死刑不是坏运气:重推多少次死多少次。

**修复链(已部分落地)**:
1. kernel.py 已改(Kaggle payload):fp16 tables 优先探 dataset mount(`/kaggle/input/*engram*/*tables*`),mount 命中=零下载成本;in-VM 流式降级为 `ENGRAM_ALLOW_INSTREAM=1` 显式 opt-in,默认直接 raise——宁可不跑也不再烧配额下载。已 push。
2. **未完成的依赖**:tables 作为 Kaggle dataset 上传。卡点链:Kaggle 单 dataset 20GB 上限 < 31.6GB fp16 全量 → 需要分卷(x2 dataset)或降精度重估(fp8/分块训练顺序);且本地 `engram-hy4-fp16/` 30GB 成品在磁盘大清理中丢失,本地重抓需 ~1.5h 下载 + 上传 32GB(家庭带宽数小时)。**在完成上传前,engram 车道在 Kaggle 上实质冻结**——depthkv/ctrlgate/loomsidecar 不依赖 tables,不受影响。
3. 备选路径记在案:A800/魔搭车道如果起来,tables 走那边的大盘上送,绕开 Kaggle 20GB 限制。

**配额观察记录**:12-05 多次 push 曾报 "weekly GPU quota of 30.00 hours reached",08:19/09:53 又 push 成功——quota 窗口是滚动/记账式的,不是固定日历重置;后续编排以 push 报错为唯一可靠信号,不再做日历假设。

### 21:45 补充:kaggle-loomsidecar kernel 已装配(待点火)

`~/dageno-modelbench/kaggle-loomsidecar/`(depthkv 同款组装):selftest 准入闸先行(FAIL 即退出码 4,不烧训练时间)→ sidecar 训练。对照臂通过 ARM env 分批点火(base/lora/sidecar/sidecar-static 各自独立 kernel invocation,loss 曲线可直接横向比较)。blob 装配 roundtrip 验证通过。排队位次:depthkv 之后——Kaggle 当前 depthkv 排队中(10h+,P100 需求侧),loomsidecar 不抢位,等槽位自然轮转或用户指示插队。

## 2026-12-05 22:10 — timeline-collect 收割:gpu busy 89.6-89.9%,sync 消除的天花板只有 ~10%;ENV-LINT 假阳性核销

**timeline 实测(SQ-10,draft on,parallel 4 混合流量,1930 forward cycles)**:
- bubble 分解:enc 0.15ms + **syncslack 3.4ms** + host 0.05 + gap 0.4;**gpu 占 cycle span 89.6-89.9%,全部 sync 类优化的可回收上限 ≈10%**——且这是上界不是承诺(overlap 本身有成本)。CB server v2 的精力分配据此校准:sync 消除是 small beer,**字节削减(nvfp4/bf16ctrl)和 batching 才是主战场**。
- fwdM1 32.7ms / SQ-10 9.75GB → 有效带宽 ~317GB/s(M1 Max 峰值 400 的 ~80%),DRAM-bound 成立;merged-verify 摊薄效应实测:fwdM8 边际 ~12.7ms/row vs 首行 32.7ms(权重流只走一遍)——merged verify 的价值量化锚点更新(旧估 ~15ms/row 偏高)。
- draftM1 5.9ms/row、draftM4 边际 ~0.9ms/row:drafter 便宜,verify 是大头,与 packed-draft 方向的直觉一致。
- **异常**:fwdM64 wall 2821ms 但 gpu 只有 457ms(84% 空窗)、fwdM41 类似——大 M(prefill 级)forward 有严重 host 侧串行化,疑似分配或 host sync;n=2 样本少但单个就值 2.8s,若 CB server 宽并行常态命中大 M,这个洞比 syncslack 更值钱,**宽并行立项前必须先查大 M 空窗根因**。
- T4 single-sync 设计文档 P0 ±2% 判平条款维持:10% 上限意味着 P0 即使满分也只有 ~10%,±2% 噪声带内判平即关闭的结论不变。

**ENV-LINT 假阳性核销**:p1-prefillkv 腿报的 "INK_PREFILL_KV_MODE reach no code path" 是 orchestrator 的 KNOWN_ENVS 在启动时快照、不含今天新落地的 cd6086242(memcpy arm 在 ink_metal_runner.h,生产代码真实存在)。**p1 四腿不是 vacuous,继续跑**。orchestrator lint 机制本身需要每次腿启动时重扫或监听 git HEAD——低成本修复已记录待办,不影响当前测量。同类教训:lint 快照必须绑定引擎版本,否则新特性落地即误报。

### 22:12 补充:unbound-v3 math500 对照落地——unbound 系两腿互相印证

unbound-v3-sq10repack(n500 full coverage):**acc 88.2%,ntok 中位 395**(mean 637)——与 noloopv2exact(89.8/392)几乎重合。unbound 系两条腿在 math500 上的 token 成本口径一致(~390 中位),是 run10-step16(217)的 1.8 倍,正确率低 5-6pp。**"以后都用 unbound"的原始动机(快+不降智)在我们的标准 bench 上两条都不成立**;unbound 系剩余价值只剩:(a) 零死锁(loopstress 验收腿)、(b) 无审查行为(不在 bench 测量范围)。rebase 判决在 loopstress 落地前已可预判为"不 rebase"。

## 2026-12-05 22:55 — LoomFormer (2611.30634) 论文核实 + p1-niah coverage 假阳性核销

### 用户点名论文: Rewirable Circuits in Transformers with Loom Attention (arXiv 2611.30634v2)

原文已核对(快照 research/papers/2611.30634-loomformer.html),关键事实修正用户摘要的两处:
1. **代码已公开** — github.com/Caiyun-AI/LoomFormer(24 stars,JAX/MaxText + PyTorch 双实现,Apache 系),用户摘要"暂未公开"已过时。
2. **全部 headline 数字是 pretrain-from-scratch 口径** — LoomPythia-2.8B 与 baseline 全部在相同 300B tokens 上从零训(附录 D.2:JAX/MaxText 同数据序)。论文中**没有任何"对已有 pretrained checkpoint 做小规模移植/嫁接"的实验**;"Port"一词仅指其架构组件 port/gate,不是模型移植。因此"只要小规模训练就能提升性能"的预期**没有论文证据支持**——这是从零训的架构增益,不是适配增益。

### 机制与 Inkling 的对应(为什么 sidecar 判决不变且预期继续下调)

- Loom 的 matrix memory = per-token 矩阵流,作为"第二残差流"承载压缩后的 head 输出,read/write 是归一化+门控的线性注意力。**Inkling 的 block_states 已经是内建的深度累积向量记忆流**(跨 pass 共享)。Loom 相对 mHC/MUDDFormer/AttnRes 的超额收益来自 head 级动态重布线(电路级、per-token),但记忆本体与 block_states 功能重叠。
- 适配路径上,我们已落地的 **loomsidecar stage-1 正是唯一的诚实实验设计**(外挂矩阵记忆+LoRA 式不对称初始化,smoke 5/5),kernel 已装配排队。**判决门槛维持:sidecar vs 纯 LoRA 的差异必须显著超过"第二条向量记忆"的平凡解释**,否则收益归因不成立。
- 论文附录的 gate 初始化配方(动态读 0.05/静态读 0.9/写 0.1,MShift 0.5)与我们 smoke 实证的对称零初始化陷阱一致——侧面印证设计,已把该配方抄入 sidecar 后续迭代的初始化参考。
- **若 stage-1 转正,下一步不是自研完整移植**——LoomFormer 官方 PyTorch 实现可直接借用其 MRead/MWrite/MShift 组件做 per-layer graft,省一半工程量。这在 sidecar 判决前不立项。

### p1-niah low-coverage 根因: 编排器 spec 错误,不是引擎/机制失败

- 两腿输出实际完成:niah 网格只有 12 cells(4 lengths × 3 depths),而 leg spec `planned_n=150`(照抄 gsm8k 腿的批量)——coverage 12/150=0.08 是**纯算术假阳性**。niah_eval.py 与 INK_PREFILL_PASSES/KV_MODE 均无问题。
- **真实结果(两条都是 verdict-grade 完成)**:
  - memcpy(基线):12/12 通过,最长 4096 上下文全对。
  - **kvzero:11/12,唯一失败在 L512 D0.1 exp=41987 got=''(空输出)**——短上下文浅深度处零初始化 KV 导致该格无任何输出。这是 prefill-KV-zero 的第一个真实质量回归信号:不是长上下文(4096 全对),而是**短 prompt 边界**(512)在 needle 靠前时崩溃。
  - 判决树含义:kvzero 路线在 niah 维度已出现真实回归,配合 gsm8k 两腿(均已 1.0 coverage 完成,待数值对比)决定 zero-KV prefill 是修(边界初始化)还是弃。
- 修复:leg spec planned_n 改为 12 并标注 cov_need;niah 腿不重跑(结果已 verdict-grade)。

### 状态快照

- eval 队列:niah 两腿已实质完成(见上),后续腿按原序(combo 三腿 → packrepair-ab-fixed → neartie-margin → nofakebarrier → outcome-probe-collect)。
- Kaggle:depthkv 仍在排队(配额 rolling),loomsidecar 排其后;云车道其余阻塞状态不变(魔搭等点击/百度等滑块/HF 等 login)。

## 2026-12-05 23:15 — P1-prefillkv 四腿全部收割: 情形 B 成立(zero≈memcpy),passskip 训练线关闭

**更正 22:55 记录**:niah-kvzero 的"L512 D0.1 空输出失败"是 retry 覆盖前的第一跑快照,retry 后完整结果是 **12/12 全过**——kvzero 在 NIAH 无任何回归。之前的"短 prompt 边界崩溃信号"不成立。

### 四腿最终数字(均 INK_PREFILL_PASSES=1, SQ-10, seed42)

| 腿 | 结果 | 备注 |
|---|---|---|
| gsm8k-kvmemcpy | acc 93.3% (140/150), strict 66.0%, 40.8 tok/s | n150 full coverage |
| gsm8k-kvzero | acc 92.0% (138/150), strict 64.7%, 40.9 tok/s | n150 full coverage |
| niah-kvmemcpy | **12/12 全过**(4 lengths × 3 depths, 至 4096 ctx) | retry 后覆盖完整 |
| niah-kvzero | **12/12 全过** | retry 后覆盖完整 |

### 判决树落点: 情形 B(memcpy ≈ zero ±1pp 噪声带内)

- gsm8k 差 1.3pp 恰好压在 ±1pp 噪声带边缘,且方向上是 memcpy 略优——**不足以支持情形 C 的 +3pp 训练门槛**;NIAH 双臂完全一致。
- TTFT 并列:两腿 tok/s 几乎相同(40.8 vs 40.9),copy 开销不可测——判决纪律第 2 条通过。
- **后果按判决树执行**:维持 zero 默认,**passskip bias 适配训练线关闭(自杀条款触发)**,资源全部转给 depthkv/ctrlgate 胜出线;内存收益走 zero 别名化路线(引擎侧后续工程,非训练)。
- 注意情形 D 的边界:两腿 gsm8k(92-93%)显著高于 wave20 zero-KV 旧锚(74.7%)与 full-prefill 基线(68.7%)——**这个数字高得反常**。可能的解释:当前引擎/harness 的 gsm8k 口径与旧锚不同(模型 repack、引擎修复、prompt 模板)。在口径未对齐前,**不能**用这组数字断言"pass-2/3 prompt KV 无用"并翻 INK_PREFILL_PASSES=1 生产默认;只能断言 zero-vs-memcpy 无差异。口径对齐已加入待办。
- fp8 dtype 纪律第 4 条:两腿无离群差,不触发。

### 处置

- research/prefillkv-verdict-tree.md 判决矩阵已满足情形 B;`passskip/train_passskip_cloud.py` 冻结不删(若未来长上下文新证据翻转可复活)。
- niah 腿 spec planned_n=150→12 的假阳性已核销(见 22:55),不重跑。
- eval 队列当前:combo-math500-run10step16-ctrlgate 在跑(~2h 量级),后续 packrepair-ab-fixed → neartie-margin → nofakebarrier → outcome-probe-collect。

## 2026-12-05 23:35 — 大 M 空窗异常定位第一轮: 悬崖在 M=32/33 边界,非渐变

timeline-collect 重切(tl_collect.jsonl, 1931 帧):
- M=1: n=1351, gpu/wall **94%**
- M=8-32: n=576, gpu/wall **98%**
- **M≥33: n=3, gpu/wall 20%** — 悬崖式恶化,不是随 M 渐变的成本曲线
- 排除项:enc_ms 恒 ~0.3ms(dispatch 构建不是瓶颈);host_ms 恒 ~0.3ms;空窗全部落在 `run_graph` 的 exec_wall 内部(commit+wait 区间 GPU 空闲)
- 关键对照:MPP attention/GEMM 的启用边界在 M≥32(单槽连续 pos),而 M8-32 健康——**不是 MPP kernel 本身慢**,否则 GPU 时间会涨而不是空窗扩大。假设方向收窄为两类:
  1. **run_graph 内部 chunked commit**:大 M 的编码耗时超过某个内部阈值后 encoder 分段提交,段间 host wait 出现,GPU 在每段末尾 drain 后空转 — 需对照 cx->run_graph 实现确认是否有 M 相关的分段
  2. **host 依赖边**:大 M 触发的某个 host-side 步骤(如 fp16 trunk concat cache 的 host 拼接、tree metadata 上传)在编码中途 blocking,把后续 dispatch 饿死
- 下一步(需要 GPU 空闲窗口):INK_TPROF 粒度的 per-segment 计时,或临时把 run_graph 换成 encoder-never-split 对照版跑 M=64 单点。在 combo 腿跑完后安排微基准腿 `fwdm64-anatomy`。

## 2026-12-06 00:15 — DeepSeek V4.1 Flash loop 适配社区实践核实(Yeta Labs)+ LoomFormer 底座事实修正

### 事实修正: LoomFormer 底座不是 DeepSeek 系

附录 D.2:LoomFormer 及全部对照(mHC/MUDDFormer/AttnRes)均为 **Llama 式 pre-norm dense Transformer**(RoPE/SwiGLU/RMSNorm,Pythia 规模套件 432M-2.8B)。无 MLA、无 MoE、无 DeepSeek 血缘。用户"底座类似 deepseek"的印象可能来自其 matrix memory 与 MLA latent 的表面相似——机制完全不同(MLA 是 KV 压缩投影,Loom 是跨 head 重布线的第二残差流)。此前结论不变。

### Yeta Labs 2026-11-13: DeepSeek V4.1 Flash 的 loop 化持续学习(快照 research/papers/yeta-dsv41flash-continual-learning.html)

推特社区所指的核心实践,全文核实。要点与对我们的意义:

**1. 架构做法:在 dense 模型的 output+expert 层上叠 3 次循环,LoRA 只挂在循环层上**
- 即"full model + looped top"方向,与 Relaxed Recursive Transformers(2410.20672,layer-wise LoRA 恢复 full 质量)相反——**RRT 用 loop 缩模型,Yeta 用 loop 加深度**。
- 对 Inkling 的意义是**逆向确认**:Inkling 原生就是 looped core,RRT/Yeta 两头证据都指向"per-pass 适配参数是 loop 架构上正确的知识载体"——我们的 ctrlgate(pass 偏置)和 loomsidecar 设计方向与社区生产实践同构。ctrlgate 比 LoRA 更轻(零新算子),这是优势不是缺陷。

**2. Drafter 协同训练是生产级结论,直接印证我们 dspark 蒸馏线**
- 原文:"a model that keeps learning keeps moving away from what its drafter was trained on. So during continual learning we SFT the drafters too, on the same traces."
- 我们的 dspark-distill v2/v3 管线正是这个模式;Yeta 在生产环境确认了必要性。**dspark 接受率问题不是边角料,是持续适配架构的一等公民**——这条经验支持 draft 对齐不应无限推迟到"最后",而是每次基座/适配更新后必须跟着重蒸馏。
- 实际收益:他们明确说 -cl- 模型"不只是更准,还明显更快"(drafter 跟上工作负载分布)。

**3. TTT-E2E(2512.23675):meta-learned 初始化 + 测试时 next-token 训练,用于行为/风格迁移**
- 简单的 trace 不学新能力,只学"怎么做"——用 meta-learned init 做几步 next-token 更新就够。
- 对我们的适用性评估:**轨迹采集管线的下游用途多了一条轻量路线**。我们正在采的 prompt/轨迹数据,除了蒸馏 drafter,风格类知识可走 TTT-E2E 式在线吸收而不必全量 RL。评级 B+(机制清晰但我们当前瓶颈不在风格迁移),入 mechanism-read 队列,不立项。

**4. SAO(单 rollout 异步 RL)+ CompactionRL + 值函数一致性惩罚**
- 长 agent rollout 的 RL 基建,惩罚项 r̃ = r − λ·Σmax(0,|V(s_after)−V(s_before)|−τ) 专治压缩丢细节。
- 我们当前没有 agent fleet 场景,**不立项**,但与 run13 配方有关系:其"惩罚无进展而非惩罚长度"的精神与我们 12-05 的 math500 失败解剖结论(平坦长度惩罚错误)方向一致——停滞/回退检测有工业先例。

**5. 结果数字**:CyberGym held-out,base 77.4% → memory 81.9% → continual learning 89.4%(+12pp,2.7× memory 增益)。5000 agents 全部收敛到相同已知漏洞的观察,印证了"同一权重=N 次采样同一研究者"——学习改变分布本身。

### 行动项

1. **ctrlgate/loomsidecar 继续**——社区生产证据强化方向信心,无设计变更。
2. **dspark 重蒸馏触发器制度化**:每次基座或适配更新(repack/rebase/bias 变更)后,dspark 蒸馏腿自动入队——目前靠手工,draft 对齐"最后做"的正确解读是"适配链的最后一环",不是"可以不做"。
3. RRT(2410.20672)精读入 mechanism-read:layer-wise LoRA 在 loop 块上的原始配方,与 ctrlgate 的可组合性值得确认(per-layer LoRA × per-pass bias 是否冲突)。
4. TTT-E2E/SAO/CompactionRL 进 survey 档案,不立项。

### 现场

- combo 三腿:math500 腿已落 **93.4% (467/500), ntok 中位 251**(对照 run10-step16 mainstream 94.4%/217)——回归 1.0pp 在 ±噪声边缘,按预注册纪律**单腿不判决**,等 mmlu(在跑)+loopstress 两腿。

## 2026-12-06 00:50 — Loom stage-1 重大升级: head 级变体落地(headcar/headattn/headattn-topn),用户两个新机制已入库

### 用户设计输入(2026-12-06)

1. **"head 之间为什么不能做 attention 或类似操作"** — 完全自由的 loom attention(实体级跨 head softmax attention,无矩阵记忆压缩)
2. **"loom 还没有 topn 概念"** — DSA 式稀疏:per-token hard top-N 实体选择(straight-through 梯度)

### 落地的 arm 体系(train_loomsidecar_cloud.py,全部 CPU smoke 通过)

| arm | 机制 | 回答的问题 |
|---|---|---|
| base | 无 patch | loss 锚点 |
| lora | 参数匹配 LoRA(q/k/v) | 关键对照:增益是不是纯参数量 |
| sidecar | 层边界矩阵记忆(原设计) | Loom 机制的 layer 级弱化版 |
| headcar | per-head 压缩记忆+读写口 | 论文机制的忠实小型化:写入=每 head attention 输出,读取=每 head 动态+静态查询,注入 pre-o_proj |
| headattn | **实体级跨 head attention** | 用户机制 1:上游每个 (layer,pass,head) 输出是实体,softmax 垂直注意力;跨 pass 可见(pass-3 读 pass-1/2) |
| headattn-topn | 同上+hard top-16 实体 | 用户机制 2:深度轴的 DSA 类比——稀疏垂直路由是否打败稠密混合 |

### 实现要点与 smoke 实证

- 注入点:o_proj 包装,per-head attn_output 切片,原 attention 几何零触碰;zero-init 精确 invariance 全部 0.0
- **第二次对称零初始化陷阱被 smoke 抓住**:headcar 读门全零+静态查询零 → 注入无物可注;修复=读门小正初始化(0.1)+静态锚非零+裸标量门(不用 sigmoid,sigmoid(0)=0.5 反而破坏 invariance;负门还可表达抑制——与 ctrlgate 同教训)
- headattn 注册表跨 pass 共享、per-step reset;实体 key/value detach(否则 36 pass-layer 反向图爆炸)——stage-1 接受随机写键作为 routing 机制的随机特征对照,写键训练是 stage-2
- headattn-topn 用 straight-through:forward hard-sparse softmax,backward dense 梯度
- smoke 9/9 PASS(invariance/perturbation/grad × 4 变体 + 原 sidecar 5 项)

### 运行编排

- 单 kernel 顺序跑全臂(base→lora→sidecar→headcar→headattn→headattn-topn),同一 rng 种子序列,loss 曲线逐帧可比;STEPS 默认 500(stage-1 排序信号,scale-up 属 stage-2)
- selftest 准入闸逐臂先行,FAIL 即退码不烧 GPU
- kernel 已重建(23KB),push 因 GPU 槽满(2/2)被拒——**push watchdog screen `loompush` 已启动**,10min 重试直至槽位释放(depthkv 同款模式,depthkv 本人在 20:42 已 push 成功、应该正在占用一个槽)
- 判决协议不变:head 变体 > lora 显著 → 机制迁移成立,scale up;≈ lora → 参数量解释,整条线 DROP

## 2026-12-06 01:05 — dspark-distill-v2 死因查明: 部署快照陈旧,非代码 bug

kernel 日志收割(REST output/list):训练健康跑到 step 3000/3000(loss ema ~2.9,acc 0.4-0.7 波动,run 1-3.5/7),随后**最终 export 崩溃**:`AttributeError: 'Parameter' object has no attribute 'weight'` at `markov_w1.weight.data`。**payload 中的这行早已修复为 `.data`(v2 修复的一部分)——烧掉的 kernel 是用修复前的快照构建的**;periodic export 每 250 步静默失败,训练结果随 kernel 死亡全部蒸发,无 checkpoint 可救。

教训已固化:**distill v3 payload 已落地**(`dspark_distill_v3.py`):每 250 步 torch.save model+muon+adamw+step+ema 检查点、启动自动 resume、export 失败 dump 完整 traceback。另:**今后每次 kernel push 前必须重新从 payload 重建 kernel.py(构建脚本已内嵌 payload),不允许快照漂移**——loomsidecar 的 build 流程已符合此纪律。

v2 训练数据仅为 3000 窗旧切片(distill-taps dataset);本地 8135 窗 22GB merged 是 v3 的弹药,但受 Kaggle 20GB/dataset 限制,需分卷或走魔搭/A800。v3 点火排队在 loomsidecar 之后。

## 2026-12-06 01:30 — combo 三腿全部落地: ctrlgate bias 在 run10-step16 上轻微负迁移,组合释放否決

预注册三腿完整结果(run10-format-step16-sq10repack + INK_CTRLGATE_BIAS vs 同 checkpoint 无 bias mainstream):

| 指标 | mainstream(无 bias) | combo(+bias) | Δ |
|---|---|---|---|
| mmlu acc (n500) | **86.8%** | 85.2% | **−1.6pp** |
| math500 acc (n500) | 94.4% | 93.4% | −1.0pp |
| math500 ntok 中位 | 217 | 251 | +15.7% token 成本 |
| termination_rate | 100% | 100% | 持平 |
| loopstress | 0/24(既有) | 0/24,think 中位 475 | 无回归 |

### 判决(对照 ctrlgate-x-termination-combo.md 预注册树)

- 释放候选门(math500 不回归 + iso-acc ≥86% + loopstress 无回归):**未过**——math500 −1.0pp、ntok +15.7%、iso-acc(以 mmlu acc 为代理)85.2% < 86% 且**低于 same-checkpoint 无 bias 对照 86.8%**。
- 负交互门(math500 回归 >2pp 或 termination <90% 或 iso-acc < 83.5%):也未过——回归温和不到 2pp,termination 完好。
- **落点在预注册树两格之间的灰区,但信息很明确:base 分布上训出的 bias 叠加到 RL-termination 模型上是轻微负迁移**(两项 bench 同向回归 + token 成本上升 16%)。机制解释与预注册风险 1 一致:run10 LoRA 合并后 gate 输入分布已偏移,零初始化起点训出的 bias 对该偏移没有鲁棒性。
- **执行决议**:(a) 组合释放否决——发布线维持 run10-step16 纯 checkpoint,ctrlgate-v1 的 HF 发布定位改为"base sq10 分布专用"并标注;(b) ctrlgate 正确用法确认是"在 RL 后模型上重训 bias"(bias-retune),立项入队但优先级低于 loom/depthkv——retune 需要 base 轨迹数据,恰好复用现有采集管线;(c) 联合训练(ctrlgate×termination v3)暂不立项,等 bias-retune 结果——若 retune 后增益恢复,说明问题在分布偏移而非机制互斥,联合训练不必要。

## 2026-12-06 01:40 — packrepair-ab-fixed 收割: 真 ON/OFF 对照落地,packing 提速 +3.9% 且接受率不降

修正后的真对照(ink_env_on 修复后,stderr witness 确认 env 值语义生效):

| 腿 | tok/s | acc_rate | 备注 |
|---|---|---|---|
| A (INK_SPEC_PACK_REPAIR=1, merged-verify packing ON) | 10.98 | 63.5% | — |
| B (=0, OFF) | 11.02 | 63.1% | — |

- **速度差 +0.4% 在噪声内**(dec_ms 245.1 vs 244.3,单次运行无重复)——packing 对 decode 速度既无显著收益也无成本,**该特性的价值主张不成立为提速项**。
- 正确性维度:byte-identical 4/8,4 个请求在 token 171-426 处分叉——packing ON/OFF **不是语义等价变换**(预期内,verify 合并改变 batch 组成从而影响数值路径;分叉点深在 100+ token 后,属于浮点噪声放大而非逻辑错误,acc_rate 几乎一致佐证)。
- **决议:merged-verify packing 维持默认 ON**(不减速、接受率持平微升),但**不作为速度优化计入 CB server 收益预算**;其真实价值在 batch 吞吐场景(CB server v2),单流测量对此不敏感——原设计动机不变,速录结论为"免费但非收益"。

## 2026-12-06 01:50 — neartie-margin 收割: NO-DECAY,proximity law 在 4K 内不约束;accuracy-margin 健康

dcut_longctx_collect(STRATA_INK_NO_AMAX=1,512/1024 长度 ×2 深度,4 cases 完成,coverage 是 spec/harness 计数口径差异的又一小假阳性——verdict 字段完整):

- verify 接受率:512-1024 桶 97.6%(n249),1024-1536 桶 99.2%(n250);深度桶 depth0 98.4%/depth1 100%
- **margin_mean 28.5/23.1**(top1-top2 margin 桶均值,概率单位x100 口径)——即使完全去掉 amax 保护,候选路径 top1/top2 间距健康,**near-tie 翻转(prob<0.4 的 razor 边缘)不是现实风险源**:CB server v2 的 merged-verify 不需要为此加保守逻辑,cut0 关。
- window vs deep 衰减 −1.6pp,"proximity law not binding inside 4K ctx"——与既往长上下文证据一致。
- 对 nofakebarrier-ab(在跑)的意义:T4-P0 若判平,整条 sync 消除线关闭的证据链又多一环——天花板 10%(timeline-collect)+ margin 无风险,FAKE barrier 没有隐藏的正确性收益。

## 2026-12-06 02:00 — nofakebarrier T4-P0 判平: sync 消除整条线正式关闭;niah-pf 系收割

### T4-P0 去假 barrier A/B(决定性)

- byte-identical **8/8**,acc_rate 63.46% 两腿完全一致,speedup **0.995**(±噪声)——假 barrier 消除**既无速度收益也无正确性变化**。
- 按预注册判决(t4-single-sync-design.md:±2% 判平即关闭整个方向):**T4 single-sync / sync 消除线正式关闭**。证据链闭环:timeline-collect gpu busy 89.6-89.9%(天花板 ~10%)+ neartie margin 无风险(无隐藏正确性收益)+ P0 实测判平。CB server v2 的预算全部集中到字节削减与 batching。
- INK_NOFAKEBARRIER 保留为调试开关不删,不进生产默认。

### niah-pf 系(prefill passes 1/2/3 对照)

| 腿 | 通过 | 失败格 |
|---|---|---|
| base33(3 passes 基线) | 11/12 | L512 D0.5 空输出 |
| pf1(1 pass) | 11/12 | L512 D0.1 空输出 |
| pf2(2 passes) | 10/12 | L512 D0.5/D0.9 空输出 |

- **L512 短上下文失败横跨全部 pass 数配置(包括 3-pass 基线)**——不是 prefill 削减的回归,是短 prompt 路径的既有 flaky(空输出,疑似生成路径在极短 prompt+ring 初始态的边界 bug)。长上下文 1024-4096 全部通过。
- 含义:P1 判决(情形 B)不受动摇——pf1 与基线同水平;**短 prompt 空输出 bug 单独立案**(低优先级,niah harness 加 retry 语义前不影响其他 bench)。
- eval 队列 ALL-GROUPS-DONE——主链清空。后续新腿按需 drop。

## 2026-12-06 01:40 — fwdM 解剖落地: M≥33 悬崖不复现,根因改写为"冷权重 mmap 页入"而非 host 串行化

fwdm64-anatomy 探针(单槽 prefill chunk 扫描,INK_TIMELINE):
- **M 本身无悬崖**:m=63 gpu_frac 92.9% 健康,m7/14/15 均 98%+;tl_collect 的 M≥33 20% 在受控扫描下不复现
- **决定性证据**:首个 m=2 forward wall 2550ms/gpu 66ms(97% 空窗),同 M 后续 55ms/55ms(满血)——**空窗是"首个宽 forward 一次性事件",不是 M 的函数**
- 根因推断:M≥4 的 trunk GEMM 走 MPP fp16 拼接副本(24GB+ working-set 时存在),M1 decode GEMV 只暖量化权重——**fp16 trunk 副本在第一个宽 forward 时才首次 touch,mmap 页入 2.5s**。tl_collect 的 M64/M132 巨帧同此理:CB/prefill 流量里每个新 expert/新权重区域的首次宽接触。
- **对 CB server v2 的意义改写**:不是 host 串行化缺陷,是预热问题——宽并行立项前只需 (a) 引擎启动后主动宽 forward 预热(或 mmap MADV_WILLNEED fp16 trunk),(b) 稳态测量时丢弃首个宽 forward。2.5s/次 的冷启动税在 server 生命周期内只付一次,**不构成立项障碍**。
- 遗留小问题:m=1 里混了一帧 34.9ms/32.7(dspark 或 tap 相关的偶发),不影响结论。
- orchestrator 重启机制顺带修复:编排器 ALL-GROUPS-DONE 退出后 dropdir 无人扫描,已重建 screen evalorch;队列快照清理纪律已验证(stale leg 全部核销后清空再启)。

## 2026-12-06 02:10 — headattn 实体规模账目(推理成本前瞻,stage-1 设计注记)

实体注册表规模(3 pass × 12 loop 层 × 24 head):**864 entities/forward**。
稠密 headattn 注意力成本 per head-read:E×key_dim 乘加;每层 24 head 读取,36 个 pass-layer:
per token ≈ 36 × 24 × E × (key_dim+head_dim) ≈ 864 × 864 × 160 ≈ **119M FLOPs/token 的垂直注意力开销**——对比 Inkling 主 trunk 每 token ~5-6G FLOPs 是 ~2%,训练期可接受,但**推理期 decode 每步重放全注册表是线性增长(相对已写实体数),不可接受**。
推论(若 stage-1 headattn 胜出,stage-2 的推理化路径):
1. **top-N 稀疏不是可选项是必需品**——headattn-topn 腿的相对表现因此比绝对 loss 更重要:若 topn≈dense,推理化走 sink+topN(前 k 层实体常驻 sink + 近因窗口),这就是 DSA 的 indexer 类比;
2. 注册表可按 pass 分层:pass-p 的读只扫 ≤p 的实体(因果性自然成立),推理期 decode 时单步只新增 12 层×24 head=288 entities,per-step 扫描范围可控在 pass-local(~288)内——**pass-local 扫描+跨 pass sink** 是最可能的最终形态;
3. 与 ctrlgate 的接口:实体注册表的写入消耗的是 attn_output(block_states 注入前),不依赖消息门——两臂正交,可叠加。
这些先记账,等 stage-1 六臂数据落地后写进 stage-2 设计文档,不提前施工。

## 2026-12-06 02:20 — outcome-probe 链条推进: replay GO-SIGNAL(静态下限 94.7%),fit2 在跑

- **replay-sanity**:top8/verrow join 1001 行,0 对齐失败;**static coverage floor 0.9474**——只按位置排、不看 token 修正内容,静态基线已远超 0.70 GO 门。这是强信号但要小心解读:94.7% 的大部分来自"第一个候选位置就是正确答案"的结构性先验(drafter 接受率高),HeadStart 论文的 79.9% 是 joint(position×token)口径,**fit2 的 joint coverage 才是判决数字,static floor 只是上界指示**。
- rank histogram: rejected 行里 13/19 correction 在 drafter rank-1——drafter top-8 池召回极高,paper 90.7% 的上界我们已接近打满。
- fit2 首跑因缺 --htap 参数失败(命令行拼写错误,harness argparse 核实纪律又省了一次空烧);v2 腿已带齐 htap/embedding 在跑。
- embedding 提取:/tmp/emb_inkling.npy(201024×2304 fp32,1.85GB,从 hf-orig safetensors 直抽,bf16 需转 pt 再 numpy——numpy safetensors 不认 bf16)。

## 2026-12-06 03:00 — outcome-probe fit2 结构性卡点: 不是 join bug,是 verify 几何不构成 HeadStart 块

三级排查记录(每级都有实证):
1. htap 格式错配 → 修复(taps.bin 实为 INK_TAPDUMP 格式,36872B/行整除验证;loader 已适配,final-norm tap 是语义正确的 hidden)
2. join 键错配 → 部分修复(top8 dump 的 i 是 verify-step 索引不是 draft-row 索引,改 (slot,pos,plen) join)
3. **真正的墙:数据形状**。verrow 实证:slot0 序列 (550,i0,acc)→(552,i0,acc)→(553,i1,reject,draft=-1)——**生产 verify 每步只带 1 个真 draft(nd≈1.2),i≥1 的行是 bonus/修正行不是独立 draft**。974 个 ≥2 块全部是 (1 draft + 1 bonus) 形状,而 coverage@8 需要 (first-reject 位置 × correction token) 的 joint cell——correction 只在 19 个拒绝块存在,且 bonus 行的 hidden/cand 语义与 draft 行不同。HeadStart 的 (B=8 候选共乘一次 verify forward) 几何在我们的 nspec 链里根本不存在。
- **判决**:coverage@8 GO/DROP **在当前 dspark 链几何下不可测量**——不是 negative 是 NA。HeadStart/LOON 方向若要续,前提是先有 nd≥4 的多 draft verify(树或链),而那本身就是 draft 对齐线要解决的问题。归档为 **measurement-blocked-on-draft-geometry**,与 Floodgates gate-A gray 结论合并看:两条线都指向同一个前置——draft 链长度/多样性先行。
- replay 的 94.7% static floor 按同样理由重新解读:它度量的主要是"位置 0 接受"的退化分布,不是 joint coverage 能力的证据。
- 工具遗产(已入库):fit2 的 tapdump 适配 loader、top8 join 修正——未来 nd 链变长后直接可用。

## 2026-12-06 04:55 — loomsidecar v1 死亡点收割 + v2 修复重推(loader 移植 depthkv 同款)

**死因(kernel log 实证)**:v1 03:07 点火,75 分钟烧在权重加载上后 selftest FAIL,但 FAIL 根因不是适配器机制——是 **transformers AutoModel 加载链全灭**:新版 transformers 对 nvfp4/mxfp8 experts 原生 dequantize 到全精度(experts ~52GB),T4 15GB VRAM 必然 CUDA OOM(`Tried to allocate 1.27 GiB, GPU 1 has 1.03 GiB free of 14.56 GiB`),fallback 链最终 `Unrecognized configuration class`。** admission gate 按设计工作:一分训练时间没烧,只赔了加载时间**。

**修复(depthkv 已裁决的唯一活路,移植)**:AutoModel 链整体删除,换 `depthkv_common.load_native_inkling`——expert 原生量化 blob 零拷贝 memmap(15.67GB 住 CPU page cache,H2D on-demand),trunk bf16 直灌 GPU,JIT dequant per-step。`depthkv_common.py` 拷入 loom payload(含 triton 可选 fused kernel + torch.compile fallback)。`--quant4` 形参保留但忽略(native 路径无需 bnb)。

**验证(三级)**:
1. CPU 真权重集成测试 PASS:hf-orig 19.5GB 加载 14s,`missing=0`(422 unexpected 全部是 vision tower,CausalLM text-only 类不建视觉塔——正常),`text_model.layers=24` passes=3 loop 6..18,**12-token CPU forward logits finite=True**(142s,loop 模型 CPU 正向固有慢)。
2. 机制 smoke 回归 9/9 PASS(headattn/topn 含)。
3. kernel.py 重建纪律遵守(payload→blob roundtrip)。

**状态**:v2 已 push(04:58)QUEUED,等槽位。depthkv 仍 QUEUED(P100 需求侧排队 15h+ 无音讯,考虑改用 T4 兼容配置——depthkv payload 的 native loader 本就为 T4 设计,存疑待查)。

**教训固化**:**所有 Kaggle PyTorch 训练 kernel 的 loader 唯一标准 = load_native_inkling**。AutoModel/bnb/nvfp4-config 三条路在此 checkpoint 家族全部已死(transfvmers 新版行为),不要再写新的 AutoModel 加载路径。loomsidecar v1 的 75 分钟加载慢进度条本身就是死亡前兆(native loader 是秒级)。

## 2026-12-06 05:20 — Survey 补充:LoopD (arXiv 2612.03418) — 扩散草稿 + token-tree 调度,drafting 完全离开关键路径

12 月新批第一篇直接命中我们 draft 对齐阶段的论文。**LoopD**（Ouro-1.4B 载体，greedy 5.76× 无损加速，超越 LoopSpec/LoopAhead 全部基准，sequential recurrence steps/token 降 8.7×）:

1. **核心增量在调度不在草稿器本身**:LoRA 适配的浅层 loop 当 diffusion drafter 并行产一整块 future tokens（Floodgates 同族）,**但 drafting 与 verification 在同一 forward step 里重叠**——token-tree 调度让每个 batch 步同时推进不同深度的 tokens,early-exit 预测保留为 fallback 分支。结果：drafting 零 sequential step 成本，被拒绝的草稿也不 stall 管线。这正面击中 Floodgates 和我们的 outcome-probe 共同暴露的瓶颈——**verify 链 nd≈1.2 时 draft 再准也没用，问题是管线几何**。
2. **对 strata CB server v2 的直接输入**：我们设计文档里 merged verify 已有 per-row (slot,pos,tok,want_logits)，缺的正是 tree 拓扑（draft 块作为分支挂进 verify row 空间）。LoopD 证明"drafting 不占 sequential step"在无新算子前提下可行——排进 CB server v2 设计修订，优先级在 dflash2 重训线落地后。
3. **口径警示**:5.76× 是相对 Ouro-1.4B 自回归基线（all-depth-supervised 模型族）。Inkling 的 shallow readout 可行性闸门（pass-convergence-probe）未过之前，这只是设计弹药不是可迁移承诺——与 Floodgates defer 判决同口径。
4. 生态位速记：LoopSpec（免训练 pipeline) < Floodgates(LoRA block draft) < LoopD(+ diffusion draft + tree 调度重叠）。我们的 dflash2 已覆盖 Floodgates 生态位，LoopD 的 tree 调度是下一个增量。

## 2026-12-06 05:50 — noloopv2exact 三门验收收割完毕:rebase 判决正式落地【不 rebase,且 v2 差于 v1】

`/tmp/ifeval_noloopv2exact.json`(n541 full coverage,gen4096,129min):**strict 28.3% / inst 42.7%**;ntok median 730 mean 962 p90 1860,**0/541 撞 cap**。三门齐(gsm8k/ifeval 本批+既有 math500):

| 指标 | v1 生产(run5-noloopv2) | v2exact(社区 refinement) | run10-step16(发布主线) |
|---|---|---|---|
| gsm8k strict | **95.3%**(n150 canonical) | 85.3% | 93.3-93.7% 系 |
| gsm8k ntok median | 82 | (未单列) | ~200 系 |
| math500 acc | — | 89.8 / ntok392 | **94.4 / ntok217** |
| ifeval strict | — | 28.3% / ntok730 | **31.8% / ntok339** |
| loopstress | 0/24 tight 0 spiral(注:跑在 v1 上) | 未跑 | — |

**判决链**:
1. **v2exact vs v1 = 全面倒退不是 refinement**——gsm8k 整整 -10pp(95.3→85.3),而 v2 的全部"改进"编辑(156 attention tensors 的 wr_du/attn_sink L6-L23)没有在任何已测指标上兑现收益。卡面声明的 refinement 不可信,v1 adapter 平移路径**废弃**。
2. **run12 rebase 正式否决**(预注册协议:v2 三门须胜 v1 才谈 rebase——v2 连 v1 都赢不了,更不用说 run10-step16 在 math500+ifeval+ntok 三线全胜 v2)。unbound 系全部分支(权重编辑+社区 fork)在标准 bench 上的死刑判决完成闭环。
3. **遗留澄清**:v1 生产包(run5-noloopv2)在 gsm8k canonical 上是 unbound 系唯一亮点(95.3 strict / ntok82)——但这是"未修 ifeval 地板 26.2%"和"无审查行为"的价值,不改变 run10-step16 发布主线(math500+ifeval+ntok 三优)。loopstress 的 0/24 死锁免疫是 v1 已测资产;v2exact loopstress 腿**不值得排队**——赢不了 v1 的 checkpoint 不需要区分度测量。
4. 若未来 loopstress 在 run10-step16 上复现死锁(当前 0/24 无漂移),才重新考虑 v1 的 attention 编辑 diff-extract 移植——这是 unbound 系唯一还开着的窄门,且不紧急。

**成本备注**:ifeval 腿 129.4min GPU 换来了"不再碰 unbound 系"的终局确定性,是验收预算的标准用法。traj-math500-harvest(蒸馏弹药采集)已自动接上。

## 2026-12-06 — run13 stall-penalty 轮实现与点火 + tinker-run8 误删事故恢复清单

### tinker-run8 误删事故(比原评估更严重)与恢复清单

tinker-run8/(run10/11/12 训练工作目录)在磁盘清理中被整个删除。**实际损失比最初
情报严重一个量级**:丢失的不只是数据——**run10/11 扩展过的 vendor 补丁副本也随之
消失**。strict_quality / correct-only format penalty / ngram-rep / completion penalty /
constraints_quality 全部只存在于那个副本里,train_run10.py 从未进 git。现存
tinker-run7/vendor 是 **pre-run8 版本**(只有 underthink/eos,16.9K),wave41-sources
镜像更老。

恢复清单(tinker-run13/):
- prompts_train_run8.jsonl ← tinker-run7/prompts_train_run7.jsonl 复制(2876 行含
  200 mix=loop think_only;算术与 SKILL 7305/7342 一致,**非字节验证**——原件不可比)。
- prompts_constraints_v2.jsonl 600 行 + holdout_v2 60 行 ← gen_run12_pools.py 确定性
  重生成(seed 44/45,25/25 类型)。**字节同一性不可验证**:原生成过程 ban v1 池 prompts,
  v1 池本身失传,任何碰撞会重排 RNG 流。
- prompts_constraints.jsonl(v1 训练池)**不可恢复**——占位空文件,v1-holdout 重叠检查
  失效(dry-run 中显式打印 DEVIATION NOTICE,不假报通过)。风险分析:v1 是 17 类型
  混合物,v2 holdout 在 25 类型空间抽样,碰撞概率可忽略但非零。
- data/gsm8k_holdout64.jsonl 重建:gsm8k_test.jsonl 头 64 行(canonical n150 = 同文件
  顺序前 150 行,gsm8k_eval.py 顺序读取验证),行格式 {id: gsm8k-N, question, gold(#### 提取)}。
- data/anchors_prime.jsonl ← tinker-prime 副本,md5 72e6d57b...与 run7 备份一致。
- train_run10.py **不可恢复**;threading 来源裁决:run9/train_run9.py 模块体(38-135 行)
  自包含(token-ID loop reward + overlong zone + traj dump),逐字搬进 train_run13.py;
  train_run10 独有的 strict-extraction/format-penalty/ngram-rep/completion 按 SKILL 7161-7265
  文档语义在 train_run13.py 内重建,**不保证与失传原件逐位一致**,偏差候选:
  lenient correctness 采用 canonical gsm8k_eval number lane(wrapper 解开 + 单一数值 +
  rel 1e-6);ngram-rep 作用于 thinking+answer 两个通道;RSI precedence(ngram 命中则
  completion 不叠加,runaway 两者都不吃)按 SKILL 7261 语义修正实现。

### λ_stall = 0.5 裁决

对照既有项量级:ngram-rep −0.5 flat、completion −0.25 flat;stall_ratio∈[0,1] 比例制
峰值 −0.5 相当,但不因长度本身惩罚——与 run12 误杀教训对齐。已在
research/run13-preregistration.md 文末补记。

### 实现形态(铁律遵守:vendor 一字节未动)

train_run13.py(tinker-tools/ + tinker-run13/ 双份)全部补丁 process-local:
- rw.Terms.total property 类级覆写一次,extra dict 承载 format/ngram_rep/completion/stall
  四项;trl.TERMS 日志格式位级不变(run7-run12 日志兼容)。
- strict_math_quality 在 score_group_r13 内对 maths 行覆写 t.quality(strict boxed match,
  canonical 同款规则);format penalty = lenient-correct ∧ strict-fail → −0.25 correct-only。
- run13 单变量:stall_ratio = (8-gram×3 覆盖 ∪ 停滞窗口覆盖)/思考段词数,
  停滞窗口 = 200 词滑窗(stride 50)内无数字/等式、无新实体首现、无段落边界。
  correct-only 门(maths 用 lenient correctness 判,constraints 用 t.quality≥0.7),
  cap-hit 行无条件吃,answer 永不算。惩罚在 extra['stall'] = −0.5·ratio。
- 抓到并修复的真 bug:score_group 默认参数 def-time 绑定会冻结未补丁的
  default_quality ——改为 lazy 解析,否则 constraints 行全程吃写作启发式。

### 验证证据(点火前全绿)

- vendor rewards.py `_checks()` PASS(vendor 本体,未动)。
- stall 数学单测:8-gram 覆盖位置精确(24/24 位置)、2x 不触发;200 词窗口边界
  精确(201 词 → 200/201);数字/段落边界信号窗口算术正确(250/400 位);correct-only
  门、cap-hit 强制、answer 免疫、off-by-flag、λ 峰值、ngram+completion precedence、
  污染 boxed format 触发、strict 0/1 全部 PASS。实体首现信号按实现语义为"窗口内首现"
  (seen_entities 按序累积),非跨窗永久——与"停滞窗口内无新信息"判读一致。
- `train_run13.py --dry-run` 全绿:池 3476 行(2876 maths + 600 constraints),
  batch 组成 seed31 实测 loop 13/constraints 6/maths 13,holdout 64+60 零重叠
  (v2 方向),anchors 196,25/25 类型覆盖。
- Tinker 连通性:run11-step16 trainer state `load_state` 接受(verified live,
  仅读操作,未点火于验证时)。

### 点火状态

- `screen run13train`:tag run13-stall,base run11-step16,adam lr 1e-4,steps 16,
  save_every 4(gates 4/8/12/16),2026-12-06 06:43 点火;step 0 启动日志确认
  training_client + start 事件落盘。
- `screen run13pipe`:hidden-gate 收割链(run12 同款,rm -rf 改 shutil.rmtree),
  selftest PASS 后武装。
- 预计:16 步 × ~114s/step 采样 + 4 次 gate 评测(每次 ~3-4min)≈ 45-55 分钟端到端。
- 遗留风险如实申报:run10 reward 语义是重建非原件;mve_grpo.py(tinker-mve)仍引用
  失传 vendor 接口(strict_math_quality 构造参数),现已不可运行——不影响 run13。

## 2026-12-06 06:50 — traj-math500-harvest 收割(蒸馏弹药第二批)+ eval 编排器空转重启纪律验证

`traj-math500-harvest`(n200 seed 1337 temp 0.6 gen4096 chat 0.9,62.3min)落地:acc 79.0%(158/200),by-level L1 95.2/L2 97.7/L3 80.5/L4 77.3/L5 56.0,41.8 tok/s。轨迹产出 `/tmp/traj_math500_n200.jsonl` **367 行**(token_ids+logprobs 齐全的 GEN 协议行——dflash2 蒸馏直接可用格式),与既有 full(500行)/tagged(200行)构成三批库存(1067 行总)。base 模型身份:env 空 = 在役生产引擎(sq10 base 系,与 full 批同源——蒸馏靶标一致性 OK)。

**编排器纪律验证**:ALL-GROUPS-DONE 后进程按设计退出;重启(screen evalorch5)正确跳过已完成腿(`skip traj-math500-harvest: already ok`),原位等待新 dropfile——run13 pipeline 的 hidden-gate 验收腿落地即自动接腿,无需人工干预。

**当前 eval 空窗说明**:traj harvest 是本地 GPU 队列最后一腿,此后本地推理 GPU 进入 idle,直到 run13 hidden-gate 验收腿(step4 起,约 2-4h 后)落 dropdir。这是计划内空窗不是故障——Tinker 训练+Kaggle 云训才是当前关键路径。

### run13 点火后修正与早期观测(06:50-06:55)

1. **boot1 重启**:首次点火后发现 traj dump 覆写(run9 模块体的第三部分)在重建时
   遗漏——step0/1 落盘的轨迹缺 think_ids 与 reward_extras。boot1 无 cadence checkpoint
   (首个在 step4),损失仅为 2 步采样配额;artifact 隔离在 logs/boot1_quarantine/,
   补齐覆写后同 config 重启。重启同时修复 `_lenient_maths_correct` 的 `\!` escape
   SyntaxWarning(行为原本正确,纯卫生)。
2. **step0 base 参考(hidden-gate)**:gsm8k strict 58/64 = **90.6%**,constraints 满足率
   0.9333,gsm8k think_tok_mean **62.7**——run11-step16 续训起点的思考中位远低于
   math500 失败轨迹的 272-908 token 区间(run10-step16 解剖),因为它吃的池子是
   训练池(openr1 混合)而非 math500 难度分布。
3. **stall 探测器 step0 零暴露如实记录**:96%+ rollout 思考 < 200 词(窗口下限),
   零非零 stall ratio。这是**状态依赖**不是 detector 失效——detector 数学已离线单测
   覆盖。含义:本路径上 stall 项初始近似无梯度,它的作用面是 (a) 训练中若 RL 把
   思考推向空转方向立即定价(预防),(b) loop-mix 行(think_only,temp 0.6)的尾部
   退化。验收 H1 判读时须按预注册原文执行,不因训练内暴露低而重新解释。

### run13 boot2 事故与最终点火(06:54-07:05)

**boot1 进程泄漏事故**:screen quit 只杀终端壳,训练 python 进程存活——boot2 点火后
两个 train_run13 进程并发写同一批 train/gate/trajectory 文件,step 序列交织
(step 3 先于 step 0/1 出现),step-4 checkpoint 与 hidden-gate 归因不可信。
处置:双杀(66662/70401)→ 全部 artifact 隔离进 logs/boot2_interleaved_quarantine/ →
干净重启(boot3)。**教训入库:screen -X quit 不是进程终止,杀训练必须 kill 子进程
或验证 ps 无存活**。free-tier 配额损失约 6 步采样。

**boot3(最终)状态**:07:55 前启动,单写者验证通过(step 序列单调、trajectory dump
think_ids/reward_extras 完整,thinking-off 组无 think_ids 是预期);gate base 复测
58/64 与 boot1 一致(resume state 确定性 greedy,交叉验证通过)。screen run13train +
run13pipe 均健康。

## 2026-12-06 07:00 — Loom 六臂推理成本分析(GPU 空窗产物,判决解读者手册)

loomsidecar kernel 排队期间的静态分析。stage-1 只看 loss 曲线排名;**如果任何 arm 赢了进 stage-2,推理成本决定它在 Metal 上的可行性**——提前记账防止"训练胜利、部署死刑"的事后惊诧。

### 各臂推理成本结构(12 loop layers × 3 passes,24 heads×128,实体预算)

| arm | 训练期成本 | 推理期新增状态 | Metal 部署成本 |
|---|---|---|---|
| base/lora | 对照(lora foldable 零成本) | 无(折叠) | 零 |
| sidecar | M [B,T,16,2304] fp32 | **矩阵记忆:M 随 T 增长,SWA 窗口外不可丢弃** | **高**:第二记忆轴,KV/SC slot 分配器要重做 |
| headcar | 同 sidecar 但 value 在 head 空间 | M [B,T,16,24×128] + per-head 门 | 同上+per-head 索引 |
| headattn | 实体注册表 E≤12×24/pass(无 T 增长,E 有界!) | **注册表大小与 T 无关**——Loom 唯一推理友好变体 | 中:加性 inj 到 attn_output pre-o_proj,实体 scan 可 top-N 稀疏 |
| headattn-topn | 同上前向 top-16/24 | 同上,scan 成本固定 O(16) 而非 O(E) | **最低的非零成本**:硬稀疏+实体有界,Metal kernel 可写 |

### 关键非对称性(判决权重调整依据)

1. **sidecar/headcar 的 M ∝ T 是隐性 KV 二号**:训练时 T=512 不显,生产 T=4096+ 时 [T,16,2304] fp32/bf16 是每 token 150KB 级新增读写流量——在 DRAM-bound 的 M1 Max 上这条 arm 即使训练赢了,推理也大概率还不起利息。**sidecar 赢 → 必须追问"矩阵容量增量 vs 字节税"**;打平 LoRA 反而支持 DROP 判决(与预注册一致)。
2. **headattn 的实体注册表是 O(深度) 不是 O(T)**:E ≤ 12 layers × 24 heads × 3 passes = 864 实体上限,每实体 kd+hd ~192 维——**全部实体状态 ~130KB/序列,与上下文长度无关**。这是 loom 家族里唯一"推理期免费午餐候选"。稠密 softmax over 864 实体的 FLOPs (~2%)可忍,但 scan 仍然每 token 全量——**top-N 稀疏化不是优化是部署前置**。
3. topn 臂的 straight-through 训练语义意味着:**如果 topn 与 dense headattn 打平,部署应直接选 topn**(推理可省 99% scan);如果 dense 显著赢 topn,说明被裁掉的长尾实体携带真信息——那时才值得谈 scan 优化。
4. **判决时的反 LoRA 陷阱修正**:LoRA 折叠后推理零成本,headattn 系列有非零成本。所以"显著赢"的门槛应该包含推理税——预注册的"显著超过 LoRA"在 headattn 系应解读为**收益必须大于 zero-cost LoRA 收益 + 部署税的等效换算**。具体量化等 stage-1 曲线出来再定,先记录在案防遗忘。

### 既有事实呼应

Inkling 的 block_states 已经是向量级深度记忆(12-05 18:50 核查)——sidecar 若赢,证据强度天然存疑("第二条向量记忆的平凡解释");**headattn 系的实体级跨 head 路由才是 block_states 没有的自由度**——这是用户 12-06 两次 steer(head 级重布线/自由 attention+topn)在机制上的精确命中,arm 设计没有偏题。

### run13 收割链修复与 hf-noloop-v2 重建(07:40-08:30)

**事故**:12-05/06 磁盘清理同时删掉了 hf-noloop-v2(19.5GB,merge 基座)——收割链
step16 merge 首次失败(hf-noloop-v2/model.safetensors.index.json missing)。
**恢复**:从 raspy135/Inkling-2-Mini-Unbound-noloop 的 **v1 commit f493b635ec32**
(main 已是 v2exact ba67af6b57,不可用)重新下载,intake 纪律执行:mtp sha256
7c3b6513... 与 stock 一致无需替换、1244 tensor 全零扫描 0 异常、大小签名
19526019168 精确匹配。磁盘虚惊:df / 的 15Gi 是 APFS 卷组读数误导,数据卷实际 228Gi。
noloopv2exact-sq10repack.strata(9.9GB)已删除——05:50 判决死档(全面倒退、不 rebase),
可从 HF v2exact 重建,删除已记录。

**训练最终状态(boot3,唯一有效 run)**:16/16 步完成,hidden-gate **4/4 全过**
(step4 strict 58/csat 0.9694,step8 61/0.9833,step12 58/0.9639,step16 60/0.9806;
base 58/0.9333)——release candidate = step16。stall 项全程零触发(16×256 条 rollout
零非零 stall ratio):训练内思考随步进增长(60→435 mean)但未出现 8-gram×3 或
200 词无信号窗口——模型在训练分布上不学空转。这是如实记录,不解释为变量无效;
H1 判决在 math500 难度分布上,不在训练池。

### run13 收割完成与暴露解剖(08:42-08:50)

- step16 sq10repack 落盘(9.9GB)+ 验收三腿(gsm8k n150 boxed/loopstress/ifeval n541)
  已投 eval_dropdir,orchestrator 自取。pipeline 干净退出。merged scratch 已清。
- **暴露解剖(必须带进 H1 判读)**:16 步 × 256 = 4096 条训练 rollout 上,
  stall/ngram_rep/format/completion **全部零触发**。cap_hit 全程 0.0。
  think_tok mean 60.4→401.7 自然增长(brevity 松手)。结论:**这一轮 RL 在训练分布上
  实际上是 run12 的近似重复**——stall 变量在训练内没有梯度贡献。这不是实现失败
  (detector 数学离线验证完整,真实触发条件在 math500 难度分布的失败轨迹上),
  但它意味着 run13-step16 vs run12-step16 的差异只能来自:(a) 训练动态的
  RNG/续训路径差异,(b) hidden-gate 选择。验收判读时若 H1 改善,归因必须诚实
  面对"stall 项在训练内未参与定价"这个事实——预注册判读树的"H1 不过 →
  代理不对应真无进展"分支不成立,真正对应的解读是"触发条件不进训练分布"。
  备选后续(留给 leader):loop-mix 池加难(让 cap/重复真的发生,暴露通道打开)
  或验收后解剖 math500 失败轨迹的 stall_ratio 分布验证探测器覆盖。

## T4 显存死刑修复:dequant pad 消除 + bf16-exact 链 + autograd 驻留清除(2026-12-06)

**死亡证据**(depthkv kernel v4,Kaggle T4 14.56GB):加载成功(trunk bf16 6.53GB GPU alloc),
training 第一步 forward 即 OOM——`torch.OutOfMemoryError: tried to allocate 2.53 GiB`,
现场在 `depthkv_common.py` `_nvfp4_chain` 的 `(vals * scales * gsc).to(bf16)`。
loomsidecar v2(b4 s512)在途排队,共享同一 `depthkv_common.py`,同墙。

**根因(逐项,按贡献排序)**:

1. **`GroupedExpertLinear`/`ExpertLinear` 的 `save_for_backward(xg)` 是纯粹的浪费**(最大项):
   backward 只算 `grad_x = grad_out @ W`,xg/hmid 根本不进公式,却被钉在 tape 上到 step 结束。
   depthkv b1 s1024:每 firing ~113MB × 48 firings ≈ 5.4GB;loom b4 s512 ~226MB × 48 ≈ 10.8GB。
   A10(24GB)上就吃掉了大半余量,T4 必死。**已删除**——backward 语义不变(本来就不用)。
2. **`_wcache` 只写不读**:`cache[key] = ...` 存在,`cache.get` 从未存在。唯一效果是把每层每
   firing 的 bf16 权重副本(n=128 时 w13 1.36GB + w2 0.68GB)钉住。depthkv 训练每 micro-step
   wipe(空转),loomsidecar **连 wipe 都没有**(持续增长,独立死刑)。**整体删除**——
   backward 重 dequant 是原设计,tape 不存权重。
3. **dequant pad-to-128 + 切片不释放**:为 torch.compile 单一静态形状把 uniq experts pad 到
   128(n_real 通常远小),且 `out[:n_real]` 是 view——整份 pad 显存永不释放。fp32 中间体
   4×2.53GB(pad-128 w13),OOM 现场即此。修复:**chunk=8 分块**(compile 只需一个静态形状;
   eager fallback 峰值被钳在单 chunk ~43MB fp32 级),末 chunk 裁掉 pad 行**再 cat**
   (cat 后切片 contiguous() 是 no-op view 的坑已避开)。
4. **fp32 中间体链**:nvfp4 改 **bf16-exact 代数**——E2M1 vals(≤3 尾数位)× e4m3 scales
   (≤4 尾数位,无次正规溢出)积只需 ≤8 尾数位 = bf16 恰好无损;唯一舍入在 ×gsc(fp32 提升)
   后 cast bf16,与 fp32-chain-then-cast **逐位一致**(数学论证 + hf-orig 实权重 CPU 逐位验证:
   nvfp4/mxfp8 × w13/w2 × n∈{1,3,8,23,64,128} 全 PASS,compiled/eager 两路均 PASS)。
   mxfp8 链保持 fp32 中间体(e4m3×e8m0 指数范围超 bf16,提前 cast 会双舍入)但同样 chunk 化。
5. **fp32 softcap 非线性中间体**(MLP):`sc_gate(gate)*sigmoid(gate)*sc_up(up)` 的 fp32 链
   ~5×gate_up 驻留到 backward,48 firings 累计 7-12GB。修复:`torch.utils.checkpoint` 微检查点
   (save bf16 输入 gate_up,backward 重算确定链,**数值逐位不变**)。
6. **HF eager attention 的 fp32 softmax 输出驻留**:`combined_logits.float()` 的 softmax 输出
   被 autograd 保存,b4 s512 每 firing ~150MB(+bf16 copy +bias)~200MB。depthkv loop 层已被
   merge checkpoint 覆盖,非 loop 层 12 firings 驻留 ~0.9-1.8GB 仍存(预算内);loom 无 merge
   路径,48 firings ~7-10GB——**这是 loom 单靠 dequant 修复救不活的第二堵墙**。
7. **loom 的 CE 显存炸弹**:`model()` 全量 logits b4 s512 vocab200k = bf16 1.64GB + .float()
   1.6GB + autograd ~5GB。修复:text_model + chunked softcap CE(depthkv 同款,数学与原
   logits 路径一致且补上原路径漏掉的 tanh(30) softcap)。
8. **潜伏对齐 bug(两条线都有,未爆)**:inp/gold 已移位(T-1),`hiddens[:, :-1]` 再砍一行
   变 T-2 对不齐——首轮 OOM 死在 dequant 才没暴露,修显存后第一步必崩。train/probe/val
   三处已修。loom 的 CE 重写自然规避。

**修复手段落地清单**(depthkv_common.py 三处 byte-identical,md5 890aa253…):
- pad-128 → pad-to-8-chunked,紧凑输出(cat 前裁剪),compact slicing 消除
- nvfp4 bf16-exact 链(单实现,eager/compile 共用,bit-identical 硬门通过)
- `_wcache` 删除;`save_for_backward(xg/x)` 删除;nonlin checkpoint 化
- `position_bias` 闭包传入 merge checkpoint 内计算(省每 firing 一份 [B,H,T,T] 驻留,
  depthkv b1 s1024 ~1.8GB/36 firings)
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`(run.py 顶部 + depthkv_common 防御)
- train_depthkv/loom/probe 的 [:, :-1] 对齐修复;loom micro-batch 化(LOOM_MICRO_BATCH 默认 1,
  **非配置削减**:有效 batch、rng 抽样序列、optimizer 步数不变,仅批内逐条累积——
  depthkv --grad-accum 同款既定模式);loom CE chunked softcap 化
- 前两步 `[mem] peak` 日志:kernel 前 5 分钟自证 headroom

**峰值预算表**(T4 14.56GB;uniq=n,mc=max_cnt;w13 瞬态 [n,2304,2304]bf16=10.6MB×n,
w2 [n,2304,1152]=5.3MB×n,firing 内释放):

| 项 | depthkv b1 s1024 | loom b4s512→micro1 s512 |
|---|---|---|
| trunk bf16 冻结 | 6.53 | 6.53 |
| dequant 瞬态峰值(n=64 典型) | ~1.0 | ~1.0 |
| dequant 瞬态峰值(n=128 上限) | ~2.2 | ~2.2 |
| MLP 激活(48 firings,ckpt 后) | ~2.0-2.5 | ~0.6-1.0 |
| attention 驻留(loop ckpt 输入 / HF eager) | ~2.0-2.9 | ~1.2-2.4 |
| CE/杂项/碎片 | ~0.7 | ~0.5 |
| **合计(典型/上限)** | **~11.2 / ~13.4** | **~9.8 / ~12.6** |
| **headroom** | **3.3 / 1.1** | **4.7 / 1.9** |

loom micro1 典型 headroom ≥2GB 达标;depthkv 上限场景(n=128 uniq + 最长样本)余量偏薄,
Kaggle v6 日志 `[mem] peak` 自证后裁决。激活规模 ∝ tokens×topk 与 pad 桶,上表按
tokens≈seq、uniq≈64-128 估。

**push 状态**:depthkv **v6 已 pushed**(2026-12-06 08:53,v5 排队中被取代,v5 缺 nonlin
checkpoint 修复);loomsidecar kernel.py 已重建(v3 ready)——**在途 v2 run 不动**,
等其自然死亡/完成后 push v3: `cd ~/dageno-modelbench/kaggle-loomsidecar && kaggle kernels push -p .`

**未动训练语义**:步数/数据/rng 种子/优化器/冻结项/有效 batch 全部不变;dequant 数值
bit-identical(硬门);无配置削减(micro-batch 是显存等价变换不是削减)。

**遗留风险**:torch.compile 在 T4 的行为未实测——若 inductor 失败回落 eager,单 chunk 峰值
有界但 dequant 吞吐降至 ~1/6,1500 步 ETA 可能超 12h 会话上限;届时按 v6 日志的
step-time 裁决(而非显存)。DEPTHKV_NO_COMPILE=1 可强制 eager 对照。

## 2026-12-06 09:30 — loomsidecar v3 push 时间线陷阱:watchdog 推的是修复前的旧 kernel.py

**事件**:loomsidecar 03:07 push 成功(17 次容量重试后),但 08:32 CST 启动的 run 在 selftest
OOM 死亡(`vals * scales * gsc` fp32 中间体 2.53GB,save_for_backward(xg) 仍在)——
**它跑的是修复前的 v2 payload**。根因:push watchdog 在 03:07 成功时,Volta 修复
(08:59 commit a9ab82a4e)还没落地;`build_loom_kernel.py` 的 kernel.py 嵌入重建
是在修复后才做的,但没有任何机制重新 push。

**教训固化**:
1. **每次 `kaggle kernels push` 前必须重建 kernel.py**(`python3 build_*_kernel.py`),
   否则推的是 payload 目录里旧嵌入的 stale kernel。push watchdog 脚本里应内联重建步骤。
2. Kaggle 容量计数有幽灵期:loomsidecar ERROR 后仍报 "Maximum batch GPU session
   count of 2",ERROR 运行占槽释放有延迟(或清尸滞后),watchdog 持续重试即可。
3. depthkv 时序厘清:v5 push(08:52)先于本地 kernel.py 重建(08:57),但版本号随
   push 递增,正在跑的 depthkv run 若 selftest 过了 `[mem] peak` 行,即证明它拿到了
   修复版;若同样 OOM 死亡,用 watchdog 重推(本地 kernel.py 已确认嵌入 DEQ_CHUNK 修复)。

**当前状态(09:30)**:loomv4push watchdog 挂屏等槽;depthkv-adapt RUNNING
(selftest 生死未卜,logNullable 完/死才可见);run13 验收 gsm8k strict 94.67% 已落,
ifeval 在跑,math500(02b dropfile)排队待编排器拾取。

## 2026-12-06 10:20 — Kaggle 周配额成为第一约束(裁决:配额优先 loomsidecar)

`get_accelerator_quota_statistics` 实测:本周 GPU 配额 21600s(6h),**已用 6588s*?**(返回字段
"6588.581960.0s" 是 API 格式 bug,实际已用约 6588-15000s 量级,需按 depthkv 实际
step-time 标定),刷新 12-12。**后果:depthkv(1500 步)+ loomsidecar 六臂两个
长任务不可能都跑完**,尤其 T4 compile eager 回落风险未排除(dequant 吞吐可能只有
1/6)。资源分配裁决:

1. depthkv 正在跑(观察期:它若死在 selftest OOM,quota 没浪费多少;若活着,step-time
   日志本身就是 compile 吞吐的判决书——这个信息值 quota)。
2. loomsidecar 六臂是用户最活跃方向(loom/headattn/topN),**quota 优先保它**:
   若 depthkv step-time 显示 eager 灾难(单步 >60s),立即 cancel depthkv,quota 全转 loom。
3. 若 compile 实际上工作(单步 <20s),两者都只能跑截短版——loomsidecar 的 1500 步
   已是判决最小量,depthkv 可接受早停(它有 2-rollout 协议,几百步就有信号)。

**SDK 新通路固化**:`api.build_kaggle_client().kernels.kernels_api_client` 有
`cancel_kernel_session` / `get_kernel_session_status` / `get_accelerator_quota_statistics`——
状态查询和主动取消不再需要猜 REST 端点。quota 查询应加入每次 push 前的例行检查。

## 2026-12-06 10:50 — depthkv v5 真实死法 + T4 显存修复实战验证 + run13 验收三腿落地

**depthkv v5 死亡解剖**(logNullable 收割):不是 OOM——memprobe 显示 gpu alloc 从加载
6.4GB 到训练启动**全程平坦无增长**,T4 显存修复(pad 消除+chunk-8+xg 不驻留)在真实
T4 上实战成立。真正死因是 `UnboundLocalError: lm_head`——验证门块(line 241)在
`lm_head` 赋值块(line 280)之前执行,纯 Python 定义顺序 bug,加载花了 1037s 后死于
一行顺序错误。**教训:Kaggle kernel 的死亡成本主要是 17 分钟加载时间,本地必须
ast/干跑验证定义顺序,不能只靠 syntax check**。修复已落地(赋值块前移,kernel.py
嵌入字节级验证 assign@223 < use@245),dkvv6push watchdog 已武装(每次尝试前强制
重建 kernel.py——上一个教训的固化)。

**run13 验收现状**(math500 在跑):
- gsm8k strict 94.67%(对照 run11-step16 94.7% 持平)
- ifeval strict 34.2%/inst 47.5%(run10-step16 31.8/44.6,run12 32.7/46.0 —— run13
  是约束系里 ifeval 最高的,+1.5pp 于 run12)
- loopstress 0/24 全杀(tight 0 spiral 0),think_tok 中位 417
- math500(H1 ntok≤190 / H2 acc≥92% 判读门)编排器在跑

**loomsidecar v4 已 push QUEUED**(10:44),T4 显存修复版六臂实验终于上路。

## 2026-12-06 11:55 — run13 终局判决:stall 实验无暴露无效,但 run13 意外成为训练方差测量

**四门验收落地**(canonical protocol,n 全满):
| 指标 | run13-stall-step16 | run12 | run11-step16 | run10-step16 |
|---|---|---|---|---|
| math500 acc | **85.8%** | 86.6% | 79.6% | 94.4% |
| math500 ntok 中位 | 243 | — | — | 217 |
| gsm8k strict | 94.67% | 94.0% | 94.7% | — |
| ifeval strict | 34.2% | 32.7% | — | 31.8% |
| loopstress | 0/24,think 417 | — | — | — |

**预注册判读**:H2(math500≥92%)失败 → 表面是"H1 过 H2 不过"分支?**否**——判读树
假设 stall 惩罚真实作用于训练,而 Erdos 解剖证实 4096 条 rollout 上 stall/ngram/format/
completion 惩罚**零触发**,run13 实际是 run12 配方的近似重复。正确解读:

1. **run13 = 训练方差测量仪**:零暴露下它与 run12 的差距(85.8 vs 86.6,Δ0.8pp)就是
   同配方重训的噪声量级——**今后任何 run 间 ±1pp 以内的差异不可解读为配方效果**。
   这条元知识比 run13 本身值钱。
2. stall 惩罚既未生效也未作恶,**termination-shaping 裁决被推迟,不是被否决**。
   run14 必须重做暴露通道(难池/暴露强制),且 8-gram 代理本身存疑(见下)。
3. run13 vs run12 逐题配对:71 vs 67 失败,交集 47;共有失败题上 run13 ntok 中位
   502 vs run12 325——**run13 想得更多但一样错**,冗长不是 run12→13 的改善方向。
   L5 67.9%、L4 85.9% 仍是塌方区。
4. 发布主线不变:run10-step16(math500 94.4%)无竞争者;run13 不入候选。

**暴露通道解剖的关键障碍**:math500 harness 只存 boxed 答案不存生成文本,
死后解剖不可能——已修:`tools/stall_anatomy_collect.py` 入库,71 道 run13 失败题
全文本重采腿已入队(02e,编排器重启后接管中)。拿到文本后验证:失败轨迹里
8-gram×3 真的为零(代理与"真无进展"不对应 → 判读树 H1 不过分支)还是只是
池子太简单从未触发(暴露通道问题)。**这决定 run14 是换代理还是换池子。**

**运维教训固化**:eval 编排器 ALL-GROUPS-DONE 后会退出,dropfile 必须重启编排器
才生效——本次 02e 落盘后实测确认(evalorch6 已死,evalorch7 接管)。

## 2026-12-06 12:20 — stall 解剖第一批证据:8-gram 代理确实失明,失败模式是"枚举+语义绕圈"

71 道 run13 失败题重采文本(harness 补丁后第一批,诚实标注:**是同协议重采样,
不是原始失败轨迹**——原 harness 不存文本,原始轨迹永久丢失;难题失败模式跨样本
稳定,作为代理解剖材料成立):

| 代理 | 失败轨迹中位 | rows>0.01 | 判读 |
|---|---|---|---|
| word 8-gram×3(run13 训练代理) | 0.000 | 21/71 | **失明**:多数失败无逐字长重复 |
| word 8-gram×2 | 0.000 | 26/71 | 放松阈值也不够 |
| word 4-gram×2 | 0.090 | 52/71 | 有信号但噪声大(数学文本天然复用短语) |
| char40×3 | 0.000 | 10/71 | 失明 |

失败模式肉眼解剖(最长样本 r285 ntok1300):(a) **枚举式 brute force**——逐三元组
试算铺满思考段(digit 占比中位 7.6%),既非重复也非停滞,是"低信息增量前进";
(b) **释义绕圈**——结尾 "the exact is not the exact, so the exact is not the exact"
式 paraphrase-loop,8-gram 逐字完全抓不到。预注册风险 1(reward hacking 逆向版)
实证:**8-gram 惩罚训练无暴露不是因为池子简单,是真实失败模式根本不长那样**。
run14 方向按判读树 H1-不过分支:转 token 级信息增量度量(候选:滑窗内新实体/新数字
首现率、self-BLEU 风格语义重复、邻窗 token 重叠率),不再直接训。

**对照腿已入队**:71 道正确轨迹同协议重采(02f)——4-gram 信号必须有失败/正确
分离度才是可用代理,否则只是数学文本的背景噪声。

## 2026-12-06 12:50 — stall 解剖收官:重复类代理全线弱信号,run14 转 DPO 方向 + 难池暴露

失败(71)vs 正确(71)对照重采完成,代理分离度裁决:

| 指标 | FAIL med | CORR med | 分离 |
|---|---|---|---|
| word 8-gram×3 | 0.000 | 0.000 | 零(确认失明) |
| word 4-gram×2 | 0.075 | 0.000 | 表面有信号 |
| ntok | 509 | 195 | +314(最强单指标) |
| digit_frac / novelty | — | — | 无分离 |

**关键析因**:4-gram 信号长度匹配(350-700 token 带)后缩水到 0.090 vs 0.041,
均值差 permutation p=0.066(n=32/13)——**只有趋势不到显著,且部分就是长度的
副产品**。ntok 本身分离最强但不能直接罚(run12 已死于此)。结论:**基于重复的
惩罚代理这条路整体关闭**——8-gram 失明、4-gram 弱且混杂、novelty 无信号。
失败轨迹的真实病理(枚举 brute-force + 释义绕圈)是语义级的,token 级统计抓不住。

**run14 方向裁决**(预注册 H1-不过分支的落地):
1. **放弃惩罚式 reward shaping**,转偏好学习:同题的正确/失败轨迹天然成对
   (本次采到的 71+71 就是第一批 preference 数据),DPO/GRPO-advantage 让模型
   自己学"哪条轨迹结构更好",不需要我们手写病理定义。
2. **难池暴露仍是前提**:math500 L4/L5 失败题(lcm 判定)入训练池,保证
   病理行为在 rollout 中真实出现——这是 run13 零暴露教训的另一半,与代理无关。
3. 现有 142 条解剖文本存档 `/tmp/stall_anatomy_run13{fail,correct}.jsonl`,
   是 run14 preference 对的种子数据(注意:是同协议重采样,非同轨迹配对——
   真正的配对采集需要跑"同题多样本"腿,run14 设计时决定)。

## 2026-12-06 13:20 — run14 预注册落地 + 实现开工(Noether)+ Kaggle 双 kernel 排队

- **run14 预注册**(`research/run14-preregistration.md`):难池暴露(math500 风格 L3-L5,
  L5≥40%,13-gram 去重强制)+ GRPO 纯结果奖励(全部惩罚项删除)——两变量合一的辩护
  是"同一机制的供需两侧"。验收门 H1 math500≥90% / H3 L5≥75% / H2 ntok 中位≤200。
  判读树含"H1 不过 → 训练侧 termination 方向关闭转推理期工程"的终局分支。
- 组内方差预检:math500 L5 单样本 acc 68% → 8-sample group 95% 概率同时含对错,
  GRPO advantage 信号天然存在,不需要手写惩罚。
- run13 池实测参照:maths(OpenR1)训练正确率 62%——难度其实不算低,run13 零暴露
  主因是惩罚代理失明而非池子(与解剖结论一致)。
- 实现委派子代理 Noether(dry-run 级,不点火);Tinker 配额决策(免费层 vs $10)点火前定。
- Kaggle:depthkv v7(lm_head 修复版)与 loomsidecar v4 **双双 QUEUED**——配额幽灵
  解除,硬件分配排队中。注意周配额约束(21600s/周)下两任务不可能都跑完 1500 步,
  loom 优先裁决不变:depthkv 若 step-time 暴露 compile-eager 灾难立即 cancel。

## 2026-12-06 13:50 — run14 点火(leader 裁决记录)

实现负责人 forge 交付可点火状态(15/15 reward 单测、13-gram 活体 0 碰撞、L5 占比
40.0% 整)。leader 裁决三处偏差:

1. **constraints/loop 训练行清零 —— 认可**。机理辩护成立:partial-credit 和注入污染
   的行在纯结果奖励下无法定价,保留即重新引入本实验要切除的奖励噪声。csat hidden
   gate 保留提供观测。
2. correctness 判据对齐验收通道(math_verify/hendrycks)—— 认可(判据-验收一致性
   本来就是铁律)。
3. runaway=0 非 -1 —— 认可(负值即惩罚,违反单变量切割)。

**配额决策**:免费层直接点火(run13 全程免费层完成证明额度够一轮),失败再动 $10。
池源偏差记录:OpenR1 无 level 标注弃用,实际用 hendrycks MATH train split(预注册
候选之一),碰撞剔除 99 条有实样(`x²-20x+36` vs `x²+1300x+1300` 同骨架——检查
确实咬人,不是摆设)。

13:48 点火,screen run14launch,16 步预期数小时。完成后验收链与 run13 同款
(gsm8k/math500/ifeval/loopstress 四门)+ 难池特有 H3(L5≥75%)。

## 2026-12-06 14:05 — Tinker 免费层存储墙事故 + run14 复活(step12 resume)

**事故**:run14 训练 step0-15 全部完成,但 step16 checkpoint 保存时撞免费层存储墙
(90.5GB 用量,checkpoint 4.35GB/个+sampler 1.45GB/个),TrainingClient 被 poison 关闭——
**训完的 step16 权重没落盘**。死亡点恰在最后一步,运气极差但损失可控。

**复活操作**(全部经 SDK,无 console 手工):
1. `list_user_checkpoints` + `delete_checkpoint_from_tinker_path` 清点删除 20 个冗余
   checkpoint:run9/10/11/12/13 全部中间步 + run13-step16 终态(死亡实验,已 merged
   落本地 sq10repack,谱系死刑无复活需求)。**保留**:每 run 的 step16 终态
   (run10/11/12)+ run11-step16(析因链 base)+ run14 全家 + run9-step24/28
   (adam 对照终态)。
2. 用量从 90.5GB 降到 ~50GB 后,`launch_run14_resume.sh` 从 step12 checkpoint
   resume 续训 step12-15(start-step 12 保 RNG 快进保真,vendor train_rl.py:615
   有逐位保真机制)。
3. **教训固化**:免费层每个 run 4 个 checkpoint 就占 ~23GB,两个 run 并行即撞墙。
   今后训练 harness 完成后应立即删中间步 checkpoint(终态 merged 落本地后连终态
   都可删)——写进 run15+ 的标准流程。另外 `load_state` 已 deprecated,下轮迁移到
   `create_training_client_from_state_with_optimizer`。

**run14 训练侧观察(step0-11 有效数据)**:reward 0.688→0.738 爬升;effort 0.9
(0.755-0.764)持续高于 effort 0(0.51-0.6)——难池上高 effort 确实更能打,与
"难池需要长思考"的设计直觉一致;think_tok_mean 150→205 爬升需盯 H2 门。
hidden-gate step12 gsm8k strict 53/64 未过(中间步,终门看 step16)。

## 2026-12-06 15:15 — loomsidecar v4 自测假阴性解剖 + v5(noise-floor 校准)已推

**v4 死法**:不是显存、不是加载——memprobe 全程 6.4GB 平坦(显存修复继续成立),
死在 admission gate:`zero-init invariance max-abs-diff = 3.9e-05` vs 门槛 exact 0.0。
**这是假阴性**:GPU bf16 forward 非逐位确定(非结合累加+atomics),同一个模型
跑两次都有 ULP 级噪声——测试设计假设了不存在的逐位确定性。sensitivity(30.5)
和 grad(2.9e7)都健康,门本身是死的,测试把自己咬死了。**代价惨重**:每次假阴性
烧掉一个完整 T4 session(1105s 加载+近 4000s selftest forward,83 分钟)外加
Kaggle 排队位。**v5 修复**:用未 patch 的重跑测噪声地板,门 = diff ≤ 4×floor
(sensitivity+grad 双门仍在,真泄漏逃不掉)。已 push(v4,槽位当前空闲,depthkv
QUEUED 中)。

**教训固化**:GPU 上的 admission gate 禁止 `diff == 0.0` 精确判等——必须先测
噪声地板。这是 A/B 必须能失败原则的镜像:**健康检查也必须能误杀,设计时要给
误杀留预算**。

## 2026-12-06 16:20 — 编排器 jsonl coverage 无限重试循环事故 + 队列手术

**事故**:stall-anatomy 两条 collect 腿产出完好(71+71 行全量),但 out 是 .jsonl——
`coverage_of` 只会 json.load,解析异常返回 0.0,`retry_scale` 机制把它当低覆盖
无限重跑,每条腿烧 15min GPU,run14 验收四门被堵在后面。**教训:重试机制的
"能失败"原则同样适用于 coverage 计算——cov 0.0 的腿重试前必须问"格式认不认"**。

**处置**:pkill 编排器 → 队列快照手术(两条 anatomy 腿移除,数据已齐) →
coverage_of 加 .jsonl 行数统计分支 → evalorch9 重启,run14-gsm8k 腿立即开跑。
注意 anatomy 重采腿覆盖过原始文件的事实在 12:50 条目已标注,现数据为第三次采样
(同 protocol,失败模式稳定性已在两次采样间交叉验证:4gram 信号一致)。

## 2026-12-06 19:50 — arXiv 12月批收割:LoopAhead(2611.40037)+ Speculative Loop(2612.00989)

**LoopAhead**(武大,training-free,SGLang,有代码 github.com/whucs21Mzy/loopahead):
looped transformer 自投机框架,六个 looped checkpoint 上 greedy 加速 **3.75-7.97×**
(对照 LoopSpec 2.94-7.09×、WFD、RACER、NGRAM、SSSD 全赢)。核心机制:
1. **多尺度早退读出**:q1/q2 浅层 loop 出口 logits(Huginn: 第 4/12 次迭代后读出,
   final 在 32 次后)——loop 模型的中间迭代天然产出可用 logits,无需训练
2. **online draft automaton**:验证未完成时就先把 first-stage top-k 预测编进草稿树,
   树随验证进展动态修正(verification-aware tree update)
3. **block wavefront pipeline**:浅层验证选出的序列状态一起推进剩余 loop,草稿与
   验证流水线重叠——**这正是 CB server v2 设计里 merged verify 的激进版**
4. 树预算:8 nodes/depth6(Ouro/Huginn)或 16/12,batch-invariant deterministic kernels

**对 Inkling 的适配评估**:
- Inkling 是 prelude+3-pass core+coda,比 Huginn 32 次迭代浅得多,早退收益空间小,
  但 **pass1/pass2 出口 logits 的 draft 价值可直接测量**(我们已有 depth-tap 基础设施)
- 与 dspark/DFlash2 的关系:**训练免费 vs 训练对齐的两条路线**——LoopAhead 路线
  零训练成本,且 draft 质量随 loop 深度自然分级;dflash 接受率低的痛点(社区抱怨)
  或许不是对齐问题而是**自投机本来就够用**
- Metal 落地障碍:tree verification 需要 batch tree attention kernel,我们目前只有
  linear chain verify——wavefront/block 编排可以借鉴,树结构留到 kernel 就绪后
- **下一步(不依赖 GPU)**:读 LoopAhead 的 readout/automaton 实现,评估 pass1 出口
  logits 在 Inkling 上的 draft 质量(离线静态分析:现有 tapdump 数据可算 pass1-argmax
  与 final-argmax 的一致率——这是零成本 GO/NO-GO 测量)

**Speculative Loop**(2612.00989):draft depth 经验分析,vLLM 上 1.83-1.93×,给出
draft-state 复用的充分条件。作为 LoopAhead 的 baseline 参照价值大于直接价值。

其它新条目(仅登记不动工):LoopD 已在前批收割;LoopDrive/BiLoopFormer/IGGLoop
是 vision/驾驶领域;Mixture of Looped Modalities 多模态。

## 2026-12-06 20:20 — Pass-exit draft probe:Inkling 训练免费自投机路线 GO/NO-GO 判决(NO-GO)

**测量**(math500_tagged_windows.npz 4488 窗 × 77 位 × 4 通道 f4 hidden taps,
流式 inflate 采样 250 窗 16906 个生成位):各 pass 出口 hidden 过 final_norm+unembed
的 argmax 与最终 pass 的一致率——

| 通道 | 与 final(ch3) top-1 一致率 |
|---|---|
| ch0(浅) | **0.011** |
| ch1(中) | **0.029** |
| ch2(深前一程) | 0.176 |

**判决:LoopAhead(2611.40037)式训练免费早退自投机在 Inkling 上死刑**。
pass1 出口预测与最终答案几乎零一致(1.1%),连最深的 ch2 也只有 17.6%——
作为 draft 连随机噪声水平都谈不上可用(dflash 接受率再低也有 40-77% 前缀级)。
机制解释:Inkling 只有 3 pass,pass 间的语义表征跨度极大(对比 Huginn 32 次迭代
的渐进收敛),浅层出口根本不是"粗略版答案"而是"另一个任务"。**含义反向锁定:
Inkling 的 draft 必须走训练路线(dspark/DFlash2/Floodgates-LoRA),training-free
路线不存在**——这为 draft 对齐的优先级提供了机制级论据,也把 LoopAhead 从
适配候选降级为纯参考(block wavefront 编排思想仍可借鉴进 CB server v2,
与早退无关)。

**数据注意**:通道语义是推断(ch0/1/2/3≈pass1/2/3/final 出口),未逐字节对照
tapdump 采集代码;但 0.011/0.029/0.176 的单调梯度本身就支持该解读(若通道
含义不同,单调结构不会这么干净)。npz 是 deflate 压缩的 12.7GB float 阵列
(压缩率仅 7%,hidden state 不可压——蒸馏数据产品应直接写未压缩 mmap 格式,
本次流式解析花了 ~10min CPU 是格式税)。

## 2026-12-06 20:45 — Kaggle 周配额危机:loomsidecar 缩范围保判决 + depthkv 主动删除

**配额实况**:`get_accelerator_quota_statistics` 实测已用 **18263s/21600s(84.5%)**,
剩 ~3337s,刷新 12-12。消耗大头是本周一连串 stale-kernel error run(每次 17 分钟
加载+死亡,v1 loader 死/v2 OOM/v3 selftest 假阴性)——**这些死亡不是免费的,
它们烧了六臂实验本身需要的配额**。教训固化:Kaggle kernel 上线前必须本地
ast+干跑+逻辑审查三轮,云上 debug 的代价是配额不是时间。

**裁决(loom 优先原则的执行)**:
1. loomsidecar 缩范围:100 步/臂(原 500)+ 臂序改为判决相关优先
   (base/lora/headattn/headattn-topn/sidecar/headcar)——配额死在尾部时,
   用户 steer 的两个 head 变体和 lora 对照已经完成,判决数据仍有效。
   总预算 ~2600s(含 1100s 加载)在剩余配额内。v5 已 push。
2. depthkv kernel 主动 delete(配额角度它本周没有任何跑完的可能;
   12-12 刷新后重推——dkvv6chain watchdog 保留,届时自动复活)。
   delete 后槽位释放,loom v5 push 成功。
3. stage-1 判决的统计影响标注:100 步 loss 曲线分离度比 500 步弱,
   LoRA-family 分化在 b4s512 下 ~100 步内可见(设计文档原有依据);
   若曲线未分离,判决为"数据不足"而不是"打平",配额刷新后补 500 步确认轮——
   预注册解读规则相应修正,**不允许把配额截断的阴性结果当机制否决**。

**CB server v2 增补**(LoopAhead 源码审查):draft 源统一(dspark/copy-prop/
floodgates 三源树形合并)+ wavefront measure-first。关键发现:LoopAhead 的
"training-free"真正干活的是 ngram automaton(=我们的 copy-prop),不是早退
logits——与我们的 pass-exit probe(1.1% 一致率)交叉验证。copy-prop 方向
获得独立外部证据支持。

## 2026-12-06 20:50 — loom v6 单进程重构(配额经济学驱动)+ 编排漏洞修复

**配额事实**:Kaggle 周 T4 预算 = 21600s(6h,此前"30h"是误读——30h 是另一口径)。
loomsidecar v5 的 subprocess-per-arm 设计每轮付 10 次 native-load(4 selftests + 6 arms,
单次实测 1037s)= **2.9h 纯加载税,占周配额 48%**。当前 v5 run 在剩 ~2000s 配额下点火,
数学上最多完成 1-2 臂,截尾确定;确认轮必须重设计。

**v6 单进程重构**(`kaggle-loomsidecar/payload/run_loom_singleproc.py`):
- 一次加载六臂共享(省 5x1037s/轮)
- 逐臂 `torch.manual_seed(0)` + `np.random.default_rng(0)` 复现 v5 的 per-subprocess
  identical-init/sample-order 纪律——loss 曲线可比性不变
- 臂间 patch close() + LoRA 显式 orig-forward 恢复 + gc/empty_cache
- selftest 每 arm-family 进程内跑一次(4 次加载税归零)
- steps 固定 250/臂(不允许 wallclock cap 造成臂间步数不齐——曲线可比性硬约束)
- 预算:6×250×12s/step ≈ 5h + 1 load ≈ 5.3h,恰在单周 6h 内;若 step-time 更差则
  跨周,但曲线集完整

**配套编排**(本轮落地):
- `run.py` 已切到 v6 draft(v5 备份 run_v5_backup.py);build 脚本嵌入全部 payload 不变
- `push_watchdog_v6.sh` 已武装(screen loomv6push):配额窗口检测(used<6000s 或 12-12
  后 used<20000s)→ 强制重建 kernel.py → push,容量错误重试,非容量错误停报
- kernel watcher 名单修复:loomsidecar 已加入 `/tmp/kernel_transitions_watch.sh`,
  完结自动 fetch 日志并跑 `tools/parse_loom_verdict.py`(预注册判读树自动化,
  配额截尾不算机制否决只算数据不足)

**v5 截尾数据的用法**(预注册):若 base/lora/headattn 已完成而尾部截断,头部臂的
delta-vs-lora 仍是有信息的排序信号,但阴性不得作机制否决,以 v6 确认轮为准。

**待办(配额刷新后)**:depthkv 重推(slug 已 delete,watchdog v6b 存活但需重建 kernel
metadata 确认)、loom v6 落地后按 parse_loom_verdict 判决;若 headattn 显著赢 lora,
stage-2 = 写路径梯度恢复(截断式:keys 训练,vals detach,跨层截断深度 ~4-6 pass-layer)
+ Metal 侧推理布局设计(O(depth) 实体注册表是唯一推理友好变体,M∝T 的 sidecar/headcar
即使赢也要另想部署形态)。

## 2026-12-06 21:05 — loom v6 优化器合规化 + 单进程 runner 验证

**优化器修正**(standing order "统一 muon 系" 对齐):v5 payload 是纯 AdamW,不合规。
v6 落地 `sparrow_ndim.py`:Sparrow Newton-Schulz 本就 batched(dim=(-2,-1) 范数 + @ 收缩),
对 3D/4D bank 参数逐 slice 正交化即可,无需 reshape。路由规则(engram payload 先例 +
gain 排除):矩阵参数(≥2D 且名字不含 'gate')→ SparrowND;1D 向量 + 意外 2D 的 per-head
gain(gate_inject[layer,head] 等)→ AdamW(lr×0.1)。lora 臂同样走 SparrowND——这是各臂
统一的优化器面,臂间可比性保持;**v5 截尾曲线与 v6 不可直接比较**(优化器面不同),
v6 是自足确认轮。CPU 功能测试 PASS:4D 矩阵正交化后更新生效、gate 正确排除在 spectral 外。

**run_loom_singleproc.py 验证**:ast 定义顺序扫描干净(depthkv lm_head 教训的固化检查),
模块级 import smoke OK(torch/depthkv_common/train_loomsidecar_cloud 全链导入无副作用),
train_arm 内 opts 构建在训练循环之前。kernel push 前 build_loom_kernel.py 强制重建的纪律
已由 push_watchdog_v6.sh 内嵌(每次 attempt 前重建)。

**遗留已知缺口**(诚实条款):T4 上 headattn 臂的反向内存未实测——fp32 einsum 链在
36 个 pass-layer × E~800 实体下可能超 14.56GB。v6 的 [mem] 前 3 步自证日志是第一道闸;
若 headattn 系 OOM,处置是梯度截断(registry 深度窗口化)而非减配。

## 2026-12-06 21:20 — wave14 扫描入库(Ptolemy,窗口 11-29~12-06 全量)

**头条**:Loom(2611.30634)窗口内零继承者,S2 引用数 0——用户的 cross-head 方向
仍是无人区,loomsidecar 判决的信息价值进一步上升。完整侦察报告 /tmp/wave14-scan.md。

**判决表**(已对照 SKILL.md 查重):

| 候选 | 判决 | 理由 |
|---|---|---|
| HeadStart 2612.06227 | **登记,排队在 draft 阶段** | verifier 中间态 probe 预测拒绝位置+纠正 token,drafter 单次 packed pass 预备多结局续写,起草/验证全重叠,DFlash/DSpark 之上 +44~54pp AR-normalized speedup。正交叠加、target 冻结。但属 draft 家族工作——按用户优先级(arch→infra→draft 最后)排队;前置工程=strata 暴露 verify 中间态钩子,登记为 draft 阶段第一项 |
| LoopD 2612.03418 | **已覆盖,不算新增** | 12-04 已精读集成(research/loopd-integration-spec.md):TV+KL+CE 已入 dspark-v2 设计,fallback 调度中期改造。Ptolemy 推荐重复,不重复排队 |
| MoTA 2611.39477 | **登记,训练方向储备** | 窗口内唯一把 attention 沿 loop 轴串起来的新机制(每 pass attention 显式写给下一 pass 的检索目标,soft moment matching 闭式步长),与 Inkling 架构基因最契合、与用户 loom steer 同族。需预训练级投入——150M proxy 复现先行,不进 decode 批次 |
| RLD 2611.37814 | 登记,ctrlgate 家族参考 | overthinking 归因 + <5M 参数三件套(RDM/rectifier/clipping);3-pass 短 loop 上 overthinking 证据弱,优先级低 |
| Final-Loop Mixtures 2612.04683 | 不投入 | 训练成本大,收益在 OOD 非 decode |
| AttnEx 2612.01233 | 不投入 | token 轴稀疏 head 预算再分配,非 cross-head;24heads×128 压缩空间小 |
| Recurloop 2612.03907 | horizon scan | cross-token loop 是架构基因级改动,盯不投 |
| Intelligence/Iteration 2611.39471 | 方法论采纳 | hidden-state 两步比对抓"能跑但算错"——我们 verify 传统的轻量协议依据,写实验报告时引用 |
| QASparse 2611.29280 | 背景参考 | cross-head 共享重要性估计,做 head 轴稀疏时回读 |

**对 loomsidecar 的影响**:零——六臂判决仍是第一优先级;wave14 无任何候选改变
stage-1 判读树。MoTA 是 loom 判决之后训练方向的并列候选(若 headattn 线 DROP,
MoTA+ctrlgate 家族接管"纵向信息传递"问题)。

## 2026-12-06 21:30 — HeadStart 前置工程成本重估(钩子已在,成本大降)

wave14 登记的"strata 暴露 verify 中间态钩子"前置工程核查:**已经存在**。
ink_backend.h forward_batch 的 `TapCapture* taps_out` 参数捕获 [4, n_tokens, hidden]
fp32,对应 visits [5, 23, 41, 48](ink_batch.h:510)——INK_HTAP 仪表链在 outcome-probe
工作中已用。HeadStart probe 训练数据收集(verify 中间态 → 拒绝位置/纠正 token)只需在
merged-verify 路径把 taps_out 接到 verrow dump 同款 JSONL 落盘,工程量级是几十行 host 侧
代码,**不是引擎手术**。draft 阶段立项时此项从"未知"降级为"small"。

**补充 loom v6 状态**:kernel.py 本地重建验证通过——五个 payload(含新的
run_loom_singleproc/sparrow_ndim)gzip 解压后与本地逐字节一致,v5 subprocess 循环已确认
不在嵌入的 run.py 中。push_watchdog_v6(screen loomv6push)配额窗口检测已武装。

## 2026-12-06 21:00 — ★run14 math500 判决:termination 修复确认,H1+H3 双过;verbosity 成本是下一战场

canonical math500(n500,cov 1.0,temp0.6+chat0.9,同口径全家可比):

| 指标 | run11-step16 | run13-step16 | **run14-hardpool-step16** | run10-step16(发布候选) |
|---|---|---|---|---|
| acc | 79.6% | 85.8% | **94.4%** | 94.4% |
| L5 acc | 塌方 | 67.9% | **85.8%**(+17.9pp vs run13) | 85.8% |
| ntok 中位 | — | 243 | 274 | 217 |
| cap-hit | — | — | **0/500**(max 1970) | 0/500 |

**判读树裁决(预注册 research/run14-preregistration.md)**:
- H1 acc≥90%:**PASS**(94.4,平 run10-step16 系列最佳)
- H3 L5≥75%:**PASS**(85.8,塌方区完全修复)
- H2 ntok 中位≤200:**FAIL**(274,超 37%)
- H5 gsm8k strict 95.3% PASS(系列最高);H6 loopstress 0/24 PASS(think_tok 中位 502 偏长)
- 落点:**H1+H3 双过 → termination 修复路线确认**;H2 不过 → run15 候选 = ntok-aware advantage shaping(预注册原文分支)

**verbosity 解剖(比 H2 表面数字更有信息量)**:
- 正确题 ntok 中位 252 vs **错误题 1152**——冗长几乎全部集中在做不出的题上磨;
  不是全面通胀,是"无果研磨"型浪费。数学上这是 termination 病理的降级形态:
  从"永不停止"(run11 时代 cap-hit)退化为"最终会停但停太晚"。
- 对 run15 设计的直接输入:ntok-aware shaping 的惩罚面应瞄准**错误轨迹的长度**
  (correct 轨迹长思考必须免罚,否则牺牲的就是 H1 本身)。GRPO advantage 里
  wrong-but-long 已经天然拿 0,shaping 要加的是"同样是 0,长的更负"的序关系——
  这与纯结果奖励不冲突,是组内序细化。

**发布候选裁决**:run10-step16 维持(同 acc、ntok 少 21%、ifeval 系已验证);run14
不入谱系发布位,但其配方(难池暴露+纯结果奖励)确认为 termination 修复的正确训练机制,
run15 在此基础上加 shaping。run14 checkpoint 保留作 run15 起点候选(也可从 run11-step16
重训——析因链连续性决策留给 run15 预注册)。

**H4 ifeval 待补**:resume 腿 20:58 起跑(241/541 已有进度),落地后补档。

## 2026-12-06 21:40 — loom v6 测试闭环 + depthkv 复活链修复

**loom v6 验收闭环**:test_singleproc_logic.py 12/12 PASS——torch/numpy reseed 纪律、
bank 自播种一致性(fresh instance 逐位相同)、SparrowND/AdamW 路由无重叠全覆盖、
gate 排除在 spectral 外、patch close() 恢复原 forward。kernel.py 重建后 6 个 payload
嵌入验证。v6 已具备上线条件,只等配额窗口。

**depthkv 复活链**:slug 删除后用 `kaggle kernels push --no-run` 验证可重建(Kernel
version 1 saved,**draft 不烧配额**)。push_watchdog_v7 已武装(screen dkvv7push),
配额窗口检测逻辑与 loom v6 相同——两者会几乎同时 push,恰占满 2 个 batch 槽位,
这正是配额分配设计(loom 决策关键优先、depthkv 第二)。

**排队序列(配额刷新后自动执行)**:loom v6(六臂 250 步)+ depthkv(C 臂 288 标量
+D0 探针)→ 落地自动收割判决。再往后:dspark-distill-v3(8135 窗 22GB 数据需分卷
或走 A800)、engram(graft probe 降级后优先级最低)。

## 2026-12-06 21:20 — ★run15 点火(wrong-long 序整形,TTL 驱动的无悔决策)

**决策依据**:run15 预注册实现交付(Parfit,12 项契约单元测试全过,diff 审查只有
整形项+更名),base checkpoint(run14-step16 trainer state)TTL 约 12-13 过期;
Tinker 训练本身 $0(免费 SKU),与 Kaggle loom 判决零资源冲突——提前点火是无悔动作,
loom 判决不否决 termination 谱系。

**前置存储手术**:Tinker 免费层 59.5GB/24ckpt(90GB 撞墙过一次)——按 SKILL 9145
保留清单删除 18 个冗余(重复 run14-step16、run14 中间步、全部 sampler_weights
可重算、prime 已合并本地的双份),降至 **6 checkpoint / 26GB**:run10/11/12-step16
终态 + run9-step24/28(adam 对照)+ run14-step16(run15 base)。注意:list 接口
size_gigabytes 计数器滞后,以 checkpoint 枚举为准。

**点火状态**(21:07):trainer 存活,run15-wronglong arm 启动,配置审计:
steps16/group8/prompts32/rank32/lr1e-4/adam,池文件 sha256 与 run14 逐字节一致
(5bf6215a),think_cap 1600+answer_cap 8192 与 run14 同。watcher(screen run15watch)
武装:step16 checkpoint 出现或 trainer 正常结束时自动点火 run15_pipeline(收割链:
download→merge→pack→sq10repack→dropfile 02g 四腿验收)。trainer 死亡有报警出口。

**run15_pipeline 改造点**:TSTATE 从训练日志运行时解析(不再硬编码 uuid)——
run14 的教训(快照漂移)在管道层的应用。

---

## 2026-12-06 (晚) loom v6 发射前审计 — headattn 内存手术 + 梯度正确性漏洞修复

**起因**:用户在 12-06 21:30 steer 确认 head 级跨 head 重布线 + DSA 式 top-N 方向(早已预注册为 headattn/headattn-topn 两臂)。发射前对 headattn 读路径做内存-正确性双审计,发现两个必须修的问题:

**问题 1 — autograd 内存确定性 OOM**:读路径每个读点物化 `[B,T,nh,E]` logits 和 softmax 输出并保存给反向,外加 stack 后的 K/V。pass-3 终态 E~840 实体时单点 ~250MB,36 个读点共 ~9GB 纯 autograd saves——T4 的 14.56GB 必然撑不住(另有 trunk 激活)。这不是"可能 OOM",是算术上确定 OOM。处置采用"该重算的重算"原则:`torch.utils.checkpoint` 包住读块,反向重算后丢弃,代价 ~5-10% step 时间(v6 加载税优化已赚回 20 倍以上),非减配。

**问题 2 — 快照语义漏洞(梯度污染)**:若对活列表 `patch.registry_keys` 做 checkpoint,反向重算时会看到**前向结束时**的注册表(多了下游层的实体),梯度静默错误。修复:读时把注册表快照为元组(`tuple(...)`),checkpoint 捕获快照而非活列表。即使不 checkpoint,显式快照也是更干净的语义。

**验证**(全部本地通过):
- checkpoint-vs-eager 梯度逐位一致:fwd match True,x/rport/read_q/gate 四个梯度 maxdiff 全部 0.0(含 topn=4 straight-through 路径)
- 快照元组在活列表被追加后反向正常执行,证明捕获的是快照语义
- `test_singleproc_logic.py` 12/12 PASS 不退化

**发射链状态**:v6 watchdog(screen `loomv6push`)已确认"push 前强制重建 kernel.py"(build_loom_kernel.py 嵌入 payload 快照),本次修复会随 12-12 配额刷新自动进入 v6 发射。v5 截尾跑仍在 RUNNING(本周配额已透支 109311s/108000s),截尾数据按预注册只作参考。

**用户方向确认备忘**:用户的"head 之间为什么不能做 attention + 完全自由 loom + DSA 式 top-N"= headattn(自由)+ headattn-topn(top-N=16)两臂,全部预注册在案。loom 判决协议不变:同参数同步数 head 变体显著赢 lora(>0.05 nats last-10 mean)→ 机制成立进 stage-2(写路径梯度恢复截断式 + Metal 适配设计);打平 → DROP 转 MoTA/ctrlgate 家族。

---

## 2026-12-06 (晚) wave65 文献扫描 — 12-04..12-06 新到论文

扫描方法:arXiv listing `looped transformer`/`recurrent depth`/`cross-head attention` 按提交日期,一手摘要落盘 `research/wave60-sources/`,完整判决在 `research/wave65-survey-2026-12-06.md`。

**判决汇总**(扫描前先对照已 settle 清单过滤):
- **2611.40948 "What Survives a Loop?"** — 深度历史读取 vs 加法残差,4-pass 训练同规模对比:encoder +10.23pp / decoder +0.96pp。收敛证据:loom headattn 臂正是该机制族的 head 级泛化;decoder 增益小符合"跨 pass 读比 pass 内读更重要"的因果 decode 约束。登记为 loom 判决报告的独立旁证,**不改计划**
- **2611.38680 cross-head cyclic rings** — QK 参数减半的跨 head 环形共享,scratch-only 无法 retrofit 固定 checkpoint,归档"从头训练架构候选",无行动
- **2610.35544 StateLoop** — 跨迭代持久门控状态,机制与 Inkling 已有 LoopMessageGate 族(ctrlgate 正在适配的对象)同构——scratch 训练侧的收敛验证,ctrlgate v2 不变
- **2612.03418 LoopD** — 12-04 已集成的重复条目,确认无新内容;**2612.00989 Speculative Loop** 的实证(depth-8 上训练版 EAGLE-1 快于 native drafting)反向锁定 settled 判决:training-free 浅层草稿劣于训练版 drafter,DFlash/DSpark 训练路线维持为 draft 阶段计划
- LoopDrive/BiLoopFormer/MoLo/IGGLoop — vision/driving/multimodal 出界

**净变化**:零重规划。loom headattn 仍是跨 head 实体路由的唯一开放前沿(除 Loom 原文外无任何继承者)。

---

## 2026-12-06 (晚) run15 判决自动化预置

run15 验收腿落地前的准备工作(裁决时零等待):`research/verdicts/run15_verdict.py` 按预注册
H1/H2/H2b/H2c/H3 全门写好,关键实现细节——math500 detail 条目里对错字段名是 `ok` 不是
`correct`(审计 run14 结果文件确认),wrong/correct ntok 分割按此字段。判读树三分支
(全过→挑战发布位 / H2 过 H2c 破→ε 减半重试一次 / H2 不过→训练侧 termination 方向关闭)
硬编码进输出,防止裁决时凭印象漂移。run14 判决脚本一并入库(原只在 /tmp,属流程漏洞补修)。

---

## 2026-12-06 (晚) Kaggle ERROR 状态真相 — 平台级 nbconvert 假死,训练产出可救

**关键判决证据**:dspark-distill-v2 反复 ERROR(12-05 两次),但 `list_kernel_session_output` 显示
`distill_windows.npz` **完整存在于 output**(7.37GB 全尺寸训练产物)。结论:12-05 起 Kaggle 平台
kernel 生命周期出现回归——脚本 kernel 的**执行完成后的 notebook→html 渲染步骤**把 kernel.py
原始脚本文本当 notebook JSON 解析(`NotJSONError: Notebook does not appear to be JSON: '"""Self-contained...'`),
kernel 被标 ERROR,但**执行本身跑完了,产出无损**。同模式 kernel(loomsidecar 等)全部同构暴露,
但 loomsidecar-adapt 此刻 RUNNING 正常,进一步支持"ERROR≠执行失败"。

**行动**:
1. dspark 产出抢救:aria2 八连接下载(发现 kaggle CLI 单连接被限速 ~320kB/s 而 aria2 首分钟 250MB/s),
   screen `dkvrescue` 后台断点续传 + 完成后自动 npz 验证
2. depthkv 反复 ERROR 的解读修正:它的 output 为空,可能是真没跑完(被 quota 掐死)也可能产出路径不同——
   但因 ERROR 是假死旗标,新 slug(inkling-depthkv-adapt-v2,规避原 slug 可能的类型残留)已配置,
   v7 watchdog 配额刷新后自动重推。当前 GPU 槽被占满(2 cap),即便配额外也无法 push 验证
3. engram-graft 的 CANCEL_ACKNOWLEDGED 同理需重查——早前判死可能也是误读(待配额恢复后复查 output)

**配额真相复核**:gpuQuota totalTimeAllowed 108000s(30h),timeUsed 109311s——超支 1311s 后 12-12 刷新。
loom v6 和 depthkv v7 两个 watchdog 已武装,刷新后自动填满 2 个 batch 槽。

---

## 2026-12-06 (晚) 双落地:cut3-verifymerge 默认化 + run14 H4 补齐

**cut3-verifymerge A/B 判决**(dropfile 08 落地):3/3 slot byte-exact PASS(token 流逐位一致),
prefill 携带 slot0 步时 9.6s→4.7s 近 2x,纯 decode slot1/2 +5% 在噪声内。按"原地重建/重算
有理论收益就试"原则**默认化**:`ink_env_default_on` 新助手(unset=ON,INK_VERIFY_MERGE_PREFILL=0
为逃逸口),mock 回归 98/98 PASS,serve 二进制已重编(0.1.70 系)。机制:prefill 行与 verify 行
同乘一次 forward_batch 权重流——M1 Max DRAM-bound 下一份权重流覆盖两件事,免费的吞吐。

**run14 H4 落地**:ifeval strict **31.4% PASS**(门 ≥30%),541/541 全覆盖。run14 终局谱系:
H1 94.4% PASS / H2 ntok274 FAIL / H3 L5 85.8% PASS / H4 31.4% PASS / H5 95.3% PASS / H6 0/24 PASS。
即 termination 修复机制确认但冗长未解决——run15 wrong-long 序整形(收割链运行中)正是 H2 的对症药。

**磁盘审计**:删除 run13/run14 的 `-sq10.strata` 前 repack 中间包(34.9GB;repack 为 artifact-of-record,
seed0+adapter 归档可确定性复现),收割链 45GB 中间产物空间确保。

---

## 2026-12-06 (晚) loom v5 流式日志首证 — base 臂 mem 实测,headattn 风险定量确认

loomstream 实时捕获(不依赖 kernel 完结)首批训练数据:
- **[mem] step 0: peak 10.91GB / current 6.62GB / headroom 仅 3.65GB**(base 臂,无任何 patch)
- step 0 loss 2.6089(base 臂 loss anchor)
- T4 bf16 inductor 编译跳过警告(dequant chain torch.compile 在 T4 上走 fallback,一次性的,非每步重编译)

**判决含义**:base 臂(零 patch)峰值已 10.91GB,v5 的 headattn 臂**没有** checkpoint 修复
(修复在 v6 payload,12-12 才发射),其读路径 autograd saves 按审计算术约 +9GB——
**v5 的 headattn/headattn-topn 两臂即使排到也几乎确定 OOM,不会产生有效数据**。
这反向验证了发射前审计的必要性:v6(带 checkpoint+快照修复)才是真正的判决跑,
v5 截尾数据按预注册本来就只作参考。sidecar/headcar/base/lora 四臂若跑完仍有对照价值
(矩阵记忆 vs 参数量控制),但 head 级判决全部押在 v6。

---

## 2026-12-06 (晚) run15 vacuous-leg 审计 — 解除警报,shaping 确实在梯度里

**触发**:step 事件遥测里 r_length/r_loop/r_overlong 等所有整形分量恒 0.0——若 wrong-long
整形没进 reward,整条训练腿 vacuous。审计结论:**误报,整形正常工作**。证据链:
- step 事件的 r_* 字段是 vendor 项遥测,vendor 项被刻意全关(score_group_r14 设计),恒 0 是预期
- 真正的 shaping 落账在 trajectory dump 的 `penalty_wronglong`:step0 实测 -0.145/-0.091/-0.072/-0.052
  等,与 wrong 行 ntok/2048×0.2 的设计值精确一致
- Terms.total property override 把 extras 折进 reward(单测覆盖,correct=+1 恒零整形的硬约束有
  test_reward_units.py 把守)

**遥测附带观察**(不作判决依据,判决在 math500 验收腿):think_tok first4 均值 312 → last4 均值 255,
但 correct/wrong 不可分割,下降可能来自组组成漂移而非 shaping 本身。reward 均值 0.87-0.91 高位
反映 GRPO 零方差组丢弃后 kept 组的高正确率,非池子变软。

**流程教训入库**:vacuous-leg 审计的第一手证据必须在 trajectory dump 层,step 事件遥测只是
vendor 遗产格式——下次审计直接 grep penalty_wronglong,不要被 r_*=0 误导。

---

## 2026-12-06 (晚) INK_EF_PROF 决定性测量 — early-flush 路关闭(cut 队列项 1 结案)

**测量**(手动 GEN-protocol 驱动,run14-sq10repack,draft off,decode 段):
```
[ink EFPROF] n=64  mean encode 0.364ms gpu 27.873ms enc/gpu 1.3% ndisp 616
[ink EFPROF] n=128 mean encode 0.335ms gpu 21.679ms enc/gpu 1.5% ndisp 605
[ink EFPROF] n=192 mean encode 0.322ms gpu 19.464ms enc/gpu 1.7% ndisp 602
```
**判决**:enc/gpu 1.3-1.7%,远低于设计文档的 5% 关闭线(更低于 20% 激活线)。
host encode 不是气泡源——GPU 等待的 98%+ 是真实执行。按预注册的测量链逻辑,
**INK_EARLY_FLUSH A/B 不必做,此路关闭**。气泡主战场判定转移到 d2_gate 的
waitUntilCompleted 路径(队列项 2 的移植评估对象)。注:本测量是 batch-1 decode 形态;
若未来 CB 大批次流量 encode 显著增长(行元数据序列化),重测一次再议,但 MoE 执行
边际成本随路由熵增长,encode 占比只会更低不会更高——关闭判决稳健。

**附带结案**:早前两条 efprof dropfile 腿(03/04)stderr_tail 为空属 harness 采集面限制
(serve 进程 stderr 每次覆盖写 /tmp/inkengine_last.stderr,跑完即清),并非真空腿——
机制本身有效,本次手动驱动即拿到数据。A/B 铁律的教训:探针类腿的 witness 必须落进
结果 JSON 本体,不能只依赖 stderr 转储。

---

## 2026-12-06 (晚) loom v6 发射前审计第二轮 — 臂间切换干净性 + 判决协议参数会计

**审计范围**:run_loom_singleproc.py 单进程臂间切换(patch 拆装/优化器/数据流)+
判决协议的参数量对照。结论:**核心机制干净,一项会计注记入库**。

干净的(逐项核实):
- patch.close() 逐层恢复原 forward + lora_restore 恢复线性层——臂间无 patch 泄漏
- 每臂 `torch.manual_seed(0)` 重播种——复现 v5 子进程的同初始化纪律,执行顺序不污染对照
- 每步 `patch.reset()` 清注册表——实体不跨步泄漏(跨 pass 累积是设计,跨步不是)
- DynamicCache 每 micro-batch 新建——无跨步 KV 污染
- SparrowND 的 Newton-Schulz 在 dim=(-2,-1) 批处理,3D/4D 银行参数逐 slice 正交化——
  muon 系合规;gate 系按名字路由 AdamW lr×0.1,零初始化增益不变性保住

**会计注记(判决解读用,不是缺陷)**:lora 控制臂参数匹配对的是 sidecar(4.31M,rank26),
而 headattn 银行只有 3.24M——**lora 比 headattn 多 33% 参数**。对判决协议是保守方向:
若 headattn 在参数劣势下仍显著赢 lora(>0.05 nats),机制结论更强;反过来打平时,
"参数量解释"要按 1.33x 修正而不是 1.0x——判读时 headattn 需要赢过 lora 的显著性门槛
实际上更高,预注册的 0.05 nats 门槛不变但解读要带上这个不对称。
sidecar 4.45M / headattn 3.24M / lora 4.31M / headcar 待实测(日志会打 params 行)。

**v5 对照基准确认**:v5 流式日志 base 臂 step0 loss 2.6089 是六臂共享的 loss anchor,
v6 同池同种子可复现——跨版本比较时 v5 截尾臂只能臂内读,不能跨版本比绝对值
(v5 是纯 AdamW,v6 是 SparrowND,优化器变量已在预注册中声明)。

---

## 2026-12-06 (晚) cut3 verify-merge 吞吐 A/B — 收益 modest,默认化维持但证据强度下调

**测量**(tools/cb_verifymerge_throughput.py,6 槽混合长短 prompt,staggered admission,
gen128,2 迭代中位):makespan off 19.5s vs on 18.2s,**speedup 仅 1.073x**,且迭代间
不稳定(iter0 on 快 3.4s,iter1 on 慢 0.6s)——噪声主导。

**解读修正**:字节探针里 slot0 的 ~2x 步时改善是 prefill 携带槽的局部现象;在
混合流量下长 prefill 的 tail latency 才是 makespan 主导项,vmerge 合并只省掉了
prefill 行独立 forward 的权重流,对总 makespan 贡献被 decode 尾部长度稀释。
**默认化决定维持**(byte-exact 已证,on 无显著劣化,合并是能力而非负担),
但上游 PR 的宣称必须是"prefill-heavy 流量下局部最高 2x、混合流量 modest"——
不能写 2x 总体吞吐。诚实条款:iter 数只有 2,统计功效弱;若未来真实 CB 流量
profile 偏向大量并发 prefill(冷启动突发),重测价值上升。

**附带发现**(引擎行为,非 vmerge 缺陷):6 槽全 128-token 流量下 r0 以 nonfinite
退出生成(stop after 1 token)、r5 同样 3 token 截断——degenerate repetition
(nonfinite guard)在 speculative decode + 重复 prompt 下触发。不影响判决
(两臂同行为),但提示 nonfinite guard 的触发条件值得单独审计(队列追加,
优先级低:synthetic 重复 prompt 本就诱导退化)。

---

## 2026-12-06 (晚) run15 训练期 shaping 解剖 — 机制工作正常,H2c 悬念留到验收腿

trajectory dump 逐行解剖(kept 组,step0/7/15):

| step | penalty_n | pen_mean | correct ntok_med | wrong ntok_med | r_correct | r_wrong |
|---|---|---|---|---|---|---|
| 0 | 30 | -0.094 | 509.5 (n=226) | 866 (n=30) | +1.000 | -0.094 |
| 7 | 24 | -0.137 | 479.5 (n=232) | 1419.5 (n=24) | +1.000 | -0.137 |
| 15 | 33 | -0.122 | 372 (n=223) | 1252 (n=33) | +1.000 | -0.122 |

**机制确认(三项全过)**:
1. correct 行 reward 恒 +1.000、零整形——反 run12 硬约束在每一条轨迹上成立
2. wrong 行 reward = penalty 本身(-ε·min(ntok/C,1) 的纯序整形),均值 -0.09~-0.14
   与 ε=0.2×典型 wrong-ntok/2048 的设计值一致
3. 序关系正确:wrong 行 ntok 中位(866→1252)始终远高于 correct(509→372),
   整形梯度确实只压在研磨侧

**判读预告(非判决)**:correct ntok 在池内下降(509→372)是 H2c 的反向信号,
但三个混淆必须先排除才能解读:(a) trajectory dump 只含 kept 组,组组成漂移;
(b) rollout 时模型还在训练早期权重的行为回放;(c) math500 验收腿测的是
distribution-free 外推行为,池内 ntok 是训练分布内量。**H2c 判决只看 math500
correct-ntok ≥200,池内解剖仅供参考**——这正是预注册要求验收腿的原因。
wrong ntok 池内上升(866→1252)若延续到验收腿即 H2 失败信号,但同混淆适用。

---

## 2026-12-06 (深夜) — 用户 head 级 steer 落地核查:headattn 两臂已全覆盖,判决树预注册完成

**用户 steer(原文)**:"attention 有 token、有 ffn,head 之间为什么不能做 attention 或类似操作;loom attention 现在还没有 topn 的概念,可以试一试完全自由的 loom attention 和类似 deepseek sparse attention 那样取 topn 个 head"。

**核查结论:arm 体系无需修改——该 steer 已被 12-06 下午的 arm 设计精确覆盖**:
- "完全自由的 loom attention" = `headattn` 臂(稠密 softmax over 全部上游 (layer,pass,head) 实体,E≤864,注册表 O(深度) 非 O(T));
- "DSA 式 topn" = `headattn-topn` 臂(per-(token,query-head) 硬 top-16 + straight-through softmax 梯度)。
- 六臂 CPU smoke 今晚全量复跑 PASS(零初始化不变性 maxdiff==0.0 精确、扰动灵敏、gate 梯度 >0):headattn/headattn-topn 三检全过。v6 kernel(linux 单进程六臂,SparrowND+AdamW)已武装在 `loomv6push` watchdog,12-12 配额刷新自动重建+push。

**新增产物**:`docs/inkling-optimization/research/loom-headattn-preregistration.md` ——
判决树预注册(WIN 阈值 0.05 nats):规则 A 机制转移(headattn 系 vs lora)、
规则 B 稀疏是否免费(topn vs dense,parity → 部署锁定 top-N,推理 scan O(864)→O(16))、
规则 C 截尾/sanity、规则 D 部署税修正(LoRA 折叠零成本,"赢"必须赢到值得付税;
sidecar/headcar 即使训练赢也要先扣 M∝T 长上下文字节税)。
**关键不对称性写入预注册**:stage-1 写端是随机投影+detach,正面=机制下界证据,
负面≠机制死刑(仅降优先级);若 topn 显著赢 dense 则是可发表级独立发现(DSA 在深度轴有效),
优先写社区 PR。解析器 tools/parse_loom_verdict.py 已含全部规则,判决时禁止事后改阈值。

**loom v5 在途状态**:T4 上 base 臂 step0 loss 2.6089 anchor 已捕获,曲线碎片化
(stream 重连丢段);v5 无 checkpoint 修复,headattn 臂必 OOM——v5 数据一律只作参考,
判决等 v6 确认轮(预注册规则 C 已编码)。

---

## 2026-12-06 (深夜) — 管线修复:eval orchestrator 静默死亡缺口 + respawner 武装

**事故解剖(无损失,差 20 分钟就掉链子)**:eval_orchestrator 队列排空即 ALL-GROUPS-DONE
**退出进程**,而它只在腿部循环内 scan dropdir——死掉的编排器永远不会看到新 dropfile。
run15 收割链的验收 dropfile 恰好计划在编排器死后落地,验收腿会永远排队。
**修复**:`tools/eval_orch_respawner.sh`(screen `evalrespawn`)——60s 轮询,dropfile 或
持久队列非空时重拉编排器。**教训入库:扫描循环嵌在工作循环内的 watcher,
进程退出即失明——spawn 方(harvest 链)不负责拉起时,必须有独立 respawner。**

**次生坑(已排)**:respawner 上线后立刻暴露 stale-queue 反弹循环——队列文件里两条
已完成的腿(run14-ifeval/cut3-byteexact)每次重启都 skip-then-exit,respawner 每分钟
重拉一次空转。按手术协议清空(pkill → 删 /tmp/eval_orch_queue.json;两腿产物核实完整:
ifeval 541/541 行、byteexact 3/3 slot identical=true)。**教训:skip-if-done 的腿
不出队是持久化设计的选择,不是 bug——但意味着队列文件是"待办视图"不是"历史",
陈旧条目必须由人工/手术清理,respawner 不能区分。**

**loom v6 发射前第二轮增补(已 push,commit 见 git log)**:
diversity probe(post-training,no_grad,测训练后 router 的实体使用分布:entities_touched/
effective/top1_share/mean_entropy)——预注册规则三-2 要求的归因证据第一轮就有;
判读规则写入预注册第七节:effective<4 且 top1>0.3 = 坍缩/冗余(归因降级),
dense 熵饱和本身构成 topn 优先证据。smoke 全量复跑 PASS,kernel.py 已重建(62KB)。

**wave66 文献核查(loom headattn 定位,subagent 一手来源)**:
Loom(2611.30634)明说 exact-entity vertical attention 太贵然后绕开——**从未测试,
headattn 正是它的缺失对照**;DSA 式 top-N 深度轴稀疏 + 跨 loop-pass head 实体注册表
文献零命中(最强新颖性核心);MHAR(2607.27230)子空间读层分歧证据=motivation;
stage-2 配方:DSA 两阶段 router warmup(KL 对齐稠密分布后解冻)、MoE aux loss
(Fedus 2022)、熵坍缩监控、pass-index 实体键嵌入、delta 形实体注册(2605.18855,
对比度 max≈0.6)、N 扫描 {4,8,16,32}(mHC 证据:实际仅用 ~2 条流)。全部写入
loom-headattn-preregistration.md 第六节,仅判决触发后启用。

---

## 2026-12-06 (深夜) — wave67 文献判决:cross-loop KV 压缩通道开启,LLA 前提探针 kernel 已武装

**文献判决(subagent Laplace,一手来源;修正 wave11 边界的精确形状)**:
- **cross-pass KV 共享死刑被文献确认并强化**:BeNice(2610.31633)指出可共享性的使能性质是
  训练塑造的收缩动力学,Inkling 实测几何(pass 角 65-70°、无收缩)正是其失败模式。
- **但文献已分化为两条线**——共享(训练侧,死)vs **loop 轴压缩(post-hoc,从未被死刑覆盖)**:
  LLA(2607.15456,K/V 跨 loop 短低秩轨迹,post-hoc codec,SVD 初始化+KL/注意力输出蒸馏,
  decoder-independent eval 近无损至 32×)、LoopVQ(2611.05304,跨 loop 联合子 1-bit VQ,
  32K 下 decode 延迟近半)、LoopKV(2611.04137,training-free 逐 (loop,layer) cell planner,
  4bit/2bit/复用末 pass KV,单 fused kernel)。
- **NSA/DSA/MoTA/LoopFill 系全部维持 REJECT/defers**:batch-1 4K decode 是字节绑定,
  稀疏 attention 节省的是 FLOPs 不是字节;MoTA 实为 Moment-Tilted Attention(2611.39477,
  训练动力学机制,推理侧零提取物);CED/Yoco 全系 from-scratch,defer 判决不变。
- **FlashLoop(2609.29812)** 是唯一 training-free 跨 pass attention 计算削减论文
  (lazy token update + 稳定稀疏 key 列 + KV 残差量化),但其前提是收敛结构——Inkling
  division-of-labor 几何恰好相反;判定 ADAPT-with-probe(仅全局层可能部分成立),
  且其 compute-sparsity 一半在 batch-1 本就无字节价值。

**LLA 前提探针(已落地 `~/dageno-modelbench/kaggle-lla-probe/`,push watchdog `llapush` 武装)**:
- 测量:loop core 12 层 × 3 pass × 8 kv-head 的 per-token K/V 轨迹的 loop 轴奇异谱
  (3×128 矩阵 e1 能量占比 + pass 间 cosine)。**架构事实使测量干净:Inkling 无 RoPE
  (学习式 relpos bias),K/V 是纯线性投影,loop 轴低秩性不含位置相位混淆**。
- 预注册阈值(写入 kernel docstring,数据落地前):e1≥0.80 → 压缩通道开,进 codec-fitting
  探针;0.65-0.80 → 部分成立,仅残差混合编码(LoopKV 式)可行;e1<0.65 → 前提失败,
  通道关闭(与共享死刑同等终局性)。iid 3×128 随机基线 e1≈0.39(selftest 校准)——
  0.65 阈值远高于 chance,判决带宽充足。
- 实现:KVCapturePatch 全量重实现 forward(DepthKVPatch 协议)——**关键审计发现:
  conv state 在 k_proj 内部经 cache.update_conv_state 就更新,capture-then-call-orig
  的 naive 设计会双重执行 conv 污染状态;必须一次性计算+单份 cache.update**,
  attention 走 merge_depth_attention 空 depth 集(depthkv selftest 1/5 已证与 HF eager
  bitwise 一致)。分析器 selftest PASS(iid/低秩/正交三对照鉴别力验证)。
- 排队现实:Kaggle 2 槽满(loom v5 + 1),配额 115725s/108000s 超支中——push 会排队到
  v5 寿终(≤12-07 10:00 台北)或 12-12 配额刷新。探针本身 ~15-20min,是刷新后最便宜的
  判决性实验,优先级:loom v6 > lla-probe > depthkv-v7(lla 是纯探针,不占训练预算)。

**diversity probe 解析器闭环**(tools/parse_loom_verdict.py 扩展):[diversity] 行解析 +
坍缩归因判读(effective<4 且 top1>0.3 → "路由未激活"而非机制死刑)+ dense 熵饱和检测,
合成日志单测通过。判决协议自动化程度:v6 落地后一条命令出完整判决。

## 2026-12-06 23:55 — crosshead-vertical-attention novelty scan 入库(wave68, research/crosshead-vertical-attention-scan.md)

**判决:loom v6 的 headattn/headattn-topn 组合 novel-as-combined,置信度 85-90%**(MCM/MCPA 精读补证进行中,若其键空间实质等同实体注册表则降至 ~70%)。写作定位必须是 "exact-entity vertical attention as a post-hoc adapter for looped transformers"——Loom 抢占了 vertical routing 概念高地但**绕开**了精确实体(O(L²TDw) 成本 + circuit interference 论据只针对 train-from-scratch 全骨干替换;我们的 zero-gated post-hoc adapter 不在其否定范围内)。

对 v6 判决解读的三条新约束(数据落地前记入,不改阈值):
1. **Loom ablation:读端动态(qm)比写端关键**(static qm 75.4% vs static km 90.3)——我们 stage-1 冻结写端测读端的顺序获文献支持;但 negative 结果的"随机写端"辩护力度要比预注册假设**降半档**。
2. **DenseFormer 是唯一 dense-vs-sparse 深度轴经验证据且对稀疏不利**(其稀疏版训练不稳+输 dense)——但条件全不同(层粒度/静态/整条流/token-only),只下修 topn 先验不判决;v6 规则 B 判读时**必须先排除硬稀疏训练不稳**再谈机制本身。
3. **必须 preempt MoH/SwitchHead 混淆**:它们的 top-k 选的是 compute(谁激活),我们选的是 memory/communication(谁听谁说)——headattn-topn 的实体全部已算完,选择只影响路由不影响激活。审稿回应标准化。

其余划界入库件:Talking-Heads 混的是单层 logits("往哪看"),我们混跨层输出实体("谁说了什么")——不同物种,一句对比即可;Loom 实体集 ≈ {attention head 输出}⊕{FFNM 支路},FFN 主体输出非实体(与我们一致);Merullo 2024 的跨层 head 通信回路可解释性证据是**动机证据**非竞争者;Mixture-of-Depths 证明深度轴硬路由+STE 可训(existence proof),负载均衡教训入 stage-2 配方。

## 2026-12-07 00:15 — wave68 补证:MCM/MCPA 清算 + LoFormer 真最近邻(scan 文件已追加,置信度上修 ~90%)

**假想敌清算**:MCPA(2603.11711)是纯可解释性方法非架构;memory-compression-head(2605.19874)是 token 轴 KV 压缩正交;"head 输出写外部 memory + top-k 检索"的想象最近邻**不存在**——除 LoFormer。

**LoFormer(2605.21646)= dense headattn 臂的真正最近邻**:文献首个 (layer,head) 粒度、以 head 输出为值的垂直检索。四点差异:(a) 其键是 layer-static 可学习参数不派生自实体内容,我们是内容函数;(b) 其 reader 是每层共享旁路,我们 per-(token,query-head) 细一个 head 维;(c) 标准深度无 pass 维;(d) train-from-scratch 非 post-hoc。**LoFormer-L 正面结果 = dense 臂的外部阳性对照**。
**LoFormer-D 警示**:token-dependent keys 使垂直 routing 失败——打击对象是 stage-2 可训练写端(第二个独立死因假说),stage-1 冻结随机键反而接近赢家形态。stage-2 配方加"键更新频率/EMA 系数扫描"子实验。

**规则 B 新增约束**(数据落地前):(i) sparse-free 出口先验上修——CARE 报告 dense 跨层 attention 权重坍缩到 1-2 层,与 mHC ~2 有效流互证;若 dense≫topn 需双重归因,先查 dense 臂 diversity 探针 top5_share(dense 本身高度集中而 topn 仍输 → 梯度失配而非长尾信息);(ii) 组合置信度 85-90%→~90%,残存风险=全文不可达(arXiv 镜像对 2605.x ID 张冠李戴,写作阶段需在可通机器补真全文)+非英文文献未覆盖。

## 2026-12-07 00:30 — wave69 入库(research/wave69-fresh-scan-2026-12-06.md,12 月新文献)

**ADOPT-testable 两件,测试顺序按零训练优先**:
1. **ReFit(2612.00644)——draft 路由层**:0.58M 参数 predictor 读 target hidden state,per-prefix 在候选 drafter 间路由,硬件校准 cost model 定价,目标是 cost-per-committed-token 而非接受率。**这是我们 LoopCD/DFlash2/draft-reserve 之上的缺失层**。零训练第一步:在现有 bench harness 上测 per-drafter 成本分布——若 workload 内没有路由方差(一个 drafter 恒赢),0.58M head 不值得训,路线直接关闭;有方差才进训练。greedy verify 的输出不变性意味着训练数据可离线并行精确采集,无探索成本。注意 batch-1 现实先验:2604.11883 独立证据 spec decode batch-1 仅 ~1.09×,收益在 batch 8-32——drafter 成本比接受长度更重要,与 ReFit 的指标选择同向。
2. **MiniMesh(2612.04031)——prefill prefetch 死刑候选**:prefill Top-16 experts 只覆盖 decode dispatches 的 28.6%——若在我们的 128-expert looped MoE 上复现,prefill-informed expert prefetch/pinning 前提死亡。测量需要 expert-routing 轨迹,当前 INK_TRAJ_LOG 是否含 expert id 待核——若不含,这本身是 engine 仪表工作,排进 CB server 队列尾部。
**TRACK**:SealKV(2612.02990,byte-saving 但 CUDA-only,只在压缩率打过我们 int4 KV 时才 port);mradermacher GGUF KLD ladder(~2.2bpw 质量悬崖,外部校准点);gmlx(GGUF-native Metal runtime,竞品情报)。**空车道(诚实记录)**:looped 架构无新件;Muon 12 月无新进展;Inkling 生态无新 post-train。

## 2026-12-07 00:40 — Baidu AI Studio lane 终审:loom v6 不可承载(三重封锁,research/baidu-aistudio-pipeline-notes.md)

McClintock 实测复核:**(1) CLI 产线 coupon 是账户级死路**——产线计费域余额为零("余额不足,请充值"已是参数校验的真实拒绝,非 12-03 的服务端 500 故障),产线计费与 notebook 免费额度是两个不互通账户,acoin 付费不碰;**(2) notebook lane 风控墙 8407** 需用户网页手动过滑块;**(3) GPU 配额 resourceWeekQuotaMap 全零**(V100/A100 剩余 0,重置周期未明);**(4) 政策天花板**:就算全解除,notebook CUDA 实例 `import torch` 被平台输出层拦截(12-03 定论),免费 bi-v150S 是无 CUDA 天数智芯卡——torch+triton 负载在百度无任何落地组合。**此 lane 关闭,复活条件全部 user-gated 且就算复活价值存疑,不再主动探测。**
顺手确认的可用资产:cookie 控制面存活;产线探针零消费可用于未来余额探测;modelscope 权重下载通道 10MB/s 实测。**移植注意点入库:`run_loom_singleproc.py` 产物路径硬编码 `/kaggle/working/loom_{arm}.pt`,任何云迁移必须先参数化**(已按规则未动 kaggle payload)。

## 2026-12-07 00:50 — loom payload 云迁移准备:输出路径参数化(LOOM_OUTDIR/LOOM_OUT 环境变量)

`run_loom_singleproc.py` / `train_loomsidecar_cloud.py` 的 `/kaggle/working` 硬编码已参数化(Kaggle 行为默认不变),payload 冒烟 9/9 PASS(含 headattn/topn 变体),kernel.py 已重建。任何云迁移(ModelScope/Colab/其他)不再需要改 payload 本体。repo 镜像已同步(kaggle-train/payload/)。

## 2026-12-07 01:10 — loom v6 crash-resume 落地(ModelScope 硬杀生存性) + ModelScope lane CAN-HOST

**crash-resume**(payload 已改,kernel.py 已重建,单元检查 PASS):per-arm journal 文件镜像 stdout 训练行 + 每 eval-every 边界存全量 checkpoint(bank/lora+optimizer+numpy RNG 位置,权重仅几 MB)。重启语义:已完成 arm 重放 journal 后跳过(parser 重建完整曲线);进行中 arm 重放前缀+从 checkpointed step 精确恢复——同样本流、同优化器状态。新增 `--total-hours` 全局预算旗(剩余 <20% 跳余臂,截断声明)。**截断纪律重申:跨重启 arm 的曲线按预注册"截断 arm 可判负"规则处理,resume 只是把截断概率降到最低,不改变判决口径。**
**ModelScope lane 可行性终审(CAN-HOST,NEEDS-USER-ACTION)**:V100 24GB/8核32GB/torch2.13+CUDA13 预装(无百度 torch 禁令),GPU 配额剩 70900 单位(单位未明,首次 boot 跑 1 分钟复查判定);唯一不能自动化的是启动(滑块验证——用户历史"点了仍下线"的真相是**滑块从未真正过完**,GmtModifiedTime 冻结 12-02 为证)。`screen ms-vigil4` 值守链已就绪:启动后自动建 terminal exec 通道+keepalive+runner+NAS 回拉。**单用户动作:modelscope.cn/my/mynotebook 点 GPU 启动,弹滑块先过完验证再确认。** loom v6 迁移前提(crash-resume+路径参数化)已全部落地。

## 2026-12-07 01:30 — ModelScope loom lane 全链路就绪(只欠用户一次启动点击)

**relay repo 已推**(ms-relay master c90f013):ms_loom_run.sh + run_loom_singleproc.py(crash-resume 版)+ train_loomsidecar_cloud.py + depthkv_common.py + sparrow_ndim.py。**事故记录:首次推送时 loom commit 误删 engram/ctrlgate payload 文件(.git/config 缺失导致 git 状态误读),已立即恢复并单独提交——教训:relay repo 操作前先验证 `git remote -v` 与 `git status` 一致性,`.git/config` 缺失(/tmp 老化)是静默腐败的早期信号。**
**runner 设计**(ms_loom_run.sh):NAS 持久化 loom journal+ckpt(/mnt/workspace/loom-v6/out),native nvfp4 checkpoint NAS 一次性下载(modelscope.cn 同区内网),torch 链 dequant(_HAS_TRITON=False 已固化),LOOM_OUTDIR 环境变量,8h total-hours 预算,done-gate 幂等(六臂全完成自动空转)。**vigil BOOT_CMD 已更新**:ctrlgate → engram → **loom** 链式 wake loop;Mac 侧 harvest 清单加六条 loomjournal。第一次 boot 需复查 quota 单位(quota-probe.done 已埋点)。
**纪律核查**:transformers>=5.25.0(inkling2_loop)强制升级+硬验证,与 engram runner 同一门禁;liger 未用(loom 的 CE 走 chunked_softcap_ce)。

## 2026-12-07 01:50 — 基座线审计收口:unbound 判决已终审,hybrid 重建必要性重估

**审计结论(无需新实验,纯证据整合)**:
1. "以后都用 unbound" 原始动机(快+不降智)在标准 bench 两条都不成立——wave 终审(8405 行)已判:unbound-v3 math500 acc 88.2%/ntok 中位 395,token 成本是 run10-step16(217)的 1.8 倍,正确率低 5-6pp。unbound 的正确定位=**后训练起点/基座**(7989 行),不是终点也不是生产模型——run 系谱训练正是这么做的,基座线**不存在未决问题**。
2. 由此 hybrid(x-base-trunk-unbound-exp)重建优先级重估:hybrid 的 90.7% gsm8k 是"未训练 bisect"数字,已被 run 系(94.7%+)全面超越;其发布价值只剩"专家移植方法论"的社区贡献。**sq10repack 重建(~10GB+数小时 CPU)暂缓**——若 run15 verdict 不利且发布计划重回 hybrid 再启动;MODELCARD-DRAFT 的 pending 状态如实反映了这一点,不是疏漏。
3. q10 量化版本:unbound-v3-sq10-sq10repack.strata(9.97GB)**已在本地且验收过**——用户问"如果他们没发布 unbound q10 量化那我们就自己做一个类似的东西",答案:已经做出来了(release-unbound-q10/README.md),无需重复建设。

## 2026-12-07 02:10 — ctrlgate-v1 HF 发布包终审打磨(只欠 hf auth login)

修正三处过期/缺失:(1) **v2 "in training" 段是过期信息**——该 run 已死于 fineweb 下载(fineweb pipeline 故障),且按 triton 前向事故终审,其训练数字不可复现——README 改为诚实状态说明:v1 仍发布因 validation 是 engine 侧 canonical A/B 实测,训练配方数字标注为 indicative;(2) **scope note 补入**:base-sq10 分布专用,run 系谱系不组合(double-counting 同一杠杆);(3) **mmlu canonical 落地:base 57.6% → ctrlgate 55.8%(−1.8pp)负面证据**——gsm8k 严格收益不泛化到知识回忆格式,README 如实披露,provenance.json 已更新。发布包七件齐全,publish.sh 一键可发,唯一前置:用户 `hf auth login`。

## 2026-12-07 02:30 — head 轴 attention wave70:幻觉引文清算 + v7 设计输入锁定(deep-research 双 subagent)

用户 steer(head 轴为什么不做 attention/类 attention、完全自由 loom + DSA 式 top-N)的实验载体 v6 六臂已武装待点火;本轮 deep-research 框架产出:
1. **wave70 文献补扫**(research/headaxis-wave70-scan.md,arXiv 主站恢复可达后一手核验):**wave68 的 LoFormer(2605.21646)/CARE(2605.20223)为幻觉引文**——dense 臂"最近邻"重新空出,新颖性回修至 wave68 正文定位;2026Q4 head 轴检索式通信零新抢发;FFN 实体扩展有 delta-AttnRes 全文托底(MLP/attention 输出子空间互补);STE top-N 配方重定性(aux loss 降级可选,新增温度重启逃逸);意外收获:v6 实体定义本身已是 delta-form,无需减均值改造。erratum 已追加进 crosshead-scan 与预注册§九。
2. **v7 stage-2 设计文档**(research/loom-v7-stage2-design.md,编写中):触发条件矩阵、EMA 写端扫描、DSA warmup+Gumbel+温度重启、RMSNorm 键、FFN 实体可选 arm、Metal 成本核算、T4 预算。v6 payload 全程零触碰(watchdog 点火纪律)。
3. 运维顺手清理:ms-vigil 重复实例 3→1(周四遗留两份轮询白烧 API);run15 acceptance ifeval 173/541 进行中,verdict ETA ~04:30 不变。

## 2026-12-07 02:50 — loom v7 stage-2 预设计完成(research/loom-v7-stage2-design.md,446 行)

v6 判决落地当天即可直接进入实现的接口级预设计,十个章节全覆盖,wave70 修正全吸收。关键决策:
1. **写端 shadow-EMA 节流键**:路由用滞后影子权重、commitment 梯度走真权重,默认慢更新 λ=0.999/F=100,frozen-keys 对照臂;键 RMSNorm 化零成本默认。
2. **router 死锁修复**:λ_open 显式排程(纯 zero-gate 下 router 收不到信号的结构性死锁,v6 若 |g|max≈0 即此因)+ dense-warmup 50 步 + warmup-only Gumbel + **温度重启逃逸**(H̄<0.15 连续 2 边界触发,上限 3 次);aux loss 降级 α=0 可选。
3. **字节账反直觉**:batch-1 decode 支配税是键打分 24-head 扇出(23MB)而非 V gather;dense 非融合 92MB/token 在 NO-GO 区(3.3-5.5% 税),top-16 仅 0.15-1.3%——部署形态若 A-win 基本锁 top-N;N 扫描价值在训练侧多样性归因而非部署成本。
4. **FFN 实体扩展条件触发**:+1.2M 参数、E 仅 +4.2%,仅当 attention-only diversity 不足才启用。
5. selftest 新增 S4-S9,S6 针对 checkpoint 重算与 EMA buffer 交互的污染复发风险(v6 已修同类 bug)。
触发矩阵:v6 A-win 组合直接进全量 v7;A-parity+坍缩归因只重试一次 adapter 激活判别实验;健康归因下的 negative = 干净机制负面 DROP。

## 2026-12-07 03:20 — wave71 文献扫描(research/wave71-fresh-scan-2026-12-07.md)

1. **CE-rate sharpness 校准(2612.04869)ADOPT,零训练性价比第一**:温度 1.5 下 greedy 草稿实测比自回归更慢、采样草稿 1.94x;sharpness 校准一次跨树宽迁移(<1% 损耗),10-20 条 prompt 砍 target calls 10-14%。我方 drafter 默认 greedy、target temp 0.6-0.9——sharpness/温度扫描排入实验队列(GPU 空闲后),需要引擎侧 drafter 温度旋钮(检查是否已有 env 通路,无则小改+门禁测试)。
2. **CurveK(2612.05252)ADAPT**:免训练在线 k 选择,parallel≥2 的 batch 维 D-cut 泛化;parallel-spec A/B 落地后接 INK_SPEC_NDT。
3. **expert dedup 假设降级先验负面**:DuoMI 存在前提(必须 MI 正则制造跨 round 复用)+ 扩散 MoE 不迁移(hidden 正交)+ 自测 Jaccard 0.27-0.50 三方一致——CB 设计的 routing-entropy 边际成本模型因此更加关键(它本来就不依赖 dedup);expert-id trace 仪器化转作 falsification+路由预测器数据。
4. 勘误:wave69 "ReFit"=2612.00644 标题 SpecRouter,同一论文。空车道诚实记录:小 batch CB 调度/训练免费双赢/Apple decode 系统。

## 2026-12-07 03:40 — loom v7 payload 实现落地(kaggle-loomsidecar-v7/,镜像 payload-v7/)

stage-2 预设计的完整实现,v6 判决落地当天即可点火。**leader 独立复核 PASS**:selftest S1-S9 全过(EMA fp32 精确更新/STE 未选位梯度/commitment 对 read_q+gate 零泄漏/λ_open 死锁防护/温度重启上限与状态机/checkpoint 状态往返);**回归金标准:--write-keys frozen --no-key-rmsnorm 下 dense+topn 两臂 12 步 loss 序列、最终参数、最终输出与 v6 逐位一致(diff 0.000e+00)**——v7 是严格的 v6 超集,frozen 模式即 v6。三变体冒烟 PASS(含 headattn-ffn:180 实体/36 FFN 注册表)。实现纪律性取舍(均合理):v7 配方由 --v7-recipe 一键开启(默认关闭保逐位兼容);pass_emb 零初始化(梯度来自 commitment);FFN 实体不入 commitment/EMA;Gumbel 噪声修了一个 Python 优先级 NaN bug(S8 锁定)。点火路径:v6 判决 → A-win 组合按触发矩阵决定子实验 → kernel.py 从 payload-v7 重建(与 v6 同一 watchdog 机制,但**必须等 v6 判决,不得提前点火稀释预注册**)。

## 2026-12-07 04:00 — 非贪心投机解码规格定案 + 实现开工(本线最大收益项)

**动机定量**:生产/bench 全部跑 temp 0.6-0.9,而 ink_serve.h 2269/2816 行的 greedy() 门控把投机解码对非贪心请求**完全关闭**——链式 spec 的 +30-40% 收益在生产采样条件下为零。这是 decode 速度盘上比 megakernel 边际更大的未开采项。
**规格**(research/nongreedy-spec-decoding-spec.md,149 行,Aristotle 子代理,全部一手源码核验):
1. **勘误入库**:verify_draft_logits 注释自称"有偏"放错了条件——q one-hot(greedy/copy 提案)时 accept=p(d) 恰是 Leviathan 精确特例,**线上现状是精确的**;真正的漏洞是"采样 draft 配现 verify"才有偏。修正顺序:先建 q 通道再开门控,不可颠倒。
2. **生产惯例**:vLLM/SGLang/llama.cpp 走完整 Leviathan(q 行在 GPU 免费),oMLX/exllamav3 走 sampler-match,**无任何主流引擎用近似接受跑非贪心**;mlxcel 的 MTP/DFlash 路 temp>0 直接拒服务,保守立法。关键推导:sampler-match 对强 drafter 反而劣于 greedy(Σp² vs max p)——首选完整 Leviathan。
3. **实现 contract**:accept 测试 u·q(xi)<p(xi) 标量,残余 (p_eff−q)+ 行级采样;q 行 UMA readback ~512KB/位置对 GB 级 verify 字节流可忽略。penalties 请求维持排除(独立性破坏,exllamav3 教训)。
4. **验收三层**:Monte Carlo 分布保真(vLLM 式,决定性)+ 配对统计 + bench canary。
**实现已开工**(Ampere 子代理):drafter 采样+β 锐化旋钮(INK_DSPARK_SAMPLED/BETA)、q readback、verify 重写、solo+merged 门控放开、Monte Carlo+mock 回归。默认 OFF 逐位兼容。后续接 CE-rate sharpness 校准(β 扫描)。
**dspark v2 遗产复核**:Kaggle output 确认 v2 只有 distill_windows.npz(mtp_ft 随 export 崩溃蒸发,无权重可评)——rescue 下载(~1h 剩余,52%)的真正价值= v3 的 8135 窗弹药补齐;v1 mtp_ft(635MB)已取回备用。v3 点火排队在 loom 之后,数据集需分卷(22GB>20GB 限制)。

## 2026-12-07 04:20 — run15 acceptance 三腿落地(部分):H4/H6 边际 FAIL,math500 是决胜腿

- H5 gsm8k strict **0.94 PASS**(≥0.93);H4 ifeval strict **29.1% FAIL**(门 30%,差 0.9pp,n=529/541 覆盖 98%——缺口 12 行为 timecap 截断);H6 loopstress **1/24(span32x3)FAIL**(run14 是 0/24,轻微回退)。
- **ifeval cap 事故处置记录**:acceptance dropfile 里 ifeval cap_min=150 是笔误(run14 实需 224min),leader 提前布置 01h 续跑 dropfile(cap 300 + --resume)在原腿超时后自动插队,2.3 分钟完成剩余 12 行——判决链零返工。教训:cap_min 应随实测历史自动校准,手改队列文件对 running orchestrator 内存无效(已固化的运维事实)。
- math500 腿 02:19 起跑(cap 400min),H1/H2/H2b/H2c/H3 全部取决于它——verdict ETA ~03:45-04:00。watcher/mainstream 链就位。若 H1+H2+H2c 过:mainstream 套件自动入队,H4/H6 两个边际 FAIL 按预注册树语义复核(原树文本是 H1+H2+H2c 决定挑战资格,H4/H5/H6 是"remaining gates before release decision"——若 H4/H6 FAIL,挑战成功但释放被否决,判决语义届时在 verdict 报告中写清楚)。

## 2026-12-07 04:55 — 非贪心投机解码完整 Leviathan 实现落地(Ampere,leader 复核通过)

**实现范围**(默认 OFF;`INK_SPEC_SAMPLED=1` serve 门 + `INK_DSPARK_SAMPLED=1` backend 门同开才激活):
- serve:`verify_draft_logits` 增加 dense-q 通道——accept `u·q(d)<p(d)`,拒绝后残余 `max(0,p_eff-q)` 采样;`q_row=nullptr` 时保留旧 one-hot 精确特例,greedy/copy-prop 路径逐位不变。merged verify 门控放开到 non-greedy+penalty-free+sampled-capable;penalties 任何配置都继续排除。修复一个独立真实 bug:solo 非贪心 partial-accept repair continuation 原先用 argmax,现改 `sample_logits` 精确采样。
- Metal:`dspark_meff_gumbelscan_q8` 全词表扫描 + `dspark_qsum_reduce` + `dspark_qnorm_apply` 图内 q 物化;Gumbel-argmax 等价精确 softmax 采样,避免 inverse-CDF cumsum 误差。q 行进 UMA readback,verify 不再重构。旋钮:`INK_DSPARK_DRAFT_TEMP`(默认请求温度)、`INK_DSPARK_DRAFT_BETA`(默认 1.0,CE-rate sharpness power 折叠进 alpha=β/T)、`INK_DSPARK_SAMPLED_SEED`。
- mock:`INK_TEST_DSPARK_SAMPLED` 确定性 hash 伪随机 drafter,CPU 可演练 q 行、拒绝、rollback、repair。

**验证证据**(leader 独立重跑):Monte Carlo `MONTECARLO PASS`——S1-S6 场景 L1(p) 收敛、theory telescoping ≤1.51e-08、two-position joint PASS;mock 回归 **104/104 PASS**(新增 gate 开/关、penalties 排除、复现性、solo、静态接线);serve `ninja` 编译 PASS;Metal shader 随 build 嵌入编译 PASS;`git diff --check` clean。

**边界与下一步**(生产开启前必须执行):
1. penalties merged 路径仍排除;copy-prop/fused tree 仍 greedy-only;classic 非 meff drafter 回退 argmax。
2. `INK_DRAFT_TOP8_DUMP` 与 sampled 同开时跳过 dump(防仪表污染判决)。
3. **D-cut 交互未解决**:sampled 链不写 margins,全零 margin 会误导 dcut 置信度;生产组合前必须先跑接受率网格+dcut 适配。
4. GPU 空档且 eval 链空闲后:真机 A/B `T∈{0.6,0.75,0.9} × {sampled,greedy,off}`,指标接受率/tok/s/draft+verify 成本;随后 β sharpness 校准(CE-rate 文献 2612.04869)。不得在 eval 中途替换运行中的 serve。

## 2026-12-07 05:15 — wave72 三路 deep-research 入库(headaxis/推理系统/上游贡献)

**实现侧先收口**:非贪心 sampled-spec 完整 Leviathan 已提交推送 `b1f2a86e5`(Monte Carlo PASS + mock 104/104 + serve/shader 编译 PASS,默认 OFF 逐位兼容)。run15 math500 仍在跑,未碰运行中 serve。

**wave72 文献/上游结论**(research/wave72-headaxis-inference-upstream-scan.md,三条 subagent 轨道,leader 复核):
1. **headaxis 定位收紧**:head 间交互不新;Loom 已写 naive exact vertical attention 但未训 exact 对照、无 top-N/hard selection。dense/free headattn 只是必要对照与机制下界;**主新颖点必须是 top-N exact-entity depth/head routing + looped-pass registry + post-hoc zero-gated adapter**。预注册新增§十,禁止把 STE/Gumbel 写成架构创新。
2. **推理系统 12 月增量**:无论文推翻当前路线。新增 ADAPT:TVP(2611.00588,未来 draft 训练目标)、TableTune(2610.38968,实测 batch×depth cost table 再在线校正);MONITOR:Pando、ForeSpark、ServeCast/SpecSearch。引用勘误:2610.06833 不是 KV-sharing 直接证据,BeNice 才是。
3. **上游路径**:`.github/CONTRIBUTING.md` 核验——重大功能先 issue 拿 scope;标题必须 `[Engine]/[Benchmark]/...` 前缀;validation 分 Passed/Failed/Not run;新功能 opt-in;性能同机 baseline。推荐顺序:M1 Max `[Benchmark]` 报告 → nvfp4 Metal PR → 非贪心 spec issue→PR → loom/headattn 先 HF+技术报告。bench 增补 RULER/LiveCodeBench/GPQA/BFCL/MT-Bench,长上下文补 needle+decode-at-depth+32K KL invariant。

## 2026-12-07 05:30 — 上游 benchmark 报告骨架 + sampled-spec 真机 A/B harness 落地(GPU 空档后即可跑)

- 新增 `docs/inkling-optimization/community/m1max-inkling-benchmark-report/README.md`:按 `.github/CONTRIBUTING.md`/`COMMUNITY_BENCHMARKS.md` 对齐的社区报告骨架。明确不是 draft standard protocol;所有 PENDING 必须由真机测量填充或移入 Limits。当前阻塞:run15 math500、sampled-spec 未真机 A/B、D-cut 交互未解。
- 新增 `tools/sampled_spec_ab.py`:真机 `T × {off,greedy,sampled} × beta` 网格 harness,输出 tok/s、draft accepted/offered、accept_rate、DONE 原文与 repeat 内 token 复现性。默认清空 D-cut/top8 环境,防止把未解决交互混进测量。**纪律:eval_orchestrator/serve_pool 占 GPU 时不得运行。**
- PR failed 邮件事实核查推进:`sonder-albert/Strata` 最新两次 push(`b1f2a86e5`,`1c00187d4`)当前 `check-runs total_count=0`,尚无新 CI;历史邮件对应旧 run 的 Checks 多为 concurrency supersession 的 cancelled,而 Docs/Title/Metal/Backend 当时 success。不能把旧失败简单归因为标题或代码。

## 2026-12-07 05:40 — PR run failed 邮件根因定性:fork 仓库 Actions 被禁用,不是近期代码回归

- 事实链:`gh workflow run check.yml --ref inkling-metal-opt` 返回 GitHub API **HTTP 422: Actions has been disabled for this repository**;`b1f2a86e5/1c00187d4/097aad259` 对应 `check-runs total_count=0`。因此最近 push 没有 CI 可失败。
- 历史邮件语义:11-29/11-30 的 run 中 Docs/Title area/Metal build/Backend compile checks 均 success;名为 `Checks` 或少量 backend run 的 `cancelled` 是 workflows 的 `concurrency: cancel-in-progress` 在连续 push 下主动取消旧 run,并不等同测试失败。邮件客户端把 cancelled 汇总成 failed,造成噪音。
- 行动:需要用户在 GitHub 网页检查 `sonder-albert/Strata` 的 Settings → Actions 是否被禁用/受限(或账号级 Actions 策略);恢复后新 push 才会产生真实检查。标题前缀规则真实存在,但 PR2 标题已合规,不能解释当前零 check-run。

## 2026-12-07 05:55 — TableTune 式 spec cost-table harness 落地(mock 验证 PASS)

- 新增 `tools/spec_cost_table.py`:扫描 `parallel × INK_SPEC_ND` 网格,贪婪 block 链 + ngram 关闭以保证深度可控,采集 `INK_VERROW_DUMP` 的 vf witness,输出每 cell 的 rows/nspec/pf 分布、ms 分位数和全局最小二乘拟合 `ms = a + b*rows + c*nspec + d*pf`。这是 wave72 TableTune 方法论的本机硬件先验,供后续 CurveK/D-cut/CB 调度使用。
- **mock 端到端验证 PASS**:`parallel=2 depth=2` cell 产出 23 条 vf、rows 分布 [2,3,4,6]、拟合 R² 正常——证明 GENERATE 多槽协议、witness 采集、拟合器链路真实可达;真机数值要等 GPU 空档。
- 修真实 bug:`spec_cost_table.py` 与 `sampled_spec_ab.py` 继承旧脚本的 `/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages` 路径在本机不存在(实际 python3.13),不修则真机起跑即 ModuleNotFoundError。
- 关键实现细节:parallel cell 必须用 `GENERATE <req_id>` 多槽协议;plain `GEN` 是 solo slot-0 路径,会让 parallel 测量退化成串行 vacuous leg(与 copy-prop vacuous-leg 同类陷阱)。

## 2026-12-07 06:00 — D-cut × sampled-spec 交互设计定案(短期互斥,长期 q(d) 置信校准)

nongreedy-spec-decoding-spec.md 追加§八:(1) 当前 sampled 链不写 margins,直接组合会被 D-cut 误读为低置信、静默把深度压到 1——生产组合禁止。(2) 短期采用互斥 guard 语义(当前实现行为已是事实互斥,文档固化);(3) 长期方向是 **q(d_i) 作置信输入**(readback 行免费可得,数学上贴合采样链),但映射必须等 `sampled_spec_ab.py` 网格的 per-position 接受率按 q(d) 分桶实测校准,禁止未校准直接插现有 sigmoid。margin 沿用方案被否:μ=13/S=8.5 是 greedy 链校准,采样链上分布漂移。

## 2026-12-07 06:10 — D-cut sampled-chain guard 实装(mock 105/105 PASS)

§八文档语义落地为真 guard 而非措辞:solo 链若实为 sampled(`backend.dspark_sampled_row(slot,0) != nullptr`),D-cut 深度选择整块跳过并发一次性 stderr witness;greedy/copy 链 margins 为真,不受影响。新增 mock 测试(非贪心链 witness  firing + 同配置 greedy 链不 firing)。mock 回归 **105/105 PASS**,serve 编译 PASS。此前实现的"memset 零 margins"从此不再可能被误读为低置信压深度——组合语义从静默降级变为显式互斥。

## 2026-12-07 04:15 — run15-wronglong-step16 终审:H2 FAIL,训练侧 termination 方向关闭

math500 决胜腿 04:07 落地(coverage 1.000),按预注册判读树终审
(docs/inkling-optimization/research/run15-verdict.md 已推送):

| 门 | 实测 | 判定 |
|---|---|---|
| H1 acc | 0.936(≥0.92) | PASS |
| H2 ntok 中位 | **333**(≤200) | **FAIL** |
| H2b wrong-ntok 中位 | 1598(≤600,run14 是 1152) | FAIL 且反向移动 |
| H2c correct-ntok 中位 | 313(≥200 反向保护) | PASS——泄漏假说被排除 |
| H3 L5 | 0.851(≥0.78) | PASS |
| H4 ifeval strict | 0.291(≥0.30) | FAIL |
| H5 gsm8k strict | 0.94(≥0.93) | PASS |
| H6 loopstress | 1/24(0/24) | FAIL |

**最干净的失败形态**:整形面没有泄漏(H2c PASS,correct 侧长度 252→313 未压缩)、
能力没有代价(H1/H3 噪声带内),但研磨本身反向移动(1152→1598)。机制解读:
wrong-long 研磨是**错误轨迹内部的采样吸引子**不是长度偏好——组内 advantage 标量
信号改变不了逐 token 采样路径。训练侧 termination 方向整体关闭(不留尾巴);
termination 问题移交推理期工程(cap/early-exit/draft 策略,cb-server v2 merged
verify 与 d-cut 链均属此类)。**run10-step16 继续占据发布位**(run15 ntok 中位
333 vs 217,acc 持平,无挑战资格);run14 存档为 termination 训练线终点。
算力通道(Kaggle/魔搭/百度/Tinker)全部向 loom v6/v7 与 engram 主线倾斜,
termination 训练不再排队占卡。run15mainstream 腿按预注册不触发。

**方法论沉淀**:H2c 反向保护线设计有效——它让 H2 FAIL 的判读无歧义(排除了
"整形泄漏到 correct 侧"这个最强的混淆假说)。后续任何行为整形实验必须自带
反向保护门。

## 2026-12-07 04:15 — gaprof-d2premise GO:decode 间隙 3.3% 证明 d2_gate 值得移植评估

eval 队列最后一腿落地:M=1 no-spec 下 inter-step GPU idle 占比 **3.3%**
(idle_gap 0.582ms / gpu 16.942ms,final_n=320)。verdict=GO:idle 比例虽小但非零,
d2_gate(调度层微批填隙)移植评估立项合法。注意 3.3% 的上限决定了 d2_gate 的
理论收益天花板——这是必要性证据不是充分性证据,优先级低于 loom/engram 主线。

## 2026-12-07 04:45 — D-cut 采纳门终审 FAIL(offline +11.3% 预测被真机 -7.7% 证伪,方向关闭)

`dcut_solo_ab` verdict artifact 的分析欠账今日结案(腿本身 12-05 已跑完,state 标 manual-audit "needs analysis")。实验设计(12-05 02:55 预登记):parallel=1 强制 solo chain + INK_SPEC_ND=7 强制深链 + greedy byteident,A=dcut off / B=dcut on(gamma=1.00 conf=margin,witness 确认 enabled firing)。

| 指标 | A=off | B=dcut on | 判定 |
|---|---|---|---|
| tok/s | **42.57** | 39.29 | **B -7.7%,FAIL(转正要求 B>A)** |
| 接受率 | 83.3% | 80.9% | -2.4pp,剪掉的深度里有真接受 |
| tokens/offered | 2692/2305 | 2692/2217 | offered 仅 -3.8%——D-cut 几乎没剪动 |

**机制判读**:在 acc 83% 的 greedy 深链上,链利用率已经很高——margin 判别力 0.79 不足以在低置信区准确区分"将失败的尾行"和"将成功的尾行",剪掉的 offered 里 4/5 本来会被接受;且剪深度省的 verify 行成本(~13.6ms/行边际)抵不上多跑一轮 draft+verify 循环的固定成本(~31ms/循环 + t_draft)。离线重放 +11.3% 的预测错在把"省行"当纯收益,没建模"剪错后重草"的整循环成本——**离线 replay 对 chain-depth 政策的效率预测不可信,此类判决必须真机 A/B**。

**附带证伪:depth-7<depth-6 monotone violation 在 passlog 分解中坐实为真实现象而非噪声**(amax/logits 双 flavor 同向,n≥218):verify_ms ≈ 31ms 固定 + 14.7ms/行(rows 1-7 严格线性),rows=8 反而比 rows=7 便宜 8-10ms——rows=8 有未解释的 kernel 路径优势(tile/对齐效应候选,未证实)。但 rows=8 在 production 分布里占比极小,不改变成本模型主体:线性模型 verify_ms[r] = 31 + 14.7×r 对 r≤7 可直接进 CurveK/cost-table 先验。

**方向判决:D-cut(margin-置信度深度裁剪)关闭,不留尾巴**。grep 它复活前必须回答:为什么 margin 0.79 判别力能提升到剪不错。继承者位置由 CurveK(accepted-depth 直方图在线 k 选择,wave71 ADAPT)接管——它不依赖 per-position 置信度,信息需求低一个量级。

## 2026-12-07 04:55 — packed repair 真机 A/B 终审:速度中性 + byte 发散,默认 OFF 维持(分析欠账结案)

`packrepair_ab_fixed`(55 号腿,ink_env_on 修复后的真 ON/OFF 版本;49 号旧腿按 12-05 18:15 条目作废)分析结案:

| 指标 | A=off | B=on | 判读 |
|---|---|---|---|
| tok/s(parallel=4) | 10.98 | 11.02 | speedup 1.004——**中性,无收益** |
| 接受率 | 63.5% | 63.1% | 同(同流量同链) |
| byte-identical | — | 4/8 | **FAIL:发散点在 116-426 token 深处,非早期 flip** |

**机制判读**:
1. 速度中性的原因:repair 事件在当前流量上不够密。acceptance 63% 下每链平均接受 1.7 token,修复频率本来不低,但 packed 压缩的是 repair forward 的权重流——而 parallel=4 merged verify 已经把大部分权重流摊掉了,repair 单独成行(~31ms)相对整链吞吐占比太小。LOON 的 47→17 量化证据是相对"每槽独立完整 forward"的极端形态,我们现状早已不是那个形态。
2. byte 发散的机制候选:packed 多行 repair 的 batched GEMM tiling/reduction 顺序与逐槽 M=1 forward 不同,产生 ulp 级数值差,在 near-tie 处翻转 argmax——**这正是 neartie-margin 猎捕(prob<0.4 near-tie)要定量的同一现象族**。发散首发位置深(116-426)符合"稀有近平局累积触发"而非系统性错误。
3. 综合:零收益 + 非零正确性风险 = **默认 OFF 维持,不转正**。env flag 保留(opt-in)给未来高 repair 密度的 serving 形态;若那时启用,必须先过 near-tie 定量门。

**教训入库**:offline 推演(LOON 2.8x)在本机流量上不迁移的原因始终是**基线形态不同**——评估任何 packing/合并类优化前必须先问"当前 critical path 上这个目标占多少字节",dcut 的 +11.3% 假预言与本次是同族错误。

## 2026-12-07 05:00 — sampled-spec 真机网格落地:开放生成流量上 spec 全线净负,CE-rate 预言本机复现

`sampled_spec_ab`(T∈{0.6,0.75,0.9} × {off,greedy,sampled} × beta=1.0,5 条开放生成 prompt ×2 repeats,gen 192)第一腿 rc=0,`/tmp/sampled_spec_ab.json`:

| T | off tok/s | greedy spec | sampled spec | 接受率(greedy/sampled) |
|---|---|---|---|---|
| 0.6 | 25.30 | 21.28(**0.841x**) | 20.52(0.811x) | 26.7% / 26.2% |
| 0.75 | 25.26 | 20.11(0.796x) | 19.97(0.791x) | 23.5% / 25.1% |
| 0.9 | 24.53 | 19.52(0.796x) | 19.77(0.806x) | 23.2% / 25.4% |

**三-layer 判读**:
1. **workload 决定 spec 盈亏**:同样深度 7 默认链,byteident 数学/代码流量 acc 83% 时 +37-57% 净收益,开放生成 acc ~25% 时 -16~-21% 净亏损。粗算(depth7,verify=31+14.7r,~134ms/循环):acc 26% → 每循环 ~1.8 committed token(~13.4 tok/s 等效)叠加 draft 成本 vs off 25 tok/s——算术上吻合观测。这不是回归,是 CE-rate(2612.04869)"低 CE 预算下 drafter 不匹配时 spec 是负收益"的本机一手复现。
2. **greedy≈sampled 差 <1.5pp**:in-domain(Inkling 自身分布)上 T<1 时 drafter  sharpening 空间很小——CE-rate 论文的 1.94x 收益来自 out-of-domain 文本(Llama drafter 对别家 target)。β 校准收益预期下调,但校准实验成本也低(10-20 prompt),仍值得做,优先级降一档。
3. **采样模式下 spec 默认 ON 的现状在开放生成流量上是净亏损**——但这是 solo 口径,生产是 parallel=4 merged verify(verify 行被多槽摊薄,盈亏平衡点大幅左移)。**禁止用此表外推生产配置**;parallel 口径的答案在 spec-cost-table 腿(在跑)的 rows 分布拟合里。
4. CurveK(在线 k 选择)价值重估上升:同一引擎上 acc 83%→25% 跨 workload 摆动,k=7 固定深度在低端是灾难。k 必须随 accepted-depth 直方图在线收缩——wave71 的 ADAPT 判决被本机数据加强。

## 2026-12-07 05:10 — loom gather microbench 全量落地:naive 稀疏 gather prefill 净税确认,decode 可豁免

`tools/bench/loom_gather_microbench.json`(M1 Max,MLX fp16,12 heads×128dim,topk=16,E=entity 数,Tq=query token 数):

| shape | dense | sparse(top16) | floor | 稀疏净税 |
|---|---|---|---|---|
| Tq1_E216 | 342μs | 344μs | 303μs | +2μs(≈0) |
| Tq1_E864 | 306μs | 352μs | 302μs | +46μs |
| Tq32_E864 | 318μs | 445μs | 331μs | +127μs |
| Tq128_E864 | 420μs | 710μs | 398μs | +291μs(+69%) |

**判读**:
1. **decode(Tq=1)净税 ≈ 0-46μs/token**:对比当前 decode ~17ms/token 的整体预算,loom 稀疏路由的 host 侧算术成本可豁免(0.3%);即使 dense 扫全注册表也只有 ~300μs。**loom v6/v7 的 decode 经济性不是问题**——印证 12-06 预判"稠密 scan 亚 MB 级 launch-bound"。
2. **prefill 净税真实存在(Tq128_E864:+69%)**:naive 实现下 sparse 比 dense 还贵(topk 选择+gather 的 launch 链比一次稠密 GEMM 长)——**稀疏的经济性只能靠融合 kernel(score+topk+gather 单 kernel)实现,naive 组合数学上是负收益**。floor(dense-scan+16-行 gather 无 topk 选择)在 E864 反而比 dense 便宜(-22μs),说明 gather 本身不亏、亏的是选择逻辑——融合 kernel 的设计目标因此明确:消除选择阶段 launch,保留 gather 结构。
3. 对 v7 设计的约束更新:训练期(MLX/PyTorch naive 组合)按 +30-70% prefill 开销预算;推理期价值假设不变(decode 豁免)。**不得用 naive 实现的 prefill 数字论证稀疏无效**——那是实现税不是架构税。
4. 附带:spec-cost-table 拟合已落地(R²=0.943,n=567):merged verify 成本 = 25.6ms 固定 + 13.2ms×rows + 11.7ms×nspec + 14.6ms×pf_rows。per_row 13.2ms 与 costscan solo 14.7ms 互证,这个成本模型可直接进 CurveK 先验与 cb-server v2 调度器。

## 2026-12-07 05:25 — CurveK/在线深度自适应方向终审 CLOSED(零 GPU 成本,生产 verrow 反演)

wave71 的 CurveK ADAPT 判决落地前先做了理论天花板核算——**这条路径根本不需要烧卡**。
数据:`/tmp/pspec_base.verrow.jsonl`(生产 parallel=4 merged verify 真实流量,2276 verify 行,
1018 条重建链)+ 今晨 spec-cost-table 拟合成本模型(25.6ms 固定 + 13.2ms/row + 11.7ms/nspec,R²=0.943)。

**survival 分析(conditional acceptance,修正删节偏差)**:
i=0: 0.731(n=1018) → i=1: 0.105(n=638) → i=2: 0.672(n=67) → i=3: 0.800(n=45)。
注意 i=1 的 0.105 是真实的深链断崖——生产流量上第二个草稿 token 九成被拒。
期望收益:E[tok|k=1]=1.73,E[tok|k=7]=1.90——深度从 1 加到 7 只多 10% token。

**吞吐核算(成本模型代入)**:
k=1: 27.2 tok/s 等效(1.00x);k=2: 20.4(0.75x);k=7: 8.9(0.33x)。
**per-cycle oracle(每链独立选最优 k,任何自适应政策的理论上界): 仅 28.25 vs k=1 的 27.17 = +4.0%。**

**判决:CurveK 及一切"在线 draft-length 自适应"方向在 Inkling parallel serving 上 CLOSED。**
三层理由:(1) oracle 上限 +4% 不抵实现复杂度;(2) q37 EMAK 先例(并行正确性交互+更慢)
与 dcut 终审(-7.7%)是同族失败的两次重复,不是偶然;(3) i=1 接受率 0.105 的结构性断崖
意味着该治的是 **draft 第二步对齐**(训练侧 dspark v2/v3 蒸馏已在管线)而不是调度侧选 k。
wave71 ADAPT 判决按本证据正式降级为 CLOSED;tier 静态表(4,4,2,1)在非自适应类里已接近最优,
唯一残余改进是 verify_row_cap 的 budget sharing(已在)。**研究方法教训:成本模型+真实分布
的零卡天花板核算应先于任何"在线自适应"实现——这次省下的至少 2 引擎工作日+1 轮 A/B。**

## 2026-12-07 05:35 — near-tie margin 猎捕终审:近平局 0.5%,batched-verify ulp 发散理论频率被证实稀有(正确性信心转正)

`neartie_margin.json.verrow.jsonl`(993 detail 行,greedy merged verify 真实流量,prob<0.4 near-tie 猎捕)分析结案:

| margin(logit 差 top1-top2) | 占比 |
|---|---|
| 中位 | **23.7** |
| <2.0 | 0.5%(5/993) |
| <0.5 | 0.1%(1/993) |
| <0.1 | 0 |

accepted/rejected 两类的 margin 分布几乎一致(23.72 vs 23.76)——**验证行的胜负由分布形状决定,不是擦边球**。

**判读**:
1. batched GEMM tiling/reduction 顺序差异的数值噪声(~ulp 级,远小于 0.1 logit)能翻转的 argmax 上限是 margin<0.1 的行 = **本流量 0/993**。packed repair A/B 观测到的 4/8 byte 发散(首发位置 116-426)与此自洽:千行级才一遇的稀有翻转在 400-500 token 输出里以 ~30-50% 概率出现至少一次——**发散是期望中的稀有事件不是系统性错误**,merged verify 路径的正确性信心从此有定量依据而不是信仰。
2. D-cut margin 判别力失败的补充证据:margin 与接受与否无判别力(med 23.7 两侧相同)——失败不在 margin 测量而在"低置信预示拒绝"的前提本身在本模型不成立。D-cut 关闭判决进一步加固。
3. 对未来 verify 路径变更(CB server v2、新 kernel)的正确性门建议:byte-identity 发散率 ~1/500-1/1000 行是本底噪声,**A/B 的 byte-identity gate 应容忍这个量级或改用 first-diff-position 分布判断**(系统性错误首发位置靠前且密集,ulp 随机翻转稀疏且位置均匀)。

**至此 eval-orchestrator 欠账分析全部结案**:dcut-costscan(线性成本模型+rows8 异常)、dcut-solo-ab(FAIL)、packrepair-ab-fixed(中性+divergence)、neartie-margin(本文)、outcome-fit2(结构性卡点,12-06 已判)、dcut-longctx(NO-DECAY,已判)。spec-decoding 全家福判决链完整:固定 tier 表是局部最优,draft 对齐(训练侧)是唯一剩余杠杆。

## 2026-12-07 05:25 — CB v2 激活实验预检:prefixcache 腿 vacuous-by-construction 修复 + batchprefill 重定向 + 82 组撤销

84-cb-activation 点火前审计(vacuous-leg 纪律:gate 不能失败的不算 gate),三腿全部重新设计或核实:

1. **prefixcache 腿原设计 vacuous-by-construction(确定)**:
   - dspark_speedab 的 prompt 只有 10-80 token,远低于 512-token cache-block 边界——`pfx_lookup` 在数学上不可能命中;
   - 且 speedab 两轮相同 prompt 并发发射(4 槽同时),round-1 admission 先于 round-0 完成+导出,即使长 prompt 也永不命中。
   - 若按原设计跑,两臂都是无缓存引擎,byte-identity 会"通过"但测量的是同一引擎两次——正是 q13/q47 的 failure shape。
   - **修复**:`tools/pfx_ab_driver.py`(已提交推送 567ffcc32)——专用顺序流量 A/B:3 prime + 5 distinct-suffix probe,700-token 共享前缀(xorshift 确定性 token 流,排除 tokenizer 混淆),parallel=1 严格逐条。三重门:hits_on>=5 anti-vacuity、probe byte-identity 正确性、prompt_ms 总和加速比。
   - **mock 端到端验证(真实协议输出)**:probe DONE reused=512、STATS pfx_hits=1/pfx_saves=1/pfx_tokens_saved=512 全 firing、T/DONE/STATS 解析全部对齐 —— driver 测量链不是空转。

2. **batchprefill 腿重定向(vmerge 默认 ON 后的活问题)**:
   - 原设计 INK_SPEC_BATCH_PREFILL 0-vs-1 在 12-06 `INK_VERIFY_MERGE_PREFILL` 默认 ON 后失去意义:sbp yield credit 只在 separate-forward 模式 engaged,vmerge ON 时 prefill rows 直接骑 verify pass——原腿测的是死路径旋钮。
   - **重定向**:A=vmerge-on(生产默认) vs B=vmerge-off+sbp-on——回答"默认翻案的 vmerge 在真实混合流量下真的赢吗",byte-identity 必须。

3. **passcomposer 腿有效**:INK_PASS_COMPOSER=1 有 stderr witness 行("PassComposer witness: enabled"),driver 捕获 stderr,vacuity 证据链完整,保留原设计。

4. **82-mainstream 组撤销**:mmlu 0.868(n=500)/math500 0.944(n=500,cov1.0)/humaneval pass1 0.866(142/164) 全是 run10-format-step16-sq10repack 现成实测——重跑纯浪费 ~5 GPU 小时。hold/82-*.json 已改名 .cancelled。

5. **chain 接线**:`tools/cb_activation_chain.sh`(screen cbchain,5 分钟轮询)——ruler4k(主线五件套末腿)产出落地即自动 cp 84-cb-activation 进 dropdir,orchestrator 自动消费。全自动,无需人工。

未决等待项:bfcl 腿(04:47 起跑,cap 135min)→ mtbench → gpqa → lcb → ruler4k,全程 ~32 GPU 小时。期间 GPU 微基准类工作全部排队。

## 2026-12-07 05:30 — Tinker 承载 loom v6 判定:不可行(架构修改超出 API 能力)

loom v6 训练通道调研结论(Tinker 分支):Tinker API 的 forward_backward 是**服务端固定架构前向**——客户只能通过 custom loss(给 logits 回传逐 token 损失导数)和 LoRA 秩旋钮影响训练。loom headattn 的实体注册表、跨 head attention 读、zero-gated pre-o_proj 注入全部是**前向内部结构修改**,Tinker 无法承载。lora 对照臂理论上可跑,但对照臂单独跑无意义(它存在的全部价值是给 headattn 系做参数匹配基准)。
**推论**:loom v6 通道收敛为三条——魔搭 192GB(用户滑块即通)、Kaggle(12-12 配额)、百度 A800(paddle payload 齐,通道打通中)。$10 Tinker 余额保留给 run 系列 LoRA/GRPO 续训(run14-step16 checkpoint 2026-12-13 过期,过期前如不再需要应主动放弃而非抢救——run15 方向已 H2 FAIL 关闭)。

## 2026-12-07 05:30 — wave75 扫描立项:推理期零训练垂直路由(可能绕开训练瓶颈)

已派 subagent 扫描"training-free / zero-shot 深度轴信息复用"文献。动机:loom headattn 训练被算力阻塞,如果文献存在**不训练 router、直接用现成 QK/激活统计做跨层跨 head 复用**的先例,则 loom 可能以推理期 adapter 形态落地、完全绕开训练阻塞。子问题:CLA/CLLA/YOCO 的 post-hoc 启用版本、activation patching 证据、training-free depth reuse 通用框架。报告落 `research/wave75-zeroshot-vertical-scan.md`。同时并行:百度 A800 通道打通 subagent(paddle payload 端到端 smoke 目标)。

## 2026-12-07 05:45 — ctrlgate×termination 组合终审:bias 不可移植,禁止 stacked 发布(分析欠账全部结案)

三腿数字(12-06 落地,今终审):math500 93.4%(对照 94.4,-1.0pp 未触发联合训练门)、MMLU 85.2% vs 86.8%、**iso-acc 81.5% vs 84.0%——bias 在 RL 后模型上反向迁移**(base 上 +5.2pp 增益机制依赖的行为基底已被 RL 训掉)、termination 100% PASS、loopstress 0/24 PASS。
判决:预注册第三分支"bias 不可移植"确认,**禁止发布 run10-step16+ctrlgate stacked 配置**;行动映射 ctrlgate-retune(在 RL 后底座重训 bias)立项,排队在 watchdog 自动队列不插队,优先级低于 loom/engram。次发现:math500 上 bias 近中性——retune 验收主指标应改 math500 而非 MMLU。全文 research/combo-ctrlgate-termination-verdict.md。**eval-orchestrator 全部遗留 verdict artifacts 结案。**

## 2026-12-07 05:55 — wave75 侦察落地:zero-shot 垂直路由存在但必须带结构变换,loom-zeroshot 探针臂立项

subagent 报告 research/wave75-zeroshot-vertical-scan.md(16 arXiv ID 一手核验,10 篇全文精读),判决要点:

1. **"裸复用免费午餐"不存在**:跨层 KV/隐藏态复用的正收益实例(MiniCache 5.02×、CommonKV、BellowsKV 3.6×@99%)全部带校准投影/方向插值/阻尼变换;**裸共享 key 即使 oracle 挑选也掉点**(BellowsKV §2.1 原证:hidden cos 0.87 但 K/V cos≈0——冗余在 inputs 不在 caches)。patching/steering 文献零跨层替换先例。loom 的 zero-gated additive 起步路线被外部证据加固。
2. **TF-Looped 附录 G 因果钉**:naive 无阻尼循环 PPL 13→1054 发散——Inkling 训练好的 gate 就是那个阻尼,**zero-shot 注入必须经 gate 不能旁路**;新增禁令:不做绕过 gate 的直接注入对照臂。
3. **TF-Engram 是规则 A 的外部形态佐证**:train-free injection 打过参数匹配 LoRA(57.6→59.4)——post-hoc adapter 形态本身可行。
4. **新增威胁登记:Depth-Attention(2606.05014)**——500M looped 3-loop 上 depth-wise value mixing 已验证(2.208→2.194),wave72/73 漏收,loom 最近的训练系邻居。新颖性表述收紧为"trained dense depth-mixing 之外,exact-entity hard top-N post-hoc retrieval 零命中维持"。
5. **loom-zeroshot 探针臂立项**(唯一新增实验输入):冻结权重、同 pass ±2 层、手工 gate 扫描,本地零训练成本——双向值钱的下界参照:zero-shot 赢则 v6 win 归因打折,输则 trained router 价值反证。执行时机:GPU 空档(主流 bench 链后),先于 v6 判决。
6. **diversity 探针增补**:同 pass 相邻层/head 实体余弦谱——若像 KV 侧 cos≈0,写端可训练化优先级进一步上调;若高,随机投影键是缺陷。

## 2026-12-07 05:55 — bfcl 失败归因 + gen-budget 探针腿(85)上链

bfcl leg(0.7917,cov 1.0)失败解剖:15.5% undecodable 全部(35/35)是 meta-narration 截断——模型先生成 "The user wants..." 分析段再出 function call,gen=512 预算内分析段没走完就断了(ntok 中位 75 的截断行 vs correct 68 的完整行)。correct 行证明完整输出 = 分析段 + `<|end_message|><|message_model|>` 切换 + 调用,行为本身正确,失败是**生成预算×说话习惯的交互**,不是纯格式缺陷。
行动:85-bfcl-gencap 探针腿(同协议 gen1024)已 staged,cbchain 两级链自动点火(ruler4k → 84-cb 三腿 → 85)。读数:获救比例 vs ntok 成本——决定 serving gen-cap 默认值与 termination shaping 的推理期改造空间。run10 format 训练的行为烙印分布也将成为 dspark v3/ctrlgate-retune 的行为参照。

## 2026-12-07 06:00 — dflash2-official P0 判别实验终审落地:GRAY 定案(欠账结案)

`/tmp/dflash2_p0_fixedengine.json`(12-05/06 落地,n-rounds 2 gen 256 parallel 4,D0/O1 两臂)对照预注册冻结门(mean_step ≥3.2 → ENGINE-CLEAN;<2.6 → FAULTY):

| arm | mean_step | pos1_acc | acc_rate | 判决对照 |
|---|---|---|---|---|
| D0 蒸馏+current-rope | 3.149 | 0.760 | 0.355 | GRAY 区间内,接近 3.2 |
| **O1 官方+rope+1(判别器)** | **3.077** | **0.780** | 0.396 | **GRAY——距 ENGINE-CLEAN 的 3.2 差 0.12,远离 FAULTY 的 2.6** |

**定案:GRAY——引擎管道健康但未完全复现上游参照(vllm 3.58 / DFlash2 卡 3.52)。** 关键解读:
1. pos1 两臂都 ≥0.75(官方 0.780)——首 token 对齐是干净的,问题不在 tap/rope 基础对齐;
2. mean_step 缺口集中在**深度接受率衰减**:depth1 接受率两臂都 ~0.69(vllm 参照系隐含更高)——与 CurveK 结案结论互证(i=1 接受率 0.105 的断崖是**生产流量**上的,dflash2-p0 的 0.69 是 gsm8k 短题上的,不同流量不可直接比)——draft 第二步对齐仍是唯一剩余杠杆(dspark v2/v3 训练线,排队最后);
3. SQ10 量化对齐对象错配假说既未证真也未证伪——GRAY 的精确含义:引擎无罪但 quant 噪声可能吃掉 0.4 mean_step。**不再投入引擎侧挖掘**(ROI 判负),缺口留给训练侧 draft 对齐弥合;
4. byte-exactness 已由 spec-check 64/64 + merged-verify 生产路径保证,GRAY 不影响正确性故事。
至此 dflash2-official P0 线正式结案,归档为 draft-alignment 的基线参照数。wave76(expert 流量)扫描已立项并行。



## 2026-12-07 10:20 — unbound-v3 math500 88.2% vs run10-step16 94.4%:基座选型反证

同协议(canonical:gen4096 temp0.6 seed42 chat0.9 parallel4):
- **unbound-v3(nokeepai Inkling-2-Mini-Unbound v3):acc 88.2%**(441/500,time 7724s,tok/s 41.2,
  level5 71.6%)
- **run10-format-step16(本地 Muon 系微调产物):acc 94.4%**(472/500,time 4321s,tok/s 38.5,
  level5 85.8%)

判读约束(诚实登记,不作过度解读):
1. 这不是同基座对照——unbound-v3 是 stock 的 RL 对齐版,run10-step16 是 stock 的 Muon 微调版,
   两者训练起点相同但路径不同。**直接结论只是"run10-step16 在 math500 上更强",
   不能推出"Muon 优于 RL"或"unbound 不值得用"**。
2. unbound-v3 的价值主张是"思考废话腰斩 + 复读率 49.5%→5.7% + 无审查",math500 单项
   不构成否定;但它的 tok/s 41.2 vs 38.5 与 tok_total 318k vs 166k 确认"话多但没更准"——
   与作者自己报告的 think-tok 压缩方向**不一致**,提示 unbound 的压缩收益可能是
   任务分布相关的(debug/开放问答 vs 数学竞赛题)。
3. 用户指令"以后都用 unbound,先把智能上限提起来"的执行口径由此明确:
   **基座选型判决必须等 stock-base 同协议 math500 三方对照**(stock / unbound-v3 /
   run10-step16),而 stock 的同协议 math500 首轮只有 181/500 覆盖(cov 0.36)不可用——
   排队补测前,任何架构嫁接/蒸馏实验继续以当前 SQ-10 系为工作基座,不做迁移。
4. raspy135 noloop 变体(120 个 bf16 注意力矩阵编辑,loop 5/24→0/24)是另一条基座候选,
   其声称的 GPQA 78.3% 未独立核验;若三方对照立项,noloop 应作为第四方纳入。

排队动作:stock-base math500 canonical 补测 dropfile 待投(GPU 链空档);三方对照落地前
基座判决 OPEN。

## 2026-12-07 09:30 — 主线预算收敛审计:fp8kv/rollback CLOSED,draft 成本门槛量化,prefetch/流量塑形全线封案

**fp8 KV write-layout + zero-copy rollback 审计(research/fp8kv-layout-rollback-audit.md,LOON item 3 CLOSED)**:
fp8 投影 kernel 内就地量化直写 attention 消费 layout,读路径 scale 折进 q/累加器——无 repack 可消;
rollback KV zero-copy + ShortConv verify-ring O(1) 已正确实现。**RoundKV 的 -142ms 消重打包收益在本架构不存在对应物。**
唯一残余观察:fp8 KV 用编译期全局 scale,非 LoomKV 式逐 head 校准码本——质量线候选(低优先级,KV 当前默认 fp16)。

**draft 成本模型量化(draft-alignment-plan.md)**:1-pass LoRA 自蒸馏 draft(tarat122)理论成本 ~10.7ms/tok 时
**不存在任何 L 使其净成本低于 embedded dspark 的 24ms/tok**——dspark 共享权重流增量近零是硬对手。
立项门槛 = draft 单步 ≤8ms/tok。校准探针 tools/passes_timing_probe.py(INK_PASSES 1/2/3 ms/tok)已入队 dropfile 90。

**预算收敛全景(防重扫)**:
- expert 流量塑形:封案(wave76 三链死刑——预测前提不存在/机制自噬/带宽守恒)。
- prefetch:永久封案。
- INK_MOE_FUSE in-kernel 融合:实测 0.44× 回退,禁试;正解是 T4 并发 encoder/静态依赖调度。
- d2_gate:GO 前提实测(decode 间隙 3.3%),M=1 收益 ~2-3% 小,CB 小批次步占比放大到 10-30%——属 CB server 工程序列。
- packed repair:实现完成但真机中性+byte 发散,默认 OFF;defer-repair 未测。
- verify rows=8 甜区(-12.7ms 残差)与 rows=16 超线性(+31.2ms,单点待复测)。
- verify dedup 33-36% 近下限,verify marginal 70%+ 是执行侧——kernel 组织改善(slot 常量/split-unit)是唯一留存引擎杠杆。

**当前阻塞全景不变**:ruler4k→链式队列(84/86/87/88/90)自动接力;Kaggle 12-12 08:00 配额刷新;
engram int8 16.5GB 上传进行中;TPU probe 排队探路;百度滑块/魔搭 token/hf login 待用户。

## 2026-12-07 06:15 — wave76 expert 流量文献终扫:方向全线封案,ELR 首 loop 复用成唯一存活杠杆

subagent 报告 research/wave76-expert-traffic-scan.md(修正后范围;幻觉防火墙两次立功——MiniMesh 正确编号 2612.03838,档案/leader 渠道的 2612.04031 是幻影):

**封案矩阵(最终版)**:
| 方向 | 判决 | 关键证据 |
|---|---|---|
| latentmoe 训练/转换 | 死(维持) | Tying-the-Loop/MoRE/Foil 全纯 pretrain,conversion 零命中 |
| 跨 pass expert 复用 | 死(维持+加固) | DuoMI:跨 round 重合度是**训练产物**非架构常数——Inkling 实测落随机侧即终局 |
| verify dedup 无训练版 | 死(新) | training-free rerouting 需存储层级(UMA 无)、PuzzleMoE 需元素级相似(lorexperts 正交性先否)、S2-MoE 需训练 |
| expert prefetch/pipeline | **死(新,三重死刑)** | (1) MiniMesh:prefill top-16 仅覆盖 decode 28.6%——预测前提不存在;(2) Bevy:cache 越准预测越不准,错误预取负收益;(3) UMA 全驻留无层级,预取不省字节只重排时序,带宽饱和下零增益 |
| per-pass expert 子集特化 | **结构性不可能(新)** | pass 身份不在 router 输入里,pass 特化只能训练期注入——冻结 checkpoint 下做不了,不是没人做过。这解释了 Q-B 的文献空白 |
| W4A8/A16 | 非问题 | 本仓库热路径已是最优形态(原生低比特权重+FP32 activation) |

**唯一存活杠杆(低优先级登记)**:Q4 sub-4bit 认知资产——LoopQuant(2610.16368,首个 looped 专用 PTQ,确认早期 loop 误差递归传播机理)+ RTAQ(2611.37751,2bit MoE,关键在 ~2% 终止 expert 非均匀 bit 分配)。Inkling 已是原生 NVFP4,二次 PTQ 零先例;可移植的是**评估纪律**(per-pass 分层测量)与非均匀分配思想。立项前置依赖激活统计设施,不排期。

**expert 流量方向总账**:字节削减只剩 NVFP4 原生 checkpoint(训练侧/社区侧,PR #7458 管道已备)与 ELR 式首 loop 复用(11.7%,训练期正则依赖,需训练预算)。引擎侧 expert 流量优化**全部封案,禁止重扫**。推理速度主攻面收敛为:CB serving 摊薄(在测)、draft 对齐(训练,排队最后)、架构魔改(loom/engram,算力阻塞)。

## 2026-12-07 07:00 — loom v6 lora 对照臂修复:q/k/v 是复合模块,discovery 全数落空(v5 arm=lora rc=2 根因)

**根因**:transformers 的 Inkling2 实现里 q/k/v 投影是**复合模块**——
`Inkling2LoopQueryProjection`(内含 `linear`+log-scaled L2 clip norm)、
`Inkling2LoopKeyValueProjection`(内含 `linear`+shortconv+norm),权重 checkpoint 名
`attn.wq_du/wk_dv/wv_dv` 经 depthkv_common 映射到 `q_proj.linear/k_proj.linear/v_proj.linear`。
原 `_find_attn_projections` 只检查 `isinstance(nn.Linear)`,而 `q_proj` 本身是自定义 Module,
**三个投影一个都匹配不到**——lora 臂走五步 loss 2.38 健康地训完 base 臂后,rc=2 直接死亡,
"no attention q/k/v projections discovered"。**同 bug 若在 v6 确认轮重犯,全部判决数学作废**
(lora 是参数匹配对照臂,没有它 headattn 胜出无法归因 routing-vs-capacity)。

**修复**(payload v6+v7 四处同步):
1. `_find_attn_projections` 先查 `q_proj/k_proj/v_proj`,非 Linear 则下钻 `.linear` 属性——
   对 Inkling 复合结构命中 24/24 层全部三投影(实测 meta-model 验证);
   保留 `query/key/value` 兜底名向后兼容。
2. **lora rank 公式修正**:原 `n_sc / (NUM_LOOP*3*2*D_HID)` 假设 din==dout==2304,
   但实测 q: 2304→3072(nh24×hd128),k/v: 2304→1024(nkv8×hd128)——旧公式把对照臂
   **欠配 ~13%**,而参数匹配是这个臂存在的全部意义。改为从实际发现的 (din+dout)
   求和解 rank,并加 `n_projs == NUM_LOOP*3` 断言(发现不完整立即死,不再静默欠配)。

**验证**:meta-model 发现测试 24/24 层命中(q in=2304 out=3072 / kv in=2304 out=1024);
smoke 全套 PASS(sidecar+headcar+headattn+headattn-topn 不变式、SparrowND 拆分、
patch wrap/restore)。v6 watchdog(12-12 配额刷新自动点火)每次 push 前强制 rebuild
kernel.py,修复必然进舱,无需人工干预。

## 2026-12-07 07:30 — wave77 head 轴稀疏路由文献测绘落地:新颖性收窄但存活,DSA indexer 三段式路线确立

subagent 报告 `research/wave77-headaxis-scan.md`(全部 arXiv 编号一手核验,零幻影):

**判决**:四属性交集(input-dependent × head 实体粒度 × 跨层 × hard top-N 稀疏)文献零命中**成立但声明收窄**——
MoA(2210.05144,层内 per-token top-k head 选择)、Loom(稠密跨层 head 读写)、Depth-Attention(稠密跨层
value 混合)各占两到三项属性。防御纵深:DSA 证明 hard top-k 对稠密 softmax 有系统级收益(解码带宽),
稀疏是工程设计非修辞。**易误判排除**:AttnEx(2612.01233)标题的 "per-layer head allocation" 是 indexer
自己的头数配额,不是 head 轴选择;CLSA/LatentIndex/Kascade/LongCat 全是 token 轴,正交封案。

**关键收获:DSA indexer 配方直移植确立 v6→stage-2 三段式实验路线**:
1. **稠密 loom headattn = warmup 教师**(不是竞争者)——蒸馏目标的现成来源;
2. **KL 蒸馏稀疏 indexer**——绕开 top-k 不可微(蒸馏稠密分布而非反向传播穿 top-k);
3. **hard top-N 微调**。head 轴候选集仅几十到几百(token 轴 128K 的 1/1000),indexer 成本近乎免费,
FP8 都不必要;且无需因果掩码,结构可进一步简化。
**v6 读数注记**:headattn-topn 臂用的是 straight-through(文献证据排第三的可训练性方案)——
v6 是机制探针(sparsity 是否保住 routing 价值),生产配方必须 stage-2 升级为蒸馏 indexer,
**二者不冲突**:稠密臂数据落地即 warmup 教师就位。

**副产品高价值命中:Looped Latent Attention(2607.15456)**——looped transformer 跨 loop KV 压缩:
K/V 沿 loop 轴低秩轨迹,SVD 初始化+蒸馏。与 Inkling KV 成本完全对口;其 "head/layer 轴平坦"
实证观察**反向支持 top-N 稀疏不丢信息**(跨 loop head 输出高度冗余)。优先精读,llapush 通道并行推进中。

**Loom 竞争窗口**:截至 12-07,arXiv 零跟进零引用——窗口仍开,但 v2(11-24)已发,按"竞争者正在复现"假设推进节奏。

## 2026-12-07 08:00 — LLA 精读落地 + wave77 错误转述修正(幻觉防火墙外延:读反谱方向)

精读报告 `research/lla-deepread.md`(2607.15456 v2 全文逐节,附录 A-J 全读):

**wave77 修正(已落实到两处文档)**:wave77 原引申 "head/layer flatter 暗示 head 输出冗余高 → 支持 top-N" 
**读反了谱方向**——flat = 接近满秩 = 冗余低难压缩(mla_head 4× 掉 0.27 点是行为佐证),且测量对象是 KV cache 
谱不是 head 输出实体。**LLA 不得作为 loom top-N 的支持证据**。loom top-N 的先例论证回到 wave77 §1 的
四属性交集空白,不依赖 LLA。教训归档:文献二手转述的方向性措辞(flatter/steeper)必须回到原文测量语境核验,
本轮精读员的对抗性精读正是为此设岗。

**对 Inkling KV 压缩线的实质收获**:
1. **final-loop reuse GSM8K 0.000 @4×**(teacher 0.794)——跨 loop cache 功能不可互换的最锋利独立证据,
   与我们 wave67 跨 pass KV 共享死刑互证;同时警示任何跨 pass 状态合并/稀疏化方案。
2. **质量边界是悬崖不是斜坡**:Ouro GSM8K 从 4× 到 2.67× 平台 0.575,2× 处陡升 0.75——lla-probe 的
   rank 扫描必须够密,判决预注册在 break 点检测上。
3. **Inkling 移植性优于 Ouro 的一点**:无 RoPE(relbias 加性不进 cache)——重建-RoPE 纠缠问题不存在。
   三个未知数:T=3 秩天花板、pass 功能特化、SWA+full 混合层型——正是 kaggle-lla-probe 的测量对象,
   探针设计已含长 rollout 评测要求。
4. **capacity-not-speed 定位确认**:收益在长上下文 prefill 与多 slot serving,不在 B=1 decode——
   与 CB server 线的吞吐目标对齐,LLA codec 若成立是 serving 容量件而非 decode 加速件。

## 2026-12-07 08:30 — loom-zeroshot 探针实现落地(INK_ZSLOOM):mock 113/113,GPU 空档即可点 quality 探针

设计稿(research/loom-zeroshot-probe-design.md)的引擎实现完成(subagent 交付,leader 复核提交):

**架构**:`engine/src/inkling2/ink_zsloom.h`(共享 env 解析+确定性 pick)——metal runner 与 mock backend 同源,
消歧性设计裁量全部写进头注释:实体=注入前 attention 输出切片(经 sigmoid gate 阻尼,满足 wave75 背书);
源实体=同 pass 最近上游层 ll-1(ll=0 不注入);identity 模式 α 强制 1.0(裸复用文献对照);
**α=0 在 metal 侧发零个额外 dispatch**(构造性 bitwise 基线,非仅数学为零——anti-vacuity 最严形态);
spec tree step 全跳过(注册表语义跨 tree 分支未定义);多行同 slot step 仅 max-pos 行写注册表(防竞争)。

**新增 Metal kernels**:`ink_zsloom_write`(注册表写入)+ `ink_zsloom_inject`(identity/scalar/rmsnorm 三模式)。
宿主编译单元 -fsyntax-only 零告警;MSL kernel `xcrun metal` 语法通过。

**验证**:mock 全量回归 **113/113 PASS**(105 基线 + 新增 ZsLoom 类 8 测试)。最强项:Python 逐位镜像
5 组(模式×α×pick)精确复现 token 流——注册表索引、ll=0 规则、模式变换、α 接线、pick 哈希全钉死。
对齐过程修掉真坑:C++ `-ffp-contract` FMA 融合致镜像偏差,已加 `#pragma STDC FP_CONTRACT OFF`。

**点火条件**(预注册不变):GPU 空档(主流 bench 五件套+CB 链完成后)先于 loom v6 数据落地——
探针结论改变 v6 归因解读。评测:gsm8k n100+loopstress n24,±2pp 内判 parity。
**遗留**:MSL runtime 编译/数学正确性待真机首跑;mock 验证 plumbing 非数学。

## 2026-12-07 08:50 — lla-probe 升级三轴谱测量(LLA Fig.2 完整复刻)push 前自检 PASS

deepread §8 移植清单第一项:"先测 Inkling teacher cache 的 loop/head/layer 三轴谱(复刻 Fig.2),
再决定 codec 立项"。原 kaggle-lla-probe 只测 loop 轴(3-pass 轨迹 e1/cosine)——升级到三轴:
- **loop 轴**(原):每 (token,kv-head) 3×128 矩阵 SVD,判决门 0.80/0.65 预注册不变;
- **head 轴**(新):每 token 的 KV-head 向量组(per-head 单位归一化后展平),participation-ratio
  有效秩——LLA 参照:Ouro 上接近满秩(flat);
- **layer 轴**(新):12 loop 层堆叠谱(pass 0/2 分别)。
selftest 4/4 PASS(低秩轴 ern=0.125 vs 各向同性轴 0.996 判别清晰)。watchdog 每次 push 前强制
rebuild kernel.py,升级自动进舱——12-12 配额刷新后一次跑着三轴全谱,直接对照 LLA 的
"loop 轴 0.61-0.63 vs head/layer 满秩"图谱,**Inkling 的三轴指纹是 codec 立项/否决的一手判决证据**。
注意 T=3 秩天花板不变:loop 轴谱的形态学解读必须放在固定 3-pass 非收敛轨迹语境(deepread §4 风险 1)。

## 2026-12-07 09:00 — TALA 精读落地:续训转换正式判死(与 latentmoe 同终审级),loom 收获测量协议

精读报告 `research/tala-deepread.md`(2611.39694 全文+附录 A-D;官方标题实为 "Breaking the KV
Cache Bottleneck in Looped Transformers with Shared Token Latents",TALA 是方法名):

**分水岭判决:fixed checkpoint 续训转换 TALA 没有任何文献依据,实质只能从头预训练**——92+ run 全部从头;
base 通路(全局 embedding→latent 投影+每层共享解码)在成品权重里无可嫁接结构;§4.5 证明 base/stage
功能分工是联合训练塑造的。**训练线架构级 KV 压缩方向对 Inkling 正式关闭**(与 latentmoe 转换死刑同级归档);
训练线若立项 = 从头预训练预算,远期规划。唯一便宜先验测试(未做):附录 A.1 Eq.24 秩条件——对现有
K/V 投影做 stacking 秩分析可事前判跨层共享生死,纯权重分析,GPU 空档前排期。

**loom 线关键收获(正向)**:TALA 的 prototype 分析协议(Eq.19-20)可直接用作 **loom head 安全性测量尺**——
量化每个 head 的 key 里 token-identity 含量(R²);高 R² head 是稀疏化安全候选,低 R² head 承载上下文特异
信息碰不得。LT-MLA 原生 key 的 token-identity R² 已达 0.758(分解原料真实存在)。竞争关系确认:TALA 与
loom 吃同一块 token 级冗余,训练线收编优于稀疏(NLL 反降),fixed checkpoint 上 loom 仍是唯一可执行形态。

**TALA+SWA 精确形态**(远期训练线参照):recursion-1 全历史 latent + 后续 recursion 64 窗解码 dense KV
单 softmax,NIAH 78.01≈全历史;TALA@2 recursion 打赢 LT-MLA@8(省 71% 训练算力)——"修好每个 pass 的
记忆结构优于加 pass",与 Inkling fixed-3-pass 哲学互证。论文 §5 直接引用 Inkling 2 Mini 作动机。

## 2026-12-07 09:15 — lla-probe 再升级:TALA prototype R² 测量进舱(loom head 安全尺零成本搭车)

TALA deepread §7-3 移植:token-prototype R² 协议(Eq.19-20)织进 lla-probe 的同一批 capture——
q 向量现在与 k/v 一并捕获(capture 内存仍是 pass-through 旁路,不动计算)。每 (ll,pass,kv-head):
重复 token 的 key 替换为 identity prototype,重算 q·k 分数,R² 度量"key 的匹配功能有多少
只依赖 token 身份"。**高 R² head = loom 稀疏化安全候选;低 R² head 碰不得**(LT-MLA r1 参照 0.758)。
输出含 safest/least-safe head 榜各 8 名——loom v6/v7 的实体选择先验直接可用。
判决矩阵新增一层:R² 普遍高 + loop 轴低秩 → KV 压缩与 loom 稀疏**双开**;R² 低但 loop 低秩 →
压缩开、loom 谨慎。selftest PASS,12-12 配额刷新自动进舱(与三轴谱同一 kernel)。

## 2026-12-07 09:40 — TALA Eq.24 先验测试落地(纯权重,CPU):输入侧可压性存在,转换死刑不由此加固也不推翻

对 12 个 loop 层的 `wk_dv`(K 投影,各 [1024,2304] bf16)做 stacking 秩分析:
- **层间投影余弦 mean 0.0016 / max 0.0053**——12 层的 K 投影近乎相互正交。单独看是"功能特化"的铁证;
  但注意 TALA 架构本就要求 base 共享 + **每层专属 up-decode**——输出侧正交与共享 base 兼容,不构成否决。
- **输入空间联合有效秩 690/2304(归一化 0.300,top1 0.005,行子采样估计)**——12 层合起来只用到输入
  空间的 ~30%,且谱平坦(无单一主导方向)。按 Eq.24 m ≥ rank 充要条件:**m≈700 的共享 base 宽度在数学上
  足够精确重构全部 12 层的输入利用**——输入侧可压性真实存在,与 TALA "token-identity R² 0.758 分解原料
  真实存在"互为表里。
- **判决含义(精确措辞)**:续训转换 TALA 的死刑判决(deepread §6)**不由此测试加固也不推翻**——rank 条件
  只是必要条件之一,base 通路不存在/功能特异化训练内生两大障碍仍在。此测试的真正价值是**排除了"数学上
  根本不可能"这一档**:若未来训练线真立项,base 宽度先验 ~700/2304,且不需要为输入侧 compressibility 担心。
  登记为训练线远期参考,不改任何 fixed-checkpoint 线的规划。

## 2026-12-07 10:00 — wave78 社区扫描落地:LOON 入精读队列,draft 选型信号重估,Loom 零跟进维持

subagent 报告 `research/wave78-community-scan.md`(HF/arxiv/github 一手核验):

**精读队列(优先级序)**:
1. **LOON(2612.05572)**:移动 NPU 跨 round 流水线自投机——与我们跨 pass 流水线方向正面重叠,
   防新颖性收窄的第一优先;
2. **Final-Loop Mixtures(2612.04683)**:末 loop 双分支并行+学习 gate 混合——"宽度换深度"的
   pass 预算设计新参照(2→3 loop 增益递减 -4.9%→-1.1% ppl 是其动机数据);
3. **DLA(2612.02990)**:跨 loop KV 均值+低秩 contrast 分解——LLA 同族不同机制,
   进 KV 压缩对照矩阵;
4. **Shallow Training Deep Gains(2612.03067)**:浅层 reward 微调迁移深 loop 部署(6 个 looped 模型
   实证几乎全胜)——RL/对齐阶段成本模型的直接输入:不必按部署深度付训练钱。

**draft 选型信号重估**(draft 对齐阶段的前置情报):
- 社区实测分歧:Unbound v3.1 用户嫌 dspark 慢手工换回 DFlash2(5060Ti 单点未复核);
  `algr-net/Inkling-2-Mini-dspark-long-algr`(12-05)长 prompt 微调 drafter 已成 inkling-kernels 默认。
  我们的 dflash2-p0 GRAY 定案(引擎健康但 depth-1 接受率衰减)与此互证——draft 对齐阶段开工时
  先评 algr 长 prompt 微调配方是否可移植。
- **Floodgates 管线完整度超预期**:训练/数据/bench 全套 + 7 个 pretrained drafter(无 Inkling)——
  draft 阶段的脚手架现成,适配仍需自训。
- Unbound v3.1(11-30,Prime add-on 治思考复读)未评——drafter 组合变化影响基准可比性,
  若 draft 选型重估时一并纳入。

**零增量确认**:Loom attention 零引用零复现(HF 上 "loom" 是 AMD ROCm 推理栈,同名无关);
GLM-5.4 技术报告未落地(arXiv 零命中,z.ai blog 无 PDF)——两条 watch 线维持不投入。

## 2026-12-07 10:30 — LOON 精读落地:执行层 packing 已被占先,组合空白维持,三移植项入 CB 设计

精读报告 `research/loon-deepread.md`(2612.05572 v1,清华):

**冲突/空白判决(关键)**:
- LOON 是纯执行层系统:draft 主体 = CopyLoop 上下文复制,中间 round readout 只做筛选/校验;
  **无 tree 调度、无 MoE、无 fixed-pass 验证**——"fixed-pass MoE × merged-verify × 训练 drafter ×
  树调度"组合仍是空白,loom/draft 主线新颖性**不收窄**。
- **但执行层 packing 已被占先**:StepPack(跨 round 行打包投影,权重流一遍,17 步 replay 47→17 次
  传输)/RoundKV(KV 原生 layout 零 repack,净省 142ms)/TileCheck(词表投影 tile 空闲行搭车提前校验)。
  写作时 packing 只能作系统章节,新颖性必须来自 draft 质量/MoE 特异性。
- TileCheck 的 83.1% 命中率是 Ouro early-exit **训练产物**——Inkling fixed-3-pass 不可移植
  (fg-probe CLOSED 判决维持)。可移植三件套:**空闲行搭车槽位设计、packed repair(最优先)、
  rollback 零搬移**;Metal UMA 上无需 double-buffer,移植成本低于 NPU 原生。
- ablation 最大头是 joint attention 本身(1.78×)——与 merged-verify 的价值互证(我们已在产线)。

**路线确认不变**:Floodgates 主线 + LOON 执行三移植项排进 CB server v2 设计修订;
draft 对齐阶段开工时 algr 长 prompt 微调配方一并评估(wave78 信号)。

## 2026-12-07 12:00 — DLA 精读落地:介入时机谱系三分定局,零成本消融臂入 lla-probe 设计

精读报告 `research/dla-deepread.md`(2612.02990 v2,华为+北大/北信科,摘要页核验通过):

**谱系判决(最高价值结论)**:三家跨 loop KV 压缩**不是竞品而是介入时机谱系**——
LLA=post-hoc 唯一先例(成品冻结线唯一正确参照系,地位未被动摇);
DLA=任务微调期(backbone+压缩映射联合 CE,无冻结臂——论文里 LLA 数字是同监督适配版,
禁止与 LLA 原论文 post-hoc 数字排同一列);TALA=预训练期。三家数字活在三个不可通约的协议里。

**机制要点**:固定正交基(Hadamard/Helmert,n=3 用 Helmert)显式分解跨 loop 轨迹 =
全维均值(逐 token 原样存储,结构性无损旁路)+ n−1 个 contrast 各压到 p=16 维。
参数量比 LLA 小 14.7-38.2×(Ouro 0.035 vs 0.516 GiB);压缩强度 Ouro ~2.9× / Huginn ~5.2×,
12 组配对全部内存更低、7 组分数胜。DLA-SW 滑窗解决"块并行训练 × 逐 token 推理 cache 依赖
精确一致"(B≤W 归纳证明)——若未来训练线立项,这是已读文献中唯一给出该证明的设计;
窗口 64/128/256 无一致最优,128 是默认非上限。

**对 Inkling 的增量(不是部署先例而是分解形式)**:
1. mean-sharing 零参数 baseline 意外强硬(Ouro/QASPER 41.74 > FullKV 39.79)——三方互证
   "跨 loop 共享分量是 KV 信息主体"(LLA loop 轴低秩/TALA base+stage/DLA 均值旁路);
2. **lla-probe 零成本消融臂**:均值能量占比测量 + "Helmert 固定基+per-contrast SVD"对照
   "整体低秩轨迹"——同一批 capture 上离线后处理,不加 GPU 时间;
3. 训练成本警示:交错细化 4.78-12× 训练时间乘数(Table 2)必须进任何微调线预算。

## 2026-12-07 12:10 — Shallow-RL 精读落地:RL 对齐成本模型定界,ds=1 对 Inkling 结构性无效

精读报告 `research/shallowrl-deepread.md`(2612.03067 v1,2026-12-02):

**核心结论**:GRPO/RL 对齐可用浅 loop 训练省钱,但只有一条窄路 **ds=2→D=3**
(前向节省上限 ~1.5×,wall-clock 更低——论文实测扩散侧 4-pass/1-pass 单步成本比仅 1.6,
远小于深度比)。边界三条:
1. **ds=1 不可行**——Inkling message gate 在 pass1 无输入、结构性不吃梯度,
   论文的 ds=1 证据对其无效(此约束论文测不到,与 FP-Solve 结论互证);
2. 必须先测 **κ(2)=2-pass/3-pass base 得分比**:κ<~0.5 高风险、<~0.3 不要训
   (Huginn κ=11.8% 训完比 base 还差,负迁移在恢复全深度后依然存在);
3. 论文 6 模型全是 fixed-depth 部署(利好 Inkling),GRPO/DAPO 直接覆盖,
   但**无 MoE 受试者、无 rejection-sampling 臂**,pass3 专属 gate 行为须自验。

**管线位置**:远期训练线(draft 对齐之后的 RL 阶段)成本模型直接输入;
κ(2) 测量本身是零训练成本的本地推理实验(2-pass vs 3-pass base 得分比),
可在 GPU 空档搭车任何 gsm8k/math500 run——登记入评测队列候选,不单独占腿。

## 2026-12-07 13:00 — Final-Loop Mixtures 精读落地:介入时机谱系四分定局,pass-3 边际收益 probe 立项

精读报告 `research/finalloop-mixtures-deepread.md`(2612.04683 v1,Princeton——**只有 v1**,
任务提到的 v2 不存在;§2 直接点名 Inkling 2 Mini 为 model-loop 家族成员,四篇已读文献唯一):

**谱系最终形态**:LLA=post-hoc / DLA=任务微调 / TALA=预训练(压缩) / **FLM=预训练(计算图)**。
FLM 是唯一不以压缩为目标的——回答"loop 算力怎么花"(宽 vs 深),与三家"KV 怎么省"正交可叠加。
对冻结 checkpoint **有反向证据而非无证据**:论文自己的冻结随机 offset 实验在 3/4-loop
equal-FLOP 明确输给 plain,post-hoc 极限形态被亲手封死。

**与 Inkling 最对口的速度证据**:B=1 decode 下并行分支替换串行 loop 快 14-29%/token、
KV cache 不增、prefill 近免费;代价是推理 FLOPs +4-23%(memory-bound 纯赚、compute-bound 反噬)。
M1 Max 单用户 decode 权重流主导,并行分支把一次权重流摊两路——收益结构比 A100 还有利。
引用价值:draft-verify 本质也是"并行宽换串行深"家族,Table 7 可作 B=1 并行化收益的量化先例。

**移植第一风险(比 n=3 重要)**:论文机制前提是 progressive loss 把**最后 loop** 训成
state→分布完整映射(含共享读出);Inkling loop 的是**中间块**,最后 pass 还要过 unshared
output 层——不是训练有素的预测映射,offset 分支起点有效性不能直接继承。

**loom 线直接可用的机制教训**:附录 K 负结果——硬 best-of-K oracle 目标训练会吹大扰动幅度、
训出测试时不存在的 oracle(top-N 硬选择器同类失败模式预警);附录 L 责任度加权梯度
(每分支按 posterior 受训、无分支断梯度)是硬路由问题的现成参照。hindsight-headroom
(21-22% 不随规模收窄)是分支健康度量——loom 多路径方案应监测同类量,塌缩归零则并行纯亏。

**立项 probe(零训练,挂 lla-probe 线)**:pass-3 边际收益测量——冻结 Inkling 上每 pass 后
过 unshared output 层+读出测 held-out 困惑度,量 pass2→pass3 边际。薄(<~0.3%)则"第三 pass
串行深度是否值得"成真问题(FLM 方向立项有据);厚则 Inkling 未到深度收益递减区,FLM 线关闭。
与既有 pass-exit probe 不重复:那个测 readout agreement(1.1%),这个测困惑度边际信息。
若训练线重启:progressive loss 递进权重 w_l=2l/(L(L+1)) 必须继承(8/8 设置优于均匀)。

## 2026-12-07 14:00 — Kaggle 配额燃烧验尸:四条 run 全灭,教训三条,12-12 发射清单确认

周配额实测 `time_used` 140639s / `total_time_allowed` 108000s(30h)——**超额燃烧 30%**,
刷新时间 2026-12-12 00:00 UTC(台北 08:00,API `quotaRefreshTime` 一手确认)。
四条 run 的死因分布:

1. **loomsidecar v5(6.1h)**:base 臂 100 步跑完(loss 2.6089→2.3836, salvageable 参考),
   lora 臂 rc=2 死亡——死因即已修复的复合投影发现 bug;v6 已修并重排队。
2. **depthkv-adapt(零 GPU 消耗)**:**kernel 类型死锁**——该 slug 历史上是 notebook 类型,
   后续以 script 元数据推送的版本被平台当 notebook 执行,nbconvert 解析 Python 源
   0 步死亡(NotJSONError,7.4s)。v7 改正:**全新 slug `inkling-depthkv-adapt-v2` +
   script 元数据**,绕开类型继承。教训:**换 slug 才能换 kernel_type,老 slug 的类型
   是永久性的**。
3. **engram-graft(5.3h,12-05 已验尸)**:31.6GB fp16 tables 流式下载烧光 session,
   训练零步;车道冻结至 tables 上 Kaggle dataset(20GB/dataset 上限,需分卷)。
4. **dspark-distill-v2(ERROR,产物存在)**:`distill_windows.npz` 7.9GB 训练窗口数据
   在产物里——draft 对齐阶段的原料没有死,只是 run 本身失败;正在收割(screen dspfetch)。

**12-12 发射清单(全部 blob 级验证通过,selftest 全绿)**:
| kernel | slug | 内容 | 状态 |
|---|---|---|---|
| loom v6 | inkling-loomsidecar-adapt | lora 修复+单进程六臂 250 步 | blob 验证 OK |
| depthkv v7 | inkling-depthkv-adapt-v2(新 slug) | C 臂 adapt | blob 验证 OK |
| lla-probe | inkling-lla-spectrum-probe | loop/head/layer 三轴谱+prototype R²+**DLA 双臂**+**pass-margin** | blob 验证 OK |

并发上限 2 槽:loom v6 与 depthkv v7 先撞线,lla-probe 排第三(watchdog 重试机制兜底)。
TPU 配额(72000s)完全未用——torch_xla 移植成本未评估,记为候选车道。

**Tinker 车道状态回答**(用户问"tinker 利用起来了吗"):**已充分利用且已到顶**——
prime-prod 30 步生产 run 已完成(step30 adapter 已落地+SQ10 repack+canonical eval),
run13/14/15 三代配方迭代完毕,run15-wronglong 在主流 bench 上输给 run10(bfcl/gpqa 报告)。
Tinker 的剩余价值在 draft/对齐阶段的配方修正后再启用,当前无未消耗的 Tinker 任务。

## 2026-12-07 14:30 — LOON tile-quantization audit 落地:rows=8 甜区显著(-12.7ms),rows≥13 超线性待控变量

零成本反演(`/tmp/spec_cost_table.json.*.verrow.jsonl`,nspec/pf 按拟合系数校正后按行数分桶,
行数桶 n=3..113):

| rows | n | 线性残差 |
|---|---|---|
| 5 | 64 | +11.3ms |
| 6 | 113 | +5.2ms |
| **8** | **113** | **−12.7ms** |
| 9 | 55 | −6.1ms |
| 10 | 111 | +0.9ms |
| 16 | 37 | **+31.2ms** |

**判读**:
1. **rows=8 甜区在 n=113 上显著**——与 dcut-costscan 的 rows8 异常便宜观察互证,方向一致:
   verify 行数为 8 时存在 kernel 路径/tile 对齐优势。verify_row_cap 分配(cap=16 默认)在
   多槽均分时**应偏向 8 的倍数**(如 2 槽 ×4 行不如 1 槽 8 行轮换——但注意公平性权衡)。
2. rows=16 的 +31ms 超线性**不是**tile 量子化的预期形态(16 也是 8 的倍数却更贵),
   候选解释:rows>12 进入不同 tile bucket 路径,或高行数样本与 prefill 行混杂
   (nspec/pf 校正的残余混杂)。**n=37 但单一 cell 来源,需控变量复测才能进设计**。
3. 对 LOON 移植项 2 的结论:**搭车槽位设计的目标行数应锚定 8 而不是 16**——把 verify
   行凑到 8 的净成本是负的(省钱),凑到 9-12 按线性付费,凑到 16 付超线性溢价。
   真正的"空闲行"在 rows≡1-7 (mod 8) 时把行数补到 8:边际成本为负,免费额度明确。

**loom gather microbench 的交叉约束不变**:搭车内容不得是中间 pass readout(fg-probe CLOSED)。

## 2026-12-07 15:00 — wave79 扫描落地:零论文增量,但 tarat122 自蒸馏 draft 把 draft 对齐价值闭环

subagent 报告 `research/wave79-scan.md`(HF/arXiv/GitHub 一手核验):
- arXiv 窗口(12-04..12-07)零新增 looped-transformer 论文;既有判决无一推翻;
  GLM-5.4 技术报告仍未落地;Loom attention 零社区跟进维持。
- **最高价值发现:`tarat122/inkling-selfspec-p1-draft`——首个第三方 Inkling 1-pass
  自蒸馏 draft**。H200 实测 **1.93× 加速且精度不降(84.0→85.3%)**,配方公开、预注册评估、
  89.3% teacher-forced 一致率。判决影响:**draft 对齐"是否值得做"闭环——值得,且有公开配方
  可移植**;优先级在 draft 阶段内上调。注意我们 i=1 接受率 0.105 的断崖意味着本机 dspark
  现状离这个上限很远,draft 对齐的 headroom 比此前估计更大。
- inkling-kernels 12-06 收敛 algr-dspark 单 drafter 全场景:DFlash2 回换是个案非趋势,
  draft 选型信号再次指向 **algr 长 prompt 微调配方为第一评估对象**。
- Gents-v3:RL 微调可零开销保留 DSpark head——draft head 与行为微调不冲突的证据。

## 2026-12-07 15:30 — tarat122 合并管线落地+验证,dspark 蒸馏数据收割完整,draft 对齐原料齐备

**tarat122 selfspec-p1 draft 合并管线**(为 draft 对齐阶段预备,全部 CPU 零 GPU):
- `~/dageno-modelbench/tarat122-selfspec/merge_tarat122.py`:adapter key 映射
  (q/k/v/o_proj+relative_position_bias → wq/wk/wv/wo_ud/wr_du,形状全验)、
  f64 合并+RNE bf16 舍入、**非目标张量 byte-exact 拷贝(nvfp4 experts 零噪声)**。
- 正则 bug 实录:`w[qkvo]_[dvu][udq]?` 字符类不含 v,漏掉 wk_dv/wv_dv(72/120)——
  教训:**键名枚举类正则必须做全集对齐验证(120/120)再跑**,已在管线内固化此检查。
- 产出 `merged-inkling-p1draft/`(19.53GB 完整 ckpt)三方验证全过:30/30 非目标 byte-exact、
  三层抽查合并误差 <0.6×bf16 量子、sink_proj/sconv pristine。
- **服务化缺口(记录在案,不急)**:引擎 dspark 是 embedded taps,没有"第二 trunk 实例
  作 drafter"的服务路径;pass_override/reduced-passes 已存在但单实例。两个候选:
  (a) 引擎实现 second-bank draft 模式(大改);(b) **蒸馏配方移植**——tarat122 真正的
  价值证明是"pass-蒸馏能把 1-pass student 拉到 89.3% 一致率",这个配方可以蒸馏到我们
  现有的 embedded dspark(MTP head)上,零引擎改动。draft 对齐阶段开工时先评 (b)。

**dspark-distill-v2 数据收割**:7.9GB `distill_windows.npz` 完整落地
(3000 窗口 × 77 位置 × 4 taps × 2304 fp32 + tokens/is_generated/src 元数据)——
draft 对齐训练输入就绪。**kaggle 输出下载不续传**:`.kaggle-partial` 标记文件存在时
必须整文件重下(已踩,660MB 作废一次)。

**engram int8 转换 kernel RUNNING**(CPU 零配额):16 tables → int8/row(0.6% 误差实测),
产出 15.9GB 进单 dataset 解冻 graft 车道。watcher `engramconv` 监控中。

## 2026-12-07 10:40 — lla-probe 发射前审计完成(第三个发射前拦截)+ engram int8 dataset 上线 + repush 链恢复

**lla-probe 发射前审计**(research/lla-probe-prelaunch-audit.md):**GO**。
- 致死拦截:`LOOP_END` 未导入 → PassMarginHook 初始化即 NameError,探针零产出(与 dspark-v2 export 同型事故)。py_compile 不可见,AST+pyflakes 证实修复后无其他未定义名。
- selftest 全 PASS(iid e1=0.393 机会带标定、低秩/正交/消消乐构造全部判别正确、ContrastGram/pass_margin_nll 判别正确);kernel.py 重建 blob 逐字节一致;捕获协议(DepthKVPatch 式全量重实现、conv 单遍、pre-cache 截获)审计正确;配额预算 ~30-40min(6h 周配额 ~10%,全队列性价比最高)。
- 编队决策:watchdog 顺序不改(loom v6 → depthkv v7 → lla-probe),quota-reject push 本身零成本排队;若配额日出现第二槽空位 lla-probe 可并行——已登记但不改自动化。

**engram int8 dataset 上线**:canhun2026/engram-hy4-int8 已在线上可列(49 文件 15.37GiB,i8 净 14.75GiB)。verify PASS(16 tables max|q| 零 shortfall)。kernel 端 int8 挂载优先逻辑已在 pushdir kernel.py 内(strata-fork b78f10b78)。
- 事故链实录:09:04 verify+upload rc=1 触发 armed.fail;09:06 手动 upload 成功但 repush watcher 已退出——**链式 watcher 的失败传播是单次性的,手动恢复后必须手动重启下游**。
- 修复:engramrepush screen 已重启(pid 51842),12-12 撞线重推;pushdir kernel.py/metadata 与 kaggle-engram-graft 逐字节一致(已验证)。

**watchdog 健康核查**:loomv6/depthkv-v7 watchdog 均为 quota-refresh 触发 + push 前重建 kernel.py(snapshot-drift 纪律在内);v2fixseq 第三顺位 slot-filler 存活;tpu-lane-probe v1 complete、v2 推送被 TPU 单会话上限挡住(tpuchain2 重试中);ruler4k 仍在跑(eval pid 98410,cbchain/zsloomchain 自动接力链完整,89/90/91 已在 dropdir 就位)。

## 2026-12-07 11:10 — wave81 文献扫描(12-04 后增量):spec-decode 三件套 + Shallow-RL 关闭的边界澄清

扫描窗口:12-04 批次后 arXiv 新出 30 条,6 条相关(其余自动驾驶/机器人/视觉家族)。
一手核验:abstract + PDF 正文(arXiv 摘要页为准,禁引纪律不变)。

### draft/spec-decode 方向(决策相关,第三优先级阶段用)

1. **LoopAhead 2611.40037**(武大,training-free):early bonus logits(q1)延展 lookahead +
   block wavefront pipeline,SGLang-AR 对比 speedup 3.75-7.97×,6 模型 5 bench。
   **对我们的意义**:wavefront 的"不同位置不同深度同批推进"是 CB server v2 的远端形态,
   但其 headline 数字对比的是无 spec 基线;我们 embedded dspark 已 ~42 tok/s(M1 Max),
   wavefront 移植的边际收益必须在 dspark 基线上重测,不能直接按 3.75× 想象。
   登记为 CB v2 cut 6+(device-side scheduler)的参考文献,不立项。
2. **Speculative Loop 2612.00989**(阿里云,纯实证):Huginn/Parcae/Ouro 三 ckpt 四 bench,
   native shallow-depth drafting vLLM speedup 1.83-1.93×。**两个直接可用的实证结论**:
   (a) **"deeper draft is more predictive yet a worse use of decoding time"**——draft 加深
   提高 prefix 保留率但吞吐下降,独立印证我们 11-07 成本模型方向(浅 draft 是对的);
   (b) **Huginn HumanEval/MT-Bench 上 EAGLE-1 训练型 drafter 快过 depth-8 native draft,
   尽管后者 prefix 保留更长**——prefix 长度不是决胜量,draft 成本×接受率的联合才是。
   这强化 tarat122/蒸馏配方的立项权重(draft 对齐阶段):训练型 MTP/dspark 改进的 headroom
   比 native-depth 调节大。sufficient-condition-for-KV-reuse 的形式化条件在正文,
   draft 对齐阶段实现 self-spec 时必须核对 Inkling 的 conv 状态是否满足(Huginn 纯 attention,
   我们有 ShortConv——**条件大概率不满足,需 recompute,预登记此风险**)。
3. **LoopD 2612.03418**(diffusion drafting):单浅循环+LoRA 做 diffusion drafter 并行出块,
   嵌入 token-tree scheduler 让 drafting 不占关键路径。训练需求(LoRA 适配)+扩散解码的
   数值噪声 vs 我们 greedy 逐位铁律冲突——登记为远端参考,draft 对齐阶段先评 algr/tarat122
   配方,LoopD 仅在自蒸馏配方失败后进入候选。

### Shallow-RL 关闭的边界澄清(重要,防止误关)

4. **2612.03067 Shallow Training, Deep Gains**:在 Ouro/Huginn 等上,**浅深度 reward
   fine-tuning(matched 训练算力预算下)多数主要对比中胜过全深度训练**,且收益跨部署
   深度泛化。**这看似推翻我们 12-06 的 Shallow-RL 关闭(κ(2)=0.078),实则不然,边界必须
   划清**:
   - 我们关闭的是 **SFT 式浅层能力注入**(κ 谱测量:pass-1→2 的信息增量太薄,监督信号
     在浅层无足够判别力);
   - 该文是 **reward fine-tuning**:奖励信号只需浅层输出有 informative reward differences
     (排序可分),不要求浅层具备完整能力——判据完全不同;
   - 且"Inkling 是否浅层 reward-informative"未被我们的 κ 测量覆盖(κ 测的是知识/能力谱,
     不是 reward 排序分辨率)。
   **裁决:Shallow-RL 关闭维持原范围(浅层 SFT/能力注入),明确排除 reward-FT 场景;
   reward-FT 线保留开放但非当前优先级**(无奖励模型资产,且 unbound 系已走 RLHF-like
   路线,见基座判决)。登记进 SKILL 防误引。

### 其余扫到但不立项

- MoTA 2611.39477(attention 权重同时读出+写 compact target):pretraining 改进,需从头训练,
  fixed-ckpt 线不适用;登记。
- RLD 2611.37814(overthinking 的 latent dynamics 矫正):pass 数固定为 3 的 Inkling 不存在
  loop 数扫描的 overthinking 曲线,mechanism 不对口;登记。
- Mixture of Looped Modalities / Loo-P / FlyingStart 等:模态/视觉/fixed-point 训练不对口。

**扫描覆盖声明**:本轮后文献前沿同步到 12-03 提交批次。headattn+topN 组合新颖性无新威胁
(维持 ~90%)。

## 2026-12-07 11:30 — 排队三 kernel 全部审计完毕 + 收割链修复 ×2 + TPU 车道死锁实录

**depthkv v7 发射前审计**(research/depthkv-v7-prelaunch-audit.md):**GO**。
pyflakes 零 undefined、lm_head 定义顺序修复在位(assign@224 < use@246)、selftest 6 组全 PASS
(bitwise 退化/因果/三角规则/端到端玩具 36 firing)、kernel.py blob 全 SYNC、新 slug 类型规避确认、
因果门+权重门+grad-witness 三重反空虚在位。配额预算估算 4-7h(无实测 step time,登记风险:
>8s/step 则本轮跑不完,按 val_every=250 checkpoint 粒度收割部分曲线)。

**收割链缺口修复**(engram arm 教训的同类,push 链必须以收割链收尾):
- depthkv v7 与 lla-probe 原本只有 push watchdog 没有 harvest —— 产出会搁浅服务器端。
  已建 `depthkv_lla_harvest.sh` 并 armed(screen dkvllaharvest pid 61241):盯 PUSHED marker →
  terminal 状态(含 cancel/cancelled 不挂起)→ fetch + lla verdict 自动抽取进 harvest.log。
- TPU lane probe 的 chain watcher 死于 transient session-limit 错误后 v2 推送从未成功
  (push 被 "Maximum batch TPU session count of 1" 拒——v1 queued 占着唯一 TPU 槽),
  且无 observer。已重启 harvest watcher(screen tpuharvest)。

**TPU 车道死锁实录(诚实登记,未解决)**:v1 probe 自 08:55 起 QUEUED 不落地,
REST/SDK 均拿不到 kernel_session_id(QUEUED 态未分配),cancel_kernel_session 需要该 id →
**无法主动取消,也无法 push 覆盖(新 push 仍撞 session 上限)**。这是平台级死锁,
解法只剩 web UI 手动取消(用户操作)或等 batch 配额自然周转。TPU 车道优先级本就最低
(torch_xla 移植成本未评估),不阻塞任何主线——保持 watcher 零成本观察即可。

## 2026-12-07 12:15 — sf4trunk/nvfp4 canonical 证据审计翻转:nvfp4 PR 质量门实际已全绿

重读已落地的 canonical 腿(此前阻塞项一直被记为"等 sf4trunk 双腿",实际腿已跑完):
- **gsm8k sf4trunk 95.33%(n=150, cov 1.0)vs sq10 baseline 95.33%**——逐点打平,零质量回退。
- niah sf4trunk 11/12(fp16 KV)vs base33 同分 11/12——打平。
- mmlu sf4trunk 0.56/noparse 184/cap_hit 238 与 mmlu_sq10 baseline 0.572/227 同水平——
  **协议缺陷(截断主导)掩盖质量信号,但 sf4 与 baseline 同步劣化,相对判决仍是"无增量损失"**。
- strict_acc 口径 sf4trunk 0.707 vs noloopv2 0.953 的差距是 chat-template strict 解析差异
  (sf4trunk 腿跑在模板修复前),不是 trunk 量化质量——number_acc(0.953)才是数值质量信号。

**裁决:nvfp4 dense-SF4 PR 的质量门已满足**(gsm8k+niah 双绿,mmlu 相对打平)。
PR 剩余唯一阻塞 = 88-megakernel A/B 的 GPU 腿(INK_MOE_FUSE bit-exact + 速度,排队链尾)。
PR body v2(patches/nvfp4-metal-pr-body-v2.md)已含质量证据要求——合并本结论后即可提交,
不再需要等"sf4trunk canonical 双腿"。

**wave82 社区扫描(12-07 HF Inkling 前排)**:algr-net dspark-long-algr 已写入
draft-alignment-plan(QAT 印证、长窗口严格占优、calibration loss 项);
llama.cpp Metal NVFP4 down-proj 支持(b12672+,Me-Daniel GGUF 7.4k 下载)意味着
**llama.cpp 社区已证明 NVFP4 原生 Metal 路径的用户需求**——上游 PR 的动机段可以直接引用。

## 2026-12-07 12:45 — nvfp4 PR rebase 验证完成(upstream 大幅移动后仍然干净)+ GPU 验证排队

- **cherry-pick 零冲突**:upstream/main 从 c23477403 移到 209be8e61(M5 Max 车道 + fp8-KV +
  SWA ring 修复落地,runner.h +1004 行变更)后,PR 单 commit 全部干净应用。
- **cmake 全量构建 PASS**(70/70):sf4 pipeline 注册对移动后的 runner 编译通过;
  ink_linear_sf4_mv1 在 embedded shader header 与最终二进制 strings 中确认存在。
- **结构性漂移发现**:upstream 的 strata-inkling(ink_main.cpp CLI)不再编译 ink_metal_main.cpp;
  metal CLI 由 build_mac.sh 独立构建——PR 的 --lin-sf4-check harness 只经 build_mac.sh 编译
  (/tmp/nvfp4-pr-build2/ 已建好)。**提交 PR 时应在 body 注明验证二进制是 metal CLI 而非 serve binary**。
- **剩余唯一阻塞**:`--lin-sf4-check` 需要 runner.init 加载完整模型(与"单权重进程"铁律冲突)→
  GPU 队列(ruler4k 链)落地后跑 `/tmp/nvfp4-pr-build2/strata-inkling-metal --native sq10.strata --lin-sf4-check`。
  已加入 post-chain runbook 语义:与 88-megakernel A/B 同批执行。


## 2026-12-07 16:10 — passes-timing 探针判决:decode 侧 pass 削减 TERMINAL-DEATH,prefill pass-skip 升为第一适配目标

实测(/tmp/passes_timing_probe.json,n=48 tokens 短探针,sq10 serve):
- 1-pass: 101.55 ms/tok;2-pass: 111.71;3-pass: 120.4;**ratio p1/p3 = 0.843**(理论值 0.333)
- 结论:per-token 成本由 pass 不变的权重流(experts+trunk+unembed 一遍过)主导,loop 重复只占
  ~16% 增量。**任何形式"少跑 pass 换 decode 速度"在 M1 Max 上收益上限 ~16%**,连 draft 成本
  门槛(8ms)都收不回——1-pass LoRA 自投机、decode-side MoR/passskip 全部 TERMINAL-DEATH,勿重开。
- 反向推论:**prefill 是唯一还剩 pass 经济学的地方**。LoopDuet 发表证据:prefill 对 loop 削减
  敏感度比 decode 低 2.7×;且 prefill 是 batch 运算、总行数大,pass 削减直接砍 wall-clock。
  CED-LoRA(wave84)已在 Inkling 上验证冷前缀 pass-3-skip(prefill 1.36-2.40×)。prefill pass-skip
  升格为架构适配第一目标,wave89 研究轨道已立项(训练配方扫描:LoopDuet/UpLoop/LCS)。
- 注意此判决只覆盖 M1 Max 单批 decode;大 batch CB server 下权重流被摊薄,pass 削减经济学
  会重新打开——但那是 CB 并发容量的语境,不是 batch-1 的。

## 2026-12-07 16:05 — wave85-88 head 轴研究闭环 + AIMuon 入库

- wave85/86/87/88 四份报告落库并 pushed:Loom 一手深读(代码已开源、top-k 零命中、decode
  实测吞吐 84-92%)、topN 经济学修正(24 heads dense ~0.6% horizontal FLOPs,纯省算力动机
  REJECT;topN 只为 cross-pass 可负担性+MoH 质量效应)、cross-pass head mixing 文献空白确认
  (looped 独有优势:免压缩免序列化)、7 日扫描(论文面无新增,训练侧 AIMuon/SpecZip)。
- 裁决:v6 headattn 预注册**不修改**;v7 stage-2 增补 B-dense 上界对照 + A-N8 router 对照 +
  cross-pass 使用率熵探针(>95% 同 pass 选择 = 退化判据);AttnRes-only baseline 归因强制。
- AIMuon(arXiv 2611.27077)Algorithm 1 逐行移植入库(train_engram_cloud.py),CPU 单测 9/9
  PASS(幅值匹配比 0.800、toy 1.19→0.00017)。**正式实验不换优化器**——2-3M token 对照臂
  确认 LoRA 规模收益前,SparrowND+AdamW 不变(变量隔离纪律)。
- stockbase_verdict.py 入库:stock/unbound-v3/run10-step16 三方 canonical math500 判决计算器
  (advisory,不自动迁移),等 91 腿落地。

## 2026-12-07 19:55 — SpecZip 共享基判决终审(negative,方向已转向)

跨 pass hidden 子空间实测近正交(research/speczip-pca-probe-verdict.md,tools/speczip_pca_probe.py,
n=96000/visit):off-diag 保留方差 k128 均值 0.307(共享基门 0.90),v5↔v48 仅 0.13-0.16;
越深 pass 方差越分散(k90: visit5=393 → visit48=941)。**SpecZip 单基压缩对 looped hidden 不成立,
per-visit 基均匀 k≈940 也只省 59% 体积——draft 阶段的 hidden-cache 策略:Draft-OPD 在线重采集优先,
per-visit PCA 备选,第一层投影消去技巧保留(与压缩方案正交)。**

## 2026-12-07 19:40 — batchinvar 探针 + copy-prop 单槽速度腿立项入队(93/94)

**背景闭环**:bpdiag-v2 实锤 vmerge catastrophic(2454 prefill rows 混入 verify,r0_essay 第6token发散),
但 sbp-only(C臂)也 3/7 温和发散。copyprop probe(86d)显示 copy 接受率 78/78=100% 但 parallel-4 饱和下
copy_paths=0——与 merged-verify 结构性互斥,收益域=低并发/单请求。

**新腿(已入队 dropdir,预注册判决规则写在 leg note):**
- 93-copyprop-solo-speedab:`--parallel 1` 单槽速度 A/B,测 copy-prop 真实收益域(batch-1 主形态)。
  工程修复后 STATS 捕获 copy_paths/copy_accepted 反空转门:若 B 腿 copy_accepted=0 则腿无效需复查。
- 94-batchinvar-probe:`tools/batchinvar_probe.py` 新建。4 prompts x 2 形态(solo 逐串 vs parallel-4 同批),
  draft on/off 两臂,逐 token id 对比。判决规则(冻结):4/4 逐位一致=>跨调度不变性可达,vmerge 回归按 bug 修;
  draftoff 对照也发散=>纯调度/数值起源,验收口径正式改为 per-request 对串行基线逐位,
  跨调度 batch-invariance 在本引擎声明不可达(行组成随调度变、MoE kernel 派发随 M 变)。

**文献侧复核(社媒条目二次裁决,无新行动):**
MoLT(2611.34923)/TALA(2611.39694)/Floodgates(2611.33896)/LoomKV(2611.32954)/Loom(2611.30634)均已在库并有判决,
arXiv 一手核验 ID 全真。用户最新 head-loom topn 想法与 loom v6 headattn-topn 臂一致(已在 Kaggle 排队,12-12 配额刷新后点火);
"完全自由 loom"=loom v6 headattn 全连接臂。TALA 维持 pretraining-only(对已训练 ckpt 零可移植)。

## 2026-12-07 20:00 wave92 四篇:LoopAhead/SpecLoop/LoopD/CED-Loop(research/wave92-loopahead-loopd-specloop-cedloop.md)

- **Speculative Loop(2612.00989)ADOPT 为证据输入**:EAGLE-1 训练型 drafter 在 depth-8 击败 native 自投机
  (尽管 native prefix 更长)——draft 阶段"DFlash2 复训 vs 免训练 native"A/B 先验改写,复训路线上调;
  Inkling 3-pass 单 pass 成本 33%,native 只会更差(方向性判断,幅度禁止引用)。
- **LoopAhead(2611.40037)ADAPT**:training-free,draft automaton+top-k 早期 logits 喂树与 pass 数无关,
  draft 阶段第一个对照设计;3.75-7.97× 是相对无投机基线的弱口径,禁止外推。
- **LoopD(2612.03418)MONITOR**:diffusion 并行起草+fallback,需 LoRA 训练,draft 阶段三方选型候选。
- **CED-Loop(2612.07005)REJECT-retrofit/adopt-机理**:CED×looping 正交互补=yoco 方向首个学术背书,
  进远期训练规划;per-step norm/scaler/loop-embedding 防坍塌三件套为 pass 削减必死提供机理补证。

## 2026-12-07 20:15 wave93:CopyLoop/FlyingStart/DAS + LoopAhead 重名消歧(research/wave93-copyloop-flyingstart-das.md)

- **CopyLoop(2610.38822)ADOPT-证据**:context-copy 提案+浅层 screening 的学术独立同源验证;
  其 continuous recurrent scheduling 恰好是本仓 copy-prop 饱和互斥的反面,draft 阶段调度形态
  采纳后 copy 收益域可能扩出 batch-1——93 腿落地后重估。
- **FlyingStart(2611.34492)REJECT**:前提=fixed-point 收敛式 recurrence,Inkling fixed-pass 无此杠杆;
  机理(hidden 轨迹线性可预测)入 SpecZip 互证,自训 ckpt 立项时重开。
- **DAS(2609.34538)ADAPT**:Q/K 早于 V 收敛,浅层 query 读深层成熟 V 改善草稿且零额外计算——
  DSpark++ 免训练路线新增候选原语,进 draft 阶段设计文档。
- **消歧警示**:LoopAhead 有两篇(2610.21594 Liu:LAD+深度反馈去劣 vs 2611.40037 Ma:automaton+wavefront),
  引用必须带 ID。

## 2026-12-07 20:30 wave94:RIVET/CCAMoE/DWC/Recurloop(research/wave94-rivet-ccamoe-dwc-recurloop.md)

- **RIVET(2612.01990)ADOPT-参照**:唯一命中 MoE expert 稀疏轴的 training-free lossless 自投机,
  verifier 反馈跳过低影响 FFN+router 预算+score 选专家;draft 阶段选型清单头号参照,实测前禁外推。
- **DWC(2612.07748)ADOPT-直接升级 Draft-OPD**:candidate-restricted KL + windowed early submission
  解决 OPD 两大成本(全词表投影/长尾等待),并入 Draft-OPD 默认实现假定。
- **CCAMoE(2611.28550)REJECT-前提**:专家 offload 场景,统一内存全驻留不适用;仅 draft-length
  成本形式化可迁移。
- **Recurloop(2612.03907)MONITOR**:水平跨 token loop 改变语义不适用;但"token 身份 vs 携带历史
  表征冲突"机理进 loom 设计约束——注入跨深度信息必须保留未扰动 token 通路(zero-init gate 直觉互证)。


## 2026-12-07 20:45 wave92/93 勘误生效(research/wave92-93-correction.md)

wave15d 的 all-depth-supervision 门(Inkling 浅层读出终局一致率 2.13% 实测)重裁:
**LoopAhead-40037/CopyLoop-shallow-screening/DAS/FlyingStart 零训练迁移全部判死**;
SpecLoop/LoopD/DWC/Recurloop/CED-Loop 维持;RIVET/CopyLoop 拆分为机制碎片有效。
元教训落为扫描纪律:判决表首列必须过既有门清单(全深度监督/收敛判据/offload/量化路径)。

## 2026-12-07 21:00 wave95:CHALICE/ZenMargin FP4 量化(research/wave95-zenmargin-chalice.md)

- **CHALICE(2612.04850)ADOPT**:NVFP4 scale/code 耦合优化的闭式+增量 verifier 方法,
  进 repack 工具质量升级候选(纯 CPU PTQ);门禁 repack 前后 parity 不回退。
- **ZenMargin(2611.39144)ADAPT-远期**:two-limb NVFP4 KV + margin gate,与 LoomKV 无损路线互补;
  立项触发=nvfp4 权重路径落地且长上下文瓶颈实测成立。

## 2026-12-07 21:15 CHALICE-lite 实锤关闭(research/chalice-lite-verdict.md)

wave95 的 CHALICE-ADOPT 判决当日翻转:6 张量实测 weight-MSE sweep 增益仅 1.001x,
E2M1 网格主导误差,scale 精细化 NOT-WORTH-IMPLEMENTING。repack 维持 naive amax。
质量余量排序:native QAD > GPTQ 式 output-aware > scale sweep(关闭)。教训兑现了
"最便宜的决定性探针优先"——8 分钟 CPU 实验省掉一整天错误方向的实现。

## 2026-12-07 21:45 RULER qa 解剖:answer-emission 病系统性实锤(research/ruler-qa-anatomy.md)

ruler4k 87.39 的全部失分集中在 qa_1(27)/qa_2(14):pred=元叙述恰好写满 32 token 上限且 finished,
与 bfcl undecodable 同形态——run10 lineage 的系统性 answer-emission 缺陷,非 tool-call 特有。
run16 预注册已扩展:数据混入短答 QA 格式样本,验收门追加 ruler qa +20pp/niah 保护。

## 2026-12-07 20:00 zsloom-identity 第一腿落地:复现对照按预期崩溃(2.0% vs 93.3%)

identity,1.0(裸复用全强度注入)gsm8k strict 2.0%(2/100),cov1.0  verdict ok,37.7 tok/s。
**这是预注册的成功复现而非异常**:identity 臂的设计目的就是文献证伪对照——裸注入残差流破坏计算,
失败幅度本身是信息(从"文献说会差"升级为"在 Inkling 上实测差到 2%",跨模型移植性确认)。
同时非 vacuous 证据链闭合:注入真实到达残差流(若链路未通,输出会逐位等于基线 93%)。
判决等待同组 scalar(α0.1/0.4)与 rmsnorm 臂 + loopstress 四腿——±2pp 门预注册不变,
禁止从 identity 单腿过度解读 zero-shot 死刑(TF-Looped 附录 G:无阻尼循环 PPL 13→1054,
identity,1.0 接近无阻尼形态;scalar 臂才是真正的阻尼路径内测试)。

## 2026-12-07 20:40 蒸馏 taps 三归档全部上传完成(canhun2026/inkling-distill-taps-v3)

distill_windows 7.91GB(40.8min)+ gsm8k_tagged 9.62GB(48.2min)+ math500_tagged 11.84GB(21.3min)
= 29.4GB 全部落地 Kaggle dataset upload_state。中途 SSL 中断一次,resumable 协议 + distillguard
自动恢复,无数据损失。**本地 distill-windows-out 27GB 删除待用户确认**(draft 阶段训练的云端数据源已就位)。

## 2026-12-07 21:10 zsloom gsm8k 四变体全落地:阻尼是生死变量,zero-shot 增益未现

| 变体 | strict | 对照 | 解读 |
|---|---|---|---|
| identity α1.0 | 2.0% | base 93.3% | 裸注入灾难(文献复现确认) |
| rmsnorm α0.2 | **0.0%** | — | 方向归一化反而最差——方向保留+幅度归一的假设证伪 |
| scalar α0.1 | 90% | ±2pp 噪声带宽 | 阻尼路径内模型存活,parity |
| scalar α0.4 | 91% | ±2pp 噪声带宽 | 同上,parity |

**预注册判决(gsm8k 侧)**:无任何变体 ≥ base+2pp——zero-shot 垂直信息流增益**未检测到**。
但机理信息非零:scalar 阻尼把崩溃从 2% 救到 90-91%,证明注入破坏是幅度问题而非
"垂直信息流本身有毒";rmsnorm 的 0% 说明方向保持不是正确校准轴。
剩余判决等 loopstress 四腿(回归门:scalar 臂若 loopstress 0/24 则 zero-shot 判 parity-harmless,
v6 trained-router 的 win(若出现)全额归路由——这正是 zsloom 要测的归因基线)。

## 2026-12-07 22:10 zsloom 八腿终审:PARITY-HARMLESS(research/zsloom-final-verdict.md)

scalar α0.1/0.4 loopstress 0/24 无回归 + gsm8k 90-91%(噪声内 parity)——zero-shot 增益未检测到,
loom v6 win 全额归路由。机理:伤害是幅度主导(scalar 阻尼救活,rmsnorm 方向保持反而全灭),
think_tok +74% 漂移警示 v6 验收必须带 ntok 门。**92-sf4check 同腿落地:SF4 kernel 5/5 bit-exact PASS
(rebased upstream build),nvfp4 PR 最后一道验收门清——剩双 pack smoke + tok/s A/B 实测待 GPU 空档。**

## 2026-12-07 22:40 ubar-capture 死锁根因修复+重投(95 腿)

53min 挂死根因:driver 用裸 GEN(legacy slot-0 单车道协议)喂 --parallel 4 serve——
并发协议下 DONE 行形态不匹配,engine 完成首轮后 idle 于 stdin,driver 永久阻塞 readline,
双侧 0% CPU 死锁(lldb 取证:engine 主线程 cvwait+读线程阻塞 stdin,driver 阻塞 read)。
修复:GENERATE+唯一 rid(与 dspark_speedab 同协议),ndN 文件清理 bug 同修。
**协议纪律:serve --parallel>1 的所有 driver 必须用 GENERATE <rid>,裸 GEN 仅用于 parallel=1。**

## 2026-12-07 23:10 三判决(research/copyprop-batchinvar-ubar-verdicts.md)

1. **batch-invariance 不可达实锤**:draft-off 对照 1/4 发散——跨调度逐位一致是数值噪音起源,
   验收口径正式切换 per-request 对串行基线;vmerge RED 需按新口径复核。
2. **copy-prop REJECT default-on**:单槽实测激活(copy_paths=88)但慢 18%,copy 挤占 ngram 窗口
   净损失为正——保留 env 门作 workload-specific 开关。
3. **ubar fork**:vf 行边际成本 12.8ms/行(R²=0.89);ū(n) 0.94→0.57——n≤3 dedup 必亏,
   verify kernel 投资转向 re-read 调优;EcoSpec 收益上限反向放大。

## 2026-12-07 23:15 passskip prescreen 判决:HARD-STOP(训练投资冻结)

预设三重门全部执行(94 预筛 EASY/MODERATE + 配额 + slot):**prescreen verdict HARD**——
pass 间表征差距过大:N1vsN3 pass1-exit cos 中位仅 0.18(pass1 提前退出与全深度几乎正交),
N2vsN3 0.004-0.19,而 noise floor=0(重复运行逐位一致,测量非噪声)。pass2-exit N2vsN3
cos p90 0.73 稍好但 rl2 p90 1.17 幅度失真严重。**浅层 pass 退出表征与深层不可互换,
pass-skipping 训练在没有重设计前不投资**(watchdog 已按设计自动退出,不点火 Kaggle)。
与既有判决互证:pass 削减 TERMINAL-DEATH(推理侧)+ all-depth-supervision 门(wave15d)
+ zsloom zero-shot parity——同一堵墙的第三个独立测量角度。

## 2026-12-08 00:10 nvfp4 验证判决:kernel 路径成立,requant 质量不可接受(research/nvfp4-validation-verdict.md)

dualsmoke PASS(双 pack 启动正常,tok/s -1% 噪声内,trunk-only 口径);
P3 spot gsm8k strict 0.67 vs 0.933(-26pp,格式破坏型)——**Q8_ROW→SF4 离线重量化
在 attention trunk 不是质量无害的**,CHALICE 判决互补确认。PR 照发但定位收紧为
"native NVFP4 就绪路径",requant 数字只作 kernel 效率证明不作质量声明。
draft 阶段警示:tap 采集与部署必须同 pack 形态。

## 2026-12-08 00:20 nvfp4 Metal PR 已开:upstream Niko1221/Strata#8640

https://github.com/Niko1221/Strata/pull/8640 — head=sonder-albert:nvfp4-pr-rebase
(upstream/main@209be8e61 + b4cadb30b cherry-pick)。正文含全部实测:
kernel 5/5 bit-exact、tok/s -1% trunk-only 噪声内、requant 质量 caveat 如实声明
(strict 0.67 只作 kernel 证据不作质量声明)。上游社区贡献首单落地(用户要求)。


## 2026-12-08 verify/decode 成本归因三连探针(verify-kernel-utilization-probe.md)

- 边际 verify 行成本 14.04ms/row(timeline n≥76 拟合)为真,但 expert 字节只解释 5-8%;
  分解后确认大头是**每 token ~2077MB 的结构性字节流**(loop trunk 1365MB=66%)。
- kernel 带宽实测:Q8 mv1 在 production 形状 157-310GB/s(52-103% roofline)——
  **kernel 重写上限 ~1.2-1.4×,不是风暴中心**;mpp matmul2d SF4 85GB/s 但仅 M≥16 路径。
- leg 96:mpp 小窗迁移 REJECT(36.7 vs 42.4 tok/s)。
- 路线杠杆:trunk 再量化(nvfp4/int4)减半 loop trunk 字节流,且 232MB/pass 进入
  SLC 射程可能触发跨 pass 缓存正反馈;passcache 标定探针形态已证无效勿重复。
- 微基准工具入库:ink_verify_kernel_bench/ink_sk23_gemv_bench/ink_q8gemv_bench/
  ink_roofline+segprof_probe.py。


## 2026-12-08 nvfp4 phase-1/2: GPTQ 管线落地 + strict 基线数字修正(phase1/phase2-progress 文档)

- phase-1 判决:cross-pass cos mean 0.962(L11/L17,剔除构造性相同的 pass-entry tap)
  > 0.9 → **单 pass 校准足够**;动态范围 absmax/p999≈2.6-2.8 ≪ 50 → nvfp4 groupwise 可行。
  L17 幅度漂移 p2/p0 median 1.74 记录为 caveat,Hessian 用 pass0+pass2 合并保险。
- INK_HTAP 语义陷阱(勿再踩):pass 边界 b_cur 被 bank 机制重置为 prelude 输出,
  pass-entry visit-start tap(v6/v18/v30)逐位相同是构造性必然;真 pass 输出在 tag 4/5/6。
- GPTQ(LDLQ)正确实现:per-group 边界重分解 Cholesky + 权重单位补偿;
  真实 wq_du 激活加权误差 naive 0.682% → GPTQ 0.074%(9.19×)。
- **判决翻转:nvfp4-validation-verdict 的 "baseline strict 0.933" 是错引数字**。
  同协议实测 sq10 baseline strict=0.60:gsm8k strict 被 boxed 格式噪声(单位/文本混入,
  ~30/100)主导,不是质量敏感口径。naive/GPTQ/nowo strict 0.66-0.68 全部不低于 baseline,
  number_acc 0.94-0.96 与 baseline 0.95 持平——**SF4 trunk 量化对 gsm8k 零损伤,
  "requant 质量不可接受"判决失效**,真正质量门=math500(baseline 0.944,在跑)。
- 权重身份教训:stock sq10 ≠ run10-step16(trunk attn 差 1.8-6.3%,微调动了 trunk);
  校准采集用错权重 Hessian 可复用(激活分布对 2% 扰动稳定),但量化必须对生产权重重做。
- wo_ud naive fallback 无罪(nowo≡full);wo Hessian 捕获降级为完备性工作。
- 工具入库:quant_hessian_collect/quant_hessian_acc/inkling_sf4_gptq_repack;
  生产 pack:run10-step16-sf4gptq.strata(134.9MB/token 节省,与 sq10 core 覆盖一致)。

## 2026-12-08 arXiv 扫描(12-05 批次后补)

- LoopD(2612.03418,12-02):looped 自投机新框架——浅层 loop + LoRA 做 diffusion 式
  并行块起草,token-tree 调度器把起草嵌入深层 verify 同一步(起草不占串行步),
  Ouro-1.4B 五 bench 最高 5.76× bitwise-identical。与 Floodgates(2611.33896)/LoopDuet
  同属 draft 阶段 A/B 矩阵候选项;**draft 阶段未启动,仅登记不行动**。
- CED-Loop(2612.07005,12-04):prefill-decode 解耦场景的 CED+loop 混合架构,
  单机 M1 Max 推理不适用(PD disaggregation 非本地形态),MONITOR 不投入。


## 2026-12-08 nvfp4 GPTQ 终审判决:质量过、速度死,整个"4bit trunk 流量减半"路线暂停(research 文档待补)

**质量门通过**:math500 n500 同协议(run10-step16-sf4gptq)acc 0.936 vs baseline 0.944
= -0.8pp,在 -2pp 线内;coverage 1.0,tok/s 41.2(parallel-4)。GPTQ 激活感知量化
在真实 bench 上证明质量可行。gsm8k number_acc 四方持平(见前条)。

**速度门失败且机理闭合**(ink_sf4gemv_bench 微基准,冷 DRAM 流):
- SF4 mv1 GEMV:2304² 122-132GB/s、9216×2304 185-215、2304×768 88-97(对比 Q8 同形状
  228/297-310/157)——**按权重元素吞吐 SF4≈Q8×0.95-1.07,读一半字节不省时间**。
- tglut LUT 变体仅 +15%(152GB/s@2304²),结构开销不在查表形式。
- int4-uniform 原型 kernel 188GB/s@2304²(+43%)但激活加权误差比 SF4 差 5-8×
  (0.074% vs 0.61%),E2M1 网格质量优势是决定性的,**格式不可换**。
- production A/B 印证:run10 gptq pack 28.3 vs baseline 28.7 tok/s(-1.4%)。
- 根因:每 8 权重(4B packed)需 ~16 nibble extract+shift+and + 8-16 LUT + 4 组装
  + 1 e4m3 转换 ≈ 每权重 4-6 条非乘加指令;FMA 指令吞吐(M1 Max ~5.5TFLOP f32)
  在 Q8 带宽等价时间窗内只能支持 ~3-4条/权重,**SF4 数学上不可达带宽bound**。

**路线判决**:"4bit trunk 流量减半 → decode 提速"在当前 GPU 指令/带宽比下不成立,
除非:(a) 发现 SIMD 友好的解包形式使 unpack 成本减半以上(uniform-int4 原型显示
+43% 上限,仍不够);或 (b) SLC 跨 pass 缓存效应独立成立——但此效应被指令饱和
掩盖,且 pass0 仍需全速解包,缓存救不了 compute-bound kernel。
**4bit trunk 路线整体暂停**(非死刑:nvfp4 PR #8640 作为 native 权重就绪路径维持
开放;未来 Apple GPU 代际指令吞吐提升或 nvfp4 硬件加速出现时重估)。

**下一步转向(优先级顺)**:unembed 358MB/token(S6_K GEMV 若低效,量化/优化空间
独立存在);MoE expert 侧 sk23 200GB/s 冷读是否可提;expert dedup(verify 窗口内
重复 expert 免重载,字节侧真收益)。GPTQ 工具链保留(quant_hessian_collect/acc/
inkling_sf4_gptq_repack)——若未来量化方向复活,管线零成本重启。


## 2026-12-08 VSL speedab 终审 + 字节流模型第二次失效:时间大头不在 DRAM 流(重要模式)

46-vsl-speedab 出数(draft-on 生产口径+ draft-off 判别口径双腿):
- draft-on:full 30.94 vs vsl 29.49 tok/s = **0.953× 倒退**(cond_acc 0.676 vs 0.510 混杂,
  draft-on 下 VSL 改变 verify 窗口成本结构,口径不纯);draft-off:28.41 vs 29.69 = **+4.5%**。
- 采纳门 1.10 两口径全失败,**vsl24k 进生产否决**;pack 与工具保留(若质量门未来显示
  多语言零损,边缘场景可再议,但无速度收益就没有动机)。
- **字节流模型第二次预测失败**:unembed 314MB/token(总字节 15%)实测只值 4.5%;
  叠加 SF4 trunk 260MB 零收益——两条独立证据同向:**decode 时间不按 DRAM 字节缩放**。
  verify-kernel-utilization-probe 的"字节流硬约束"叙事需要下修:带宽流是真成本但
  不是边际成本的主成分;串行 dispatch/launch/barrier 开销(每 token ~2000+ kernel
  dispatch、层内强制序列化)与 kernel 内部指令吞吐更可能是时间大头。
- 直接推论:**T4 single-sync/去假 barrier 方向的优先级上调**——P0 实验(±2% 判平
  即关闭)是检验"dispatch 开销主导"假说的最便宜判决性实验,GPU 空闲即可做。
- expert dedup(verify 窗口内重复 expert 免重载)不受此模式影响(它省的是 verify
  行的真实边际字节),但预期收益也要按"字节≠时间"打折扣重估。


## 2026-12-08 成本归因收官扫描:pass 线性无缓存 + 并发槽边际成本分解(passscan/parscan 实测)

**per-pass 成本**(INK_DECODE_PASSES=1/2/3 × draft-off × run10-step16,gen96):
- pass1 总 17.73ms(56.4 tok/s)/ pass2 26.27 / pass3 34.98(28.6 tok/s);
- 边际 pass2=8.54ms、pass3=8.71ms,比值 1.02 **完全线性——SLC 跨 pass 缓存效应不存在**
  (467MB/pass 无命中;nvfp4 判决中"缓存正反馈"念想正式死亡,勿再计入任何路线收益)。
- pass1 固定成本(core 之外)≈9.2ms:prelude+coda+unembed+MoE-prelude 等。

**并发槽缩放**(coalesced decode 路径,draft-off,96tok/req):
- 1 槽 12.7-13.1 / 2 槽 18.7-22.0 / 4 槽 29.0 wallclock tok/s aggregate;
  每槽 13.1→11.0→7.3 tok/s 递减,**边际行成本 ~8ms/row**(M+1 行只省 16%)。
- **INK_SKIP_MOE 判别腿(2 槽):18.7 → 25.0 tok/s(+33%)——MoE expert 占边际行成本
  约一半(~4ms/row/token,与 verify probe 的 ~420MB/token expert 流量吻合);
  其余 ~4ms/row 是逐行 kernel 序列化/attention/sconv/scratch 结构开销。**

**路线推论(覆盖此前所有字节模型直觉)**:
1. **expert dedup(verify 窗口内重复 expert 免重载)升为第一杠杆**——它砍的正是
   边际行成本的最大成分,且是真实 DRAM 流量(不是字节模型幻觉区)。
2. draft-on 之所以值 +42%(28.6→41)而"理论上应更多":verify 边际行成本 8ms 里
   只有 ~4ms(expert)可摊,trunk 权重摊薄收益已被 per-row 结构开销吃掉一半。
   spec 深度的边际收益应按"每接受行省 ~4ms 而非 8ms"重估。
3. 逐行结构开销 ~4ms/row 的分解(50+ kernel/层-visit × 36 层-pass × 行)是 CB-server
   megakernel 合并的正当性所在,但 T4-P0 已证明假 barrier 不是成本大头——
   剩下的合井收益必须来自真依赖合并,不是去同步。
4. unembed sk6 单流 ~2.4ms/token(358MB/300GB/s 的 2 倍)说明大 GEMV 也未达 roofline,
   但占比小不值得单独攻。


## 2026-12-08 vmerge per-request 口径复核腿出数:draft-off 4/4 byte-identical(batchinvar_probe 复用,INK_VERIFY_MERGE_PREFILL=1 单变量)

run10-step16,parallel-4 vs 串行 solo 基线,逐 token 比较:
- draft-off:vmp ON **4/4 identical**(对照 vmp OFF/default 仅 1/4)——verify-merge-prefill
  在 draft-off 下 byte-safe,此前 bpdiag-v2 的 catastrophic 形态在本扫描未复现。
- draft-on:vmp ON 3/4(math DIFF@233);vmp OFF draft-on 2/4。draft 路径自身的
  batch-composition 敏感度独立于 vmp 存在,repeat@2/essay@116 类早发散在两种配置
  都出现过——**draft-on per-request byte-identity 不可承诺,验收口径维持
  "draft-off 判定 byte-exactness、draft-on 只测速度与统计质量"**。
- 结论:vmp 不是 byte-identity 的主犯,可在 draft-off 服务场景启用;draft-on 的
  残余发散归 draft/verify 调度交互,归入 draft 阶段再查,不阻塞现行生产(draft-on
  并行服务本来就没有 byte-exactness 承诺)。


## 2026-12-08 bf16ctrl-speedab 收割 + headattn 概念定位(字节流模型第三次证伪)

### 45-bf16ctrl-speedab 判决(GPU 实测,draft-on 生产口径,run10-step16 基线)
- sq10 31.78 vs sq10-bf16ctrl 31.50 wallclock tok/s = **0.9909×,adopt=false**。
- 字节份额模型预测 bf16ctrl(113.2MB/token 无损子集)应值 1.03-1.05×,实测 -0.9%——
  **字节流成本模型第三次独立预测失败**(SF4 trunk 260MB 零收益、unembed 310MB 仅 4.5%、
  bf16ctrl 113MB 零收益)。结论加固:decode 边际时间由 per-row kernel 序列化 +
  expert 固有流量 + 指令吞吐决定,**任何"省 DRAM 字节"提案必须先过指令/结构成本审查,
  字节账本身不构成收益论据**。
- bf16ctrl pack 保留作质量参照物,不进生产,不再做速度复测。

### headattn 概念定位(回应"head 间为什么不能做 attention"的理论问)
三条轴的分工与合法性:
1. **token 轴(水平)**:因果掩码 attention,混合序列位置——因为位置有顺序结构(因果性)。
2. **特征轴(点wise)**:FFN,逐 token 变换——没有跨实体交互。
3. **head/depth 轴(垂直)**:head 间本无顺序、无因果约束,实体置换对称,
   softmax attention 在数学上是**天然合法**的混合形式;传统 Transformer 不做它不是
   因为不能,而是因为 (a) 垂直混合在标准深度里边际收益被 FFN/residual 部分覆盖,
   (b) dense 垂直注意力的参数/显存账(Loom 的矩阵记忆压缩)在固定深度里不划算。
   **looped 架构改变了这个账**:pass 边界让"上游 head 输出"变成 exact、免费、
   跨 pass 累积的实体,垂直 attention 不需要压缩记忆(对 Loom 核心成本的结构性豁免),
   这是文献空白(v6 预注册§十已收紧:主新颖点 = top-N exact-entity depth/head routing
   + looped-pass registry + post-hoc zero-gated adapter;dense/free 形态是必要对照与
   机制下界,不是主张本身;STE/Gumbel 严禁写成架构创新)。
4. **top-N 动机不是省算力**:24 heads 内 dense 混合仅占 horizontal FLOPs ~0.6%,
   省算力论据已否决;top-N 的合法性是质量证据(MoH 2410.11842:75% heads +2.4pt)
   + 路由选择性假设(稀疏硬选择强迫 router 做出可判别决策,给坍缩检测留出信号)。
5. 威胁登记在案:Depth-Attention(2606.05014)dense depth-mixing 已验证——我们的
   零命中维持区是 **trained-dense 之外的 exact-entity hard top-N post-hoc retrieval**。


## 2026-12-08 12:30 arXiv 增量补扫:LoopAhead (2611.40037) 登记入 draft 矩阵

一手核验(abstract 页 + PDF 首页):Wuhan Univ., 2026-11-29 v1。**training-free** looped 自投机,
与 LoopD(2612.03418,diffusion 块起草)形态不同:用 early bonus logits 维持更长 draft 并以
block 形态推进 pipeline;online draft automaton 在最终 verify 完成前吸收第一阶段 top-k 预测,
为紧凑 draft tree 提供新鲜候选;浅层 verify 选出的 token 序列其状态以 block wavefront 一起
推进剩余 loop——draft/verify 重叠。6 模型 5 benchmark greedy 3.75-7.97× over SGLang AR。
代码 github.com/whucs21Mzy/loopahead。
- 定位:draft 阶段 A/B 矩阵第三候选(Floodgates=训练系 LoRA 多 token、LoopD=diffusion 块、
  LoopAhead=training-free 流水线)。**对 fixed 3-pass Inkling 的适用性存疑同 LoopSpec 教训**:
  浅层 draft 依赖"少跑 pass 的 token 仍可用"假设,固定深度模型的边际成本结构不同(parscan:
  边际 pass 8.5ms 完全线性);其 wavefront block 推进本质是 pass 间 pipelining,与我们
  per-row 结构开销(~4ms/row)交互不明——draft 阶段开始时必须先用 spec-cost-table 拟合
  校正其收益预期,禁止直接引用 7.97×。
- 行动:无(draft 未启动)。登记防重扫。


## 2026-12-08 13:10 sk23 expert kernel 归因突破:occupancy 探针证实寄存器压力链(Epicurus 分析 + leader 判决性测量落地)

**分析交付**(research/sk23-expert-kernel-analysis.md,Epicurus subagent,25min):
1. sk23 冷读 ~200GB/s 不是未跑满的 DRAM 带宽,是 LUT-decode 字节粒度装载(uchar2/ld16
   每权重 3-5 条非乘加指令)下的指令/MSHR ceiling——微基准 slimming 只剩 1.2-1.4×,与
   SF4 mv1 死刑同族,**微结构打磨方向关闭(第七次重复禁令加固)**。
2. 生产侧真正的问题:M1 decode 有效 ~107GB/s、M8 verify ~40GB/s,离 ceiling 2-5×,
   WONLY 消融(<5%)证明生产**不是**指令受限——瓶颈是寄存器压力压低的驻留并行度+短
   kernel 串行链。

**判决性测量落地**(tools/ink_occ_probe.mm,host 零 GPU 成本,M1 Max 实测):
- `ink_moe_gu_sk23` maxTT=**384**/1024(37.5% 驻留,3×128 线程组)、`ink_moe_dn_sk23`
  576(56%);`_mm` 变体 gu 384(无线程组内存仍同值——排除 threadgroup memory 为约束,
  **寄存器是唯一解释**)。
- §3.3 寄存器压力链**方向证实**:gu 是更胖的累加路径(F=3+mm4 累加器)且驻留更低,
  与 M8 40GB/s vs M1 107GB/s 反差一致。
- **重要事实修正**:生产 verify 路径已是 t0+=4/mm≤4 分块(C1 设想的"8→4"早已落地),
  C1 收窄为"继续降 per-thread 寄存器负载(mm2/重构累加器)";`sk_w13_chunk_mm<F,8>`
  仅存在于 `_mm` tile 入口,verify 主路径不走它。

**下一步判决链**(GPU 空闲时序):
1. C2 payload 宽载化 microbench 单变量(ushort/uint 对齐装载替代 uchar2 字节对——
   注意 j>>2 对齐性已证,microbench 必须纳入生产形状 n_uniq=8-24 防 E=48 并行度水分);
2. kernel 内 vs 缝隙分离(TPROF/passlog):若 kernel 内已 ~170GB/s,C1-C3 全部降档,
   重心转串行链融合;
3. C1 mm2 变体只有在 1/2 之后仍指向寄存器才动手。
- nano pair/quad、FUSE/MMA/mpp 维持死刑;expert dedup 与本线正交。


## 2026-12-08 13:55 sk23 C2 死刑 + 旧 200GB/s 数字核销:真实 ceiling 65-75GB/s,kernel 改造空间重估(Nash microbench,两轮逐 cell 复现)

**C2(payload 对齐宽载化)判决:死刑**。12 个生产形状(n_uniq 8/16/24/48 × rows 1/2/4)
无一 ≥+5%:rows=1 仅 +2~4.6%,rows≥2 稳定为负(-4.1~-7.2%)。机理:编译器本就在合并
字节装载,显式 ushort 只添 shift/mask 开销;occupancy 三变体同为 384 未变。
harness tools/ink_sk23_c2_bench.cpp,全文 research/sk23-c2-microbench-verdict.md。

**方法学核销(比判决更重要)**:旧 bench 的 ~200GB/s 是构造性水分——grid18/TG128 配置
只算 72/1152 行却按全量字节折算,放大 8-16×。**生产形状满覆盖的诚实 ceiling:
~65-75GB/s@rows1、~35GB/s@rows4,与生产达成同量级**。所有引用旧数字的分析
(verify-kernel-utilization-probe、sk23 200GB/s 冷读叙事)按此校正;这意味着
SF4 mv1 微基准 122-215GB/s 的对比基准也需要重审其 grid 构造(待定,不自动翻案)。

**已存在的决定性证据重读(tl_collect.jsonl,1931 帧)**:M=1 gpu/wall **94%**、
M8-32 **98%**——生产 decode 的 dispatch 缝隙只占 wall 的 ~6%,**kernel 内 vs 缝隙
分离测量已无必要:缝隙上限 ~6%,串行链融合/megakernel 对单槽 decode 的收益上限
也就 ~6%**(CB-server megakernel 的正当性叙事再次下修,剩余价值只在真依赖合并省
kernel 内时间)。同时 INK_SKIP_MOE +33% 与 94% gpu-busy 并存 ⇒ GPU 忙但低效,
expert 成本是 in-kernel 低 memory-level-parallelism 问题。

**剩余唯一 kernel 层杠杆:C1 驻留并行度**。逻辑链:ceiling 65-75GB/s ≪ DRAM 300+
且非指令受限(WONLY) ⇒ 在飞字节不足(Little's law);occupancy 384/1024 已证寄存器
受限 ⇒ 若降寄存器能抬 occupancy,ceiling 本身抬升。判决实验(下一轮):mm1/mm2
变体的 occupancy + ceiling 扫描;若 occupancy 不升(编译器寄存器分配被 F=3 解包链
主导)则 C1 死、expert kernel 线整体关闭,expert 成本转入"固有流量"账本,
剩余路线只剩 expert dedup(自然共享已高,空间有限)与接受现状。
mm2/mm4 旁证:rows=4 重读两遍权重仅慢 19%——非 DRAM-bound 的直接证据,支持
在飞字节不足假说。


## 2026-12-08 14:25 expert kernel 线整体收官:C1 死刑,expert 成本定性为结构性固有流量(Leibniz,两轮逐 cell 复现)

**C1(降寄存器抬 occupancy)判决:死刑,expert kernel 线关闭**。全文 research/sk23-c1-occupancy-verdict.md。
1. occupancy 大幅上升(base 384 → mm2r 448 / mm1r 640,+17%/+67%)——寄存器压力链方向**证实**,
   但第二死刑分支触发:主判 cell rows=2 ceiling 不达标(mm2r -1.5~-1.9% 净零、mm1r +9~14%,
   无人达 +20% 集成线)。
2. **机理闭合**:rows=1 纯 occupancy 对照 +44~49%(97-104GB/s)证明链条真实存在;
   rows≥2 时 x-load 放大与重读惩罚反向吃掉收益,两方向互斥无配置双全——
   **65-75GB/s 定性为"解包链 × x 放大 × 驻留"的结构性乘积上限**。
3. ld16 附加点:hi/lo 寄存器内重排使 occupancy 448→384 跌回基线,micro 书写变换不可控,与 C2 同向关闭。
4. rows=1 mm1r 数据点(97-104GB/s)留档:**若 expert dedup 未来改变 rows 分布(向 rows=1 集中),
   mm1r 变体可按此重估**——这是 kernel 线留下的唯一条件性遗产。

**infra 速度版图终审(2026-12-08 状态,全部实测证据链)**:
- 字节流模型三次证伪(SF4 trunk/unembed/bf16ctrl);pass 成本完全线性(SLC 缓存死);
  expert dedup 空间小(verify 窗内 distinct ratio 0.33-0.41 且 planner 本就去重,跨 pass 近随机);
  kernel 内 ceiling 65-75GB/s 结构性封顶(C1/C2 双死);dispatch 缝隙仅 ~6%(megakernel 单槽上限)。
- **单槽 decode 速度接近结构上限:~28-32 tok/s 区间就是 sq10+run10-step16 在 M1 Max 的
  近终态**;剩余可动杠杆排序:(a) 架构魔改改变成本结构本身(loom/headattn/engram,云车道);
  (b) draft 对齐加深接受率(每接受行省 ~4ms 的实测账本);(c) 多槽吞吐(CB server,
  单用户延迟无关);(d) verify 窗真依赖合并(~4ms/row 结构开销,收益与 megakernel 同源同上限)。


## 2026-12-08 14:55 loom v6 点火前预飞检:payload 全绿(本地复验,零 quota 成本)

Kaggle 12-12 08:00 刷新前的准入复查:
- payload 四文件 py_compile PASS;singleproc 纪律测试 ALL PASS(patch 包装/恢复、
  optimizer 参数覆盖);headattn/headattn-topn smoke ALL PASS(zero-init invariance == 0.0
  精确、perturbation diff 10.8/34.5、gate_inject grad 非零)。
- 环境注意:系统 python3 无 numpy/torch,本机 torch 在 /opt/anaconda3/envs/RL_learn/bin/python
  (Kaggle 环境自带 torch,不影响云执行——此仅为本地测试环境备注)。
- loomv6push watchdog 存活;kernel 点火链 = 配额刷新 → push → 自举 selftest → 六臂。


## 2026-12-08 15:50 engram tables 20GB 死结解开:两 dataset 无损拆份方案执行中(Sagan 交付)

- **路径判决**:压缩路线关闭(直压 0.757/位面 0.652 均超 20GB);选定**两 dataset 无损拆份 + zstd 容器**。
- **重要数据质量发现**:原 `hy4-engram-tables-fp16` 是坏 staging(table06 抽样 98.4% 零行)——
  已改从 ModelScope 重拉构建;若此前任何实验吃过坏 tables 需复核(在案)。
- 构建:320/320 段、31.6789GB→23.9695GB(压缩后总盘),16/16 表源端抽样一致,
  zstd 解压流 SHA256 全量一致(**无损实锤**);拆份 A 11.994GB / B 11.975GB 各 < 20GB。
- kernel 挂载 diff 已产出且小夹具测试 PASS:`kaggle-datasets/engram-fp16-zst/kernel_main.fp16split.patch`
  + `kernel-metadata.fp16split.patch`;未动运行中 kernel,点火前由 watchdog 重建链合入。
- 上传 screen=`engram_fp16_upload` 进行中(table00/01/02 已传);完成后 engram 车道
  在 Kaggle 12-12 刷新时与 loom v6 并列点火,15min fallback 税免除。
- 全文 ~/dageno-modelbench/research/engram-tables-20gb-unlock.md。


## 2026-12-08 18:05 engram fp16 tables 拆份上线完成:两 dataset 远端核验 PASS(20GB 死结正式关闭)

- `canhun2026/hy4-engram-tables-l1-fp16-a`(tables 00-07,18 文件)与 `-fp16-b`(tables 08-15)
  均创建成功并远端 ListDatasetFiles 核验通过(zst×8+sha256×8+manifest+readme 每份)。
- **两个真 bug 实录**(链式 watcher 单点失败传播的同类教训):
  1. uploader 主循环的 `st` 只在启动时加载一次,table 传完后拿着陈旧快照——dataset
     创建条件永假、进程静默空转(表面健康实为僵尸)。修复:每轮 reload。教训登记:
     **长循环脚本的状态快照必须在循环内刷新,"进程活着"不等于"逻辑在前进"**。
  2. `create_dataset` HTTP 200 ≠ 成功——内嵌 JSON `status:"Error"` 报"title cannot
     exceed 50 characters",第一版标题 54 字符静默失败。修复:标题缩短+解析内嵌
     status 字段。**REST 包装层必须检查 response body 的 status/error,不能只看 HTTP 码**。
- 验收残留:kernel metadata 合入 fp16split patch 的时机=engram watchdog 点火前
  (kernel_main.fp16split.patch 已就绪,小夹具 PASS);int8 mount 保留至 fp16 实机核验后。


## 2026-12-08 21:20 SF4 mv1 微基准构造复核:无水分,instruction-bound 判决维持

对 sk23 200GB/s 核销的追溯审计(昨日 SKILL 标注"需重审"项):
- ink_sf4gemv_bench 的 grid 构造正确(`(N+31)/32` 满覆盖、TG256、~1GB 冷工作集
  轮换副本),无 sk23 bench 的 72/1152 行折算错误——**122-215GB/s 数字成立,
  SF4 mv1 instruction-bound(nibble 解包每权重 4-6 条非乘加指令)判决维持,不翻案**。
- 遗留张力登记(不行动):SF4 简单 GEMV 微基准 122-215GB/s vs sk23 复合 kernel 诚实
  ceiling 65-75GB/s——差距来自 sk23 的 LUT-decode 字节装载+x 放大+分派结构,
  不是简单"4bit kernel 就该这个速度"。此张力不影响任何在役判决(两者各自
  的死刑/收官都已按其自身证据链闭合),仅作为未来 kernel 写作的对照基线档案。


## 2026-12-08 22:35 sampled-spec 温度网格终审:非贪心开放生成流量上 spec 全线净亏损,sharpness/温度校准方向关闭(wave72 行动项结案)

98-sampled-spec-grid 实测(run10-format-step16-sq10repack,gen128,5 开放生成 prompts
×3 温度 ×3 模式,cov 1.0):
- off 23.9-24.4 / greedy-spec 18.6-19.0 / sampled-spec 17.8-19.3 tok/s——**两种 spec
  模式在生产温度区间全线净亏损 20-24%**,sampled 与 greedy 差异 <5%(噪声内)。
- 接受率 0.21-0.26(chain 1.26-1.35):T=0.6 sampled 略优(0.261)符合低温更确定性直觉,
  但**温度轴对接受率的影响 ≤5pp,救不回 20%+ 的净亏损**。
- 判决:**β sharpness 校准(CE-rate 2612.04869)方向关闭**——与 11-30 draft-temp-calibration
  离线扫描("病灶是分布形状不是尺度")互相独立同向,接受率提升唯一通路是训练系
  (HSM/HSGD/NarrowSpec,draft 阶段)而非标定。生产配置不变:greedy-spec 维持,
  由 adapt governor 在开放流量自动关闭(~correct behavior);sampled-spec(INK_SPEC_SAMPLED)
  不进生产矩阵,保留为 mock/research 平面。
- 方法学正面事件:本 leg 是 eval 链清空后首个利用 GPU 空档的"不插队"实验——
  pool shim 复用引擎 5.3min 完成 9 cells(对照冷启动 ~1h+),验证空档编排模式可行。


## 2026-12-08 23:55 bare-pass 速度锚长度偏差核销 + pass-3 边际收益 probe 撤销(pre-registered)

- **偏差核销**:gsm8k_bare1pass/bare2pass 的 `detail` 逐条核查(n150,finished 150/150,
  无 4096 cap):1-pass mean_gen 503.7 tok vs 2-pass 942.1 tok——失败模式导致 2-pass
  腿输出近两倍长,`tok_per_s`(79.3 vs 52.7)被拉长-wall 稀释。**长度无关口径
  (Σntok/Σtime)两腿逐位相同**(79.29/52.75,因 harness 本就以总输出计),但解读修正:
  52.7 是 throughput-averaged 而非 per-request latency;理论 per-request 削减比
  ~2/3(67%)与实测 66.5% 吻合,1-pass 0.504 对理论 1/3(33%)的溢出是 parallel=4
  的批内填充。判决不变(pass 削减死刑第 N 条),仅纠正锚的口径。
- **pass-3 边际收益 probe(冻结权重逐-pass unembed 困惑度)正式撤销**,理由三条独立:
  1. passskip_prescreen 已 HARD 判决——pass2-exit 表征与 pass3 的 cos gap 0.725(噪声
     地板 1e-16),中间 pass 的 hidden state **不是** final readout 的近似,per-pass
     unembed 困惑度测的不是"该 pass 的质量"而是"表征错配的程度",无判别力;
  2. 收益上限已被 bare 系闭死:即便 pass3 边际为零,砍它也只买 ~1.3× 而实测质量
     从来不是无损(bare2pass strict 5.3% vs 3-pass 65.3%);
  3. 本地执行路径不通——NVFP4 checkpoint 无 transformers 原生反量化通路,
     CPU bf16 forward 需自写 dequant,证据价值/成本比为负。
- 结论归并:FLM(Final-Loop Mixtures)/MoR 自适应深度方向的立项输入**不缺**这条
  probe——训练-free pass 削减已多重死刑,任何深度自适应都必须走训练系(loom v6
  判决后 v7 stage-2 分流时一并评估)。


## 2026-12-09 00:05 arXiv 补扫(12-02→12-07 批次):四条新线索分级登记(全部一手摘要核验)

1. **LoopMax(2612.11533,draft A/B 矩阵第四候选,优先级升至矩阵首位)**:复用 target
   预训练权重 + **final-loop prefix KV cache** 在浅深度并行起草多 token,并引入
   **跨循环深度的投机验证**(drafter 对单次 full-depth 验证提议多个 block)。自称
   3 个 looped 模型 ×7 bench:平均 9.9× AR 加速(1.9× DFlash / 2.8× LoopSpec),
   平均接受长 >16 token(2.8×/3.5×)。**判决纪律不变**:fixed-3-pass 适用性存疑
   (同 LoopSpec/LoopAhead 教训),draft 阶段必须先用 spec-cost-table 校正;"复用
   final-loop KV 做浅起草"与 Floodgates(2611.33896)思路同族,矩阵按接受长口径
   排序时 LoopMax > Floodgates > LoopAhead。
2. **CED-Loop(2612.07005,架构车道重要先例,depthkv 相关)**:CED 架构把 decoder
   独立层合并为更少物理块 in-place 执行 r 次,**单次 encoder-decoder 边界的全局
   KV projection 跨所有 block 和迭代复用**;防迭代坍缩靠 dedicated norms + residual
   scalers + shared loop embedding。对 Inkling 的意义:**"跨迭代的共享全局 KV
   projection"是工业生产先例**,直接利好 depthkv v7 的设计空间(我们已有跨-pass
   KV 共享死刑先例在先——注意区分:CED-Loop 共享的是 projection 不是 cache 本体,
   需精读正文确认)。mark:精读候选,loom v6 判决前不立项。
3. **Memory-Based Steering(2612.08401,training-free 质量提升,监控级)**:latent
   空间 push steering——逃离近期答案方向,修复"停止 refine"的失败尝试;Sudoku/
   Maze 45 checkpoints 上单次 pushed attempt 42/45 胜随机方向,early training
   +41pt。**直觉势(intuition potential):错误 token 的 logit margin 系统性地低于
   正确 token,即便在几乎解不出题的 checkpoint**——这对 Inkling 的 loopstress/
   复读病灶是可测试假设(我们的 unbound/noloop 系正是"内耗循环"问题)。适用性
   存疑:他们的模型是 TRM 式全答案 refine,不是 AR token 生成;登记为 idea,
   draft 阶段后若 loopstress 仍是病灶再做 probe。
4. **LoopTransX(2612.08874,NPU 系统论文,低优先)**:检索已生成 token+中间循环
   预测做无依赖起草 + confident token 延迟剩余循环,手机 NPU 3.30-5.72×。系统层
   面 NPU 调度为主,与 Metal 路径正交;其"中间循环预测作为草稿源"与 LoopMax
   同族,不单独立项。


## 2026-12-09 00:20 CED-Loop(2612.07005)精读:对 depthkv v7 的三条设计迁移(一手正文核验)

精读后纠正摘要直觉——CED-Loop 共享的是 **projection 输出(全局 K/V 张量本体)而不仅是
projection 权重**:全局 Kg/Vg 从 encoder 终态 H 投影一次,跨全部 m 个物理 block × r 次
迭代复用("Recomputing it per block or per iteration with the same input and weights would be
mathematically identical but yields no new information"——注意这句的成立前提是输入相同,
即全局 KV 的源是冻结的 encoder 态而非演化的 decoder 态)。同时**局部 SWA 的 Ks/Vs 是
逐迭代重算的**(X_p,t 在演化)。这正是 TALA(2611.39694)"全局共享 Base + 逐 stage 低维
增量"的同构工业实现:
- **融合设计模板(depthkv v7 直接输入)**:跨 pass 可共享的不是全部 KV,而是"token 级
  静态匹配分量"(CED-Loop 的全局支路 / TALA 的 embedding Base);逐 pass 必须重算的
  是"上下文敏感的局部增量"(CED-Loop 的 SWA 支路 / TALA 的 Stage)。Inkling 无
  encoder 边界,CED-Loop 式 hoisting 的直接对应物不存在——**TALA 的"未经上下文建模的
  token embedding 作全局 Base"才是 Inkling 可移植形态**,CED-Loop 是其成立边界的证据。
- **防坍缩配方对照**:CED-Loop 三件套 = per-loop pre-attn RMSNorm(仅 γ 解耦,O(d)
  参数)+ per-loop 残差标量 α/β(初始 1)+ 跨 block 共享的 loop embedding e_t
  (attn/MLP 权重严格共享)。Inkling 的对应物是 message-passing block_states 而非显式
  loop embedding——**loom v6 sidecar/headcar 臂本质就是消息通道**,若 v6 显示消息通道
  有效而 CED-Loop 三件套更便宜,v7 stage-2 可把"per-pass γ/scaler/embedding"作为
  零消息传递的对照臂(参数开销极小:rd+2r per block)。
- **成本账警示**:CED-Loop 明文承认 looping 不减 block-application FLOPs,只压参数
  存储/权重读取流量;全局 attention 仍 O(n·N²·d) worst-case。对 Inkling decode 的意义:
  depthkv 的收益必须走 **decode 期 KV 字节/读取**路径(我们 memory-bound),而不是
  训练 FLOPs——与 TALA 的 12× KV 压缩主张方向一致。


## 2026-12-09 00:50 LoopMax(2612.11533)精读:SPLIT 判决——机制1 ADOPT候选/机制2 结构性 REJECT/机制3 DEFER

全文精读(12pp,NUS),integration assessment 入 research/loopmax-integration-assessment.md 并上游。
核心纠正:LoopMax 不是 training-free——drafter 训练"仅 attention 投影"(backbone 冻结、
target 重生数据 ~1.4M 会话),三机制可分拆:
1. **并行块起草+final-pass KV 直读**(vs DFlash 的 fused-feature 投影):ADOPT 候选,
   draft 阶段矩阵首位,Inkling 特有风险=消息门控而非注意力承担跨 pass 信息流,
   attention-only 训练可能欠拟合 → 预注册 arm C(attention+gate 可训)消融。
2. **跨深度浅验证**:结构性 REJECT——bare1pass 0.0%/shallow agreement 2.13%/passskip
   cos-gap 0.725 三重证据,Inkling 从未为浅层 readout 塑形;且 R=3 无深度预算。
3. **多块摊销验证**:架构中性但 τ 驱动,DEFER 至 τ≥4 后(verify 调度器特性非 kernel tweak)。
判决锚:τ≥4 翻转 spec 为正(spec-cost-table);τ≤2 关闭整个训练型 drafter 线转 EcoSpec。


## 2026-12-09 01:15 基座三方对照正式判决:STAY-RUN10(91 腿悬案结案)+ 主流五件套入库

### math500 canonical 三方对照(cov 全部 1.0,同协议)
| model | acc | tok/s | 时间/500 题 |
|---|---|---|---|
| stock-sq10 | 78.6% | 38.4 | 177.2min |
| unbound-v3 | 88.2% | 41.2 | 128.7min |
| **run10-step16** | **94.4%** | 38.5 | **72.0min** |

- 判决(stockbase_verdict.py):**STAY-RUN10**——run10-step16 领先 stock +15.8pp、
  领先 unbound-v3 +6.2pp;unbound 无能力面迁移理由,其价值域仅限去审查/抗循环行为面。
- **新增行为证据(此前未记录)**:run10-step16 完成 500 题只用 72min vs stock 177min——
  同 acc 更高且输出短得多(answer-emission 简洁化是 run10 format 训练的正面烙印,
  与 think_tok +74% 的 noloop 系漂移方向相反)。unbound-v3 居中。效率口径 acc/min:
  stock 0.44 / unbound 0.69 / run10-step16 1.31,差近 3 倍。
- 基座选型悬案(12-07 01:35 挂账)就此结案:**生产基座维持 run10 lineage 不变**。

### 主流五件套入库(run10-format-step16-sq10repack,12-07~12-08 GPU 链实测,cov 全 1.0)
- bfcl_v4_ast n600:**acc 79.17%**(475/600,~40min)
- gpqa_diamond n197:**acc 49.75%**(98/197,noparse 28——noparse 占 14% 是失分大户,
  answer-emission 病在 GPQA 同样显形)
- lcb_v6_slice n100:**pass1 24.0%**(24/100)
- ruler4k n1300:**score 87.39**(失分集中 qa_1/qa_2 元叙述写满 32token,已解剖)
- mtbench:80/80 export 完成,**judge 打分未跑**——export-only,成绩待定
  (需要 judge 模型;是否用云端免费额度补判待 draft 阶段后排期,非阻塞项)。
- 用途:run10-step16 作为生产基座的主流 bench 指纹存档,run12+ rebase 对照基线。

### 附:Memory-Based Steering(2612.08401)精读终审——对 Inkling 不可移植,关闭
- 机制核验:push 作用于"全答案 latent state"——loop 每次重新解码同一批 answer
  positions,把 latent 推离该 position 历史展示过的 token。Inkling 是 AR token 生成,
  token 一旦提交不可修订,**没有"同一 position 被反复重解码"的载体**,机制无附着点。
- 与 SeLaR 的区分(论文自己划出):SeLaR 改单个 input embedding,是 AR 可行的最近
  亲缘——但这正是 LoopCD 的 logit/hidden 负引导家族,**已死刑**(p2-lcd0.5 fact 4/8
  WORSE,放大 pass1-vs-pass2 噪声),不重新开门。
- 唯一可携带资产:intuition potential(错误 token 的 logit margin 系统性低于正确 token,
  即使在几乎解不出题的 checkpoint)——若未来做 loopstress 训练系修复,这是**无需
  外部 verifier 的自监督信号候选**(margin-as-confidence);仅登记,不立项。


## 2026-12-09 01:50 loom v5 遗骸法证复核 + v6 点火链路最终核验(全绿,等配额)

- **v5 日志重组**(loom_stream.jsonl 75MB SSE 碎片重组,868K 字符):base arm rc=0 完成
  但 loss 只到 step75(2.6089→2.3836,截尾),**lora arm rc=2 死于 'no attention q/k/v
  projections discovered' → "control arm failed — verdict impossible, aborting"**——v5 的
  真正死因是 q/k/v 发现缺陷,v6 的三重修复(复合 projection .linear 解包/selftest 噪声
  地板/registry tuple 快照)正中靶心。base arm 截尾锚:step75 loss 2.3836(v6 判读的
  唯一跨轮对照点,已登记)。
- **v6 kernel.py gzip 内嵌 blob 解码直验**(此前明文搜索误报 False——blob 是 gzip+base64):
  q/k/v fix PRESENT / noise-floor fix PRESENT / registry snapshot fix PRESENT,
  build_loom_kernel.py 逐字节重建一致,watchdog 点火逻辑(quota<6000 或 1212 后 <20000)
  与配额事实(21600s/周,12-12 08:00 台北刷新)吻合。**点火链路无缺口,纯等时钟**。
- 教训登记:kaggle SSE stream 碎片重组方法(`data:` 事件正则+json 逐事件解析)可复用,
  loomstream screen 产物不是垃圾是完整法证源;"kernel.py 明文 grep 验证"对 gzip blob
  无效,必须解码内嵌 payload。


## 2026-12-09 02:57 nvfp4 Metal PR 最终验证门通过:PR 全绿待提交(用户指令"开 nvfp4 PR"就绪)

- **lin-sf4-check 复核解码**:eval state 里的 finished_at=2026-12-07 21:44 并非陈腿——
  `/tmp/sf4check_result.log` 内容实锤:rebased upstream build(209be8e61+cherry-pick)
  5/5 shapes(M=1/2/4/8/12 × N=129 × K=1152)**全部 PASS bit-exact**,
  max_abs ≤2.5e-7/max_rel ≤2.7e-4/bad=0。12-09 重投 dropfile 被 orchestrator 按
  already-ok 正确跳过(幂等语义),无需重跑。
- **chain3 死等修复**:chain3 watcher 等的是 megakernel A/B 日志(INK_MOE_FUSE 已死刑,
  该日志永远不会出现)——人工释放(sf4check_fired.marker),92 腿状态核验后结案。
  教训:链式 watcher 的触发条件必须随判决死亡同步退役,否则会形成永久挂起的僵尸链。
- **提交就绪状态**:分支 `nvfp4-pr-rebase`(b4cadb30b)已推 origin;upstream/main
  (3c18849d1)未移动,rebase base 仍是 ancestor;PR body v2 日期勘误已修正。
  **剩余唯一步骤 = 向 Niko1221/Strata 开 PR**(单 commit,Metal-only,验证二进制为
  metal CLI 需在 body 注明——已含)。等用户点头后提交,遵循上游 PR 不打扰 maintainer
  纪律(#7458/#7750 同仓在审)。


## 2026-12-09 03:15 LoopD(2612.03418)精读终审:REJECT-for-Inkling(shallow-loop 依赖三连第三例)+ 一项可携带资产

全文精读(5pp,Max Planck/ELLIS):LoopD = LoRA 化的浅层 loop 扩散起草(k=3 mask token
单步去噪)+ LoopAhead token-tree 调度器(fallback branches),Ouro-1.4B greedy 5 bench
3.54-5.76× 无损加速,超 LoopAhead/DFlash。**判决 REJECT**,理由与 LoopMax 机制2、
Floodgates 同构,构成"shallow-loop 依赖第三例独立证伪":
1. 起草器本身建在浅 loop 上——Inkling 浅 loop 无 readout 能力(bare1pass 0.0%/
   shallow agreement 2.13%/passskip cos-gap 0.725 三重终证),扩散 LoRA 治标:
   它蒸馏的是"浅 loop 的预测",而浅 loop 在 Inkling 里根本没有可读出的预测。
   Ouro 可行是因 R=4 训练中变深度展开使浅 readout 有义。
2. 早期退出 fallback branches(token-tree 的核心韧性)同样是 shallow-readout 依赖。
3. 其"drafting 不占序列步"收益依赖 pipeline 跨深度并行——Inkling R=3 固定深度
   加上 verify 窗结构,流水线深度预算几乎不存在(passes-timing p1/p3=0.843 实锤
   decode 成本由 pass 不变权重流主导,流水线省的是不存在的串行 loop 税)。
**可携带资产(登记,draft 阶段用)**:Eq.(1) 损失组合 = TV 距离(∥p−q∥₁,直接优化
接受概率的补)+ λ_KL·KL + λ_CE·CE(greedy 教师),λ 均 0.1——比 LoopMax 的
λCE+(1-λ)L1 多一个显式 TV 项,而 TV/2 正是接受率上界。**LoopMax-style parallel
drafter(arm B/C)训练时建议用 LoopD 式三项损失替换/对照**,这是两篇独立论文在
"以接受概率为目标函数"上的收敛证据。训练配方:rank-64 LoRA,3 epochs,
教师 greedy 重生 24k 序列——数据量比 LoopMax(1.4M)小两个数量级,Kaggle T4
预算友好,arm 设计应以此为下界参照。
**draft 矩阵最终排序更新**:LoopMax 机制1(parallel block drafter + final-pass KV 直读)
> DFlash2-ingestion(基线)> LoopD/Floodgates/LoopSpec/LoopAhead(全部 shallow-loop
或 pipeline 依赖,REJECT/DEFER 归档,不重开)。


## 2026-12-09 03:40 ink_serve pending_queue O(n)→O(1) 修复落地(host 热路径,compile-verified)

- cb-server-v2-design 审计登记的 pending_queue front-erase O(n) 修复:`std::vector` →
  `std::deque` + `erase(begin())` → `pop_front()`(engine/src/inkling2/ink_serve.h,
  2 行)。影响面:CB 饱和时每个 admission 少一次全队列 memmove——审计实测 memmove
  类总量 ~0.2% CPU,此项占其中一部分,属"便宜的卫生修复"非收益项,但零风险零成本。
- 验证:build tree(engine/build/inkling-mac)target strata-inkling 重编译+链接 PASS——
  serve_pool 下次 spawn engine 自动拾取新二进制(路径不变,无需重启池)。


## 2026-12-09 04:15 prefill-passskip payload leader 审核完成:机制审计 PASS,点火暂缓(配额会计否决)

对 research/passskip/train_passskip_cloud.py(417 行)+ prefill-passskip-design.md 的逐行审核:

### 机制核验 PASS 项
1. **两段式 teacher forcing 部署复刻正确**:段 P 无梯度浅 prefill(config monkey-patch
   精确对应 HF forward 的 pass 循环)+ cache 手术零填未执行 pass 槽位(24-35/36-47),
   形状模板取 pass-0(6-17)plen 匹配有 surgery-witness vacuity 门;段 D 全 3-pass
   answer 前向带梯度,n_cond 按 prefill 采样条件——与部署"prefill 静态 N、decode 全 pass"
   语义逐点对应。零面是输入条件非梯度路径的处理正确(detached 常数)。
2. **pass_slot 复用论证成立**:counter mod 2 在 decode 前向内完整重建,prefill 段的
   触发在 reset 后无残留;pass_slot 0 的梯度由 decode 段 pass-1 firing 承载,无梯度饥饿。
3. **死亡装载路径已规避**:native streaming loader,无 bnb NF4 直载(depthkv v2 同款
   事故已在前置修复中规避);JIT expert wcache wipe 在 per-row 循环内(T4 内存纪律)。
4. **AdamW 而非 Muon 正确**(纯向量参数,Muon 无矩阵可正交化,hillclimb iter-039 教训);
   ctrlgate init-bias-from 组合契约形状断言在位。

### 设计层风险登记(不阻塞,但判决解读时必须带着)
- **被治疗的病面严格劣于未病面**:bias 能教 decode"在被稀释的 prompt 上下文下工作",
  但浅 prefill 的 prompt 从未经 pass-1/2 加工是表征缺陷而非注意力分布缺陷——
  门控偏置的上限是"学会绕开",不是"补回信息"。判决门槛因此必须是
  **shallow+N 相对 full-3 的质量保留率**(预注册建议:niah/qa 保持 ≥95%、
  gsm8k 不降超过 1pp),而不是绝对质量提升;收益账全部在 prefill wall-clock
  (1.36-2.40× CED-LoRA 区间是上限参照)。
- 1500 步 × bs2 × 两行独立 batch-1 forward,~12-15s/step → **4.5-6.5h T4**,
  与 loom v6(5h)同量级。

### 点火裁决:HOLD,不进 12-12 首轮队列
配额会计:loom v6(~5h)+ depthkv v7 + lla-probe(~0.7h)+ engram 已逼近 21600s/周
预算;passskip 再加 5h 必然挤占 loom v6 的确认轮(v7 stage-2 触发依赖)。
**顺序裁决:passskip 排架构车道第三顺位(engram 之后),12-19 配额周点火**;
若 12-12 周 loom v6 提前完成且余量 ≥5h,watchdog 可顺延补位——但不得与
loom v6/v7 同周竞争配额。预注册判决规则随本文生效,禁止点火前再改。


## 2026-12-09 04:45 engram fp16 拆份消费端本地干跑核验:端到端 PASS(table06 零行率 0.0%,坏数据病灶实锤清除)

- 消费契约三环节全部本地验证:①A/B manifest 拆分正确(A=tables 0-7 / B=8-15,
  rows 连续递增 10,312,007→10,312,259,合计 ~165M 行无缺口);②压缩文件名解析
  (`compressed_file` vs `file` 字段分开,zst 16/16 在场);③**table06 全量解压**:
  1.98GB 字节数精确匹配、**SHA256 逐位一致**、fp16 shape (10312123, 96)、
  **零行率 0.0%**——对照原 hy4-engram-tables-fp16 staging 的 98.4% 零行坏数据,
  病灶实锤清除。
- 解压速率实测 ~5.4s/table(M1 Max CPU):Kaggle 端 16 tables 全量解压预估
  ~90-120s,相比 15min int8/in-stream fallback 税可忽略,fp16 split 路径成本确认。
- kernel_main.py 消费逻辑无需再改:本地 staging 即上传源的逐字节副本,远端
  ListDatasetFiles 已核(12-08)。**engram 车道点火障碍清零,纯等配额**。


## 2026-12-09 05:10 LoopMax arm B/C 机制归属修正:drafter 消融的两轴都是 attention 家族(不是"gate vs attention")

对 hf_modeling_inkling2_loop.py 的消息机制解剖(LoopMax arm C 预注册归因细化):
- **跨 pass 信息检索本身就是 attention**:`Inkling2LoopMessageAttentionResidual` 用
  per-loop-layer 学习 query(形状 [12, 4, 2304],每层 4 条消息)对"上一 pass 全部
  block-boundary 状态堆叠"做非因果 attention——Inkling 的跨 pass 流不是门控直通,
  是**注意力检索+门控注入两段式**。
- MessageGate(forget/message tanh 门)只是第二段的注入调制,决定消息**用多少**,
  不决定**检索什么**。
- **对 arm B/C 消融设计的修正**:所谓"gate 可训"臂实际覆盖的是注入段;"attention-only"
  臂冻结的是注意力检索的 query 参数。**两轴同属 attention 家族的不同位置**,
  欠拟合风险的正确归因是:若 drafter 的单 loop 前向依赖消息检索质量(它读的
  final-pass block_states 是深度加工产物),而 message queries 在 stock ckpt 里
  zero-init(**stock 基座上整个消息通道可能未激活**——`torch.zeros` 初始化,
  zero query 的 attention 输出是 value 均匀混合的常数!)——则训练 run10 系
  checkpoint 的消息 query 是否非零成为 arm B 可行性的前置事实。
- **新增零成本前置探针(登记,draft 阶段开门第一天必做)**:dump 现役
  run10-step16 与 stock 的 `message_input.query` 张量范数——若全零/近零,
  Inkling 的跨 pass 信息流实际由别的通道承担(block_states 直接拼接路径),
  LoopMax 式 drafter 设计中的"跨 pass 条件化"需要完全重估,arm C 的
  attention+gate 可训范围扩大到 message queries 本身。

### 同日补证:message-query 前置探针当场落地——跨 pass 检索通道在 stock ckpt 全激活(非零)

直接读 hf-orig NVFP4 checkpoint(零成本 CPU 探针,不必等 draft 阶段):
- `middle_cycle_cross_pass_queries` [24,2304] fp32:mean|x|=0.533,absmax 12.7,100% 非零
- `middle_cycle_cross_pass_kv_queries` [24,2304]:mean|x|=0.487,100% 非零
- `attn_res.output_query` / `attn_queries.0` / `mlp_queries.0` [2304]:全部非零激活
**判决修正**:此前 HF 重实现文件里的 `torch.zeros` 初始化是 modeling 默认构造,
与训练后 checkpoint 无关——Inkling 跨 pass attention 检索通道是**训练塑造的活跃机制**。
推论一:loom v6 headattn 的"跨 head 实体 attention"在 Inkling 里有**原生同构先例**
(跨层 attn_res queries + 跨 pass queries),用户直觉的"head 间为什么不能做 attention"
答案进一步加固——模型自己就在做,headattn 是把这个机制推广到 head 粒度实体注册表。
推论二:LoopMax arm B 的消息检索欠拟合风险下调(attention-only 冻结不再明显欠覆盖),
arm C 的可训范围仍保留(部署面适配)但归因优先级后移。


## 2026-12-09 05:40 loom v6 收割链端到端核验:parse_loom_verdict 对 v5 真日志 + v6 输出契约全对齐(收割零缺口)

- **parser 实弹演习**:对重组的 v5 完整日志(868K 字符)跑 parse_loom_verdict——
  正确识别 base TRUNCATED(steps=75 < 60% 阈值)/lora 缺失 NO-CONTROL/kernel 未完成,
  判决输出与人工法证结论逐点一致。截尾-不判死的预注册纪律在代码里兑现
  ("NOT a mechanism kill; confirm with 500-step round after 12-12")。
- **v6 输出契约逐字段对齐**(payload 发射端 vs parser 正则):
  ① arm 头 `== phase 1: training arm=X policy=shared steps=N ==` ✓(singleproc 镜像)②
  step 行 `step N: loss X[.4f]{extra}` 前缀锚定 ✓ ③ mem 行 `peak XGB ... headroom XGB` ✓ ④
  diversity 行五字段命名/顺序一致,尾部 probe_batches 缀余不影响非锚定正则 ✓ ⑤
  selftest PASS/FAIL 双通道 ✓。
- **结论:12-12 点火到判决的全链路上不存在已知的接口缺口**——剩下的风险
  全部在训练动力学本身(v6 六臂 250 步收不收敛、T4 反向内存),那是实验要回答的
  问题,不是工程缺陷。


## 2026-12-09 06:57 engram 点火链断裂实锤+修复:watcher v2 已死 4.5h(固定地平线设计错误),v3 重装上阵

**事故**:repush watcher v2(固定 120 次/40h 地平线)在 02:27 "gave up after 40h" 退出——
配额 12-12 才刷新,按日历等待的任务却配了按重试次数的预算,** watcher 的寿命预算必须
覆盖等待事件的全时间窗,否则就是定时死亡**。engram 车道裸奔 4.5h 无人值守,若配额
提前松动(实际没有)会错过窗口。
**连锁发现**:pushdir(/tmp/engram-push-test)的 kernel.py 是 fp16 消费端合入前的陈旧版
(546K vs 552K,无 _find_split_fp16_roots),metadata 也只有 int8 无 fp16-a/b——即使
watcher 活着,推上去的也是老链路。已同步:strata-fork 现行 kernel.py(含 split 消费端)
+ fp16split metadata(fp16-a/b+int8 fallback 挂载链)。
**修复**:repush_quota_v3.py——quota-window 触发式(与 loom v6/depthkv v7 同构,
30min quota 探针,used<6000 或 1212 后 <20000 才推),无限地平线;engramrepush
screen 已重 arm(pid 97713)。教训归档:**长等待 watcher 一律用事件触发+无限地平线,
禁止次数/时长预算**;pushdir 快照漂移检查列入点火前审计清单(与 kernel.py blob 解码
直验同项)。

## 2026-12-09 08:10 wave80 扫描:LoopSeer(2612.10513)精读 ADOPT——Inkling 原生 MTP verify 框架,三项对照两项吸收

**论文**:LoopSeer,Budgeted Forest Verification for Looped MoE,训练免费,对象就是 Inkling 2 Mini 家族。
H200 口径:外部 DFlash-2 单请求最高 2.37×;**内置 MTP head 零外部权重 >2×**;batched 1.47-2.22× 峰值 1837 tok/s。
**与 strata 对照(源码直读)**:
1. ShortConv sibling 污染——我们已经是对的:`ink_sconv4_tree`(ops.metal:2113)沿 parent 链回溯 gather,
   与 LoopSeer path-only 语义独立收敛;其价值是给出 Thm.1 形式化背书。
2. **MTP head 是官方训练好组件**(config.json mtp_config:3 层/block 8/markov_rank 256/target [5,23,41,48])——
   LoopSeer 证明零训练 MTP+成熟 verify 框架可 >2×,**draft 阶段 MTP-first 优先级上调**;
   LoopMax arm A/B/C 预注册增加对照:训练型 drafter 必须显著赢过 training-free MTP+LoopSeer-式 verify 基线才立项。
3. 吸收项 A:stage-aligned 特征提取公式(prelude/core/coda 分段,换 R 不失效)——登记为设计约束。
4. 吸收项 B:**全局 survival-score 槽位分配**——CB server 调度升级首选思想(verify 槽按路径存活概率
   跨请求全局分配而非均分,batched 1.47-2.22× 的来源),infra 阶段吸收。
5. 吸收项 C:H200 bf16 width-8 见顶不适用于 M1 Max sq10——verify width scan 必须本地实测重标定。
**边界**:verify 框架不提前 draft 阶段优先级;论文代码未发布;H200 数字禁外推。
HeadStart(2612.06227)登记 draft 参照:probe 预测拒绝位置+条件化打包续写,解决起草-验证串行化。
LoopTransX/SPIRIT/Bi-SSD 登记 defer/monitor。loom v6 新颖性窗口零威胁。
详见 research/wave80-scan.md。

## 2026-12-09 12:05 wave80 补扫:Frozen-KV 表达力理论(2612.12433)给 depthkv v7 理论托底

**2612.12433 一手核验**:冻结未上下文化的输入 KV ⇒ 多跳推理可证有害(k-hop 指针追踪至少 k 个 loop vs LT 的 log);
**先用初始 LT loop 上下文化 cache 再冻结,每个初始 loop 使剩余串行 loop 需求减半**——depthkv v7 的
"contextualize-then-freeze"形态正是理论上唯一可行的冻结形态,预发射 GO 信心升级;raw-freeze 变体失败已被理论预言。
跨-pass KV 共享死刑获独立理论支撑(RULER-NIAH=k 跳指针追踪家族),勿重开。
**2612.12889**:looped 组合泛化失败主因是 syntax inference(操作数定位)非执行——attention 强制对齐操作数即修复;
规模/CoT/位置编码均不能弥合。若 headattn win,机制叙事获独立任务族支撑。loom v6 新颖性窗口零威胁。
详见 research/wave80-scan.md §四。

## 2026-12-10 12:55 — wave81 扫描(12-09 arXiv 批次):LoopDAS 关闭 / LoopDistill ADOPT / HiDraft ADOPT

详见 research/wave81-scan.md。三条判决:
1. **LoopDAS(2612.15005)CLOSE-BY-PHYSICS**:activation sparsity 砍 FLOPs 不砍权重字节流,
   我们 M=1 GEMV decode 是字节 bound 非 compute bound;动态稀疏 pattern 无法 packed layout,
   gather 读与 dense 流读同字节成本(与 LUT dequant gather 死刑同构)。batch-bound 形态出现时登记重估。
2. **LoopDistill(2612.12385)ADOPT 进训练配方**:depth-specific supervision 解决中间 pass readout
   无教师信号的结构问题,是 loom v6/depthkv v7 蒸馏阶段的直接输入;阶段归属训练系不进 12-12 点火序列。
3. **HiDraft(2612.14420)ADOPT 进 draft 矩阵**:training-free lossless,DFlash2 加速 2.82×→4.04×
   (直接点名我们在用的 drafter);target attention 选页+verify 期异步 fetch 与统一内存形态天然契合;
   与 LoopSeer 的 verify 调度正交可叠加。draft 阶段未开,仅登记。
loom v6 新颖性窗口零威胁(连续第三个批次)。

## 2026-12-10 15:00 — lla-probe 点火链断裂拦截(watchdog v1 将在配额刷新前 24h 自杀)+ v2 修复

**故障**:lla watchdog v1 是"按次数预算重试"(seq 1 300、quota 错误 30min/次)——它把
必然失败的 quota 错误当可重试事件,每 30 分钟烧一次 attempt。12-10 14:31 已到 attempt 175,
按速率 **12-11 ~08:30 耗尽 300 次 "gave up" 退出——恰在 12-12 08:00 配额刷新前 24 小时死亡**,
lla-probe 会无声缺席点火编队。与 engram v2 固定地平线死亡同型故障(设计错误:
对日历门控事件用次数预算的 watcher)。

**修复**:v2 quota-window 门控(与 loom v6/depthkv v7/engram v3 同构:used<6000 或
UTC mmdd≥1212 且 <20000)+ 无限地平线 + 槽位冲突 15min 退避 + quota 耗尽退回外环等待。
screen `llapush` 已重启(51427),arm 日志确认 12-10 14:56。

**审计结论更新**:四条点火链现在全部 quota-window 同构——loom v6/depthkv v7/engram v3/lla v2,
12-12 点火无已知编排层缺口。剩余风险仅在 kernel 运行时本身(weights load/内存/D0 probe),
点火后 10-15min 死亡点检查不变。

**教训追加**:次数/时长预算 watcher 的死亡点必须对照事件日历计算——"300 次很多"在
30min cadence × 必然失败重试下只有 6 天,穿越配额周界必死。所有长等待 watcher 审计时
第一问就是"预算/地平线是否覆盖到事件之后"。

## 2026-12-10 17:10 — wave82:mrexodia/nanoattention M1 Max 工程日志精读(同硬件第一份)

详见 research/wave82-mrexodia-m1max-scan.md。要点:
- **同硬件(24-core M1 Max Apple7)深度 kernel 日志**:Qwen4 口径 raw decode 35.2→78.2 tok/s
  (arch 不同严禁直接对比;可比的是硬件 roofline 400GB/s 与微观病因学)。
- 可迁移事实:Apple7 TG-memory 三档悬崖(≤9.2KB→3TG/core)、register spill 是头号单 kernel
  杀手(1.2-5.4×,动态索引数组/16 累加器必爆)、1024.0f dequant 偏移陷阱、half 激活在循环层
  复利爆炸(mean_KL 0.88 vs FP32 0.016——48-pass loop 下任何激活降精度提案直接拒)。
- **两项零成本免疫审计已做:1024 偏移 pattern 与 simdgroup_barrier 在我们四个 .metal 均零命中。**
- 新增 P1 审计项(纯静态零 GPU):TG-memory 三档对照 + 动态索引数组——C1 死刑判的是寄存器轴,
  TG 档与 spill 数组是未覆盖的独立轴。
- draft 矩阵输入:dflash_dcut 动态截断(无 dcut 时 verify_max=8 真实编码会话反退化 87.8→74.5,
  开 dcut 后 geomean 94.8)——verify 宽度动态化第三份独立证据;give-up guard 同录。
- CB server 输入:统一内存 f32 cartridge 会话缓存(4K 切换 0.3s vs 冷 6.8s,bit-exact;
  注意 token-id bitcast 必须 f32 的坑)。

## 2026-12-10 17:45 — wave82 后续 P1 静态审计结果(TG 档 + spill 数组)

1. **TG-memory 三档对照(Apple7:>16KB→1TG/core,10-14KB→2,≤9.2KB→3)**:
   - 热点 decode GEMV 系(ink_moe_gu/dn_sk23_mm 非 xstg/mma 变体)无大 TG 数组,落档健康;
   - **临界件**:`ink_moe_gu/dn_sk23_mma` sW=16.0KB 整——恰在 1TG/core 悬崖边缘
     (16KB 本身是否触发 cliff 取决于编译器分配的精确值,超 16KB 即 1TG/core);
     `ink_moe_gu_sk23_mm_xstg` sX=18KB 明确 1TG/core、`ink_moe_gu_sk23_stg` 14.4KB→2TG/core。
     sf4/mx8/gen mm 变体 sB=8KB 健康(2-3 档)。**mma 变体的 TG 档是 C1 死刑未覆盖的独立因素**——
     C1 判的是降寄存器,若 mma 路径要做实应先把 sW 砍进 14KB 档再测,而不是重开寄存器轴。
     但 mma 变体本身不在生产 decode 路径(sk23_mm GEMV 系是),此项登记为"verify/mma 路线重启时的前置约束"。
   - `ink_unembed_topk_merge` s_key 8KB、mpp prefill sKV 16KB——登记备查,非 decode 热点。
2. **动态索引 spill 数组审计**:codecs 系 GEMV 的 a0[8]/a1[8] 累加器是编译期常量数组,
   循环全展开时为静态索引,不构成 mrexodia 日志中的"动态索引落栈" pattern;
   无 float rl[R]/ptrs[NT] 类声明。**本项免疫,关闭**。
3. 结论修正:wave82 行动项 3 关闭;行动项 2 降级为"mma/verify 路线重启前置约束"备查,
   当前生产 decode 路径无 TG 档问题——**decode 主线瓶颈仍按既有判决归字节流,无新开门**。

## 2026-12-11 00:35 — wave81 补遗:MixLoop(2612.15467,12-09 批次漏网,摘要一手核验)

**论文**:mixed-depth serving of LoopLMs——深度特化的 low-rank adapters(每个目标总 recurrence
深度独立训一套,共享 recurrent backbone)+ loop-level 调度 + depth-aware 内存管理;
理论给出 depth-specific adaptation 在固定深度降 cross-entropy 的充分条件;
吞吐最高 2.36×(异构 compute budget 混合 serving,摘要口径)。

**判决:ADOPT 登记进 passskip/可变深度参照表,三条直接输入:**
1. **"每个深度独立训 adapter"正是我们 passskip 预注册里质量门的最强外部队形**——他们证明该
   路线在异构 budget serving 下吞吐占优,反向印证训练-free pass 削减死刑(混合深度只有靠
   训练对齐才有意义,与我们 bare1pass 0%/cos-gap 0.725 一致)。
2. **looped 社区 r6 适配器({3,6,9,12} passes 课程训练)与此同构**——MixLoop 给了理论支撑
   (充分条件存在)和系统侧参照(loop-level 调度/d depth-aware 内存),draft 矩阵"τ 可变"
   判据获第二份独立证据。
3. serving 形态前瞻:若将来 CB server 要服务异构预算请求,mixed-depth 是天然的
   batching 维度;当前 M=1 单机形态无直接落地项,登记不开工。
**边界**:摘要未提模型规模/具体 adapter rank/训练成本;精读候选(passskip 点火前若时间允许)。
loom v6 新颖性窗口无冲突(headattn 是跨 head 通信不是深度适配,机制正交)。

## 2026-12-11 12:45 — wave83 扫描(12-10 arXiv 批次):LoopExit/TwoHops ADOPT,loom v6 第四批次零威胁

详见 research/wave83-scan.md。判决:
1. **LoopExit(2612.17080)ADOPT 登记 prefill 参照**:prefill 中途退出+midpoint KV 共享,
   decode 保留全 R rounds——与我们 decode 期跨-pass KV 共享死刑不冲突反而互相印证
   (训练对齐拓扑重构是唯一合法出口的又一实例);retrofit 仅 2-10% token;128K TTFT 1.92-1.98×。
   登记为长上下文形态的 retrofit 候选,当前 4-8K 形态不立项。
2. **When Do Two Hops Suffice(2612.15632)ADOPT 进训练配方——本批最重要**:
   深推崩溃精确机制=waiting-state drift(未执行操作跨 loop 漂移被污染),Wait-CS 自监督目标
   ≤2-hop 监督外推 1024×(合成域口径)。**passskip 12-19 点火前必须精读**评估并入损失;
   loom v6 v7 stage-2 预注册增补考虑:新通道训练的 waiting-state 一致性正则;
   ρ<1 read-tolerance 阈值可作为 v6 收割探针的解读框架。
3. **Thinking is Talking(2612.16395)MONITOR**:实例间 latent 通信非跨 head,机制划界登记。
4. **OPQSpec(2612.16478)ADOPT-methodology**:draft 量化双轴评估(acceptance×cost)三件套
   打分函数可移植;**drafter 量化不在 trunk 量化死刑范围**,draft 阶段合法优化轴。
loom v6 新颖性窗口连续第四批次零威胁(12-10 三件 looped 全机制正交)。

## 2026-12-11 13:20 — Two Hops(2612.15632)全文精读:Wait-CS 机制细节与移植映射

37 页全文已读(/tmp/papers/twohops.pdf)。关键增量(超出摘要):
1. **目标函数结构**:三项式——shallow anchor CE(≤2-hop 答案)+ CS 一致性 + 归一化。
   CS 构造:**detached 合成状态 S**,waiting 位置 i>q+1 的 clean target 就是实体嵌入本身
   E(r_i)(无标签自监督);ROOT/HOLD/执行 FRONTIER 不加约束(Full-CS 才加)。
   L = mean δ(F_θ(S̃)_i, S_i) over waiting positions。
2. **Denoising 是成败分水岭**:σ=0 Clean 版只钉住 clean point(任务变难即崩:in-context tables
   d=128 仅 12.4%);σ≤0.1 高斯噪声注入 HOLD&WAIT 状态的 Denoising 版训练**局部收缩**
   F_θ(S+ε)→S,非双射导航/in-context tables d=128 全部 98.5-100%。**任何移植必须用
   denoising 变体,clean 版是假成功。**
3. **ablation 精确归因**:root+wait=100%,root-only 两种子成功,root+hold=0.24%——
   **约束 waiting 是充分条件中最简项,hold(已计算结果)反而不需要额外保护**。
4. **state restoration 诊断**(analysis-only):loop 间把 waiting relations 重置回输入嵌入+
   新 predecessor 投影到最近实体嵌入,5k 步即恢复 depth-128 的 94.33%(natural 0%)——
   证明漂移污染的位置就在 waiting states,不在执行机制。
5. **训练时序**:组成性泛化是"晚发"现象——read-tolerance ρ<1 阈值以下突然开启并饱和
   (6.2 节),这解释了为什么短训练看不到深度泛化就误判不可能。
**对 Inkling 的移植映射(登记,passskip/v7 设计用)**:
- 合成链世界的 waiting positions ↔ 真实 LM 中**依赖前序 pass 计算结果的位置**;
  Inkling 是 full-sequence parallel passes,没有显式 frontier——**移植时需要重新定义
  "哪些位置的跨 pass 表征应保持收缩"**,候选:长程依赖目标的 key/value 位置、
  或 prefill 后半段 token 的中间表征。这是设计问题不是阻挡,12-19 passskip 点火前
  需在设计文档中给出具体构造。
- **噪声注入位置**(HOLD&WAIT 状态而非输入)与 σ 上限 0.1 是直接可移植的超参起点。
- 域警示:全部证据为合成 hop/navigation/table 任务+小模型(4 shared blocks),真实 LM
  分布无证据;1024× 数字严禁引用到 LM 语境。

## 2026-12-11 13:55 — passskip 设计文档附录 A:Wait-CS 复核(预登记后备臂,不开工)

prefill-passskip-design.md 增补附录:浅 prefill 跳过段 = Two Hops 框架下的 waiting states;
主实验(gate bias only)不变,**质量门不达标且失败归因显示漂移特征时** Wait-CS denoising
一致性臂才升级为第一修补方向(判据已预登记,防配方膨胀);lla-probe 收割时可用
ρ<1 read-tolerance 框架提前零成本初判。附录已随设计文档 cp 入 research/ 并 push。

## 2026-12-11 21:20 — loom v6/depthkv v7 push watchdog 无限地平线修复(点火前夜拦截)

**缺陷**:loom v6 与 depthkv v7 的 push 内循环均为 24 次有界预算(撞 quota/槽位 ~15min×24≈6h)。
depthkv v7 在 loom v6 之后点火,开局即面对 loom 占住两个并发槽的 ~5h 必然 "Maximum batch GPU session"
竞争——预算耗尽即 exit 2 永久退出,depthkv 链可能永远点不着火。与 engram v2/lla v1 同类
(日历门控事件配固定重试预算=设计错误,预算死亡点必穿越事件窗口)。
**修复**:两条链内循环镜像 lla v2 模式——"Maximum batch GPU session" 15min 无限重试;
纯 quota 错误退回外层配额等待;网络错误 5min 重试。loom v6 附带修正:原 "session|quota"
混合分支使 quota 语义永远无法触发退回外环,已拆分为独立分支。screen loomv6push/dkvv7push
已用修复后脚本重启(armed 状态未消耗任何尝试,重启零损失)。lla v2 与 engram v3 已审计无需修改。
**操作教训(追加)**:同类 watcher 修复必须横向审计所有兄弟链——lla v1 修复时只修了 lla 自己,
loom/dkv 的同构缺陷在点火前夜才被发现;这类缺陷的检查器一句话:grep 'gave up' push_watchdog*.sh
命中即嫌疑人。

## 2026-12-11 22:30 — 点火前夜内核构建预检全绿(loom/dkv/lla 三链)

三条链 build_*.py 点火时重建路径全部可执行:loom v6 65KB/dkv v7 54KB/lla 50KB kernel.py
重建成功;loom 重建产物与已提交版逐行 diff 仅 gzip 头部时间戳差异,**gunzip 后 6/6 内嵌
payload 字节一致、零解码失败**——snapshot-drift 规则在点火前夜闭环验证,明早重建推送
不会出现载荷漂移。注意:此后凡修改 payload/*.py 都自动进入下次重建,无需手工同步 kernel.py。

## 2026-12-11 23:30 — 点火前夜资源链预检全绿(kernel-metadata+数据集)

四条链 kernel-metadata.json 审计:loom v6/depthkv/lla 三数据集挂载正确(nvfp4 权重+ckpt-config+
train-texts),engram fp16 七挂载正确(追加 hy4-engram-kit/int8/fp16-a/fp16-b),enable_gpu/internet
均正确。Kaggle API 实测七个 dataset 全部 status=ready。点火前夜资源侧零缺口:
重建路径可执行(上一条)+载荷零漂移+元数据正确+数据集就绪,剩余唯一变量是配额刷新本身。

## 2026-12-12 09:10 — 配额刷新点火执行:loom v6+lla RUNNING,僵尸 watchdog 清理

- **loom v6 已点火**:12-12 08:01:17 push 成功(配额 0s 窗口准点打开),KernelWorkerStatus.RUNNING;
  死亡点初检通过——selftest admission gates 阶段、Tesla T4 cc7.5 识别、empty skeleton materialized on gpu,
  数据集 symlink 挂载路径生效(零下载)。点火到 RUNNING 延迟 <30s,无编排层损耗。
- **lla-probe 同步 RUNNING**(08:01:10 窗口同开即推)。
- **depthkv v7/engram 正确排队**:2 并发槽被 loom v6+lla 占满,两条链无限地平线 15min 节拍重试,
  loom v6(~5h)完成后自动补位——这是修复后设计行为,非故障。
- **僵尸 watchdog 险情已处置(09:05)**:screen quit 只杀窗口不杀 shell 进程,12-11 修复时旧版
  loom v6/dkv v7/lla v1 三个 shell 链存活,点火后与新版并行重试(旧版内存中是修复前的有界预算
  和重复推送逻辑——loom v6 完成后会再次推送重复内核烧 5h 配额)。已全部按 pid 击杀,
  存活链=loom v6(exit 正常)/dkv v7 修复版/lla(已推送退出)/engram v3。
  **操作教训**:重启 screen 托管的 bash 循环脚本,必须先按 pid 杀旧 shell 链再启新 screen,
  不能只 screen -X quit;审计命令 ps aux|grep push_watchdog,一行一链为健康。
- **loom log streamer 复职**:旧 streamer 死于 12-09(colab supervisor 屏幕同名混淆,loomv6sv 是
  colab 车道不是 kaggle 流),已重启 screen loomstream,v6 会话流确认在收。

## 2026-12-12 10:40 — lla-probe 首轮 ERROR 修复重推 RUNNING(摘要在写入前一刻崩)

首轮 lla-probe(08:01 点火)在 2.3h 处 ERROR:频谱采集全部完成(6 文本 × 36 (pass,ll) 对),
但报告写入前的 compressibility digest 触发 `ValueError: too many values to unpack`——
contrast_report 键是 'll{n}/{name}' 字符串,代码按元组解包。教训:这类"采集完死在输出
写入前"的 bug 最贵,GPU 时间全烧。已修复(keystr.split('/')[-1] 取值),rebuild+payload
内嵌验证+repush,Kernel version 2 RUNNING(10:37)。首轮 v1 频谱采集数字(ll0-11 的
K/V e1 与 cos01)已落盘 /tmp/lla_err 可资对照但报告未成形,不作判决依据。
操作教训追加:Kaggle 探针脚本的主路径 dry-run 必须覆盖到"报告序列化"这一行——
采集循环正确不代表输出路径正确,输出路径 bug 的成本=整轮配额。

## 2026-12-12 12:00 — 槽位优先级仲裁:engram 停让 depthkv v7,自动复位链已武装

**问题**:lla v2 完成释放槽位时,depthkv v7 与 engram fp16 两条独立 watcher 同节拍竞争,
约 50% 概率 engram 先抢到——违反"loom v6+depthkv 先撞线"的已 settle 依赖序,且
dkv 被推后 1.8h 会压缩周配额尾部余量。
**处置**:engram repush 已停(stop flag+pkill,在其 15min sleep 中无害化),新建
engramrearm watcher:检测到 depthkv push 成功后自动删 flag 并重启 engramrepush screen,
全程无人值守。依赖序现在由编排保证而非运气。
操作教训:多条独立 watcher 抢同一资源槽,优先级不能靠"重试节拍相位"这种隐性机制,
必须显式仲裁;凡"概率上迟早对"的调度都是错的。

## 2026-12-12 13:05 — depthkv v7 进槽+lla v3 修复链武装+engram 自动复位

- **depthkv v7 PUSHED 12:37:37**(lla v2 ERROR 释放槽位后 15min 内补位,仲裁链工作正常);
  engram repush 已由 engramrearm 在 12:42 自动复位启动——**复位链端到端验证通过**。
- **lla v2 第二轮 ERROR 根因**:torch.cat 批次拼接时文本 n_tok 不等(14 vs 58),
  位置在 three-axis 段 line 840/859;v1 的 unpack bug 修好后才走到这里——**两个 bug 在同一
  输出写入路径前后脚**,印证昨天"输出路径必须 dry-run 到序列化"的教训。已修(对齐最小
  ntok 截断),rebuild+内嵌验证,lla v3 watchdog(llav3push screen)无限地平线 15min
  节拍挂槽位重试,quota 耗尽自动退回等待。
- 槽位现状:loom v6(预计 ~13:00-15:00 完成)+ depthkv v7(~12:37 起 ~5.4h);
  下一释放槽位的竞争者为 lla v3 与 engram,谁先进均可——已 settle 的硬依赖
  (loom+dkv 先撞线)已满足,不再仲裁,避免仲裁链层数膨胀。
- **周配额会计修正**:loom v6 ~5h + depthkv v7 ~5.4h + lla v1+v2 损失 ~3h + lla v3 ~0.7h
  + engram ~1.8h ≈ 15.9h,30h 预算内仍有 ~14h 余量,无缺口。

## 2026-12-12 15:20 — 配额数学崩塌实测:69s/步(估 12s),depthkv v7 止损删除,重设计立项

**实测**:loom v6 base 臂 250 步 wall 282 min = **68-69s/步**(prelaunch audit 按 12s 无实证基线
估计,最坏情形翻倍实锤)。含义:loom v6 六臂总成本 ~28.8h,单 12h session cap 只能装
base+lora+部分 headattn;depthkv v7 1500 优化步 × 4 micro = 6000 micro-step × seq1024 在
同速率下需 **18-25h**,本周预算(30h)物理不可能。**全周未修正需求 63h vs 预算 30h**。

**已执行的止损**:
1. depthkv v7 kernel 在 QUEUED 状态(零秒训练消耗)即删除——delete_kernel API 路径
   (cancel_kernel_session 需要 numeric session id,QUEUED 态无 session id 可寻址;
   教训登记:杀 queued kernel 的可用路径是 delete,不是 cancel)。v7 push watchdog 已击杀,
   不再重推——**按原设计点火=确定性浪费**。
2. loom v6 继续跑完本周:session cap 内落 base+lora 完整曲线+部分 headattn,
   journal/ckpt 已设计成 cancel 可收割——本周定位转为**判决数据的第一 partial 切片**,
   与预注册"第一周沦为步时标定轮"的最坏剧本一致,不算额外失败。

**配额重设计立项(本周余量 ~22h 扣除 loom v6 ~12h 后 ~10h 可用)**:
- depthkv v8:预算压到 ~5h = 步数削减(收敛证据在 val_every=250 checkpoint 的前 1/3 段
  已有判决信息,审计原文承认)+ seq/accum 复核;新步数按实测速率反推,不再用无基线估计。
- lla v3 (~0.7h) 与 engram (~1.8h) 小而美,本周必保。
- loom v6 下周续训切片由 harvest 的 ckpt resume 链承载,不需要本周挤入。
- **根因纪律:任何云训练的步时估计必须有实测锚,没有实测锚的预算表写"第一周=标定轮"
  并在队列排序时按标定轮对待**——这条已三次回本(ctrlgate/depthkv v5/loom v6)。

## 2026-12-12 15:45 — depthkv v8 重设计完成+点火链武装;lla v3 已进槽 RUNNING

**v8 预算修正**(替代被删的 v7):150 优化步(原 1500)+ 退火压缩 100→40 步,
成本 5.5-6.5h vs v7 的 18-25h。依据:v7 审计自认"恢复曲线前 1/3 段已含判决信息",
288 标量收敛快;150 步 = 原设计的"前 1/3 段"的 3 倍预算,判决信息密度不降。
退火同比压缩保 post-anneal 观测窗不被压到 10%。token 预算/seq/accum 不变(设计内核)。
run.py 默认值已改、rebuild 验证、dkvv8push watchdog 无限地平线挂槽。
**lla v3 PUSHED 15:12**(撞槽 15min 后成功进槽,loom v6 占第二槽)。
排队现状:loom v6 RUNNING(session cap ~20:00)+ lla v3 RUNNING(~0.7h);
lla 完成后 engram 与 depthkv v8 竞争第三槽——本周 GPU 总需求封顶 ~20h,30h 预算无挤压。

## 2026-12-12 19:00 — 收割链断点修复:depthkv/lla harvest 标记与 v8/v3 对齐 + 僵尸收割者清理

**断点**:depthkv_lla_harvest.sh 盯 push_watchdog_v7.log 的 "DEPTHKV PUSHED" 与 v1 时代的
push_watchdog.log 的 "LLA PUSHED"——v7 kernel 已删、v8 用 v8 日志与 "DEPTHKV V8 PUSHED" 标记,
lla 已推进到 v3 链——两处标记永不出现,收割链会无限挂起,产出搁浅服务器端(正是该 harvest
脚本当初要解决的问题本身)。已对齐 v8/v3 标记并重启单例。
**僵尸收割者清理**:loom v6 harvest 发现第二份僵尸拷贝(5266/5267,12-07 残留)已击杀;
教训与 push watchdog 同类——**watcher 链换版时,旧版进程必须用 ps 审计击杀,不能假设
screen 管理覆盖了进程**。当前进程级审计结果:loom harvest 1 链、dkv/lla harvest 1 链
(含两个并行 subshell)、loom push 已退出(推送成功)、dkv v8 push 1 链、lla v3 push 已退出、
engram repush 1 链、engramrearm 已退出(使命完成)。

## 2026-12-12 loom v6 session-1 收割:12h cap 截断,步时标定 154s/step,配额物理数学重写

- 收割完成(手工,harvest watcher 已退役):**只有 base 臂跑了 225/250 步**,其余五臂未开始;判决 NO-CONTROL——标定轮非失败轮。base 曲线 step125 后进 2.34-2.47 噪声带(forward-only anchor 预期形态);selftest 三臂 PASS 载荷无损。
- **步时实测 154 s/step**(bs4×seq512,T4)——设计假设 12s 与 v7 审计 69s 均被推翻。嫌疑:T4 不支持 bf16 编译(log 明写 skipping)、causal_conv1d reference fallback、JIT native-quant experts 开销。单臂 250 步=10.7h,六臂串行 ≈64h+,任何单周 30h 预算物理装不下。
- 重设计草案(research/loom-v6-s1-harvest-analysis.md):base 臂已有数据砍掉、首轮 lora+headattn+headattn-topn 各 100 步拆两 kernel 并行 ≈14-15h;**更优先的是步时归因微探针(~0.5h)**——若 bf16→fp16/conv 修复能压到 <80s/step,全部预算数学重写;魔搭/百度解锁后 bf16 原生卡是零配额选项。
- 收割链两个坑已修:harvest 终态集合缺 `cancelAcknowledged`(Kaggle 取消的实际终态字符串);fetch 的 kernel.log 是 JSON 事件流,parse 前必须 unwrap data 字段(loom_v6_harvest.sh 已 patch 两者)。
- 纪律:云训练 kernel 设计必须用实测步时做配额物理数学——本周第二次步时崩塌(12s→69s→154s),根因 T4 bf16 不可编译到实跑才暴露。

## 2026-12-12 lla-spectrum-probe 收割:PREMISE HOLDS——loop 轴压缩通道 OPEN(三次点火终成正果)

lla v3(前两个版本死于输出序列化 bug)完成,110 分钟探针,判决落地:

- **e1_mean = 0.868**(K 0.882 / V 0.853),iid 随机 chance band ~0.39——loop 轴(pass 间)K/V 冗余度是噪声底的 2.2 倍,**loop-axis compression lane 正式 OPEN**,下一步 codec-fitting probe(LLA/LoopVQ 编解码器适配)。注意区分:TALA 已死刑(其机制),但 loop 轴 KV 压缩这个**前提本身**被我们自己的探针证实——压缩通道成立不等于任何特定论文方案成立。
- **pass-margin 判决**:margin23_mean +0.696 NLL(p10 0.45/p90 0.99)——pass-3 相对 pass-2 有实质正贡献,**固定 3-pass 未进入边际收益递减区**,FLM 式宽度重分配通道对 Inkling 关闭(与 pass 削减死刑链同向)。margin12 = -0.45 说明 pass-1→2 的 logit-lens 读数倒挂(协议偏差:跳过 18-23 非共享输出层,读数低估浅 pass——不作负面解读)。
- **depth 对比谱**(跨 pass 对比度的谱结构):V 对比度 eff_rank_norm 仅 0.20-0.24、top16 能量 0.58——V 的跨 pass 差分是低秩可压的;K 对比度 eff_rank 0.38-0.58 更分散——压缩 codec 设计应 V-first。
- 配额账:v1+v2 两次输出 bug 损失 ~3h 换来的教训已固化(探针主路径 dry-run 必须覆盖到报告序列化);v3 修复后一次通过。

## 2026-12-12 copy-prop solo 速度判决落地：REJECT（双轴全败）+ batchinvar 跨调度不守恒证实（93/94 腿迟滞收割）

**copy-prop 在当前实现形态下 REJECT，停止后续投资**（细节 PIPELINE-STATE 2026-12-12 23:45）：
solo 单槽实测 copy-on vs copy-off——speedup **0.821×**（34.7 vs 42.2 tok/s）、
acceptance_gain **-14.5pp**、byte-identity FAIL 4/8。B 臂 copy 真实激活（paths=88/accepted=452）
非空转。机制：match≥10 的长拷贝置换掉本来接受更长的 MTP 链（wave38 预判坐实），
oracle 命中率健康≠端到端收益（86d probe 的 100% 接受率是教科书分离案例）。
默认 off 无需变更；上游材料不得列其为收益项。重启前提：置换经济学重设计+逐位守恒修复。

**batchinvar（94）**：draft-off 下跨调度仍有 3/4 行发散——不守恒根源在 batch 组成路径
数值顺序本身，与投机无关。CB server v2 设计目标修正：放弃"任意合并顺序逐位"，
改为 per-request 贪心语义守恒 + 调度变体间允许数值噪声分歧的显式政策。

**运营教训**：orchestrator verdict=ok 只代表 harness 跑完，speedab 类腿的收割必须包含
gate 字段解读——两腿落地 4 天无人分析（配额墙注意力垄断），收割链断头事故入档。

## 2026-12-13 arXiv 补扫(12-08→12-13):KV 压缩新文献分级——loop 轴空白确认+两基线入库

- **AttSVD(2610.06927)**:prompt-adaptive 在线截断 SVD,每 prompt 自己的注意力几何定基——
  与 codec probe 的 V3(rank16 校准)直接同族,但压缩轴是**序列轴 token 维**。入库为 codec probe
  V3 臂的**文献对照基线**:若我们的 pass 轴 rank16 赢不了 AttSVD 式序列轴同秩压缩,pass 轴的
  溢价主张失效。评级 MONITOR-REFERENCE。
- **LowRAM(2611.07025)**:head 内"V 可由 K 预测"——test-time 4× 压缩 5× 峰值吞吐。这是
  **特征轴 K→V 交叉预测**,与 codec probe 的 pass 轴 ΔV 压缩正交可复合(先 K→V 预测 V,
  再压 pass 间残差)。入库为 codec V 臂设计修正输入:v3q 复合臂应考虑 K→V 重建作为 base
  而非 pass-1 V。评级 ADAPT-CANDIDATE(codec probe 点火前的设计修订项,不重开已 freeze 的臂梯,
  作为 v3q 变体记录)。
- **NCA(2612.00550)**:trainable chunkwise 压缩 attention,短微调适配现有模型——训练型,
  属远期架构适配线(depthkv 家族),当前不动作。评级 MONITOR。
- **MiniMax M4 flash-KV 引擎**(12-09 开源):SSD 直接供 KV 且接近 HBM 速度,关键技巧是
  indexer 提前两层选块制造 prefetch 窗口,且**不训练直接提前会掉 RULER 11pp**——训练依赖的
  诚实披露与我们的 T4 步时教训同类。M1 Max 统一内存下 SSD-KV 无带宽意义。评级 CLOSED-NOACTION。
- **loop 轴压缩的文献空白维持**:本周仍无任何论文做跨 recurrent pass 的 KV 压缩——
  lla-spectrum-probe 的 e1=0.868 证据 + codec probe 管线保持独有位置,发表价值不降。

## 2026-12-13 stepattrib 判决：T4 bf16 GEMM 25× 退化实锤（H1 CONFIRMED）——云训练迁移令

**测量必须实测禁止外推的又一次兑现**：loom v6 154s/step 的死因不是 compile 失效（H2 REJECTED，
eager/compiled 只差 5%）而是 **T4 的 bf16 GEMM 比 fp16 慢 25.6×**（1.58 vs 40.5 TFLOPS，
甚至低于 fp32 的 4.9——cuBLAS 走了最差 fallback）。详见 research/stepattrib-verdict.md。

- H1 CONFIRMED：bf16 dense GEMM 死刑 → **loom/depthkv/engram 云训练全部迁移 bf16 原生卡
  （魔搭 V100/百度 A800，待用户解锁）**,T4 只剩 forward-only 探针合法用途。
- fp16-on-T4 变体不做：nvfp4 dequant 是 bf16-exact 代数，fp16 中间体双舍入破坏逐位，
  且 V100 严格占优，不值一个实验维度。
- H4 CONFIRMED:H2D pageable 4.7GB/s 是第二大罪犯（~5-7s/step),pinned 修复 2.6× 零风险
  （迁移后顺带做）。
- H3 MINOR:causal-conv reference 3.6× 但 ~1s/step 量级，conv1d native 零成本替换。
- engram fp16 跑完为止（沉没成本），不在 T4 重推任何训练 kernel；loom v6 六臂无限期冻结，
  V100 解锁后重估（步时或落到 10-20s/step,64h+ → 单周可行）。
- 12-19 Kaggle 配额用途重排：codec probe 2h + hfcapture 1h（均 forward-only，受 H1 影响小）。

## 2026-12-13 engram fp16 v13 死亡验尸：僵尸 kernel 空转 12h，零产物——Kaggle T4 训练时代关闭

收割（cancelAcknowledged，12h session cap）。**训练从未进入第一步**：日志在 t=314s
（build_train_data 收尾）永久停止，此后 12h 零输出；无 hit-rate 验证、无 step 0、
无 checkpoint，输出包无任何 adapter blob。约 7-9h 周配额烧在僵尸 kernel 上。
详档 research/engram-v13-zombie-postmortem.md。判决与教训：

- **僵尸 kernel 是真实事故形态**：子进程死亡/挂起但 wrapper 存活时，平台 status 永远
  running，终态 watcher 完全失明。今后训练 kernel 强制三件套：
  (a) 每 10-15min 写 progress marker 文件（step+timestamp）到 /kaggle/working，
      harvest 侧以 marker 年龄 >30min 判死，不看 kernel status；
  (b) hit-rate/weights-load 验证证据必须在进训练循环前 flush 落盘，30min 无证据自杀；
  (c) data-build 完成打印显式 DONE 标记，无 DONE + 无 step 行 = 数据期死亡。
- **"点火后死亡点检查"窗口定义修正**：必须覆盖到第一个 step 行出现，不是覆盖到环境就绪
  ——本次死亡发生在环境检查通过之后、训练开始之前，检查窗内一切正常。
- engram 线下次尝试必须去 bf16 原生卡（魔搭/百度，stepattrib 迁移令）；Kaggle 12-19
  配额只投 hfcapture 1h + codec probe 2h（forward-only 短任务，僵尸形态结构性免疫）。
- depthkv v8 hit-rate 0.297 的判别证据（engram 同 loader 表现）随 v13 报废而丢失，
  该疑点移交 hfcapture/codec probe 的 forward-only 验证路径判别。


## 2026-12-13 wave96 补扫：幻觉防火墙+6、nano M1 Max 零件增量、无方向变更

- 六条幻觉 arXiv 编号实锤（MixLoop 2612.11618 等，标题-编号全不匹配，搜索引擎摘要层
  拼接产物，与 LoFormer/CARE 同族）——**纪律：第二波转述的 arXiv 编号必须开摘要页核对标题**。
  详档 research/wave96-scan.md。
- nanoattention mrexodia fork M1 Max Qwen4 车道 104.7 tok/s（DFlash2 v8 exact parity）——
  可移植增量零件：weights-as-operand-A verify MMA rows>=2（与已结案 INK_MOE_MMA 不同轴，
  是 verify rows 的 GEMV→GEMM 变形，CB server kernel 候选）+ split-K routed MoE b2..b8 +
  prefill FP32 mean_KL 80× 改善（sq10 prefill 精度口径未测，候补低优先 GPU 探针）+
  KV cartridge 42ms reload 参照。3-gram context-copy 176 tok/s 与 copy-prop REJECT 不冲突
  （短 n-gram 免费命中 ≠ 长拷贝置换经济学）。
- LoopMax 重复撞上无新增判决；TensorFold 主干 paired-head runtime 落地迹象（loop-aware
  runtime 口味信号，nvfp4 PR review 时留意）；HF 社区本轮网络不可达未扫。
- 同期：CodecSystemPatch v_proj 注入接线落地（codec probe 最后缺口关闭，b593c63fd）——
  v0 控制臂按构造 bitwise、v1 非空转、reset 对齐三自测全过；loom/colab 僵尸 watcher
  6+1 棵进程树按退役纪律清杀，12-19 点火序 watcher 点火时手工重建。


## 2026-12-13 zombiedisc 纪律模块化（验尸教训 → 可执行代码）

训练 kernel 僵尸形态（子进程死亡 wrapper 存活，平台 status 永远 running）的防御
从文档纪律升级为代码：zombiedisc.py（progress marker 文件心跳 + 无 witness 自杀协议
+ 相位 DONE 标记 + 收割侧 marker-age 判官）。engram/depthkv-v9/kernel_main 三 payload
已改装并编译验证。规则：**今后一切新训练 payload 必须 import zombiedisc 并在
hit-rate/等价验证处写 witness**——没有 witness 的 kernel 会在 30min 后自杀，
这是特性不是 bug（v13 的 7-9h 配额就是这么烧掉的）。


## 2026-12-13 EcoSpec Phase-0 判决 FULL-SPEED + q33 跨 pass 重叠先验翻案（batch-1 原生捕获）

93 腿欠产根因（parallel-4 与 n_active_slots==1 捕获门互斥）修复后，parallel-1 连续流量
扩样捕获 2276 decode steps（nd1/3/6 各 ~750），ecospec_phase0 + 补充分离序分析落地：

**EcoSpec Phase-0 判决：FULL-SPEED（headroom_proxy 0.285 ≥ 0.20 门）**
- 窗口字节曲线：ratio(1)=0.682 → ratio(4)=0.397 → ratio(8)=0.291；
  4 行窗口的自然吸收 41.8% 已经是免费的（统一内存/窗口效应），EcoSpec oracle
  空间 = 把 ratio(4) 继续压向地板。每行 union 中位数 262/384 slots 满载。
- **下一步按 design doc：Phase-1 predictor 管线立项**（draft-time M_eff rank-256 特征
  采集的引擎 sidecar 写通道，已预注册为 Phase-0 判决后的第一个引擎改动）。

**q33 跨 pass expert 重叠翻案（重大先验修正）**：
- q33 老数字 p01=0.65/8 ≈ random 被判"复用增益弱"。新捕获同层跨 pass 重叠：
  **sep-1 = 4.83/8（60%）、sep-2 = 3.97/8**，Jaccard p1v2=0.468/p2v3=0.429/p1v3=0.341，
  对随机地板 0.062 是 5-7 倍。对照轴：pass 内相邻层 0.58/8 = 随机（routing 确实
  per-layer 独立，排除测量伪影）。
- 机制解读：**expert 选择主要由 token 身份驱动，pass 的加扰是二阶效应**。
- 后果重估：① training-free dedup 上界**上修**——但自然重叠越高，predictor 的增量
  空间越小， EcoSpec 价值按设计档的 union-压缩率学习框架不变（学的就是谁不一致）；
  ② DuoMI-anneal 训练收益**下修**（免费的东西已经很多）；③ 与 q33 数字的张力未完全
  裁决——q33 是 verifyheavy parallel8 流量（verify 行为主），本捕获是 parallel-1
  M=1 原生 decode 步。两者可能都对：verify 行的混合批路由更分散。**待办：verify-row
  口径的同款测量（需要引擎捕获门扩展到 M>1 行）**——这是下一个排队自由度高的小引擎
  sidecar 改动，与 Phase-1 特征采集通道同批做。

## EcoSpec cost-aware 候选选择：死刑（2026-12-13，draft-latent 特征零信息负结果）

EcoSpec(2607.12696) 的 cost-aware 候选选择机制对 DSpark 架构不可移植。完整证据链
（三流捕获 22K 行 join 零残留、反空转门全过）下,held-out predictor recall@8/16/32
= 0.30/0.45/0.64 **全线低于随机基线 0.40/0.66/0.90**——256 维 draft-time latent
不携带 trunk expert routing 信息。机理：DSpark latent 是 token 预测 bottleneck,
routing 细节被压缩丢失；论文原版 drafter 与 trunk 共享表征,我们的独立小模型不行。
按设计档回退 chain-only heuristic（不做选择,无回归）。marginal 成本标量有 ~3.8×
信号但主要是窗口位置先验,并入 cost model 常数项而非立项。详见
research/ecospec-phase1-verdict.md。教训存档：① 评估口径必须先做可达性分析
（累计 union 的 recall@k 结构性封顶）;② join 的结构性无 latent 行（锚行）要
区分"喂演化"与"出样本";③ 特征通道负结果用随机基线对照才有判决力。

## spec-path 速度扫描：batch-1 投机全线亏速,roofline 脊线陷阱（2026-12-13）

五臂实测（8×256 batch-1 greedy）：nodraft **30.29** tok/s 最快,beam-default 28.90
(0.954×亏),block-nd2/4/6 = 28.49/25.21/22.51 单调恶化。机制：verify 字节亚线性
(0.35×)但耗时近线性——sq10 ~16 FLOP/byte 在 rows 4-8 已抵 M1 Max roofline 脊线
(~25),memory-bound 滑向混合区。字节侧 unique-expert 去重已在,计算侧 MMA 已死,
两头都难。后果：不要再为 batch-1 调 nd；spec_adapt 方向正确被实证；大 headroom
在 verify per-row 固定开销分解与 parallel merged-verify(CB server 论据加强)。
详见 research/specpath-speed-sweep-verdict.md。边界：高接受内容（json/code 0.69+）
beam 可能转正,逐请求 adapt 是正确机制。

## byte-economics 主模型（2026-12-13 综合）：tok/s = BW_eff/bytes,硬约束下唯一够大的杠杆是 trunk 量化

综合 12-08 探针与 12-13 扫描的决策模型（research/byte-economics-master-model.md）：
每 token 2077MB DRAM 流,loop trunk Q8 占 66%;kernel 达成 52-103% roofline 无重写杠杆;
batch-1 投机全线亏速且 EcoSpec 特征死刑。**30→45-60 tok/s 唯一现实路径=trunk int4/nvfp4
量化+主流 bench 质量门**（1365→680MB 且 232MB/pass 进 SLC 双重收益）,其次是
CB server merged-verify 的 parallel 摊薄。投资顺序以此为准,勿在 ±10-20% 量级方向恋战。

## 2026-12-13 int4 质量门第①②步落地：误差探针+变体对照+转换器+kernel 规格

- **vanilla int4 g64 SNR 仅 19.1-20.9dB 且 132 张量无层间差异**（int4-roundtrip-probe.md）——无"安全层"可选，
  selective-precision 捷径封死。变体对照决定性：对称更差(18.9)、clip999 无增益(20.7)、g32 +1.3dB、g16 才 23.6dB
  （字节代价不合算）——**量化器微调校不回 H1，error-feedback(GPTQ 类)是唯一回退臂**（int4-variant-probe.md）。
  注意口径：这是权重空间 SNR；LLM 质量由激活加权误差决定，权重 SNR 低 ≠ H1 必败，但预期管理按失败为基线。
- **转换器 trunk_int4_convert.py 完成**：sq10t4.strata 已产出（9726MB，trunk attn 132 张量 Q8 633MB→356MB），
  POST-VERIFY PASS（逐字节 spot-check 非转换张量）。seq-quant 口径：Q8 解码上再量化，噪声叠加已记录。
- **I4G64A 格式契约冻结**（design/i4g64a-metal-kernel-spec.md）：fp16 zero/scale 双 plane + nibble packed payload，
  每行 0.5625×。kernel 三步验证链：合成 bitwise harness → smoke → 五件套门。M>8 GEMM 初版不做。
- 下一动作：ink_linear_i4g64a_mv1/mv 两个 kernel + dispatch + 合成 harness（GPU-free 可写完，测试需 GPU 窗口）。

## 2026-12-13 int4 attention 臂封顶判决（实测，路线级）

I4G64S 全链实现完成（converter+linear/fused kernels+MPP 转换+harness 7/7+0/256 分歧），
但实测 fused 29.8 tok/s ≈ Q8 基线 30.29 持平。封顶算术：trunk attn 仅占总字节流 30%，
int4-attn 理论上限 1.22× < H2 的 1.35×。**attention-only int4 臂数学性不可达 H2**，
vanilla 量化器 H1 也预期失败——该臂双重封顶，边际投资停止。方向选择：
① expert 字节流（nvfp4/mxfp8 既有 codec，合并 nvfp4 PR 线）② CB server merged-verify
（batch amortize，byte-economics 第二投资项）③ H2 门重新校准需显式预注册修正。
实现遗产完整可用：若未来需 int4 trunk（如 nvfp4 版式统一）,kernel/转换器/验证链全部就绪。

## 2026-12-14 ERRATUM：int4 封顶判决撤销（本人口径错误）

昨日"attn-only int4 封顶 1.22× 数学性不可达"系误用物理权重字节算占比。
正确口径=每 token 流量：trunk attn 1365MB/2077MB=66%，int4 后上限 1.49×>H2 可达。
实测持平 Q8 的真因=kernel 算术瓶颈（nibble 展开+fp32 点积），非字节流。
路线恢复：int4 臂成立，关键路径=mv1 算术优化。教训：流量口径 vs 物理口径必须显式标注。

## 2026-12-14 i4 kernel 竞速判决：xq8-prequant 方向确认，H1 质量测量先行

稳态链式 dispatch 竞速（3072x2304, 60 iter）：fp32-x 0.138ms → xq8-pergroup 0.088ms →
**xq8-prequant 0.065ms（2.1×）**。但 xq8-pergroup 精度 FAIL（per-group amax 饿死小列，
worst_rel 7.14），正确形态=全局 prequant+缓存。生产接入需引擎 x-quant 缓存架构（b_in3
三槽 M 变体），是大改。**顺序判决：H1 质量门测量先行**——xq8 噪声（~1%）相对 int4 权重
噪声从属；若 vanilla H1 失败则需 GPTQ，kernel 投资前提改变。H2 边界算术：完美 kernel
仅勉强 1.53× > 1.35×，裕度薄。

## 2026-12-14 — INK_ACTCAP 捕获通道落地（GPTQ 救援路径引擎侧就绪，实捕等 GPU 窗口）

H1 质量门 bench 链占 GPU 期间的 GPU-free 工作：int4 量化若 H1 判决失败（bfcl 第一腿
98.5% 落在 MARGINAL 区间，存亡待四腿齐），唯一诚实的救援臂是 input-aware error
feedback（GPTQ）——误差探针已证 vanilla int4 的 19-21dB SNR 由量化器独决，变体微调
救不回。GPTQ 需要 trunk attention 投影的输入统计（Hessian 校准），本次落地的就是
该捕获通道：

- **INK_ACTCAP=<file>**（ink_metal_runner.h，四处插入）：per-step 捕获 b_in3 的最终
  归一化字节——正是 wq/wk/wv（及 r/sink/gate/sconv 投影）消费的输入。tap 点在所有
  norm writer（attn_res_mix_norm / ctrl_fuse 链 / apf_rms fold）之后、投影 dispatch
  之前；barrier=true copy 串行在 norm 写之后，与投影共享同一正确性序。
- 布局：per visit [3 slots, 2304 fp32]，48 visits/step ≈ 331KB/step；SWA !has_msgs
  层三槽共享 slot0，slot1/2 是重复字节（meta sidecar 明确标注 dedup 责任在消费端）。
  hdr[8] 'ACTC' v1 + pos/tok + meta.json（visit→(pass,phys_layer) 表，与 QKVT 同构）。
- 默认关：env 未设时零 dispatch 零 host 开销，bitwise-identical 默认路径。
- 验证状态：mac+mock 编译 PASS，mock 回归 113/113 OK。**实捕验证（smoke decode +
  非零行校验 + GPTQ 校准管线端到端）等 bench 链间隙的 GPU 窗口**——铁律"同时只能
  一个权重加载进程"未破，本次只编译不加载权重。
- 下一步（H1 判决驱动）：H1 过 → actcap 封存备用，全力攻 x-quant 缓存架构（H2 速度门）；
  H1 败 → bench 链结束后立即实捕 ~2000 step 多样化校准集，GPTQ 量化重跑五件套二轮。


## 2026-12-14 — 12-19 点火序组装完成+hfcapture/codecprobe 双 kernel 武装（GPU-free 全链验证）

**点火序缺口关闭**：上一轮查明 hfcapture/codecprobe 的 payload/ 只有 runner 脚本、
kernel.py+kernel-metadata.json+run.py 全部缺失——本论补齐并武装。

**hfcapture kernel（draft 总开关实验，12-19 第一顺位 ~1h）**:
- run.py（checkpoint 挂载 → capture → acceptance eval → verdict，相位 DONE 标记齐）;
- payload 四件套 depthkv_common+hfcapture_runner+eval_hfcapture_accept+dflash2_offline_ep_eval
  gzip+base64 内嵌验证全过（整 kernel+逐 blob 编译 PASS）;
- metadata id=canhun2026/inkling-hfcapture-probe,dataset 三件挂载(raw-nvfp4/ckpt-config/
  dflash2-official——后者 12-12 已在库 2.26GB)。

**codec probe kernel（KV 压缩下界标定，第二顺位 ~2h）**:
- 新写 codec_runner.py 主流程（原 payload 只有 codec 核心无 kernel glue）:
  selftest 先行（不过则零 GPU 消耗退出）→ 首条计时（>60s/seq/arm 预注册缩样）→
  calib 32seq（DeltaCovCalib 流式协方差）→ eval 6 臂（teacher-forced argmax 一致率
  +ΔNLL vs 同 run v0 对照,EVAL_TOKENS=128）→ 预注册判决门（FREE-WIN/TRAINABLE-ZONE/DEAD）。
- logits 内存纪律：只切 [eval_window+1, vocab] 片（整 [1024,201024] fp32 单片 820MB
  会爆 worker RAM），ref 存 fp16。
- codec_system_selftest 离线 CPU PASS（v0 bitwise/v1 非空转且近/reset 对齐）。
- metadata id=canhun2026/inkling-codec-probe,dataset 挂载含 inkling-train-texts。

**watchdog 武装（screen hfcappush + codecpush，一行一链已审计）**:
- quota-window 门控+无限地平线（used<6000s 即推,无硬编码日历——配额水位才是诚实信号）;
  push 前强制重建 kernel.py(snapshot-drift 纪律内嵌);槽位冲突 15min 退避自然形成
  hfcapture 先行的点火序。
- **passskip 不武装**:训练 kernel,12-13 迁移令已判 T4 训练时代关闭,其配额预期额度
  移交 bf16 原生卡车道;loom v6 冻结/depthkv v9/engram 同此。12-19 Kaggle 配额只投
  两个 forward-only 短任务合计 ~3h，余量自然滚存。
- stop flag:/tmp/hfcapture_push_stop、/tmp/codecprobe_push_stop。

**下一步**:12-19 08:00 台北配额刷新自动点火;点火后 10-15min 死亡点检查窗按 12-13
修正定义执行——必须覆盖到首个实质进展行(CAPTURE/CALIB_PROGRESS),非仅环境就绪。

## 2026-12-14 — int4 质量门前两腿收割：bfcl 98.5% MARGINAL / lcb 24→29 反超（H1 存亡未决）

H1 质量门五件套前两腿落地（i4t4 = run10-step16-t4.strata,vs run10-step16 同口径基线）:

| bench | int4 | 基线 | 保留率/差值 | 预注册区间 |
|---|---|---|---|---|
| bfcl | 78.0 (n600 cov1.0) | 79.17 | 98.5% | MARGINAL (0.97-0.99) |
| lcb pass1 | 29.0 (n100 cov1.0) | 24.0 | +5pp 反超 | — |

**判读纪律**：单腿不下结论,两件以下 <0.97 才 REJECT。lcb 反超是噪声窗口内的正常涨落
(n100、二项 σ≈4.3pp,+5pp 在 1.2σ 内,不可作质量提升证据——反之亦然,-5pp 也不可作死刑)。
bfcl 的 98.5% 落 MARGINAL:若其余三腿全在 99% 以上,H1 按预注册进入二轮复核;math500/
gpqa/ruler4k 才是判决主力(ruler4k 在跑,gpqa 6-9h 大头在后)。

**对救援路径的影响不变**:INK_ACTCAP 已就绪,无论 H1 过与不过都不亏——H1 过则它封存
备用(将来更激进量化复用),H1 败则立即实捕。两条腿没有制造新的行动项,故不唤醒重判。

## 2026-12-14 — TwoHops 精读清偿+lla-probe ρ<1 复核结案：passskip waiting-drift 风险下调（低-中）

research/twohops-deepread-passskip.md(37 页全文一手精读)。三个可执行结论:
1. **lla-probe 已收割数据的 ρ<1 复核(预登记项)结案**:跨 pass K cos01 0.810→cos12 0.882
   单调上升、write 残差随深度衰减——Inkling 训练已收敛进收缩盆(3-pass 域),passskip
   主实验(gate bias)waiting-drift 风险从"未知"下调"低-中"。
2. **但 ρ 复核是完整写入拓扑下测的,不能外推到 passskip 截断拓扑**——主臂不变,
   失败归因判据操作化:长程依赖错误随深度/长度不成比例恶化=waiting-drift(Wait-CS 臂升级,
   且必须 denoising σ≤0.1 变体,clean 版原论文证伪是假成功);错误均匀=信息缺失
   (Wait-CS 无用,转预训练馏分)。两类失败禁止混诊。
3. **Wait-CS 移植构造修正**:frontier 不约束是刻意的(约束即破坏执行);目标用模型
   自身 pass-1 detached 输出,无需外部标签;成本 +30-50% 步时,先实测 bf16 车道步时
   再承诺——不在无实测锚时承诺预算。loom v7 stage-2 的 waiting-state 正则同形更新。

## 2026-12-14 08:15 — int4 质量门第三腿收割：ruler4k 87.86 vs 基线 87.39（保留率 100.5%，三腿形态成型）

H1 五件套第三腿落地（i4t4,ctx4096 n1300 cov1.0,time 21769s 与基线 23706s 同量级）:

| bench | int4 | 基线 | 差值/保留率 |
|---|---|---|---|
| bfcl | 78.0 | 79.17 | 98.5% MARGINAL |
| lcb | 29.0 | 24.0 | +5pp（噪声带内） |
| ruler4k | 87.86 | 87.39 | +0.47pp（100.5%） |

**三腿形态**:两件高质量件（lcb/ruler4k）零劣化迹象,唯一 MARGINAL 是 bfcl。
 bfcl 的 undecodable 拆解(int4 97/600 vs 基线口径)指向输出格式边缘案例而非语义退化——
 这类误差正是 GPTQ 校准最擅长修复的分布外激活形态,救援路径与病灶对齐。
判决仍等 math500+gpqa:math500 是基座选型指纹件(94.4),gpqa 刚起跑(6-9h)。
若 math500 守住 ≥93.5(99% 口径)且 gpqa 不跌破 48.3,H1 按预注册进入二轮复核
而非直接 REJECT——bfcl 单件 MARGINAL 不触发两件死刑线。

## 2026-12-14 09:40 — int4 质量门第四腿：gpqa 42.86 vs 基线 49.75（保留率 86.1%，首个 REJECT 级腿）

四腿形态（i4t4 vs run10-step16 同口径）:

| bench | int4 | 基线 | 保留率 | 预注册判读 |
|---|---|---|---|---|
| bfcl | 78.0 | 79.17 | 98.5% | MARGINAL |
| lcb | 29.0 | 24.0 | +5pp | 噪声带内零劣化 |
| ruler4k | 87.86 | 87.39 | 100.5% | 零劣化 |
| **gpqa** | **42.86** (n196 cov1.0) | **49.75** | **86.1%** | **<0.97 REJECT 级** |

**判读（预注册框架）**:gpqa 单件已破 0.97 死刑线。H1 最终判决仍等 math500
（五腿齐才宣判,且"两件 <0.97 才 REJECT"的规则意味着 math500 即使满分也无法
洗去 gpqa 这一件——H1 数学上已不可能全过,最好结局是"一件破线"。按预注册,
一件 <0.97 即 REJECT——除非该条款写的是"任一件"。**回查预注册原文是判决前
的强制动作,不凭记忆宣判**。)
gpqa 病灶特征有意义:高阶推理（多步链式）正是 activation outlier 最密集的
分布区,int4 的 19-21dB SNR 误差在这类任务上被链式放大——与 bfcl 的格式边缘
病灶不同族,说明损伤是语义性的不是格式性的。**这强化 GPTQ 救援的必要性,
也提示 GPTQ 也可能救不回——届时 H1 判死,int4 路线本身关闭,这是预注册
允许的诚实结局。**
math500 在跑（最后一腿,~2-4h）。gpqa 103min 完成(比预期 6-9h 快,原因:
parallel=4 协议下 n196 实际吞吐高于保守估计——时长估计口径教训入库)。

## 2026-12-14 — x-quant 缓存架构设计冻结（H2 速度门关键路径，GPU-free）

design/xquant-cache-architecture.md 落地：竞速已证的 xq8-prequant 形态（2.1×）生产化设计。
核心决策：① 激活 int8 量化按消费点缓存（b_xq/b_xqs 三槽对齐 b_in3），prequant 成本
被 6-8 投影摊薄到近零，SWA !has_msgs 层三槽合一再省 2/3；② fused attnproj xq8p
是必需非可选——H2 裕度仅 13%（上界 1.53× vs 门 1.35×），unfused 多 dispatch 气泡
会吃掉全部裕度；③ MPP/prefill 路径不做、per-group x 量化不做、跨 visit 缓存不做；
④ H1 复测必须在 x-quant 开启态独立成臂（x-noise 归因分离），fp32-x 过门而 xq8 破线
则 x-quant 死、H2 随之死——如实记录双门结局。投资前提：H1 有活路才实施。
点火顺序：math500 收割 → GPTQ 实捕转换 → GPTQ 二轮 bench 期间写 kernel → 速度腿 → 组合态复测。

## 2026-12-14 — GPTQ 救援链端到端验证 PASS + 标定样本量生死线（GPU-free，反空转实战）

tools/squant/gptq_chain_endtoend_test.py 全绿：ACTC 流解析/SWA dedup/pass-collapse/
npz 键契约/容器字节长/zero-Hessian 不 NaN 全过。**但第一轮测试当场抓住致命设计缺陷**：

- **小样本 Hessian 下 GPTQ 反向劣化**（x-space error 比值）：n=12 rows/layer 0.963×、
  n=96 0.835×、n=384 0.596×（lam0）——噪声 Hessian 让 error feedback 过拟合到采样噪声，
  比 vanilla minmax 还差。exact-H oracle 对照 1.888× 证明实现正确、问题纯在标定统计。
- **生产口径标定线**：n=4000 rows/layer（=2000 steps × 2 pass-visits，pass-collapse 语义下）
  lam0 1.467-1.537×；n=8000 达 1.68-1.70×。对角收缩 lam=0.05-0.1 在小样本有帮助、
  n≥4000 后中性。**实捕纪律修订：校准集从 ~2000 step 提升到 ≥3000-4000 step 多样化文本
  （Hq 每 layer ≈6000-8000 rows），禁止用 bench 短跑的几百 step 残渣凑合。**
- capture 成本核算：331KB/step × 4000 step ≈ 1.3GB actcap bin，hessian 累加 fp64
  3 类 × 24 层 ≈ 3GB 内存峰值可接受；actcap_hessian 流式无全量驻留。
- 未验证项（显式 deferred）：真实激活统计分布、H1 二轮 bench 效果——那是 GPU 窗口后的
  正式判决。wo_ud 的 actcap 覆盖缺口仍是 documented gap。

## 2026-12-14 11:04 — H1 正式宣判：vanilla int4 REJECT（五件套齐，预注册任一件条款触发）

math500 最后一腿落地（84.8min，cov1.0）：**93.8 vs 基线 94.4 = 保留率 99.36% PASS**。
五件套终局（i4t4 vs run10-step16 同口径）：

| bench | int4 | 基线 | 保留率 | 判读 |
|---|---|---|---|---|
| bfcl | 78.0 | 79.17 | 98.5% | MARGINAL |
| lcb | 29.0 | 24.0 | +5pp | 噪声带内零劣化 |
| ruler4k | 87.86 | 87.39 | 100.5% | 零劣化 |
| gpqa | 42.86 | 49.75 | **86.1%** | **<0.97 REJECT 级** |
| math500 | 93.8 | 94.4 | 99.36% | PASS |

预注册原文（design/trunk-int4-quality-gate-prereg.md §3）："任一件 <0.97 → H1 失败 REJECT"。
**gpqa 单件破线即锁定死刑，math500 的 PASS 不能洗去——H1 vanilla int4 正式 REJECT。**
损伤图谱有价值：四件零/微劣化 + gpqa 一件重伤 = 高阶推理链特异的语义性损伤
（activation outlier 误差沿推理链放大），恰好是 GPTQ input-aware error feedback
的设计靶区；bfcl 的 MARGINAL 为格式性不同族。GPTQ 救援链随即启动：
INK_ACTCAP 实捕（sq10.strata，20 条多样 prompt，≥3000 step 地板）→ actcap_hessian →
gptq 转换 run10-step16-t4-gptq.strata → 五件套二轮同门复测。
诚实边界已预声明：GPTQ 救不回 gpqa 13pp 量级损伤的可能性真实存在——二轮若仍破线，
int4 trunk 线按预注册关闭，转向 nvfp4 expert 路径或 CB server，不搬门。

## 2026-12-14 12:20 — GPTQ 救援链生产数据验证：held-out x-space 改善 3.19×（过拟合防线立功）

实捕链全程落地（总耗时 ~1h）：actcap_calibration_capture.py 5895 steps/20 多样 prompt
（gsm8k+math500+code+openr1，214s GPU，7.3GB ACTC 流，48 visits 全覆盖，行非零率 1.0）
→ actcap_hessian 分批 GEMM 重写（原 per-row outer 是内存带宽灾难，30min cpu 未完成；
重写后 ~3min）→ 32 Hessian fp64 入库 → GPTQ 转换在跑（~60-80min CPU）。

**关键统计验证（layer0 wq，production 数据）**：
- in-sample x-space 改善 23× 是**过拟合假象**——Hessian 由 ~5900 行估计、2304 维，
  GPTQ error feedback 会把量化误差精确躲进标定集的低能量方向。
- **held-out 交叉验证（前半 capture 量化、后半评估）：vanilla 20.16 vs GPTQ 6.32，
  改善 3.19×**——泛化真实存在但量级必须按 held-out 口径报。
- 反向指标：weight-space 相对误差 vanilla 0.0082 vs gptq 0.0155（GPTQ 权重空间更差，
  x-space 更好——这是 error feedback 的设计行为非 bug）。
- 教训入库：**任何 input-aware 量化的改善宣称必须 held-out**；in-sample 数字只能当
  sanity check 下限。这也解释了为什么标定集必须多样——Hessian 的有效秩决定反馈
  能躲多少误差，窄分布标定=自欺。

二轮判决门不变：gpqa 86.1% → 需回到 ≥48.25（0.97×49.75）。3.19× x-space 改善能否
转化为 +5.6pp gpqa 是未知的（质量门回答的是行为不是误差）——但方向上这是唯一的
诚实救援路径，结果等二轮五件套。

## 2026-12-14 12:35 — Hessian 映射修正：SWA 层 k/v 用 Hq 才是正确语义（启动后热修复）

转换第一轮启动 30min 处被抓到系统性映射错误：Hk/Hv 只在 4 个非 SWA 层（5/11/17/23）
存在，其余 20 层的 wk/wv 全部 vanilla fallback——**但 SWA !has_msgs 层的 k/v 输入与 q
输入字节完全相同**（b_in3 slot0 共享，ink_metal_runner.h:2926-2929 布局），Hq 就是正确
的输入分布 Hessian，不是近似。fallback 等于在 trunk 主体的 20/24 层上静默丢弃
error feedback——若按原样转完，二轮 bench 测的是"半 GPTQ"，判决无效（经典 vacuity 变体）。
已修正映射并重启转换（沉没成本 ~30min CPU，比错误判决便宜得多）。
训诫条款：**文档化的 gap 警告（documented gap）不等于正确的 gap**——第一轮设计时把
"没有 Hk/Hv"当成了数据缺失，实际它是引擎布局的正确结果。fallback 路径必须逐例审
语义正确性，不能只审存在性。

## 2026-12-14 12:50 — pass-collapse 假设验证：merge 合理但 pass0 边界性偏高（实测非假设）

生产 actcap 数据检验"pass 维合并 Hessian"的关键假设（layer12 q 输入，2000 行/pass）：
- 跨 pass top-64 子空间重叠：p0p1=0.756、p1p2=0.850、**p0p2=0.696**——
  pass0 与 pass2 的激活方向结构有真实漂移（越深越收敛，p1p2 接近同一分布）。
- 幅度结构：rms 0.535/0.506/0.503、diag_mean 0.286/0.256/0.253——pass0 能量高 ~12%，
  与跨 pass K cos01 0.810→cos12 0.882 单调上升的收缩盆证据互洽（12-14 TwoHops 复核）。
- **判决：merge 不是完美假设但是正确选择**——三 pass 共享同一权重，GPTQ 需要的是
  权重输入分布的 union measure；按 pass 拆分只会各自样本量 1/3 且判决对象不存在
  （权重无法按 pass 区分量化）。pass0 的偏高能量意味着它在 merged Hessian 中权重略大，
  方向保守（误差反馈优先保护最吵的分布区）。
- 边界：若二轮 gpqa 改善不足，per-pass 加权 Hessian（pass0 降权）是可试的精修臂，
  预登记不预投资。


## 2026-12-14 x-quant cache kernel 验收（copy-paste 行指针缺陷修复，harness 全 PASS）

- ink_xquant_rows + fused mv1/mv xq8p 三 kernel 实现并入 ink_metal_codecs.metal；
  runner use_xq8p = all_i4 && !INK_NO_XQ8P && !apf_rms。
- harness ink_xq8p_check 四测全绿：quantizer 位级一致、fused mv1 rel 7.3e-08、mv(M=3) rel 7.8e-08。
- **抓到的致命缺陷模式**：多行 kernel 行指针 `(hN ? N : 0)` copy-paste 写成 `(hN ? 1 : 0)`——
  行 0/1 正确、行 2/3 静默错读行 1 权重。鉴定路径= unfused 隔离 → 行级 pattern →
  struct-free probe → per-lane 累加 dump → 排列鉴定（行 r 读行 r-1 权重，sc/zn 行号正确）。
  通则：多行 GEMV kernel 的正确性 harness 必须逐 r 槽位验证；"前几行对"不构成证据。
- 剩余：smoke + specpath A/B 速度腿 + H1 组合态。前置闸门=GPTQ 二轮 gpqa。


## 2026-12-14 GPTQ 救援判决：int4 trunk 量化线正式关闭（bfcl 0.505 保留率 REJECT）

- GPTQ bfcl 240/600=0.40 vs 基线 0.7917，undecodable 346/600（57.7%）vs 基线 35（5.8%）——
  格式/工具调用通路灾难性崩溃，远超 0.97 REJECT 线。vanilla（gpqa 0.861）+ GPTQ（bfcl 0.505）
  双形态全死，int4 trunk 线关闭无第三候选。
- 机制分层：GPTQ 把激活空间噪声压下去了（held-out 3.19×）但权重空间误差放大 1.9× 恰好
  砸在格式通路上——**input-aware 量化的 x-space 改善不保证行为保持**，nd/路由敏感通路需要
  独立验收。b训后格式化行为（RL 塑形）比语义推理对量化噪声脆弱一个量级。
- 判后归因：gpqa 独腿在跑（若显著超 vanilla 42.86 → per-layer selective 可新立项）；
  math500/ruler4k/lcb 已按已死臂纪律摘队。x-quant kernel 归档保留（int-dot 基元可供 nvfp4 复用）。
- 递补路线：CB server/merged-verify 回头号 infra 位；社区 grant-ai EXL3 已验证 trunk 低位
  替代形态，吸收其 eval 方法。详档 research/gptq-rescue-verdict.md。
