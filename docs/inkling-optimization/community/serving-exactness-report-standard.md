# Serving Exactness & Measurement Report Standard (loop-model inference)

A community proposal for reporting inference measurements on looped/recurrent-depth
models. Written for upstream PRs and cross-implementation comparisons (strata,
mlx-lm, llama.cpp, megakernel-zoo). Everything here is a lesson we paid for with
at least one corrupted measurement.

## Why a standard is needed

Looped models break the assumptions mainstream benchmarking inherits from
single-pass transformers: per-pass costs differ, intermediate passes can act as
readouts, speculative paths interact with pass count, and throughput depends on
the verify architecture not just the hardware. Numbers reported without
structural context are not reproducible — we have multiple internal incidents
where the same model "measured" anywhere from 3.1% to 90.7% accuracy depending
on harness details that were never written down.

## Exactness levels (E) — what equality claims mean

| level | claim | evidence required |
|---|---|---|
| E0 | author-claimed | numbers from a paper/README, unverified locally |
| E1 | output-equivalent | task-level metrics match a same-protocol control (accuracy parity within noise) |
| E2 | bit-exact | greedy token streams byte-identical vs sequential baseline, with per-position diffs published |
| E3 | canonical | measured under the community canonical protocol (chat template + effort injection + gen budget + dual scoring) — the only level fit for cross-implementation claims |

Two measurements can both be "true" yet incomparable across levels. State the
level; never imply a higher one. Example from our own record: fp8 KV is E1-adopted
(quality-neutral on canonical tasks) but NOT E2 — greedy divergence appears at
position 33 on essays, position 131 on code, zero divergence on math within 96 tokens.

## Time measurement levels (T)

| level | evidence | role |
|---|---|---|
| T0 | end-to-end tok/s, solo clean server, wall clock | the ONLY throughput evidence fit for promotion gates |
| T1 | in-engine per-pass GPU segment timing | attribution ("where the money goes") |
| T2 | single-kernel microbenchmark | proves a kernel, never an end-to-end claim |
| T3 | bandwidth/traffic model extrapolation | directional reference, not a measurement |

Banned evidence: overlap estimates reported as measurements; cross-hardware
absolute tok/s without bandwidth normalization; per-slot tok/s under concurrent
load presented as batch-1 numbers. T1/T0 divergence (pass-time drops but tok/s
doesn't) is itself a finding — it usually means scheduling or verify amortization
is the real bound, which changes where optimization effort belongs.

## Minimum report template

```text
## Test report
- binary: <git hash>+<build flags>; model pack: <name>+<format>
- hardware: <chip/memory/bandwidth>; os/driver
- workload: prompt set id/hash, n, prompt-len distribution, gen len
- decode config: temp/seed mechanism/top-p/effort/draft/beam
- concurrency: slots; solo / merged-verify / mixed prefill scheduling
- exactness level: E0-E3 + evidence (per-token diff / flip rates+margin distributions / task metrics)
- throughput: T0 tok/s (mean/p50); T1 pass-time breakdown when attributing
- quality: same-protocol control on same binary; mechanism metrics FIRST
  (cap-hit rate, unparseable-output rate, distinct-output count) then accuracy
- errors: crashes/hangs counted as errors, never silently dropped from denominators
- exclusivity: other GPU processes / memory pressure / swap state during measurement
```

## Mechanism-metrics-first rule

Accuracy comparisons are invalid until the mechanism metrics align: cap-hit
rate (truncation), unparseable rate, and distinct-output diversity. Two legs of
the same benchmark can differ 20+ points purely because one truncates at the
generation cap more often. Report mechanism metrics before accuracy, always.

## Speculative decoding specific rules

- offline teacher-forced acceptance is a training sanity metric ONLY — never a
  promotion gate. Live acceptance can collapse by half or more (we measured
  conditional acceptance 56%→40%, coverage 51%→20% on the same draft) because
  the live state distribution includes the draft's own errors and repair states.
- report triple: conditional acceptance, offer rate, coverage (accepted/generated).
  Any single one is misleading.
- verify-path byte-exactness: speculative output must equal non-speculative output
  for the same greedy prompt; near-tie numerical flips must be quantified with
  margin distributions, not hand-waved.

License: CC-BY-4.0. Maintained in the inkling-optimization docs of the strata fork;
comments and adoption welcome in upstream PRs.
