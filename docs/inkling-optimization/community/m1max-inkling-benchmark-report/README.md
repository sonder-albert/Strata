# [Draft] Strata + Inkling-2-Mini on Apple M1 Max 32GB — community benchmark report skeleton

Status: **draft / not yet a submission**. This file is the evidence plan and fill-in template for an upstream `[Benchmark]` report. Do not submit to `Niko1221/Strata` until every `PENDING` measurement below is either filled from real runs or explicitly moved to `Limits / not run`.

Target upstream style: `.github/CONTRIBUTING.md` + `docs/COMMUNITY_BENCHMARKS.md`. This is **not** the draft standard protocol (`strata-qwen38-thinking-v1-draft.1`); Inkling-2-Mini is a different model/profile, so the report must use community-report semantics and avoid claiming protocol conformance.

## 1. Claim and audience

Measure how the Inkling-2-Mini `.strata` native build behaves on an Apple M1 Max 32GB unified-memory machine, including:

- resident-model decode and prompt throughput;
- batch/parallel serving behavior;
- draft/spec decode modes;
- long-context degradation and needle recall;
- quality canaries relevant to sampling and tool/JSON use.

The report is useful because upstream `docs/TEST_REQUESTS.md` actively lacks rare hardware/model measurements; M1 Max 32GB streaming behavior is not represented in existing community reports.

## 2. Environment to record

| Field | Value |
|---|---|
| Hardware | Apple M1 Max, 32GB unified memory |
| OS | macOS 26.6.2 (build 25G83) — note: macOS 26 line, upstream Metal 4.0 `#if __METAL_VERSION__` split applies |
| Xcode / Metal toolchain | Xcode 27.0 (build 27A266a) |
| Strata fork commit | `69e84ca387a656d6fa6ef2cb65a53bd042294885` (`inkling-metal-opt` branch tip as of 2026-12-07; **each measured run must re-record the exact commit it used**) |
| Engine binary | `engine/build/inkling-mac/src/inkling2/strata-inkling` |
| Build command | `ninja -C engine/build/inkling-mac src/inkling2/strata-inkling` |
| Model | canonical eval pack: `run15-wronglong-step16-sq10repack.strata` (10,378,371,072 B ≈ 9.67 GiB); baseline comparisons use `run10-format-step16-sq10repack.strata` (same size class). SHA-256 per run — **fill at measurement time, do not prefill** |
| Quant/pack provenance | SQ-10 repack for the run-series evals; SF4/native nvfp4 only for the quantization A/B (not yet measured on device) |
| Context | canonical eval currently uses `--parallel 4 --max-context 2048`; long-context runs must state their own values |
| Background load | `PENDING` |

## 3. Required evidence table

| Area | Measurement | Status |
|---|---|---|
| Correctness | greedy byte-identical no-spec vs tree/spec/copy modes | `PENDING-refresh` (prior: spec-check BITWISE-EXACT 64/64, 2026-11-28 — see §3.1) |
| Decode speed | tok/s no-spec, dspark, sampled-spec once enabled | `PENDING-refresh` (prior: ~31 no-spec / ~42 dspark tree, acc 97/117, 2026-11-28) |
| Acceptance | per-depth acceptance + accepted tokens/cycle | **MEASURED 2026-12-07** (see §3.2) |
| Serving | parallel 1/2/4 throughput and TTFT | `PENDING-refresh` (prior step times: M1 31ms / M4 80ms / M8 113ms, marginal ~15ms/row, 2026-11-28) |
| Prompt | 4K/16K/32K prompt tok/s where memory permits | `PENDING` |
| Long context | needle R1-R4 style checks at 4K/32K/128K if feasible | `PENDING` |
| Sampling quality | MT-Bench/Arena-hard subset or equivalent | `PENDING` |
| Quality canary | GSM8K/MATH-500 subset top-1 consistency for changed inference paths | **MEASURED 2026-12-04/05** (run10-format-step16-sq10repack: MMLU 0.868 n=500; MATH-500 0.944 n=500 cov 1.0; HumanEval pass@1 0.866 142/164 — see §3.3) |
| Failure evidence | failed/cancelled requests, memory pressure, swap, throttling | **partial** (near-tie + costscan divergences analyzed, see §3.2) |

### 3.1 Prior measurements (2026-11-28, pre-serve-stack, provenance-staged)

These were measured on this same machine class (Apple M1 Max 32GB, macOS 26 line)
with the SQ-10 pack before the CB-server/sampled-spec work landed. They are
**not** submission-grade for the current tree — the report must re-measure at the
submission commit — but they set expectations and any large regression against
them is a red flag:

| Measurement | Value | Context |
|---|---|---|
| no-spec single-stream decode | ~31 tok/s | SQ-10, greedy |
| dspark tree decode | ~42 tok/s, acceptance 97/117 | spec-check BITWISE-EXACT 64/64 |
| parallel decode step time | M=1: 31ms, M=4: 80ms, M=8: 113ms | marginal ~15ms/row (worse than M6's ~8ms — non-tensor-core path) |
| agg throughput c=32 | 97.8 tok/s aggregate | 327ms step |
| pass-k vs pass-3 argmax agreement | p1≈79.7%, p2≈85.4% (code) | LoopSpec probe, motivates multi-depth verify research |
| post-coda top1 prob ≥0.95 calibration | 100% correct (n=93) | SQ-10 confidence preserved |
| CB serving INK_SPEC_MULTI=1 | 3-conc/req ~25 tok/s, byte-identical to solo | INK_SPEC_BATCH=1 measured corrupt (5% acc) — known-bad, do not cite as supported |

Known hardware-lane caveat: `is_apple10` gating means M1 Max runs the
non-tensor-core path everywhere; MPP threshold M≥16, sk6_mm8 off. Expectations
must not be extrapolated from M4/M5 community reports.

### 3.2 Fresh measurements (2026-12-07, commit `82cb2266a` era, production serve binary)

**Sampled-spec acceptance grid** (`tools/sampled_spec_ab.py`, 5 open-ended prompts x2 repeats, gen 192, sq10 pack, solo slot-0, depth-7 default chain):

| T | no-spec tok/s | greedy-spec tok/s (speedup) | sampled-spec tok/s (speedup) | accept rate greedy/sampled |
|---:|---:|---:|---:|---:|
| 0.60 | 25.30 | 21.28 (0.841x) | 20.52 (0.811x) | 26.7% / 26.2% |
| 0.75 | 25.26 | 20.11 (0.796x) | 19.97 (0.791x) | 23.5% / 25.1% |
| 0.90 | 24.53 | 19.52 (0.796x) | 19.77 (0.806x) | 23.2% / 25.4% |

Reading: spec decode is net-negative on open-ended generation at depth 7 solo
(acceptance too low to cover verify cost) but net-positive on structured
math/code traffic (acc ~83%, +37-57% measured in byteident harness). greedy vs
sampled draft acceptance differs <1.5pp in-domain — sharpness calibration
headroom is small. **Parallel merged-verify production economics differ**
(rows amortized across slots); the production cost model below is the
authoritative input for serving configuration, not this solo table.

**Merged-verify cost model** (`tools/spec_cost_table.py`, 567 verify witnesses,
parallel 2/4 x depth 2/4/7 grid, least squares R2=0.943):

```
verify_ms = 25.6 + 13.2*rows + 11.7*n_spec_drafts + 14.6*prefill_rows
```

Cross-check: solo costscan marginal row cost 14.7ms agrees within 10%.
Depth-8 rows measured ~8-10ms cheaper than depth-7 in both flavors
(unexplained kernel-path effect; rows=8 is rare in production).

**Production accepted-depth distribution** (`/tmp/pspec_base.verrow.jsonl`,
1018 reconstructed chains): conditional acceptance i=0: 73%, i=1: 10.5%,
i=2: 67%, i=3: 80% — the second draft token fails ~90% of the time on real
traffic. Throughput-optimal fixed depth is k=1; even a perfect per-cycle
oracle depth selector gains only +4.0% over k=1.

**Near-tie margins** (`/tmp/neartie_margin.json.verrow.jsonl`, 993 detail rows):
median top1-top2 logit gap 23.7; rows under margin 2.0 are 0.5%, under 0.1
are zero. Batched-vs-serial ulp flips are therefore rare-event-level on this
model — byte-identity A/B gates should tolerate ~1/500-1/1000 row-level
divergence or use first-diff-position distributions.

## 4. Planned run matrix

### 4.1 Baseline serving matrix

| Leg | Prompt mode | Decode mode | Temp | Parallel | Repeats |
|---|---|---|---|---:|---:|
| short-chat | short | no-spec | greedy | 1 | 3 |
| short-chat | short | dspark greedy | greedy | 1 | 3 |
| short-chat | short | dspark sampled | 0.6/0.75/0.9 | 1 | 3 each |
| serve-batch | short/mixed | no-spec | greedy | 1/2/4 | 3 |
| serve-batch | short/mixed | dspark | greedy | 1/2/4 | 3 |

### 4.2 Long-context matrix

| Leg | Prompt length | Needle depths | Output cap | Repeats |
|---|---:|---|---:|---:|
| needle-4k | ~4K | 10/50/90% | 64 | 3 |
| needle-32k | ~32K | 10/50/90% | 64 | 3 |
| needle-128k | ~128K | 10/50/90% | 64 | optional / only if memory permits |

### 4.3 Sampled-spec acceptance grid

| Temperature | Draft mode | Sharpness beta | Required outputs |
|---:|---|---:|---|
| 0.60 | off | n/a | tok/s, latency |
| 0.60 | greedy draft | 1.0 | acceptance/depth, tok/s, verify cost |
| 0.60 | sampled draft | 1.0, then calibrated beta | acceptance/depth, tok/s, verify cost |
| 0.75 | same 3 arms | same | same |
| 0.90 | same 3 arms | same | same |

## 5. Artifact contract

Every measured run must preserve:

- exact command line;
- engine stderr startup lines;
- commit SHA and binary path;
- model file size + SHA-256;
- raw JSONL/log output;
- pass/fail/not-run status;
- machine state notes (swap, memory pressure, thermal throttling, other GPU jobs).

## 6. PR body outline for upstream

```text
[Benchmark] Inkling-2-Mini on Apple M1 Max 32GB

Problem and result:
<what users can expect on this machine; what workloads are viable or not>

Environment:
<OS, chip, RAM, commit, binary, model pack, quantization, context>

Validation:
  Passed: <commands and measured results>
  Failed: <failed runs or sanity checks, if any>
  Not run: <explicit missing checks>

Limits:
<not a standard-protocol run; model differs from qwen profile; sampling quality coverage; long-context limits>
```

## 7. Current known blockers before submission

1. ~~run15 math500~~ — LANDED 2026-12-07 04:07 (verdict: run15 CLOSED, run10-step16 keeps release slot). Mainstream 5-harness suite (gpqa/lcb/bfcl/mtbench/ruler4k) now running against run10-step16 — fills Sampling-quality/Quality-canary rows.
2. ~~Sampled-spec real-device A/B~~ — LANDED 2026-12-07 (§3.2).
3. D-cut interaction with sampled chains is unresolved; do not present combined results as production-ready.
4. Exact CI notification cause is only partly resolved: historical `cancelled` checks appear to be concurrency supersession, while the newest pushes currently have zero check-runs recorded; this must be stated accurately rather than blamed on title prefix.

### 3.3 Canonical quality canaries (run10-format-step16-sq10repack, canonical eval protocol)

Measured through the serialized GPU eval pipeline before the mainstream5 sweep;
these are the canary baselines the CB-server activation gates must not regress:

| Bench | Result | n | Coverage | Artifact |
|---|---|---|---|---|
| MMLU canonical (chat 0.9, reasoning) | **0.868** | 500 | full (noparse counted) | `/tmp/mmlu_run10-format-step16-sq10repack_n500.json` |
| MATH-500 canonical | **0.944** | 500 | 1.0 | `/tmp/math500_run10-format-step16-sq10repack.json` |
| HumanEval canonical | **pass@1 0.866** (142/164) | 164 | full | `/tmp/humaneval_run10-format-step16-sq10repack.json` |

Reference point for the termination-attractor problem: the unbound-v3 pack on the
same MMLU protocol scored 0.762 with **cap_hit 108/500** — over a fifth of its rows
truncated at the generation cap. run10-format-step16's 0.868 with 0 cap hits is the
evidence that RL termination shaping (not base capability) is what the mainstream5
sweep is stress-testing on longer-horizon benches (BFCL/GPQA/LCB/MT-Bench/RULER).

### 3.4 Mainstream sweep leg 1 — BFCL v4 AST (2026-12-07, run10-format-step16-sq10repack)

Tool-calling correctness on the canonical protocol (chat-template effort 0.9, temp 0.6,
parallel-4 production serve configuration, coverage 1.000, 2382s wall):

| Metric | Value |
|---|---|
| Overall accuracy | **0.7917** (475/600) |
| multiple (multi-function select) | 0.800 (160/200) |
| simple_python | 0.787 (315/400) |
| undecodable output | 93/600 (15.5%) — dominant failure class, parse-side not capability |
| wrong_call | 32/600 (5.3%) |
| not_run | 0 |

Reading: the failure mass is concentrated in undecodable outputs (malformed JSON/AST)
rather than wrong-function selection — consistent with the termination/formatting
shaping being the binding constraint, not tool semantics. Remaining legs (MT-Bench,
GPQA, LCB, RULER-4K) land in this section as they complete.

### 3.5 Mainstream sweep leg 2 — GPQA Diamond (2026-12-07, run10-format-step16-sq10repack)

198-question graduate science MC (community mirror of the gated diamond set), greedy
temp-0, gen 2048, coverage 1.000, 6099s wall, 35.9 tok/s:

| Metric | Value |
|---|---|
| Overall accuracy | **0.497** (98/197) |
| Physics | 0.64 (55/86) |
| Chemistry | 0.38 (35/93) |
| Biology | 0.44 (8/18) |
| noparse | 28/197 (14.2%) — counted wrong per protocol |
| cap truncation | **0 rows** (max ntok 1924 < 2048 cap) |

Reading: unlike BFCL, this is NOT a budget-truncation artifact — zero rows hit the
gen cap. The 49.7% is a genuine capability/reasoning measurement on this checkpoint,
with a steep domain split (physics-strong, chemistry-weak). Context: community-reported
GPQA numbers on this model family span a wide range depending on protocol (the noloop
fork's claimed 78.3% used a different prompt/scoring setup and could not be reproduced
in our ifeval/math500/gsm8k cross-evals). The honest interpretation: RL termination
shaping did not cost GPQA-visible capability, but the base model's chemistry/biology
reasoning is the binding constraint. 14% noparse (boxed-letter extraction failure) is
the one format-shaped slice — a candidate for the same meta-narration anatomy as BFCL.

**Failure anatomy (2026-12-07, decisive for interpretation)**: 35/35 examined
undecodable rows are *meta-narration budget truncations*, not format incompetence —
the model emits a "The user wants…" analysis prelude before the function call, and
the gen=512 cap cuts the row before the call arrives. Rows that DO complete show the
correct behavior (prelude + role switch + valid call). This is a generation-budget ×
speech-habit interaction, not a termination failure. The 85-bfcl-gencap probe leg
(same protocol at gen=1024) is queued in the activation chain to measure the rescue
rate — if ≥60% of undecodable rows rescue with accuracy +5pp, the serving default
gen-cap is a configuration issue, not a research problem.

### 3.6 Mainstream sweep leg 3 — LiveCodeBench v6 slice (2026-12-07, run10-format-step16-sq10repack)

Most-recent-100 of the release_v6 code_generation_lite slice, greedy temp-0, gen 2048,
coverage 1.000, inference 2973s at 34.6 tok/s + grading 17s:

| Metric | Value |
|---|---|
| pass@1 overall | **0.24** (24/100) |
| easy (n=23) | 0.74 (17/23) |
| medium (n=31) | 0.23 (7/31) |
| hard (n=46) | **0.00** (0/46) |
| verdict split | pass 24 / wa 35 / rte 39 / tle 2 |
| cap truncation | none binding (ntok medians: pass 259, wa 1237, rte 1406, cap 2048) |

Reading: the steep difficulty gradient (0.74/0.23/0.00) is the headline — easy
problems are mostly solved, hard problems never. The RTE share (39%) is suspicious
as a class and the harness stores no raw completions, so a model-vs-harness split
is NOT yet established; ntok medians rule out budget truncation as the cause.
Community reference points are not protocol-comparable (RSI-Loopers reports 34.4%
base / 40.6% improved on LCB v6 but with different generation settings and slice;
the gap directionally matches the difficulty gradient seen here). A re-run of ~10
RTE cases with output capture is the cheapest diagnostic and is queued as a
GPU-gap piggyback candidate, not a dedicated leg.

### 3.7 Mainstream sweep leg 4 — MT-Bench 80×2 (2026-12-07, run10-format-step16-sq10repack)

Full 80-question × 2-turn sweep, draft off, temp 0.7, seed 42, gen 1024,
chat_effort 0.9, coverage 80/80 pairs, wall 1706s:

| Metric | Value |
|---|---|
| empty answers | **0 / 160** |
| rep4 (4-gram repetition) | **0.046** overall |
| distinct-1 / distinct-2 | 0.51 / 0.82 |
| mean answer length | 193.5 tok (min 1, max 829) |

Per-category rep4: writing 0.011, reasoning 0.017, roleplay 0.022, humanities
0.034, stem 0.038, math 0.048, extraction 0.092, coding 0.104. The two elevated
categories are exactly the ones whose correct answers are structured
(JSON/list reproduction in extraction, code blocks in coding), where n-gram
repetition is intrinsic to the task rather than degeneration — worst-offender
inspection (qid 130-140) shows repeated structured output, not loops.
Suspiciously short answers all check out as correct-in-form terse responses
(qid108 "car"/"headlight" is the riddle answer; qid131 is the requested JSON;
qid105 turn2 is the requested color ordering). No truncation, no looping, no
refusal artifacts observed. MT-Bench has no LLM judge in this harness, so the
leg is a **generation-health** measurement (degeneration/repetition/emptiness
surface), not a quality score — quality signal for chat is carried by the
other four legs.
