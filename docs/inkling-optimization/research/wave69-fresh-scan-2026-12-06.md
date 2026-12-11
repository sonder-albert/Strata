# Wave 69 — Fresh literature scan (2026-12-06)

Scope: arXiv December 2026 listings (2611 late / 2612) + HF/community, lanes 1-5 as assigned.
Dedup: wave65 already covered 2611.38680 / 2611.40948 / 2612.00989 / 2612.03418 (LoopD integrated
12-04). Recurloop Transformer (2611.38884) was REJECTED in wave65 (REC-NEW-3) for out-of-domain
task type, and 2612.04089 (KV compression, Microsoft) likewise. LoopAhead v2 (2611.42198v2,
revised 12-06) is already integrated as draft-stage reserve. None of those are re-scanned here.

---

## 结论 — Ranked actionable findings

1. **ReFit (arXiv 2612.00644, Dec 1) — ADOPT-testable.** A 0.58M-parameter predictor reads the
   target model's hidden state, estimates each candidate drafter's committed-token length per
   prefix, prices each drafter with a hardware-calibrated cost model, and runs only the winner.
   Training is exploration-free because greedy verification makes output identical regardless of
   which drafter runs. This is the missing layer above our LoopCD/DFlash2/draft-reserve stack:
   instead of committing to one drafting mechanism per session, we route per-prefix between
   n-gram/copy, the LoopAhead draft reserve, and DFlash2, with strata Metal timings as the cost
   model. Small-batch on-device is precisely the regime the paper motivates.
2. **MiniMesh (arXiv 2612.04031, Dec 5) — ADOPT-testable as a probe.** Pre-registered finding:
   the Top-16 experts activated during prefill capture only **28.6%** of decode-step expert
   dispatches in MoE models. This directly contradicts the assumption behind prefill-informed
   expert prefetch/pinning. For our 128-expert looped MoE on unified memory, it means (a) expert
   cache warming from prefill routing is worth less than assumed, (b) decode routing deserves its
   own predictor — cheap to test against our existing expert-traffic traces before investing in
   any prefetch scheme.
3. **SealKV (arXiv 2612.02990, Dec 4) — TRACK.** Byte-saving KV compression that preserves both
   magnitude and direction of keys/values; GPU-centric implementation. The mechanism is
   hardware-independent in principle (it reduces bytes moved, which is what Apple unified memory
   cares about), but no Metal/MLX implementation exists; adopt only if the byte-reduction factor
   beats the int4/LoRC-style quantization we already control.
4. **Apple Silicon spec-decode eval (arXiv 2604.11883, out-of-window context) — guardrail, not
   new.** Independent evidence that at batch 1 spec decoding yields ~1.09x and the real benefit
   is batch 8-32. Supports keeping expectations modest for on-device speculative gains and
   prioritizing cost-per-committed-token (ReFit's metric) over raw acceptance-length claims.

Lanes with nothing actionable: looped-transformer architecture news beyond the already-integrated
LoopD/LoopAhead v2 line (nothing new this week), GLM-5.4/Inkling ecosystem (two quantization items
below, neither changes our path), Muon-family optimizers (no December advance relevant to
small-batch post-training; see lane notes).

---

## Lane 1 — Looped / recurrent-depth transformers

### LoopD (2612.03418) — SKIP, already integrated
Wave65 verified this is a duplicate of the 12-04 integration (diffusion drafting from a single
shallow loop + LoRA, token-tree scheduler, 5.76x on Ouro-1.4B). Nothing new.

### LoopAhead v2 (2611.42198v2, revised Dec 6) — TRACK only
Revised three days ago but already integrated as the draft-stage reserve; worth a diff-check of
the revision for correctness fixes, not a re-scan. Owner: whoever next touches the draft reserve.

### Recurloop (2611.38884) — SKIP, rejected in wave65
Model-recurrence vision backbone; out of domain, already rejected.

**Lane verdict: nothing new to adopt. The recurrence literature this week is incremental on the
lines we already integrated.**

## Lane 2 — Speculative decoding / multi-token prediction

### ReFit (2612.00644) — ADOPT-testable
Mechanism: a tiny (0.58M-param) predictor head on the target model's hidden state scores each
drafter's expected committed length; a separate calibrated hardware cost model prices each
drafter; lowest predicted cost-per-committed-token wins, per prefix. Because verification is
greedy and output-invariant, training data is collected offline without exploration — every
drafter's committed length at every prefix can be computed exactly in parallel.
Transfer to fixed-3-pass looped MoE on Apple Silicon:
- The hidden-state hook is cheap for us: our 3-pass loop yields final-pass hidden states.
- Candidate drafters we already have or can stub: n-gram/copy, LoopAhead draft reserve, DFlash2.
- Cost model = measured strata Metal kernel timings per drafter; bench harnesses already exist.
- Key metric shift: optimize cost-per-committed-token, not acceptance rate — matches the batch-1
  reality that drafting compute is never free on-device.
Risk: the paper's gains were measured on GPU; the Metal cost model is ours to build. Test order:
measure per-drafter cost distribution on the current harness first (zero training), decide
whether routing variance even exists in our workload before training the 0.58M head.

### Apple Silicon speculative decoding evaluation (2604.11883) — CONTEXT/guardrail
Out-of-window (April 2026) but directly on-topic and apparently not yet digested: at batch 1,
spec decoding gives ~1.09x end-to-end; memory bandwidth saturation explains the plateau; the
method pays off only at batch 8-32. Use as prior evidence when sizing expectations for
LoopCD/DFlash2 decode benches — and as an argument that drafter cost (ReFit's angle) matters
more than acceptance length in our regime.

## Lane 3 — KV compression / attention sparsity (byte-saving only)

### SealKV (2612.02990) — TRACK
Magnitude+direction-preserving KV compression with real byte reduction; GPU implementation.
Byte-saving claim passes the filter (not FLOPs-only), but the engineering is CUDA-oriented.
Verdict: track for the compression-ratio numbers; do not port unless it beats our int4 KV path.

### Mixed integer-only softmax quantization for MoE (no confirmed arXiv id; 360uuxx write-up) — REJECT
Microsoft-linked activation-quantization work; savings are arithmetic-density/FLOPs-flavored,
not bytes-at-rest in KV. Fails the filter.

**Lane verdict: thin week. Nothing in December listings beats what we already control for
batch-1, 4-32K byte reduction.**

## Lane 4 — GLM-5.4 / Inkling ecosystem

### mradermacher inkling-2-mini GGUF quant ladder (HF, fresh) — TRACK
Community quant ladder with measured KLD: quality cliff below ~2.2 bpw for inkling-2-mini;
reported KLD at extreme compression ~0.000073 (suspiciously low — treat as unverified). Relevant
as an external calibration point for our own weight-quant error budget in .strata format.

### gmlx — GGUF-native Metal inference runtime (GitLab 0x44454c45) — TRACK
New local inference stack with quantization-aware compute on Apple Silicon, inkling-2-mini
explicitly listed. We are committed to the strata engine, so this is competitive intelligence
only — worth watching for Metal kernel tricks (quant-aware matmul ordering) that could be ported.

**Lane verdict: no new technical report, no post-train of consequence. Community quant data point
is the only transferable item.**

## Lane 5 — Optimizers for small-batch post-training

### Per-batchsize loss optimization as RL (2611.38396, Nov 28) — REJECT for our use
Frames per-batch-size loss optimization as reinforcement learning with tunable hyperparams;
targets large-batch throughput tradeoffs. The small-batch post-training angle is incidental.
Muon-specific: nothing new in December listings. The Muon-clip / Muon-family line we already
track had no fresh arXiv drop this week (latest visible items are October).
**Lane verdict: explicitly nothing new — not padding.**

---

## Sweep method note

Sources: arXiv cs.CL/cs.LG December 2026 listings via search, HF trending (inkling keyword),
community write-ups. Abstracts for ReFit and adjacent IDs were fetched and read directly;
LoopD/Recurloop/LoopAhead statuses cross-checked against wave65 + loopd-integration-spec.md in
this repo. Items mentioned in search snippets that could not be confirmed against an arXiv
abstract page (e.g., the integer-softmax MoE quantization piece) are marked accordingly.
