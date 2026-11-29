# PassComposer cut 3 — row budget sharing: implementation report

2026-11-29, branch `inkling-metal-opt`, `engine/src/inkling2/ink_serve.h`
(+ test additions in `test_shared_prefix.py`). Local commit, not pushed.

## What was built (cut 3 semantics)

The decode-step row budget stops being arithmetic improvised inside each pass and becomes
one shared, named allocation consumed by every pass kind:

**1. Verify-row hard cap, fair-shared across chains** (`INK_VERIFY_ROW_CAP`, default 16,
0 = uncapped). The design doc's cost model: verify rows carry expert scatter at ~15ms
marginal/row on M1 Max, so one pass must not grow verify rows without bound.

- *MergedVerify*: spec-eligible slots are collected once per pass (eligibility inputs are
  drafting-loop-invariant — this also removes the O(P²) re-count per slot), then chain
  depth is allocated as a fair share of the cap **before any drafting**:
  `depth = min(tier_depth, floor(cap / n_eligible) − 1)`. Depth is never bumped above the
  tier table (`INK_SPEC_NDT`/`INK_SPEC_ND` remain the quality knobs; the cap only reduces).
  When even depth-1 chains (2 rows) cannot fit every eligible slot, tail slots skip
  drafting that pass and a rotation cursor (`vsub_cursor`, per-server like spec_multi's
  `rr_cursor`) shares the budget across passes, so no slot starves.
- *SoloSpec*: the chain verify costs nd+1 rows; `max_d` is clamped to `cap − 1` so the
  anchor row always fits. Default depth 7 → 8 rows ≤ default cap 16: non-binding.
- The cap is per-pass, not per-slot; the draft's "(<=16 rows/slot)" phrasing is subsumed
  because a fair share can never exceed it.

**2. One prefill fill, one consume** (`fill_prefill_rows` / `consume_prefill_rows`).
The coalesced pass and the `INK_VERIFY_MERGE_PREFILL` experiment previously each carried
their own copy of the per-slot split / min_slot_chunk concentration / ckpt-pin-pxc boundary
caps, plus two verbatim copies of the consume bookkeeping — exactly the duplication the
cut-1 report flagged for convergence. Both now run through the same helpers, parameterized
by `decode_pass` (the prompt-final row is a logits row only in the coalesced pass) and by
the budget value.

**3. vmerge budget derived from the shared total** instead of a bare `chunk_sz`:
`max(chunk_sz, n_active)` clamped by `STRATA_INK_PREFILL_CAP` — numerically identical to
before in all default configurations (the base only ever grows, the clamps are no-ops on
mock and Metal defaults), but the prefill budget now means the same thing in every pass.

**4. Telemetry** (`INK_ROWBUDGET_LOG=1`): per-pass stderr lines with eligible-slot count,
allocated depth, verify/prefill row counts, cap, and rotation state — the observability the
mock tests assert against (stdout protocol unchanged).

What it is NOT: no row merge across pass kinds (position-exclusivity from cut 1 is
unchanged); no change to any default numeric policy; no device-side scheduling.

## Byte-identity

Verification is scheduling-independent in exact arithmetic (greedy verify accepts the
longest matching prefix + one bonus token regardless of chain length), so binding the cap
can only change throughput distribution, never the stream. The hard evidence on the mock
backend (whose numerics are batch-composition-independent):

- `/tmp/passcomposer_ab_cut3.py` (extends the cut-1 harness to 12 scenarios: the original 8
  plus `vmerge_overlap_long` with slow mid-prefill, `deepchain_overlap` at INK_SPEC_ND=7,
  `generate_triple_overlap`, `vmerge_deduct_off_default`): pre-cut3 binary vs post-cut3
  binary, every scenario byte-identical after timing-float normalization, each binary
  self-deterministic. Anti-vacuity: the slow-midprefill overlap scenario produces 68 vs 28
  protocol lines, proving the overlap paths actually ran.
- Binding-cap behavior is covered by the mock regression's token-equality assertions
  (below): tokens cold-exact under cap 8 / cap 2 / uncapped, with depth telemetry proving
  the allocation actually changed.

Caveat (inherited, documented in cut 0): near-tie argmax flips on real GPU batching are a
numerics question, not a scheduling one; GPU A/B remains pending per the single-GPU rule.

## Mock regression

`python3 engine/src/inkling2/test_shared_prefix.py engine/build/inkling-mock/src/inkling2/ink_prefix_mock`

- Baseline before cut 3: **34/34 PASS**; after cut 3: **39/39 PASS** (34 prior + 5 new).
- New `RowBudget` class (5 tests):
  - `test_default_cap_never_binds_deep_solo_chains` — INK_SPEC_ND=7 solo: default cap 16 vs
    uncapped give identical tokens AND identical drafts accounting (the cap is a pure ceiling).
  - `test_small_cap_clamps_solo_chain_but_not_output` — cap 4 → depth 3 in telemetry, cap 0 →
    depth 7; same tokens, different accounting.
  - `test_merged_verify_cap_shares_rows_fairly` — two decoding slots at INK_SPEC_ND=7:
    uncapped depth 7 (16 rows/pass), cap 8 → depth 3 each, no rotation, rows never exceed 8,
    more verify passes for the same cold-exact stream.
  - `test_oversubscribed_cap_rotates_without_starving` — cap 2 (only one depth-1 chain fits
    per pass): rotation fires (`rotated=1` in telemetry) and BOTH slots finish.
  - `test_vmerge_default_budget_parity_and_deduct_knob` — vmerge tokens cold-exact with and
    without `INK_VMERGE_DEDUCT=1`.
- Metal-target compile check (`ninja -C engine/build/inkling-mac`): clean. No GPU validation
  (GPU occupied by traj capture, per assignment).

## Design-doc divergences (doc should be updated)

1. **The doc's cut 3 is not what this cut 3 is.** The design table defines cut 3 as
   "Verify+prefill concurrent merge: drop the `n_pf==0` exclusion" — but that exclusion was
   already dropped pre-cut-3 behind `INK_SPEC_BATCH_PREFILL`/`INK_VERIFY_MERGE_PREFILL`, and
   the PassComposer pseudocode + the cut-1 report's next-step define cut 3 as row-budget
   sharing. This implementation follows the budget definition; the doc's table row needs
   rewording.
2. **The pseudocode's single-pass deduction does not apply to the priority chain.**
   `rows += prefill_rows(token_budget_left)` presumes verify and prefill share ONE forward.
   In the cut-1 architecture they are separate, position-exclusive passes; deducting verify
   rows from the vmerge prefill budget has no unified-pass meaning and would break byte
   parity of the (experimental) vmerge schedule. Implemented as opt-in `INK_VMERGE_DEDUCT=1`,
   default off. The doc should note the deduction belongs to a future unified-row pass.
3. **`(<=16 rows/slot)` is really a per-pass budget.** Implemented as a per-pass cap with
   fair-share allocation + rotation; a per-slot cap alone would leave oversubscription
   undefined.
4. The doc's "cut order" table row for cut 1 says "decode+prefill row merge only (no
   verify)" — cut 1 as implemented (report `passcomposer-cut1.md`) is a priority chain
   without row merges; the table's payoff column is stale too. Minor.

## Follow-ups (not in this cut)

- GPU A/B on M1 Max once the GPU frees: greedy byte-identity under cap binding + TPROF
  pass-time comparison at high concurrency (where the cap actually binds).
- Online r* truncation (D-cut) can now hang off the same allocation point — it is a
  per-pass depth decision over measured marginal row cost, exactly what `depth_alloc` is.
- Aging for the preemption starvation note is unchanged by cut 3 but the rotation cursor
  pattern is reusable for it.
