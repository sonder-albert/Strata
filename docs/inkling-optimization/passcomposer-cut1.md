# PassComposer cut 1 — implementation report

2026-11-29, branch `inkling-metal-opt`, file `engine/src/inkling2/ink_serve.h`
(diff: +112/-18 lines, single file, uncommitted in working tree).

## What was built

The scheduling if-chain of `run_serve_loop` is restructured into an explicit
pass-priority architecture without changing any scheduling decision:

```
solo_spec_gate()                -- verbatim ex-section-2 gate predicate
run_solo_spec_pass()            -- fused tree step + chain-draft verify fallback
run_merged_verify_pass()        -- multi-slot merged chain verify (2c)
compose_coalesced_rows()        -- decode rows first, prefill chunks fill budget
run_coalesced_pass()            -- forward + consume of the always-available fallback
```

Dispatch at the bottom of the loop is the unified priority function for cut 1:

```
if solo_spec_gate() -> run_solo_spec_pass()     (Consumed/Fatal/FallThrough)
else/afterwards     -> run_merged_verify_pass()
else/afterwards     -> run_coalesced_pass()
```

Executors return `PassStatus::{Consumed, FallThrough, Fatal}` mapping 1:1 to the
if-chain's control flow: Consumed = the old loop-level `continue`, Fatal = the old
`return 1`, FallThrough = the path that silently ran into the next if-branch.
Lambda bodies keep their original indentation so the diff stays line-for-line
reviewable; re-indentation is deliberately deferred to a separate whitespace-only
commit.

## Design mapping table (if-branch -> composer part)

| Original construct | Composer location | Notes |
|---|---|---|
| Section-2 BIG_GATE `if` expression (3 lines, `INK_DFLASH_FD`/`draft_plain_now`/spec_adapt operands) | `solo_spec_gate()` | expression byte-verbatim, same operand order & short-circuit side effects, evaluated exactly once per iteration at dispatch |
| Fused tree step (2a, `dspark_spec_step_greedy`/`copy_spec_step_greedy`) + chain-draft block-verify fallback | `run_solo_spec_pass()` | the tree/chain fall-through *within* the pass is preserved: tree emitting nothing falls into chain drafting in the same pass; chain drafting nothing returns FallThrough |
| Round-robin `spec_target` scan + `spec_slot_ok` | unchanged, loop preamble (pre-gate) | the scan's `rr_cursor` advancement is part of per-iteration state, not a pass decision; it stays ahead of dispatch exactly as before |
| Section-2c `if (spec_batch && use_dspark && n_active > 1)` gate | `run_merged_verify_pass()` head, inverted early-exit | `(n_pf==0 \|\| INK_SPEC_BATCH_PREFILL \|\| INK_VERIFY_MERGE_PREFILL) && n_dec>0` inner gate verbatim |
| Merged verify row construction incl. INK_VERIFY_MERGE_PREFILL prefill rows | inside `run_merged_verify_pass()` | not extracted further — drafting IS row creation here (see couplings) |
| Section-3 batch fill (decode rows then round-robin prefill chunks, `token_budget`/`prefill_cap`/`min_slot_chunk` logic) | `compose_coalesced_rows()` | fully extracted: this is the one genuinely unified collect-rows-then-forward pass; the prefill-budget policy now lives in exactly one place for cut 3/5 work |
| Section-3 forward dispatch (cand/full-logits fallback chain) + consumption + sampling + protocol | `run_coalesced_pass()` | `prefill_fed` is the compose->consume handoff; `t_step0` is taken at the pass boundary (same semantic point as before: after preamble, before row push) |
| kv-growth partial-failure `if (ended) continue` | `return PassStatus::Consumed` | identical iteration-restart semantics |
| spec_adapt governor bookkeeping | unchanged, inside `run_coalesced_pass()` | reads `n_active`/`sole_slot`/`prefill_fed` captured per iteration |

## Byte-identity argument

1. **Textual**: stripping the structural lines (lambda headers/braces, gate
   inversion, control-flow translation `continue`->`return Consumed`,
   `return 1`->`return Fatal`, and the moved `prefill_fed`/`t_step0`
   declarations) from a whitespace-normalized diff leaves **zero** differences
   in pass-body code. Verified by scripted comparison against the pre-refactor
   file (`/tmp/ink_serve_orig.h` snapshot): 22 residual diff lines, every one
   accounted for by the structural categories above. The gate expression
   compares byte-identical after the `if (` -> `return` wrapper transform.
2. **Behavioral**: A/B protocol capture of pre/post refactor mock binaries
   (built from the two header versions, same mock core) across 11 scenarios —
   solo GEN, copy_prop, merged verify, prefill exclusion, INK_VERIFY_MERGE_PREFILL,
   INK_SPEC_BATCH_PREFILL, round-robin spec_multi (INK_SPEC_BATCH=0), GENERATE
   concurrency, plus slow-prefill overlapping variants — every scenario
   byte-identical after normalizing timing floats, and each binary
   self-deterministic across repeated runs. Anti-vacuity: with
   INK_TEST_SLOW_MIDPREFILL_MS the three prefill-overlap modes diverge
   measurably (drafts 11 vs 12 per slot), proving the distinct paths ran.
3. **Regression**: `test_shared_prefix.py` 34/34 PASS (covers prefix reuse,
   checkpoints, merged verify acceptance byte-exactness, copy_prop, preemption
   rescue, cross-slot prefix cache).

## Couplings found (why cut 1 is a priority chain, not a row merge)

1. **The fused tree step is not row-based.** `dspark_spec_step_greedy` and
   `copy_spec_step_greedy` are single backend calls that internally draft AND
   verify; they can never share a weight streaming with other rows. Any future
   row-merge applies only to the chain-verify and coalesced passes.
2. **Verify rows don't exist before drafting.** Chain rows are created by the
   per-slot `dspark_draft` calls (host-visible, order-contractual), so "collect
   verify rows" is inseparable from drafting. The composer's row collection for
   merged verify is therefore draft-driven, not a pure read of slot state.
3. **Mid-stream backend calls in consumption.** Partial accepts perform
   `rollback_slot` plus a single-row repair `forward_batch` *between* token
   emissions, inside the consumption loop. A unified row model must either
   defer repairs to a follow-up pass or treat them as inter-pass traffic;
   deferring changes draft-state repair timing and needs its own correctness
   argument — not cut 1.
4. **Pass position-exclusivity.** A consumed merged verify advances `cur_pos`
   past the accepted chain, so those slots must not also contribute decode rows
   to a same-iteration coalesced pass. This is the fundamental reason the
   if-chain was exclusive and why cut 1 cannot merge rows across pass kinds.
5. **Fall-through is part of the contract.** `n_emit==0` tree steps, `nd==0`
   chain drafts, `n_spec==0` merged rounds, and `any_emitted==false` after
   merged verify all fall into later passes *within the same iteration*.
   Pass boundaries are not loop iterations; preemption/budgeting must hook the
   dispatch, not assume one pass per iteration.
6. **cand_ok is a sticky cross-iteration flag.** A candidate-row scratch failure
   permanently disables the cand path; executors mutate shared loop state, so
   moving passes across processes/threads later is not trivial.

## What was deliberately NOT done

- No re-indentation of moved bodies (keeps the diff auditable; whitespace-only
  follow-up recommended after this lands).
- No extraction of merged-verify row construction into its own composer method:
  interleaving with drafting makes it a cosmetic move with diff risk but no
  architectural payoff in cut 1.
- No change to any batch content, row order, flush timing, or backend call
  sequence — verified textually and behaviorally.
- No GPU validation (iron rule 2): strata-inkling/llama-server never launched;
  inkling-mac target compile-verified only.

## Next steps (recommended order)

1. **Cut 3 row-merge**: with `compose_coalesced_rows()` isolated, merged verify
   can donate its leftover row budget to prefill chunks by construction instead
   of the INK_VERIFY_MERGE_PREFILL replication bookkeeping — the duplication
   (vmerge_fed vs prefill_fed updates) is now visibly one function each and can
   be converged.
2. **Row budget/preemption hook**: the dispatch block is the single decision
   point; a `RowBudget` struct (verify rows <= 16, marginal-cost-driven r*) can
   gate verify chain depth there without touching executors.
3. **Whitespace-only re-indent commit** right after review.
4. GPU A/B on M1 Max once the queue frees: greedy byte-identity under
   merged verify + coalesced mix, TPROF pass-time comparison.
