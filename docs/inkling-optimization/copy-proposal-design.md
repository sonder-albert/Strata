# Merged copy proposals (suffix-match drafts inside the GPU verify pass)

Evidence (megakernel-zoo, measured under bit-exact gates, both platforms):
- M5 Max MLX engine: natural 7.44 -> 5.31 ms/token with copies ON vs DSpark-only
  control (8808/6847 vs 8096/5124 us). tokens/event 4.14 -> 7.21.
- B200 CUDA engine: same pattern; n-gram suffix match >=5, longest+most recent,
  K=8, DSpark cycle skipped entirely when it fires; ~85% of 7-token copy runs
  fully accept on natural text.
- Our earlier "ngram dead end" (nanoattention, 22.8 tok/s) was a SEPARATE draft
  pipeline: ngram drafts proposed, then a second verify pass ran. The win only
  exists when proposal rows share the target's weight read inside ONE verify
  pass — which our GPU tree verify already does for DSpark rows.

Design for strata (fits existing dspark_spec_step_greedy site, ink_serve.h:957):

1. Host matcher (cheap, per spec step): hash the last 5 committed tokens of
   rq.gen_ids; search backward for prior occurrences (longest match >=5, then
   most recent). If found, proposal = the token run that followed the earlier
   occurrence (up to 8 tokens; 16 after a fully-accepted copy cycle).
   Cost: O(history) hash-lookup, microseconds. Nothing on GPU changes for lookup.

2. Backend: add `copy_spec_step_greedy(slot, anchor_tok, anchor_pos,
   proposals[16], n_prop, out_emitted, out_drafted, err)` — same fused tree
   verify as dspark_spec_step_greedy but the "tree" is a degenerate linear
   chain of the proposal tokens (1 node per depth level, no branching).
   Reuses: the K-row verify pass (K = n_prop + 1), GPU argmax+accept, ring
   rollback. No draft model invoked: draft cost ~0, verify cost identical to a
   DSpark step of the same K.
   Return 0 (fallback to normal path) where unimplemented — same contract.

3. Policy (mirrors both engines' measured choice): if a copy fires, REPLACE the
   DSpark drafts for that cycle (do not merge both — the copy rows have ~85%
   full-accept on natural text, DSpark rows would waste verify width).
   Only under the existing gates: greedy, no penalties, ctx headroom, and
   counted separately: rq.drafts_offered_copy / drafts_accepted_copy so
   spec_adapt and traj_log can attribute.

4. Guardrails: suffix matches must come from rq.gen_ids (committed) only —
   never from rejected draft rows. Rollback covers the copy chain like any
   other branch (keep accepted prefix, rewind KV/conv to accepted pos).

Value model on M1 Max: verify marginal ~15ms/row (expert scatter); copy rows
beat DSpark rows only where the copy continuation actually repeats — our
measured real-traffic bigram repeat is 41.8% (distill-sq10 trajectories).
Expected effect class on natural/looping text: +30-70% tokens/event; on
non-repeating text near-zero cost (matcher misses, normal DSpark path runs).

Order in queue: after megakernel A/B gate (GPU wedge) and nvfp4 PR; the tree
verify path must be exact before copy rows are added to it.

## CUDA port note (unverified - no nvcc on this host)

ink_cuda_backend.cu `dspark_spec_step_greedy` has the same fused verify:
`InkTreeSpec` + `forward_tree_verify` + `head_argmax_exact` + `k_ink_commit_*`.
A linear copy chain = InkTreeSpec{M=1+n, tok[0]=anchor, tok[i]=prop[i-1],
parent[i]=i-1, depth[i]=i, .build()} then the same steps 3-5 minus
`dspark_->ingest_taps_from` (copy path has no draft taps). Same verify engine,
bit-parity inherited. Add when the tree verify is exercised on a CUDA box;
local GPU is Metal so this is a doc-only port note, not shipped code.
