# LoopCD / LSA integration design for strata-inkling (2026-12-02)

Source survey: nanoattention v0.3.4 (justrach/nanoattention, Apache/MIT — Zig+Metal),
`apple-loopcd-off-the-shelf` replication (tchayintr), LoopCD paper arXiv:2610.02185,
linger blog numbers. Purpose: decide what to port into strata's Metal backend, in what
order, with what measurement gates.

CORRECTION (written 2026-12-02 13:40, same day as the rest of this doc): LoopCD-hidden
is ALREADY implemented in strata's Metal runner — `INK_LCD_W` env (pass-0 hidden snapshot
into b_lcd_h1 + elementwise `h += w*(h - h1)` after final pass, before coda), validated
2026-11-29 for determinism and speed-neutrality on micro prompts. What was missing is the
CANONICAL quality measurement. That gate (gsm8k strict n150 vs base33 anchor) is now
queued as canon chain leg c5 with INK_LCD_W=0.5. Phase A below is therefore done except
for measurement; Phase B (logits-adaptive) remains open.

## 1. LoopCD — mechanism recap

z' = z_R + ω(z_R − z₁): push the final-pass prediction further along the direction the
loop itself moved from pass 1 to pass R. Training-free. Three contrast sites:

| mode | contrast site | extra cost per generated token |
|---|---|---|
| hidden | post-core residual stream, before coda layer | 1 bf16 copy of h (2304) at weak pass + 1 fused axpy at final pass — **~free** |
| logits | unembedded vocab logits | **a second full unembed read** of the tied embedding (embed 3.7GB nvfp4 / multi-GB bf16) unless the strong+weak unembed weight reads are fused in one kernel pass |
| logits-adaptive | logits, per-row ω gated by top-2 margin | logits cost + small gate kernels |

Key implementation facts mined from nanoattention `src/mega/inkling2_loop.zig`:
- weak hidden captured AFTER the core loop of the weak pass (`v.pass+1 == weak_pass`),
  stored as bf16 scratch; for logits modes they ALSO snapshot the pre-head blocks.
- logits modes are only cheap because of `mk_bf16_linear_4x2_softcap_loopcd` — one kernel
  that reads the unembed weight ONCE and applies it to both strong and weak hidden rows.
  **This fusion is the entire cost story of logits mode.**
- hidden mode result feeds the coda; omega==0 must be bit-identical to off (their flag contract).

## 2. Quality evidence (honest, mixed)

| evidence | result |
|---|---|
| linger blog (Inkling 2 Mini, SQ-class quants) | Q2 ω0.4: 91.7→95.5%; Q3 ω0.2: 85.9→96.5% — biggest wins on LOW-BIT quants (we are sq10 ≈ Q3-class) |
| LoopCD paper, Ouro-2.6B-Thinking AIME24 | 61.9→73.3% math reasoning — the flagship claim |
| apple-loopcd replication, MC sets on Ouro | +0.5pp ish, p≈1.0 — **MC gains are noise-level** |
| apple-loopcd replication, retrofitted loops on non-loop-trained models | loop itself hurts; irrelevant to us (Inkling IS loop-trained) |
| nanoattention | implementation exists, zero published LoopCD quality benches — their own numbers are speed/parity only |

Interpretation: LoopCD's real value for us is (a) quantized-model noise correction and
(b) math/reasoning tails — NOT broad MC lift. The right gate is therefore **gsm8k strict
canonical on sq10** (exactly our artifact), not mmlu.

## 3. strata integration plan

Backend reality check: strata Metal stores embed as nvfp4 (sq10) with NO fp matmul path
for it; hidden mode avoids the unembed entirely. Therefore:

**Phase A — hidden mode first (the only free one).**
1. In the Metal backend loop driver: after weak pass completes its core loop, copy the
   post-core residual to a per-slot scratch buffer (2304 bf16 = 4.6KB — trivial).
2. At final pass, before coda entry: fused `h += ω(h − weak_h)` — either a tiny standalone
   kernel or fold into the existing depth-norm input. Must be per-verify-row correct in
   merged-verify batches (scratch is per-slot, batched kernel indexed by row).
3. Env: `INK_LOOPCD=hidden|off`, `INK_LOOPCD_OMEGA` (default off — bit-identical contract
   preserved because default off).
4. Correctness gate: `INK_LOOPCD=off` byte-identical; `omega=0` byte-identical to off;
   greedy spec-check unchanged (LoopCD modifies TARGET distribution → spec verify still
   exact w.r.t. the modified target — draft accept rate will shift, measure it).

**Phase B — logits-adaptive (only if hidden shows quality gain and we want more).**
Requires fused dual-read unembed over nvfp4 embed — a new kernel (dequant both rows in
one pass). ~1 extra full embed read per token WITHOUT fusion is a 15-25% decode cost at
DRAM-bound — unacceptable unfused. Defer until Phase A verdict.

**Interaction with ctrlgate:** ctrlgate shifts pass-2 gate logits (commitment); LoopCD
extrapolates pass-1→pass-3 direction. Both touch the same final-pass representation —
the A/B grid must include the combined arm, interaction unknown.

**Interaction with spec decoding:** LoopCD changes target logits → dflash2 acceptance
may drop (drafter aligned to non-LoopCD target). Measure accept-rate delta; if large,
the draft alignment plan absorbs it (drafter distillation against LoopCD target).

## 4. Measurement plan (GPU-serial, after current chain)

canonical protocol (n150 chat0.9 parallel4 temp0):
1. `gsm8k base33 loopcd-hidden ω0.5` vs existing base33 65.3/94.0 anchor — PRIMARY GATE
2. ω sweep only if gate 1 moves: ω ∈ {0.3, 0.8}
3. accept-rate delta on the same rows (serve already logs drafts counters)
4. loopstress suite as secondary (thinking-length pathology watch: does extrapolation
   re-inflate deliberation that ctrlgate compressed?)
Decision rule: ship default-off but documented if strict +2pp or better at no speed cost;
consider default-on only if replicated across two independent canonical runs.

## 5. LSA (multi-head Q4 latent sparse attention) — deferred, but noted

nanoattention ships a working Q4-LSA for Inkling global layers: per-KV-head quantized
(scale,min)+uint4 key blocks, LSE+softmax-mass radix top-K block selection, dense bypass
under ~1.3K tokens. This is exactly the user's swa→dsa direction with a working reference.
BUT: benefit onset is long-context (>8K) and our canonicals are short. Priority: BELOW
LoopCD and CB-server. When long-context becomes a target (agentic multi-turn), mine
`inkling_lsa.metal` directly — it is the most complete open Inkling sparse-attention impl.

## 6. What we deliberately do NOT copy

- nanoattention's n-gram suffix-match speculative path: their own real-workload fixture
  hit 22.8 tok/s — confirms our copy-prop finding (26% of requests have ANY match, 0.9%
  of decode steps) with independent evidence. History drafting is workload-luck, not a lane.
- Their Zig engine wholesale: strata's serving layer (CB, merged verify, prefix cache)
  is the asset; we mine kernels/design, not replace the engine.
