# Wave 53 survey — SpecLoop fixed-pass evidence, LoopD reproduction watch, dflash hybrid-rollback fix, GLM-5.4 consolidated

Date: 2026-12-04. Scope: web_search arXiv/community scan (Dec 2-4 window) + GitHub API primary verification. Constraints inherited from wave52: Inkling-2-Mini fixed-3-pass, SQ-10, Apple Silicon Metal, batch 1-4, weight-streaming-bound. Closed directions not re-litigated: dispatch fusion as a standalone lever, TALA/MoLT/LoomKV, fp8 KV, cross-pass KV sharing as-is, pass reduction, LoopCD on SQ-10. Wave numbering note: research/wave54-floodgates.md already exists as a focused deep-dive file in the docs tree; this file is the wave53 **scan** wave (breadth survey) in wave52's format.

---

## 1. Speculative Loop (arXiv 2512.02830, Dec 2) — the first fixed-pass-native drafting evidence

**Mechanism.** Native loop-based speculative decoding for recurrent-depth models: reuse loop iterations to self-draft, with **dynamic per-token loop allocation** and **loop-position-aligned KV cache management**. Tested on Ouro-1.4B/2.6B: up to 1.9× lossless speedup over full-depth decoding; crucially the paper itself reports it **outperforms a vanilla EAGLE-style drafter in both speed and acceptance length** on these models. arXiv HTML indexed Dec 2-3; code link referenced but repository not yet public at scan time.

**Verdict: WATCH — highest-priority watch item this wave, do not act yet.** Why not ADOPT immediately: (a) no public code/weights to verify; (b) Ouro is all-depth-supervised (wave52 §2 already established this family has cross-token dynamics Inkling lacks — gate-A ridge cos 0.24-0.35 << persistence); the fixed-pass transfer question is exactly whether "dynamic per-token loop allocation" can work when intermediate passes were never trained to emit. BUT the paper is the first direct evidence that *speculative looping beats external drafting even on cost* in-loop — the same question our Floodgates-vs-DFlash2 A/B (wave52 §2 decisive probe) is designed to answer. **Action: draft/训练 line — when the repo drops, extract (i) the loop-position-aligned KV layout (directly comparable to our per-visit KV allocation), (ii) the acceptance-at-position curve for E=0 non-elastic drafting on the 4-loop model — that is the honest prior for Inkling's 3-pass fixed setting. No new probe; this folds into the existing Floodgates gate-B queue position.**

**Sources.** https://arxiv.org/abs/2512.02830 , https://arxiv.org/html/2512.02830v1 .

---

## 2. LoopD (arXiv 2612.03418) — paper exists, zero community reproduction so far

**State.** arXiv abstract confirmed: decoding-based looped generation, reported 2.1-3.5× speedup. GitHub search finds **no implementation** — the Apropo/HF artifacts in the search index are unrelated (a floodgates-copy mislabel was checked and rejected: huggingface.co/api/models/Apropo/LoopD-floodgates returns nothing). As of Dec 4 the paper is 2-3 days old; community reproduction typically lags 1-3 weeks for non-transformers-native architectures.

**Verdict: WATCH.** Same posture as SpecLoop but lower priority (less mechanism detail available). **Action: none this wave; re-scan in wave54. If a reproduction appears, the first thing to check is whether their loop-KV handling assumes varloop training — if yes, it lands in the non-transferable regime per wave52's regime map.**

---

## 3. z-lab/dflash upstream (Dec 2, PR #183) — hybrid-target recurrent-state rollback is now upstream-validated

**Facts (verified against the merged commit 1a3834c3).** DFlash repo v0.1.1: (a) **rolls back Gated DeltaNet recurrent states after partial acceptance**, making `dflash_generate` lossless on Qwen3.5/3.8 hybrid targets (fixes their #172); (b) fixes the DFlash2 convolution when the last verify block is shorter than the kernel; (c) transformers 5.25 / torch 2.15 / MLX 0.32.5 pins; (d) README drops `block_size<=5` advice — on MLX 0.32.5 default block 8 is fastest (4.20× vs 3.01× at block 5 on 4-bit).

**Verdict: ADOPT the confirmation; no code change needed — we already built it.** The significance is validation, not new mechanism: our INK_SPEC_DEFER_REPAIR (landed 12-01, mock 70/70) implements exactly this semantics for Inkling's ShortConv recurrent state, with the same hard requirement discovered independently — *recurrent state must be a pure function of the committed prefix or rollback can never be lossless*. z-lab hitting the same bug class on hybrid targets is a two-way independent confirmation of the design constraint. The conv-short-block fix (b) is worth a 10-minute audit of our ShortConv edge handling at partial-accept boundaries. **Action: infra — one static audit pass on ink ShortConv state rollback at partial-window edges, comparing against dflash/model.py +8/-12 diff; skill note updated. Item (d) is a weak signal for DFlash2 block-8 being right-sized on Apple Silicon — consistent with our block-8 drafter, no action.**

**Sources.** https://github.com/z-lab/dflash/pull/183 , commit 1a3834c3.

---

## 4. GLM-5.4 — no tech report; the portable facts remain the wave52 set

**State.** No formal technical report exists (still: z.ai blog + docs only). Search this wave surfaced only derivative coverage (community summaries, paper-list repos). Nothing new on per-token gate internals or sparse-index reuse beyond what wave52 §1 consolidated: per-token per-pass scalar gate with trained pass-1-conservative/pass-2-aggressive division; cross-pass DSA index reuse verbatim; pass-2 KV = pass-1 sparse + own SWA window.

**Verdict: CLOSE the search; the gate-readout probe already covers it.** The wave52 READOUT probe (measure Inkling's per-pass gate activation ordering on ~200 real decode steps) remains the decisive action and needs nothing further from GLM-5.4. **Action: none — do not re-scan until z.ai publishes a formal report.**

---

## 5. Recurloop (arXiv 2603.02094) + SwiftLoop (arXiv 2603.02117) — scanned, both non-transferable

- **Recurloop** (13B, 2T tokens, iterative parallel refinement): training-architecture work on looped parallel decoding — no inference mechanism for a fixed trained checkpoint, and the parallel-refinement axis assumes training we don't have. **Verdict: DEFER (archive).** Action: none.
- **SwiftLoop** (freezing most loop iterations after the first few): despite the name it targets standard deep transformers reducing inference FLOPs by freezing layer computations — not a looped-model mechanism; overlaps the already-closed pass-reduction direction. **Verdict: CLOSE.** Action: none.

## 6. Sweep negatives

- **2DSD varloop drafter** (wave52 noted release 11-29): no new movement; remains irrelevant to fixed-3-pass.
- **megakernel-zoo**: no commits since 11-23 (the M5 Max track-C guide). The copy+merged-verify pattern stays the reference design; nothing new to mine.
- **nanoattention**: maintenance mode confirmed in wave52 (pivot to Parakeet); no new Inkling commits this window.
- arXiv listing hits "StagedLooping/BanditLoops" style entries: still no retrievable papers (consistent with wave52 §8f — placeholder entries).

---

## Cross-cutting synthesis — what changed since wave52 (2 days)

1. **The fixed-pass drafting question is heating up externally.** SpecLoop (Dec 2) + LoopD (Dec 2-3) both target in-loop drafting; both unverified. Our Floodgates-vs-DFlash2 A/B design is now *the* convergent question across at least three independent efforts. Nothing to change in our queue order, but the probability that a public baseline appears before our A/B completes is rising — a reason to keep the gate-B probe on schedule rather than reorder toward it.
2. **Lossless rollback of recurrent state is now a multiply-confirmed production requirement** (our INK_SPEC_DEFER_REPAIR, z-lab #183 on hybrid targets, plus the nanoattention pipe-state cross-check pattern). Any future verify-path work (merged copy+verify windows) must inherit "recurrent state = pure function of committed prefix" as a hard precondition, not a nice-to-have.
3. **Wave52 priorities stand unchanged**: d2_gate probe first (dispatch bubble), SpecMoE ū(n)<r(n) measurement second, control-plane canvas for training adaptation third. Wave53 adds nothing that outranks them.

## Verification gaps honestly stated

- SpecLoop code repository: referenced in paper, not yet public — mechanism details are abstract-level only.
- LoopD: abstract-only; the 2.1-3.5× claim's baseline is unverifiable until reproduction appears.
- GLM-5.4 gate-direction claim remains single-source (official docs) as in wave52.
- Scan window is Dec 2-4 UTC; arXiv indexing lag means papers submitted Dec 3-4 may be missing.
