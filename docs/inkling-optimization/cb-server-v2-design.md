# CB Server v2 design (ink_serve.h -> pass-composed continuous batching)

2026-11-29. Scope: the `--serve` loop in `engine/src/inkling2/ink_serve.h`
(1..64 BGEN slots). North star from megakernel-zoo: every GPU cycle is a
composed pass carrying rows from many sequences through one weight
streaming; scheduling policy stays host-side on M1 Max (device-side
`sched.h` is B200-scale, not our bound).

Invariants (iron rules, unchanged):
- greedy output byte-identical vs sequential serving, any schedule
- spec paths bitwise-exact vs no-spec (same prompt, same tokens)
- one weight-loading process at a time

## Current state (code-anchored)

What exists and works:
- `run_serve_loop` interleaves chunked prefill with decode
  (`chunk_sz`, `STRATA_INK_PREFILL_CAP` opt-in token budget)
- spec_multi round-robin: one GPU tree-spec step per active slot per
  round, rotated `spec_target` (default ON, commit 49897b6)
- copy-prop (`INK_COPY_PROP=1`): host suffix matcher + merged linear
  verify inside `forward_batch` (compile-verified, GPU A/B pending)
- KV/SC slot-budget clamp for 64 slots; lazy paged KV
- prefix reuse per slot: `cached_prefix` / `prompt_ckpt_prefix` /
  `shared_prefix` + `pin` (#6627)
- `rollback_slot(slot, pos)` primitive already used on partial accept
- BSTAT/PSTAT telemetry, traj_log (INK_TRAJ_LOG) for adapt data

Known defects / missing:
1. **Merged verify exists but is prefill-exclusionary.** `spec_batch`
   (default ON since 711a88c25): all slots draft via `dspark_draft`,
   ONE `forward_batch` verifies every chain — output coherent, near-tie
   prob<0.4 flips remain (not byte-exact vs sequential). The real gap:
   the merged-verify gate `n_pf == 0 && n_dec == n_active` means ANY
   prefilling slot suspends speculation for every decoding slot —
   decode+prefill never share a pass under spec.
2. **No content-addressed prefix cache.** Prefix reuse is per-slot
   lineage only; two requests sharing a system prompt on different
   slots re-prefill fully. mk_target hashes 512-token blocks with
   page refcounts (B200 sched.h); we need the same over paged KV.
3. **No conv-state snapshots.** `rollback_slot` cuts to ANY position,
   but conv/linear-attn state is only correct at positions it was
   computed at; mk_target keeps windows every SNAP (64/256) positions
   (3.8MB each) so rollback targets are snapshot-aligned. Our spec
   rollback currently stays correct only because the chain length is
   bounded — mid-sequence reuse (pin/shared_prefix) needs SNAP points.
4. **No pass composer.** Scheduling is an if-chain, not a priority
   queue; adding verify-merge/preemption cleanly needs one place that
   decides "which rows ride the next weight streaming".
5. HTTP `timings` draft accounting under BGEN is approximate
   (engine counters are right; server-side aggregation per request
   merges admission+BDONE legs).

## Design: PassComposer

```
while any slot active or queued:
    rows = []
    # 1. verify rows: slots with pending draft chains (<=16 rows/slot)
    for s in slots_with_pending_chains: rows += verify_rows(s)
    # 2. decode rows: every active slot's next position (1 row each)
    for s in decoding_slots: rows += decode_row(s)
    # 3. prefill chunks: fill remaining row budget with prompt chunks
    #    (highest-lcp prefix first, then FIFO)
    rows += prefill_rows(token_budget_left)
    logits = forward_batch(rows)      # ONE weight streaming
    dispatch rows -> verify/emit/continue per slot
```

Row budget: verify rows are the expensive ones (expert scatter at
M>=4 ~15ms marginal/row measured; mzk slots amortize expert reads —
unique experts per pass ~64 of 128 pairs). Cap verify rows at 16/pass,
decode rows unbounded (1/slot), prefill fills to `token_budget`.

## Design: KV + state primitives

- **SNAP conv snapshots**: every 64 positions (256 beyond 8K ctx),
  stash conv windows + linear-attn state. `rollback(q)` legal only at
  snapshot positions; chain partial-accept rollback already lands on
  recent snapshots (chain <= 16 < SNAP, take floor to last SNAP).
- **Prefix cache**: hash of 512-token blocks -> page list + refcount;
  admission looks up longest hash-chain match before assigning a slot.
  mzk numbers: 0.5GB of snapshots at 32K ctx — at our 8K, trivial.
- **Preemption** (later): lowest-priority slot rolls back to last SNAP,
  pages returned to cache with refcount kept; resume = prefix-hit.

## Cut order (each independently shippable)

| # | Item | Gate | Payoff |
|---|------|------|--------|
| 0 | Verify-row near-tie numerics: prob<0.4 argmax flips between batched and M=1 rows (documented 2026-11-28); StepBatch already carries per-row (slot,pos,tok,want_logits) — pure numerics diff protocol, no API work | precondition for byte-exact claim on 3 | unblocks full merge |
| 1 | PassComposer v1: decode+prefill row merge only (no verify); byte-exact check vs today | A/B bit-exact | scheduling headroom |
| 2 | SNAP snapshots + snapshot-aligned rollback | unit: rollback(63,64,65) equivalence | unblocks 4,5 |
| 3 | Verify+prefill concurrent merge: drop the `n_pf==0` exclusion so verify rows ride with prefill chunks | bit-exact + acc% unchanged + tok/s | the real CB win |
| 4 | Prefix cache hash chain (512 blocks) | hit-rate counter on traj traffic | TTFT on shared sys prompts |
| 5 | Preemption policy | queue-depth bench | tail latency under overflow |
| 6 | (far) device-side scheduler | only if host sched shows in TPROF | dispatch overhead |

Acceptance per item: byte-identical greedy streams vs sequential
baseline + TPROF pass-time evidence (not tok/s noise).

## What we deliberately do NOT copy from mkserve/mk_target

- Host python scheduling loop at per-step granularity (they're offline
  single-seq; our proto loop already multiplexes)
- MX-format weight layout experiments — SQ-10 pack is our format
- `MK_PREFILL=fast` GEMM prefill default: keep exact; revisit under
  prefill pass-skip (ctrlgate/loopgate) work

## 2026-11-29 update: cut 2 SUPERSEDED + cut 4 implemented

**cut 2 (SNAP snapshots) downgraded**: analysis of the Metal backend shows the
rollback/pin machinery is stronger than this document assumed - the O(1)
verify/tree rings and the prompt-end checkpoint (#6627) already handle every
rollback the scheduler performs. SNAP conv snapshots only matter for preemption
(cut 5), and the original 64-position cadence is too expensive (conv state ~
14MB/position/slot: 48 visits x (3*1024 kv + 3*2304 hidden) floats); sparse
snapshots force costly replays. Revisit only when preemption is implemented,
with per-position cost measured first.

**cut 4 (prefix cache) implemented** (INK_PREFIX_CACHE=1 default, INK_PFX_BLOCK=512,
INK_PFX_BUDGET_MB=512): content-addressed cross-slot prompt-state cache.
- Backend primitives: `export_prompt_state` / `import_prompt_state` /
  `prompt_state_bytes` (ink_backend.h). Metal serializes the checkpoint state
  (SWA rings, ShortConv histories, DSpark frnn + ring layers) into a heap blob
  (magic 'PST1'). NO global KV copy: positions < boundary are read-only for a
  given token prefix, and the remaining prefill rows rewrite the same tokens
  by construction - correctness rests on the resume tokens being identical,
  verified host-side before import.
- CRITICAL correctness constraint (analysis this session): reuse is only sound
  when the two requests share the prefix FROM POSITION 0. Mid-aligned overlap
  must NOT resume: cross-attention at later positions reads global KV of the
  pre-boundary tokens, which a mid-aligned import cannot reconstruct.
- Save: when chunked prefill crosses a block boundary (take is capped so the
  boundary lands exactly), export_prompt_state captures into an LRU pool.
- Restore: prepare_req falls through same-slot lineage reuse first (always
  longer-or-equal for continuations), then pfx_lookup + import into the fresh
  slot. LRU eviction by bytes.
- Mock regressions (test_shared_prefix PrefixCache class, 33/33 total PASS):
  cache hit without prompt checkpoints (anti-vacuity gate: reuse==64 is only
  possible via the cross-slot cache), misaligned overlap rejected, divergent
  prefix rejected, donor-still-active concurrent hit byte-exact vs cold.
- GPU A/B pending (single-weight-process rule; bench occupying GPU).

## 2026-11-29 update 2: cut 5 (preemption) implemented + two scheduling bugs found

**cut 5 (preemption) implemented** (INK_PREEMPT=0 disables, default on):
- Admission queue: GENERATE/BGEN lines that find no free slot queue host-side
  (QUEUED protocol line). On every loop pass the head of the queue admits into
  a free slot; with every slot busy it preempts the NEWEST prefilling slot
  (never a decoding one). The victim's prompt state at its current prefill
  position is exported into the cross-slot prefix cache (preempt_rescued
  counter), then it requeues slot-free (a GENERATE line), so its restart costs
  at most the un-cached tail.
- PREEMPT <slot> pos=<n>/<len> rescued=<0|1> protocol line for observability.

**Two scheduler bugs found and fixed during bring-up**:
1. Front-requeue livelock: the victim was originally requeued at the FRONT of
   the pending queue. It re-admitted into the slot it had just vacated before
   the waiting request was popped, the jumper preempted it again, and the two
   ping-ponged forever. Fix: victim requeues at the BACK behind the jumper,
   marked rescued; a rescued victim never TRIGGERS a new preemption (it is
   admitted strictly in FIFO order instead). Without the rescued marker the
   same ping-pong reforms one level deeper.
2. Idle-queue deadlock: when every slot happened to finish before a queued
   line was drained, the loop reached the blocking wait_next() with a
   non-empty pending queue and slept forever - nobody would ever write stdin
   again. Fix: the blocking read is skipped whenever the admission queue is
   non-empty.
3. (observer artifact noted during debugging, not an engine bug) Python
   buffered readers pre-fetch pipe bytes, so select() on the fd misses them:
   several reproduction scripts reported false "silence". Raw non-blocking
   os.read confirmed the cross-slot cache resume path was correct all along:
   RESUME 128 -> PP 181/182 -> cold-exact tokens.

**Test harness anti-vacuity upgrade**: mock backend gained
INK_TEST_SLOW_MIDPREFILL_MS, which sleeps only on CONTINUATION prefill chunks
(contiguous multi-position runs starting at pos >= 64; decode rows are one
isolated position per slot and never slow down). Without it the mock's instant
forward completes both prefills before the queue jumper arrives and the
preemption test exercised nothing. The test now asserts PREEMPT fired and at
least one rescue export happened (rescued=1), plus cold-exactness of all
three outputs including the victim's.

Starvation note (accepted, documented): a steady stream of new arrivals can
starve a rescued victim indefinitely because it never triggers preemption
itself. Aging is a follow-up if real traffic shows it.

## Amendment 2026-11-29: CopyLoop-style shallow screening row type (survey wave 6)

The PassComposer row priority order gains a screening stage informed by
CopyLoop (arXiv 2610.38822): for slots with copy-proposal chains beyond
the verify-row budget, propose chains may be PRE-SCREENED at reduced pass
count (INK_PASSES=1 style, cheap) — the shallow pass acts as a rejection
filter, not an oracle. Survivors enter the normal full-depth merged verify,
so the output distribution stays exact even though the screening pass is
out-of-distribution. Cost model: screening row ≈ 1/3 the weight streaming
of a full verify row on the loop core; rejection saves the full-depth row
entirely. Correctness invariant unchanged: greedy byte-identical, because
screening only drops candidates, never alters acceptance semantics of
screened-in ones. Open measurement: the false-reject rate at shallow depth
determines whether this is net-positive on repetitive traffic (26% of
real-traffic requests carry live copy proposals, 44% on repetitive seqs).

Second amendment — D-cut verify economics (nanoattention, MIT):
their r=8 verify costs 45.6ms vs r=1 16.8ms on M3 Ultra; the verify-row
budget in the PassComposer should follow the online truncation rule
r* = argmax U(r)/(t_draft + t_verify(r)) rather than a fixed cap of 16.
The 16-cap stays as the hard ceiling; the composer picks r per pass
from measured marginal row cost (we have ~15ms/row at M>=4 on M1 Max).

## Wave 11/13m amendments (2026-11-29 night)

Landed since this document:
- **Concurrency-tiered chain depth** in merged verify: `INK_SPEC_NDT` table
  (default 1-2 slots -> depth 4, 3 -> 2, 4+ -> 1). Basis: vLLM Dynamic-SD's
  BS-tiered static table + vllm-metal's MTP measurements (+20% conc-1, +0%
  conc-8). Our verify-row marginal cost (~15ms) is far above GPU-server
  economics, so our tiers drop depth earlier. Online r* truncation (D-cut)
  remains a follow-up measurement — needs per-position acceptance stats on
  real traffic, cheap now that VERROW_DUMP exists.
- **fp16 regression root-caused and fixed** (see SKILL.md wave 13m): all
  pre-fix measurements involving fp16 attention are invalid; any number
  this document cites from 2026-11-29 17:00-20:00 must be re-verified.

Reprioritization from survey wave 11 (research/survey-wave11.md):
1. **Cross-pass KV topology measurement is now critical-path** (was a side
   quest): LoopKV (arXiv 2611.04137) shows KV size is the FIRST batch-scaling
   constraint for looped models. Whether Inkling shares KV across passes
   decides both PST1 blob size and the batch ceiling model. Measured data
   exists for attention-index correlation (crosspass-attn-measure.md: global
   layers 0.76+ mass reuse) but NOT for KV bitwise sharing — different
   question, needs its own probe.
2. **PassComposer validated externally**: vllm-metal's packed-varlen single
   forward mixing prefill/decode/verify rows is exactly the cut-1 row model,
   proven on Apple GPUs by an industrial implementation. Proceed without
   further de-risking of the concept itself.
3. **Component-vote reuse semantics** (SGLang unified radix cache): cut 4's
   mid-alignment rejection is confirmed correct; when implementing, model
   reuse-eligibility as an intersection of per-component validators (FULL
   attention: path-reusable; SWA: tail-window only; ShortConv/linear state:
   exact snapshot positions, copy-on-write before mutation).

Backlog additions:
- **Per-token logprobs in the serve protocol** (GRPO importance-sampling
  prerequisite): cand-rows and fused-argmax never materialize full logits,
  so a logprob of the emitted token requires either (a) a full-logits row
  for sampled steps, or (b) accepting top-K-only logprob approximation with
  a documented bias bound. Decision deferred; the RL data collection can
  start with near-on-policy data (short staleness) where IS ratios are
  close to 1.

## 2026-11-29 update 4: cut 1 + cut 3 shipped — the table needs reinterpretation

**cut 1 shipped** (`40df97864`, report `passcomposer-cut1.md`): the implementation
is the scheduling if-chain refactored into an explicit priority chain
SoloSpec > MergedVerify > Coalesced — byte-identical, mock 34/34. The table's
"decode+prefill row merge" payoff description does NOT match: prefill/decode row
merging inside one forward does not exist in this architecture (position-exclusivity);
what shipped is deterministic pass ordering, which is what the later cuts actually need.

**cut 3 shipped** (`aefe6f73b`, report `passcomposer-cut3.md`, mock 39/39, 12-scenario
byte-identity incl. cap-uncapped equivalence): implemented as **shared row budget**,
not as "drop the n_pf==0 exclusion" — that exclusion was already lifted earlier by
INK_SPEC_BATCH_PREFILL / INK_VERIFY_MERGE_PREFILL. What shipped:
- `INK_VERIFY_ROW_CAP` (default 16, 0=off): merged verify allocates chain depth as
  fair share `min(tier, floor(cap/n_eligible)-1)`; oversubscription rotates slots
  across passes via a cursor (no starvation); solo chains clamp to cap-1.
  Default-tier traffic never binds the default cap — existing schedules unchanged.
- `fill_prefill_rows`/`consume_prefill_rows` unified: the coalesced pass and the
  vmerge experiment now consume one budget object (`max(chunk_sz, n_active)`
  clamped by `prefill_cap`); numerically parity-preserving under defaults.
- The pseudocode's single-pass deduction semantics (`prefill_rows(token_budget_left)`)
  presumes verify+prefill rows in ONE forward, which the priority-chain architecture
  deliberately avoids; cross-kind deduction exists only as opt-in `INK_VMERGE_DEDUCT=1`.
- `INK_ROWBUDGET_LOG=1` per-pass stderr telemetry.

**Semantics of this table going forward**: rows 0/1/3 in the table are now better
read as *capabilities* than as the literal items written: row 0 (near-tie numerics)
is still open and is the LAST remaining precondition for a byte-exact claim on
merged verify (VERROW experiment queued in gpu_queue13); row 1 and the merge part
of row 3 are superseded by the priority-chain + shared-budget reading above.
Remaining open cuts: 6 (device-side scheduler, far) and the unified-row pass that
the original pseudocode implied — do not start it without first re-measuring
whether pass-kind mixing beats the current separation on real GPU TPROF.

## 2026-11-30 wave28d amendment: batch-ceiling model must use execution-side marginal cost

The concurrency-tiered chain-depth table (`INK_SPEC_NDT`) and any batch-ceiling
model in this document were calibrated against a "~15ms/verify-row" marginal
that the wave28d terminal audit (research/verify-width-amortization.md) has
now decomposed:

1. **Traffic is already ideal-merge.** `ink_moe_plan` buckets M×8 pairs by
   expert on-GPU; each unique expert's weights stream exactly once per visit.
   There is no per-row-independent-matvec slack to reclaim. Adding batch rows
   is NOT free in the naive batch-1 sense either: routing entropy makes the
   unique-expert set grow near-linearly with row count (M8 ~24 experts/visit
   ≈ 3.2GB/step vs the 1.07GB absolute floor). **CB batch scaling in the MoE
   trunk is bounded by routing entropy, not by kernel organization.**
2. **~70%+ of the row marginal is execution-side, not bytes** (expert phase
   sustains only 28-40% of DRAM bandwidth). This is the optimistic part:
   utilization gains (INK_MOE_FUSE gu/dn barrier removal, C2-lite slot
   constants, split-unit shutdown) shrink the marginal WITHOUT touching the
   traffic floor. Every such gain must trigger a re-derivation of the tier
   table: t_ver_ms constants are a function of kernel organization, not hardware.
3. **Design invariant going forward**: do not write batch-ceiling or
   depth-tier arithmetic against fixed ms constants. Expose the planner cost
   model as a measured quantity (INK_TVER_BASE/INK_TVER_MARG env calibration
   after each kernel change; planner_recalib.py consumes VERROW dumps to
   validate against observed acceptance).
4. **Where batch rows ARE nearly free**: attention/SWA/conv state work scales
   with total tokens, and trunk weight reads (attention/embeddings/loop
   control) amortize fully across rows. The MoE expert phase is the ONLY
   near-linear component — CB server batch sizing should treat the expert
   phase as the marginal-cost term and everything else as amortized.

This amendment does not obsolete the priority-chain/cut-1-3 architecture;
it corrects the cost inputs to the scheduling decisions inside it.


## 2026-11-30 update 5: CopyLoop shallow screening — KILLED by wave28 shallow-logits verdict

The CopyLoop-style screening amendment (propose chains pre-screened at INK_PASSES=1)
is dead on the same mechanism that killed shallow-logits drafting: Inkling's fixed-3-pass
checkpoint has no all-depth supervision, so pass-1 logits agree with final logits only
1.9-2.4% of the time (measured, wave28). A rejection filter with that fidelity false-rejects
the vast majority of GOOD proposals — the economics invert: screening cost (1/3 of a full
row) is paid on every candidate while almost all survivors are random. The CopyLoop paper's
screening works because CopyLoop's target model family trains shallow-exit consistency.
Do not implement; if a shallow screen is ever wanted it requires the Floodgates adapter
training line (folded into dflash2 retrain).

## 2026-12-01 update 7: near-tie margin audit — merged-verify byte-exactness precondition measured CLOSED

First real-traffic margin measurement (verrow dumps from q42 live-rerun, 723+629 rows,
`STRATA_INK_NO_AMAX=1` exact-unembed path): the "near-tie flips break merged-verify
byte-exactness" precondition is **closed as a non-issue for output correctness**:

- top1-top2 margins on decision rows are overwhelmingly decisive: median margin 15.1/13.8
  logits, p5 = 0.63/0.57. Rows within sub-logit noise (<0.5) are 1.0-5.6% and cluster on
  REJECTS (5.6-6.8%) not accepts (0.9-1.0%).
- Critically: even if batching-induced rounding flips a marginal verdict, **the final output
  token distribution is unchanged** — verify recomputes target logits on the candidate path;
  acceptance decisions only change HOW MANY draft tokens ride along, never WHICH token the
  target emits. A flipped marginal reject/accept costs at most one verify row of throughput,
  never correctness. Byte-exactness of the OUTPUT is guaranteed by construction (greedy
  verify), and q52's byte-identity gate confirms it end-to-end.
- What remains open is narrower: the per-row verify economics tail. 25.8% of verify rows
  are spent AFTER the first reject in a chain (pure waste) — this is the D-cut truncation
  motive (q53 calibration in flight), not a correctness issue.
- Reject-side margin distribution is actionable for draft-side confidence gating (DLoop):
  reject margins skew small (p50 5.4-6.9 vs accept p50 25.9-30.2) — the target itself is
  uncertain on rows the draft gets wrong, i.e. draft quality, not verify numerics, bounds
  acceptance. Reinforces that acceptance gains come from drafter training, not verify surgery.

## 2026-12-01 update 6: wave38 ecosystem cross-validation — merged-verify is now industry standard

Independent convergent evidence (survey-wave38.md): Splash 1.7.0, oMLX, and MTPLX all
shipped copy-proposal-merged-into-verify in mid-to-late November 2026. Production
thresholds measured on agentic traffic (oMLX): **12-token entry match, 32-candidate cap,
4-miss cooldown of 8 cycles, verbatim-only relaxation to 15 tokens**. The megakernel-zoo
>=5-token figure is refuted for production: 8-11-token copies accept FEWER tokens than
the MTP chain they displace. Our env-tunables INK_COPY_MATCH/INK_COPY_CAP now exist
(ink_serve.h, defaults unchanged at 5/8 pending the copyheavy_ab cell measurement in
queue58); props buffer width currently caps at 16 — raise with tree-verify width if the
w38 config wins.

Three acceptance requirements for any future fused-kernel work, converged from three
independent hazard incidents (our dn-spin wedge, nanoattention f90a5e8 gate spin,
llama.cpp #33175 TOPK_MOE race):
1. full intermediate-buffer visibility to concurrency analysis,
2. bounded spin with a hard iteration ceiling,
3. runtime auto breaker: redo>=2 or slow-streak>=3 permanently disables the gate and
   falls back to the non-gated path (per-process, with stderr witness).

D-cut legitimization: vLLM #70303 merged surprise-weighted verification as a
strict-lossless scorer-only acceptance estimator with online 2x2-Schur-Newton fitting
and zero user parameters. Splash 1.7.0 fits per-cycle verify row count from a measured
cost model at startup. Design invariant updated: depth/row-count MUST be measurement-
driven online quantities in our planner too, never compile-time constants — this is now
the industry-consensus shape, not a research bet.

MTPLX draft-only quantized unembed copy (4/6/8-bit scoring head vs true unembed for
verify) is a candidate for the 358MB/token unembed stream — needs a lossless analysis:
draft-side quantization is quality-neutral for the TARGET distribution (drafts are
proposals, verify decides), so the gate is acceptance-rate neutrality, not byte-identity.
Candidate for a queue leg after queue58.

ProofCache-style bit-exactness (per (format,dtype,width) specialization, stock-vs-fused
bit compare on real call rows, permanent per-specialization fallback on mismatch) is the
correct industrial form of our byte-identical rule — adopt for strata selfcheck when the
fused-kernel program resumes.

## 2026-12-01 update 7: wave39 — ExactLoop rounding-fence + PackLoop row-packing constraint

ExactLoop (arXiv 2611.05150) measured on batch-1 decode: fusion value comes from ELIMINATING
small kernels, not from merging loop submissions (merge alone measured 0.99× — net-negative
once accounting overhead). Fused small-kernel paths reach 1.11–1.59× with 1014/1014 bitwise
identical outputs when rounding order is fenced. Design consequence for the PassComposer work:
the megakernel attack order should rank candidate fusions by (number of small kernels removed)
× (per-token frequency), NOT by how much scheduling overlap they create. Any fusion whose
motivation is "the two passes can share one command buffer" is a non-goal.

Rounding-fence acceptance protocol (adopted verbatim into our byte-identical rule):
a fused kernel candidate must reproduce the unfused reference bitwise across the full decode
path, per (format,dtype,width) specialization, on real call rows — approximate fusion is both
slower (measured) and lossy, so there is no "close enough" tier.

PackLoop serving principle (wave39): speculative tokens must be packed into rows the engine
ALREADY reads — drafting that requires additional weight or KV reads loses its advantage at
batch scale. For CB-server v2 this pins the merged-verify invariant: the verify window must
ride the exact rows the main trunk reads for its own tokens; any draft form that forces a
second read pass over the same weights (e.g. a separate shallow pre-pass per request) is
structurally disqualified at high concurrency. This is the batch-scale counterpart of the
single-request marginal-cost analysis already in this document.

## 2026-12-01 update 8: nanoattention single-sync 解剖 + repair-forward 处置判决

来源：research/nanoattention-pipeline-anatomy.md（Zeno，f90a5e8 行号级引用）。

**架构判决**：nanoattention 152 tok/s 的全部秘密 = 形状静态化（mask padding 替代
accept-dependent 形状）+ device 侧 acceptance（pipe_state）+ 单 command buffer
一次 host wait + 早 flush。我们 audit 过的 cycle 内 round-trip 数与他们同级，
**真正的结构差异是 hidden-injection drafter 不交 token-replay 的 repair 税**：
capture_buf 前 kept 行天然是正确的 correction 后 trunk hidden，partial accept
后零重算，trunk rewind 是纯逻辑指针回退（exec.zig:1011-1027，覆写先于读）。

**repair-forward 处置（两级）**：
- 短期（token-replay drafter 存续期）：`INK_SPEC_DEFER_REPAIR` 实验（实现中，
  Ampere）——partial accept 后跳过独立 M=1 repair forward，correction token
  留作下一 cycle 的 row0 输入（position+输入相同的 capture_taps 覆写天然修复
  poisoned tap），代价仅 draft 质量。emission 序列逐字节不变的 losslessness
  论证见实现注释。mock 回归强制双模式 token 流 byte-identical。
- 治本：DFlash2 hidden-injection 复训路线（draft-alignment-plan.md，DAgger 硬
  要求）。解剖确认这是 repair forward 的**唯一**根治路径——不是工程优化问题，
  是 drafter 架构选择问题。DFlash2 迁移成功后 repair forward 自然死亡。

**采纳队列修订**（替代 update7 末尾的行动序）：
1. 早 flush（dispatch 阈值分段 commit，exec.zig:1283-1294 模式）——零风险半天
2. finishWaitSplit 分段计时——D-cut 成本模型输入，半天
3. D-cut 在线 verify 深度（dflash2.zig:177-274 照抄：survival 幂次、EMA α=0.25
   成本表、单调性 clamp、γ 在线校准 [0.25,4]）——q53 校准腿已在 GPU 队列
4. verify 形状静态化 + mask padding（1-2 天，pipeline 化前提）
5. GPU 侧 acceptance kernel + pipe_state（3-5 天，23 行 metal kernel + _dyn 变体）
6. 性能投机失败计数器自动回退（exec.zig:4066-4069 模式，1 天）
7. rewind 逻辑指针化（2-3 天，需先解决 conv/recurrent state 覆写语义验证）

**d2_gate 旁证**：非 spec decode 的 token 间重叠（下一 token forward 编码在
shared-event gate 后）值得作为 no-spec 保底收益项，独立排队。

## Cross-reference: LoopAhead wavefront (2026-12-02)

arXiv 2611.40037's block wavefront pipeline is the reference architecture for
PassComposer: draft tokens get shallow q1-only verification first, selected blocks
resume from cached q1 states and advance through remaining loop stages j=2..P
incrementally (per-iteration KV carried forward — native to looped models), with
blocks at different pipeline stages coexisting in the batch. Read appendix G.3
(cache identity / reusable computation) and G.4 (work accounting equivalence)
before finalizing the SNAP/verify-pass design here. See
research/loopahead-integration-assessment.md for the adoption-order analysis.

## Update 9 (2026-12-03): wave53 external-evidence audit — plan revisions

Linnaeus's wave53-cbserver survey (research/wave53-cbserver.md, 24 sourced
claims) overturns two planks of this design and re-prioritizes the rest:

1. **KV/conv snapshots: CUT.** Our own 2026-11-29 analysis already showed conv
   state is 14MB/position/slot, making SNAP snapshots a memory absurdity; the
   survey confirms no production engine does rollback-via-snapshot for this
   reason. Cut 2 and the preemption plank that depends on it are REMOVED.
   Partial-accept rollback stays limited to the chain tail (positions still in
   the rolling window), which is what the engine already does.
2. **Merged verify during prefill: demoted from "the real CB win" to experiment.**
   SGLang's `--enable-mixed-chunk` defaults False; vLLM documents small token
   budgets as required to protect ITL; mlx-lm decodes first and prefills
   separately. Nobody ships this as default. Cut 3 stays behind
   INK_SPEC_BATCH_PREFILL as an A/B, not a default.
3. **PassComposer cut 1 expectation reset: ~0.** It's an if-chain→enum refactor
   with no row merge across pass kinds. Keep as hygiene, not a perf item.
4. **copy-prop: keep the gate, not a main line.** nano real-world five-turn
   traffic shows 22.83 tok/s — the copy path is not where the time goes.
5. **The actual big wins, re-ordered:**
   - **acceptance length** — nano's 2.58× is entirely mean_step 4.63. NOTE:
     the survey's "turn on EMAK" recommendation is superseded by local
     evidence (SKILL.md line 4558): EMAK was RETIRED — q37 negative on the
     chain fallback path and its depth signal conflicts with D-cut (the
     margin-discriminator depth controller, offline replay +11.3%, gates
     passed). The correct adaptive-depth mechanism for us is **D-cut**, not
     EMAK; D-cut port is already specified in dcut-port-spec.md and sits at
     the head of the adoption queue.
   - **prefix cache** (cut 4) — already implemented per earlier updates; biggest
     single TTFT win on agent traffic. Push to production default.
   - **bytes per token** — unembed is 358MB/token, the second-largest byte
     stream; harder than any scheduling work but bounds everything.
   - The 152 tok/s nanoattention headline is single-sequence speculative, NOT a
     batching number: decode is always 1 row in their engine. Bandwidth-normalized
     to M1 Max it is ~29–32 tok/s, i.e. parity with us. There is no scheduling
     magic to copy; the gap is draft quality (see wave53-draftalign).

## 2026-12-03 update 5: nanoattention 内核解剖移植计划(Lovelace 报告 research/nanoattention-kernel-anatomy.md)

### 已核实的对照事实(修正解剖报告的假设)
- **我们的 sf4 kernel 已经是原格式 NVFP4 原位消费**(ink_metal_codecs.metal ink_linear_sf4_mv1:
  packed nibble + E4M3 scales 直接寻址,无加载期转码)——移植清单 #1 大部已完成,剩余差距
  在管线组织而非权重格式。 MXFP8 侧待单独核实。
- INK_EARLY_FLUSH=N 已在 mtl_rt.mm run_graph 实现(分段 commit 不等待,queue 顺序保序)
  但默认关闭且从未 A/B;INK_EF_PROF=1 零行为影响的 encode/gpu 时间比探针也已内置。
- spin-wait(20ms 自旋替代 waitUntilCompleted 线程唤醒)已是默认开启。

### 下一步测量链(GPU 空档时按序执行)
1. **INK_EF_PROF=1 基线测量**:跑现有 canonical leg 的 harness env 加此变量,
   读 stderr 的 enc/gpu 比值。若 encode 时间 >20% GPU 时间 → early-flush 有真实收益,
   激活 INK_EARLY_FLUSH 的 A/B(exact-match gate 先行);若 <5% → 此路关闭,
   气泡在别处(d2_gate 的 waitUntilCompleted 路径才是主战场)。
2. **d2_gate 预编码管线移植评估**(清单 #2,高收益高工程量):nanoattention 把每 token
   ~780µs commit+wake 气泡压到 ~0.6µs;我们的 spin-wait 只解决一半(唤醒成本),
   没解决另一半(GPU 等 host encode 下一 token)。目标位置:M=1 fallback + 小批次 verify。
   移植必须带失败重算路径(他们 v0.3.6.1 修过 gate 等待期 logits 被覆盖的 race)。
3. **MoE fused topk+group+tiles 单 TG kernel**(清单 #7):CB M=1..8 decode 形态正好匹配。
4. **scratch 单 arena + lifetime packing**(清单 #4):消灭 CB 每步 alloc。

### 明确不移植
hidden-LoopCD(原作者自测负收益,与我们 GSM8K 判决互证)、FP32 KV(我们 fp8 更好)、
"152 tok/s"外推(那是 DFlash2 投机+M3 Ultra 自报数,非投机基线只有 55-58)。

## 2026-12-05 update 10: cut 4 correctness repair + spec alignment (this session)

Re-audit of the 2026-11-29 cut-4 implementation against the real Metal kernels
found a **silent correctness hole**, repaired in this commit:

1. **Global-attention KV was never exported.** `ink_attnproj*` kernels read rows
   `[0, qpos]` on every global layer (`k_start = is_swa ? max(0, qpos - win + 1) : 0`,
   ink_metal_ops.metal). The PST1 blob carried SWA rings, ShortConv, and DSpark
   state only — correct for SAME-slot lineage restore (positions < boundary are
   never overwritten by generation, so the live rows stay valid) but wrong for the
   cross-slot import the cache actually performs: the recipient slot's global KV
   rows `[0, boundary)` are uninitialized garbage, so every resumed decode step
   attended over corrupt keys/values. The mock passed 33/33 because the mock's
   global state IS the copied token prefix — the mock faithfully models the fixed
   semantics, which is precisely why this class of bug needs kernel-level audits
   in addition to mock green. Fix: PST2 blob format carries verbatim global-layer
   KV rows `[0, seq_len)` per visit (and DSpark global rows for acceptance
   fidelity); `restore_prompt_checkpoint` writes them back only when present
   (empty on same-slot checkpoints, zero change to the #6627 hot path).
2. **Block-boundary conv state is recoverable — validated, not assumed.**
   The brief's largest stated risk resolves positively: `export_prompt_state`
   captures the LIVE slot state (ShortConv histories, SWA rings, f_rnn) at the
   exact moment chunked prefill crosses a block boundary — `take` is capped so
   the boundary lands exactly. This is the prompt-end checkpoint mechanism
   (#6627) generalized to arbitrary mid-prefill positions; nothing in the conv
   recurrence distinguishes a "block boundary" from a "prompt end". SWA rings
   are positional modulo-stride, so verbatim copy restores bit-identical windows
   even beyond the first wrap. Resume reads only positions <= qpos, which are
   written before use in both cold and resumed paths — the uninitialized tail
   rows are dead weight, never read.
3. **Why copy-blob instead of refcounted page sharing.** mkserve sched.h shares
   KV pages by refcount because its cache is block-paged device memory. Our KV
   is contiguous per-visit `[slots x stride x row]` device buffers with no page
   indirection — the "lazy paged KV" description in the original cut-4 text does
   not match this engine. A shared-page design is impossible without a KV-layout
   rewrite; the blob-copy design is the minimal correct form. Consequently the
   memory lifecycle is bytes-LRU (budget default 512MB, INK_PFX_BUDGET_MB) rather
   than refcount-zero eviction; entries are self-owned and eviction can never
   disturb an in-flight request. Per-entry cost at max_ctx 8K ≈ 268MB fp16 /
   134MB fp8, dominated by global KV — short-prefix hits (512-1024 tokens) are
   the economic case, exactly the shared-system-prompt traffic the cut targets.
4. **Spec alignment with the task brief**: gate `INK_PREFIX_CACHE=1` default OFF
   (was default-on; the A/B control arm must be the default build), block size
   `INK_PREFIX_CACHE_BLOCK` (INK_PFX_BLOCK kept as alias), hit/miss/partial-hit
   counters exported per-request in traj_log (`pfx_hit` field, token depth) and
   aggregate in STATS (`pfx_hits/pfx_misses/pfx_saves/pfx_evicts/pfx_tokens_saved`).
   Hit-rate denominator note: only admissions with prompt_len >= block are
   eligible — shorter prompts are unhittable by construction.
5. **dspark export note (pre-existing, unfixed)**: dsp KV copies use the target
   row width (n_kv*head_dim); the drafter's own head geometry is assumed equal.
   Output correctness unaffected (drafts are proposals), worth a revisit if
   acceptance telemetry diverges between cache-hit and cold admissions.

## Amendment 2026-12-06: LoopAhead source review — draft-source unification + wavefront verification

Read the actual implementation (`/tmp/loopahead-ref`, 6.4K shallow_verify.py is the
readable core; the rest of engine/ is ~2MB of CUDA-graph plumbing). What the paper
calls "online draft automaton" is concretely:

1. **EarlyBonusAutomaton = n-gram over verified context + first-stage top-k injections** —
   their "history drafts" are literally our copy-prop suffix matcher (INK_COPY_PROP).
   This is a strong cross-validation of the copy-prop direction: on six looped models
   the automaton carries a large fraction of accepted tokens. The training-free part
   of LoopAhead is NOT the early-exit logits being good — it is the ngram automaton
   plus the block pipeline. (Consistent with our 12-06 pass-exit probe: early-exit
   logits on Inkling agree with final at 1.1%, useless as a draft source; ngram/copy
   context is the real training-free signal.)
2. **Wavefront verification**: the draft block advances through loop stages
   progressively — stage q1 verified first, accepted hidden states REUSED as inputs
   to deeper stages instead of recomputed. Rejection at stage k aborts deeper compute
   for the suffix. Final-depth logits remain the sole acceptance authority (lossless).
   For Inkling's 3-pass core: pass1 verify of the chain is 1/3 the cost, and since
   our probe shows pass1 predictions are nearly orthogonal to final, pass1 CANNOT
   reject anything meaningful — wavefront staging is only worth it if acceptance
   stats show pass2-vs-final divergence concentrated early. Measure first
   (existing verrow dump + depth-tap); do not build on faith.
3. **Draft-source unification (the actual design takeaway)**: CB server v2 should treat
   draft chains as a merged tree fed by three sources with per-source priors:
   - learned drafter (dspark/DFlash2) — high precision, training cost
   - copy-prop automaton (exists, INK_COPY_PROP) — free, high precision on repetitive
     contexts, zero coverage elsewhere
   - floodgates mask-rows (needs LoRA training, deferred) — the 7.5x ceiling path
   The verify batch dedupes shared prefixes across sources (tree, not chains). Our
   current chain-per-slot merged verify is the tree degenerate case; tree attention
   kernel remains the blocker for the full form.

Do-not-copy confirmed: their executor.py (434K) + draft_tree.py (88K) + request.py
(318K) are CUDA-graph/SGLang-specific plumbing at datacenter scale; the wavefront
SCHEDULE is the idea, the code is not portable to Metal.

## Amendment 2026-12-07: LOON execution-layer ports — packed repair, tile-quantization audit, zero-copy rollback

LOON (2612.05572, deepread `research/loon-deepread.md`) occupies execution-layer
packing in the literature — our novelty cannot come from packing itself, but three
of its measured optimizations port to Metal with different parameters. Ordered by
priority:

> **STATUS UPDATE (same day, post-write)**: item 1 below is ALREADY CLOSED by measurement —
> INK_SPEC_PACK_REPAIR was implemented 12-05 and the true ON/OFF A/B (leg 55, after the
> env-semantics fix) landed 12-07 04:55: speedup 1.004 (neutral), acceptance unchanged,
> byte-divergence 4/8 attributable to rare ulp argmax flips (near-tie base rate 0.5% of
> rows, first-diff positions deep and sparse). Verdict: default OFF, retained as opt-in.
> The LOON 47->17 ratio does NOT transfer because our baseline form is different: parallel=4
> merged verify already amortizes most weight streaming; serial repair is ~31ms against a
> chain throughput where it is a small share. This is the second instance of the same
> evaluation error family as the dcut +11.3% false prophecy: never extrapolate a packing
> win without measuring the target's share of the current critical path first. Items 2-3
> below remain open.
> 


1. **Per-slot serial repair -> packed multi-row repair forward** (highest priority,
   pure host-side restructuring). LOON's controlled replay: split rounds cost 47
   full FFN weight-stream passes vs 17 packed (~2.8× transfer ratio, Eq.5) — and
   M1 Max M=1 decode is the SAME weight-bound regime (their hardest portable
   evidence). Our worst case is structurally identical: when several slots reject
   simultaneously, each repair currently streams the full weight pack per slot
   (the degenerate "sum of ceil(n_r/u)" form). Packing repair rows across slots
   into one forward amortizes the weight stream exactly like StepPack. Design
   note: repair rows share the same KV history only within a slot — cross-slot
   packing must respect per-slot causal masks (RoundKV Eq.8 already solves the
   same problem; our row-batching machinery is the isomorph).
2. **Verify-row count vs Metal GEMM tile quantization audit.** LOON's TileCheck
   monetizes HMX tile-height slack (w=32) for +16.8% — the CHECK content is
   non-portable (Ouro early-exit training artifact; fg-probe CLOSED verdict
   stands on Inkling), but the SLOT DESIGN is unclaimed: free rows in the
   vocab-projection tile are a budget anyone can spend. Metal GEMM threadgroups
   quantize the M dim at 8/16/32 rows — measure what our verify batches waste
   to rounding, then decide what rides the slack (candidates: draft context
   prefetch, probe input rows — NOT intermediate-pass readout checks).
3. **fp8 KV write-layout audit + zero-copy rollback confirmation.** **CLOSED 2026-12-07 (research/fp8kv-layout-rollback-audit.md): 写路径已在投影 kernel 内就地量化直写 attention 消费 layout,无 repack 可消;rollback KV zero-copy + ShortConv O(1) verify-ring,均无重构收益。** RoundKV's
   principle: write KV in the attention kernel's native consumption layout at
   insert time, never repack on read (net -142ms on NPU). Audit whether our fp8
   KV path transposes/repacks between write and consume; if yes the same
   elimination applies. Rollback zero-copy (bytes stay, mask excludes, same-
   address overwrite) — our rollback_slot already cuts without moving KV; confirm
   the conv-state path matches (SNAP snapshots remain the preemption enabler,
   unchanged).

Explicitly excluded: intermediate-pass readout as verify/draft source (CLOSED);
explicit double-buffering (no DMA/VTCM execution model on Metal — the GPU
pipeline overlaps memory and compute implicitly). Attention-dispersion tax
warning (§5.11: 3.8× degradation with more in-flight rounds): our merged-verify
rows share one KV history, so we are structurally exempt — a genuine advantage
over cross-round pipelines, keep it that way when pass-pipelining is designed.

### LOON item 2 resolution (2026-12-07): tile-quantization audit — anchor at rows=8, not 16

Residual analysis of production verify-row costs (spec_cost_table verrow records,
nspec/pf-corrected, n=3..113 per bucket): rows=8 carries a −12.7ms residual against
the linear model (n=113, corroborating the dcut-costscan anomaly), rows 9-12 are
linear, rows=16 shows +31.2ms super-linearity (single-cell provenance, needs
controlled replication before entering the design). Consequences:
- verify_row_cap fair-share allocation should prefer multiples of 8 rows: padding
  rows ≡1-7 (mod 8) up to 8 has NEGATIVE marginal cost — the free-ride budget is real.
- Whatever rides the slack must not be intermediate-pass readout (fg-probe CLOSED).
- rows=16 superlinearity, if replicated, caps merged-verify chain-depth allocation
  at 8 rows/slot-pair even when the cap would allow more — measure before trusting.


## 2026-12-07 wave83 amendment: LOON mechanisms mapped onto PassComposer rows

LOON (arXiv 2612.05572, training-free mobile-NPU looped self-spec system,
1.31-3.94x across 27 configs) — its four mechanisms restated in our vocabulary:

- **StepPack** = "rows ready in the same step share the weight streaming even
  when they belong to different loop rounds." This is exactly the PassComposer
  invariant (one weight streaming carries rows from many sequences AND many
  rounds); LOON validates it on a second hardware family with a harder
  weight-transfer bound than ours. Reinforces that the composer must batch by
  readiness, not by round.
- **RoundKV** = write KV in the attention kernel's native layout, grouped by
  round, so later queries in the same round share a loaded history tile
  without repacking. For us: the loop-pass KV layout in paged KV should be
  organized so that verify rows (which read overlapping prefixes across
  rounds) hit contiguous tiles — a layout task, not a compute task.
- **TileCheck** = use spare rows in the vocab projection's last tile to
  check intermediate drafts early and kill wrong continuations before they
  consume further rounds. Our translation: **the verify verdict for chain
  position i must be computable inside the same forward that produces the
  logits, and a first-reject must truncate the remaining rows of that chain
  before they are emitted as work** — host-side D-cut already does this for
  scheduling; LOON shows the endpoint of pushing the check into the unembed
  itself. Near-term adoption target is NOT the in-GEMM trick (our unembed
  tiling differs) but the ordering invariant: score-then-truncate inside one
  pass, never a second pass to discover a reject.
- **Pipelined weight streaming**: irrelevant on unified memory (no transfer),
  but the moral equivalent is dispatch/compute overlap — the single
  host-side wait per forward (run_graph) is our version of the stall they
  pipeline away. Supports the早 flush queue item.

No new experiments; cross-reference for the PassComposer implementation.


## 2026-12-07 update: activation A/B results + TileCheck scoping + allocation audit closure

**GPU activation verdicts (real-device, sq10)**:
- prefixcache cut4: PASS byte-identity 5/5, prefill 2.85x speedup on 512-token boundary hits.
- passcomposer cut1: PASS byte-identity 7/7, speed parity (0.99).
- copy-prop: PASS byte-identity (32 req).
- **batchprefill (vmerge merged verify+prefill pass): RED — byte-identity 5/7 FAIL**
  (first_diff@125 math rows, length divergence on essay), merged leg also ~30% slower
  with shifted acceptance mix (52% vs 61%). Diagnosis harness `cb_batchprefill_diag.py`
  armed in dropdir 86a (three-arm isolation A both-off / B vmerge / C sbp-only,
  INK_VERROW_DUMP per arm). Until the verdict: PR materials must carry the red annotation;
  default stays unchanged to avoid third-variable churn.

**LOON TileCheck scoping (wave83 mechanism, cost realism on M1 Max)**:
The paper's early-reject inside the output projection saves weight-matrix rows for
rejected chain continuations. On our engine the savings shape is different: verify rows
ride ONE weight streaming regardless; the waste is the logits GEMM compute+readout for
chain positions past the first rejection. Realism check: logits rows are M×V fp32
(V~155k) — a 16-row chain verify reads 16×620KB ≈ 10MB. First-rejection at position 3
saves ~8MB of the 10MB, but ONLY if rejection is detected before/during row readout,
which in turn requires the logits GEMM to stream row-by-row with an early-exit compare
fused in-kernel. Estimated saving per verify pass at depth 4-8: single-digit MB over a
multi-GB weight streaming — **<0.5% of pass bandwidth**. Verdict: NOT worth kernel work
at our scale; the B200-context win does not transfer. The valuable LOON transfer remains
StepPack (cross-token weight reuse — already our PassComposer premise) and RoundKV
(layout discipline, already in place). CLOSED.

**Allocation-hypothesis closure (user's CB allocation-stall theory, falsified)**:
live sampling of the ruler4k serve under real traffic: memmove+bzero+vector insert
~0.2% of CPU; decode is GPU/wire bound, system-level swap thrash is the actual drag.
No allocator rebuild/recompute project. Remaining candidates ranked: pending_queue
front-erase O(n) (trivial fix, low priority), ngram ctx rebuild O(L)/token (~0.1%,
skip), logits resize amortized-zero (non-issue). The real CB lever is KV/weight
capacity reduction (TALA/CED/nvfp4), confirming the compression-first main line.

## Amendment 2026-12-07 (wave90): v2 payoff re-ordering — expert amortization is NOT the prize

MoE-CAP (arXiv 2505.14431) cross-checked against Inkling arithmetic: batch-4 decode
offers top-8×4 = 32 expert-slots per layer per pass onto a 128-expert pool; even
uniform-random routing unions to ~28 distinct — the reuse factor is ~1.14, nothing
like the 4× a dense model gets. Expert-pool saturation arrives almost immediately
as batch grows; "amortize expert weight reads across the batch" is a weak-to-dead
income stream for MoE at small-to-moderate batch.

Design-target reordering for v2, in payoff order:
1. **Dense/attention weight amortization** (~29% of non-expert bytes: trunk attention,
   shared experts, unembed) — scales with batch properly, this is the real byte prize.
2. **Kernel launch/dispatch overhead amortization** (~600 dispatches/step at batch-1;
   merge across rows/slots — the megakernel-zoo direction, orthogonal to batching).
3. **Pipeline overlap of verify windows** (prefill of slot B during decode verify of
   slot A — the batchprefill premise; currently RED on byte-identity, see 86a diag).
4. ~~Expert weight amortization~~ — present but small; do not cite it as a v2 selling
   point, do not size any kernel around it.

Consequence for pending work: the 86a-bpdiag verdict decides whether payoff stream #3
survives; EcoSpec (design/ecospec-port-design.md) attacks the same bytes from the
draft-selection side regardless of batching; nvfp4/TALA/CED compression multiplies
all of the above. None of the reordering changes the pass-composition architecture —
it changes what we claim and what we measure when validating it.

## Amendment 2026-12-13: byte-exactness target formally re-scoped — per-request conservation, not cross-schedule identity

**Evidence now closed (three independent legs converging)**:
1. 86c-bpdiag: vmerge(B) catastrophic vs both-off(A), but sbp-only(C) also diverges from A
   — both batched variants depart from the serial reference.
2. 94-batchinvar: with draft entirely OFF, cross-schedule identity still breaks in 3/4 rows
   (first_diff as early as position 2 on the repeat row). The non-conservation lives in the
   batched prefill/decode kernel numerics themselves, not in speculation.
3. 93-copyprop-solo: copy-prop REJECTED on speed economics (0.821x, -14.5pp) — one of the
   two features that most needed cross-slot byte-exactness is dead anyway.

**Design consequence (binding for all v2 cuts)**:
- The acceptance criterion "byte-identical across arbitrary merge orders" is ABANDONED as
  a v2 gate. It is not achievable on this engine without a kernel-level batch-invariance
  project (fixed reduction orders, batch-size-invariant tiling) that is out of scope and
  out of budget.
- Replacement policy — **per-request semantic conservation**: each request's greedy stream
  must be correct *as if it had run alone with the same numerics*; scheduling variants may
  differ from each other within numerical noise, but no scheduling decision may change a
  request's OWN stream relative to its solo run under identical kernel configuration.
  Verification protocol: same-config-repeat legs (solo-vs-solo, batch-vs-batch) must be
  byte-stable; cross-config comparisons use distributional quality metrics, not byte gates.
- vmerge stays default-OFF not because "it diverges" (everything batched diverges) but
  because its C-vs-A signature was catastrophic-early (0-6 tokens) — a correctness bug
  class, distinct from numerical noise. Retrying vmerge requires the row-ordering fix
  plus a *catastrophic-signature* test, not a byte-identity test.
- copy-prop is dead on economics regardless of exactness; no resurrection path through
  the exactness re-scoping.

**What this changes in the payoff table**: nothing in the 2026-12-07 reordering — dense
weight amortization, dispatch amortization, pipeline overlap remain the income streams.
What changes is the validation harness economics: we stop paying GPU time for
cross-config byte gates that cannot pass, and start paying for solo-stability gates
that actually protect users.

## Amendment 2026-12-14: batch-1 投机死刑实测封口 —— CB merged-verify 成为唯一 amortize 轴

**新证据（specpath-speed-sweep-verdict.md，8×256 greedy 同负载实测）**：
nodraft 30.29 > beam 28.90 > block-nd2 28.49 > nd4 25.21 > nd6 22.51 tok/s。
batch-1 投机在 M1 Max sq10 上全线亏速，机制=roofline 脊线陷阱（字节亚线性 0.35×
但耗时近线性，sq10 ~16 FLOP/byte 在 rows 4-8 正处脊线）。EcoSpec 同案死刑
（routing 依赖 trunk hidden 逐层演化，draft-time 无诚实特征来源）。

**对本文档的约束更新**：

1. **spec_nd 调优轴在 batch-1 关闭**（此前 wave11 的 tier 表 depth 4/2/1 在单机
   decode 已无意义—— nodraft 就是最优）。nd 调优的合理问题域收窄为
   "CB 并发下的 acceptance×窗字节成本"（verify 窗成本结构实测：nd6 全窗 expert
   成本仅线性 0.35×，窗内 marginal 首行 137→第 6 行 64——深度窗的字节经济性
   在 batch 合并语境下反而成立，因为字节流被多 slot 摊薄）。
2. **merged-verify 优先级反向加强**：batch-1 投机的死刑证明单机 decode 没有
   空余算术容量可挖，唯一的 amortize 轴是多 slot 共享权重流——这正是
   PassComposer/merged-verify 的原始动机。12-07 reordering（dense weight
   amortization/dispatch amortization/pipeline overlap）维持不变。
3. **LoopSeer 生存分数槽位分配（survival-score global slot allocation）确认为
   CB 阶段头号吸收项**（2612.10513 已精读 ADOPT）：投机深度不应是静态 tier 表，
   而应由 per-slot acceptance survival 在线估计驱动全局行预算分配——
   与 INK_VERIFY_ROW_CAP 的 fair-share 机制同构但更细粒度。
   H200 width-8 数字不适用，需本地重标定（VERROW dump 工具链现成）。
4. **batch-1 spec 保留边界**：高接受内容（json/code 0.69+）beam 可能转正——
   但这属于 content-adaptive 调度问题，同样只在 CB 语境（多样流量混合）
   下有意义，不恢复 batch-1 nd 调优投资。

**int4 trunk 量化线（并行进项）对 CB 的影响**：若 int4 质量门通过，
trunk attn 字节流 1365→680MB/token 将改变 expert 阶段在总成本中的相对权重
（MoE routing entropy 瓶颈占比上升）——tier 表/成本常数必须按 wave28d 第 3 条
纪律重新实测标定，禁止沿用旧 ms 常数。


## Amendment 2026-12-14: int4-trunk 关闭后的成本模型回退 + 验收口径修正 + byte-economics 终审约束

### 1. int4 前提撤销——成本常数维持 sq10 现状标定

int4 trunk 量化线 12-14 正式关闭（research/gptq-rescue-verdict.md：vanilla gpqa 0.861 +
GPTQ bfcl 0.505 双形态死刑；社区 grant-ai EXL3 V2 独立佐证 dense attention 必须 FP8）。
**上一节"int4 通过则成本常数重测"的条件分支永久不触发**——tier 表/成本常数
按 sq10 字节流（~2.8GB/token）标定即为终态，除非 nvfp4 expert 路径未来落地
（那时动的也是 expert 段不是 trunk attn）。verify_row_cap 的 rows=8 锚定
（12-07 LOON item2）不受量化线影响，维持。

### 2. 验收口径修正：跨调度逐位 → per-request 串行基线逐位（bpdiag-v2 归因结论）

文档头部 invariant "greedy output byte-identical vs sequential serving, any schedule"
按 12-07 bpdiag-v2 证据**操作性重述**：
- vmerge catastrophic（截断/空产出）默认 OFF 升级实锤，永不默认开启；
- sbp 温和发散（3/7 first_diff 142-345）证明行组成随调度变 ⇒ MoE kernel 派发随 M 变
  ⇒ **跨调度变体间的逐位一致在结构上不可达成**；
- 正确验收口径：每个 request 的输出必须逐位等于"该 request 单独串行跑串行稠密路径"
  的结果（per-request 口径）。调度器改变的是行间资源分配，不是单 request 的数值环境——
  这一口径对 CB 的含义：**merged-verify 的合法前提是组成它的每个 slot 的行在该 pass 里
  经历的数值路径与串行一致**（M-dependent kernel 派发是它的主要威胁，
  batch-invariance 探针立项依据，排队在 attnproj-bitwise 后）。

### 3. verify 窗成本结构实测并入 fair-share 分配设计（EcoSpec 遗产）

12-13 marginal 成本曲线（修正 join 后干净口径）：
- 窗内 marginal：首 draft 行 137 → 第 6 行 64（递减 2.1×），锚行 ~262；
- nd6 全窗 distinct (phys,expert) ~951 vs 线性估计 2688（0.35×）；
- 跨窗 marginal diversity 与窗深弱相关（nd1/3/6 = 192/255/335，深度 6× 只换 1.7×）。
设计含义：**verify 槽位分配的正确成本函数是 acceptance yield × 实测 marginal 曲线，
不是线性窗深**。survival-score 全局分配（LoopSeer 吸收项）实现时，
per-row cost 查表应用 VERROW 实测常数，首行最贵的设计直觉是错的——
深行边际成本递减但 acceptance 也递减，最优 nd 在两条曲线的交点，
这正是 survival 估计要在线学的对象。

### 4. x-quant int-dot 基元归档可用性说明

int4 trunk 关闭使 x-quant cache 的投资前提消失，但 harness 验证过的
int8×int4 integer-dot kernel 基元（ink_attnproj_fused_mv1_xq8p，rel 7.3e-08）
保留在库：若 nvfp4 expert 路径或未来 SF4 dense 采用同形态预量化激活，
可直接复用。INK_NO_XQ8P  unset 默认不启用，无生产路径风险。
