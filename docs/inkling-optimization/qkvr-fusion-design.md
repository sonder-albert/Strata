# QKVR-prep mega-fusion design (Target A) — bit-exactness contract, kernel organization, dispatch accounting

Date: 2026-11-30. Author: QKVR kernel agent. Status: **both flavors implemented + harness BITWISE-EXACT on all 11 cases (2026-11-30)**.
Scope: one fused kernel per attention visit replacing the sconv-K + sconv-V + qr-clip + KV-store chain.
Source basis (exact lines, `engine/src/inkling2/metal/`): `ink_sconv4_multi` (ink_metal_ops.metal:569-619), `ink_sconv4_tree` (:1534-1571), `ink_qr_clip_tau` (:769-804), `ink_kv_norm_store_f16` (:806-858), `ink_kv_store_tree_f16` (:1663-1692), `ops_tg_sum` (:87-96); dispatch sites `ink_metal_runner.h:1932-1982`; tree commit `ink_metal_runner.h:3691-3735`. Reference: nanoattention `mk_inkling_qkvr_prep_impl` (`refs/loopcd-rca/nanoattention/src/mega/inkling_fast.metal:4190-4342`); analysis `~/dageno-modelbench/research/nanoattention-port-analysis.md` Target A.

## 1. Per-visit chain being replaced (exact current dispatch list)

Linear (non-tree) mode, per visit:

| # | kernel | grid (TG x threads) | barrier | input deps | outputs / side effects |
|---|---|---|---|---|---|
| 1 | `ink_sconv4_multi` (K) | (slots, 4) x 256, C=1024 | `first_barrier=true` | `b_k_raw`, hist K | `b_k`; hist K write-back; ring save if `save_ring` |
| 2 | `ink_sconv4_multi` (V) | (slots, 4) x 256, C=1024 | true (prefill path excepted) | `b_v_raw`, hist V | `b_v`; hist V write-back; ring save |
| 3 | `ink_qr_clip_tau` | (M, 24) x 128 | **false** | `b_q`, `b_r` (in-place) | `b_q`, `b_r` in-place mutated |
| 4 | `ink_kv_norm_store_f16` | (M, 8) x 128 | true | **`b_k`, `b_v`** (sconv outputs) | kv cache rows (f16 or fp8) |

Tree mode differs in #1/#2 (`ink_sconv4_tree`, grid (M, 4) x 256, non-destructive hist + `raw_save`) and #4 (`ink_kv_store_tree_f16` -> scratch `tree_k/v` instead of cache). #3 is the same kernel with the same args.

Key facts that make the fusion safe and the reduction order reproducible:

1. **Cross-dispatch dependencies are one-way**: qr-clip reads `b_q/b_r`; sconv reads `b_k_raw/b_v_raw`; KV store reads `b_k/b_v`. No kernel in the chain feeds the same-visit input of another kernel in the chain — every input either comes from upstream GEMM dispatches (already committed before the chain starts) or from hist/cache state written by *previous steps/visits*. **No design hard-fail: fusion does not introduce a producer-consumer pair inside the fused kernel that did not already exist as separate memory transactions.** The one true intra-chain dependency (KV store <- sconv output `b_k/b_v`) is exactly what the fusion internalizes.
2. **`b_k`/`b_v` have no consumer other than the KV store dispatch** (verified across ink_metal_runner.h: only lines 610-611 alloc, 1966/1974 consume). Production integration can therefore skip materializing `b_k/b_v` entirely (the harness still checks them to validate the sconv half).
3. `qr_clip` mutates `b_q`/`b_r` **in place** — the fused kernel must do the same (downstream attention reads those buffers).
4. Hist write-back is per (slot, visit, stream) state, looped sequentially in the unfused kernel. In a parallel-row fused kernel the write-back must come from exactly one row's TG — the last token of that slot in the batch (see §5).
5. `ink_attn_res`/`mlp` sconv chains (attn_sconv, mlp_sconv with C=2304) are **out of Target A scope** — separate fusion target (some already partially fused in `ink_sconv4_attn_res`).

## 2. Exact fp32 op-sequence inventory (bit-exactness contract)

Everything below is the identity the fused kernel must replicate literally: same expressions, same parentheses, same lane assignment, same tree shape. Deviations are not "approximately the same math" — they are a different fp32 output bit pattern.

### 2.1 K per-channel sconv (`ink_sconv4_multi` core loop, per channel `c`, per token `m`)

```
h0 = hist[slot].h0[c]; h1 = hist[slot].h1[c]; h2 = hist[slot].h2[c]   (loads, f32)
sw = float4(static_w[c*4 .. c*4+3])                                    (loads)
scale = has_dyn ? (1.0f/3.0f) : 0.4472135954999579f                    (literal; SWA visits has_dyn=0)
acc = h0*sw.x + h1*sw.y + h2*sw.z + cur*sw.w        // left-assoc chain of 4 mul + 3 add, NO fma reassociation allowed
if (has_dyn):                                                          // global visits only
    dt = float4(dyn_taps[m*8 + hd_idx].x..w)        // hd_idx = c>>7
    acc += cur*dt.x + h2*dt.y + h1*dt.z + h0*dt.w   // acc = acc + (((cur*dt.x + h2*dt.y) + h1*dt.z) + h0*dt.w) per compiler parse
y[m,c] = (cur + acc) * scale                        // add then multiply, exact order
```

State rotation: `h0=h1; h1=h2; h2=cur` (register copies). After the last token of the slot, write-back `hist[slot] = {h0,h1,h2}` — **pure copies, no arithmetic, bit-exact by construction**.
Ring save (`save_ring && si==0 && k<8`): writes the rotated state after token k — also pure copies.

**Compiler-contraction note**: the mul-add chains are written exactly as in the original source, verbatim, in the same `using namespace metal` compilation unit. The argument for bit-identity is: identical AST-shaped expressions over identical inputs compile to the same FMA contraction decisions within one compiler version/flags. This is the weakest link of the contract (see §7) — the harness exists precisely because the by-construction argument is empirical, not axiomatic.

### 2.2 Q head clip+tau (`ink_qr_clip_tau` Q half, per head `h`, 128 lanes)

```
tau   = is_swa ? 1.0f : log_pos_tau(pos[m])         // log_pos_tau: 1.0f + 0.1f*log(max(1.0f, float(pos+1)*(1/8192.0f)))
qv    = q[m,h,tid] * q_scale[h,tid]                  // per-lane single multiply
qss   = ops_tg_sum(qv*qv, sh, tid, 128)              // REDUCTION TREE — see below
qfac  = min(1.0f, 22.627416997969522f / (sqrt(qss) + 1e-6f)) * tau
q[m,h,tid] = qv * qfac                               // single multiply, in-place store
```

### 2.3 ops_tg_sum reduction tree — the mandatory replication

```
v = simd_sum(v)                                      // lane order hardware-defined, identical for all 4 simdgroups
threadgroup_barrier(mem_threadgroup)
if ((tid & 31) == 0) sh[tid >> 5] = v                // one write per simdgroup: sh[0..3]
threadgroup_barrier(mem_threadgroup)
r = 0.0f; for i in 0..(nthr+31)/32-1: r += sh[i]     // nthr=128 -> nw=4 -> (((0+sh0)+sh1)+sh2)+sh3
```

Every lane computes the full `r` redundantly. The fused kernel must reproduce: (a) the per-lane input values `qv*qv` on the same lanes (tid = dim index, 0..127, consecutive lanes in one TG); (b) `simd_sum` on those values; (c) the smem round-trip with both barriers; (d) the serial 0..3 accumulation. `simd_sum`'s internal tree is deterministic hardware execution — same instruction + same inputs = same result, and it is the *same instruction sequence* in both kernels.

### 2.4 R head clip+tau (lanes 0..15 only)

```
rv  = r[m,h,tid] * r_scale[h,tid]                    // tid < 16
rss = rv*rv
rss += simd_shuffle_xor(rss, 1)
rss += simd_shuffle_xor(rss, 2)
rss += simd_shuffle_xor(rss, 4)
rss += simd_shuffle_xor(rss, 8)                      // 4-step butterfly over the 16 active lanes
rfac = min(1.0f, 8.0f / (sqrt(rss) + 1e-6f)) * tau
r[m,h,tid] = rv * rfac
```

No `simd_sum`, no smem — 16 lanes within one simdgroup, 4 shuffle steps. In the fused kernel the same lanes of the same TG perform it (the Q unit TG owns both halves, exactly as the original kernel does). The guard `if (tid < 16)` wraps the *entire* block including the shuffles — replicate exactly.

### 2.5 K clip + V RMSNorm + store (`ink_kv_norm_store_f16`, per KV head `kh`, 128 lanes)

```
kv   = k[m,kh,tid]                                   // input = sconv OUTPUT y[m, kh*128+tid]
kss  = ops_tg_sum(kv*kv, sh, tid, 128)               // same tree as 2.3
kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f))
vv   = v[m,kh,tid]
vss  = ops_tg_sum(vv*vv, sh, tid, 128)               // NOTE: sequential reuse of the same sh[] — second tree identical shape
vfac = rsqrt(vss / 128.0f + 1e-6f)                   // INK_RMS_EPS literal
dst  = ((slot*kv_stride + kpos)*8 + kh)*128 + tid    // kpos = is_swa ? pos % kv_stride : pos
store: f16: half(kv*kfac), half(vv*vfac)             // single multiply then one f32->f16 rounding
       fp8: ops_f32_to_fp8e4m3((kv*kfac)*(1/INK_KV_FP8_KSCALE)) — verbatim helper reuse
```

`ink_kv_store_tree_f16` is identical except: no slot/pos computation, dst is scratch `(m*8+kh)*128+tid`, stores are always f16. The K tree and V tree each use their own `ops_tg_sum` call in sequence in the same kernel — both reuse `sh[4]` with the leading barrier inside each call; no cross-contamination because the barrier separates them. The fused kernel replicates this by performing the identical reduction sequence twice in the same order.

### 2.6 Per-unit fusion ownership — why this decomposition is exact

The fusion key insight: **sconv lane `c` and clip lane `tid` of the same (m, kh) are the same memory element**. In the unfused chain, `b_k[m, kh*128+tid]` is written by a sconv kernel lane and read back by a clip kernel lane — a pure round-trip through device memory. Inside the fused kernel, lane `tid` of the K unit for head `kh` computes `y` in a register, then feeds `y*y` directly into the reduction. The value stream is bit-identical; only the memory round-trip is removed. Because fp32 registers preserve the exact bits memory would have held, the reduction inputs are bit-identical.

## 3. Fused kernel organization

### 3.1 Unit decomposition (M=1 / decode hot path)

Follows nano's structure but adapted to our reduction trees:

| unit u | work | lanes |
|---|---|---|
| 0..23 | Q unit, head h=u: Q clip+tau (§2.2) + R clip+tau (§2.4) | 128, reduction over full TG |
| 24..31 | K unit, kh=u-24: per-lane sconv K for channels kh*128+tid, then K clip + f16/fp8 store (§2.1+2.5) | 128 |
| 32..39 | V unit, kh=u-32: per-lane sconv V, then V RMSNorm + store (§2.5) | 128 |

40 TGs of 128 threads per row. M=1: 40 TGs total (5120 threads). Everything inside a unit is TG-local; **there is no cross-TG interaction at all** — no atomics, no spin, no cross-TG memory dependency. AGX-safe by construction (compare the GPU-wedge lesson: never spin-wait across TGs).

Hist ownership: K hist is per-channel — lane tid of K unit kh owns channels 128kh+tid exclusively; the write-back is a pure per-lane copy, no conflict. Only the *row/slot selection* matters for M>1 (§5).

### 3.2 Threadgroup memory

Per TG: `threadgroup float sh[4]` — 16 bytes, exactly as the original kernels. K/V units reuse one `sh` across their reduction — same usage pattern as `ink_kv_norm_store_f16` today. Sconv state is per-lane registers; taps for M>1 rows read device memory directly.

### 3.3 Flavors — entry points sharing one inline impl

- `ink_qkvr_fused` (linear): args = concatenation of the four original kernels' arg lists: q/r buffers + scales + pos + is_swa; `xk_in` (b_k_raw), `xv_in` (b_v_raw), K/V static_w pointers, kd/vd dyn taps + has_dyn; hist_k/hist_v + active_slots/slot_tok_* + ring + save_ring; kv caches + slot_ids + kv_stride + kv_fp8.
  - SWA visits pass `has_dyn=0` and never read `dyn_taps`; global visits pass separate kd/vd tap buffers.
  - `is_swa`/`has_dyn` are runtime `constant int&` args exactly as in the originals (branch selection cannot change bits because it doesn't alter the arithmetic on the taken path).
- `ink_qkvr_fused_tree` (tree): plus `parent_buf`, `raw_save` mirrors, `tree_k/tree_v` scratch outputs replacing cache store (§2.5 tree variant).

Both flavors share one templated inline implementation, mirroring nano's single-source pattern — one expression text, one audit surface.

### 3.4 What happens inside a K unit lane (linear M=1 SWA decode — the phase-2 target path)

```
lane tid, unit kh, row m=0, slot s:
  c   = kh*128 + tid
  h0/h1/h2 = hist_k[s].{0,1,2}[c]          // loads
  sw  = float4 load k_static_w + c*4
  cur = xk_in[m*1024 + c]
  acc = h0*sw.x + h1*sw.y + h2*sw.z + cur*sw.w
  y   = (cur + acc) * 0.4472135954999579f  // literal scale, has_dyn=0 branch
  // hist write-back (this row is the last/only row of the slot):
  hist_k[s].{0,1,2}[c] = h1,h2,cur          // pure copies
  // ring save when active — pure copies, same ownership as unfused
  // now clip+store, y stays in register:
  kv  = y
  kss = <verbatim ops_tg_sum sequence>(kv*kv)
  kfac = min(1.0f, 22.627416997969522f / (sqrt(kss) + 1e-6f))
  store half(kv*kfac) or fp8 at cache dst
```

V unit: identical with `vfac = rsqrt(vss/128.0f+1e-6f)` instead of clip. Q unit: no sconv at all, straight clip+tau in both halves.

## 4. Barrier structure — intra-kernel vs inter-dispatch

Inter-dispatch barriers in the runner are memory-ordering points (`d.barrier=true` inserts a buffer memory barrier before the dispatch): they exist because the sconv output `b_k` is consumed by the store kernel — a producer-consumer relationship across dispatches. Inside the fused kernel the producer and consumer are the **same lane** (or same TG for the clip reduction), so the memory barrier is replaced by:

- register dataflow for the lane-local y value (no barrier at all);
- the two `threadgroup_barrier`s inside each `ops_tg_sum` replication — exactly the barriers the original kernels already execute internally, hence the fused kernel executes the *same number* of TG barriers as the original chain, not more;
- zero cross-TG synchronization of any kind.

The fused dispatch itself carries `barrier=true` once (ordered after the upstream GEMM projections that produce `b_q/b_r/b_k_raw/b_v_raw`), replacing the current 3 committed barriers per visit. The previously barrier-free `ink_qr_clip_tau` (barrier=false) was free because it is independent of the sconv/store chain — in the fused kernel it shares the single ordering point, which is strictly no weaker than required: qr-clip only reads `b_q/b_r` written by the projection GEMMs already behind committed barriers upstream.

Concurrency note: today the qr-clip grid (M,24) executes *concurrently* with the sconv dispatches. In the fused kernel the Q units coexist in one grid — same concurrency, no loss.

## 5. M > 1 rows — in-batch taps (the careful part)

### 5.1 Linear verify/chain batches (`ink_sconv4_multi` semantics)

The unfused kernel walks each slot's tokens sequentially in `slot_tok_idx[off..off+cnt)` order; in-batch predecessors come from the rotating register state. A fully row-parallel fused version would hit a genuine cross-TG write-after-read hazard: rows whose taps fall off the batch start read hist, while the slot's last row writes hist — with no cross-TG sync primitive allowed (and none desired — AGX wedge lesson).

**Adopted resolution — per-slot sequential ownership**: K/V units are per-(slot, stream, kv-head) TGs that loop over the slot's tokens in ascending order *inside the TG*, keeping the exact same rotating-register data flow as the unfused kernel. Rows within a slot serialize inside the TG; slots parallelize across TGs. Cost: up to `cnt` sequential iterations of a handful of FMAs per lane — negligible, these are 1024-wide elementwise ops, not GEMMs. The WAR hazard vanishes because exactly one TG per (slot, stream) exists; hist reads and writes stay inside it. The per-lane fp32 op sequence is then **character-for-character the unfused loop body** — bit-identity for K/V sconv reduces to the verbatim-copy argument alone, no parallelization reasoning needed at all.

Q/R units carry no hist — they stay per-row parallel. Combined grid layout: TG index space `[slots*16 + M*24]`, decoded as `[K units: slots*8][V units: slots*8][QR units: M*24]`. For M=1 single-slot decode: 8+8+24 = 40 TGs as in §3.1.

Ring save: replicates the `si==0 && k<8` ownership verbatim — inside the per-slot loop this is just `if (si==0 && k<8)` on the same rotating values, bit-exact trivially.

M>=16 single-slot prefill uses `ink_sconv4_prefill`/`_commit` in production — **excluded from fused scope** (prefill is not dispatch-bound; documented exclusion, integration decision left to leader).

### 5.2 Tree verify (`ink_sconv4_tree` semantics)

Tree mode is non-destructive by design: hist is never written during verify (commit is a separate step), `raw_save[m]` captures x_in verbatim. Parallel rows are trivially safe — taps resolve through `parent_buf` exactly as in the original kernel:

```
p1 = parent[m], p2 = parent[p1] or -1, p3 = parent[p2] or -1
h2 = (p1>=0) ? x_in[p1*C+c] : hist[2C+c]
h1 = (p2>=0) ? x_in[p2*C+c] : ((p1>=0) ? hist[2C+c] : hist[1C+c])
h0 = (p3>=0) ? x_in[p3*C+c] : ((p2>=0) ? hist[2C+c] : ((p1>=0) ? hist[1C+c] : hist[0C+c]))
```

Conditional chain verbatim — each `?:` selects values, no arithmetic. Since **no hist write-back happens at all** in tree mode, tree rows are embarrassingly parallel: grid (M*40) TGs, one per (row, unit), exactly mirroring §3.1. `raw_save` writes are pure copies. KV store writes scratch `tree_k/v` (f16 only, §2.5 tree variant). Tree fusion is structurally simpler than linear-batch fusion and shares the Q/R units verbatim.

### 5.3 Commit-path kernels — explicitly out of fusion scope

`ink_sconv4_tree_commit`, `ink_kv_tree_commit_f16` run once per verify step (not per-visit chain); they are already barrier-free concurrent dispatches inside one `run_graph`. Nothing to gain, left untouched.

## 6. Dispatch and barrier accounting (vs analysis estimate)

Per visit, linear decode (M=1) — the chain actually dispatched today (ink_metal_runner.h:1932-1982, `is_tree=false`, M<16):

- dispatches: sconv K, sconv V, qr_clip, kv_store = **4**
- committed barriers: sconv K (true), sconv V (true), qr_clip (false), kv_store (true) = **3**

Per 48-visit decode step: **192 dispatches / 144 barrier points** in scope. Post-fusion: 48 dispatches / 48 barriers.
**Net per decode step: −144 dispatches, −96 committed barriers.** Verify step (tree): the same 4 dispatches / 3 barriers per visit pre-fusion (tree sconv/store variants count the same) → same −144/−96 per verify step.

Reconciliation with the analysis estimate (−200~290 dispatches/step): the estimate counted "ring/commit side dispatches" as if they were separate per-visit dispatches. Verified against the runner: (a) ring save is *inside* `ink_sconv4_multi` (no extra dispatch); (b) tree-commit dispatches are per-verify-STEP, not per-visit, and out of fusion scope; (c) the attn/mlp sconv chains are Target A-external. **The honest, verified number is −144 dispatches/step for decode and −144/step for tree verify; a combined draft+verify cycle saves ~288 dispatches across its two steps.** The −200~290 per-step estimate holds only when counting a full decode+verify pair or additionally folding the prefill `ink_sconv4_prefill_commit` (out of scope). This correction does not change the ranking: the chain remains the most concentrated latency-serialized elementwise block in the step — the 8-13ms bubble attribution (SKILL:247-252) covers exactly these small ordered dispatches.

## 7. Bit-exactness argument — full chain and its weak links

Claim: fused output is bit-identical to the unfused chain for every input, every M, every flavor. Argument chain:

1. **Value identity**: every fused lane computes its output from the same input elements as the corresponding unfused lane — same buffer contents, because fusion removes only the b_k/b_v memory round-trip, and registers carry the exact bits memory would have carried (no reformatting anywhere in the chain).
2. **Expression identity**: all arithmetic expressions copied verbatim — same operators, same parentheses, same literals (`0.4472135954999579f`, `22.627416997969522f`, `1e-6f`, `INK_RMS_EPS`), same `?:` selection chains, same guard conditions.
3. **Reduction tree identity**: `ops_tg_sum` replicated exactly — lane assignment (tid == dim index), `simd_sum` first, two `threadgroup_barrier`s, smem write by `lane%32==0`, serial 0..3 accumulation in every lane. R-head 4-step shuffle-xor butterfly replicated with its `tid<16` guard.
4. **Reduction input identity**: per-lane inputs to each reduction are bit-identical (by 1+2).
5. **simd_sum/shuffle hardware determinism**: same instruction, same lane values, same lane order → same result. simd_sum's internal expansion is fixed per compiler/GPU family; identical call sites in both kernels within the same compilation unit and flags produce the same expansion.
6. **Store conversion identity**: `half(x)`, `ops_f32_to_fp8e4m3` reused verbatim; one rounding each, same input bits.
7. **State write-back identity**: pure copies, conditional ladders copied verbatim.
8. **log_pos_tau**: same inline function text compiled in the same translation unit with the same math flags.

Weak links (ordered by risk):

- **W1 — FMA contraction divergence**: Metal clang may contract `a*b + c` differently in two different kernel bodies even for identical expression text (surrounding code affects contraction). Mitigation: verbatim text + same file + same compile unit; empirical gate: harness memcmp over randomized inputs incl. clip-triggering magnitudes. If a mismatch appears: restructure with explicit temporaries or contraction-breaking idioms. Nano's own docs admit this failure mode exists in principle.
- **W2 — `log` implementation identity**: both kernels call `metal::log` in the same compile unit → same inlined implementation. Low.
- **W3 — lane/row scheduling nondeterminism**: none by construction — no atomics, no cross-TG ordering dependencies, no memory races (§5.1 per-slot TG structure eliminates the WAR hazard for linear M>1; tree mode has no hist writes at all). Any nondeterminism would be a bug, not numeric tolerance.
- **W4 — b_q/b_r in-place mutation ordering**: attention consumes after the kernel's committed barrier; no intermediate reader exists in either chain. None.
- **W5 — `1.0f/3.0f` literal**: compile-time constant both sides. None.
- **W6 — dyn_taps float4 alignment**: byte offset `(m*8+hd)*16` — 16B-aligned. Same both sides. None.

Harness verdicts are reported per-case; any mismatch localizes to the specific unit (Q/R/K/V) and position, identifying which link failed.

## 8. Harness design — `ink_qkvr_bitwise_check.cpp`

Mirrors `ink_attnproj_bitwise_check.cpp`: standalone binary, compiles `ink_metal_ops.metal` at runtime, synthetic fixed-seed inputs, zero weights loaded, seconds on GPU, safe alongside the serving queue.

Cases:

| case | mode | coverage |
|---|---|---|
| M=1 SWA ring, f16 store | linear | decode hot path — phase-2 target |
| M=1 SWA ring, fp8 store | linear | fp8 conversion path |
| M=1 global dyn taps, large pos (tau != 1) | linear | has_dyn branch, log_pos_tau |
| M=3 linear single-slot | linear | in-batch sequential taps, hist write ladder, ring save |
| M=5 tree, random parent dag | tree | parent chain taps, raw_save, tree scratch store |
| clip inactive vs active heads | all | magnitudes tuned so some heads clip and some don't |

Method per case: fill synthetic inputs (fixed-seed RNG; mixed magnitudes 1e-3..30 to hit clip branches); snapshot initial hist/q/r/kv-cache state; run the unfused production dispatch sequence verbatim (same grids, same args, same barrier flags); save outputs; restore all mutable state bit-for-bit; run the fused kernel once; memcmp every output class:

1. `b_q`, `b_r` — in-place post-clip values
2. `b_k`, `b_v` — sconv outputs (validated even though production integration may skip materializing them: they are the reduction inputs, so a mismatch here localizes to the sconv half)
3. KV cache rows at target slots/positions (f16 bits or fp8 bytes) / tree scratch
4. hist write-back slots (K and V)
5. ring save rows when save_ring active / raw_save in tree mode

The reference chain runs through `run_graph` with the same dispatch structure as production. PASS = zero mismatched elements across all cases.

## 9. Integration contract (leader's part, not this agent's)

- Write scope of this agent: new kernels appended to `ink_metal_ops.metal` (entry points + shared impl), `ink_qkvr_bitwise_check.cpp`, CMake target, this doc. `ink_metal_runner.h` untouched.
- Integration site: ink_metal_runner.h:1932-1982 — replace the 4-dispatch chain with one dispatch per visit; `b_k`/`b_v` become optional (attention reads only caches).
- `sc_ring_k/v` ring save, qkvtap probe copies unaffected — they snapshot upstream buffers before the chain.
- Verify gate: `--spec-check` BITWISE-EXACT unchanged greedy stream; plus this harness PASS.
- Defer decision: M>=16 prefill fused path (uses `ink_sconv4_prefill`/`_commit` — separate shape; prefill is not dispatch-critical).

## 10. Implementation status (2026-11-30)

**Done — linear flavor `ink_qkvr_fused`**: full generality, not just M=1: SWA/global (dyn taps), f16/fp8 store, ring save, multi-row linear batches M=1..8 via the §5.1 per-slot TG structure. Harness `ink_qkvr_bitwise_check` (8 cases: decode hot path, ring save, fp8 RNE ladder, dyn+tau, M=3 in-batch, M=3 dyn ring, M=8 fp8 ring, pos%stride wrap boundary) — **all BITWISE-EXACT, zero mismatched elements across every output class** (q/r in-place, k/v sconv outputs, cache bytes, hist write-back, ring rows). The W1 FMA-contraction risk did not materialize on Apple clang for these expression shapes.

**Tree flavor `ink_qkvr_fused_tree` landed same day**: rows embarrassingly parallel (M*40 TGs), verbatim parent-chain tap conditionals + tree f16 scratch store. Tree harness cases (branching dag SWA, dyn-taps global tree, M=8 deep chain) all BITWISE-EXACT including raw_save and tree scratch byte comparisons.

**Pending**:

1. b_k/b_v write elision in production integration (leader decision — the kernel already writes them only because the mirrors exist as separate buffers; the integration may pass scratch or drop the outputs entirely).
3. Production integration at ink_metal_runner.h:1932-1982 — out of this agent's write scope.
4. M>=16 prefill exclusion stands (uses ink_sconv4_prefill — separate shape, not dispatch-critical).
