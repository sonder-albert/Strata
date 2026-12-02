## 2026-12-02 evening re-freeze anatomy + wired-memory blindspot fixed (decisive)

**What happened.** While the canonchain c3 ifeval leg ran (single serve load,
no parallel GPU jobs), wired memory climbed steadily from 21.1 GiB toward
23.3 GiB over ~95 minutes — the historical watchdog-reset zone (~24 GiB
physical ceiling on this 32 GiB machine). The leg was killed by hand at
20:25. Wired memory collapsed from 23.3 GiB to **2.2 GiB within seconds** of
the serve process exiting, and system-free went from 19% to 81%.

**The decisive correction to prior understanding.** The serve process itself
footprints only **3.7 GiB** (`footprint`: 3.5 GiB IOAccelerator dirty +
~170 MiB malloc). The other ~17+ GiB of wired memory during a leg does NOT
appear in *any* per-process metric — RSS, phys_footprint, or vsz. It is
IOAccelerator/Metal driver state (weight buffers created as
MTLStorageModeShared but pinned wired once resident, KV ring slots at
parallel=4×4096 ctx, command buffers). Consequences:

1. memwatch's 18 GiB RSS ceiling is structurally blind — the serve never
   crosses it (1.5 GiB RSS). It never fired once today despite the machine
   entering the reset zone.
2. gpurun's free+inactive+purgeable memory gate is also insufficient — it
   cannot see that a *previous* leg's wired allocations plus the next leg's
   will stack past the ceiling.
3. The load-per-leg eval architecture (fresh serve process per bench leg,
   ~12 chains queued) means wired climbs toward the ceiling within ONE long
   leg already; any overlap or leak accelerates it. The 09:07 respawn storm
   and tonight's near-miss are the same disease at different speeds.

**Fixes landed tonight (all machine-local, embargo active):**

- `/tmp/gpu_embargo.flag` — global GPU embargo; gpurun refuses ALL new legs
  (rc 8) until the pipeline is restructured. Verified working.
- memwatch v6: wired-ceiling guard — 3 consecutive samples above 22500 MiB
  wired kills GPU workloads and stamps the crisis flag. This finally watches
  the metric that actually predicts deadlock. Duplicate memwatch instances
  consolidated to one.
- gpurun wired ceiling: refuses to launch when wired ≥ 23000 MiB regardless
  of free-page math.

**The structural fix (matches the user's standing priority: CB server infra
rework).** Eval chains must stop reloading weights per leg:

1. Group all bench legs sharing one checkpoint into a SINGLE serve process
   (one load, many benches). Most canonical chains already use the same
   sq10.strata — they never needed separate loads.
2. Implement/extend the serve GENERATE protocol harness so benches queue
   against a resident engine instead of popen-per-leg. This is exactly the
   CB-server direction; the eval pipeline should be its first consumer.
3. Legs needing different checkpoints run in weight-group epochs: load once
   per unique checkpoint per day, not per bench.
4. Until that lands, the embargo stays. GPU eval throughput is zero for
   hours; that is correct — an unstable machine produces no science at all.

**Memory freed is not the whole story.** Even at steady state, ONE leg pins
~21 GiB wired on a 32 GiB machine — the machine is one browser-tab-away
from the reset zone for the entire leg. Additional mitigations to evaluate:
--parallel 4→2 (halves KV slot pin), --max-context 4096→2048 for benches
that never exceed 2k, and investigating whether weight buffers can be
created non-wired (MTLResourceStorageModePrivate + demand paging is NOT
paged on Metal — private-mode GPU buffers are still wired; the real lever
is smaller KV/batch footprint or unified-memory pressure relief in engine).

## Addendum 2 (21:20): merge/pack memory concurrency fixed at the source

The reactive throttle experiment (v1-v3: SIGSTOP merge workers at memory-pressure
thresholds) was abandoned after three observed failure modes: boundary oscillation
(pause/resume churn every few seconds), starvation deadlock behind the multi-day
GPU queue, and self-defeating resumes (resuming a 4-5GB resident worker itself
breached the resume condition). Root insight: memory_pressure free-pct is a
performance signal, not a deadlock predictor — wired memory is the deadlock
metric and it has ample headroom (14.3GB leg steady-state vs 24GB reset zone).

Final policy: merge_adapter.py now serializes machine-wide via mkdir mutex
(/tmp/merge_serialize.lock, 3h stale-steal). Exactly one merge runs at a time,
overlapping GPU legs freely; memwatch v6 wired ceiling remains the deadlock
backstop. Harvest's own best-2-per-arm selection keeps pack count bounded
(~6x16GB worst case); merged intermediates are deleted after each successful pack.
