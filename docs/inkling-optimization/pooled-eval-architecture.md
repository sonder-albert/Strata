# Pooled single-load eval architecture (2026-12-02, replaces per-leg chains)

## Why

The 2026-12-02 wired-memory postmortem (postmortem-2026-12-02-wired-blindspot.md)
proved that per-leg weight reloading is both the throughput bottleneck and a
machine-stability hazard: one serve process pins ~21 GiB wired (invisible in
process RSS — IOAccelerator + KV slots), the 32 GiB machine's watchdog-reset
zone starts near 24 GiB, and 12 queued chains each reloading weights were a
freeze machine. All chain scripts were torn down on 2026-12-02 evening.

## New architecture

```
eval_orchestrator.py  (serial scheduler, resumable state, coverage gates)
        |
        |  INK_EXE=ink_shim.py env injection
        v
eval harnesses (mc_eval, gsm8k_eval, ifeval_eval, math500_eval via gsm8k, ...)
        |
        |  spawn ink_shim.py exactly as if it were the engine binary
        v
ink_shim.py  (drop-in protocol-compatible fake binary)
        |  unix socket /tmp/serve_pool.sock
        v
serve_pool.py  (daemon; owns at most ONE resident strata-inkling process)
        |
        v
strata-inkling --serve  (real engine, loaded once per weight+env group)
```

Keying: (cli args incl. model path, INK_*/STRATA_* env fingerprint). Legs in
the same group reuse the resident engine — validated 2026-12-02 20:51: run1
20s/load, run2 `reusing resident engine` 15s, outputs bitwise-identical
(313 tokens both runs), zero reload.

Detach semantics: harnesses write QUIT at end-of-leg; the shim intercepts it
(engine must NOT die), detaches clean and exits. Dirty detach (client death,
EOF without QUIT) invalidates and reloads the engine so in-flight state can
never leak into the next leg. Detach is idempotent — the socket close after a
clean detach must not downgrade to dirty.

## Safety rails

- orchestrator: strictly serial; per-leg wall caps; wired>=22GB mid-leg abort;
  coverage<0.95 = not verdict-grade, one scaled-timecap retry; state file
  resumable; stale outputs deleted before rerun
- serve_pool gates before every (re)load: embargo file, memory-crisis flag,
  wired>=23GB hard refusal, wired>=20GB retire-and-reload instead of stacking
- memwatch v6 backstop: wired-ceiling kill + crisis flag (60min GPU cooldown)
- gpurun wired ceiling for the remaining non-pool GPU jobs

## NOT solved by pooling (honest limits)

1. Engine reloads still happen across groups (env/weight changes) and after
   dirty detaches. Weights are zero-copy mmap so reload is 1-2s warm — cheap.
2. An engine resident for many hours may still drift upward in wired memory;
   the retire-at-20GB attach rule caps this. Per-request steady state is flat
   (14.2GB observed mid-leg) but long-run leak behavior is unproven — watch
   serve_pool.log over the first full queue pass.
3. kv/expansion allocations scale with parallel*maxctx. Canonical legs run
   parallel=4 maxctx=2048 — do not raise without re-measuring wired.

## Migration notes

- INK_EXE override added to all bench harnesses (mc/gsm8k/ifeval/niah/
  humaneval/loopstress/safety; math500+aime inherit via gsm8k serve_batch).
- eval_manifest.json (~/dageno-modelbench) is the single queue definition:
  31 legs in 11 weight/env groups, ordered LoopBridge ablations first
  (priority-1 arch evidence), then the big sq10-base shared group, ctrlgate,
  hybrid, sf4trunk PR evidence, run5 candidates.
- Old chain scripts in /tmp are dead; their leg definitions were migrated
  into the manifest. verrow-chain's verrow_cost_probe leg was dropped from the
  initial manifest — re-add when its model env is confirmed.
