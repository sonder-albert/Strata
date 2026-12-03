# run9 auto-ignition + harvest CPU-pipeline fix (2026-12-03 09:40)

## What is live now (automation state on the M1 Max)

1. `run9watcher` screen — polls the dimuon-vs-adam canonical eval outputs
   (gsm8k n=150 cov>=0.95 + loopstress per pack). When the two dimuon converged
   endpoints (lo-step28, mid-step28) AND the adam-control reference (step24,
   step20 fallback) are all present, it applies the locked decision rule:

       dimuon wins  <=>  acc_dimuon_best >= acc_adam + 0.02  AND  loop_rate <= adam's
       lr = winning arm's scan value (lo=3e-4, mid=1e-3); tie -> lo
       otherwise adam 1e-4

   then ignites train_run9.py in a screen with the run8-proven launch args and
   watches the first mile: think_tok_mean < 400 at any step = abort (kill +
   notify). Full evidence + verdict in tinker-run8/RUN9-DECISION.json.
   Mirror: run9_watcher.py in this directory.

2. `adampack` screen — completes the adam-control harvest chain (steps 24+28
   download -> merge -> pack) on a CPU-only gate. Mirror: adam_pack_chain.sh.

## The harvest false-dependency bug (fixed in the chain, documented here)

harvest_run8.sh gated merge+pack on "no GPU process alive" — but merge_adapter.py
runs its expert maths on `--device cpu` (there is no Metal device branch; cuda
is the only alternative), and pack_unbound_strata.py is pure host code. The
entire merge/pack pipeline is CPU+RAM. While the eval orchestrator holds the
GPU for hours of canonical legs, the harvest sat in a deadlock-adjacent wait:
evals wait for packs (dropdir legs), packs wait for GPU idle. Circular stall.

The correct gate is RAM headroom (wired < ~30GB) since a merge peaks at tens of
GB of resident memory and must not fight the 16GB resident eval engine.
adam_pack_chain.sh implements exactly that. harvest_run8.sh should adopt the
same replacement next time it is edited — left untouched now because it is a
live process's script and the remaining arms it covers are superseded by the
chain.

## Eval-queue order note

run7a-adam packs (12/20/24) were enqueued before the dimuon legs; adam-control
packs arrive via run8packwatch as the adampack chain produces them. The watcher
treats step24 as primary and step20 as fallback, so a verdict does not strictly
require the step24 pack if the step24 eval leg never lands.

## eval-queue incident 2026-12-03 09:45-09:53 (resolved, decision legs running)

Three stacked bugs burned ~3h of GPU time and nearly cost the decision queue:

1. **coverage blind spot**: mc_eval rowless summaries → low-coverage verdict →
   infinite retry. mmlu-base33 completed cov=1.0 at 07:41 (acc 0.576) and the
   orchestrator immediately re-ran it. Fixed in eval_orchestrator.py (rowless
   branch counts n/planned).
2. **restart amnesia**: dropdir legs live only in the orchestrator's memory.
   Every manual restart destroyed the consumed-but-unrun run7/run8 legs.
   Rule: NEVER restart the orchestrator without first re-arming .done files.
3. **queue starvation**: manifest groups (hours of base/hybrid/sf4/run5 legs)
   physically precede dropdir-appended decision legs. Fixed by deferring all
   non-decision groups into zz-/zzm-/zzx-prefixed dropdir files (alphabetical
   scan order = priority order) with aa-1/2/3 as the decision triple.

Queue now: dimuon-lo-28 → dimuon-mid-28 → run7a-adam-24 (gsm8k+loopstress each,
~1.5-2h/pack) → diagnostics → run5 longitudinal → PR gates. run9 watcher fires
on the decision triple + adam-control-24/20 (adampack chain producing).
