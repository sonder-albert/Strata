# 32GB pack blocker — the run5/7/8 verdict chain cannot run on this machine (2026-12-03 10:20)

## Measurement chain (all live-verified this morning)

1. run8-dimuon-lo-step28 pack load: serve-pool resident engine wired = **21.6GB**
   (driver allocations + weight pins, invisible to process RSS). Machine physical = 32GB.
2. memwatch v6 wired ceiling = 22.5GB (correctly calibrated to the historical
   deadlock zone ~24GB). Orchestrator abort cap = 22GB.
3. Therefore every big-pack eval leg dies at load: gsm8k parallel-4 aborts at 23.3GB
   wired within 30s; even after the abort, the surviving loopstress leg wedges the
   engine in a permanent paging deadlock (wired frozen 2.5GB, 0% CPU, 15+ minutes,
   SSD thrashing against the compressor at 17GB).
4. sq10.strata (8.6GB section4) loads to ~13-14GB wired and runs fine — this is why
   every completed canonical leg this week was a sq10 pack.

## Root cause: expert codec

sq10 packs experts in S2_K/S3_K (2-3 bits/weight, code_counts mostly S3+S2) → 8.6GB.
Training packs verbatim-copy native nvfp4/mxfp8 (4.5-5.5 bits/weight) → 15.67GB.
The nvfp4 experts CANNOT be byte-copied from sq10 because the LoRA merge edits them.

## Rescue path (in flight, owner Godel)

strata-to-strata repacker: decode the pack's own nvfp4/mxfp8 expert blobs (LoRA
already baked in), requantize to S2_K/S3_K per sq10's per-layer decisions, copy
trunk/dspark/manifest verbatim. CPU-only, minutes per pack. Target ≤ 9GB section4.

Quality note: sq10's gsm8k 0.94/math500 0.78 were measured WITH S2/S3 noise, so the
run-vs-base comparison stays fair at the same noise floor. Absolute-quality impact
of the extra requant round is an open question; the verdict only needs the relative
reading. If dimuon-vs-adam is close enough to be quantization-sensitive, the fall-
back is a cloud bf16 eval (baidu/modelscope lane) — logged here so nobody treats a
sub-2pp difference as verdict-grade.

## Queue state after reorganization (10:17)

- zz/zzm sq10-sized legs running (loopstress-base33 first)
- aa decision legs + run5 longitudinal + zzx intermediate steps HELD in
  /tmp/eval_dropdir/hold/ — rearm automation (tools/repack_rearm.sh, screen
  repackrearm) re-drops them with rewritten paths once repacks land, then restarts
  the orchestrator in correct priority order.
- run9 watcher unchanged — it reads the same output paths.
