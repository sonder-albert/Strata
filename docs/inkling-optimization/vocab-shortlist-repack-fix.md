# vocab_shortlist_pack — Section-3 corruption fix

Date: 2026-12-02. Tool: `terminal/tools/vocab_shortlist_pack.py`.
Artifact under test: `/Users/sonder/dageno-modelbench/sq10-vsl24k.v2.strata` (repacked from `sq10.strata` + `traj-data/vocab_shortlist_24k.bin`).

## Root cause

The bug was **not** stale offsets or a wrong byte_length copied from the source — Section 3/4/5 payload bytes were copied correctly. The corruption came from how the copy was *framed*: after streaming each copied section, the tool called `_StreamingSection.pad_4k()` **before** `finish()`. That method appends zero padding into the section payload itself, so the padding bytes were included in the section's `byte_length` (and in its header sha256). For Section 3 this turned the correct 104,448 B (3,072 x 34 B v1.1 grid: 32 B `StrataExpertEntry` + 2 B `vram_load_order`) into 106,496 B, and `106496 % 34 = 8 != 0`, so the engine reader (`engine/src/artifact/strata_reader.cpp`) rejected the file with `ERR open: Section 3 v1.1 byte_length not a multiple of 34 B`. Section 4 escaped visibly only because its length already happened to be 4 KiB-aligned in the source (padding was a no-op); Sections 1 and 5 were padded too but carry no fixed-grid length constraint the loader checks. The padding was redundant in the first place: inter-section 4 KiB alignment is already guaranteed by `StrataWriter._pad_4k()`, which pads the **file position** at the start of each section — outside the previous section's `byte_length`. The reference packer `tools/pack_unbound_strata.py` never in-section-pads, which is why its packs load. A secondary defect hid the bug: the tool's post-copy verification hashed the payload **before** padding and compared it against the source sha, so it reported "sections byte-identical" even though the written sections (padding included) were not what the source header describes.

## Fix

In `terminal/tools/vocab_shortlist_pack.py` only (no engine changes, no other files):

1. Removed the `s1.pad_4k()` call before `s1.finish()` and the `ss.pad_4k()` call before `ss.finish()` in the Section 3/4/5 copy loop. Sections now carry exact payload lengths; inter-section alignment still comes from `StrataWriter` file-position padding.
2. Strengthened verification: in addition to comparing the copied-payload hash with the source header sha, the output section entries are now checked for **length and sha256 equality with the source section entries** — this class of framing corruption can no longer pass verification silently.

## Evidence

### 1. Production engine load probe (acceptance criterion)

Run through the shared `/tmp/gpu_engine_lock` mutex (another session's benchmark was actively spawning loaders; serialized per the one-loader-at-a-time rule), command equivalent to the specified probe with stderr captured:

```
STRATA_METAL_KEEPALIVE_MS=0 INK_VOCAB_SHORTLIST=1 ./strata-inkling --serve --native \
    /Users/sonder/dageno-modelbench/sq10-vsl24k.v2.strata --draft on
```

Output:

```
[ink_metal] loaded /Users/sonder/dageno-modelbench/sq10-vsl24k.v2.strata (build=SQ-10+VSL24K, minor=0, 9.46 GiB, trunk=646, dspark=54, experts=3072, vram_order=3072, sec4_bufs=1) in 0.05s (workSet=25.0 GiB, maxBuf=18.7 GiB)
[ink_metal] vocab shortlist active: 24782/200058 rows (unembed 12.4% of full)
[ink_metal] runner ready: slots=1 ctx=32768 batch=512 dspark=1 vision=off mpp=1(trunk=1,hot=0) kv=fp16 | KV=1264.0 MiB SC=3.7 MiB TotalAlloc=12.84 GiB
```

`runner ready` reached, no `ERR open`. Note `experts=3072, vram_order=3072` — the v1.1 Section-3 grid parsed at exactly 3,072 x 34 B.

### 2. Byte-evidence: copied sections identical to source

Chunked sha256 over the exact section byte ranges (source offsets vs repack offsets, lengths equal):

| section | bytes | sha256 (first 32 hex) | result |
|---|---|---|---|
| 3 (expert dir + vram order) | 104,448 | `a07bba0709681ed6f00eb64b5a1fb069…` | IDENTICAL |
| 4 (expert bodies) | 8,599,769,088 | `9f74c0a78a772972a227e7398a4bb760…` | IDENTICAL |
| 5 (self-check) | 138 | `4d327c66e7001dfba92fdb631453730c…` | IDENTICAL |

Section-3 geometry after the fix: `byte_length=104448`, `104448 % 34 = 0`, `104448 / 34 = 3072` — matches source exactly. Before the fix it was `106496` (`% 34 = 8`).

### 3. Tool self-verification (full repack run)

```
[verify] output sha256/alignment OK
[verify] non-unembed tensors byte-identical: 699/699
[verify] sections 3/4/5 byte-identical to source        (now incl. output-header len+sha equality)
[verify] ALL 24782/24782 rows byte-identical to source rows
[verify] control tokens in shortlist: 60/60
[verify] ALL CHECKS PASSED
```

## Housekeeping

- Broken pre-fix artifact `sq10-vsl24k.v2.strata` was renamed aside before repacking and then moved to `~/.Trash` (move, not rm) after the fixed pack verified — recoverable if needed, frees 9.7 GB.
- The older `sq10-vsl24k.strata` (v1, same bug family) was left untouched — not in scope.
- No engine source modified, no git commit/push performed, no GPU benchmarks run (load probe only).
