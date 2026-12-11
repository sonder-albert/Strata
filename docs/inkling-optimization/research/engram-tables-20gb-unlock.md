# Engram tables Kaggle 20GB unlock — fp16 split artifacts

Date: 2026-12-08
Owner scope: cloud data pipeline for `inkling-engram-graft`

## Decision

**Use lossless split datasets, not compression-to-one-dataset and not int8 as the primary artifact.**

Artifact plan now executing:

- `canhun2026/hy4-engram-tables-l1-fp16-a` — tables `00..07`, bigram heads
- `canhun2026/hy4-engram-tables-l1-fp16-b` — tables `08..15`, trigram heads
- Each dataset contains zstd-compressed canonical `.npy` files plus per-table SHA256 manifests.
- Decompression restores the exact fp16 `.npy` byte stream; the consumer stages both mounts into `/tmp/tables-fp16` and writes the pre-existing `fp16_manifest.json` schema, so `train_engram_cloud.EngramTablesFp16` does not change.

## Why

Measured on dense donor rows streamed from ModelScope:

| candidate | measured ratio on 32MiB samples | projected full-set size | verdict |
|---|---:|---:|---|
| fp16 direct zstd-3/-19 | 0.756-0.760 | ~24.0GB | over the operational 20GB ceiling |
| fp16 byte-plane zstd-19 | 0.652 | ~20.7GB | still over, plus custom codec risk |
| bf16 direct zstd-3/-19 | 0.758-0.766 | ~24.0-24.3GB | over |
| bf16 byte-plane zstd-19 | 0.656 | ~20.8GB | still over, plus custom codec risk |
| split A/B uncompressed raw | n/a | 15.84GB + 15.84GB | valid but larger upload |
| split A/B zstd-3 direct | n/a | ~12.0GB + ~12.0GB expected | **chosen** |

`fp16` conversion is not mathematically lossless against donor bf16 in the worst element (`rel max ~= 0.029` on sampled rows), but it is the established semantic of `build_engram_tables_fp16.py` / `engram_parallel_fetch.py` used by the training pipeline. The artifact container itself is byte-lossless: zstd roundtrip hash must match the canonical `.npy` SHA256 before the uncompressed file is deleted.

## Local input audit

`~/dageno-modelbench/kaggle-datasets/hy4-engram-tables-fp16` was **not** a usable 31.6GB master:

- only `layer1_table06.f16.npy` existed as an entity file;
- `table00..05` existed only as 9-byte `.done` markers;
- source-vs-local spot check on table06: donor rows dense (`zero frac 0.0`), local rows almost entirely zero (`zero frac 0.984` in sampled rows), `equal frac 0.0156`.

Conclusion: the directory is an interrupted/deleted upload staging area, and compression statistics measured from it (near-0.10 ratios) were artifacts of zero-filled corruption, not real compressibility.

## Kernel-side contract

Tables are frozen donor memory lookups. In `payload/train_engram_cloud.py`:

- `tables.lookup(...)` reads rows through memmaps;
- all sample embeddings are precomputed once before the training loop;
- gradients flow through `EngramAdapter`, not through the table arrays.

Thus the format problem is distribution/loading, not backprop precision. The fp16 loader contract is preserved exactly by staging split artifacts back into the legacy layout.

Patched copies produced, without touching the running/pushed kernel:

- `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/kernel_main.fp16split.py`
- `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/kernel_main.fp16split.patch`
- `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/kernel-metadata.fp16split.json`
- `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/kernel-metadata.fp16split.patch`

Consumer behavior added in the patched copy:

1. detect `/kaggle/input/hy4-engram-tables-l1-fp16-{a,b}`;
2. require all 16 `.zst` tables across both mounts;
3. parallel-decompress to `/tmp/tables-fp16`;
4. regenerate standard `fp16_manifest.json` (`format=ngram-fp16`, `dim=96`);
5. return `/tmp/tables-fp16` to the existing trainer.

Local fixture test: PASS. Two fake split mounts with 16 tiny zstd `.npy` tables were decompressed, rows/shapes/dtype preserved, and the generated manifest matched the fp16 loader schema.

## Execution state

Background screens:

- `engram_fp16_upload` — active bounded-parallel uploader (3 independent resumable blob sessions); creates datasets A/B once table tokens complete
- `engram_fp16_build` / `engram_fp16_boundary` / `engram_fp16_build_restart` — completed or exited after the fetch+verify+compression stage finished at 15:47:35

Artifacts/scripts:

- builder: `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/build_fetch_compress.py`
- uploader: `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/upload_fp16_zst.py`
- logs: `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/logs/build.log`, `upload.log`
- state: `~/dageno-modelbench/kaggle-datasets/engram-fp16-zst/upload_state.json`

## Numerical evidence collected

Dense donor-row samples from tables 6 and 12:

- source bf16 rows: dense, essentially nonzero (`zero frac ~3e-6` / `4e-6` in fp16 casts)
- fp16 cast conversion exactness: `99.999%` elements exactly representable, mean relative error `~1e-7`, worst element relative error `~0.029` where bf16 mantissa exceeds fp16 precision
- zstd-3 direct fp16 ratio: `0.756-0.757`
- zstd-19 direct fp16 ratio: `0.757-0.760` — no meaningful gain over -3, so -3 is used
- zstd-19 byte-plane fp16 ratio: `0.652`
- zstd-19 byte-plane bf16 ratio: `0.656`

## Build result at 15:47 Taipei

- Fetch: 320/320 segments, 31.68GB donor-equivalent bytes, 15:35:36-15:44:58, sustained about 56MB/s aggregate.
- Verification: all 16 tables passed byte-level source spot checks against ModelScope donor rows.
- Container proof: every `.zst` passed zstd integrity plus full decompressed-stream SHA256 equality against the canonical `.npy` bytes before deletion.
- Compression: raw 31.678923008GB -> zstd 23.969502815GB, ratio 0.757.
- Split sizes: part A 11.983GB compressed, part B 11.986GB compressed, each comfortably below the operational 20GB ceiling.
- Upload status at report time: table00/01/02 blobs are actively uploading through independent resumable GCS sessions; the manifest and README tokens for both parts are already uploaded; remaining tables queue in `engram_fp16_upload` with parallelism 3.

## Boundary notes

- Kaggle documentation now describes much larger dataset quotas, but the active operational incident was a 31.6GB artifact failing the 20GB upload/dataset path; this plan conservatively keeps each resulting dataset at roughly 12GB compressed.
- int8 (`canhun2026/engram-hy4-int8`, 15.28GB) already exists and is wired as a fallback mount. It is not treated as the primary unlock because it is lossy (`int8-per-row-scale`) and the requested direction was lossless first.
- 魔搭 NAS / 百度 A800 bypass is only recorded as a future alternative; not implemented because that lane is not live.

## Remaining acceptance steps after upload completes

1. Verify remote file lists for both datasets:
   `kaggle datasets files canhun2026/hy4-engram-tables-l1-fp16-a`
   `kaggle datasets files canhun2026/hy4-engram-tables-l1-fp16-b`
2. Confirm 16 tables + 16 sha256 + two part manifests + two READMEs across A/B.
3. Rebuild/re-push the engram kernel only when the owner chooses; do not mutate the currently pushed kernel blindly.
4. Once fp16 mounts are verified in a real kernel session, consider removing `engram-hy4-int8` from the kernel metadata to reduce mount surface.
