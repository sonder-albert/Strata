# diff-extract-tool — weight-editing forensics for same-architecture checkpoints

Evidence-first toolchain for auditing LoRA merges, anti-loop weight edits, and
other surgical checkpoint modifications. Born from the Inkling-2-Mini optimization
project where card-level claims ("experts byte-identical") were falsified twice by
byte-scan — production decisions must never trust model cards over byte evidence.

## Tools

### byte_scan.py — aligned byte-diff across N safetensors files

```bash
python byte_scan.py ref.safetensors cmpA.safetensors [cmpB ...] -o scan.json
```

- Verifies all files share identical tensor layout (same offsets); refuses with
  exit code 2 otherwise — no silent miscompares.
- Streams one tensor at a time in 64MB chunks; ~25s for a full 19.5GB checkpoint
  on Apple silicon.
- Output: per-tensor mismatch byte counts for each comparison file. Zero bytes
  mismatch = the tensor is byte-identical across files.

Typical verdicts you can draw:
- Which tensor families were actually edited (vs claimed).
- Whether two supposedly different checkpoints are the same base + refinement.
- Whether a merge/vocabulary operation touched tensors it should not have.

### analyze.py — delta extraction + interference geometry (Inkling-specific reference)

Reference implementation from the noloop-v1/v2 audit: fp32 reconstruction of the
edited tensors, |dW|/|W| per-tensor, and projection/orthogonality measurement of a
subsequent GRPO update against the surgical edit (retention=1.0 test). Paths are
currently hardcoded to the Inkling artifacts; treat as a template, or adapt the
`load()`/`bf16()` helpers.

## Evidence discipline (why this exists)

1. Model-card claims are evidence-tier-4. Byte-scan is tier-1.
2. A surgical edit that "preserves experts" but shows nonzero expert byte diffs
   is a packer artifact at best and an undocumented edit at worst — quantify before
   believing either way.
3. GRPO/RL on top of weight edits is safe only if retention stays ~1.0 AND the
   update directions are near-orthogonal; measure both, don't assume.

## Provenance

Developed in the strata Inkling optimization workspace (branch inkling-metal-opt,
docs/inkling-optimization/). Used to adjudicate raspy135/noloop v1-vs-v2
(126 vs 120 tensor signatures), ctrlgate merges, and merge-adapter byte-identity
claims. License: Apache-2.0.
