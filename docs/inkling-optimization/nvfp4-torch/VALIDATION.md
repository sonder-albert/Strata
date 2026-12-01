# NVFP4/MXFP8 torch dequant — bitwise validation (2026-12-02)

Gate result: **PASS** — zero-memory validation, no full-model load required.

Method: transformers 5.24.1 reference op `Inkling2LoopDequantizeExperts` vs independent
`nvfp4_torch.dequant_nvfp4/dequant_mxfp8`, same packed tensors read directly from
`hf-orig/model-00001-of-00001.safetensors` (layers 0, 19 NVFP4; 20, 23 MXFP8; both w13/w2).

Results:
- MXFP8 layers (20-23): **bitwise identical** fp32 (maxdiff 0.0).
- NVFP4 layers (0-19): fp32 diff ≤1.6e-3 — fully explained by the reference op's final
  bf16 output cast; after rounding ours to bf16 the tensors are **bitwise identical**.
  Our fp32 path is strictly more precise than the reference bf16 path.

Consequences:
1. Zeno's dequant is the ground-truth dequantization — the 19.5GB packed checkpoint
   mathematically IS the model; the 52.8GB bf16 conversion is a derived artifact.
2. q50 KLD teacher redesign is unblocked: nvfp4 streaming teacher (~20GB packed RAM
   or per-layer dequant streaming) replaces the bf16 teacher that memory-murdered
   the machine (watchdog reboot 2026-12-01 22:19).
3. ctrlgate/engram torch cross-validation on 24GB free GPUs (ModelScope A10, Kaggle T4)
   is unblocked in principle — streaming expert forward (moe_forward_streaming) exists
   but still needs end-to-end integration verification on a real GPU.

Files: nvfp4_torch.py (dequant + PackedExpertLayer + streaming ring cache +
moe_forward_streaming drop-in), compare_dequant.py (full-model compare variant —
needs >52GB RAM, superseded by the zero-memory method above).
