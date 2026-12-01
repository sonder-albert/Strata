# Stream-teacher semantic probe (leader evidence, 2026-12-02 00:50)

Script: `~/dageno-modelbench/stream_semantic_probe.py` — log: `~/dageno-modelbench/stream_semantic.log`

Result: teacher logits are semantically WRONG despite tensor-level dequant bitwise validation.

- Prompt "The capital of France is" → top-8 next tokens all punctuation/space: `' '(27.06), ' the'(26.56), '.'(26.04), ','(25.98)...` — no "Paris" anywhere in top-8.
- Teacher-forced NLL on natural sentence (repeated twice): mean NLL 5.784, **ppl 325** — a working 27B teacher should be ~5-15.
- Visual tower weights flagged UNEXPECTED (expected, irrelevant for text-only).
- Stream load itself healthy: `packed 14.6 GiB in RAM, 26s`, peak RSS ~9.3GB observed during probe.
- Forward speed: ~225s for a 5-token forward (reference causal_conv1d fallback, CPU). Acceptable for KLD teacher but slow.

Interpretation: dequant kernels are bitwise-correct at tensor level (VALIDATION.md), but the assembled forward path (expert routing index mapping, loop/pass wiring, or trunk tensor placement in the streaming loader) produces broken logits. Suspect: expert gather order vs router indices, or gate/up/down mapping inside streaming MoE blocks.

Acceptance for the fix: same probe must show "Paris" in top-3 and ppl < 20.
