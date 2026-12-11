# Canonical evaluation protocol for Inkling-2-Mini (community-comparable)

Reference: `research/community-bench-protocols.md` (full source audit). The official
model card reports no academic benchmarks; the only public transparent baseline is
nokeepai's stock run (Apache-2.0 harness). Quote: *"an eval number without its effort
value is not reproducible"* (official tinker cookbook).

## The protocol

1. **Prompt rendering**: Inkling's official chat template. The effort system message
   `<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>` is
   injected before the first user turn; generation opens with
   `<|message_model|><|content_thinking|>`. Never evaluate on raw completion prompts —
   the model's reasoning behavior is trained into this template.
   Implementation: `tools/inkling_template.py` (Python port of the official jinja).
2. **Sampling**: temperature 0.6, top_p 1.0 (community default for reasoning models;
   official default is temp 1.0 — report both if you deviate). Greedy/temp-0 induces
   thinking loops on this model; lm-eval greedy defaults are a base-model protocol and
   do not apply.
3. **Budget**: gen ≥ 4096 tokens (median thinking alone is 318-344; anything below
   truncates reasoning and produces "model got dumb" false negatives). Ideal: think
   cap 4096 + answer cap 8192 with forced-answer continuation (nokeep protocol);
   our current harness runs a single 4096 budget without the forced-answer split —
   recorded deviation.
4. **Instruction**: 0-shot, bare boxed instruction `{problem}\n\nGive the final answer
   in \boxed{}.` (math) — no verbose scaffolding.
5. **Scoring**: dual reporting. `strict` = exact numeric match of the last \boxed{}
   content; `number` = lenient single-number reading tolerant of units/separators/
   currency (nokeep's strict 67.1% vs number 96.3% gap on GSM8K is almost entirely
   format, not capability). MATH-500: hendrycks/math `is_equiv` as primary
   (math_verify as secondary). Implementation: `tools/mathcheck_nokeep.py`
   (vendored Apache-2.0 from nokeepai/inkling-2-mini-unbound).
6. **Record with every number**: model pack hash, engine binary commit, effort value,
   temp/seed, gen budget, harness commit. Cross-binary comparisons are invalid
   (we measured 68.7% vs 79.3% same-protocol drift across builds).

## Baselines to compare against (nokeep stock, temp0.6 effort0.9 think4096/answer8192 0-shot)

| bench | baseline | our canonical status |
|---|---|---|
| GSM8K full (n=1319) | strict 67.1% / number 96.3% | queue23 (n=150 subsample) |
| MATH-500 (n=500) | is_equiv 92.6% | queue21 (full n=500) |
| MMLU-2k stratified | 89.6% generative | queue16 generative protocol (comparable) |
| HumanEval | 99.4% pass@1 | pending |
| ARC-C | no Inkling generative reference | absolute-reference only (lm-eval acc_norm) |

## Known deviations in our canonical runs (document, don't hide)

- n=150 subsample for GSM8K (vs full 1319) — mean-comparable, not row-comparable
- global seed 42 vs per-item crc32 seeds — no per-item reproduction
- no forced-answer continuation on cap-hit — slight pessimism on number accuracy
- MMLU generative letter-parse matches nokeep; ARC-C stays lm-eval acc_norm

## Internal A/B discipline (unchanged)

Same-protocol comparisons (any consistent harness) remain valid for architecture/
quantization/pass-count decisions. The canonical protocol is required only for
outward-facing claims. Never mix: an internal gen768 number and a canonical gen4096
number measure different things and differ by truncation artifacts, not capability.
