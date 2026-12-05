---
# HF model card draft — Inkling-2-Mini-Unbound-Noloop-SQ10 (.strata pack)
# Status: DRAFT pending canonical suite completion. Do not publish until every
# [PENDING] marker is replaced with measured canonical numbers.
license: apache-2.0
---

# Inkling-2-Mini-Unbound-Noloop-SQ10

Quantized (SQ10, 9.75GB) `.strata` pack of
[raspy135/Inkling-2-Mini-Unbound-noloop](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop),
itself a weight-edited derivative of
[nokeepai/Inkling-2-Mini-Unbound-v3](https://huggingface.co/nokeepai) with a rank-8
anti-loop LoRA merged into the 120 BF16 attention matrices (|ΔW|/|W| ≈ 0.5%);
all 3,072 experts, vision tower and DFlash2 drafter byte-identical to Unbound v3.

## Lineage

thinkingmachines/Inkling-2-Mini (stock)
 → nokeepai Unbound v3 (Tinker GRPO, anti-overthinking RL)
 → raspy135 noloop (weight-surgical anti-loop LoRA)
 → **this pack**: SQ10 quantization + strata-native packing

## Canonical benchmark evidence (M1 Max, greedy-decodable protocol)

Protocol: chat0.9 template, reasoning on, MMLU gen768 cap / GSM8K gen4096 boxed,
n=500/150 respectively, parallel=4, spec decode (dspark) enabled.

| bench | metric | stock-sq10 | hybrid | unbound-v3-sq10 | **this pack** |
|---|---|---|---|---|---|
| MMLU | acc | 58.2% | 72.0% | 75.3% | **79.0%** |
| MMLU | noparse (termination failure) | 32.8% | 18.0% | 14.0% | **11.0%** |
| GSM8K | strict (boxed exact) | [PENDING] | 83.3% | 85.3% | **86.7%** |
| GSM8K | number (lenient) | [PENDING] | 97.3% | 98.0% | **98.0%** |
| ARC-C | acc / noparse | [PENDING] | [PENDING] | [PENDING] | [PENDING] |
| throughput | tok/s (dspark) | ~42 | [PENDING] | [PENDING] | 37.5 (gsm8k leg) |

Known behavioral note: noparse rows are coherent reasoning truncated at the
generation cap, not degenerate loops (300-char tail audit). cap_hit rate 17.4%
on MMLU — the residual quality gap is format discipline (boxed/final-answer
emission inside the cap), not knowledge or termination stability.

## Usage

Requires the strata engine (Metal, Apple Silicon): [PR/upstream link PENDING].
Greedy spec decode is lossless — token-identical output vs non-spec decode.

## Reproduction

Pack recipe: `tools/pack_unbound_strata.py` (tag NOLOOP-V1). Eval harness:
`tools/mc_eval.py` / `tools/gsm8k_eval.py` in the strata `inkling-metal-opt` branch,
canonical protocol in `docs/inkling-optimization/canonical-eval-protocol.md`.
Full evidence log: `docs/inkling-optimization/research/canonical-evidence.md`.

## Attribution

- thinkymachines — Inkling-2-Mini base weights
- nokeepai — Unbound v3 RL recipe (Apache-2.0, rewards.py/train_rl.py open)
- raspy135 — noloop anti-loop weight edit
- inco_ai — DFlash2 drafter
- this quantization/packing/eval — independent open-source community work,
  no affiliation with any of the above
