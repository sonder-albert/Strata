# Canonical evidence assembly (2026-12-02 00:20 update, humaneval v3)

Protocol: official chat template + effort 0.9 + bare boxed + gen4096 + strict/number dual
scoring; MC lanes via mc_eval --chat 0.9 --reasoning. Reference frame: nokeep stock.

| bench | artifact | key metrics | reference | status |
|---|---|---|---|---|
| gsm8k-canonical | gsm8k_canonical_prime-step90.json | strict=0.0 / number=0.0 / n=0 | nokeep stock: strict 67.1% / number 96.3% | present |
| gsm8k-canonical | gsm8k_canonical_unbound-v3-sq10.json | strict=0.8533333333333334 / number=0.98 / n=150 | nokeep stock: strict 67.1% / number 96.3% | present |
| gsm8k-canonical | gsm8k_canonical_x-base-trunk-unbound-exp.json | strict=0.8333333333333334 / number=0.9733333333333334 / n=150 | nokeep stock: strict 67.1% / number 96.3% | present |
| gsm8k-canonical | gsm8k_canonical_sq10.json | strict=0.6733333333333333 / number=0.9533333333333334 / n=150 | nokeep stock: strict 67.1% / number 96.3% | present |
| math500-canonical | math500_canonical_sq10.json | acc=0.254 / n=500 | nokeep stock: 92.6% is_equiv (math_verify lenient) | present |
| mmlu-canonical | mmlu_canonical.json | acc=0.582 / noparse=164 / n=500 | nokeep stock: 89.6% (n2000) | present |
| arc-c | arcc_canonical.json | acc=0.9044368600682594 / noparse=72 / n=1172 | internal control | present |
| ifeval | — | — | strict prompt-level acc | **missing** |
| niah-fp8 | niah_fp8.json | pass=11 / total=12 | length-conditioned gate | present |
| niah-fp16 | niah_fp16.json | pass=11 / total=12 | control | present |
| humaneval | humaneval_canonical_v3.json | pass1=0.8415 / n=164 | nokeep stock: 99.4% | present (q69 v3, harness fixed; supersedes contaminated q49) |

## Assembly notes
- Rows marked missing are queue legs not yet executed or artifacts not yet written.
- Compare hybrid/unbound variants only within this table's protocol; legacy gen768
  numbers are internal-only and never enter upstream evidence.
- Exactness tier for serving claims: E0 bit-exact / E1 output-equivalent (report near-tie
  margins) / E2 deliberate quality change. tok/s evidence: T0 end-to-end only.
