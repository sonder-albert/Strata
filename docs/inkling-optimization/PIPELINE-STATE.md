# Inkling-2-Mini adaptation pipeline — state + ops runbook

2026-11-29. Standing order: arch mods+adaptation → prompt/trajectory capture →
infra/CB-server → draft alignment (LAST). Local = ai-infra only; >20GB train →
Kaggle; Muon everywhere; after megakernel A/B → strata nvfp4 Metal PR.

## Hard blockers
- **GPU wedged** (Metal cmd buffer reaches `status=4`/enqueued, never completes;
  ~40 `?E` zombies). Needs a **user reboot** — nothing local unblocks it.
  Gates: all Metal A/B, megakernel, CB-server verify, nvfp4 PR.
- **Kaggle 2-slot cap** — only 2 GPU kernels run at once; rest queue.

## Watchdog (screen `watchdog`, `~/dageno-modelbench/watchdog.sh`)
Owns all legs, survives Codex restart, re-armed by a LaunchAgent on boot.
- leg1: GPU-recover → `tools/megakernel_ab.sh` → `mkengine_bench.py`
- leg2: slot-free push → loopgate → ctrlgate → dsa-graft → latentmoe
- leg3: engram fetch+eval (`engram_eval_local.py`); tolerates transient error
- leg4: dspark fetch+eval (`dspark_accept_eval.py`)
- leg5: engram resubmit-if-lost (slot-aware) → pushes FIXED kernel on drop

## Kernel queue + payloads (`kaggle-train/payload/`)
Every payload loads via **AutoModelForImageTextToText → CausalLM fallback** —
`inkling2_loop` is a COMPOSITE config; `AutoModelForCausalLM` raises
"Unrecognized configuration class". All payloads + embedded kernels fixed.
| kernel | payload | what | status |
|---|---|---|---|
| inkling-engram-graft | train_engram_cloud | engram adapter graft (n-gram mem) | running-but-doomed → leg5 resubmits fixed |
| inkling-dspark-distill | run.py (manual nn.ModuleList) | dspark MTP distill | running, SAFE (no AutoModel) |
| inkling-loopgate-adapt | train_loopgate_cloud | last-KV pass-skip + loop gates | queued |
| inkling-ctrlgate-adapt | train_ctrlgate_cloud | per-pass gate-logit bias | queued |
| inkling-dsa-graft | train_dsa_graft_cloud | DSA index proj, GLM-5 dense-warmup | queued, VERIFIED real-arch |
| inkling-latentmoe-adapt | train_latentmoe_cloud | latent-space experts, CE+MSE | queued, train-not-convert |

## Payload gotchas learned (don't re-hit)
- **autoload**: composite ckpt → ImageTextToText; traverse `model.model.language_model.layers`.
- **dsa**: patches `eager_attention_forward` (module-global; get_interface returns
  the default). NEEDS `attn_implementation='eager'`; `module.is_sliding`/`layer_idx`
  select the 20 SWA layers; index proj shared across the layer's 3 passes.
- **latentmoe**: `svd_basis` uses per-layer GRAM `Σ(GᵀG+RᵀR)`/`Σ(D·Dᵀ)` + eigh —
  NOT stacked SVD (infeasible ~7M×2304). Verdict (measured): weights full-rank +
  activations mid-rank → TRAIN-from-scratch, not convert; LATENT_DIM=900.
- **engram**: `/kaggle/working` is 20GB — bf16 ckpt(26G)+fp16 tables(31.6G) →
  `/tmp` (8TB overlay, non-resumable). Hy4 donor HF gated → ModelScope stream.
- **loopgate/ctrlgate**: two-rollout (A=no-grad last-KV capture, B=grad swap);
  patch `DynamicCache.update`/`update_conv_state`/`update_recurrent_state`.
- Optimizer: self-contained `Muon` (Newton-Schulz ortho) on all matrices.

## Reference numbers
M1 Max ~31 tok/s no-spec, ~42 dspark; ~75-80% DRAM-bound. SWA=1024 ring
(`pos & 1023`), 44 visits; global=16. attn_res block=6. loop core layers 6-17 x3.
IndexShare/DSA absent in Inkling (SWA+global only) — DSA is a NEW graft.

## Reboot checklist
1. Reboot → watchdog leg1 auto-runs megakernel A/B (bit-exact + fused) → mzk bench.
2. A/B passes → open nvfp4 dense-SF4 PR (patch staged, verified vs origin/main).
3. engram/dspark evals land via legs 3/4; queued grafts drain via leg2.
