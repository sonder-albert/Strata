# survey-wave49 (2026-12-02, leader manual scout — Pauli subagent died empty)

## 1. arXiv scan — blocked
export.arxiv.org API 403 on this network (both direct + via clash proxy); cs.CL listing fetch partial. Retry via search-engine cache later. FTL arXiv 2612.02112 (Fold-Then-Loop) confirmed exists from 12-01 sweep; sibling scan pending.

## 2. HuggingFace Inkling-2-Mini ecosystem — 12-02 fresh scan (top signal)

Ecosystem is exploding: 30+ new/updated repos in the last 48h. Key new artifacts:

### Pi LoRA merged-into-quantized-weights (cowWhySo/Inkling-2-Mini-pi-oQ4e-mtp) — HIGH VALUE METHOD PROOF
- Pi coding-agent LoRA **fused directly into affine 8-bit attention weights of the MLX oQ4e checkpoint**. Static merge, no runtime adapter, byte-preserving outside adapted rows.
- Contrasts with our own finding that attention-merge on NVFP4 trunk is DEAD for SF4-expert repack. Their success condition: 8-bit affine attention rows have enough granularity to absorb LoRA deltas; NVFP4 experts are NOT touched (adaptation confined to attention planes).
- Lesson for ctrlgate/loopbridge merge path: merging LoRA into ATTENTION weights is viable at 8-bit affine; merging into NVFP4 experts is not. Our loopbridge adapter is runtime-injected at 2% overhead — the merge question only matters if injection overhead becomes critical. Attention-plane merge with stochastic rounding is the proven pattern (Tinker/nokeep recipe).

### harness-hub/Inkling-2-Mini-pi-adapted-preview + pi-adapted-FLARE/WARMIND (JMNI-Labs) — adapter ecosystem forming
- Multiple independent LoRA/post-train adapters appearing on the same base; merging/fusing tooling maturing (oMLX >= 0.8.1 Inkling2-capable).

### Loom (AMD Strix Halo) — Inkling-2-Mini UD-Q4_K_XL GGUF serving package (loom-fun)
- ROCm/hrx-system "loom" packaging; speculative-decoding + dflash tagged. Not Metal-relevant, but: evidence DFlash2/draft heads are becoming standard-issue across serving stacks. Watch for their spec-decode acceptance numbers on AMD as cross-check of ours.

### neon-moe (Lord-H4D3ZS) — abliterated SFT at Q2_K for 16GB GPUs
- Community filling the low-VRAM niche. Not relevant to our SQ10/M1Max quality line.

### Verre-26B-A3B-Preview-1129 (moeru.ai blog, user-pasted) — pending read
- "lively, honest, unpreachy post-train" of Inkling 2 Mini. Style-transfer post-train only; no inference-relevant claims. LOW priority unless its training recipe is published (RLHF-free?).

## 3. Community engines — no new releases detected in 48h window
- nanoattention: v0.3.4 already covered (152 tok/s attribution in skill).
- TensorFold EXL3 Metal branch: still CUDA-only per last check (12-01). Recheck next sweep.
- oMLX 0.8.1+: now the community-default MLX serving path (referenced by pi-oQ4e-mtp).

## 4. Verdicts / action items
1. **No new optimization ideas needing import this wave.** The novelty is ecosystem consolidation around oMLX + Pi adapters + Loom packaging.
2. The Pi-merge proof slightly updates the merge-path verdict: attention-plane merge at 8-bit affine is viable — record as a "merge feasibility boundary" refinement in the hub skill (NVFP4 experts still untouchable).
3. arXiv scan blocked by 403 — retry with browser UA + different endpoint in next sweep.

## Late additions (10:50, same wave)

- **ctrlgate canonical evidence chain verified complete** (re-audited): base strict 67.3%/number 95.3%
  vs ctrlgate strict 71.3%/number 96.7%, coverage 1.0 both arms, speed 37.2→38.0 tok/s (+2%).
  Full jsons in research/ctrlgate/. This is the first cloud-trained adapter with canonical-grade
  paired evidence — eligible for upstream PR inclusion once the LoopBridge bench wave lands.
- **Baidu paddlex production-line CLI: terminal DEAD verdict** — server list recovered (errorCode 0)
  but submit fails "余额不足" under BOTH coupon and acoin payment. Root cause: the production-line
  billing account is separate from the notebook instance resource account where the user's free
  quota lives. Only remaining baidu path = notebook-internal execution via browser cookie auth.
- **Colab free GPU: still dead** (Precondition check failed persists, supervisor retries hourly).
- **Disk emergency resolved**: deleted 36GB of reproducible early-merge artifacts (adapter weights
  re-downloadable from Tinker cloud checkpoints; merge re-runnable in ~30 min CPU).
