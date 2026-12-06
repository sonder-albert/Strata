// engine/src/inkling2/ink_backend.h - Pluggable Backend ABI for strata-inkling (CPU / CUDA / HIP / Metal / SYCL)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ink_batch.h"
#include "ink_manifest.h"

namespace ink2 {

struct ImageRec;  // defined in ink_vision.h

struct BackendOpts {
    int max_ctx = 32768;
    int parallel = 1;            // 1..64 concurrent slots
    int chunk = 512;             // prompt tokens per step; the CUDA backend picks a larger one by itself while chunk_auto (see strata/core/ink_chunk.hpp)
    bool chunk_auto = true;      // false once --chunk is given; only the CUDA backend reads it, every other backend uses chunk as it is
    int gpu_index = 0;
    int gpus = 1;                // 1..4 (--gpus 2 / --gpus 0,1 / --layer-split auto)
    std::vector<int> gpu_ids;    // optional explicit GPU ordinals (--gpus 0,1 / --devices 0,1 / IK2_GPUS)
    double ep_split = 0.5;       // GPU 1 expert share in (0, 1) (--ep-split / IK2_EP_SPLIT)
    std::string layer_split;     // "", "auto", or "K1,K2,..." (2..4 GPUs pipeline layer split, zero duplicated KV/experts!)
    int vram_reserve_mib = -1;   // >= 0 reserves N MiB free VRAM & activates hybrid offload (#6520)
    int cpu_threads = 0;         // > 0 activates CUDA-Graph mapped-memory doorbell NUMA CPU expert pool (#6520)
    int threads = 0;             // 0 = auto
    double vram_experts_gb = -1.0; // <0 = auto (3x loop-weighted vram_load_order!)
    double ram_experts_gb = -1.0;  // <0 = auto, 0 = GPU+SSD only (bounded 1-2 GiB DMA ring, 0 host arena)
    bool ssd_experts = false;      // first-class GPU+SSD / CPU+SSD direct NVMe streaming mode
    KvDtype kv_dtype = KvDtype::FP16;
    bool kv_dtype_auto = true;   // default lossless FP16; Host KV Offload handles VRAM capacity (#552)
    std::string kv_offload = "auto"; // "auto" | "on" | "off" (zero-copy mapped pinned host global KV spill)
    bool enable_dspark = true;
    int spec_beam = -1;          // --draft-beam N: 1 = one linear chain (the block drafter), 4 = the beam tree (default); < 0 = STRATA_INK_SPEC_BEAM or 4
    double spec_cost = -1.0;     // --draft-cost R: the MoE share of a verify step in the window-size model (default 4.2)
    double spec_plain = -1.0;    // --draft-plain X: > 0 lets a step fall back to one plain token when the drafter's expected tokens do not pay for the window (1.0 = break-even)
    bool spec_adapt = false;     // --draft-adapt: per request, drafting goes off for 40 steps when its measured gain falls below 0.93 (all backends, see ink_serve.h)
    std::string dspark_path;     // optional external mtp.safetensors or dspark-*.gguf
    std::string vision_path;
    std::string ctrlgate_bias_path; // --ctrlgate-bias: folded pass-bias safetensors (ctrlgate_fold.py); Metal backend only, opt-in
};

struct BackendStats {
    size_t vram_experts_loaded = 0;
    size_t ram_experts_loaded = 0;
    size_t total_experts = 0;
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    int active_slots = 0;
    int max_slots = 1;
    KvDtype kv_dtype = KvDtype::FP16;
    uint64_t expert_selections = 0;   // routed experts counted on the batched path (decode), 0 when the backend does not count
    uint64_t expert_misses = 0;       // of those, the ones not in the card
    // LoopSpec-style early-exit counters (INK_EE): single-row decode forwards that skipped the remaining
    // passes vs the total early-exit-eligible forwards, and how many loop passes were actually executed.
    // ee_passes_run / ee_total is the mean pass count per eligible token; 0 when the backend has no early exit.
    uint64_t ee_fired = 0;
    uint64_t ee_total = 0;
    uint64_t ee_passes_run = 0;
};

// Candidate rows of forward_batch_cand: row r (in the order of the wanted-logits rows) holds `k` = min(kInkCandidates, vocab)
// ids and logits in val / idx [r * kInkCandidates + 0 .. k), and finite[r] (1 = every 67th logit of the row is finite).
struct CandRows {
    int rows = 0;
    int k = 0;
    std::vector<float> val;
    std::vector<int32_t> idx;
    std::vector<uint8_t> finite;
};

class InkBackend {
public:
    virtual ~InkBackend() = default;

    virtual const char* backend_name() const noexcept = 0;
    virtual std::string device_info() const = 0;
    virtual BackendStats stats() const = 0;
    virtual int effective_max_ctx() const { return 0; }
    virtual int effective_chunk() const { return 0; }     // the prefill chunk the backend really runs with (0: opts.chunk)
    // The last forward_batch failed only because the global K/V could not grow (no room in the card, none to spill to): the engine is fine, the
    // requests whose positions reach kv_capacity_tokens() are the ones to end (#6905); every other failure is fatal.
    virtual bool last_failure_is_kv_growth() const { return false; }
    virtual int kv_capacity_tokens() const { return 0; }

    // Many prompts queued at once (a burst of simultaneous users): the serve loop splits its per-step token budget over
    // every prefilling slot, which leaves a few tokens per slot, and a backend that runs one forward per slot pays its
    // whole fixed cost (every layer's weights read once) for each of those few tokens.  A backend returns N > 0 here to
    // have the loop serve fewer slots per step, oldest first, with at least N prompt tokens each (0 = the budget is
    // split over all of them, as before).  Ported from upstream e473dc980 (was CUDA-only there).
    virtual int min_prefill_tokens_per_slot() const noexcept { return 0; }

    // Load Section 1 trunk + DSpark + 3x loop-weighted Section 4 experts into device/host memory
    virtual bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) = 0;

    // vocab-shortlist mode (ink_vsl.h): true when the backend computes its unembed in the cropped
    // space and returns crop-width logits rows under INK_VOCAB_SHORTLIST=1. Backends that always
    // produce full-width rows (CPU) must NOT claim it: the serve loop hard-errors the combination
    // instead of corrupting crop-sized host buffers.
    virtual bool supports_vocab_shortlist() const noexcept { return false; }

    // Slot lifecycle (0 <= slot < opts.parallel)
    virtual bool alloc_slot(int slot, int max_ctx, KvDtype kv_dtype, std::string& err) = 0;
    virtual void free_slot(int slot) = 0;
    virtual void reset_slot(int slot) = 0;
    // Speculative rollback: restore KV + ShortConv state to `keep_len` (requires snapshot taken before verify!)
    virtual void snapshot_slot(int slot) = 0;
    virtual void rollback_slot(int slot, int keep_len) = 0;

    // Optional prompt-end conversation checkpoint (#6627): saves/restores SWA KV + ShortConv + DSpark state at `seq_len`
    // so multi-turn chats and exact repeats reuse the cached prompt even when hidden thinking or trailing tokens diverge.
    virtual bool save_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }
    virtual bool restore_prompt_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }

    // Separate shared-prefix snapshot; valid only while this slot's global KV prefix is intact.
    virtual bool supports_shared_checkpoint() const { return false; }
    virtual bool save_shared_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }
    virtual bool restore_shared_checkpoint(int slot, int seq_len) {
        (void)slot; (void)seq_len;
        return false;
    }

    // Cross-slot prefix cache primitives (CB-server cut 4): export the prompt-checkpoint state
    // at seq_len into a heap-owned blob that outlives the slot, and import it into a fresh
    // (just reset) slot. The blob carries whatever generation overwrites: SWA rings, ShortConv
    // histories, DSpark state. Global KV at positions < seq_len is read-only for a given token
    // prefix, so the importer re-runs nothing; the serve layer guarantees the same tokens.
    // The handle is opaque to the serve loop; the backend decides the serialization.
    virtual bool export_prompt_state(int slot, int seq_len, std::vector<uint8_t>& out) {
        (void)slot; (void)seq_len; (void)out;
        return false;
    }
    virtual bool import_prompt_state(int slot, int seq_len, const std::vector<uint8_t>& blob) {
        (void)slot; (void)seq_len; (void)blob;
        return false;
    }
    // Bytes an export at seq_len will occupy (0 when unsupported) - the cache budget uses it.
    virtual size_t prompt_state_bytes(int seq_len) const {
        (void)seq_len;
        return 0;
    }

    // Returns true when the on-device DSpark drafter is initialized and ready to serve drafts (#6633).
    virtual bool dspark_ready() const { return false; }

    // The serve loop tells the backend where a request's prompt ends (called once per request after reset_slot, before
    // the first prefill batch). A drafter that keeps a sliding window of the context (DFlash 2) can skip the prompt rows
    // older than its window; default: ignored. Ported from upstream 28666d64d.
    virtual void hint_prompt_len(int slot, int prompt_len) { (void)slot; (void)prompt_len; }

    // Batched 48-visit forward across 1..64 active slots!
    // logits_out: [batch.count_logits(), vocab_unpadded] FP32 (already softcapped by 30*tanh(z/30) and sliced to 200058).
    virtual bool forward_batch(
        const StepBatch& batch,
        float* logits_out,
        TapCapture* taps_out,
        std::string& err) = 0;

    // The same step, but a row of logits is not copied to the host: the backend returns, per wanted row, the kInkCandidates best
    // token ids with their logits (larger logit first, the smaller id first on equal logits - the order the sampler uses) and a
    // flag telling whether the row's every 67th logit is finite (what the host check looked at).  That is 128 x 8 bytes per row
    // instead of 200058 x 4, which is what limits many concurrent slots.  Exact by construction: the values are the very floats
    // forward_batch would have copied.  A backend that cannot do it returns false from supports_candidates() (the default).
    static constexpr int kInkCandidates = 128;
    virtual bool supports_candidates() const noexcept { return false; }
    virtual bool forward_batch_cand(const StepBatch& batch, CandRows& out, std::string& err) {
        (void)batch; (void)out;
        err = "this backend does not return candidate rows";
        return false;
    }

    // Greedy-only extreme of the candidate rows: only the argmax id per wanted row comes back, the unembed is
    // fused with argmax on the GPU and the full logits never exist anywhere (not even in device memory).
    // out is resized to count_logits rows, in the order of the wanted rows. Exact: same reduction order the
    // full-row host argmax uses (first max wins).
    virtual bool supports_greedy_argmax() const noexcept { return false; }
    virtual bool forward_batch_argmax(const StepBatch& batch, std::vector<int32_t>& out_ids, std::string& err) {
        (void)batch; (void)out_ids;
        err = "this backend does not return greedy argmax rows";
        return false;
    }

    // On-device DSpark Block-8 Recurrent Markov drafting for one slot.
    // Returns number of drafted tokens (0..max_draft, typically up to 7); returns 0 if unavailable/disabled.
    virtual int dspark_draft(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_draft,
        int32_t* out_draft_ids,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_draft; (void)out_draft_ids; (void)err;
        return 0;
    }

    // Outcome-probe join-key plumbing (INK_DRAFT_TOP8_DUMP): the serve layer reports the
    // prompt_len of the request occupying `slot` right before each draft call so the
    // backend-side dump rows can carry the same plen key as INK_VERROW_DUMP rows (the
    // fg-probe P1-1 cross-request slot-reuse guard). Non-pure default no-op: backends
    // without the top8 instrumentation ignore it. Pure annotation — never affects compute.
    virtual void dspark_note_plen(int slot, int prompt_len) {
        (void)slot; (void)prompt_len;
    }

    // Sampled-draft annotations (nongreedy-spec-decoding-spec.md, full Leviathan chain verify).
    //
    // `dspark_note_sampling` is the backend-facing contract for INK_SPEC_SAMPLED=1: called
    // once per slot right before its dspark_draft call with the requesting sampling options.
    // Semantics: when the backend implements sampled drafting (INK_DSPARK_SAMPLED=1) AND
    // `greedy()` is false AND no penalties are set, the next dspark_draft call on this slot
    // produces a chain SAMPLED from the drafter distribution q (dense-probability rows are
    // then available through dspark_sampled_row) instead of the argmax chain. When greedy()
    // is true or penalties are set the draft stays the argmax chain — the fused tree/copy
    // verify handles greedy and penalties are excluded from non-greedy speculation
    // (independence violation, exllamav3 lesson). Pure annotation default no-op: backends
    // without sampled drafting ignore it and their argmax chain keeps the legacy exact
    // one-hot-q verify semantics.
    virtual void dspark_note_sampling(int slot, bool greedy, bool penalties, float temperature) {
        (void)slot; (void)greedy; (void)penalties; (void)temperature;
    }

    // True when the backend can produce sampled chains + dense q rows (INK_DSPARK_SAMPLED=1
    // wired end to end). The serve layer uses this to open the merged-verify gate for
    // non-greedy requests: greedy slots are unaffected (their chains stay argmax and the
    // one-hot verify path is exact for them).
    virtual bool dspark_sampled_capable() const noexcept { return false; }

    // Dense drafter probability row q_i(.) of chain position i (0-based, the i-th draft
    // token) from the most recent dspark_draft call on `slot`, in the same indexing space
    // the backend's logits rows use (crop rows under vocab shortlist). q is the EXACT
    // normalized distribution the chain token was sampled from (Gumbel-softmax sampling on
    // device, host-normalized dense row — mathematically identical, fp32-write rounding
    // only). Returns nullptr when the last draft on this slot was an argmax chain or the
    // backend does not sample: callers treat nullptr as the one-hot q of the legacy path,
    // for which accept-with-p(d) verify is the exact Leviathan special case. The pointer is
    // owned by the backend and stays valid until the next dspark_draft call on the slot.
    virtual const float* dspark_sampled_row(int slot, int i) const noexcept {
        (void)slot; (void)i;
        return nullptr;
    }

    // D-cut observability of the MOST RECENT dspark_draft call on this slot
    // (dcut-port-spec.md §2/§4). gpu_ms is the draft forward's own GPU time (run_graph
    // is synchronous and the draft graph is one call), 0 when the backend has no GPU
    // timing — the caller then falls back to wall time. margins[i] is the chain step
    // (i+1) top1-top2 margin (0 when unsupported / D-cut disabled).
    struct DraftFeedback {
        float margins[8] = {};
        double gpu_ms = 0.0;
    };
    virtual void dspark_draft_feedback(int slot, DraftFeedback& out) const {
        (void)slot; (void)out;
    }
    // GPU ms of the most recent forward_batch / forward_batch_cand / forward_batch_argmax
    // (the verify pass in the spec loop), 0 when the backend cannot time it.
    virtual double last_forward_gpu_ms() const { return 0.0; }

    // The one drafter rule (strata/core/ink_draft_rule.hpp, ported from upstream 50d9661d2): true when the step at
    // `ctx_pos` is a plain step (no drafting at all — neither the fused tree step nor the dspark_draft + forward_batch
    // path). The serve loop skips its whole single-stream drafting block on it. Default false (no rule; Metal keeps
    // the governor as the only per-step decider until M1 Max long-context numbers say otherwise).
    virtual bool draft_plain_now(int ctx_pos) const { (void)ctx_pos; return false; }

    // Optional fused on-device greedy speculative step (W=4 Adaptive Beam Tree + zero-logits-D2H verify + commit).
    // Returns n_emit in 1..min(8, max_emit) on success, 0 to fall back to dspark_draft + forward_batch, or -1 on error.
    virtual int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos; (void)max_emit;
        (void)out_emitted; (void)out_drafted; (void)err;
        return 0;
    }

    // Optional fused greedy speculative step for COPY proposals (a linear
    // chain of n_prop host-supplied tokens verified inside the same K-row
    // pass as DSpark rows). Default: unsupported -> caller falls back.
    virtual int copy_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        const int32_t* proposals, int n_prop,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        (void)slot; (void)anchor_tok; (void)anchor_pos;
        (void)proposals; (void)n_prop; (void)max_emit;
        (void)out_emitted; (void)out_drafted; (void)err;
        return 0;
    }

    // Optional GPU Vision ViT encoder: returns true if encoded on device, false to fall back to CPU ViT.
    virtual bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) {
        (void)img; (void)out_embeds; (void)err;
        return false;
    }

    // Verify Section 5 selfcheck / golden ops parity on this backend
    virtual bool selfcheck(std::string& err) = 0;
};

// Factory functions (CPU always built; GPU backends plug in via CMake compile definitions!)
std::unique_ptr<InkBackend> make_cpu_backend();

#ifdef INKLING_ENABLE_CUDA
std::unique_ptr<InkBackend> make_cuda_backend();
// true when the GPU can run the Q8_0 dense path (int8 tensor-core GEMM: compute capability 8.0 or newer)
bool ink_cuda_q8f_supported(int gpu_index);
#endif
#ifdef INKLING_ENABLE_EP_CUDA
std::unique_ptr<InkBackend> make_ep_cuda_backend();
#endif
#ifdef INKLING_ENABLE_HIP
std::unique_ptr<InkBackend> make_hip_backend();
#endif
#ifdef INKLING_ENABLE_METAL
std::unique_ptr<InkBackend> make_metal_backend();
#endif
#ifdef INKLING_ENABLE_SYCL
std::unique_ptr<InkBackend> make_sycl_backend(const BackendOpts* opts = nullptr);
#endif

inline std::unique_ptr<InkBackend> make_default_backend(bool force_cpu = false, const BackendOpts* opts = nullptr) {
    (void)opts;
    if (!force_cpu) {
#ifdef INKLING_ENABLE_CUDA
        // Primary InkCudaBackend natively supports .strata, .gguf, safetensors, FP16/FP8/K8V8/K8V4 KV,
        // hybrid offload + GPU+SSD streaming, Dual-GPU EP, AND multi-GPU --layer-split!
        return make_cuda_backend();
#elif defined(INKLING_ENABLE_EP_CUDA)
        return make_ep_cuda_backend();
#elif defined(INKLING_ENABLE_HIP)
        return make_hip_backend();
#elif defined(INKLING_ENABLE_METAL)
        return make_metal_backend();
#elif defined(INKLING_ENABLE_SYCL)
        return make_sycl_backend(opts);
#endif
    }
    return make_cpu_backend();
}

}  // namespace ink2
