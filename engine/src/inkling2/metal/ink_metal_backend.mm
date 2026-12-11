// engine/src/inkling2/metal/ink_metal_backend.mm - InkBackend plugin for Apple Silicon Metal (strata-inkling)
// MIT License - Copyright (c) 2026 Strata contributors
#include "../ink_backend.h"
#include "../ink_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#define INK_METAL_WITH_MODEL_FILE 1
#include "ink_metal_runner.h"

#ifdef INK_METAL_EMBEDDED_SHADERS
#include "ink_metal_embedded_shaders.h"
#endif

namespace ink_metal {
inline bool InkMetalRunner::compile_shaders(const std::string& kernel_dir, std::string& err) {
#ifdef INK_METAL_EMBEDDED_SHADERS
    (void)kernel_dir;
    std::string why;
    lib_codecs = cx->compile_try({}, kInkMetalCodecsSrc, false, &why);
    if (lib_codecs < 0) { err = "codecs MSL: " + why; return false; }
    lib_ops = cx->compile_try({}, kInkMetalOpsSrc, false, &why);
    if (lib_ops < 0) { err = "ops MSL: " + why; return false; }
    lib_dspark = cx->compile_try({}, kInkMetalDsparkSrc, false, &why);
    if (lib_dspark < 0) { err = "dspark MSL: " + why; return false; }
    lib_vis = cx->compile_try({}, kInkMetalVisionSrc, false, &why);
    if (lib_vis < 0) { err = "vision MSL: " + why; return false; }
    lib_mpp = -1;
#ifdef INK_METAL_HAS_MPP_SRC
    if (cx->supports_metal4()) {
        std::string mwhy;
        lib_mpp = cx->compile_try({}, kInkMetalMppSrc, false, &mwhy);
        if (lib_mpp < 0) fprintf(stderr, "[ink_metal] Metal 4 MPP optional compile skipped: %s\n", mwhy.c_str());
    }
#endif
    return true;
#else
    std::string why;
    lib_codecs = cx->compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib_codecs < 0) { err = "codecs MSL: " + why; return false; }
    lib_ops = cx->compile_try({kernel_dir + "/ink_metal_ops.metal"}, "", false, &why);
    if (lib_ops < 0) { err = "ops MSL: " + why; return false; }
    lib_dspark = cx->compile_try({kernel_dir + "/ink_metal_dspark.metal"}, "", false, &why);
    if (lib_dspark < 0) { err = "dspark MSL: " + why; return false; }
    lib_vis = cx->compile_try({kernel_dir + "/ink_metal_vision.metal"}, "", false, &why);
    if (lib_vis < 0) { err = "vision MSL: " + why; return false; }
    lib_mpp = -1;
    if (cx->supports_metal4()) {
        std::string mwhy;
        lib_mpp = cx->compile_try({kernel_dir + "/ink_metal_mpp.metal"}, "", false, &mwhy);
        if (lib_mpp < 0) fprintf(stderr, "[ink_metal] Metal 4 MPP optional compile skipped: %s\n", mwhy.c_str());
    }
    return true;
#endif
}
}  // namespace ink_metal

namespace ink2 {

class MetalInkBackend final : public InkBackend {
public:
    struct PromptCkpt {
        bool valid = false;
        int seq_len = 0;
        ink_metal::InkMetalRunner::SlotSconvSnap sconv;
        std::vector<float> frnn;
        std::vector<std::vector<uint16_t>> swa_k, swa_v;   // per visit; empty for a global visit
        // Global-attention KV rows [0, seq_len) per visit; empty on same-slot checkpoints —
        // same-slot restore relies on the live rows never being overwritten by positions >=
        // seq_len, while a CROSS-SLOT import (prefix cache) has no such invariant: the
        // recipient's rows are uninitialized, and global attention reads every position
        // [0, qpos], so without these rows the resumed stream is silently wrong.
        std::vector<std::vector<uint16_t>> glob_k, glob_v;
        std::vector<uint16_t> dsp_k[3], dsp_v[3];          // DSpark context layers with a ring (0 and 2)
    };
    const char* backend_name() const noexcept override { return "metal"; }

    int effective_max_ctx() const override { return runner_.max_ctx; }

    bool dspark_ready() const override { return runner_.use_dspark; }

    bool supports_vocab_shortlist() const noexcept override { return true; }

    std::string device_info() const override {
        return cx_.device_name() + " (workSet=" +
               std::to_string((int)(cx_.recommended_working_set() / (1024ull * 1024ull * 1024ull))) + " GiB)";
    }

    BackendStats stats() const override {
        BackendStats s;
        s.total_experts = (size_t)mod_.man.c.n_phys * (size_t)mod_.man.c.n_experts;
        s.vram_experts_loaded = s.total_experts;  // Unified zero-copy Apple Silicon memory!
        s.ram_experts_loaded = 0;
        s.vram_used_bytes = cx_.allocated();
        s.vram_total_bytes = cx_.recommended_working_set();
        s.active_slots = active_slots_;
        s.max_slots = runner_.max_slots;
        s.kv_dtype = kv_dtype_;
        s.ee_fired = (uint64_t)runner_.ee_fired;
        s.ee_total = (uint64_t)runner_.ee_total;
        s.ee_passes_run = (uint64_t)runner_.ee_passes_run;
        return s;
    }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        if (kv_dtype_is_int_quant(opts.kv_dtype)) {
            err = "metal: --kv k8v4/k8v8 is not supported on the Metal backend (allocates fp16-sized pages); use --kv fp8 or fp16";
            return false;
        }
        kv_dtype_ = opts.kv_dtype;
        const char* force_mf = std::getenv("INK_METAL_FORCE_MODEL_FILE");
        if (model.kind == ModelSourceKind::Strata && !(force_mf && force_mf[0] == '1')) {
            if (!mod_.load(cx_, model.path, err)) return false;
        } else {
            if (!mod_.load_from_model_file(cx_, model, err)) return false;
        }
        const int par = std::max(1, std::min(64, opts.parallel));
        const int batch_cap = std::max(256, std::max(opts.chunk, par));
        if (!runner_.init(cx_, mod_, par, std::max(256, opts.max_ctx), batch_cap,
                          opts.enable_dspark, opts.vision_path, "", err,
                          kv_dtype_ == KvDtype::FP8_E4M3 ? 1 : 0,
                          opts.ctrlgate_bias_path)) {
            return false;
        }
        snaps_.resize((size_t)par);
        frnn_snaps_.resize((size_t)par);
        ckpts_.assign((size_t)par, PromptCkpt{});
        slot_used_.assign((size_t)par, 0);
        slot_beam_depth_.assign((size_t)par, runner_.is_apple10 ? 5 : 4);
        slot_ema_gain_.assign((size_t)par, 1.15);
        slot_cooldown_.assign((size_t)par, 0);
        slot_cd_len_.assign((size_t)par, 8);
        return true;
    }

    bool alloc_slot(int slot, int /*max_ctx*/, KvDtype /*kv_dtype*/, std::string& err) override {
        if (slot < 0 || slot >= runner_.max_slots) {
            err = "metal slot out of range";
            return false;
        }
        if (!slot_used_[slot]) { slot_used_[slot] = 1; ++active_slots_; }
        runner_.reset_slot(slot);
        ring_armed_ &= ~(1ull << slot);
        drop_ckpt(slot);
        slot_beam_depth_[slot] = runner_.is_apple10 ? 5 : 4;
        slot_ema_gain_[slot] = 1.15;
        slot_cooldown_[slot] = 0;
        slot_cd_len_[slot] = 8;
        if (last_ver_slot_ == slot) last_ver_slot_ = -1;
        if (last_tree_slot_ == slot) last_tree_slot_ = -1;
        return true;
    }

    void free_slot(int slot) override {
        if (slot >= 0 && slot < runner_.max_slots && slot_used_[slot]) {
            slot_used_[slot] = 0;
            --active_slots_;
            runner_.reset_slot(slot);
            ring_armed_ &= ~(1ull << slot);
            drop_ckpt(slot);
            if (last_ver_slot_ == slot) last_ver_slot_ = -1;
            if (last_tree_slot_ == slot) last_tree_slot_ = -1;
        }
    }

    void reset_slot(int slot) override {
        runner_.reset_slot(slot);
        if (slot >= 0 && slot < 64) ring_armed_ &= ~(1ull << slot);
        drop_ckpt(slot);
        if (slot >= 0 && slot < (int)slot_beam_depth_.size()) {
            slot_beam_depth_[slot] = runner_.is_apple10 ? 5 : 4;
            slot_ema_gain_[slot] = 1.15;
            slot_cooldown_[slot] = 0;
            slot_cd_len_[slot] = 8;
        }
        if (last_ver_slot_ == slot) last_ver_slot_ = -1;
        if (last_tree_slot_ == slot) last_tree_slot_ = -1;
    }

    void snapshot_slot(int slot) override {
        if (slot >= 0 && slot < (int)snaps_.size()) {
            ring_armed_ |= (1ull << slot);
            runner_.snapshot_slot(slot, snaps_[slot]);
            if (runner_.use_dspark) {
                const size_t D = (size_t)mod_.man.c.hidden;
                frnn_snaps_[slot].resize(D);
                std::memcpy(frnn_snaps_[slot].data(), runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D, D * 4);
            }
        }
    }

    void rollback_slot(int slot, int keep_len) override {
        if (slot < 0 || slot >= (int)snaps_.size()) return;
        // O(1) ZERO-REPLAY partial-accept rollback via ShortConv verify ring (linear verify!)
        // Composition capture (S1 fix): rows are indexed by global batch row m, so this
        // covers merged multi-slot verify too. m_star is the LAST committed row of this
        // slot (position keep_len-1 is the newest committed input); the ring entry at m_star
        // is the exact post-step conv state of the committed prefix - a pure function of it.
        if (ver_rows_.valid) {
            int m_star = -1, n_committed = 0;
            bool contiguous = true;
            int32_t replay_toks[64];
            for (int m = 0; m < ver_rows_.n; ++m) {
                if (ver_rows_.slots[m] != slot) continue;
                if (ver_rows_.pos[m] < keep_len) {
                    replay_toks[n_committed++] = ver_rows_.toks[m];
                    if (ver_rows_.pos[m] == keep_len - 1) m_star = m;
                }
            }
            if (n_committed > 0) {
                // positions of committed rows must form the contiguous tail base..keep_len-1;
                // count check suffices because rows of one slot are position-ascending and
                // unique in a verify batch.
                const int base = keep_len - n_committed;
                for (int m = 0, seen = 0; m < ver_rows_.n && contiguous; ++m) {
                    if (ver_rows_.slots[m] != slot || ver_rows_.pos[m] >= keep_len) continue;
                    if (ver_rows_.pos[m] != base + seen) contiguous = false;
                    ++seen;
                }
            }
            if (m_star >= 0 && ver_rows_.covered && contiguous) {
                runner_.restore_verify_step(slot, m_star);
                return;
            }
            if (contiguous) {
                // Ring miss (batch exceeded the 32-row ring) or stale composition: exact
                // replay fallback. Restore the pre-verify snapshot, then re-feed the
                // committed rows - conv state is a pure function of the committed inputs,
                // so the replayed state is bit-identical to the ring entry. This is the
                // correctness floor; it replaces the old restore-to-pre-verify fallback
                // which silently dropped the accepted tokens' conv contributions.
                runner_.restore_slot(slot, snaps_[slot]);
                if (runner_.use_dspark && !frnn_snaps_[slot].empty()) {
                    const size_t D = (size_t)mod_.man.c.hidden;
                    std::memcpy(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D, frnn_snaps_[slot].data(), D * 4);
                }
                if (n_committed > 0) {
                    StepBatch rb;
                    // capture_taps on: the replayed rows ARE the committed inputs, so their
                    // tap capture is semantically exact — it rewrites the dsp_ctx entries at
                    // the committed positions AND lets the per-row f_rnn overwrite leave
                    // dsp_frnn_slot with the feature of the last committed input row
                    // (keep_len-1), which is precisely the vendor apos-1 contract. With
                    // capture_taps=false the slot kept the pre-verify frnn_snaps_ restore,
                    // which is stale by exactly the accepted length (defer-repair mode had
                    // no later repair forward to correct it).
                    rb.capture_taps = true;
                    const int base = keep_len - n_committed;
                    for (int i = 0; i < n_committed; ++i) rb.push(slot, base + i, replay_toks[i], false);
                    std::string rerr;
                    in_replay_ = true;
                    const bool ok = forward_batch(rb, nullptr, nullptr, rerr);
                    in_replay_ = false;
                    if (!ok) fprintf(stderr, "[ink_metal] rollback replay failed for slot %d: %s\n", slot, rerr.c_str());
                }
                return;
            }
        }
        if (slot == last_ver_slot_ && keep_len > last_ver_pos0_ && keep_len <= last_ver_pos0_ + last_ver_m_) {
            runner_.restore_verify_step(slot, keep_len - last_ver_pos0_ - 1);
            return;
        }
        // O(1) ZERO-REPLAY early-stop rollback for multi-branch tree commit!
        if (slot == last_tree_slot_ && keep_len >= last_tree_anchor_ &&
            keep_len < last_tree_anchor_ + (int)last_tree_path_.size()) {
            runner_.restore_slot(slot, snaps_[slot]);
            const int kept = keep_len - last_tree_anchor_;
            if (kept > 0) {
                std::vector<int32_t> sub(last_tree_path_.begin(), last_tree_path_.begin() + kept);
                runner_.commit_tree_path(slot, last_tree_anchor_, sub);
            } else if (runner_.use_dspark && !frnn_snaps_[slot].empty()) {
                const size_t D = (size_t)mod_.man.c.hidden;
                std::memcpy(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D, frnn_snaps_[slot].data(), D * 4);
            }
            return;
        }
        runner_.restore_slot(slot, snaps_[slot]);
        if (runner_.use_dspark && !frnn_snaps_[slot].empty()) {
            const size_t D = (size_t)mod_.man.c.hidden;
            std::memcpy(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D, frnn_snaps_[slot].data(), D * 4);
        }
    }

    // Prompt-end conversation checkpoint (#6627), the same contract as the CUDA / HIP / CPU backends: save_prompt_checkpoint(slot, n)
    // is called right after the prompt's first n tokens went through the slot, restore_prompt_checkpoint(slot, n) when a later request
    // shares exactly those n tokens. Global KV at positions < n is left alone by whatever the slot generated afterwards, so only the
    // state that generation overwrites is kept: the SWA rings (40 visits + DSpark context layers 0 and 2), the ShortConv histories and
    // the drafter's latest f_rnn. Without it a chat that ends in hidden thinking / a tool call never matches the whole-stream prefix
    // and every turn reads its whole history again.
    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= (int)ckpts_.size() || seq_len <= 0 || seq_len > runner_.max_ctx) return false;
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        PromptCkpt& ck = ckpts_[slot];
        ck.valid = false;
        runner_.snapshot_slot(slot, ck.sconv);
        ck.swa_k.resize((size_t)c.n_visits);
        ck.swa_v.resize((size_t)c.n_visits);
        for (int v = 0; v < c.n_visits; ++v) {
            if (!c.is_swa[c.phys_for_visit(v)]) { ck.swa_k[v].clear(); ck.swa_v[v].clear(); continue; }
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const size_t n = std::min<size_t>((size_t)seq_len, stride) * row;
            ck.swa_k[v].resize(n);
            ck.swa_v[v].resize(n);
            // element bytes follow the cache dtype: fp8 rows are half of fp16; the uint16_t
            // vectors are byte containers here (n elements x 2 bytes nominally, halved for fp8).
            const size_t kv_eb = runner_.kv_fp8 ? 1 : 2;
            std::memcpy(ck.swa_k[v].data(), runner_.kv_k[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
            std::memcpy(ck.swa_v[v].data(), runner_.kv_v[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
        }
        for (int l = 0; l < 3; ++l) { ck.dsp_k[l].clear(); ck.dsp_v[l].clear(); }
        ck.frnn.clear();
        if (runner_.use_dspark) {
            const size_t D = (size_t)c.hidden;
            ck.frnn.assign(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D,
                           runner_.dsp_frnn_slot.as<float>() + (size_t)(slot + 1) * D);
            for (int l = 0; l < 3; ++l) {
                if (!c.dspark_is_swa[l]) continue;   // the global layer keeps positions < seq_len
                const size_t stride = (size_t)runner_.dsp_kv_stride[l];
                const size_t n = std::min<size_t>((size_t)seq_len, stride) * row;
                ck.dsp_k[l].resize(n);
                ck.dsp_v[l].resize(n);
                std::memcpy(ck.dsp_k[l].data(), runner_.dsp_ctx_k[l].as<uint16_t>() + (size_t)slot * stride * row, n * 2);
                std::memcpy(ck.dsp_v[l].data(), runner_.dsp_ctx_v[l].as<uint16_t>() + (size_t)slot * stride * row, n * 2);
            }
        }
        ck.seq_len = seq_len;
        ck.valid = true;
        return true;
    }

    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= (int)ckpts_.size()) return false;
        PromptCkpt& ck = ckpts_[slot];
        if (!ck.valid || ck.seq_len != seq_len) return false;
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        runner_.restore_slot(slot, ck.sconv);
        // The target is back at the prompt boundary. Rebuild the external
        // drafter from the retained target rows before asking for candidates.
        auto history = runner_.feature_history.find(slot);
        if (history != runner_.feature_history.end()) history->second.sent = -1;
        const size_t kv_eb0 = runner_.kv_fp8 ? 1 : 2;
        for (int v = 0; v < c.n_visits; ++v) {
            if (ck.swa_k[v].empty()) continue;
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const size_t kv_eb = kv_eb0;
            std::memcpy(runner_.kv_k[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, ck.swa_k[v].data(), ck.swa_k[v].size() * kv_eb);
            std::memcpy(runner_.kv_v[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, ck.swa_v[v].data(), ck.swa_v[v].size() * kv_eb);
        }
        // Cross-slot imports (glob rows non-empty): global attention reads rows [0, seq_len)
        // at every later position; the recipient slot has nothing valid there. Same-slot
        // restores leave these vectors empty — the live rows are already correct.
        if (!ck.glob_k.empty()) {
            for (int v = 0; v < c.n_visits; ++v) {
                if (v >= (int)ck.glob_k.size() || ck.glob_k[v].empty()) continue;
                const size_t stride = (size_t)runner_.visit_kv_stride[v];
                std::memcpy(runner_.kv_k[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb0, ck.glob_k[v].data(), ck.glob_k[v].size() * kv_eb0);
                std::memcpy(runner_.kv_v[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb0, ck.glob_v[v].data(), ck.glob_v[v].size() * kv_eb0);
            }
        }
        if (runner_.use_dspark && !ck.frnn.empty()) {
            const size_t D = (size_t)c.hidden;
            std::memcpy(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D, ck.frnn.data(), D * 4);
            for (int l = 0; l < 3; ++l) {
                if (ck.dsp_k[l].empty()) continue;
                const size_t stride = (size_t)runner_.dsp_kv_stride[l];
                std::memcpy(runner_.dsp_ctx_k[l].as<uint16_t>() + (size_t)slot * stride * row, ck.dsp_k[l].data(), ck.dsp_k[l].size() * 2);
                std::memcpy(runner_.dsp_ctx_v[l].as<uint16_t>() + (size_t)slot * stride * row, ck.dsp_v[l].data(), ck.dsp_v[l].size() * 2);
            }
        }
        // the rollback snapshot and the verify / tree rings describe the state the slot had before this restore
        snapshot_slot(slot);
        if (last_ver_slot_ == slot) last_ver_slot_ = -1;
        if (last_tree_slot_ == slot) last_tree_slot_ = -1;
        slot_cooldown_[slot] = 0;
        return true;
    }

    // ---- cross-slot prefix cache state blobs (CB-server cut 4) ----
    // Blob layout: u32 magic 'PST2', u32 seq_len, u32 use_dspark|kv_fp8,
    // then per-field u64 byte counts. All data little-endian host order.
    // PST2 carries the global-attention KV rows [0, seq_len) that PST1 omitted: without
    // them a cross-slot import resumed the decoder with uninitialized global KV (every
    // position [0, qpos] is read by global layers), i.e. a silently diverged stream.
    bool write_ckpt_blob(const PromptCkpt& ck, std::vector<uint8_t>& out) const {
        out.clear();
        auto put = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto put64 = [&](uint64_t v) { put(&v, 8); };
        const uint32_t magic = 0x32545350u;  // 'PST2'
        const uint32_t sl = static_cast<uint32_t>(ck.seq_len);
        // bit 0: use_dspark, bit 1: main KV is fp8 — a cross-dtype blob never restores (fail-fast)
        const uint32_t dsp = (runner_.use_dspark ? 1u : 0u) | (runner_.kv_fp8 ? 2u : 0u);
        put(&magic, 4); put(&sl, 4); put(&dsp, 4);
        auto putv32 = [&](const std::vector<float>& v) {
            put64(v.size());
            if (!v.empty()) put(v.data(), v.size() * 4);
        };
        auto putv16 = [&](const std::vector<uint16_t>& v) {
            put64(v.size());
            if (!v.empty()) put(v.data(), v.size() * 2);
        };
        putv32(ck.sconv.k); putv32(ck.sconv.v); putv32(ck.sconv.attn); putv32(ck.sconv.mlp);
        putv32(ck.frnn);
        put64(ck.swa_k.size());
        for (const auto& x : ck.swa_k) putv16(x);
        put64(ck.swa_v.size());
        for (const auto& x : ck.swa_v) putv16(x);
        put64(ck.glob_k.size());
        for (const auto& x : ck.glob_k) putv16(x);
        put64(ck.glob_v.size());
        for (const auto& x : ck.glob_v) putv16(x);
        for (int l = 0; l < 3; ++l) { putv16(ck.dsp_k[l]); putv16(ck.dsp_v[l]); }
        return true;
    }
    bool read_ckpt_blob(const std::vector<uint8_t>& in, int seq_len, PromptCkpt& ck) const {
        size_t pos = 0;
        auto get = [&](void* p, size_t n) -> bool {
            if (pos + n > in.size()) return false;
            std::memcpy(p, in.data() + pos, n);
            pos += n;
            return true;
        };
        auto get64 = [&](uint64_t& v) -> bool { return get(&v, 8); };
        uint32_t magic = 0, sl = 0, dsp = 0;
        if (!get(&magic, 4) || !get(&sl, 4) || !get(&dsp, 4)) return false;
        if (magic != 0x32545350u || (int)sl != seq_len) return false;
        if (((dsp & 1u) != 0u) != runner_.use_dspark) return false;
        if (((dsp >> 1) & 1u) != (uint32_t)runner_.kv_fp8) return false;  // dtype mismatch: recompute, never mix
        auto getv32 = [&](std::vector<float>& v) -> bool {
            uint64_t n = 0;
            if (!get64(n) || n > (1ull << 30)) return false;
            v.resize(n);
            return n == 0 || get(v.data(), n * 4);
        };
        auto getv16 = [&](std::vector<uint16_t>& v) -> bool {
            uint64_t n = 0;
            if (!get64(n) || n > (1ull << 30)) return false;
            v.resize(n);
            return n == 0 || get(v.data(), n * 2);
        };
        ck.valid = false;
        if (!getv32(ck.sconv.k) || !getv32(ck.sconv.v) || !getv32(ck.sconv.attn) || !getv32(ck.sconv.mlp)) return false;
        if (!getv32(ck.frnn)) return false;
        uint64_t nv = 0;
        if (!get64(nv)) return false;
        ck.swa_k.assign(nv, {});
        for (auto& x : ck.swa_k) if (!getv16(x)) return false;
        if (!get64(nv)) return false;
        ck.swa_v.assign(nv, {});
        for (auto& x : ck.swa_v) if (!getv16(x)) return false;
        if (!get64(nv)) return false;
        ck.glob_k.assign(nv, {});
        for (auto& x : ck.glob_k) if (!getv16(x)) return false;
        if (!get64(nv)) return false;
        ck.glob_v.assign(nv, {});
        for (auto& x : ck.glob_v) if (!getv16(x)) return false;
        for (int l = 0; l < 3; ++l) {
            if (!getv16(ck.dsp_k[l]) || !getv16(ck.dsp_v[l])) return false;
        }
        if (pos != in.size()) return false;
        ck.seq_len = seq_len;
        ck.valid = true;
        return true;
    }

    bool export_prompt_state(int slot, int seq_len, std::vector<uint8_t>& out) override {
        if (slot < 0 || slot >= (int)ckpts_.size()) return false;
        // Export the LIVE slot state at the current boundary: capture it the same way
        // save_prompt_checkpoint does, without disturbing the slot's own checkpoint.
        if (seq_len <= 0 || seq_len > runner_.max_ctx) return false;
        PromptCkpt tmp;
        tmp.seq_len = seq_len;
        runner_.snapshot_slot(slot, tmp.sconv);
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        tmp.swa_k.resize((size_t)c.n_visits);
        tmp.swa_v.resize((size_t)c.n_visits);
        tmp.glob_k.resize((size_t)c.n_visits);
        tmp.glob_v.resize((size_t)c.n_visits);
        for (int v = 0; v < c.n_visits; ++v) {
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const bool is_swa = c.is_swa[c.phys_for_visit(v)] != 0;
            // SWA visits: the ring's first min(seq_len, stride) rows hold the freshest window.
            // Global visits: rows [0, seq_len) verbatim — the recipient slot has no other
            // source for them, and global attention reads every position [0, qpos].
            const size_t rows_copied = is_swa ? std::min<size_t>((size_t)seq_len, stride) : (size_t)seq_len;
            const size_t n = rows_copied * row;
            if (!is_swa) {
                tmp.glob_k[v].resize(n);
                tmp.glob_v[v].resize(n);
                const size_t kv_eb = runner_.kv_fp8 ? 1 : 2;
                std::memcpy(tmp.glob_k[v].data(), runner_.kv_k[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
                std::memcpy(tmp.glob_v[v].data(), runner_.kv_v[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
                tmp.swa_k[v].clear(); tmp.swa_v[v].clear();
                continue;
            }
            tmp.swa_k[v].resize(n);
            tmp.swa_v[v].resize(n);
            const size_t kv_eb = runner_.kv_fp8 ? 1 : 2;
            std::memcpy(tmp.swa_k[v].data(), runner_.kv_k[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
            std::memcpy(tmp.swa_v[v].data(), runner_.kv_v[v].as<uint8_t>() + (size_t)slot * stride * row * kv_eb, n * kv_eb);
        }
        if (runner_.use_dspark) {
            const size_t D = (size_t)c.hidden;
            tmp.frnn.assign(runner_.dsp_frnn_slot.as<float>() + (size_t)slot * D,
                            runner_.dsp_frnn_slot.as<float>() + (size_t)(slot + 1) * D);
            for (int l = 0; l < 3; ++l) {
                const size_t stride = (size_t)runner_.dsp_kv_stride[l];
                const bool is_swa = c.dspark_is_swa[l] != 0;
                // The drafter's KV never affects output correctness (drafts are proposals,
                // the target verifies), but a corrupted draft context halves acceptance —
                // keep both ring rows and global rows faithful anyway; the bytes are small.
                const size_t rows = is_swa ? std::min<size_t>((size_t)seq_len, stride) : (size_t)seq_len;
                const size_t n = rows * row;
                tmp.dsp_k[l].resize(n);
                tmp.dsp_v[l].resize(n);
                std::memcpy(tmp.dsp_k[l].data(), runner_.dsp_ctx_k[l].as<uint16_t>() + (size_t)slot * stride * row, n * 2);
                std::memcpy(tmp.dsp_v[l].data(), runner_.dsp_ctx_v[l].as<uint16_t>() + (size_t)slot * stride * row, n * 2);
            }
        }
        return write_ckpt_blob(tmp, out);
    }

    bool import_prompt_state(int slot, int seq_len, const std::vector<uint8_t>& blob) override {
        if (slot < 0 || slot >= (int)ckpts_.size()) return false;
        PromptCkpt& ck = ckpts_[slot];
        if (!read_ckpt_blob(blob, seq_len, ck)) return false;
        return restore_prompt_checkpoint(slot, seq_len);
    }

    size_t prompt_state_bytes(int seq_len) const override {
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        const size_t kv_eb = runner_.kv_fp8 ? 1 : 2;
        size_t total = 64;
        const size_t nkv = 3ul * (c.n_kv * c.head_dim);
        const size_t nd  = 3ul * c.hidden;
        total += (size_t)c.n_visits * (2 * nkv + 2 * nd) * 4;  // sconv k,v + attn,mlp
        int nswa = 0;
        for (int v = 0; v < c.n_visits; ++v) if (c.is_swa[c.phys_for_visit(v)]) ++nswa;
        for (int v = 0; v < c.n_visits; ++v) {
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const bool is_swa = c.is_swa[c.phys_for_visit(v)] != 0;
            const size_t rows = is_swa ? std::min<size_t>((size_t)seq_len, stride) : (size_t)seq_len;
            total += 2 * rows * row * kv_eb;
        }
        if (runner_.use_dspark) {
            total += (size_t)c.hidden * 4;
            for (int l = 0; l < 3; ++l) {
                const size_t stride = (size_t)runner_.dsp_kv_stride[l];
                const bool is_swa = c.dspark_is_swa[l] != 0;
                const size_t rows = is_swa ? std::min<size_t>((size_t)seq_len, stride) : (size_t)seq_len;
                total += 2 * rows * row * 2;   // dsp rows are fp16 byte containers
            }
        }
        (void)nswa;
        return total;
    }

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) override {
        if (batch.n_tokens <= 0) return true;
        static const bool prof_on = std::getenv("STRATA_INK_PROF") != nullptr;
        const double prof_t0 = prof_on ? mtl::now_s() : 0.0;
        // Auto-slice oversized multi-slot prefill batches (e.g. --bench --parallel 64 --prompt-len 64 -> M=4096)
        // Auto-slice oversized batches or batches whose per-slot span would wrap the SWA KV ring (upstream #7098)
        int slice_cap = runner_.max_batch;
        if (runner_.swa_span_cap > 0 && batch.n_tokens > runner_.swa_span_cap) {
            std::unordered_map<int, std::pair<int, int>> slot_span;
            for (int i = 0; i < batch.n_tokens; ++i) {
                const int s = batch.slot_ids[i];
                const int p = batch.pos[i];
                auto it = slot_span.find(s);
                if (it == slot_span.end()) slot_span.emplace(s, std::make_pair(p, p));
                else { it->second.first = std::min(it->second.first, p); it->second.second = std::max(it->second.second, p); }
            }
            for (const auto& kv : slot_span) {
                const int lo = kv.second.first, hi = kv.second.second;
                if (hi >= runner_.swa_ring && (hi - lo + 1) > runner_.swa_span_cap) {
                    slice_cap = std::min(slice_cap, runner_.swa_span_cap);
                    break;
                }
            }
        }
        if (batch.n_tokens > slice_cap) {
            const int V = runner_.vn;
            int out_row = 0;
            for (int off = 0; off < batch.n_tokens; off += slice_cap) {
                const int take = std::min(slice_cap, batch.n_tokens - off);
                StepBatch sub;
                sub.capture_taps = batch.capture_taps;
                sub.img_embeds = batch.img_embeds;
                int sub_want = 0;
                for (int i = 0; i < take; ++i) {
                    const int k = off + i;
                    const bool wl = batch.want_logits[k] != 0;
                    if (wl) ++sub_want;
                    sub.push(batch.slot_ids[k], batch.pos[k], batch.token_ids[k], wl, batch.img_embed_idx[k]);
                }
                float* sub_lg = (logits_out && sub_want > 0) ? (logits_out + (size_t)out_row * V) : nullptr;
                if (!forward_batch(sub, sub_lg, taps_out, err)) return false;
                out_row += sub_want;
            }
            return true;
        }
        ink_metal::InkBatchStep st;
        st.M = batch.n_tokens;
        st.slot_ids = batch.slot_ids;
        st.pos = batch.pos;
        st.tok_ids = batch.token_ids;
        st.capture_taps = batch.capture_taps;
        capture_verify_ring(st);
        const int D = mod_.man.c.hidden;
        bool any_img = false;
        for (int idx : batch.img_embed_idx) if (idx >= 0) { any_img = true; break; }
        if (any_img && batch.img_embeds) {
            st.is_img.assign((size_t)st.M, 0);
            st.img_embeds.assign((size_t)st.M * D, 0.0f);
            for (int m = 0; m < st.M; ++m) {
                if (batch.img_embed_idx[m] >= 0) {
                    st.is_img[m] = 1;
                    std::memcpy(st.img_embeds.data() + (size_t)m * D,
                                batch.img_embeds + (size_t)batch.img_embed_idx[m] * D,
                                (size_t)D * sizeof(float));
                }
            }
        }

        const int n_want = batch.count_logits();
        st.compute_logits = (n_want > 0 && logits_out != nullptr);
        if (st.compute_logits) {
            if (n_want == 1) {
                for (int m = 0; m < st.M; ++m) {
                    if (batch.want_logits[m]) { st.logits_last_only_idx = m; break; }
                }
                if (!runner_.forward_batch(st, logits_out, nullptr, err)) return false;
            } else if (st.M > 64 || n_want < st.M) {
                // The runner computes the unembed for the FIRST min(M, 64) rows of the batch. With several requests ending their
                // prompt in one batch of more than 64 rows, the wanted rows lie further down and came back as zeros (greedy token 0):
                // the more slots, the more of the first replies were wrong (0.2.21 GRID: 9 of 32 clients at --parallel 32).
                // Same gather for verify batches: M draft tokens of one slot want every row anyway (n_want == M),
                // but merged continuous-batch steps often carry rows that need no logits - unembed those rows never.
                if (n_want > 64) { err = "metal: more than 64 logits rows in one batch"; return false; }
                st.logits_last_only_idx = -1;
                for (int m = 0; m < st.M; ++m) if (batch.want_logits[m]) st.logits_rows.push_back(m);
                if (!runner_.forward_batch(st, logits_out, nullptr, err)) return false;
            } else {
                const int V = runner_.vn;
                std::vector<float> all_lg((size_t)st.M * V);
                st.logits_last_only_idx = -1;
                if (!runner_.forward_batch(st, all_lg.data(), nullptr, err)) return false;
                int dst_row = 0;
                for (int m = 0; m < st.M; ++m) {
                    if (batch.want_logits[m]) {
                        std::memcpy(logits_out + (size_t)dst_row * V,
                                    all_lg.data() + (size_t)m * V,
                                    (size_t)V * sizeof(float));
                        ++dst_row;
                    }
                }
            }
        } else {
            if (!runner_.forward_batch(st, nullptr, nullptr, err)) return false;
        }
        (void)taps_out;
        // INK_KV_DUMP=<dir>[,pos=N][,visits=a,b,c]: one-shot dump of the first N token positions
        // of every touched slot's KV (raw FP16 bits) for entropy/quantization analysis (LoomKV).
        if (!kv_dump_done_) {
            static const char* spec = std::getenv("INK_KV_DUMP");
            if (spec && spec[0]) {
                kv_dump_done_ = true;
                std::string dir = spec;
                int npos = 256;
                std::vector<int> visits;
                const size_t comma = dir.find(',');
                std::string opts;
                if (comma != std::string::npos) { opts = dir.substr(comma + 1); dir = dir.substr(0, comma); }
                if (!opts.empty()) {
                    size_t pp = opts.find("pos=");
                    if (pp != std::string::npos) npos = std::atoi(opts.c_str() + pp + 4);
                    size_t vp = opts.find("visits=");
                    if (vp != std::string::npos) {
                        const char* s = opts.c_str() + vp + 7;
                        while (*s && (std::isdigit((unsigned char)*s) || *s == ',')) {
                            visits.push_back((int)std::strtol(s, (char**)&s, 10));
                            if (*s == ',') ++s;
                        }
                    }
                }
                if (visits.empty()) {
                    // default: first SWA visit, first global visit, and a mid-loop pair of each kind
                    const auto& cc = mod_.man.c;
                    int first_swa = -1, first_glb = -1, mid_swa = -1, mid_glb = -1;
                    for (int v = 0; v < cc.n_visits; ++v) {
                        const bool sw = cc.is_swa[cc.phys_for_visit(v)] != 0;
                        if (sw && first_swa < 0) first_swa = v;
                        if (!sw && first_glb < 0) first_glb = v;
                        if (v >= cc.n_visits / 2) {
                            if (sw && mid_swa < 0) mid_swa = v;
                            if (!sw && mid_glb < 0) mid_glb = v;
                        }
                    }
                    for (int v : {first_swa, first_glb, mid_swa, mid_glb})
                        if (v >= 0) visits.push_back(v);
                }
                std::unordered_set<int> slots;
                for (int m = 0; m < st.M; ++m) slots.insert(st.slot_ids[m]);
                for (int s : slots) {
                    int hi = 0;
                    for (int m = 0; m < st.M; ++m) if (st.slot_ids[m] == s) hi = std::max(hi, st.pos[m]);
                    std::string derr;
                    if (!runner_.dump_kv_prefix(dir, s, std::min(npos, hi + 1), visits, derr))
                        std::fprintf(stderr, "[ink_metal] INK_KV_DUMP failed: %s\n", derr.c_str());
                }
            }
        }
        if (prof_on) {
            static double s_wall[9] = {}, s_gpu[9] = {}; static long s_n[9] = {};
            const int mi = st.M < 1 ? 1 : (st.M > 8 ? 8 : st.M);
            s_wall[mi] += (mtl::now_s() - prof_t0) * 1e3;
            s_gpu[mi] += runner_.last_gpu_ms;
            ++s_n[mi];
            static long total = 0;
            if (++total % 32 == 0) {
                std::string line;
                for (int m = 1; m <= 8; ++m) {
                    if (!s_n[m]) continue;
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "M%d(n=%ld wall=%.2fms gpu=%.2fms host=%.2fms) ",
                                  m, s_n[m], s_wall[m] / s_n[m], s_gpu[m] / s_n[m], (s_wall[m] - s_gpu[m]) / s_n[m]);
                    line += buf;
                }
                std::fprintf(stderr, "[ink PROF fwd] %s\n", line.c_str());
            }
        }
        return true;
    }

    bool supports_candidates() const noexcept override { return true; }

    bool supports_greedy_argmax() const noexcept override { return true; }

    // Greedy verify rows: the fused unembed+argmax kernel never materializes logits at all -
    // no b_logits write, no softcap sweep, no host memcpy. One pass over the unembed weight, 4 bytes per row back.
    bool forward_batch_argmax(const StepBatch& batch, std::vector<int32_t>& out_ids, std::string& err) override {
        const int nrows = batch.count_logits();
        if (nrows <= 0) { out_ids.clear(); return true; }
        if (batch.n_tokens > runner_.max_batch) {
            err = "metal: greedy argmax rows do not slice yet";
            return false;
        }
        ink_metal::InkBatchStep st;
        st.M = batch.n_tokens;
        st.slot_ids = batch.slot_ids;
        st.pos = batch.pos;
        st.tok_ids = batch.token_ids;
        st.capture_taps = batch.capture_taps;
        capture_verify_ring(st);
        const int D = mod_.man.c.hidden;
        bool any_img = false;
        for (int idx : batch.img_embed_idx) if (idx >= 0) { any_img = true; break; }
        if (any_img && batch.img_embeds) {
            st.is_img.assign((size_t)st.M, 0);
            st.img_embeds.assign((size_t)st.M * D, 0.0f);
            for (int m = 0; m < st.M; ++m) {
                if (batch.img_embed_idx[m] >= 0) {
                    st.is_img[m] = 1;
                    std::memcpy(st.img_embeds.data() + (size_t)m * D,
                                batch.img_embeds + (size_t)batch.img_embed_idx[m] * D,
                                (size_t)D * sizeof(float));
                }
            }
        }
        st.compute_logits = true;
        if (nrows == 1) {
            for (int m = 0; m < st.M; ++m) {
                if (batch.want_logits[m]) { st.logits_last_only_idx = m; break; }
            }
        } else {
            st.logits_last_only_idx = -1;
            if (nrows < st.M) {
                for (int m = 0; m < st.M; ++m) if (batch.want_logits[m]) st.logits_rows.push_back(m);
            }
        }
        // fused unembed+topk for 5..16 rows (mm8-identical GEMM, logits never materialized);
        // the argmax of a row is its first candidate key. smaller row counts keep the fused mv+argmax route.
        const auto& uti = mod_.man.get("model.llm.unembed.weight");
        const bool fused = nrows >= 5 && nrows <= 16 && uti.fmt == ink_metal::FMT_S6;
        st.want_topk = fused;
        out_ids.assign((size_t)nrows, 0);
        if (!runner_.forward_batch(st, nullptr, fused ? nullptr : out_ids.data(), err)) return false;
        if (fused) {
            const uint64_t* keys = (const uint64_t*)runner_.bd_fk_out.ptr;
            for (int r = 0; r < nrows; ++r) {
                const uint64_t key = keys[(size_t)r * 128];
                out_ids[(size_t)r] = (int32_t)(0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFull));
            }
        }
        // #879: the dedicated argmax/fused-topk kernels now write per-row finite flags
        // (same g%67==0 sampling the host check used). A poisoned row reports id -1 so the
        // serve loop ends the request with "nonfinite" instead of emitting a garbage token.
        const int* fin = (const int*)runner_.bd_tk_fin.ptr;
        const bool fin_valid = fused ||
            ((uti.fmt == ink_metal::FMT_Q8ROW || uti.fmt == ink_metal::FMT_BF16 || uti.fmt == ink_metal::FMT_S6)
             && nrows <= 4);
        if (fin_valid) {
            for (int r = 0; r < nrows; ++r) if (fin[r] == 0) out_ids[(size_t)r] = -1;
        } else {
            // materialized-logits fallback (nrows > 4 non-fused): check the rows in b_logits
            const float* lg = (const float*)runner_.b_logits.ptr;
            const int V = runner_.vn;
            for (int r = 0; r < nrows; ++r) {
                const float* row = lg + (size_t)r * V;
                for (int g = 0; g < V; g += 67) {
                    if (!std::isfinite(row[g])) { out_ids[(size_t)r] = -1; break; }
                }
            }
        }
        // vocab-shortlist: the GPU argmax ids are cropped-unembed rows; the backend-facing contract
        // is ORIGINAL token ids (the serve loop never sees the crop space outside logits rows).
        // -1 (nonfinite row marker) passes through unchanged by construction of the map.
        if (runner_.vsl.active) {
            for (int r = 0; r < nrows; ++r) out_ids[(size_t)r] = runner_.vsl.map(out_ids[(size_t)r]);
        }
        return true;
    }

    // Exact top-128 candidate rows (#6779 metal port): the step computes logits into the runner's
    // internal unified-memory buffer WITHOUT the host memcpy of full rows, then the GPU bitonic
    // top-k passes extract the 128 best (id, logit) pairs per wanted row - 1KB per row instead of 800KB.
    bool forward_batch_cand(const StepBatch& batch, CandRows& out, std::string& err) override {
        const int nrows = batch.count_logits();
        if (nrows <= 0) { out.rows = 0; out.k = 0; return true; }
        if (batch.n_tokens > runner_.max_batch) {
            // slicing candidate batches is not wired yet: leave this step on the full-row path
            out.rows = 0;
            err = "metal: candidate rows do not slice yet";
            return false;
        }
        if (nrows > 64) {
            // Same ceiling as the dense path (n_want > 64 rejection above): the runner's
            // b_logits materializes at most min(max_batch, 64) rows. Serving a larger cand
            // batch would read uninitialized unified memory for rows 65+ — refusing (out.rows
            // = 0) lets the serve layer degrade the request to the full-row path instead of
            // silently corrupting every row past the buffer (q50 SCORE_ERR root cause).
            out.rows = 0;
            err = "metal: more than 64 candidate rows in one batch";
            return false;
        }
        if (!runner_.ensure_topk(nrows)) { err = "no memory for the candidate scratch"; return false; }

        ink_metal::InkBatchStep st;
        st.M = batch.n_tokens;
        st.slot_ids = batch.slot_ids;
        st.pos = batch.pos;
        st.tok_ids = batch.token_ids;
        st.capture_taps = batch.capture_taps;
        capture_verify_ring(st);
        const int D = mod_.man.c.hidden;
        bool any_img = false;
        for (int idx : batch.img_embed_idx) if (idx >= 0) { any_img = true; break; }
        if (any_img && batch.img_embeds) {
            st.is_img.assign((size_t)st.M, 0);
            st.img_embeds.assign((size_t)st.M * D, 0.0f);
            for (int m = 0; m < st.M; ++m) {
                if (batch.img_embed_idx[m] >= 0) {
                    st.is_img[m] = 1;
                    std::memcpy(st.img_embeds.data() + (size_t)m * D,
                                batch.img_embeds + (size_t)batch.img_embed_idx[m] * D,
                                (size_t)D * sizeof(float));
                }
            }
        }
        // compute logits for wanted rows only, into the internal buffer; NO host copy of full rows.
        st.compute_logits = true;
        if (nrows == 1) {
            for (int m = 0; m < st.M; ++m) {
                if (batch.want_logits[m]) { st.logits_last_only_idx = m; break; }
            }
        } else {
            st.logits_last_only_idx = -1;
            if (nrows < st.M) {
                for (int m = 0; m < st.M; ++m) if (batch.want_logits[m]) st.logits_rows.push_back(m);
            }
        }
        const int V = runner_.vn;
        // fused unembed+topk for 5..16 rows: mm8-identical GEMM with logits never materialized.
        // fewer rows keep the legacy materialize+run_topk route (exactness of the mv baseline path).
        static const bool no_fused = std::getenv("STRATA_INK_NO_FUSED_TOPK") != nullptr;
        const auto& uti = mod_.man.get("model.llm.unembed.weight");
        const bool fused = !no_fused && nrows >= 5 && nrows <= 16 && uti.fmt == ink_metal::FMT_S6;
        st.want_topk = fused;
        if (!runner_.forward_batch(st, nullptr, nullptr, err)) return false;
        if (!fused) runner_.run_topk(nrows, V);

        out.rows = nrows;
        out.k = std::min(kInkCandidates, V);
        // Reuse the caller's capacity across steps: reserve-then-overwrite instead of assign()
        // (assign frees+reallocs under libc++ when the count differs; the decode loop calls this
        // 30-40x/s and every element is overwritten below anyway, so the old contents are never read).
        const size_t need = (size_t)nrows * kInkCandidates;
        if (out.val.capacity() < need) out.val.reserve(need);
        if (out.idx.capacity() < need) out.idx.reserve(need);
        out.val.resize(need);
        out.idx.resize(need);
        if (out.finite.capacity() < (size_t)nrows) out.finite.reserve((size_t)nrows);
        out.finite.resize((size_t)nrows);
        const uint64_t* keys = (const uint64_t*)(fused ? runner_.bd_fk_out.ptr : runner_.bd_tk_out.ptr);
        const int* fin = (const int*)runner_.bd_tk_fin.ptr;
        const int kc = out.k;
        for (int k = 0; k < nrows; ++k) {
            const uint64_t* rkeys = keys + (size_t)k * kInkCandidates;
            for (int j = 0; j < kc; ++j) {
                const uint64_t key = rkeys[j];
                int32_t id = (int32_t)(0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFull));
                uint32_t b = (uint32_t)(key >> 32);
                b ^= (b & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
                float fv;
                std::memcpy(&fv, &b, 4);
                if (id < 0 || id >= V) id = 0;
                // vocab-shortlist: candidate keys are cropped rows; emit ORIGINAL token ids so the
                // serve-side sampling/history (original ids throughout) never re-maps them.
                if (runner_.vsl.active) id = runner_.vsl.map(id);
                out.val[(size_t)k * kInkCandidates + j] = fv;
                out.idx[(size_t)k * kInkCandidates + j] = id;
            }
            out.finite[k] = fin[k] != 0 ? 1 : 0;
        }
        return true;
    }

    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
                     int32_t* out_draft_ids, std::string& /*err*/) override {
        if (!runner_.use_dspark || max_draft <= 0) return 0;
        const int req = std::min(7, max_draft);
        int32_t tmp[7]{};
        int n = runner_.dspark_draft_block8(slot, anchor_tok, anchor_pos, tmp, req);
        // INK_TEST_DSPARK_ERRATICS=<comma ordinals> (test-only, zero cost when unset):
        // on these per-slot draft-call ordinals the second proposed token is bumped by
        // one, guaranteeing mid-chain rejection. This is the rejection-injection hook the
        // wrap-zone SWA-ring invariant harness needs on the REAL backend — natural rejection
        // does not reliably fire inside a chosen position window.
        static const std::vector<int> erratics = [] {
            std::vector<int> out;
            const char* e = std::getenv("INK_TEST_DSPARK_ERRATICS");
            if (!e) return out;
            std::string s = e;
            size_t p = 0;
            while (p < s.size()) {
                char* ee = nullptr;
                long x = std::strtol(s.c_str() + p, &ee, 10);
                if (ee == s.c_str() + p) break;
                out.push_back((int)x);
                p = (size_t)(ee - s.c_str());
                if (p < s.size() && s[p] == ',') ++p;
            }
            return out;
        }();
        if (!erratics.empty() && slot >= 0 && slot < 64) {
            static int ordinals[64] = {};
            if (n > 0 && std::find(erratics.begin(), erratics.end(), ordinals[slot]) != erratics.end()) {
                tmp[1] += 1;
                n = std::max(n, 2);
            }
            ++ordinals[slot];
        }
        // Sampled-chain q row capture: valid only when the runner actually sampled this
        // chain (sampled_qrows_n > 0); otherwise the slot's rows clear and the verify
        // falls back to the exact one-hot rule for the argmax chain.
        if (slot >= 0 && slot < 64) {
            if (n > 0 && runner_.sampled_qrows_n > 0) {
                const size_t V = (size_t)runner_.vn;
                const int rows = std::min(n, runner_.sampled_qrows_n);
                qrows_slot[slot].assign(runner_.sampled_qrows.begin(),
                                        runner_.sampled_qrows.begin() + (size_t)rows * V);
                qrows_nd[slot] = rows;
            } else {
                qrows_nd[slot] = 0;
            }
        }
        for (int i = 0; i < n; ++i) out_draft_ids[i] = tmp[i];
        return n;
    }

    void dspark_draft_feedback(int /*slot*/, DraftFeedback& out) const override {
        std::memcpy(out.margins, runner_.last_draft_margins, sizeof(out.margins));
        out.gpu_ms = runner_.last_draft_gpu_ms;
    }

    void dspark_note_plen(int slot, int prompt_len) override {
        if (slot >= 0 && slot < 64) runner_.draft_slot_plen[slot] = prompt_len;
    }

    // INK_DSPARK_SAMPLED=1 / INK_SPEC_SAMPLED=1 sampled-chain plumbing
    // (nongreedy-spec-decoding-spec.md). The serve layer notes the sampling intent per
    // slot before each draft; the runner decides argmax vs Gumbel-sampled at dispatch
    // build time. q rows are copied into per-slot host storage after each draft so the
    // merged-verify consumption can read every slot's rows after all drafts ran (the
    // runner's sampled_qrows scratch belongs to the most recent draft call only).
    void dspark_note_sampling(int slot, bool greedy, bool penalties, float temperature) override {
        if (slot < 0 || slot >= 64) return;
        runner_.draft_note_sample[slot] = !greedy && !penalties;
        runner_.draft_note_temp[slot] = temperature;
    }
    bool dspark_sampled_capable() const noexcept override {
        return runner_.use_dspark_sampled && runner_.use_dspark_meff;
    }
    mutable std::vector<float> qrows_slot[64];
    mutable int qrows_nd[64] = {};
    const float* dspark_sampled_row(int slot, int i) const noexcept override {
        if (slot < 0 || slot >= 64 || i < 0 || i >= qrows_nd[slot]) return nullptr;
        const size_t V = (size_t)runner_.vn;
        if (qrows_slot[slot].size() < ((size_t)i + 1) * V) return nullptr;
        return qrows_slot[slot].data() + (size_t)i * V;
    }

    double last_forward_gpu_ms() const override { return runner_.last_gpu_ms; }

    int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) override {
        if (const char* fd_env = std::getenv("INK_DFLASH_FD")) {
            // Single-slot text probe: send only newly committed feature rows.
            const int fd = atoi(fd_env);
            // Mixed batches interleave rows from both slots. Select only this slot's rows and require an unbroken position chain.
            auto it=runner_.feature_history.find(slot);
            if(it==runner_.feature_history.end()) return 0;
            auto& history=it->second;
            const bool reset=history.sent<0;
            const int start=std::max({0,history.sent,anchor_pos-2047});
            const int kept=anchor_pos-start;
            // Generation can evict prompt features from the ring. Continue
            // ordinary decoding until the whole draft window is available.
            for (int pos = start; pos < anchor_pos; ++pos) {
                if (history.positions[pos % history.capacity] != pos) return 0;
            }
            auto transfer = [&](void* data, size_t bytes, bool sending) {
                char* cursor = static_cast<char*>(data);
                while (bytes) {
                    ssize_t n = sending ? write(fd,cursor,bytes) : read(fd,cursor,bytes);
                    if (n <= 0) return false;
                    cursor += n; bytes -= n;
                }
                return true;
            };
            int request[]={start,kept,int(anchor_tok),std::min(7,max_emit-1),slot,int(reset)};
            if(kept<=0) return 0;
            if(!transfer(request,sizeof(request),true)){err="draft IPC header";return -1;}
            const int d=mod_.man.c.hidden;
            for(int layer=0;layer<4;++layer) for(int pos=start;pos<anchor_pos;++pos) {
                float* feature=history.rows.data()+((pos%history.capacity)*4+layer)*d;
                if(!transfer(feature,d*sizeof(float),true)){err="draft IPC features";return -1;}
            }
            history.sent=anchor_pos;
            const int proposed=request[3];
            ink_metal::InkBatchStep st;
            st.M=proposed+1; st.slot_ids.assign(st.M,slot); st.pos.resize(st.M); st.tok_ids.resize(st.M);
            st.tok_ids[0]=anchor_tok;
            if (!transfer(&st.tok_ids[1],proposed*sizeof(int32_t),false)) {err="draft IPC reply";return -1;}
            for (int i=0;i<st.M;++i) st.pos[i]=anchor_pos+i;
            st.compute_logits=true; st.record_verify_ring=true;
            int32_t ids[8]{};
            if (!runner_.forward_batch(st,nullptr,ids,err)) return -1;
            // vocab-shortlist: verify argmax rows are cropped-space indices; convert to original
            // token ids before comparing against the (original-id) IPC proposals.
            if (runner_.vsl.active) for (int z = 0; z < st.M; ++z) ids[z] = runner_.vsl.map(ids[z]);
            int matched=0;
            while (matched<proposed && ids[matched]==st.tok_ids[matched+1]) ++matched;
            std::copy(ids,ids+matched+1,out_emitted);
            if (matched<proposed) runner_.restore_verify_step(slot,matched);
            last_ver_slot_=slot;last_ver_pos0_=anchor_pos;last_ver_m_=st.M;last_tree_slot_=-1;
            if (out_drafted) *out_drafted=proposed;
            return matched+1;
        }
        if (!runner_.use_dspark || !runner_.use_dspark_meff || slot < 0 || slot >= runner_.max_slots ||
            max_emit < 2 || anchor_pos <= 0 || anchor_pos + 12 >= runner_.max_ctx) {
            return 0;
        }

        // Realized-gain adaptive cooldown: on high-entropy prose where DSpark cannot beat plain M=1,
        // execute zero-logits-D2H fused GPU argmax M=1 directly (zero regression!), then probe periodically!
        if (slot_cooldown_[slot] > 0) {
            --slot_cooldown_[slot];
            ink_metal::InkBatchStep st;
            st.M = 1;
            st.slot_ids = {slot};
            st.pos = {anchor_pos};
            st.tok_ids = {anchor_tok};
            st.capture_taps = true;
            st.compute_logits = true;
            int32_t tok = 0;
            if (!runner_.forward_batch(st, nullptr, &tok, err)) return -1;
            if (runner_.vsl.active) tok = runner_.vsl.map(tok);
            out_emitted[0] = tok;
            if (out_drafted) *out_drafted = 0;
            last_ver_slot_ = -1;
            last_tree_slot_ = -1;
            return 1;
        }

        const double t_step0 = mtl::now_s();
        const bool is_bf16_trunk = (mod_.man.get("model.llm.layers.0.attn.wq_du.weight").fmt == ink_metal::FMT_BF16);
        const bool is_sq10 = (mod_.man.build.find("10") != std::string::npos);
        // Calibrated on M6 24GB SQ-10 locked: plain M1 pass = 27.1ms (was 13.5 - half the truth,
        // which doubled apparent speculative gain and kept drafting on content where it loses).
        static const double t_plain_override = [] { const char* e = std::getenv("INK_TPLAIN"); return e ? atof(e) : -1.0; }();
        const double t_plain_ms = (t_plain_override > 0) ? t_plain_override
            : (runner_.is_apple10 ? (is_bf16_trunk ? 17.2 : (is_sq10 ? 27.1 : 14.8)) : 41.0);

        auto update_gain = [&](int n_emit) {
            static const bool acc_log = std::getenv("INK_ACCLOG") != nullptr;
            if (acc_log) {
                static long hist[16] = {}, nlog = 0;
                ++hist[std::min(15, n_emit)];
                if (++nlog % 64 == 0) {
                    std::fprintf(stderr, "[ink ACC] emit-len hist:");
                    for (int i = 1; i <= 9; ++i) std::fprintf(stderr, " %d:%ld", i, hist[i]);
                    std::fprintf(stderr, " (n=%ld)\n", nlog);
                }
            }
            const double step_ms = std::max(1.0, (mtl::now_s() - t_step0) * 1e3);
            const double step_gain = (double)n_emit * t_plain_ms / step_ms;
            slot_ema_gain_[slot] = 0.72 * slot_ema_gain_[slot] + 0.28 * step_gain;
            if (step_gain >= 1.05) {
                slot_ema_gain_[slot] = std::max(slot_ema_gain_[slot], 1.14);
                slot_cd_len_[slot] = 8;
            } else if (slot_ema_gain_[slot] < 0.90) {
                slot_cooldown_[slot] = slot_cd_len_[slot];
                slot_cd_len_[slot] = std::min(16, slot_cd_len_[slot] + 4);
                slot_ema_gain_[slot] = 0.96;
            }
        };

        ink_metal::InkDraftTree tree;
        static const int max_b_override = [] { const char* e = std::getenv("INK_TREE_BUDGET"); return e ? atoi(e) : -1; }();
        const int max_b = (max_b_override > 0) ? max_b_override : ((max_emit <= 4) ? std::min(10, max_emit + 2) : 10);
        const int dcap = std::max(4, std::min(slot_beam_depth_[slot], std::min(7, max_emit - 1)));
        const int tm = runner_.dspark_draft_beam_tree(slot, anchor_tok, anchor_pos, max_b, /*dynamic_bayes=*/true, tree, dcap);
        if (tm <= 1) return 0;

        if (tree.is_linear) {
            ink_metal::InkBatchStep st;
            st.M = tm;
            st.slot_ids.assign((size_t)tm, slot);
            st.pos.resize((size_t)tm);
            for (int i = 0; i < tm; ++i) st.pos[i] = anchor_pos + i;
            st.tok_ids = tree.tok_ids;
            st.capture_taps = true;
            st.compute_logits = true;
            st.record_verify_ring = true;
            ver_rows_.valid = false;   // internal fused verify rewrites the ring outside composition capture
            int32_t ver_ids[32]{};
            if (!runner_.forward_batch(st, nullptr, ver_ids, err)) return -1;
            // vocab-shortlist: verify argmax rows are cropped-space indices; convert once, then every
            // comparison (against original-id draft tokens) and every emission is in original ids.
            if (runner_.vsl.active) for (int z = 0; z < tm; ++z) ver_ids[z] = runner_.vsl.map(ver_ids[z]);

            const int rem = std::min(tm - 1, max_emit - 1);
            int acc = 0;
            for (int i = 0; i < rem; ++i) {
                if (ver_ids[i] == tree.tok_ids[i + 1]) {
                    out_emitted[acc++] = ver_ids[i];
                } else {
                    break;
                }
            }
            out_emitted[acc] = ver_ids[acc];
            if (acc < tm - 1) runner_.restore_verify_step(slot, acc);

            last_ver_slot_ = slot;
            last_ver_pos0_ = anchor_pos;
            last_ver_m_ = tm;
            last_tree_slot_ = -1;
            slot_beam_depth_[slot] = std::max(4, std::min(7, acc + 3));
            if (out_drafted) *out_drafted = rem;
            update_gain(1 + acc);
            return 1 + acc;
        }

        // Multi-branch W=4 Beam Tree verify + O(1) GPU commit (exact 0.00000 KLD, zero logits D2H!)
        snapshot_slot(slot);
        ink_metal::InkBatchStep st;
        st.M = tm;
        st.slot_ids.assign((size_t)tm, slot);
        st.pos.resize((size_t)tm);
        int max_d = 1;
        for (int i = 0; i < tm; ++i) {
            st.pos[i] = anchor_pos + tree.depths[i];
            if (tree.depths[i] > max_d) max_d = tree.depths[i];
        }
        st.tok_ids = tree.tok_ids;
        st.capture_taps = true;
        st.compute_logits = true;
        st.is_tree = true;
        st.tree_anchor_pos = anchor_pos;
        st.tree_parent = tree.parents;
        st.tree_anc_mask = tree.anc_masks;
        int32_t ver_ids[32]{};
        if (!runner_.forward_batch(st, nullptr, ver_ids, err)) return -1;
        if (runner_.vsl.active) for (int z = 0; z < tm; ++z) ver_ids[z] = runner_.vsl.map(ver_ids[z]);

        std::vector<int32_t> path;
        path.reserve(8);
        path.push_back(0);
        int cur_node = 0;
        int acc = 0;
        while (acc + 1 < max_emit) {
            const int32_t tn = ver_ids[cur_node];
            int mc = -1;
            for (int ci = cur_node + 1; ci < tm; ++ci) {
                if (tree.parents[ci] == cur_node && tree.tok_ids[ci] == tn) { mc = ci; break; }
            }
            if (mc < 0) break;
            out_emitted[acc++] = tn;
            path.push_back(mc);
            cur_node = mc;
        }
        out_emitted[acc] = ver_ids[cur_node];
        runner_.commit_tree_path(slot, anchor_pos, path);

        last_tree_slot_ = slot;
        last_tree_anchor_ = anchor_pos;
        last_tree_path_ = std::move(path);
        last_ver_slot_ = -1;
        slot_beam_depth_[slot] = std::max(4, std::min(7, acc + 3));
        if (out_drafted) *out_drafted = max_d;
        update_gain(1 + acc);
        return 1 + acc;
    }

    // Copy-proposal verify: host supplied a linear chain of n_prop tokens (a
    // suffix-match continuation). Verified inside ONE forward_batch pass with
    // the same row arithmetic as dspark_spec_step_greedy's linear path (bit
    // equality preserved by sharing it). Returns 1+accepted, 0 to fall back.
    int copy_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        const int32_t* proposals, int n_prop,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) override {
        if (n_prop < 1 || max_emit < 2 || anchor_pos <= 0 ||
            anchor_pos + n_prop + 1 >= runner_.max_ctx ||
            slot < 0 || slot >= runner_.max_slots) {
            return 0;
        }
        const int tm = std::min(1 + n_prop, max_emit);
        if (tm < 2) return 0;
        ink_metal::InkBatchStep st;
        st.M = tm;
        st.slot_ids.assign((size_t)tm, slot);
        st.pos.resize((size_t)tm);
        st.tok_ids.resize((size_t)tm);
        st.tok_ids[0] = anchor_tok;
        for (int i = 1; i < tm; ++i) st.tok_ids[i] = proposals[i - 1];
        for (int i = 0; i < tm; ++i) st.pos[i] = anchor_pos + i;
        st.capture_taps = true;
        st.compute_logits = true;
        st.record_verify_ring = true;
        ver_rows_.valid = false;   // internal fused verify rewrites the ring outside composition capture
        int32_t ver_ids[32]{};
        if (!runner_.forward_batch(st, nullptr, ver_ids, err)) return -1;
        // vocab-shortlist: the copy proposals are original ids (host-matched history tokens,
        // already membership-filtered in ink_serve.h); convert the cropped verify argmax rows once
        // so the acceptance comparison and emissions are original ids.
        if (runner_.vsl.active) for (int z = 0; z < tm; ++z) ver_ids[z] = runner_.vsl.map(ver_ids[z]);

        int acc = 0;
        const int rem = tm - 1;
        while (acc < rem && ver_ids[acc] == st.tok_ids[acc + 1]) {
            out_emitted[acc] = ver_ids[acc];
            ++acc;
        }
        out_emitted[acc] = ver_ids[acc];
        if (acc < rem) runner_.restore_verify_step(slot, acc);

        last_ver_slot_ = slot;
        last_ver_pos0_ = anchor_pos;
        last_ver_m_ = tm;
        last_tree_slot_ = -1;
        if (out_drafted) *out_drafted = rem;
        return 1 + acc;
    }

    bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) override {
        if (img.file.empty()) return false;
        if (!runner_.ensure_vision(err)) return false;
        int ntok = 0;
        return runner_.vis.encode_image_file(cx_, img.file, out_embeds, ntok, err);
    }

    bool selfcheck(std::string& err) override {
        if (runner_.mod == nullptr) {
            return selfcheck_device(err);
        }
        StepBatch b;
        b.push(0, 0, 1, true);
        std::vector<float> lg((size_t)runner_.vn);
        runner_.reset_slot(0);
        if (!forward_batch(b, lg.data(), nullptr, err)) return false;
        for (float v : lg) {
            if (!std::isfinite(v)) { err = "metal selfcheck produced non-finite logits"; return false; }
        }
        runner_.reset_slot(0);
        return true;
    }

    bool selfcheck_device(std::string& err) {
        runner_.cx = &cx_;
        if (runner_.lib_codecs < 0) {
            if (!runner_.compile_shaders("", err)) return false;
        }
        // Verify M1/M2 S3_K/S5_K gate-up pipelines compile cleanly (#6608) alongside ink_linear_f32!
        auto p_f32 = cx_.pipeline(runner_.lib_codecs, "ink_linear_f32");
        (void)cx_.pipeline(runner_.lib_codecs, "ink_moe_gu_situ");
        (void)cx_.pipeline(runner_.lib_codecs, "ink_moe_gu_sk23");
        (void)cx_.pipeline(runner_.lib_codecs, "ink_moe_gu_sk3");
        (void)cx_.pipeline(runner_.lib_codecs, "ink_moe_gu_sk5");

        constexpr int N = 32, K = 64, M = 2;
        mtl::Buffer bw = cx_.alloc((size_t)N * K * sizeof(float));
        mtl::Buffer bx = cx_.alloc((size_t)M * K * sizeof(float));
        mtl::Buffer by = cx_.alloc((size_t)M * N * sizeof(float));
        float* wp = bw.as<float>();
        float* xp = bx.as<float>();
        float* yp = by.as<float>();
        for (size_t i = 0; i < (size_t)N * K; ++i) wp[i] = std::sin((float)(i % 97)) * 0.5f - 0.25f;
        for (size_t i = 0; i < (size_t)M * K; ++i) xp[i] = std::cos((float)(i % 89)) * 0.5f;
        std::memset(yp, 0, (size_t)M * N * sizeof(float));

        mtl::Dispatch d;
        d.p = &p_f32;
        d.grid[0] = (uint32_t)((N + 3) / 4);
        d.grid[1] = (uint32_t)((M + 3) / 4);
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(bw), mtl::Arg::B(bx), mtl::Arg::B(by),
                  mtl::Arg::V(N), mtl::Arg::V(K), mtl::Arg::V(M)};
        cx_.run({d});

        bool ok = true;
        for (int m = 0; m < M && ok; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += wp[(size_t)n * K + k] * xp[(size_t)m * K + k];
                const float got = yp[(size_t)m * N + n];
                if (!std::isfinite(got) || std::fabs(ref - got) > 1e-4f * std::max(1.0f, std::fabs(ref))) {
                    err = "metal selfcheck F32 linear mismatch at (" + std::to_string(m) + "," + std::to_string(n) +
                          "): ref=" + std::to_string(ref) + " got=" + std::to_string(got);
                    ok = false;
                    break;
                }
            }
        }
        cx_.free(bw);
        cx_.free(bx);
        cx_.free(by);
        return ok;
    }

private:
    void drop_ckpt(int slot) {
        if (slot >= 0 && slot < (int)ckpts_.size()) ckpts_[slot].valid = false;
    }
    // Verify-ring arming (S1 fix, hoisted into a shared helper): snapshot_slot() arms a
    // slot for its next speculative pass; the first multi-row batch containing an armed
    // slot IS the verify batch. The ring rows are indexed by global batch row m, so
    // merged multi-slot verify compositions record every row of every slot. The legacy
    // same-slot heuristic stays as the fallback for callers that verify without snapshot
    // arming. Called identically from ALL three serve entry paths (dense logits,
    // candidate rows, fused greedy argmax) — before the fix only the dense path
    // recorded, so greedy/penalty-free verify (the production default) rolled back
    // against stale or missing ring data on every partial accept.
    void capture_verify_ring(ink_metal::InkBatchStep& st) {
        if (in_replay_ || st.M <= 1) return;
        uint64_t batch_armed = 0;
        for (int m = 0; m < st.M; ++m) {
            const int s = st.slot_ids[m];
            if (s >= 0 && s < 64) batch_armed |= ring_armed_ & (1ull << s);
        }
        bool armed_hit = (batch_armed != 0);
        bool same_slot_small = false;
        if (!armed_hit && st.M <= 8) {
            bool same_slot = true;
            for (int m = 1; m < st.M; ++m) if (st.slot_ids[m] != st.slot_ids[0]) { same_slot = false; break; }
            same_slot_small = same_slot;
        }
        if (armed_hit || same_slot_small) {
            st.record_verify_ring = true;
            ver_rows_.valid = true;
            ver_rows_.covered = (st.M <= 32);
            ver_rows_.n = std::min(st.M, 64);
            for (int m = 0; m < ver_rows_.n; ++m) {
                ver_rows_.slots[m] = st.slot_ids[m];
                ver_rows_.pos[m] = st.pos[m];
                ver_rows_.toks[m] = st.tok_ids[m];
            }
            ring_armed_ &= ~batch_armed;
            if (same_slot_small && !armed_hit) {
                last_ver_slot_ = st.slot_ids[0];
                last_ver_pos0_ = st.pos[0];
                last_ver_m_ = st.M;
            }
        }
    }
    std::vector<PromptCkpt> ckpts_;
    mtl::Context cx_;
    ink_metal::InkMetalModel mod_;
    ink_metal::InkMetalRunner runner_;
    std::vector<ink_metal::InkMetalRunner::SlotSconvSnap> snaps_;
    std::vector<std::vector<float>> frnn_snaps_;
    std::vector<uint8_t> slot_used_;
    std::vector<int> slot_beam_depth_;
    std::vector<double> slot_ema_gain_;
    std::vector<int> slot_cooldown_;
    std::vector<int> slot_cd_len_;
    int last_ver_slot_ = -1, last_ver_pos0_ = -1, last_ver_m_ = 0;
    bool kv_dump_done_ = false;
    // Verify-ring composition capture (S1 fix): the ring rows are indexed by the
    // GLOBAL batch row m (not per-slot ordinal), so a merged multi-slot verify
    // batch leaves a restorable snapshot for every row of every slot. The
    // composition is captured only when the batch was armed by snapshot_slot()
    // (the InkBackend rollback contract: snapshot precedes the speculative pass),
    // which is what distinguishes a verify batch from chunked prefill.
    struct VerRows {
        bool valid = false;
        bool covered = false;          // all rows fit the 32-row ring
        int n = 0;
        int slots[64];
        int pos[64];
        int32_t toks[64];
    } ver_rows_;
    uint64_t ring_armed_ = 0;          // bitmask: snapshot_slot() armed this slot for its next speculative pass
    bool in_replay_ = false;           // replay fallback re-enters forward_batch: never capture there
    int last_tree_slot_ = -1, last_tree_anchor_ = -1;
    std::vector<int32_t> last_tree_path_;
    int active_slots_ = 0;
    KvDtype kv_dtype_ = KvDtype::FP16;
};

std::unique_ptr<InkBackend> make_metal_backend() {
    return std::make_unique<MetalInkBackend>();
}

}  // namespace ink2
