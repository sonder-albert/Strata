// Exercise the real serve scheduler with recurrent state and append-only global KV, without a GPU.
#include "ink_serve.h"
#include <chrono>
#include <cstdlib>
#include <thread>

namespace {
void require(bool ok) { if (!ok) std::abort(); }
class MockBackend final : public ink2::InkBackend {
    struct Checkpoint { std::vector<int32_t> prefix; uint64_t recurrent = 0; };
    std::vector<int32_t> global[2];
    uint64_t recurrent[2] = {};
    int position[2] = {};
    Checkpoint prompt[2], shared[2];
    bool save(int s, int n, Checkpoint& ck) {
        require(position[s] == n);
        if (std::getenv("INK_TEST_NO_CHECKPOINT")) return false;
        ck.prefix.assign(global[s].begin(), global[s].begin() + n);
        ck.recurrent = recurrent[s];
        return true;
    }
    bool restore(int s, int n, const Checkpoint& ck) {
        if (ck.prefix.empty() || static_cast<int>(ck.prefix.size()) != n) return false;
        // A snapshot of recurrent state alone cannot repair overwritten global KV.
        require(global[s].size() >= ck.prefix.size());
        require(std::equal(ck.prefix.begin(), ck.prefix.end(), global[s].begin()));
        position[s] = n;
        recurrent[s] = ck.recurrent;
        return true;
    }
    // what a real backend's teardown does to the stack below main (CUDA / driver calls, free lists): it reuses the frames the serve loop had
#if defined(_MSC_VER)
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    static void scribble_stack(int depth) {
        volatile unsigned char buf[16384];
        for (size_t i = 0; i < sizeof buf; ++i) buf[i] = 0xA5;
        if (depth > 0) scribble_stack(depth - 1);
        buf[0] = buf[sizeof buf - 1];
    }
public:
    // INK_TEST_SLOW_TEARDOWN_MS: the real backends take seconds to free a model after the serve loop returns (QUIT); the shutdown test uses this
    // to hold that window open while the client has already closed stdin, and the stack below main is overwritten as a real teardown does.
    // Ported from upstream (QuitShutdown test dependency).
    ~MockBackend() override {
        if (const char* ms = std::getenv("INK_TEST_SLOW_TEARDOWN_MS")) {
            scribble_stack(16);
            std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(ms)));
        }
    }
    const char* backend_name() const noexcept override { return "prefix-test"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override { reset_slot(s); return true; }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override { global[s].clear(); recurrent[s] = 0; position[s] = 0; prompt[s] = {}; shared[s] = {}; }
    void snapshot_slot(int) override {}
    bool selfcheck(std::string&) override { return true; }
    bool save_prompt_checkpoint(int s, int n) override { return save(s, n, prompt[s]); }
    bool restore_prompt_checkpoint(int s, int n) override { return restore(s, n, prompt[s]); }
    // Cross-slot prefix cache blob: u32 seq_len + recurrent u64 + the exact prefix tokens.
    // Import validity: the slot is fresh (global empty) - prefill rows rewrite global KV.
    bool export_prompt_state(int s, int n, std::vector<uint8_t>& out) override {
        if (std::getenv("INK_TEST_NO_PFXCACHE")) return false;
        if (n <= 0 || (int)global[s].size() < n || position[s] != n) return false;
        out.clear();
        auto put = [&](const void* p, size_t sz) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + sz);
        };
        const uint32_t sl = (uint32_t)n;
        put(&sl, 4);
        put(&recurrent[s], 8);
        put(global[s].data(), (size_t)n * 4);
        return true;
    }
    bool import_prompt_state(int s, int n, const std::vector<uint8_t>& blob) override {
        if (!global[s].empty()) return false;   // import target must be a fresh slot
        if (blob.size() != 12 + (size_t)n * 4) return false;
        uint32_t sl = 0;
        std::memcpy(&sl, blob.data(), 4);
        if ((int)sl != n) return false;
        std::memcpy(&recurrent[s], blob.data() + 4, 8);
        global[s].resize(n);
        std::memcpy(global[s].data(), blob.data() + 12, (size_t)n * 4);
        position[s] = n;
        return true;
    }
    size_t prompt_state_bytes(int seq_len) const override { return 12 + (size_t)seq_len * 4; }
    bool supports_shared_checkpoint() const override { return !std::getenv("INK_TEST_NO_CHECKPOINT"); }
    bool save_shared_checkpoint(int s, int n) override { return save(s, n, shared[s]); }
    bool restore_shared_checkpoint(int s, int n) override { return restore(s, n, shared[s]); }
    // INK_TEST_DSPARK=1 (wired by Engine(dspark=True)): a deterministic drafter that predicts the
    // mock model's own argmax chain — every draft is accepted, which exercises the merged-verify
    // machinery (chain draft, batched verify rows, per-slot emit, draft counters) without a GPU.
    bool dspark_enabled() const { return std::getenv("INK_TEST_DSPARK") != nullptr; }
    bool dspark_ready() const override { return dspark_enabled(); }
    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
                     int32_t* out, std::string&) override {
        if (!dspark_enabled()) return 0;
        uint64_t r = recurrent[slot];
        for (int i = 0; i < max_draft; ++i) {
            r = r * 131 + (i == 0 ? anchor_tok : out[i - 1]);
            out[i] = 1 + static_cast<int32_t>(r % 62);
        }
        return max_draft;
    }
    void rollback_slot(int s, int keep_len) override { position[s] = keep_len; }

    // Serve-side copy-proposal verify (INK_COPY_PROP=1): the host matcher in ink_serve.h proposes a
    // suffix repeat; the backend verifies it like dspark rows. Simulate with the same recurrent
    // argmax model: proposals accepted while they equal the predicted argmax, then emit the
    // next predicted token (same contract as ink_metal_backend.mm copy_spec_step_greedy).
    int copy_spec_step_greedy(int slot, int32_t anchor_tok, int anchor_pos,
                              const int32_t* proposals, int n_prop,
                              int max_emit, int32_t* out_emitted,
                              int* out_drafted, std::string&) override {
        if (!dspark_enabled() || n_prop < 1 || max_emit < 2) return 0;
        const int tm = std::min(1 + n_prop, max_emit);
        uint64_t r = recurrent[slot];
        int acc = 0;
        int32_t chain_tok = anchor_tok;
        for (int i = 0; i < tm; ++i) {
            r = r * 131 + chain_tok;
            const int32_t pred = 1 + static_cast<int32_t>(r % 62);
            if (i < tm - 1) {
                const int32_t prop = proposals[i];
                if (prop == pred) {           // accepted: this proposal equals the argmax
                    out_emitted[acc++] = pred;
                    chain_tok = prop;
                    continue;
                }
            }
            out_emitted[acc] = pred;          // first divergence (or past the chain): emit argmax
            chain_tok = pred;
            break;
        }
        // commit the recurrent/global state for emitted tokens so later draft math matches
        recurrent[slot] = r;
        position[slot] = anchor_pos + acc + 1;
        if (out_drafted) *out_drafted = tm - 1;
        return acc + 1;
    }

    bool forward_batch(const ink2::StepBatch& b, float* logits, ink2::TapCapture*, std::string&) override {
        // INK_TEST_SLOW_MIDPREFILL_MS: sleep only on CONTINUATION prefill chunks (contiguous
        // token runs within one slot starting at pos >= 64). Prefill is the only phase that
        // submits contiguous multi-position runs per slot; decode rows are one isolated
        // position per slot. This stretches in-flight prefills across serve-loop iterations —
        // the preemption test needs genuinely mid-prefill victims — without slowing decode or
        // the first chunk (so scheduling races do not decide whether preemption fires at all).
        if (const char* ms = std::getenv("INK_TEST_SLOW_MIDPREFILL_MS")) {
            bool midprefill = false;
            for (int i = 0; i + 1 < b.n_tokens && !midprefill; ++i) {
                if (b.slot_ids[i] == b.slot_ids[i + 1] && b.pos[i] + 1 == b.pos[i + 1] && b.pos[i] >= 64)
                    midprefill = true;
            }
            if (midprefill)
                std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(ms)));
        }
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            require(position[s] == p);
            global[s].resize(p + 1);
            global[s][p] = b.token_ids[i];
            recurrent[s] = recurrent[s] * 131 + b.token_ids[i];
            ++position[s];
            if (b.want_logits[i]) {
                std::fill(logits + row * 64, logits + (row + 1) * 64, -10.0f);
                logits[row * 64 + 1 + recurrent[s] % 62] = 10.0f;
                ++row;
            }
        }
        return true;
    }
    // INK_TEST_CAND=1: candidate rows, exercising the forward_batch_cand consumer paths
    // (SCORE rows, candidate sampling). Same recurrent model as forward_batch: one +10 row
    // peak at 1 + recurrent % 62 over a -10.0 floor, so the top-K ordering contract
    // (larger logit first, smaller id first on equal logits) is directly checkable.
    // Gated because GENERATE sampling silently switches to the cand path when it is
    // available, and the pre-existing suite pins the full-row host-sampling stream.
    bool supports_candidates() const noexcept override { return std::getenv("INK_TEST_CAND") != nullptr; }
    bool forward_batch_cand(const ink2::StepBatch& b, ink2::CandRows& out, std::string&) override {
        int row = 0;
        out.rows = b.count_logits();
        // The CandRows layout contract: row r lives at [r * kInkCandidates .. ) even when
        // k < kInkCandidates — only the first k entries are meaningful.
        constexpr int STRIDE = ink2::InkBackend::kInkCandidates;
        out.k = std::min(STRIDE, 64);   // vocab 64: full rows, ties everywhere
        out.val.assign((size_t)out.rows * STRIDE, -10.0f);
        out.idx.assign((size_t)out.rows * STRIDE, 0);
        out.finite.assign((size_t)out.rows, 1);
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            require(position[s] == p);
            global[s].resize(p + 1);
            global[s][p] = b.token_ids[i];
            recurrent[s] = recurrent[s] * 131 + b.token_ids[i];
            ++position[s];
            if (b.want_logits[i]) {
                // larger logit first (the +10 peak), then the -10.0 ties in ascending id —
                // the forward_batch_cand contract order, exactly what ink_top_k_ids emits.
                const int32_t peak = 1 + static_cast<int32_t>(recurrent[s] % 62);
                int wj = 0;
                out.idx[(size_t)row * STRIDE + wj] = peak;
                out.val[(size_t)row * STRIDE + wj] = 10.0f;
                ++wj;
                for (int32_t id = 0; id < out.k && wj < out.k; ++id) {
                    if (id == peak) continue;
                    out.idx[(size_t)row * STRIDE + wj] = id;
                    out.val[(size_t)row * STRIDE + wj] = -10.0f;
                    ++wj;
                }
                ++row;
            }
        }
        return true;
    }
};
}
int main() {
    ink2::InkModelFile model;
    model.m.c.vocab_unpadded = 64;
    model.m.c.eos_token_id = 63;
    model.m.c.eot_token_id = 63;
    model.m.dspark.present = std::getenv("INK_TEST_DSPARK") != nullptr;
    ink2::ServeConfig cfg;
    cfg.bopts.parallel = 2;
    cfg.bopts.chunk = 64;
    cfg.bopts.max_ctx = 32768;
    cfg.draft_mode = std::getenv("INK_TEST_DSPARK") ? "auto" : "off";
    if (const char* t = std::getenv("INK_TEST_TAIL_ROLE")) cfg.tail_role_token = std::atoll(t);   // --tail-role-token (upstream 0bd162f43)
    MockBackend backend;
    return ink2::run_serve_loop(cfg, model, backend);
}
