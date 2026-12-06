// Exercise the real serve scheduler with recurrent state and append-only global KV, without a GPU.
// FP_CONTRACT OFF: the zsloom injection accumulator must round every multiply and add
// separately so the python regression mirror reproduces the bit pattern exactly; the rest
// of the mock performs no contractible float arithmetic, so this is behavior-neutral there.
#pragma STDC FP_CONTRACT OFF
#include "ink_serve.h"
#include "ink_timeline.h"
#include "ink_zsloom.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

namespace {
void require(bool ok) { if (!ok) std::abort(); }

// INK_TEST_VSL=<comma ids>: the mock model embeds this vocab_shortlist in its manifest,
// emulating a shortlist-repacked backend. The serve loop still gates on the real
// INK_VOCAB_SHORTLIST=1, so the error combinations (gate off + embedded list, gate on +
// no list) are directly testable. Semantics mirror the metal backend's contract:
// logits rows are crop-width, the deterministic peak lands on the crop row of the
// recurrent hot token (row 0 when that token is off-list), and every draft/argmax id
// crossing the backend boundary is an ORIGINAL token id.
inline ink2::InkVsl mock_vsl() {
    ink2::InkVsl v;
    const char* e = std::getenv("INK_TEST_VSL");
    if (!e || !*e) return v;
    std::string s = e;
    size_t p = 0;
    while (p < s.size()) {
        char* ee = nullptr;
        long x = std::strtol(s.c_str() + p, &ee, 10);
        if (ee == s.c_str() + p) break;
        v.ids.push_back(static_cast<int32_t>(x));
        p = static_cast<size_t>(ee - s.c_str());
        if (p < s.size() && s[p] == ',') ++p;
    }
    if (v.ids.empty()) return v;
    int32_t mx = 0;
    for (int32_t id : v.ids) if (id > mx) mx = id;
    v.rev.assign((size_t)mx + 1, -1);
    for (size_t i = 0; i < v.ids.size(); ++i) v.rev[(size_t)v.ids[i]] = (int32_t)i;
    v.active = true;
    return v;
}

class MockBackend final : public ink2::InkBackend {
    const ink2::InkVsl vsl = mock_vsl();
    // logits row width this backend produces (crop width in vsl mode, full 64 otherwise)
    int width() const { return vsl.active ? vsl.n() : 64; }
    // the deterministic hot original token id for recurrent state r, in the output space
    // the real backend would produce: the crop row of (1 + r%62) when on-list, else crop
    // row 0 — then back to the original token id. Off-vsl this is exactly 1 + r % 62.
    int32_t predict(uint64_t r) const {
        const int32_t hot = 1 + static_cast<int32_t>(r % 62);
        if (!vsl.active) return hot;
        int32_t row = vsl.unmap(hot);
        if (row < 0) row = 0;
        return vsl.map(row);
    }
    // crop row of the +10 peak for recurrent state r (crop space)
    int32_t peak_row(uint64_t r) const {
        const int32_t hot = 1 + static_cast<int32_t>(r % 62);
        if (!vsl.active) return hot;
        int32_t row = vsl.unmap(hot);
        return row < 0 ? 0 : row;
    }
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
    // the mock emulates the metal backend's crop-space row contract whenever INK_TEST_VSL is set
    bool supports_vocab_shortlist() const noexcept override { return vsl.active; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override { reset_slot(s); return true; }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override {
        global[s].clear(); recurrent[s] = 0; position[s] = 0; prompt[s] = {}; shared[s] = {};
        rows_kv[s].clear(); rows_conv[s].clear();
        pkv_seen_prefill[s] = 0; pkv_replicated[s] = 0;
    }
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
    // INK_TEST_DSPARK_ERRATICS=<comma ordinals>: on these per-slot draft-call ordinals the second
    // draft token (out[1]) is offset by +1, so row 1 of the verify batch diverges from its input
    // chain — a partial accept at i=1 (draft 0 accepted, correction at i=1), which is exactly the
    // dsp_ctx repair / INK_SPEC_DEFER_REPAIR path. Corrupting out[1] rather than out[0] keeps the
    // accept/reject mix realistic (one accepted draft before the first divergence). The corrupted
    // token is never emitted (only the verify winner is), so the token stream stays the true
    // argmax chain — only its distribution across verify cycles changes, which is precisely what
    // the defer-repair A/B harness measures. Draft-call depth can fall below 2 near the max_new
    // tail; the out[1] write is then dead (never read by the caller) and that cycle simply has no
    // erratic effect.
    static std::vector<int> erratic_ordinals() {
        static const std::vector<int> v = [] {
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
                p = static_cast<size_t>(ee - s.c_str());
                if (p < s.size() && s[p] == ',') ++p;
            }
            return out;
        }();
        return v;
    }
    int draft_calls[2] = {};
    bool dspark_enabled() const { return std::getenv("INK_TEST_DSPARK") != nullptr; }
    bool dspark_ready() const override { return dspark_enabled(); }
    ink2::InkBackend::DraftFeedback dcut_fb[2];
    // ---- INK_TEST_DSPARK_SAMPLED=1: deterministic pseudo-random sampled drafting ----
    // Mirrors the metal backend's INK_DSPARK_SAMPLED contract so the serve-side full
    // Leviathan verify (q rows, accept u*q(d)<p(d), residual correction) is exercisable
    // on CPU. The chain is deterministic given the committed prefix (hash-driven inverse
    // CDF, no RNG state) so tests stay byte-reproducible per configuration; distribution
    // correctness of the Leviathan math itself is the Monte Carlo harness's job, this
    // mock only has to produce a NON-degenerate q (mass split between the hot token and
    // its neighbours) so real rejections and corrections fire. q rows live in the same
    // indexing space as the mock's logits rows (crop rows under INK_TEST_VSL).
    bool note_greedy[2] = {true, true};
    bool note_pen[2] = {};
    float note_temp[2] = {};
    std::vector<float> qrows[2];   // [nd * width] normalized q rows of the last sampled draft
    int qrows_nd[2] = {};
    static bool sampled_enabled() { return std::getenv("INK_TEST_DSPARK_SAMPLED") != nullptr; }
    bool dspark_sampled_capable() const noexcept override { return sampled_enabled(); }
    void dspark_note_sampling(int slot, bool greedy, bool penalties, float temperature) override {
        if (slot < 0 || slot >= 2) return;
        note_greedy[slot] = greedy;
        note_pen[slot] = penalties;
        note_temp[slot] = temperature;
    }
    const float* dspark_sampled_row(int slot, int i) const noexcept override {
        if (slot < 0 || slot >= 2 || i < 0 || i >= qrows_nd[slot]) return nullptr;
        if (qrows[slot].size() < (size_t)(i + 1) * (size_t)width()) return nullptr;
        return qrows[slot].data() + (size_t)i * (size_t)width();
    }
    static uint64_t hash64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
                     int32_t* out, std::string&) override {
        if (!dspark_enabled()) return 0;
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "mock_draft", max_draft, 0);
        ink2::tl::TlGuard tlg(tlf);
        uint64_t r = recurrent[slot];
        const bool sampled = sampled_enabled() && !note_greedy[slot] && !note_pen[slot];
        const int W = width();
        if (sampled) {
            qrows[slot].assign((size_t)max_draft * (size_t)W, 0.0f);
            qrows_nd[slot] = max_draft;
        } else {
            qrows_nd[slot] = 0;
        }
        for (int i = 0; i < max_draft; ++i) {
            r = r * 131 + (i == 0 ? anchor_tok : out[i - 1]);
            const int32_t hot_orig = predict(r);
            int32_t pick = hot_orig;
            if (sampled) {
                // q: 0.65 on the hot token, 0.25/0.08/0.02 spread over the next three crop
                // rows (wrapped), normalized exactly. Inverse-CDF with a hash of the chain
                // state — deterministic per (prefix, step), diverges from the argmax chain
                // often enough to fire real rejections in the verify walk.
                const int32_t hot_row = vsl.active ? vsl.unmap(hot_orig) : hot_orig;
                const int32_t base_row = hot_row < 0 ? 0 : hot_row;
                float* qr = qrows[slot].data() + (size_t)i * (size_t)W;
                double mass[4] = {0.65, 0.25, 0.08, 0.02};
                for (int k = 0; k < 4; ++k) qr[(base_row + k) % W] = (float)mass[k];
                const double u = (double)(hash64(r ^ ((uint64_t)i << 32)) >> 11) * (1.0 / 9007199254740992.0);
                double c = 0.0;
                int pick_row = base_row;
                for (int v = 0; v < W; ++v) {
                    c += qr[v];
                    if (u <= c) { pick_row = v; break; }
                }
                pick = vsl.active ? vsl.map(pick_row) : pick_row;
            }
            out[i] = pick;
            // Deterministic per-step margins for the D-cut harness: spread around the
            // sigmoid midpoint (mu=13) so chain content moves the chosen depth. Steps
            // hash the running recurrent state; values cover both tails of the fit.
            const double h = (double)((r >> 7) % 2000) / 100.0;   // [0, 20)
            dcut_fb[slot].margins[i] = (float)(h - 2.0);          // [-2, 18)
        }
        dcut_fb[slot].gpu_ms = 0.0;   // no GPU timing on the mock: serve falls back to wall ms
        const int ordinal = draft_calls[slot]++;
        const std::vector<int>& erratics = erratic_ordinals();
        if (max_draft >= 2 && std::find(erratics.begin(), erratics.end(), ordinal) != erratics.end())
            out[1] += 1;
        return max_draft;
    }
    void dspark_draft_feedback(int slot, ink2::InkBackend::DraftFeedback& fb) const override {
        fb = dcut_fb[slot];
    }
    // Position reset alone is not a faithful model of the real backend's overwrite semantics:
    // the real trunk keeps state per position, so rows fed-then-rolled-back become unobservable
    // once the correct tokens are re-fed at the same positions (idempotent overwrite — the
    // nanoattention pipeline analysis confirms no physical rewind exists or is needed there).
    // A pure running hash would instead remember the junk rows forever, so every downstream
    // winner would depend on draft accidents that the real model provably forgets. Replaying
    // the committed prefix here gives the mock exactly that forget-and-overwrite semantics:
    // recurrent state becomes a pure function of global[0..keep_len-1], and re-feeding correct
    // tokens at rolled-back positions reproduces bit-identical states. Without this, repeated
    // partial accepts (INK_TEST_DSPARK_ERRATICS) can never produce byte-identical streams under
    // INK_SPEC_DEFER_REPAIR on/off, because the two modes' chains shift by one token per partial
    // accept and the injected corruption lands at different absolute positions.
    void rollback_slot(int s, int keep_len) override {
        if (std::getenv("INK_TEST_TRACE"))
            fprintf(stderr, "[trace] rb slot=%d keep=%d\n", s, keep_len);
        position[s] = keep_len;
        uint64_t r = 0;
        for (int i = 0; i < keep_len; ++i) r = r * 131 + global[s][i];
        recurrent[s] = r;
    }

    // ---- INK_PREFILL_PASSES / INK_PREFILL_KV_MODE pass-KV emulation (yoco-prefill P1) ----
    // Emulates the metal runner's per-pass KV semantics: each slot keeps 3 parallel
    // per-position KV row streams (pass 0/1/2). Row content is a pure function of
    // (position, pass, token), so replicated rows equal pass-0 rows bit-for-bit exactly
    // like the real byte copy.
    //   - INK_PREFILL_PASSES unset/0: every row is written natively in all 3 passes;
    //     the emulation is fully inert (existing suite bit-compat).
    //   - INK_PREFILL_PASSES=1 + a PURE-PREFILL batch (every active slot contributes
    //     >1 tokens — the metal runner's pure_prefill_step rule): rows write ONLY
    //     pass 0; pass-1/2 rows stay zero. INK_PREFILL_PASSES=2: rows write passes 0/1.
    //   - INK_PREFILL_KV_MODE=memcpy: at the first decode-ish batch (slot contributes
    //     exactly 1 token) after prefill, prompt-region rows and conv state of the
    //     last executed prefill pass are copied into the skipped pass slots, matching
    //     emit_prefill_kv_replicate. Rows beyond the boundary are decode territory.
    //   - behavioral coupling: non-reduced rows (the ones whose forward reads pass-1/2
    //     KV over the prompt range in the real model) mix a checksum of the committed
    //     pass-1/2 rows into the recurrent chain, so memcpy vs zero produce different
    //     token streams while each mode is deterministic given the same batch schedule.
    //   - INK_TEST_PKV_DUMP=<path>: after every forward batch the pass rows are written
    //     as text lines "slot pass pos hexhash" (zeros omitted) plus "conv" rows, giving
    //     tests a position-exact observable of the replication state.
    // Scoping note: the mock has no tree-verify concept, so multi-row verify batches are
    // treated as prefill here — do not combine this emulation with dspark erratic tests.
    static int pkv_cfg() {
        static const int v = [] {
            const char* e = std::getenv("INK_PREFILL_PASSES");
            int x = e ? std::atoi(e) : 0;
            return (x >= 1 && x < 3) ? x : 0;
        }();
        return v;
    }
    static bool pkv_memcpy() {
        static const bool v = [] {
            const char* e = std::getenv("INK_PREFILL_KV_MODE");
            return e && !std::strcmp(e, "memcpy");
        }();
        return v;
    }
    static const char* pkv_dump_path() {
        static const char* v = [] { return std::getenv("INK_TEST_PKV_DUMP"); }();
        return v;
    }
    static uint64_t row_hash(int pos, int pass, int32_t tok) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)(uint32_t)tok + 0x100000001B3ull);
        h = h * 1099511628211ull + (uint64_t)(uint32_t)pos;
        h = h * 1099511628211ull + (uint64_t)(uint32_t)(pass + 1);
        return h ? h : 1;
    }
    static uint64_t conv_hash(int pos, int pass, int32_t tok) {
        return row_hash(pos, pass, tok) ^ 0xC0A5C0A5D15EA5E5ull;
    }
    std::vector<std::array<uint64_t, 3>> rows_kv[2], rows_conv[2];
    int pkv_seen_prefill[2] = {}, pkv_replicated[2] = {};

    // ---- INK_ZSLOOM loom-zeroshot probe emulation (plumbing only; there is no real
    // attention math in the mock). Mirrors the metal runner's contract:
    //   * registry[slot][pass][ll][head][128] holds the entity written at this token's
    //     own pass-ll visit (write before inject; injection reads nearest upstream ll-1).
    //   * layer ll=0 of every pass injects nothing (no same-pass upstream entity yet).
    //   * identity forces alpha=1; scalar/rmsnorm honor the env alpha; alpha==0 in the
    //     scaling modes emits NO fold at all (bitwise baseline; anti-vacuity).
    //   * INK_TEST_ZSLOOM=1 swaps the hash-derived attention analog for positional
    //     constants (ink_zsloom.h::test_entity_val) so the python mirror can reproduce
    //     the exact injected magnitudes; registry indexing stays load-bearing because
    //     reads still go through the registry arrays.
    // The fold coupling injection into the recurrent stream is a plumbing-only device:
    // acc mixes every injected element as a double, and the two 32-bit halves of its
    // bit pattern fold into recurrent once per ingested token. All arithmetic is
    // IEEE double in a fixed order, mirrored bit-for-bit in test_shared_prefix.py.
    const ink2::zsl::Cfg zsl_cfg = ink2::zsl::parse_env();
    const bool zsl_test = std::getenv("INK_TEST_ZSLOOM") != nullptr;
    using ZslReg = std::array<double, ink2::zsl::kPasses * ink2::zsl::kCoreLen * ink2::zsl::kHeads * ink2::zsl::kHeadDim>;
    ZslReg zsl_reg[2] = {};
    static size_t zsl_off(int pass, int ll, int h, int d) {
        return (((size_t)pass * ink2::zsl::kCoreLen + ll) * ink2::zsl::kHeads + h) * ink2::zsl::kHeadDim + d;
    }
    // One token's vertical chain: write every (pass, ll, head) entity, then inject the
    // nearest-upstream entity scaled per mode; returns the accumulated injection mix.
    double zsl_advance(int s, uint64_t r, int pos) {
        if (!zsl_cfg.active()) return 0.0;
        const bool inj = zsl_cfg.injects();
        double acc = 0.0;
        const double alpha = (double)zsl_cfg.eff_alpha();
        for (int pass = 0; pass < ink2::zsl::kPasses; ++pass) {
            for (int ll = 0; ll < ink2::zsl::kCoreLen; ++ll) {
                for (int h = 0; h < ink2::zsl::kHeads; ++h) {
                    double e[ink2::zsl::kHeadDim];
                    for (int d = 0; d < ink2::zsl::kHeadDim; ++d) {
                        e[d] = zsl_test ? ink2::zsl::test_entity_val(pass, ll, h, d)
                                        : ink2::zsl::analog_entity_val(r, pass, ll, h, d);
                        zsl_reg[s][zsl_off(pass, ll, h, d)] = e[d];
                    }
                    if (!inj || ll == 0) continue;
                    const int sh = ink2::zsl::pick_head(zsl_cfg.pick, pos, pass, ll, h);
                    const double* src = &zsl_reg[s][zsl_off(pass, ll - 1, sh, 0)];
                    double fac = alpha;
                    if (zsl_cfg.mode == ink2::zsl::kRmsNorm) {
                        double ss = 0.0;
                        for (int d = 0; d < ink2::zsl::kHeadDim; ++d) ss += src[d] * src[d];
                        fac = alpha / std::sqrt(ss / 128.0 + 1e-6);
                    }
                    for (int d = 0; d < ink2::zsl::kHeadDim; ++d) acc += src[d] * fac;
                }
            }
        }
        return acc;
    }
    // Full per-token recurrent update: base chain step plus, when the probe injects, the
    // injection-mix fold (bit pattern halves of the double accumulator). Used by BOTH the
    // live ingest path and the rollback recompute so truncated replays are bit-identical
    // to a fresh ingest of the same stream.
    uint64_t zsl_update_recurrent(int s, uint64_t r, int32_t tok, int pos) {
        r = r * 131 + (uint64_t)(uint32_t)tok;
        if (zsl_cfg.active() && zsl_cfg.injects()) {
            const double acc = zsl_advance(s, r, pos);
            uint64_t u;
            std::memcpy(&u, &acc, 8);
            r = r * 131 + (u >> 32) + (uint32_t)u;
        }
        return r;
    }

    // One token ingest shared by forward_batch/cand/amax: the rollback-recompute,
    // append/overwrite and recurrent update exactly as before, plus the pass-KV
    // bookkeeping when the emulation is active.
    void ingest_row(int s, int p, int32_t tok, bool reduced) {
        require(p <= position[s]);
        if (p < position[s]) {
            position[s] = p;
            uint64_t r = 0;
            for (int gi = 0; gi < p; ++gi) r = zsl_update_recurrent(s, r, global[s][gi], gi);
            recurrent[s] = r;
        }
        global[s].resize(p + 1);
        global[s][p] = tok;
        recurrent[s] = zsl_update_recurrent(s, recurrent[s], tok, p);
        ++position[s];
        if (!pkv_cfg()) return;
        if ((int)rows_kv[s].size() < p + 1) rows_kv[s].resize(p + 1);
        if ((int)rows_conv[s].size() < p + 1) rows_conv[s].resize(p + 1);
        const int nwr = reduced ? pkv_cfg() : 3;
        for (int pass = 0; pass < nwr; ++pass) {
            rows_kv[s][p][pass] = row_hash(p, pass, tok);
            rows_conv[s][p][pass] = conv_hash(p, pass, tok);
        }
        if (!reduced) {
            // Non-reduced forward: reads pass-1/2 KV over the committed range.
            // Positions < p are fully committed (contiguous prefill order), so their
            // row content is frozen — this checksum is stable regardless of when the
            // replication fired.
            uint64_t m = 0;
            for (int gi = 0; gi < p && gi < (int)rows_kv[s].size(); ++gi) {
                m = m * 131 + rows_kv[s][gi][1];
                m = m * 131 + rows_kv[s][gi][2];
            }
            recurrent[s] = recurrent[s] * 131 + m;
        }
    }

    // Pre-batch phase: the memcpy replication fires at the head of the first decode-ish
    // batch a prefilled slot contributes to — BEFORE the batch's rows are ingested, exactly
    // like the metal runner prepending the copy dispatches to that step's stream.
    void pkv_before_batch(int n_tokens, const int32_t* slot_ids) {
        if (!pkv_cfg()) return;
        int cnt[2] = {};
        for (int i = 0; i < n_tokens; ++i) if (slot_ids[i] >= 0 && slot_ids[i] < 2) cnt[slot_ids[i]]++;
        for (int s = 0; s < 2; ++s) {
            if (cnt[s] == 1 && pkv_seen_prefill[s] && !pkv_replicated[s]) {
                if (pkv_memcpy()) {
                    const int src = pkv_cfg() - 1;
                    const int prompt_rows = position[s];
                    for (int p = 0; p < prompt_rows && p < (int)rows_kv[s].size(); ++p) {
                        for (int pass = src + 1; pass < 3; ++pass) {
                            rows_kv[s][p][pass] = rows_kv[s][p][src];
                            rows_conv[s][p][pass] = rows_conv[s][p][src];
                        }
                    }
                }
                pkv_replicated[s] = 1;
            }
        }
    }

    // Post-batch phase: mark prefill seen (multi-token contributions) and refresh the dump.
    void pkv_after_batch(int n_tokens, const int32_t* slot_ids, bool reduced) {
        if (!pkv_cfg()) return;
        int cnt[2] = {};
        for (int i = 0; i < n_tokens; ++i) if (slot_ids[i] >= 0 && slot_ids[i] < 2) cnt[slot_ids[i]]++;
        for (int s = 0; s < 2; ++s) {
            // Only rows of a reduced pure-prefill batch need later replication; mixed
            // multi-token rows run all passes, exactly like the metal step rule.
            if (cnt[s] > 1 && reduced) pkv_seen_prefill[s] = 1;
        }
        if (const char* dp = pkv_dump_path()) {
            if (dp[0]) {
                std::ofstream out(dp, std::ios::trunc);
                for (int s = 0; s < 2; ++s) {
                    char buf[128];
                    for (size_t p = 0; p < rows_kv[s].size(); ++p) {
                        for (int pass = 0; pass < 3; ++pass) {
                            if (rows_kv[s][p][pass]) {
                                std::snprintf(buf, sizeof buf, "kv %d %d %zu %016llx\n", s, pass, p,
                                              (unsigned long long)rows_kv[s][p][pass]);
                                out << buf;
                            }
                            if (rows_conv[s][p][pass]) {
                                std::snprintf(buf, sizeof buf, "conv %d %d %zu %016llx\n", s, pass, p,
                                              (unsigned long long)rows_conv[s][p][pass]);
                                out << buf;
                            }
                        }
                    }
                    std::snprintf(buf, sizeof buf, "slot %d replicated %d seen %d\n", s,
                                  pkv_replicated[s], pkv_seen_prefill[s]);
                    out << buf;
                }
            }
        }
    }

    bool pkv_reduced_batch(const ink2::StepBatch& b) const {
        if (!pkv_cfg()) return false;
        int cnt[2] = {};
        for (int i = 0; i < b.n_tokens; ++i) if (b.slot_ids[i] >= 0 && b.slot_ids[i] < 2) cnt[b.slot_ids[i]]++;
        for (int s = 0; s < 2; ++s) if (cnt[s] > 0 && cnt[s] <= 1) return false;
        return true;
    }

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
            const int32_t pred = predict(r);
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
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "mock_fwd", b.n_tokens, 0);
        ink2::tl::TlGuard tlg(tlf);
        if (std::getenv("INK_TEST_TRACE"))
            fprintf(stderr, "[trace] fwd m=%d lg=%d taps=%d\n", b.n_tokens, b.count_logits(), (int)b.capture_taps);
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
        pkv_before_batch(b.n_tokens, b.slot_ids.data());
        const bool reduced = pkv_reduced_batch(b);
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            // Speculative overwrite semantics: verify/probe rows may write positions ahead of
            // the confirmed stream, and a later pass re-writes the SAME positions with the real
            // tokens (ring overwrite in the Metal/CPU backends — no error there). Model it as a
            // truncation back to the re-written position: anything the rejected rows wrote is
            // dropped exactly like rollback_slot would drop it. p > position stays an error
            // (a gap in the stream is a real serve bug).
            ingest_row(s, p, b.token_ids[i], reduced);
            if (b.want_logits[i]) {
                const int W = width();
                std::fill(logits + row * W, logits + (row + 1) * W, -10.0f);
                logits[row * W + peak_row(recurrent[s])] = 10.0f;
                ++row;
            }
        }
        pkv_after_batch(b.n_tokens, b.slot_ids.data(), reduced);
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
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "mock_fwd", b.n_tokens, 0);
        ink2::tl::TlGuard tlg(tlf);
        int row = 0;
        out.rows = b.count_logits();
        // The CandRows layout contract: row r lives at [r * kInkCandidates .. ) even when
        // k < kInkCandidates — only the first k entries are meaningful.
        constexpr int STRIDE = ink2::InkBackend::kInkCandidates;
        const int W = width();
        out.k = std::min(STRIDE, W);   // vocab 64 (or the crop width in vsl mode): full rows, ties everywhere
        out.val.assign((size_t)out.rows * STRIDE, -10.0f);
        out.idx.assign((size_t)out.rows * STRIDE, 0);
        out.finite.assign((size_t)out.rows, 1);
        pkv_before_batch(b.n_tokens, b.slot_ids.data());
        const bool reduced = pkv_reduced_batch(b);
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            ingest_row(s, p, b.token_ids[i], reduced);
            if (b.want_logits[i]) {
                // larger logit first (the +10 peak), then the -10.0 ties in ascending id —
                // the forward_batch_cand contract order, exactly what ink_top_k_ids emits.
                // vsl mode: rows are the crop space computed internally, but every id crossing
                // the backend boundary is the ORIGINAL token id (the metal backend's contract) —
                // the peak is the original id of its crop row, the ties are the crop rows in
                // ascending order mapped back to original ids.
                const int32_t peak_row_v = peak_row(recurrent[s]);
                const int32_t peak = vsl.active ? vsl.map(peak_row_v) : peak_row_v;
                int wj = 0;
                out.idx[(size_t)row * STRIDE + wj] = peak;
                out.val[(size_t)row * STRIDE + wj] = 10.0f;
                ++wj;
                for (int32_t id = 0; id < out.k && wj < out.k; ++id) {
                    const int32_t oid = vsl.active ? vsl.map(id) : id;
                    if (oid == peak) continue;
                    out.idx[(size_t)row * STRIDE + wj] = oid;
                    out.val[(size_t)row * STRIDE + wj] = -10.0f;
                    ++wj;
                }
                ++row;
            }
        }
        pkv_after_batch(b.n_tokens, b.slot_ids.data(), reduced);
        return true;
    }
    // INK_TEST_AMAX=1: fused greedy-argmax rows, exercising the forward_batch_argmax consumer
    // path — the production default for greedy spec verify, and the path whose Metal backend
    // implementation previously bypassed verify-ring recording entirely. Same recurrent model:
    // out_ids[r] is the argmax (= the unique +10 peak) of logits row r in ORIGINAL token ids,
    // exactly the metal contract. Gated like the cand path for the same reason.
    bool supports_greedy_argmax() const noexcept override { return std::getenv("INK_TEST_AMAX") != nullptr; }
    bool forward_batch_argmax(const ink2::StepBatch& b, std::vector<int32_t>& out_ids, std::string&) override {
        ink2::tl::TlFrame tlf;
        if (ink2::tl::on()) ink2::tl::open(tlf, "mock_fwd", b.n_tokens, 0);
        ink2::tl::TlGuard tlg(tlf);
        if (std::getenv("INK_TEST_TRACE"))
            fprintf(stderr, "[trace] amax m=%d lg=%d taps=%d\n", b.n_tokens, b.count_logits(), (int)b.capture_taps);
        out_ids.assign((size_t)b.count_logits(), 0);
        pkv_before_batch(b.n_tokens, b.slot_ids.data());
        const bool reduced = pkv_reduced_batch(b);
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            ingest_row(s, p, b.token_ids[i], reduced);
            if (b.want_logits[i]) {
                out_ids[(size_t)row] = predict(recurrent[s]);
                ++row;
            }
        }
        pkv_after_batch(b.n_tokens, b.slot_ids.data(), reduced);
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
    // INK_TEST_VSL=<comma ids>: embed a vocab_shortlist in the mock manifest (the serve loop
    // resolves it against INK_VOCAB_SHORTLIST exactly as the real engine does).
    model.m.vocab_shortlist = mock_vsl().ids;
    ink2::ServeConfig cfg;
    cfg.bopts.parallel = 2;
    cfg.bopts.chunk = 64;
    cfg.bopts.max_ctx = 32768;
    cfg.draft_mode = std::getenv("INK_TEST_DSPARK") ? "auto" : "off";
    if (const char* t = std::getenv("INK_TEST_TAIL_ROLE")) cfg.tail_role_token = std::atoll(t);   // --tail-role-token (upstream 0bd162f43)
    MockBackend backend;
    return ink2::run_serve_loop(cfg, model, backend);
}
