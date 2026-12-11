// engine/src/inkling2/ink_serve.h - Continuous-Batching (1..64 slots) `--serve` Protocol Engine for strata-inkling
// Speaks Strata's native line protocol (INFO / READY / GEN / BGEN / BCO / STOP / BSTOP / BYIELD / QUIT -> PP / T / DONE / BADM / BT / BDONE / BCOK / IMG / ERR)
// PLUS extended protocol commands (HELLO / GENERATE <req_id> / CANCEL <req_id> / STATS) on the same non-blocking stdin loop.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <strings.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ink_backend.h"
#include "ink_batch.h"
#include "ink_manifest.h"
#include "ink_vision.h"
#include "ink_vsl.h"

namespace ink2 {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Boolean env flags: presence alone is NOT enablement. A/B harnesses pass "=0" to
// disable a feature explicitly, and getenv()!=nullptr treated that as ON — the
// 2026-12-05 packrepair-merged-ab leg compared ON vs ON because of exactly this
// (both stderr witnesses present, speedup 1.0006, vacuous comparison). Value
// semantics: unset / "" / "0" / "false" / "no" / "off" => false, anything else true.
inline bool ink_env_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return false;
    return true;
}

// Same value semantics as ink_env_on but with the default flipped: unset means ON,
// explicit "0"/"false"/"no"/"off" is the escape hatch. Use only after the feature
// has byte-exactness evidence (see INK_VERIFY_MERGE_PREFILL below).
inline bool ink_env_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return true;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return false;
    return true;
}

// nanoattention dflash2.zig default_verify_ratios: per-depth verify cost as a fraction of the
// deepest window (Zeno-verified anchor, ported with DCutState below).
inline constexpr double kDCutVerifyRatios[8] = {0.598, 0.710, 0.780, 0.838, 0.887, 0.941, 0.974, 1.000};

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// Long protocol lines that do not fit proto()'s 1024-byte buffer (the SCORE SK rows
// carry up to 128 x 8 bytes of base64 payload). Same framing: one line, flush.
inline void proto_line(const std::string& s) {
    fputs(s.c_str(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// RFC 4648 base64 of a little-endian byte blob. Used for the SCORE row payload:
// 2048 positions x 64 pairs as text floats would be 10+ MB per request; as two
// base64 blobs per row it is ~0.7 KB per position (10x density, exact bits).
inline std::string b64_encode(const void* data, size_t len) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t* p = static_cast<const uint8_t*>(data);
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(p[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(p[i + 1]) << 8;
        if (i + 2 < len) v |= p[i + 2];
        out += T[(v >> 18) & 63];
        out += T[(v >> 12) & 63];
        out += (i + 1 < len) ? T[(v >> 6) & 63] : '=';
        out += (i + 2 < len) ? T[v & 63] : '=';
    }
    return out;
}
struct SampleOpts {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 64;
    float min_p = 0.0f;
    float rep = 1.0f;
    float freq = 0.0f;
    float pres = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;
    int hold_budget = 0;       // hold=N:ID reasoning budget
    int32_t hold_token_id = -1;
    int pen_from = 0;

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool penalties() const noexcept { return rep != 1.0f || freq != 0.0f || pres != 0.0f; }
};

// The K best token ids of lg[0..V-1], best first: larger logit first, the smaller id first on equal logits.  Exactly what
// std::partial_sort over an iota with that order leaves in idx[0..K-1], but one pass over the row (about 0.1 ms for V = 200058
// instead of a few ms), because every sampled token of every slot pays it on the host (#6779: 16..64 slots, temperature > 0).
inline void ink_top_k_ids(const float* lg, int V, int K, std::vector<int>& idx) {
    K = std::max(0, std::min(K, V));
    idx.assign((size_t)K, 0);
    if (K == 0) return;
    std::vector<float> val((size_t)K);
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float v = lg[i];
        if (n == K && !(v > val[K - 1])) continue;   // a later id with an equal logit sorts after the kept ones
        int j = (n < K) ? n++ : K - 1;
        while (j > 0 && v > val[j - 1]) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; --j; }
        val[j] = v;
        idx[j] = i;
    }
}

// The temperature-scaled, truncated distribution over the K best candidates — one computation, two consumers
// (the draw in ink_sample_top and the GRPO rollout logprob of the emitted token).  p[i] is normalized over all K
// entries first, `keep` is the top-p/min-p truncation boundary and z the mass of the kept prefix, so the token
// probabilities the sampler actually draws from are p[i] / z for i < keep.  Arithmetic mirrors the original
// ink_sample_top statement-for-statement so existing streams are bit-identical.
inline int ink_top_dist(const float* tv, int K, float temperature, float min_p, float top_p,
                        std::vector<double>& p, double& z) {
    p.resize((size_t)K);
    const double mx = tv[0];
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[(size_t)i] = std::exp((tv[i] - mx) / static_cast<double>(temperature));
        sum += p[(size_t)i];
    }
    for (double& x : p) x /= sum;
    int keep = K;
    if (min_p > 0.0f) {
        const double thr = static_cast<double>(min_p) * p[0];
        keep = 1;
        while (keep < K && p[(size_t)keep] >= thr) ++keep;
    }
    if (top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[(size_t)k2++];
            if (c >= static_cast<double>(top_p)) break;
        }
        keep = std::max(1, k2);
    }
    z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[(size_t)i];
    return keep;
}

// The sampling step once the K best candidates are known: tv[i] is the logit of token ti[i], best first (larger logit first, the
// smaller id first on equal logits), K = min(top_k, vocab, 128).  Shared by sample_logits (candidates found on the host) and the
// candidate rows a backend returns (forward_batch_cand), so both give the same token for the same seed.
// lp_out (optional): logprob of the emitted token under exactly this truncated distribution — no extra scan.
inline int32_t ink_sample_top(const float* tv, const int* ti, int K, const SampleOpts& s, std::mt19937_64& rng,
                              double* lp_out = nullptr) {
    std::vector<double> p;
    double z = 0.0;
    const int keep = ink_top_dist(tv, K, s.temperature, s.min_p, s.top_p, p, z);
    std::uniform_real_distribution<double> u(0.0, z);
    const double r = u(rng);
    double c = 0.0;
    for (int i = 0; i < keep; ++i) {
        c += p[(size_t)i];
        if (r <= c) {
            if (lp_out) *lp_out = std::log(p[(size_t)i] / z);
            return ti[i];
        }
    }
    if (lp_out) *lp_out = std::log(p[(size_t)(keep - 1)] / z);
    return ti[keep - 1];
}

// Sampling from a candidate row (ink2::CandRows, `cand` = the row's kInkCandidates entries).  Only for a slot without penalties:
// a penalty changes logits anywhere in the row before the best are picked, so such a slot needs its full row.
// lp_out (optional): logprob of the emitted token under the same truncated top-k distribution the sampler uses.
// Greedy emits the argmax; its lp is the normalized logprob of that top1 at temperature 1 (per-request top_p/min_p
// truncation applied) — informational for replay/consistency checks, no extra scan on the candidate row.
inline int32_t sample_candidates(const float* cv, const int32_t* ci, int V, const SampleOpts& s, std::mt19937_64& rng,
                                 double* lp_out = nullptr) {
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    if (s.greedy()) {
        if (lp_out) {
            std::vector<double> p;
            double z = 0.0;
            ink_top_dist(cv, K, 1.0f, s.min_p, s.top_p, p, z);
            *lp_out = std::log(p[0] / z);
        }
        return ci[0];
    }
    return ink_sample_top(cv, ci, K, s, rng, lp_out);
}

inline int32_t sample_logits(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng,
                             double* lp_out = nullptr,
                             const InkVsl* vsl = nullptr) {
    // vocab-shortlist mode (ink_vsl.h): lg rows live in the cropped space, history entries are original
    // token ids. vsl->rev[orig] -> crop row (-1 = off-list = skip the penalty); a sampled crop index
    // converts to its original token id via vsl->ids before returning. nullptr = the default full-vocab
    // path, statement-for-statement unchanged.
    const bool use_vsl = vsl && vsl->active;
    auto penalty_row = [&](int32_t tok) -> int32_t {
        return use_vsl ? vsl->unmap(tok) : tok;
    };
    if (s.penalties() && s.last_n > 0) {
        size_t start = static_cast<size_t>(std::max(0, s.pen_from));
        if (hist.size() > start) {
            size_t from = (hist.size() - start > static_cast<size_t>(s.last_n)) ? (hist.size() - static_cast<size_t>(s.last_n)) : start;
            std::unordered_map<int32_t, int> cnt;
            for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
            for (const auto& kv : cnt) {
                const int32_t row = penalty_row(kv.first);
                if (row < 0 || row >= V) continue;
                float& x = lg[row];
                if (s.rep != 1.0f) x = (x > 0.0f) ? (x / s.rep) : (x * s.rep);
                x -= static_cast<float>(kv.second) * s.freq + (s.pres != 0.0f ? s.pres : 0.0f);
            }
        }
    }
    auto to_orig = [&](int32_t crop) -> int32_t {
        return use_vsl ? vsl->map(crop) : crop;
    };
    if (s.greedy()) {
        int32_t best = 0;
        float mx = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > mx) { mx = lg[i]; best = i; }
        }
        if (lp_out) {
            // Same truncated top-k distribution as the sampled paths, temperature 1; `best` is its idx[0]
            // (argmax scans the full row but the mass is computed only over the kept candidates).
            const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
            std::vector<int> idx;
            ink_top_k_ids(lg, V, K, idx);
            std::vector<float> tv((size_t)K);
            for (int i = 0; i < K; ++i) tv[(size_t)i] = lg[idx[(size_t)i]];
            std::vector<double> p;
            double z = 0.0;
            ink_top_dist(tv.data(), K, 1.0f, s.min_p, s.top_p, p, z);
            *lp_out = std::log(p[0] / z);
        }
        return to_orig(best);
    }
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    std::vector<int> idx;
    ink_top_k_ids(lg, V, K, idx);
    std::vector<float> tv((size_t)K);
    for (int i = 0; i < K; ++i) tv[(size_t)i] = lg[idx[(size_t)i]];
    return to_orig(ink_sample_top(tv.data(), idx.data(), K, s, rng, lp_out));
}

inline bool finite_logits(const float* lg, int V) noexcept {
    for (int i = 0; i < V; i += 67) if (!std::isfinite(lg[i])) return false;
    return true;
}

// Exact lossless speculative verification sampler for DSpark (Leviathan et al., 2023):
// Given target logits `lg[0..V-1]` and a draft token `draft_tok`:
//   - If greedy: picks argmax and accepts iff argmax == draft_tok.
//   - If non-greedy (temperature > 0 / top_k / min_p / top_p / penalties):
//     Two q regimes, unified:
//       (a) q_row == nullptr — legacy one-hot q (argmax/copy-proposal chains): accepts with
//           probability p(draft_tok), else samples from the exact residual p(x) over
//           x != draft_tok. This IS the Leviathan rule for a deterministic proposal:
//           min(1, p(d)/q(d)) with q(d)=1 reduces to p(d), and max(0, p - q) normalized
//           is p with d deleted. Bit-for-bit the pre-INK_SPEC_SAMPLED implementation.
//       (b) q_row != nullptr — full Leviathan rejection sampling for a SAMPLED draft
//           (nongreedy-spec-decoding-spec.md). q_row[x] is the dense normalized drafter
//           probability of crop-row x, exactly the distribution the chain token was
//           sampled from. Accept iff u * q(d) < p(d) (u ~ U(0,1) — including the q(d)=0
//           contradiction corner, where any positive u cannot satisfy u*0 >= p(d) < 1 and
//           the token is accepted iff p(d) > 0). On rejection, sample the correction from
//           the residual r(x) ∝ max(0, p_eff(x) - q(x)) over the effective target support
//           (p_eff is zero outside its top_k/min_p/top_p truncation, so only q values
//           inside the support are ever needed — the full dense row is present anyway).
//           The residual's q is the untruncated dense q by construction; p is the
//           truncated+renormalized effective distribution, exactly the asymmetry the
//           math requires. Fallback when the residual mass underflows to <= 0 (possible
//           only when p_eff is essentially one-hot at d while rejection still fired —
//           measure-zero fp corner): sample plain p_eff over the kept support. This
//           corner's mass is bounded by the fp error of p/q (~1e-7 relative), far below
//           any measurable deviation and identical in kind to every production engine's
//           fp32 residual.
// Marginal (and joint, under inverse-CDF coupling) distribution of emitted tokens is
// mathematically identical to sample_logits() in both regimes.
inline int32_t verify_draft_logits(
    float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist,
    std::mt19937_64& rng, int32_t draft_tok, bool& accepted,
    const InkVsl* vsl = nullptr,
    const float* q_row = nullptr) {
    // vocab-shortlist mode: rows live in the cropped space, draft_tok arrives as an original token id
    // (the backend-facing drafter contract). Reverse-mapped to its crop row once; an off-list draft
    // token keeps draft_pos -1, so its acceptance probability is exactly 0 and it is always rejected
    // (the correct semantics: the cropped target distribution can never emit it).
    const bool use_vsl = vsl && vsl->active;
    accepted = false;
    if (s.greedy()) {
        // greedy compares in original-id space: sample_logits already converted its pick
        const int32_t tok = sample_logits(lg, V, s, hist, rng, nullptr, vsl);
        accepted = (tok == draft_tok);
        return tok;
    }
    if (use_vsl) draft_tok = vsl->unmap(draft_tok);
    auto to_orig = [&](int32_t crop) -> int32_t {
        return use_vsl ? vsl->map(crop) : crop;
    };
    if (s.penalties() && s.last_n > 0) {
        size_t start = static_cast<size_t>(std::max(0, s.pen_from));
        if (hist.size() > start) {
            size_t from = (hist.size() - start > static_cast<size_t>(s.last_n)) ? (hist.size() - static_cast<size_t>(s.last_n)) : start;
            std::unordered_map<int32_t, int> cnt;
            for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
            for (const auto& kv : cnt) {
                const int32_t row = use_vsl ? vsl->unmap(kv.first) : kv.first;
                if (row < 0 || row >= V) continue;
                float& x = lg[row];
                if (s.rep != 1.0f) x = (x > 0.0f) ? (x / s.rep) : (x * s.rep);
                x -= static_cast<float>(kv.second) * s.freq + (s.pres != 0.0f ? s.pres : 0.0f);
            }
        }
    }
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    std::vector<int> idx;
    ink_top_k_ids(lg, V, K, idx);
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / static_cast<double>(s.temperature));
        sum += p[i];
    }
    for (double& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.0f) {
        const double thr = static_cast<double>(s.min_p) * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= static_cast<double>(s.top_p)) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    int draft_pos = -1;
    for (int i = 0; i < keep; ++i) {
        z += p[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    if (z <= 0.0) return to_orig(idx[0]);
    const double p_draft = (draft_pos >= 0) ? (p[draft_pos] / z) : 0.0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    if (q_row != nullptr) {
        // Full Leviathan. q(d) is read in crop space (draft_tok was unmapped above);
        // an off-list draft token or an out-of-truncation one has p_draft == 0 exactly
        // as the one-hot path computes it.
        const double q_draft = (draft_pos >= 0 && idx[draft_pos] >= 0 && idx[draft_pos] < V)
            ? static_cast<double>(q_row[idx[draft_pos]]) : 0.0;
        bool acc = false;
        if (p_draft > 0.0) {
            const double u = u01(rng);
            acc = (u * q_draft < p_draft);
        }
        if (acc) {
            accepted = true;
            return to_orig(draft_tok);
        }
        // Rejected: sample from r(x) ∝ max(0, p_eff(x) - q(x)) over the kept support.
        double zr = 0.0;
        for (int i = 0; i < keep; ++i) {
            const double qv = (idx[i] >= 0 && idx[i] < V) ? static_cast<double>(q_row[idx[i]]) : 0.0;
            const double rv = p[i] / z - qv;
            if (rv > 0.0) zr += rv;
        }
        if (zr <= 0.0) {
            // fp-underflow corner (see the header comment): plain p_eff over the support.
            const double rr = u01(rng) * z;
            double c = 0.0;
            int last_valid = idx[0];
            for (int i = 0; i < keep; ++i) {
                last_valid = idx[i];
                c += p[i];
                if (rr <= c) return to_orig(idx[i]);
            }
            return to_orig(last_valid);
        }
        const double rr = u01(rng) * zr;
        double c = 0.0;
        int last_pos = -1;
        for (int i = 0; i < keep; ++i) {
            const double qv = (idx[i] >= 0 && idx[i] < V) ? static_cast<double>(q_row[idx[i]]) : 0.0;
            const double rv = p[i] / z - qv;
            if (rv <= 0.0) continue;
            last_pos = i;
            c += rv;
            if (rr <= c) return to_orig(idx[i]);
        }
        return to_orig(idx[last_pos >= 0 ? last_pos : 0]);
    }

    if (draft_pos >= 0 && (keep == 1 || u01(rng) < p_draft)) {
        accepted = true;
        return to_orig(draft_tok);
    }
    // Rejected: sample from residual p(x) over i != draft_pos
    const double z_rem = z - (draft_pos >= 0 ? p[draft_pos] : 0.0);
    if (z_rem <= 0.0) {
        accepted = (draft_pos >= 0);
        return to_orig((draft_pos >= 0) ? draft_tok : idx[0]);
    }
    const double r = u01(rng) * z_rem;
    double c = 0.0;
    int last_valid = idx[0];
    for (int i = 0; i < keep; ++i) {
        if (i == draft_pos) continue;
        last_valid = idx[i];
        c += p[i];
        if (r <= c) return to_orig(idx[i]);
    }
    return to_orig(last_valid);
}

// Anti-loop repetition detector: detects pathological n-gram stalling while avoiding false positives on structured YAML/JSON (#6620)
inline bool detect_repetition_loop(const std::vector<int32_t>& gen_ids) noexcept {
    const size_t n = gen_ids.size();
    if (n < 96) return false;
    for (size_t period = 1; period <= 32; ++period) {
        const size_t need_reps = (period <= 4) ? 24 : 10;
        if (n < period * need_reps) continue;
        bool match = true;
        for (size_t k = 0; k < period * (need_reps - 1); ++k) {
            if (gen_ids[n - 1 - k] != gen_ids[n - 1 - k - period]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

// Copy proposals (merged suffix-match drafts, megakernel-zoo pattern): if the
// last `match` committed tokens also occurred earlier in this request's own
// history, the continuation that followed is offered as a linear draft chain
// inside the SAME GPU verify pass (one weight read) - not a separate drafter.
// Host-side matcher only; the backend decides how to verify (default: no-op).
// Returns the number of proposal tokens written into out[0..cap).
inline int copy_proposals(const std::vector<int32_t>& gen_ids,
                          int32_t* out, int cap,
                          int match = 5, int prev_copy_full_accept = 0) noexcept {
    const size_t n = gen_ids.size();
    const int min_span = match + 1;                 // need a continuation of >=1 after the earlier occurrence
    if (n < static_cast<size_t>(min_span)) return 0;
    const int32_t* d = gen_ids.data();
    for (int len = match; len >= 5; --len) {        // longest match first, then most recent
        const size_t t0 = n - len;
        for (size_t p = t0; p-- > 0;) {             // scan backward = most recent occurrence
            if (p + len > t0) continue;             // overlap with the tail would self-match
            if (d[p] != d[t0]) continue;
            size_t k = 0;
            while (k < static_cast<size_t>(len) && d[p + k] == d[t0 + k]) ++k;
            if (k != static_cast<size_t>(len)) continue; // partial match here; try an earlier p
            const size_t cont = p + len;
            int m = static_cast<int>(n - cont);
            const int bonus = prev_copy_full_accept ? 15 : 0;
            const int lim = cap + bonus;
            if (m > lim) m = lim;                   // cap (8) or 8+15 after a fully-accepted copy cycle
            if (m <= 0) break;                      // earlier occurrence ends at n -> nothing to propose
            for (int i = 0; i < m; ++i) out[i] = d[cont + i];
            return m;
        }
    }
    return 0;
}

// ngram-mod speculative drafts (TrevorS/llama.cpp-inkling2 pattern, PR ggml-org#19164):
// a single session-wide open-addressed hash table mapping n_match-grams to the token that
// followed them. Key difference from copy_proposals: copy_proposals scans only the tokens
// GENERATED so far in this request, so it can never fire on the first verbatim copy of
// prompt content (the dominant agent-edit workload: the reply restates the input). The
// ngram-mod table is seeded with the PROMPT at admission and incremented as tokens commit,
// so prompt continuations are proposable from the first decode step. Table is shared across
// slots (cross-request recall) exactly as in the reference implementation; entries are
// next-token only, so drafting walks the table greedily up to n_max tokens.
struct InkNgramMod {
    std::vector<int32_t> entries;
    size_t used = 0;
    int n = 24;  // match length (reference default; <16 warned as poor quality upstream)

    explicit InkNgramMod(int n_match = 24, size_t size = 4 * 1024 * 1024) : n(n_match) {
        entries.assign(size, -1);
    }
    size_t idx(const int32_t* tokens) const {
        size_t res = 0;
        for (int i = 0; i < n; ++i) res = res * 6364136223846793005ULL + (size_t)(uint32_t)tokens[i];
        return res % entries.size();
    }
    void add(const int32_t* tokens) {
        const size_t i = idx(tokens);
        if (entries[i] == -1) ++used;
        entries[i] = tokens[n];
    }
    int32_t get(const int32_t* tokens) const { return entries[idx(tokens)]; }
    void reset() { std::fill(entries.begin(), entries.end(), -1); used = 0; }
    double occupancy() const { return entries.empty() ? 0.0 : (double)used / (double)entries.size(); }
};

// Draft up to n_max continuation tokens for the tail of `ctx` (prompt_ids ++ gen_ids).
// Returns count written to out[0..cap). n_min is the floor: shorter hits propose nothing.
// Walking: the key at step i is ctx-tail shifted by i, seeded from the last n-1 ctx tokens
// plus the pending next_tok — mirrors the reference draft_one exactly.
inline int ngram_mod_draft(InkNgramMod& mod, const std::vector<int32_t>& ctx,
                           int32_t* out, int cap, int n_max, int n_min) noexcept {
    const size_t cur = ctx.size();
    const int n = mod.n;
    if ((int)cur < n) return 0;
    int32_t key[64];  // n<=32 enforced by caller; window buffer is the rolling key
    if (n > 32) return 0;
    for (int i = 0; i < n; ++i) key[i] = ctx[cur - n + i];
    int m = 0;
    for (; m < n_max && m < cap; ++m) {
        const int32_t tok = mod.get(key);
        if (tok == -1) break;
        out[m] = tok;
        std::memmove(key, key + 1, (size_t)(n - 1) * sizeof(int32_t));
        key[n - 1] = tok;
    }
    return m >= n_min ? m : 0;
}

struct ParsedGen {
    std::string cmd;      // GEN, BGEN, GENERATE
    int slot = 0;         // for BGEN <slot> ...
    std::string req_id;   // for GENERATE <req_id> ...
    int max_new = 128;
    SampleOpts s;
    std::vector<int32_t> ids;
    std::vector<std::string> images;
    int pin = 0;          // shared-prefix checkpoint boundary (tokens)
    bool prefill_only = false;
    bool slot_read = false;
    bool no_ckpt = false; // ckpt=0: save no prompt-end checkpoint for this request and keep the slot's (a continuation pass)
    bool logprobs = false;  // logprobs=1: GENERATE T rows carry a 4th field, the rollout logprob (GRPO)
};

inline bool parse_id_list(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        char* ee = nullptr;
        long v = std::strtol(s.c_str() + p, &ee, 10);
        if (ee == s.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(ee - s.c_str());
        if (p < s.size() && s[p] == ',') ++p;
    }
    return !out.empty();
}

inline bool parse_gen_cmd(const std::string& line, ParsedGen& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.empty()) return false;
    r.cmd = w[0];
    size_t arg_idx = 1;
    if (r.cmd == "BGEN") {
        if (w.size() < 4) { err = "expected: BGEN <slot> <max_new> [k=v ...] <ids>"; return false; }
        r.slot = std::atoi(w[1].c_str());
        arg_idx = 2;
    } else if (r.cmd == "GENERATE") {
        if (w.size() < 4) { err = "expected: GENERATE <req_id> <max_new> [k=v ...] <ids>"; return false; }
        r.req_id = w[1];
        arg_idx = 2;
    } else if (r.cmd == "GEN") {
        if (w.size() < 3) { err = "expected: GEN <max_new> [k=v ...] <ids>"; return false; }
        r.slot = 0;
        arg_idx = 1;
    } else {
        err = "unknown command " + r.cmd;
        return false;
    }
    char* e = nullptr;
    long mn = std::strtol(w[arg_idx].c_str(), &e, 10);
    if (*e || mn < 0) { err = "bad max_new"; return false; }
    r.max_new = static_cast<int>(mn);

    for (size_t k = arg_idx + 1; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) { err = "bad key " + w[k]; return false; }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        double d = std::atof(val.c_str());
        if (key == "temperature") r.s.temperature = static_cast<float>(d);
        else if (key == "top_p") r.s.top_p = static_cast<float>(d);
        else if (key == "top_k") r.s.top_k = std::max(1, std::min(128, static_cast<int>(d)));
        else if (key == "min_p") r.s.min_p = static_cast<float>(d);
        else if (key == "penalty_repeat") r.s.rep = static_cast<float>(d);
        else if (key == "penalty_freq") r.s.freq = static_cast<float>(d);
        else if (key == "penalty_present") r.s.pres = static_cast<float>(d);
        else if (key == "penalty_last_n") r.s.last_n = static_cast<int>(d);
        else if (key == "pen_from") r.s.pen_from = static_cast<int>(d);
        else if (key == "seed") r.s.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "pin") {
            char* end = nullptr;
            const long n = std::strtol(val.c_str(), &end, 10);
            if (end == val.c_str() || *end || n <= 0 || n > INT32_MAX) {
                err = "bad pin boundary";
                return false;
            }
            r.pin = static_cast<int>(n);
        }
        else if (key == "prefill") r.prefill_only = (d != 0.0);
        else if (key == "slot_read") r.slot_read = (d != 0.0);
        else if (key == "ckpt") r.no_ckpt = (d == 0.0);
        else if (key == "logprobs") r.logprobs = (d != 0.0);
        else if (key == "image") r.images.push_back(pct_decode(val));
        else if (key == "hold") {
            size_t col = val.find(':');
            if (col != std::string::npos) {
                r.s.hold_budget = std::atoi(val.substr(0, col).c_str());
                r.s.hold_token_id = std::atoi(val.substr(col + 1).c_str());
            }
        } else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") {
            continue;
        } else {
            err = "unsupported key " + key;
            return false;
        }
    }
    return parse_id_list(w.back(), r.ids, err);
}

// ---- SCORE: teacher-forced per-position top-K logits channel ----
//
// The KLD distribution-drift gate (tools/kld_eval.py) needs the logits row of EVERY
// position of a reference token sequence, which neither GENERATE's emitted-token
// rollout logprob (logprobs=1) nor the verify-path top1/top2 dumps can give. SCORE
// answers that: it feeds the ids teacher-forced in contiguous chunks (the positions
// a normal prefill submits, so row i is the distribution after consuming ids[i] —
// it predicts ids[i+1], the standard causal shift) and streams the K best
// (token_id, logit_value) pairs of every position back, one protocol line each.
//
// Request line:  SCORE <req_id> [k=v ...] <ids>
//   keys: topk=N (1..kInkCandidates, default 64; clamped above and never above vocab)
// Reply lines:
//   SCORE_BEGIN <req_id> len=<L> k=<keff> rows=<L> cand=<0|1>   once, before rows
//   SK <req_id> <pos> <k> <ids_b64> <vals_b64>                  one per position, ascending;
//          ids_b64/vals_b64 are base64 of keff little-endian int32 / float32, pair-aligned
//          and in the forward_batch_cand contract order (larger logit first, smaller id
//          first on equal logits); val[j] is the logit of ids[j].
//   SCORE_DONE <req_id> <rows> <ms>                             after the final row
// Errors: parse/validation failure answers  ERR <message>          (nothing streams);
//         a mid-run failure answers          SCORE_ERR <req_id> <reason>  (partial rows stay valid).
//         When every slot is busy the line queues like GENERATE:   QUEUED <req_id> <depth>.
//
// Semantics contract (what the eval harness relies on):
//   - rows are exact forward_batch candidate values, not an approximation;
//   - scoring is TEXT-ONLY (no image= key), one sequence per request;
//   - the run is synchronous inside the serve loop: concurrent requests pause while it
//     scores (their KV is untouched), so it belongs on a dedicated eval engine, not the
//     production serve;
//   - the borrowed slot is reset and its reuse bookkeeping (cached/checkpoint prefixes)
//     invalidated before scoring, so later requests can never inherit the scored state;
//   - everything is opt-in: no GENERATE/BGEN/GEN line, default path byte or behavior
//     changes (the SCORE branch only fires on lines starting with "SCORE ").
struct ParsedScore {
    std::string req_id;
    int topk = 64;
    std::vector<int32_t> ids;
};

inline bool parse_score_cmd(const std::string& line, ParsedScore& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3) { err = "expected: SCORE <req_id> [k=v ...] <ids>"; return false; }
    r.req_id = w[1];
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) { err = "bad key " + w[k]; return false; }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        if (key == "topk") {
            char* e = nullptr;
            const long n = std::strtol(val.c_str(), &e, 10);
            if (e == val.c_str() || *e || n < 1) { err = "bad topk"; return false; }
            r.topk = std::min(static_cast<long>(InkBackend::kInkCandidates), n);
        } else {
            err = "unsupported key " + key;
            return false;
        }
    }
    return parse_id_list(w.back(), r.ids, err);
}

// ---- Non-blocking stdin reader thread ----
// Port of upstream 850002823: the reader is detached and sits in getline() on stdin — it cannot be woken, so it can
// outlive run_serve_loop(). Its mutex, queue and flags live in a State the thread owns a share of (shared_ptr), never
// in this object: after QUIT the serve loop returns, `in` is destroyed while the backend is still being torn down
// (seconds on a big GPU model), and the harness closing stdin then woke the reader, which locked a destroyed mutex
// or wrote into a freed stack frame — ~1 of 6 runs on every build.
class ServeInput {
public:
    void start() {
        auto st = st_;
        std::thread([st] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") st->solo_stop.store(true);
                std::lock_guard<std::mutex> lk(st->m);
                st->q.push_back(std::move(line));
                st->cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(st->m);
            st->eof = true;
            st->cv.notify_all();
        }).detach();
    }

    bool poll(std::string& out) {
        std::lock_guard<std::mutex> lk(st_->m);
        if (st_->q.empty()) return false;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return true;
    }

    bool wait_next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->m);
        st_->cv.wait(lk, [this] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return false;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return true;
    }

    bool is_eof() {
        std::lock_guard<std::mutex> lk(st_->m);
        return st_->eof && st_->q.empty();
    }

private:
    struct State {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> q;
        std::atomic<bool> solo_stop{false};
        bool eof = false;
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();
};

struct ActiveReq {
    bool active = false;
    bool is_solo = false;       // GEN vs BGEN / GENERATE
    bool is_ext_gen = false;    // GENERATE <req_id>
    std::string req_id;
    int slot = 0;
    int max_new = 0;
    int generated = 0;
    int prompt_len = 0;
    int prefill_pos = 0;        // next prompt token index to feed
    int cur_pos = 0;            // next decode position in slot
    int32_t next_tok = -1;      // token ready to feed in decode step
    SampleOpts s;
    std::mt19937_64 rng;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prompt_img_idx;
    std::vector<float> img_embeds;
    std::vector<int32_t> hist;
    std::vector<int32_t> gen_ids;
    std::vector<int32_t> cached_prefix;       // tokens currently resident in slot KV
    std::vector<int32_t> prompt_ckpt_prefix;  // prompt-end checkpoint prefix saved before generation (#6627)
    int reused_tokens = 0;                    // prefix tokens reused for this request
    int pfx_hit_tokens = 0;                   // tokens this admission reused from the cross-slot cache (0: none/off-lineage)
    std::vector<int32_t> shared_prefix;
    int pin = 0;
    bool shared_pending = false;
    bool ckpt_pending = false;
    int pxc_next = 0;                       // next block-aligned boundary to export into the prefix cache                // true while prefilling up to ckpt_at to save the prompt checkpoint
    int ckpt_at = 0;                          // where it is taken: prompt_len - 1, or one token before the trailing level turn (--tail-role-token)
    double t_start = 0.0;
    double prompt_ms = 0.0;
    double decode_t0 = 0.0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    int drafts_offered_copy = 0;
    int drafts_accepted_copy = 0;
    int copy_full_accept = 0;                 // last copy cycle accepted all rows -> allow longer chain
    bool copy_used = false;                   // this step used the copy path (for accounting)
    // ngram-mod draft state (session-shared table lives in run_serve_loop):
    // ng_i_last = combined-context index up to which this request's grams were added;
    // ng_draft_last/ng_n_low drive the acceptance-streak table reset (reference logic).
    int ng_i_last = 0;
    int ng_draft_last = 0;
    int ng_n_low = 0;
    bool ng_used = false;                     // this step used the ngram-mod path (accounting)
    int drafts_offered_ng = 0;
    int drafts_accepted_ng = 0;
    bool cancelled = false;
    bool admitted = false;
    bool slot_read = false;
    bool logprobs = false;                    // ext-gen request asked for per-token rollout logprobs on T lines
    // STRATA_INK_SPEC=adapt governor state (measurement experiment, see run_serve_loop)
    int gov_plain_left = 0;    // plain decode steps still to run before the next speculative probe
    int gov_calib_left = 0;    // plain steps to run first to learn what one plain step costs
    int gov_win_steps = 0;     // speculative steps in the current window
    int gov_win_emit = 0;      // tokens those steps produced
    double gov_gain = -1.0;    // smoothed gain of the last windows (< 0: none yet)
    // INK_SPEC_EMAK=1 acceptance-EMA adaptive chain depth state (wave30, Bergach 2611.29092 §IV.D port).
    // Deliberately NOT reset on admission: the EMA is per-slot state. Slot reuse re-weights the
    // running estimate instead of restarting the warmup on every request; alpha 0.3 adapts within
    // a few verify passes, so cross-request content shifts cost little and warm slots keep their
    // learned depth. Cold start is per-slot (emak_obs == 0), not per-request.
    double emak_acc = -1.0;    // EMA of per-pass draft acceptance ratio; < 0: no observation yet
    int emak_obs = 0;          // number of chain-verify passes observed on this slot
};

struct ServeConfig {
    std::string model_path;
    std::string vision_path;
    BackendOpts bopts;
    std::string draft_mode = "auto";  // auto | dspark | off
    bool force_cpu = false;
    bool anti_loop = true;
    // --tail-role-token ID (#7241, opt-in, -1 = off, ported from upstream 0bd162f43): the id of the token that opens a
    // system turn. A prompt that ends with a short turn of that role has its prompt checkpoint one token in front of
    // that turn instead of at the end, so a request that changes only the level reads only the tail.
    int64_t tail_role_token = -1;
    std::string version = "0.1.69";
};

/// Where the prompt checkpoint of `ids` goes: prompt_len - 1 (the default), or with tail_role_token >= 0 and a system
/// turn starting within the last kTailTurnMaxTokens tokens: one token in front of that turn. The turn must start after
/// the first 16 tokens (the head's own level / tool turns are not a tail).
constexpr int kTailTurnMaxTokens = 64;
inline int prompt_ckpt_position(const std::vector<int32_t>& ids, int64_t tail_role_token) {
    const int n = static_cast<int>(ids.size());
    int at = n - 1;
    if (tail_role_token < 0) return at;
    for (int i = n - 1; i > 16 && n - i <= kTailTurnMaxTokens; --i)
        if (ids[i] == tail_role_token) return std::min(at, i - 1);
    return at;
}

inline int run_serve_loop(const ServeConfig& cfg, InkModelFile& mf, InkBackend& backend) {
    const InkCfg& c = mf.m.c;
    // vocab-shortlist resolution (ink_vsl.h): env-gated, hard error on every invalid combination.
    // When active, every logits row the backend produces is `vsl.n()` wide (the cropped space);
    // input token ids everywhere stay original ids. `V` below is the LOGITS width only.
    InkVsl vsl;
    {
        std::string verr;
        if (!ink_vsl_resolve(mf.m, 0, vsl, verr)) {
            proto("ERR %s", verr.c_str());
            return 1;
        }
    }
    if (vsl.active && !backend.supports_vocab_shortlist()) {
        proto("ERR INK_VOCAB_SHORTLIST=1 but backend %s does not implement crop-space logits rows "
              "(only the metal backend does) — refusing to run a corrupted row layout",
              backend.backend_name());
        return 1;
    }
    const int V = vsl.active ? vsl.n() : c.vocab_unpadded;
    const int P = std::max(1, std::min(kMaxParallelSlots, cfg.bopts.parallel));
    const int chunk_sz = std::max(1, backend.effective_chunk() > 0 ? backend.effective_chunk() : cfg.bopts.chunk);
    // STRATA_INK_PREFILL_CAP=N: tokens of prompt read per step while another slot decodes (default 0 = no cap, as before).
    // It only moves time between the request that reads and the ones that decode (measured on an RTX 5090, 4096-token prompt read
    // while another request decodes: cap 64 / 128 / 256 / none = decode 24 / 21 / 17 / 12.6 tok/s, prompt first token after
    // 2.75 / 1.63 / 1.05 / 0.88 s), so it is opt-in; answers are identical for every value.
    int prefill_cap = 0;
    // STRATA_INK_NO_CAND=1: always copy the full logit rows to the host (the old way) instead of the backend's candidate rows.
    bool cand_ok = !(std::getenv("STRATA_INK_NO_CAND") && std::getenv("STRATA_INK_NO_CAND")[0] == '1');
    if (const char* e = std::getenv("STRATA_INK_PREFILL_CAP"); e && *e) prefill_cap = std::max(0, std::atoi(e));
    // STRATA_INK_PREFILL_MIN_SLOT=N (port of upstream e473dc980): with many prompts queued at once, serve only as many
    // slots per step as the budget fills with at least N prompt tokens each, oldest request first, instead of a few
    // tokens for every slot (0 = the old even split; default from the backend, 0 on Metal).
    int min_slot_chunk = backend.min_prefill_tokens_per_slot();
    if (const char* e = std::getenv("STRATA_INK_PREFILL_MIN_SLOT"); e && *e) min_slot_chunk = std::max(0, std::atoi(e));
    const bool use_dspark = (cfg.draft_mode != "off") && mf.m.dspark.present && backend.dspark_ready();
    // ngram-mod session-wide draft table (TrevorS/llama.cpp-inkling2 port). Default ON:
    // the host-side lookup costs microseconds, only fires on high-precision 24-gram hits,
    // and the verify pass is byte-exact regardless of draft provenance — the worst case is
    // a rejected chain, i.e. plain-drafter behavior. INK_NGRAM_MOD=0 disables.
    static const bool ng_on = [] {
        const char* e = std::getenv("INK_NGRAM_MOD");
        return !(e && e[0] == '0');
    }();
    static const int ng_match = [] { const char* e = std::getenv("INK_NGRAM_MATCH"); return e ? std::max(8, atoi(e)) : 24; }();
    static const int ng_nmax  = [] { const char* e = std::getenv("INK_NGRAM_MAX"); int v = e ? atoi(e) : 7; return v < 1 ? 1 : (v > 15 ? 15 : v); }();
    static const int ng_nmin  = [] { const char* e = std::getenv("INK_NGRAM_MIN"); int v = e ? atoi(e) : 2; return v < 1 ? 1 : v; }();
    InkNgramMod ngmod(ng_match);
    // STRATA_INK_SPEC=block: measurement switch, greedy requests use the linear block-8 drafter + batch verify instead of the beam tree
    const char* spec_env = std::getenv("STRATA_INK_SPEC");
    const bool spec_tree = !(spec_env && std::string(spec_env) == "block");
    // STRATA_INK_SPEC=adapt: greedy drafting stays on only while one verify window is worth its cost. Per request, after every 12 speculative
    // steps: the smoothed tokens per step / (spec step ms / plain step ms) below 0.93 turns drafting off for 40 plain steps, then it probes again. The plain step
    // time is measured on the first 4 decode steps of the first request and refreshed by every plain step after that.
    const bool spec_adapt = (spec_env && std::string(spec_env) == "adapt") || cfg.bopts.spec_adapt;
    double gov_t_plain = 0.0, gov_t_spec = 0.0;
    // one speculative step (the greedy tree step or the sampled block step) took `ms` and produced `n_emit` tokens
    auto gov_step = [&](ActiveReq& rq, int n_emit, double ms) {
        gov_t_spec = (gov_t_spec <= 0.0) ? ms : 0.8 * gov_t_spec + 0.2 * ms;
        rq.gov_win_steps += 1;
        rq.gov_win_emit += n_emit;
        if (rq.gov_win_steps >= 12) {
            const double per_step = static_cast<double>(rq.gov_win_emit) / rq.gov_win_steps;
            const double gain = (gov_t_plain > 0.0 && gov_t_spec > 0.0) ? per_step / (gov_t_spec / gov_t_plain) : 2.0;
            rq.gov_gain = (rq.gov_gain < 0.0) ? gain : 0.5 * rq.gov_gain + 0.5 * gain;
            if (rq.gov_gain < 0.93) { rq.gov_plain_left = 40; rq.gov_gain = -1.0; }
            rq.gov_win_steps = 0;
            rq.gov_win_emit = 0;
        }
    };

    // Probe Vision shard lazily (zero VRAM/RAM until first image request)
    bool images_ok = false;
    VisionShardInfo vprobe;
    CpuVisionEncoder cpu_vit;
    if (!cfg.vision_path.empty()) {
        std::string verr;
        if (vision_probe(cfg.vision_path, vprobe, verr)) images_ok = true;
        else fprintf(stderr, "[inkling2-vision] disabled: %s\n", verr.c_str());
    }

    // Allocate all P slots (lazy paged KV uses near-zero memory until populated!)
    for (int s = 0; s < P; ++s) {
        std::string aerr;
        if (!backend.alloc_slot(s, cfg.bopts.max_ctx, cfg.bopts.kv_dtype, aerr)) {
            proto("ERR alloc_slot %d: %s", s, aerr.c_str());
            return 1;
        }
    }

    std::string base = cfg.model_path;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);

    const int eff_max_ctx = (backend.effective_max_ctx() > 0) ? backend.effective_max_ctx() : cfg.bopts.max_ctx;
    const auto kv_str = [&]() -> const char* {
        const KvDtype kd = backend.stats().kv_dtype;
        if (kd == KvDtype::FP8_E4M3) return "fp8";
        if (kd == KvDtype::K8V8)     return "k8v8";
        if (kd == KvDtype::K8V4)     return "k8v4";
        return "fp16";
    }();
    proto("INFO engine=strata-inkling-%s arch=inkling2_loop backend=%s model=%s layers=%d visits=%d vocab=%d chunk=%d batch_slots=%d slot_read=1 shared_prefix=%d kv_dtype=%s drafter=%s drafting=%s images=%d image_pad=%d parallel=%d ckpt_key=1",
          cfg.version.c_str(), backend.backend_name(), base.c_str(), c.n_phys, c.n_visits, V, chunk_sz,
          P, backend.supports_shared_checkpoint() ? 1 : 0, kv_str,
          mf.m.dspark.present ? "dspark" : "none",
          use_dspark ? "dspark" : "off",
          images_ok ? 1 : 0, c.image_token_id, kMaxParallelSlots);
    proto("READY %d stop hold holdb", eff_max_ctx);

    std::vector<ActiveReq> reqs(P);
    std::unordered_map<std::string, int> req_id_to_slot;
    ServeInput in;
    in.start();

    // Trajectory capture (INK_TRAJ_LOG=/path/file.jsonl): on every request finish, append one JSONL line
    // with the full prompt/gen token ids, sampling opts, timings and draft stats. Single-threaded append;
    // used to harvest (prompt, trajectory) pairs for downstream adapt/distill training. Off by default.
    const char* traj_path_env = std::getenv("INK_TRAJ_LOG");
    std::ofstream traj_log;
    if (traj_path_env && traj_path_env[0]) {
        traj_log.open(traj_path_env, std::ios::out | std::ios::app);
        if (traj_log) proto("INFO traj_log=%s", traj_path_env);
        else proto("ERR traj_log open failed: %s", traj_path_env);
    }
    auto json_ids = [](const std::vector<int32_t>& v) -> std::string {
        std::string s = "[";
        s.reserve(v.size() * 7 + 2);
        for (size_t i = 0; i < v.size(); i++) {
            if (i) s += ',';
            s += std::to_string(v[i]);
        }
        s += ']';
        return s;
    };

    auto is_stop_tok = [&](int32_t tok) -> bool {
        return tok == c.eos_token_id || tok == c.eot_token_id;
    };

    // INK_VERROW_DUMP=<file>: merged-verify per-row JSONL (near-tie hunt, CB-v2 cut 0).
    // One line per verify row: {step,slot,row,pos,draft_tok,chosen,top1,top1v,top2,top2v}.
    // top*/topv only populated on the cand path; force STRATA_INK_NO_AMAX=1 for margins.
    const char* verrow_env = std::getenv("INK_VERROW_DUMP");
    std::ofstream verrow_log;
    if (verrow_env && *verrow_env) {
        verrow_log.open(verrow_env, std::ios::out | std::ios::app);
        if (verrow_log) proto("INFO verrow_dump=%s", verrow_env);
        else proto("ERR verrow_dump open failed: %s", verrow_env);
    }

    // INK_FG_PROBE=1: Floodgates untrained-mask-row probe (research/floodgates-maskrow-probe-design.md).
    // Appends FG_PROBE_ROWS fixed-token probe rows per drafted slot at the END of the merged-verify
    // batch. Probe rows are pure observation: their logits are dumped to the verrow JSONL with
    // probe tags, they are never consumed as tokens, they never influence acceptance, and their
    // KV/ring footprint is identical in kind to ordinary (rejected) verify rows. Default OFF.
    static const int fg_probe_rows = [] {
        const char* e = std::getenv("INK_FG_PROBE");
        if (!e || e[0] == '0') return 0;
        const char* r = std::getenv("INK_FG_PROBE_ROWS");
        int n = r ? atoi(r) : 2;
        return n < 1 ? 1 : (n > 4 ? 4 : n);
    }();
    static const int32_t fg_probe_tok = [] {
        const char* e = std::getenv("INK_FG_PROBE_TOK");
        return e ? (int32_t)atoi(e) : (int32_t)13;   // newline: context-independent fixed token
    }();

    auto finish_req = [&](ActiveReq& rq, const char* reason) {
        const double dec_ms = (rq.decode_t0 > 0.0) ? (now_s() - rq.decode_t0) * 1000.0 : 0.0;
        if (rq.is_solo) {
            // Emit full 9-field DONE line so server.py _parse_done() records drafts_accepted, drafts_offered, reused (#6633, #6627)!
            proto("DONE %d %d %.1f %.1f %s %d %d %d",
                  rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
        } else if (rq.is_ext_gen) {
            proto("DONE %s %d %d %.1f %.1f %s %d %d %d",
                  rq.req_id.c_str(), rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
            req_id_to_slot.erase(rq.req_id);
        } else {
            if (!rq.admitted) {
                proto("DONE %d %d %.1f 0.0 %s %d %d %d",
                      rq.generated, rq.prompt_len, rq.prompt_ms, reason,
                      rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
                proto("BADM %d 0", rq.slot);
            } else {
                char dstr[64] = "";
                if (rq.drafts_offered > 0) snprintf(dstr, sizeof(dstr), " drafts=%d:%d", rq.drafts_offered, rq.drafts_accepted);
                proto("BDONE %d %d %s %.1f read=%.1f%s", rq.slot, rq.generated, reason, dec_ms, rq.prompt_ms, dstr);
            }
        }
        if (traj_log) {
            char hdr[512];
            snprintf(hdr, sizeof(hdr),
                     "{\"ts\":%.3f,\"req_id\":\"%s\",\"slot\":%d,\"reason\":\"%s\","
                     "\"prompt_len\":%d,\"generated\":%d,\"prompt_ms\":%.1f,\"decode_ms\":%.1f,"
                     "\"reused\":%d,\"drafts_offered\":%d,\"drafts_accepted\":%d,"
                     "\"pfx_hit\":%d,"
                     "\"drafts_offered_copy\":%d,\"drafts_accepted_copy\":%d,"
                     "\"drafts_offered_ng\":%d,\"drafts_accepted_ng\":%d,"
                     "\"temp\":%.4f,\"top_p\":%.4f,\"top_k\":%d,\"min_p\":%.4f,\"rep\":%.4f,\"seed\":%llu,",
                     now_s(), rq.req_id.c_str(), rq.slot, reason,
                     rq.prompt_len, rq.generated, rq.prompt_ms, dec_ms,
                     rq.reused_tokens, rq.drafts_offered, rq.drafts_accepted,
                     rq.pfx_hit_tokens,
                     rq.drafts_offered_copy, rq.drafts_accepted_copy,
                     rq.drafts_offered_ng, rq.drafts_accepted_ng,
                     (double)rq.s.temperature, (double)rq.s.top_p, rq.s.top_k, (double)rq.s.min_p,
                     (double)rq.s.rep, (unsigned long long)rq.s.seed);
            traj_log << hdr
                     << "\"prompt_ids\":" << json_ids(rq.prompt_ids)
                     << ",\"gen_ids\":" << json_ids(rq.gen_ids)
                     << "}\n";
            traj_log.flush();
        }
        rq.active = false;
    };

    // ---- cross-slot content-addressed prefix cache (CB-server cut 4) ----
    // Entries keyed by (boundary position, FNV-1a of the token prefix): the blob is a
    // backend-exported prompt state (SWA rings, ShortConv, DSpark) that lets a fresh slot
    // resume prefill at the boundary without replaying those tokens. Global KV is rewritten
    // by the remaining prefill rows, which are the same tokens by construction.
    struct PfxEntry {
        int boundary = 0;
        uint64_t hash = 0;
        std::vector<int32_t> ids;
        std::vector<uint8_t> blob;
        uint64_t last_use = 0;
    };
    std::vector<PfxEntry> pfx_entries;
    uint64_t pfx_clock = 0;
    size_t pfx_bytes = 0;
    // hit-rate evidence counters (the cut-4 gate): hits/misses count ADMISSIONS that
    // consulted the cache (never same-slot lineage reuse), partial-hit tracks the
    // token reuse depth so TTFT attribution is arithmetic, not inference.
    size_t pfx_hits = 0, pfx_misses = 0, pfx_saves = 0, pfx_evicts = 0;
    size_t pfx_tokens_saved = 0, pfx_bytes_saved = 0;
    // copy/ngram draft firing counters (process-wide): anti-vacuity evidence for
    // INK_COPY_PROP/ngram A/B legs — a byte-identical A/B in which the copy path
    // never fired proves nothing, and DONE lines only carry generic draft counters.
    size_t copy_paths = 0, copy_offered = 0, copy_accepted = 0;
    size_t ng_paths = 0, ng_offered = 0, ng_accepted = 0;
    static const bool pfx_on = [] {
        // Default OFF: INK_PREFIX_CACHE=1 enables the cross-slot content-addressed
        // cache. With the gate off every admission byte-stream is identical to the
        // pre-cut-4 engine — this is the A/B control arm, so no implicit opt-in.
        const char* e = std::getenv("INK_PREFIX_CACHE");
        return e && e[0] != '0';
    }();
    static const int pfx_block = [] {
        // INK_PREFIX_CACHE_BLOCK is the documented knob; INK_PFX_BLOCK stays as the
        // alias the existing test harness and bench scripts already set.
        const char* e = std::getenv("INK_PREFIX_CACHE_BLOCK");
        if (!e || !*e) e = std::getenv("INK_PFX_BLOCK");
        return (e && *e) ? std::max(64, std::atoi(e)) : 512;
    }();
    static const size_t pfx_budget = [] {
        // INK_TEST_PFX_BUDGET_BYTES: test-only byte-granular override (the production knob is
        // MB-granular and can never express the 2-entry budgets the eviction tests need).
        if (const char* t = std::getenv("INK_TEST_PFX_BUDGET_BYTES")) {
            if (*t) return (size_t)std::atoll(t);
        }
        const char* e = std::getenv("INK_PFX_BUDGET_MB");
        return (size_t)(((e && *e) ? (size_t)std::atoi(e) : (size_t)512) * 1048576ull);
    }();
    auto pfx_hash = [](const std::vector<int32_t>& ids, int n) {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; ++i) {
            h ^= (uint32_t)ids[i];
            h *= 1099511628211ull;
        }
        return h;
    };
    auto pfx_store = [&](int boundary, const std::vector<int32_t>& ids, std::vector<uint8_t>&& blob) {
        if (!pfx_on || blob.empty()) return;
        PfxEntry ent;
        ent.boundary = boundary;
        ent.hash = pfx_hash(ids, boundary);
        ent.ids.assign(ids.begin(), ids.begin() + boundary);
        ent.blob = std::move(blob);
        ent.last_use = ++pfx_clock;
        pfx_bytes += ent.blob.size();
        pfx_entries.push_back(std::move(ent));
        ++pfx_saves;
        while (pfx_bytes > pfx_budget && !pfx_entries.empty()) {
            size_t victim = 0;
            for (size_t i = 1; i < pfx_entries.size(); ++i)
                if (pfx_entries[i].last_use < pfx_entries[victim].last_use) victim = i;
            pfx_bytes -= pfx_entries[victim].blob.size();
            pfx_entries.erase(pfx_entries.begin() + victim);
            ++pfx_evicts;
        }
    };
    auto pfx_lookup = [&](const std::vector<int32_t>& ids) -> int {
        if (!pfx_on) return -1;
        int best = -1, best_b = 0;
        for (size_t i = 0; i < pfx_entries.size(); ++i) {
            const auto& e = pfx_entries[i];
            if (e.boundary <= best_b || (int)ids.size() <= e.boundary) continue;
            if (pfx_hash(ids, e.boundary) != e.hash) continue;
            if (!std::equal(e.ids.begin(), e.ids.end(), ids.begin())) continue;  // cheap content verify
            best = (int)i;
            best_b = e.boundary;
        }
        return best;
    };

    if (pfx_on) {
        fprintf(stderr, "[ink-serve] prefix cache witness: enabled block=%d budget=%zuB\n",
                pfx_block, pfx_budget);
    }

    auto prepare_req = [&](const ParsedGen& pg, ActiveReq& rq, std::string& err) -> bool {
        rq.active = true;
        rq.is_solo = (pg.cmd == "GEN");
        rq.is_ext_gen = (pg.cmd == "GENERATE");
        rq.req_id = pg.req_id;
        rq.slot = pg.slot;
        rq.max_new = pg.max_new;
        rq.generated = 0;
        rq.s = pg.s;
        // GRPO rollout logprobs (design: grpo-logprobs-design.md §4): the emitted logprob must come from the
        // plain-decoded sampling distribution; the speculative paths (tree/chain verify, Leviathan rejection
        // sampling) do not surface a per-token target logprob in v0, so logprobs=1 and drafting are mutually
        // exclusive. Degrade with a parseable INFO warning instead of rejecting the request.
        rq.logprobs = pg.logprobs;
        if (rq.logprobs && use_dspark) {
            rq.logprobs = false;
            proto("INFO logprobs_off=1 reason=draft_mutex rid=%s", pg.req_id.c_str());
        }
        rq.rng.seed(pg.s.seed ? pg.s.seed : 20261121ULL);
        rq.cancelled = false;
        rq.admitted = false;
        rq.slot_read = pg.slot_read;
        rq.drafts_offered = 0;
        rq.drafts_accepted = 0;
        rq.drafts_offered_copy = 0;
        rq.drafts_accepted_copy = 0;
        rq.copy_full_accept = 0;
        rq.copy_used = false;
        rq.ng_i_last = 0;
        rq.ng_draft_last = 0;
        rq.ng_n_low = 0;
        rq.ng_used = false;
        rq.drafts_offered_ng = 0;
        rq.drafts_accepted_ng = 0;
        rq.pfx_hit_tokens = 0;
        rq.t_start = now_s();
        rq.prompt_ms = 0.0;
        rq.decode_t0 = 0.0;
        rq.gen_ids.clear();
        rq.img_embeds.clear();
        rq.prompt_img_idx.clear();

        if (!pg.images.empty()) {
            if (!images_ok) {
                err = "image: engine started without --vision Inkling-2-Mini-Vision.strata";
                rq.active = false;
                return false;
            }
            std::vector<ImageRec> recs;
            for (const auto& f : pg.images) {
                ImageRec rc;
                if (!prepare_picture(f, vprobe.c, rc, err)) { rq.active = false; return false; }
                recs.push_back(std::move(rc));
            }
            if (!expand_image_pads(pg.ids, c.image_token_id, recs, rq.prompt_ids, rq.prompt_img_idx, err)) {
                rq.active = false;
                return false;
            }
            // Encode images (try GPU backend first, fallback to CPU ViT)
            for (size_t k = 0; k < recs.size(); ++k) {
                std::vector<float> emb;
                std::string verr;
                if (!backend.encode_image(recs[k], emb, verr)) {
                    if (!cpu_vit.loaded && !cpu_vit.load(cfg.vision_path, err)) { rq.active = false; return false; }
                    if (!cpu_vit.encode(recs[k], emb, err)) { rq.active = false; return false; }
                }
                rq.img_embeds.insert(rq.img_embeds.end(), emb.begin(), emb.end());
                proto("IMG %zu %d %d %d", k, recs[k].grid_h, recs[k].grid_w, recs[k].num_lm_tokens());
            }
        } else {
            rq.prompt_ids = pg.ids;
            rq.prompt_img_idx.assign(rq.prompt_ids.size(), -1);
        }

        rq.prompt_len = static_cast<int>(rq.prompt_ids.size());
        if (rq.prompt_len <= 0 || rq.prompt_len >= eff_max_ctx) {
            err = "prompt length out of range (1.." + std::to_string(eff_max_ctx - 1) + ")";
            rq.active = false;
            return false;
        }
        // ngram-mod: seed the session table with this prompt's n-grams at admission.
        // This is the load-bearing difference from the in-generation copy_proposals scan:
        // a reply that restates the prompt (agent edit workloads) is proposable from the
        // first decode step. Occupancy reset mirrors the reference: wipe a stale table
        // before it dilutes fresh-context hits (threshold 0.25).
        if (ng_on && rq.prompt_len > ngmod.n) {
            if (ngmod.occupancy() > 0.25) {
                ngmod.reset();
                for (auto& r2 : reqs) r2.ng_i_last = 0;
            }
            for (int i = 0; i + ngmod.n < rq.prompt_len; ++i) ngmod.add(rq.prompt_ids.data() + i);
            rq.ng_i_last = rq.prompt_len - ngmod.n;
        }
        if (pg.images.empty() && pg.pin >= rq.prompt_len) {
            err = "bad pin boundary";
            rq.active = false;
            return false;
        }
        // Prefix reuse check (#6627): prefer full cached_prefix match, else restore prompt-end checkpoint!
        // Because prompt_ckpt_prefix is saved at prompt_len - 1 before generation, BOTH multi-turn follow-ups
        // (even if hidden thinking or stop tokens differed) AND exact repeats reuse the full prior prompt!
        int reuse = 0;
        if (pg.images.empty()) {
            int full_match = 0;
            if (!rq.cached_prefix.empty() && static_cast<int>(rq.cached_prefix.size()) < rq.prompt_len) {
                const int clen = static_cast<int>(rq.cached_prefix.size());
                int m = 0;
                while (m < clen && rq.cached_prefix[m] == rq.prompt_ids[m]) ++m;
                if (m == clen) full_match = clen;
            }
            int ckpt_match = 0;
            if (!rq.prompt_ckpt_prefix.empty() && static_cast<int>(rq.prompt_ckpt_prefix.size()) < rq.prompt_len) {
                const int plen = static_cast<int>(rq.prompt_ckpt_prefix.size());
                int m = 0;
                while (m < plen && rq.prompt_ckpt_prefix[m] == rq.prompt_ids[m]) ++m;
                if (m == plen) ckpt_match = plen;
            }
            int shared_match = 0;
            if (pg.pin > 0 && static_cast<int>(rq.shared_prefix.size()) == pg.pin &&
                std::equal(rq.shared_prefix.begin(), rq.shared_prefix.end(), rq.prompt_ids.begin())) {
                shared_match = pg.pin;
            }
            if (shared_match > full_match && shared_match > ckpt_match &&
                backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                // The next branch overwrites global KV after the shared boundary.
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0 && full_match >= ckpt_match) {
                reuse = full_match;
            } else if (ckpt_match > 0 && backend.restore_prompt_checkpoint(rq.slot, ckpt_match)) {
                reuse = ckpt_match;
                rq.cached_prefix = rq.prompt_ckpt_prefix;
            } else if (shared_match > 0 && shared_match > full_match &&
                       backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0) {
                reuse = full_match;
            }
        }
        // Cross-slot prefix cache: a prompt that shares a block-aligned prefix with an
        // earlier request on ANY slot resumes there. Same-slot reuse above always wins; the
        // cache covers fresh conversations sharing a system prompt / long instructions.
        if (reuse == 0 && pg.images.empty()) {
            const int hit = pfx_lookup(rq.prompt_ids);
            // Hit/miss accounting: only admissions whose prompt can reach the first block
            // boundary are eligible — shorter prompts have nothing to hit by construction
            // and would swamp the hit-rate the cut-4 gate reads.
            const bool eligible = pfx_on && rq.prompt_len >= pfx_block;
            if (hit >= 0) {
                auto& ent = pfx_entries[hit];
                backend.reset_slot(rq.slot);
                rq.cached_prefix.clear();
                rq.prompt_ckpt_prefix.clear();
                rq.shared_prefix.clear();
                if (backend.import_prompt_state(rq.slot, ent.boundary, ent.blob)) {
                    reuse = ent.boundary;
                    ent.last_use = ++pfx_clock;
                    ++pfx_hits;
                    pfx_tokens_saved += ent.boundary;
                    pfx_bytes_saved += ent.blob.size();
                    rq.cached_prefix.assign(ent.ids.begin(), ent.ids.end());
                    rq.pfx_hit_tokens = ent.boundary;
                } else if (eligible) {
                    ++pfx_misses;
                }
            } else if (eligible) {
                ++pfx_misses;
            }
        }
        if (reuse == 0) {
            backend.reset_slot(rq.slot);
            rq.cached_prefix.clear();
            rq.prompt_ckpt_prefix.clear();
            rq.shared_prefix.clear();
        } else {
            proto("RESUME %d", reuse);
        }
        if (reuse < static_cast<int>(rq.shared_prefix.size())) rq.shared_prefix.clear();
        rq.pin = pg.images.empty() ? pg.pin : 0;
        rq.shared_pending = rq.pin > reuse && static_cast<int>(rq.shared_prefix.size()) != rq.pin;
        rq.reused_tokens = reuse;
        // ckpt=0 (a later pass of one request: the thinking budget's wrap-up, a reply written again): the checkpoint of the
        // request's first pass, at the end of the prompt the client sends back, stays; this pass's longer prompt would replace it.
        rq.ckpt_at = pg.images.empty() ? prompt_ckpt_position(rq.prompt_ids, cfg.tail_role_token) : rq.prompt_len - 1;
        rq.ckpt_pending = (pg.images.empty() && !pg.no_ckpt && rq.prompt_len >= 16 && reuse < rq.ckpt_at);
        rq.pxc_next = pfx_on ? ((reuse / pfx_block) + 1) * pfx_block : 0;
        if (rq.pxc_next <= reuse) rq.pxc_next += pfx_block;
        rq.prefill_pos = reuse;
        rq.cur_pos = reuse;
        backend.hint_prompt_len(rq.slot, rq.prompt_len);   // upstream 28666d64d: sliding-window drafters skip stale prompt rows
        rq.hist = rq.prompt_ids;
        rq.next_tok = -1;
        rq.gov_plain_left = 0; rq.gov_win_steps = 0; rq.gov_win_emit = 0; rq.gov_gain = -1.0;
        rq.gov_calib_left = (spec_adapt && gov_t_plain <= 0.0) ? 4 : 0;
        return true;
    };

    // ---- admission queue + preemption (CB-server cut 5) ----
    // When every slot is busy, GENERATE/BGEN lines queue host-side. A queued request
    // preempts the newest PREFILLING slot (never a decoding one): the victim's prompt
    // state at its prefill progress is exported into the prefix cache, so its resume
    // costs at most the un-cached tail. Decoding requests are never preempted.
    struct PendingReq {
        std::string line;
        double t_queued = 0.0;
        // rescued=true marks a re-queued preemption victim. Rescued victims are
        // admitted in FIFO order like everyone else but must never TRIGGER a new
        // preemption: otherwise victim and queue-jumper ping-pong (each preempts
        // the other in turn) and no prefill ever completes.
        bool rescued = false;
    };
    std::deque<PendingReq> pending_queue;  // 2026-12-09: was vector — front-erase was O(n) memmove per admission
    static const bool preempt_on = [] {
        const char* e = std::getenv("INK_PREEMPT");
        return !(e && e[0] == '0');
    }();
    size_t preempt_count = 0, preempt_rescued = 0;

    bool quit_requested = false;

    // Teacher-forced per-position top-K scoring (see ParsedScore for the protocol contract).
    // Synchronous: borrows one free slot, runs the chunked teacher-forced forwards itself,
    // streams one SK line per position, and returns. 0 = clean finish (errors included —
    // they answer on the protocol), 1 = fatal GPU error (the serve loop exits, as a
    // generation failure would).
    // Hoisted per-step scratch: candidate rows + argmax ids. Declaring these inside the step
    // bodies cost a free+realloc of up to rows*128*(4+4) bytes every decode step (30-40x/s);
    // with the backend's reserve/resize path the capacity is now allocated once and reused.
    // Single-threaded serve loop: every use site fully overwrites rows*.. entries it reads.
    CandRows cand;
    std::vector<int32_t> amax_ids;

    auto run_score = [&](const ParsedScore& sc, int slot) -> int {
        const double t0 = now_s();
        const int L = static_cast<int>(sc.ids.size());
        auto witness = [&](const char* outcome) {
            fprintf(stderr, "[ink-serve] SCORE witness: rid=%s len=%d topk=%d slot=%d ms=%.1f outcome=%s\n",
                    sc.req_id.c_str(), L, sc.topk, slot, (now_s() - t0) * 1000.0, outcome);
        };
        // Borrow the slot clean: reset it and drop every reuse handle the serve loop keeps
        // for it, so no later request can inherit state scored tokens left behind.
        backend.reset_slot(slot);
        reqs[slot].cached_prefix.clear();
        reqs[slot].prompt_ckpt_prefix.clear();
        reqs[slot].shared_prefix.clear();

        // Candidate rows carry kInkCandidates entries per row; the full-row fallback can
        // truncate host-side to the same declared keff, so k never changes mid-request.
        const bool cand_mode = cand_ok && backend.supports_candidates();
        const int k_avail = cand_mode ? InkBackend::kInkCandidates : V;
        const int keff = std::max(1, std::min(std::min(sc.topk, k_avail), V));
        proto("SCORE_BEGIN %s len=%d k=%d rows=%d cand=%d", sc.req_id.c_str(), L, keff, L, cand_mode ? 1 : 0);

        // Full-row fallback rows per forward: V x 4B per row is 0.8 MB at 200058, so the
        // logits scratch is capped around 25 MB. Candidate rows are 1 KB per row and use
        // the normal prefill chunk.
        // Candidate rows are additionally capped at 64 per forward: the metal runner's
        // b_logits buffer materializes at most min(max_batch, 64) rows (runner.h:739) and
        // the cand path has no >64 guard (dense path rejects at backend.mm:542). At the
        // default chunk 512 a single cand forward of rows 65-512 read uninitialized unified
        // memory — silent garbage until one row's bit pattern happened to be NaN and the
        // finite check fired (q50 SCORE_ERR nonfinite at row 189, 2026-12-01). Rows 64-188
        // of any cand+chunk512 SCORE run were never the model's outputs. Capping here keeps
        // every emitted row inside the materialized window regardless of client --chunk.
        int rows_per_step = cand_mode ? std::max(1, std::min(chunk_sz, 64)) : std::max(1, std::min(chunk_sz, 32));
        bool use_cand = cand_mode;
        std::vector<float> logits_scratch;
        std::vector<char> pack_ids(4 * (size_t)keff), pack_vals(4 * (size_t)keff);
        std::vector<int> kidx((size_t)keff);
        int emitted = 0;
        int pos = 0;
        while (pos < L) {
            const int take = std::min(rows_per_step, L - pos);
            StepBatch sb;
            for (int k = 0; k < take; ++k)
                sb.push(slot, pos + k, sc.ids[pos + k], /*logits=*/true);

            std::string ferr;
            bool fwd_ok = true;
            if (use_cand) {
                fwd_ok = backend.forward_batch_cand(sb, cand, ferr);
                if (!fwd_ok && cand.rows == 0 && pos == 0) {
                    // Nothing ran and nothing was consumed (the coalesced pass's first-use
                    // contract): degrade this request to full rows instead of failing it,
                    // and re-enter with the small full-row step BEFORE anything was fed.
                    use_cand = false;
                    rows_per_step = std::max(1, std::min(chunk_sz, 32));
                    continue;
                }
            }
            const float* full = nullptr;
            if (!use_cand) {
                logits_scratch.resize((size_t)take * V);
                fwd_ok = fwd_ok && backend.forward_batch(sb, logits_scratch.data(), nullptr, ferr);
                full = logits_scratch.data();
            }
            if (!fwd_ok) {
                if (backend.last_failure_is_kv_growth()) {
                    proto("SCORE_ERR %s kv_capacity", sc.req_id.c_str());
                    witness("kv_capacity");
                    return 0;
                }
                proto("ERR fatal GPU error: %s", ferr.c_str());
                witness("fatal");
                return 1;
            }
            const int n_rows = use_cand ? cand.rows : take;
            const int k_row = use_cand ? cand.k : V;
            for (int r = 0; r < n_rows; ++r) {
                const int nk = std::min(keff, k_row);
                if (use_cand) {
                    if (cand.finite[(size_t)r] == 0) {
                        proto("SCORE_ERR %s nonfinite", sc.req_id.c_str());
                        witness("nonfinite");
                        return 0;
                    }
                    std::memcpy(pack_ids.data(), cand.idx.data() + (size_t)r * InkBackend::kInkCandidates, 4 * (size_t)nk);
                    std::memcpy(pack_vals.data(), cand.val.data() + (size_t)r * InkBackend::kInkCandidates, 4 * (size_t)nk);
                } else {
                    const float* row = full + (size_t)r * V;
                    ink_top_k_ids(row, V, nk, kidx);
                    int32_t* pi = reinterpret_cast<int32_t*>(pack_ids.data());
                    float* pv = reinterpret_cast<float*>(pack_vals.data());
                    for (int j = 0; j < nk; ++j) {
                        pi[j] = kidx[(size_t)j];
                        pv[j] = row[kidx[(size_t)j]];
                    }
                }
                std::string line = "SK ";
                line += sc.req_id;
                line += ' ';
                line += std::to_string(pos + r);
                line += ' ';
                line += std::to_string(nk);
                line += ' ';
                line += b64_encode(pack_ids.data(), 4 * (size_t)nk);
                line += ' ';
                line += b64_encode(pack_vals.data(), 4 * (size_t)nk);
                proto_line(line);
            }
            pos += n_rows;
            emitted += n_rows;
            if (n_rows == 0) {
                // A backend that consumes nothing and reports no failure would spin forever.
                proto("SCORE_ERR %s no_progress", sc.req_id.c_str());
                witness("no_progress");
                return 0;
            }
        }
        proto("SCORE_DONE %s %d %.1f", sc.req_id.c_str(), emitted, (now_s() - t0) * 1000.0);
        witness("ok");
        return 0;
    };

    auto handle_line = [&](const std::string& line) -> bool {
        if (line.empty()) return true;
        if (line == "QUIT") { quit_requested = true; return false; }
        if (line == "HELLO") {
            proto("HELLO ok engine=strata-inkling-%s arch=inkling2_loop backend=%s max_ctx=%d parallel=%d",
                  cfg.version.c_str(), backend.backend_name(), eff_max_ctx, P);
            return true;
        }
        if (line == "STATS") {
            auto st = backend.stats();
            proto("STATS active_slots=%d max_slots=%d vram_experts=%zu ram_experts=%zu total_experts=%zu kv=%s expert_selections=%llu expert_misses=%llu pfx_hits=%zu pfx_misses=%zu pfx_saves=%zu pfx_evicts=%zu pfx_tokens_saved=%zu pfx_entries=%zu pfx_bytes=%zu copy_paths=%zu copy_offered=%zu copy_accepted=%zu ng_paths=%zu ng_offered=%zu ng_accepted=%zu",
                  st.active_slots, st.max_slots, st.vram_experts_loaded, st.ram_experts_loaded, st.total_experts,
                  st.kv_dtype == KvDtype::FP8_E4M3 ? "fp8" : "fp16",
                  (unsigned long long)st.expert_selections, (unsigned long long)st.expert_misses,
                  pfx_hits, pfx_misses, pfx_saves, pfx_evicts, pfx_tokens_saved,
                  pfx_entries.size(), pfx_bytes,
                  copy_paths, copy_offered, copy_accepted, ng_paths, ng_offered, ng_accepted);
            return true;
        }
        if (line == "STOP") {
            for (auto& rq : reqs) if (rq.active && rq.is_solo) rq.cancelled = true;
            return true;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            int s = std::atoi(line.c_str() + 6);
            if (s >= 0 && s < P && reqs[s].active) reqs[s].cancelled = true;
            return true;
        }
        if (line.rfind("CANCEL ", 0) == 0) {
            std::string rid = line.substr(7);
            auto it = req_id_to_slot.find(rid);
            if (it != req_id_to_slot.end() && reqs[it->second].active) reqs[it->second].cancelled = true;
            return true;
        }
        if (line.rfind("BYIELD ", 0) == 0) {
            // Interleaved continuous batching already prevents long-prompt head-of-line blocking!
            return true;
        }
        if (line.rfind("BCO ", 0) == 0) {
            // BCO <slot> <ids>: pre-register coalesced prompt read into free slot
            size_t sp = line.find(' ', 4);
            if (sp != std::string::npos) {
                int s = std::atoi(line.substr(4, sp - 4).c_str());
                std::vector<int32_t> cids;
                std::string cerr;
                if (s >= 0 && s < P && !reqs[s].active && parse_id_list(line.substr(sp + 1), cids, cerr)) {
                    backend.reset_slot(s);
                    reqs[s].cached_prefix.clear();
                    reqs[s].prompt_ckpt_prefix.clear();
                    reqs[s].shared_prefix.clear();
                    proto("BCOK %d %zu", s, cids.size());
                }
            }
            return true;
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("BGEN ", 0) == 0 || line.rfind("GENERATE ", 0) == 0) {
            ParsedGen pg;
            std::string perr;
            if (!parse_gen_cmd(line, pg, perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                int free_s = -1;
                for (int s = 0; s < P; ++s) if (!reqs[s].active) { free_s = s; break; }
                if (free_s < 0) {
                    pending_queue.push_back({line, now_s()});
                    proto("QUEUED %s %zu", pg.req_id.c_str(), pending_queue.size());
                    return true;
                }
                pg.slot = free_s;
            }
            if (pg.slot < 0 || pg.slot >= P) {
                proto("ERR BGEN: slot %d out of range 0..%d", pg.slot, P - 1);
                return true;
            }
            if (reqs[pg.slot].active) {
                if (pg.cmd == "BGEN") {
                    pending_queue.push_back({line, now_s()});
                    proto("QUEUED bgen%d %zu", pg.slot, pending_queue.size());
                    return true;
                }
                proto("ERR BGEN: slot %d is busy", pg.slot);
                return true;
            }
            if (!prepare_req(pg, reqs[pg.slot], perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                req_id_to_slot[pg.req_id] = pg.slot;
            } else if (pg.cmd == "BGEN" && pg.slot_read && pg.max_new > 0) {
                // Zero-HoL admission: immediately release server.py control lines so concurrent
                // HTTP requests 1..64 all prefill and decode together in the coalesced StepBatch!
                proto("DONE 0 %d 0.0 0.0 admit 0 0 %d", reqs[pg.slot].prompt_len, reqs[pg.slot].reused_tokens);
                proto("BADM %d 1", pg.slot);
                reqs[pg.slot].admitted = true;
            }
            return true;
        }
        if (line.rfind("SCORE ", 0) == 0 || line == "SCORE") {
            // Teacher-forced per-position top-K logits (the KLD drift gate's channel; see
            // ParsedScore for the wire contract). Never preempts for itself: queued like a
            // generation request until a slot frees, then scored synchronously. Queued lines
            // re-enter here through the admission drain unchanged.
            ParsedScore sc;
            std::string serr;
            if (!parse_score_cmd(line, sc, serr)) {
                proto("ERR %s", serr.c_str());
                return true;
            }
            if (vsl.active) {
                // SCORE needs full-vocab teacher-forced logits; the repacked unembed physically has only
                // the shortlist rows, so the full distribution does not exist anywhere in this process.
                // Explicit refusal per the design contract — score shortlist-mode drift gates on a
                // full-vocab engine instead (the crop never affects its measurements there).
                proto("SCORE_ERR %s shortlist_mode", sc.req_id.c_str());
                return true;
            }
            if (static_cast<int>(sc.ids.size()) >= eff_max_ctx) {
                proto("ERR SCORE: ids length out of range (1..%d)", eff_max_ctx - 1);
                return true;
            }
            int free_s = -1;
            for (int s = 0; s < P; ++s) if (!reqs[s].active) { free_s = s; break; }
            if (free_s < 0) {
                pending_queue.push_back({line, now_s()});
                proto("QUEUED %s %zu", sc.req_id.c_str(), pending_queue.size());
                return true;
            }
            if (run_score(sc, free_s) != 0) {
                quit_requested = true;
                return false;
            }
            return true;
        }
        proto("ERR unknown command");
        return true;
    };

    // Main continuous batching event loop!
    StepBatch batch;
    std::vector<float> merged_img_embeds;
    std::vector<int> logit_slots;
    std::vector<float> logits_buf;
    // PassComposer compositor seam (INK_PASS_COMPOSER=1, default off). Values are
    // exactly as written: =0 or unset keeps the pre-seam dispatch bitwise.
    static const bool pass_composer = [] {
        const char* e = std::getenv("INK_PASS_COMPOSER");
        return e && e[0] != '0';
    }();
    if (pass_composer) {
        fprintf(stderr, "PassComposer witness: enabled (compositor dispatch, byte-equivalent extraction)\n");
    }
    // INK_SPEC_PACK_REPAIR=1 (default off): pack the per-slot dsp_ctx repair forwards of one
    // merged-verify consumption round into ONE multi-row forward_batch_argmax instead of the
    // serial dense M=1 forward + host argmax per slot. Design inputs: dflash2v2-static-audits.md
    // section 1(c). Relationship with INK_SPEC_DEFER_REPAIR: defer ELIMINATES the repair forward
    // (next cycle's row0 re-feeds the correction token), packing COMPRESSES the repair forwards
    // that remain — defer wins when both are set (there is no repair left to pack), and the two
    // experiments must never be A/B-compared as alternatives to each other: packing's baseline is
    // the serial repair, defer's baseline is the same serial repair.
    const bool pack_repair = ink_env_on("INK_SPEC_PACK_REPAIR");
    if (pack_repair) {
        fprintf(stderr, "[pack-repair] witness: INK_SPEC_PACK_REPAIR enabled (multi-row argmax repair packing)\n");
    }

    // ---- PassComposer (CB-server v2 cut 1): the scheduling if-chain as explicit pass priority ----
    //
    // What this is: a pure reorganization of the dispatch that already existed. Every pass keeps
    // its original row construction, forward call sequence, consumption order and protocol output
    // byte-for-byte; what changes is only WHERE the scheduling decision lives. The old if-chain
    // (sections 2/2c/3) is now:
    //
    //   1. solo_spec_gate()          -- verbatim ex-section-2 gate predicate
    //   2. run_solo_spec_pass()      -- fused tree step, then chain-draft verify fallback
    //   3. run_merged_verify_pass()  -- multi-slot merged chain verify (INK_SPEC_BATCH default on)
    //   4. compose_coalesced_rows()  -- decode rows first, prefill chunks fill the token budget
    //   5. run_coalesced_pass()      -- the always-available fallback pass
    //
    // Dispatch order at the bottom of the loop IS the unified priority function for cut 1:
    // SoloSpec > MergedVerify > Coalesced, first viable pass wins, one iteration = the passes
    // that actually ran. Because a pass can be non-viable only AFTER doing host-visible work
    // (a draft that yields zero chains, a tree step that emits nothing), the pass boundary is
    // not the loop iteration: executors return FallThrough and the next candidate runs in the
    // same iteration, exactly as the if-chain did.
    //
    // Known couplings that row-unification must respect (documented, not yet solved):
    //   - The fused tree step (dspark_spec_step_greedy/copy_spec_step_greedy) is not row-based
    //     at all: it is one backend call that internally drafts AND verifies. It can never share
    //     a weight streaming with other rows in this form.
    //   - Chain rows do not exist before the per-slot dspark_draft calls run, so "collect verify
    //     rows" is inseparable from drafting; drafting order is part of the scheduling contract.
    //   - Consumption performs backend calls mid-stream: rollback_slot + a single-row repair
    //     forward_batch fire between token emissions of a partial accept. A future unified pass
    //     must either defer repairs or accept them as inter-pass traffic.
    //   - Passes are mutually exclusive per token position: a merged verify advances cur_pos past
    //     the accepted chain, so those slots must NOT also contribute decode rows to a coalesced
    //     pass over the same positions. This is why cut 1 is a priority chain, not a row merge.
    //   - any_emitted=false after merged verify (all chains nonfinite at row 0) falls through to
    //     the coalesced pass in the SAME iteration; the fall-through rule is part of the contract.
    //
    // PassStatus: Consumed = the pass ran and owns the rest of the iteration (old `continue`),
    // FallThrough = the pass produced nothing and the next candidate may run in this iteration,
    // Fatal = old `return 1` (fatal GPU error).
    enum class PassStatus { Consumed, FallThrough, Fatal };

    // ---- PassComposer cut 3: the row budget becomes one explicit shared object ----
    //
    // What this is: the budget arithmetic that used to be improvised inside each pass
    // (chain depth tiers inside merged verify, token_budget inside the coalesced pass,
    // a replicated vmerge_budget inside the prefill-merge experiment) is named once here
    // and consumed by every pass kind:
    //
    //   verify_row_cap  (INK_VERIFY_ROW_CAP, default 16, 0 = uncapped): hard ceiling on
    //       verify rows per pass, from the design doc's cost model (verify rows carry
    //       expert scatter, ~15ms marginal/row at M>=4 on M1 Max). SoloSpec clamps its
    //       chain depth to the cap; MergedVerify allocates chain depth per slot as a
    //       fair share of the cap (see below). The cap is per-pass and per-verify-row
    //       (the design draft's "<=16 rows/slot" note is subsumed: a slot can never
    //       exceed its fair share). Default-tiers traffic (<=8 drafting slots) never
    //       binds, so the cap changes nothing for existing schedules.
    //   Chain-depth allocation under the cap (merged verify): depth = min(tier depth,
    //       floor(cap / n_eligible) - 1). When even depth-1 chains do not fit every
    //       eligible slot, slots at the rotation tail skip drafting this pass and a
    //       per-server cursor rotates the serving order so no slot starves. Depth is
    //       NEVER bumped above the tier value: the tiers are the quality/knob contract,
    //       the cap only ever reduces. Chain depth is scheduling-only (spec verify
    //       accepts the longest matching prefix + one bonus token), so any allocation
    //       yields the same greedy stream — only throughput distribution changes.
    //   Prefill rows in a merged-verify pass do NOT deduct verify rows: the design
    //       pseudocode's single-pass deduction presumes the unified row pass (cut 3 in
    //       the original table = verify+prefill in ONE forward), which the priority-chain
    //       architecture deliberately has not merged. Cross-kind deduction is therefore
    //       opt-in (INK_VMERGE_DEDUCT=1) and off by default — see the cut-3 report.
    //   prefill_base = max(chunk_sz, n_active): the one total row budget, consumed by
    //       the coalesced pass (decode rows first, then fill) and — unchanged in value —
    //       by the vmerge experiment. prefill_cap clamps it whenever verify rows are
    //       being served in the same pass.
    //   INK_ROWBUDGET_LOG=1: per-pass stderr telemetry (slot/depth/row allocation).
    //
    // What it is NOT: no row merge across pass kinds (position-exclusivity unchanged),
    // no change to any default numeric policy, no device-side anything.
    static const int verify_row_cap = [] {
        const char* e = std::getenv("INK_VERIFY_ROW_CAP");
        return e ? std::max(0, std::atoi(e)) : 16;
    }();
    static const bool rowbudget_log = ink_env_on("INK_ROWBUDGET_LOG");
    static const bool vmerge_deduct = ink_env_on("INK_VMERGE_DEDUCT");
    // INK_SPEC_EMAK=1 (wave30): acceptance-EMA adaptive chain depth, the Bergach 2611.29092 §IV.D
    // mechanism ported to the chain-verify scheduler. On Inkling-2-Mini, fixed k=7 speeds up code
    // but REGRESSES prose (25.78 -> 22.90 tok/s); adapting k in {2,3,5,7} by the running acceptance
    // EMA removes the regression entirely (prose 26.15, code 28.61). Verified mechanism, port not
    // exploration. When enabled:
    //   - each slot keeps an EMA of its per-pass draft acceptance ratio (drafts accepted / drafts
    //     offered within one chain-verify pass; both fused tree and copy steps excluded — they
    //     carry no chain depth to adapt);
    //   - cold slots (fewer than warmup observations) keep the tier/env default depth;
    //   - warm slots replace the tier depth by their EMA tier: ema < c2 -> 2, < c3 -> 3,
    //     < c5 -> 5, else 7. The shared verify-row fair-share cap (and, when INK_SPEC_ND is
    //     explicit, that override) still ceilings the result — the budget contract never loosens;
    //   - default off: every depth decision and every counter is bitwise identical to pre-EMAK.
    // Env: INK_SPEC_EMA_ALPHA (default 0.3), INK_SPEC_EMA_WARMUP passes (default 8),
    // INK_SPEC_EMA_CUTS=c2,c3,c5 (default 0.25,0.45,0.65 — the same cut ordering as the tiers).
    struct EmakCfg {
        bool on = false;
        double alpha = 0.3;
        int warmup = 8;
        double c2 = 0.25, c3 = 0.45, c5 = 0.65;
    };
    static const EmakCfg emak_cfg = [] {
        EmakCfg k;
        const char* sw = std::getenv("INK_SPEC_EMAK");
        // D-cut retirement (q37 verdict, spec §6): the two adaptive-depth mechanisms must
        // never stack — both adapt depth and their signals conflict. When INK_SPEC_DCUT is
        // enabled EMAK cedes ALL depth decisions (and stops consuming acceptance observations,
        // so a later D-cut-off process starts cold, not mis-warmed).
        const char* dsw = std::getenv("INK_SPEC_DCUT");
        const bool dcut_active = dsw && dsw[0] != '0';
        k.on = sw && sw[0] != '0' && !dcut_active;   // INK_SPEC_EMAK=1 enables; =0 (or unset) keeps pre-EMAK behavior bitwise
        if (const char* e = std::getenv("INK_SPEC_EMA_ALPHA")) k.alpha = std::atof(e);
        if (const char* e = std::getenv("INK_SPEC_EMA_WARMUP")) k.warmup = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("INK_SPEC_EMA_CUTS")) {
            double cuts[3] = {k.c2, k.c3, k.c5};
            std::string v(e);
            size_t pos = 0;
            int idx = 0;
            while (pos < v.size() && idx < 3) {
                size_t comma = v.find(',', pos);
                cuts[idx++] = std::atof(v.substr(pos, comma == std::string::npos ? comma : comma - pos).c_str());
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            k.c2 = cuts[0]; k.c3 = cuts[1]; k.c5 = cuts[2];
        }
        return k;
    }();
    if (emak_cfg.on) {
        fprintf(stderr, "EMAK witness: enabled alpha=%.3g warmup=%d cuts=%.3g,%.3g,%.3g tiers=2,3,5,7\n",
                emak_cfg.alpha, emak_cfg.warmup, emak_cfg.c2, emak_cfg.c3, emak_cfg.c5);
    }
    // One observation per chain-verify pass: ratio = drafts accepted / drafts offered in THIS pass.
    // Seed the EMA with the first observation; decay alpha afterwards.
    auto emak_update = [&](ActiveReq& rq, int accepted_drafts, int nd) {
        if (!emak_cfg.on || nd < 1) return;
        const double ratio = static_cast<double>(accepted_drafts) / nd;
        rq.emak_acc = (rq.emak_acc < 0.0) ? ratio
                     : emak_cfg.alpha * ratio + (1.0 - emak_cfg.alpha) * rq.emak_acc;
        ++rq.emak_obs;
    };
    // Warm-slot depth, or 0 when the tier default still owns the decision (cold or disabled).
    auto emak_depth = [&](const ActiveReq& rq) -> int {
        if (!emak_cfg.on || rq.emak_obs < emak_cfg.warmup || rq.emak_acc < 0.0) return 0;
        const double e = rq.emak_acc;
        return (e < emak_cfg.c2) ? 2 : (e < emak_cfg.c3) ? 3 : (e < emak_cfg.c5) ? 5 : 7;
    };

    // INK_SPEC_DCUT=1 (dcut-port-spec.md, pre-registered 2026-12-01): cost-benefit online verify
    // depth. Port of nanoattention dflash2.zig DCutState (lines 177-274, Zeno-verified anchor):
    //   - selectVerifyLen: r* = argmax_r util[r-1] / (draft_ms + verify_ms[r-1]), where
    //     util[r-1] = 1 + sum_{k<r} surv[k] and surv[k] = surv[k-1] * c_{k-1}^gamma. The leading
    //     1 is the trunk-produced token every verify yields regardless of depth, so depth 0 is
    //     never attractive — the chain cap itself bounds r*.
    //   - observe: verify_ms EMA (alpha 0.25) with the bilateral monotone clamp (0.15 ms row
    //     spacing, forward AND backward — dropping one direction degenerates the table, Zeno
    //     warning); first measurement extrapolates the whole table through default_verify_ratios.
    //   - gamma calibration: forward-simulated predicted accepts vs measured,
    //     gamma <- gamma * exp(0.08 * err), clamped to [0.25, 4].
    //   - c_k = sigmoid((margin_k - 13.0) / 8.5) — the offline verrow fit (canonical-evidence.md,
    //     calibration error 0.0001). INK_SPEC_DCUT_CONST=1 replaces the margins with the
    //     per-position acceptance means {0.624, 0.585, 0.655, 0.681, 0.75 tail} (scheme C
    //     fallback leg; loses the per-chain discriminative power the offline replay proved).
    // Depth is scheduling-only: greedy output is bitwise identical at every depth, only the
    // acceptance/throughput distribution changes. Default off; off means every depth decision
    // and counter is bitwise identical to pre-D-cut.
    struct DCutState {
        bool initialized = false;
        double draft_ms = 3.9;
        double verify_ms[8];
        double gamma = 1.0;
        int cycles = 0;          // chain-verify passes observed under D-cut
        int slow_streak = 0;     // consecutive cycles whose realized cost/token beat the
                                 // counterfactual fixed-depth cost (the auto-disable counter)
        bool disabled = false;   // auto-disabled: fixed depth resumes (shouldDisableD2Gate pattern)
        DCutState() {
            for (int i = 0; i < 8; ++i) verify_ms[i] = 30.4 * kDCutVerifyRatios[i];
        }
        // r* in [1, max_len]; confs[j] is the acceptance confidence of chain step j+1's token.
        int select(const float* confs, int n_confs, int max_len) const {
            if (max_len <= 1) return max_len;
            double surv[8] = {}, util[8] = {};
            surv[0] = 1.0;
            util[0] = 1.0;
            for (int k = 1; k < max_len; ++k) {
                const double c_raw = (k - 1 < n_confs) ? (double)confs[k - 1] : 0.0;
                const double c = std::min(1.0, std::max(1e-6, c_raw));
                surv[k] = surv[k - 1] * std::pow(c, gamma);
                util[k] = util[k - 1] + surv[k];
            }
            int best_r = max_len;
            double best_tp = -1.0;
            for (int r = 1; r <= max_len; ++r) {
                const int idx = r - 1;
                const double cost = std::max(1e-3, draft_ms + verify_ms[idx]);
                const double tp = util[idx] / cost;
                if (tp > best_tp) { best_tp = tp; best_r = r; }
            }
            return best_r;
        }
        // Counterfactual fixed-depth throughput estimate in tok/ms, for the auto-disable
        // comparison: same confidence input, chain run at max_len as before D-cut.
        double fixed_tp(const float* confs, int n_confs, int max_len) const {
            if (max_len < 1) return 0.0;
            double surv = 1.0, util = 1.0;
            for (int k = 1; k < max_len; ++k) {
                const double c_raw = (k - 1 < n_confs) ? (double)confs[k - 1] : 0.0;
                const double c = std::min(1.0, std::max(1e-6, c_raw));
                surv *= std::pow(c, gamma);
                util += surv;
            }
            return util / std::max(1e-3, draft_ms + verify_ms[max_len - 1]);
        }
        void observe(double draft_ms_obs, int verify_r, double verify_ms_obs,
                     const float* confs, int n_confs, int acc, int max_len) {
            if (verify_r < 1 || verify_r > 8) return;
            const int r_idx = verify_r - 1;
            if (!initialized) {
                initialized = true;
                if (draft_ms_obs > 0.1 && draft_ms_obs < 1000.0) draft_ms = draft_ms_obs;
                const double r_ref = kDCutVerifyRatios[r_idx];
                if (verify_ms_obs > 0.5 && verify_ms_obs < 5000.0) {
                    for (int j = 0; j < std::min(max_len, 8); ++j)
                        verify_ms[j] = std::max(0.5, verify_ms_obs * (kDCutVerifyRatios[j] / r_ref));
                }
            } else {
                const double alpha = 0.25;
                if (draft_ms_obs > 0.1 && draft_ms_obs < 1000.0)
                    draft_ms = (1.0 - alpha) * draft_ms + alpha * draft_ms_obs;
                if (verify_ms_obs > 0.5 && verify_ms_obs < 5000.0) {
                    verify_ms[r_idx] = (1.0 - alpha) * verify_ms[r_idx] + alpha * verify_ms_obs;
                    for (int j = r_idx + 1; j < 8; ++j)
                        if (verify_ms[j] < verify_ms[j - 1] + 0.15) verify_ms[j] = verify_ms[j - 1] + 0.15;
                    for (int j = r_idx; j > 0; --j)
                        if (verify_ms[j - 1] > verify_ms[j] - 0.15) verify_ms[j - 1] = std::max(0.5, verify_ms[j] - 0.15);
                }
            }
            // gamma calibration only on windows that ended in a rejection inside the chain:
            // full-accept windows carry no negative evidence (zig: verify_r > 1 and acc + 1 <= verify_r).
            if (verify_r > 1 && acc + 1 <= verify_r) {
                double s = 1.0, pred = 0.0;
                for (int k = 0; k + 1 < verify_r && k < n_confs; ++k) {
                    const double c = std::min(1.0, std::max(1e-6, (double)confs[k]));
                    s *= std::pow(c, gamma);
                    pred += s;
                }
                const double err = std::min(1.0, std::max(-1.0, (pred - (double)acc) / (double)(verify_r - 1)));
                gamma = std::min(4.0, std::max(0.25, gamma * std::exp(0.08 * err)));
            }
        }
    };
    static const bool dcut_on = [] {
        const char* e = std::getenv("INK_SPEC_DCUT");
        return e && e[0] != '0';
    }();
    static const bool dcut_const = ink_env_on("INK_SPEC_DCUT_CONST");
    // Offline per-position acceptance means, verrow-base replay (canonical-evidence.md 2026-12-01):
    // p(0..3) measured; positions 4+ extrapolate the rising tail at 0.75 (scheme C fallback only).
    static const float dcut_const_confs[8] = {0.624f, 0.585f, 0.655f, 0.681f, 0.75f, 0.75f, 0.75f, 0.75f};
    DCutState dcut;
    if (dcut_on) {
        fprintf(stderr, "dcut witness: enabled gamma=%.2f conf=%s\n", dcut.gamma,
                dcut_const ? "const-fallback" : "margin");
    }
    // margin -> acceptance confidence: the offline sigmoid fit (mu=13.0, s=8.5).
    auto dcut_c_from_margin = [](double margin) -> float {
        return (float)(1.0 / (1.0 + std::exp(-(margin - 13.0) / 8.5)));
    };
    // Rotation cursor for verify-cap oversubscription (per-server, like spec_multi's
    // rr_cursor). Only advances when the cap actually truncates the slot set.
    int vsub_cursor = 0;
    // INK_SPEC_BATCH_PREFILL alternation credit: set when a merged-verify pass consumes
    // while a prefill is outstanding, consumed by the next iteration's composition
    // (cross-iteration state — must NOT live in the loop body).
    bool sbp_yield_pending = false;

    // cut-3 shared fill: distribute prompt rows of prefilling slots across the batch,
    // round-robin with budget/min_slot_chunk concentration. `decode_pass` marks the
    // prompt-final row as a logits row (the coalesced decode contract); the vmerge
    // experiment never feeds the final row (its logits belong to the coalesced pass),
    // so for decode_pass=false the fill stops one token short of prompt_len.
    // Boundary caps (ckpt_at / pin / pxc_next) are identical for both call sites.
    auto fill_prefill_rows = [&](int budget, bool decode_pass, std::vector<int>& fed_out) {
        if (budget <= 0) return;
        std::vector<int> pf_slots;
        for (int s = 0; s < P; ++s) if (reqs[s].active && reqs[s].prefill_pos < reqs[s].prompt_len) pf_slots.push_back(s);
        if (pf_slots.empty()) return;
        int per_slot = std::max(1, budget / static_cast<int>(pf_slots.size()));
        if (min_slot_chunk > 0 && per_slot < min_slot_chunk) {
            // Burst of prompts: serve only as many slots as the budget fills with at least
            // min_slot_chunk tokens each, oldest request first (the rest wait a later step).
            const int n_take = std::max(1, budget / min_slot_chunk);
            if (static_cast<int>(pf_slots.size()) > n_take) {
                std::stable_sort(pf_slots.begin(), pf_slots.end(),
                                 [&](int a, int b) { return reqs[a].t_start < reqs[b].t_start; });
                pf_slots.resize(n_take);
            }
            per_slot = std::max(1, budget / static_cast<int>(pf_slots.size()));
        }
        for (int s : pf_slots) {
            auto& rq = reqs[s];
            const int rem = rq.prompt_len - rq.prefill_pos;
            int take = std::min(decode_pass ? rem : rem - 1, per_slot);
            // #6627: Pause 1 token before prompt_len so we save the exact prompt-end checkpoint at prompt_len - 1!
            if (rq.ckpt_pending && rq.prefill_pos < rq.ckpt_at && rq.prefill_pos + take > rq.ckpt_at) {
                take = rq.ckpt_at - rq.prefill_pos;
            }
            if (rq.shared_pending && rq.prefill_pos < rq.pin) {
                take = std::min(take, rq.pin - rq.prefill_pos);
            }
            if (rq.pxc_next > 0 && rq.prefill_pos < rq.pxc_next && rq.prefill_pos + take > rq.pxc_next) {
                take = rq.pxc_next - rq.prefill_pos;
            }
            if (take <= 0) continue;
            const int img_base = static_cast<int>(merged_img_embeds.size()) / c.hidden;
            if (!rq.img_embeds.empty()) {
                merged_img_embeds.insert(merged_img_embeds.end(), rq.img_embeds.begin(), rq.img_embeds.end());
            }
            for (int k = 0; k < take; ++k) {
                const int p_i = rq.prefill_pos + k;
                const bool is_last = decode_pass && (p_i == rq.prompt_len - 1);
                int img_idx = (rq.prompt_img_idx[p_i] >= 0) ? (img_base + rq.prompt_img_idx[p_i]) : -1;
                batch.push(s, p_i, rq.prompt_ids[p_i], is_last, img_idx);
                if (is_last) logit_slots.push_back(s);
            }
            fed_out[s] = take;
        }
    };

    // cut-3 shared consume: the prefill-progress update that vmerge replicated from the
    // coalesced pass — cached_prefix growth, prefill_pos/cur_pos advance, pin/ckpt/pxc
    // checkpoints, PP lines. One copy now; ms is the pass time both sites attribute.
    auto consume_prefill_rows = [&](const std::vector<int>& fed, double ms) {
        for (int s = 0; s < P; ++s) {
            if (fed[s] <= 0) continue;
            auto& rq = reqs[s];
            for (int k = 0; k < fed[s]; ++k) rq.cached_prefix.push_back(rq.prompt_ids[rq.prefill_pos + k]);
            rq.prefill_pos += fed[s];
            rq.cur_pos = rq.prefill_pos;
            rq.prompt_ms += ms;
            if (rq.shared_pending && rq.prefill_pos == rq.pin) {
                rq.shared_pending = false;
                rq.shared_prefix.clear();
                if (backend.save_shared_checkpoint(rq.slot, rq.pin)) {
                    rq.shared_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + rq.pin);
                }
            }
            if (rq.ckpt_pending && rq.prefill_pos == rq.ckpt_at) {
                rq.ckpt_pending = false;
                if (backend.save_prompt_checkpoint(rq.slot, rq.prefill_pos)) {
                    rq.prompt_ckpt_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + rq.prefill_pos);
                }
            }
            if (rq.pxc_next > 0 && rq.prefill_pos == rq.pxc_next && rq.prefill_pos < rq.prompt_len) {
                std::vector<uint8_t> blob;
                if (backend.export_prompt_state(rq.slot, rq.prefill_pos, blob)) {
                    pfx_store(rq.prefill_pos, rq.prompt_ids, std::move(blob));
                }
                rq.pxc_next += pfx_block;
            }
            if (rq.is_solo || !rq.admitted) {
                const double ppts = ms > 0.0 ? (fed[s] * 1000.0 / ms) : 0.0;
                proto("PP %d %d %.1f %.1f", rq.prefill_pos, rq.prompt_len, rq.prompt_ms, ppts);
            }
        }
    };

    while (true) {
        // 1. Drain all queued stdin commands without blocking while any slot is active
        bool any_active = false;
        for (const auto& rq : reqs) if (rq.active) { any_active = true; break; }

        std::string line;
        if (!any_active) {
            if (quit_requested) break;
            // Never block on stdin while the admission queue is non-empty: queued
            // requests must be re-examined every pass (slots may have freed since
            // the line that queued them). Blocking here deadlocks the degenerate
            // case where every slot finished before the queued line was drained.
            if (pending_queue.empty()) {
                if (!in.wait_next(line)) break;
            } else if (!in.poll(line)) {
                line.clear();
            }
            handle_line(line);
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        } else {
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        }

        // Handle cancellations immediately
        for (auto& rq : reqs) {
            if (rq.active && rq.cancelled) finish_req(rq, "cancel");
        }

        // Admit queued requests into free slots, preempting the newest PREFILLING slot
        // when the queue is waiting and every slot is busy. The victim's progress is
        // rescued into the prefix cache when it sits on a block boundary or is worth
        // a fresh export (any position: export state at cur_pos - restore needs the
        // tokens to match, which the re-admitted identical prompt guarantees).
        while (!pending_queue.empty()) {
            int free_s = -1;
            for (int s = 0; s < P; ++s) if (!reqs[s].active) { free_s = s; break; }
            // A rescued victim at the head of the queue must not trigger preemption:
            // it rejoins ahead of newer arrivals by FIFO accident, and letting it
            // preempt recreates the ping-pong this design exists to break. It is
            // guaranteed a slot soon regardless — the prefilling requests ahead of
            // it all finish.
            if (free_s < 0 && preempt_on && !pending_queue.front().rescued) {
                int victim = -1;
                double newest = 0.0;
                for (int s = 0; s < P; ++s) {
                    const auto& rq = reqs[s];
                    if (rq.active && rq.prefill_pos < rq.prompt_len && rq.t_start >= newest) {
                        victim = s;
                        newest = rq.t_start;
                    }
                }
                if (victim >= 0) {
                    auto& vq = reqs[victim];
                    bool rescued_state = false;
                    if (vq.cur_pos > 0 && vq.img_embeds.empty()) {
                        std::vector<uint8_t> blob;
                        if (backend.export_prompt_state(vq.slot, vq.cur_pos, blob)) {
                            pfx_store(vq.cur_pos, vq.prompt_ids, std::move(blob));
                            ++preempt_rescued;
                            rescued_state = true;
                        }
                    }
                    proto("PREEMPT %d pos=%d/%d rescued=%d", victim, vq.cur_pos, vq.prompt_len, rescued_state ? 1 : 0);
                    // requeue as GENERATE/GEN (slot-free): a slot-pinned BGEN victim whose
                    // original slot is taken by the admitted request would livelock otherwise.
                    std::string reline = (vq.is_ext_gen || !vq.is_solo ? "GENERATE " + (vq.is_ext_gen ? vq.req_id : "preempt" + std::to_string(vq.slot)) : "GEN") +
                        " " + std::to_string(vq.max_new) + " ";
                    for (size_t ti = 0; ti < vq.prompt_ids.size(); ++ti) {
                        reline += std::to_string(vq.prompt_ids[ti]);
                        if (ti + 1 < vq.prompt_ids.size()) reline += ',';
                    }
                    finish_req(vq, "preempted");
                    // Requeue the victim at the BACK, behind the queue jumper. Front-requeue
                    // livelocks: the victim re-admits into the slot it just vacated before the
                    // waiting request is popped, so the jumper never gets in. Back-requeue is
                    // still FIFO-fair here because the victim only loses to requests that were
                    // already queued ahead of it; a steady stream of new arrivals can starve it
                    // (accepted for now, aging is a follow-up).
                    pending_queue.push_back({reline, now_s(), true});
                    ++preempt_count;
                    free_s = victim;
                }
            }
            if (free_s < 0) break;
            PendingReq pr = pending_queue.front();
            pending_queue.pop_front();  // O(1) with deque
            handle_line(pr.line);
        }

        // Count active slots
        int n_active = 0;
        int sole_slot = -1;
        for (int s = 0; s < P; ++s) {
            if (reqs[s].active) { ++n_active; sole_slot = s; }
        }
        if (n_active == 0) {
            if (quit_requested || in.is_eof()) break;
            continue;
        }

        // 2. Fast-path: Single-stream DSpark Adaptive Beam Tree (greedy) / Block-8 Rejection Sampling (temperature >= 0) (#6633)!
        // Multi-slot speculation: while >1 slot is decoding, hand out spec steps round-robin so every
        // stream keeps its drafter. Was opt-in; on a bandwidth-bound trunk the verify pass amortizes
        // like any batch row and concurrency without it drops every request to plain decode speed.
        // Measured on M1 Max 3-concurrent greedy: 14.3 -> 25 tok/s/request with byte-identical output.
        // Multi-slot merged verify (section 2c below): default on. When enabled it replaces
        // round-robin single-slot spec while n_active > 1 — one forward verifies every chain.
        static const bool spec_batch = [] {
            const char* e = std::getenv("INK_SPEC_BATCH");
            return !e || e[0] != '0';
        }();
        static const bool spec_multi = [] {
            const char* e = std::getenv("INK_SPEC_MULTI");
            return !e || e[0] != '0';
        }() && !spec_batch;
        auto spec_slot_ok = [&](int s) -> bool {
            return reqs[s].active && reqs[s].prefill_pos >= reqs[s].prompt_len &&
                   reqs[s].generated + 2 <= reqs[s].max_new &&
                   reqs[s].cur_pos + 8 < eff_max_ctx;
        };
        int spec_target = sole_slot;
        if (spec_multi && n_active > 1) {
            // Round-robin across spec-eligible slots so concurrent streams each get
            // speculative steps in turn; their verify passes batch naturally.
            static int rr_cursor = 0;
            spec_target = -1;
            for (int k = 0; k < P; ++k) {
                const int s = (rr_cursor + k) % P;
                if (spec_slot_ok(s)) { spec_target = s; rr_cursor = (s + 1) % P; break; }
            }
        }
        // PassComposer gate predicate: the ex-section-2 gate expression, verbatim (same operand
        // order, same short-circuit side effects, evaluated exactly once per dispatch).
        auto solo_spec_gate = [&]() -> bool {
            return (use_dspark || (std::getenv("INK_DFLASH_FD") && reqs[sole_slot].s.greedy() && !reqs[sole_slot].s.penalties() && reqs[sole_slot].s.hold_budget==0)) && (n_active == 1 ? (spec_slot_ok(sole_slot)) : (spec_multi && spec_target >= 0)) &&
            !(n_active == 1 && backend.draft_plain_now(reqs[sole_slot].cur_pos)) &&   // upstream 50d9661d2: a plain step skips the whole drafting block
            !(spec_adapt && (reqs[spec_target >= 0 ? spec_target : sole_slot].gov_plain_left > 0 || reqs[spec_target >= 0 ? spec_target : sole_slot].gov_calib_left > 0));
        };

        // ---- INK_SPEC_PACK_REPAIR: packed multi-row dsp_ctx repair (dflash2v2-static-audits.md 1(c)) ----
        // One repair demand = one slot's rejected-row correction feed (capture_taps on) whose
        // continuation token is emitted after the forward. Pack mode collects every demand of the
        // consumption round and forwards them in ONE multi-row fused-argmax batch; the greedy-only
        // rows that cannot use the fused path, and every row when the env is off or the backend
        // lacks forward_batch_argmax, keep the pre-existing dense M=1 forward + host argmax shape.
        // Ring-capture boundary (audits 1(c)6): the packed repair batch must never be captured as a
        // verify composition — it is safe by construction (multi-slot rows are never same-slot, the
        // armed bits of its slots were consumed by the verify batch itself, and M=1 repair batches
        // hit the capture_verify_ring early return). Do NOT add snapshot_slot arming before repair:
        // a re-armed slot would make the repair batch a false verify composition and poison the
        // next cycle's rollback.
        struct RepairRow {
            int row;           // index into the caller's per-slot bookkeeping array
            int slot;          // slot being repaired
            int32_t pos;       // feed position (rollback-advanced: pre-round cur_pos + accepted)
            int32_t in_tok;    // the correction input fed at (rollback-advanced position)
            int32_t out_tok;   // continuation token, valid only when fired
            bool fired = false;
            bool handled = false;  // processed (packed or dense, success or not): never re-run
            bool packable;     // rq.s.greedy() && !rq.s.penalties()
        };
        static const bool pack_repair_trace = ink_env_on("INK_PACK_REPAIR_TRACE");
        auto run_repair_rows = [&](std::vector<RepairRow>& rows) {
            if (rows.empty()) return;
            const int n = (int)rows.size();
            // Dense per-row forward: the pre-packing shape, verbatim. Deliberate failure semantics
            // (unchanged from pre-packing): a failed forward emits nothing but still feeds the
            // correction input, so positions advance and the stream continues one token shorter;
            // pack mode adds the stderr witness line the pre-packing code never had.
            auto dense_row = [&](int ri) {
                RepairRow& rr = rows[(size_t)ri];
                StepBatch rb;
                rb.capture_taps = true;   // same capture contract as the pre-packing repair forward
                rb.push(rr.slot, rr.pos, rr.in_tok, true);
                std::string rerr;
                std::vector<float> rlg((size_t)V);
                if (backend.forward_batch(rb, rlg.data(), nullptr, rerr)) {
                    // The repair forward's logits are the true next-token distribution at
                    // pos+1 — the continuation MUST be drawn from it with the request's own
                    // sampling options, not argmaxed. Plain argmax is exact for greedy rows
                    // (sample_logits greedy branch reduces to the same scan) but was a real
                    // distribution bias for non-greedy rows: the emitted continuation of a
                    // partial accept was the mode instead of a sample (pre-existing bug,
                    // surfaced by the INK_SPEC_SAMPLED audit — penalties rows are excluded
                    // from merged verify but can reach this path in solo chains).
                    // sample_logits applies penalties/history identically to the baseline
                    // sampling path; rq.hist already carries every emitted token including
                    // the correction, so the penalty view is the correct one.
                    auto& rrq = reqs[rr.slot];
                    const int32_t best = sample_logits(rlg.data(), V, rrq.s, rrq.hist, rrq.rng, nullptr, &vsl);
                    rr.out_tok = best;
                    rr.fired = true;
                } else if (pack_repair) {
                    fprintf(stderr, "[pack-repair] dense fallback forward failed slot-row=%d: %s\n", rr.row, rerr.c_str());
                }
                rr.handled = true;
            };
            if (pack_repair && backend.supports_greedy_argmax()) {
                std::vector<int> pack_idx;
                for (int i = 0; i < n; ++i) if (rows[(size_t)i].packable) pack_idx.push_back(i);
                if (!pack_idx.empty()) {
                    StepBatch pb;
                    pb.capture_taps = true;
                    for (int i : pack_idx)
                        pb.push(rows[(size_t)i].slot, rows[(size_t)i].pos, rows[(size_t)i].in_tok, true);
                    std::vector<int32_t> amax;
                    std::string perr;
                    if (pack_repair_trace) {
                        fprintf(stderr, "[pack-repair] rows=%d", (int)pack_idx.size());
                        for (int i : pack_idx) fprintf(stderr, " s%d", rows[(size_t)i].slot);
                        fprintf(stderr, "\n");
                    }
                    if (backend.forward_batch_argmax(pb, amax, perr) && (int)amax.size() == (int)pack_idx.size()) {
                        for (size_t k = 0; k < pack_idx.size(); ++k) {
                            RepairRow& rr = rows[(size_t)pack_idx[k]];
                            // out ids are already ORIGINAL token ids (backend maps the crop space);
                            // -1 is the nonfinite-row marker: fall back to the dense shape, which is
                            // exactly what the pre-packing code did with such a row (emit best=0).
                            if (amax[k] >= 0) {
                                rr.out_tok = amax[k];
                                rr.fired = true;
                                rr.handled = true;
                            } else {
                                dense_row(pack_idx[k]);
                            }
                        }
                    } else {
                        // Packed failure widens the pre-packing single-slot failure to the whole
                        // round: narrow it back per row. The witness is unconditional — the
                        // pre-packing failure path had no observability at all.
                        fprintf(stderr, "[pack-repair] packed forward failed rows=%d, dense per-row fallback: %s\n",
                                (int)pack_idx.size(), perr.c_str());
                        for (int i : pack_idx) dense_row(i);
                    }
                }
            }
            // Rows outside the fused path (non-greedy/penalty rows, env off, no backend support,
            // or nothing packed at all) keep the serial dense shape in demand order.
            for (int i = 0; i < n; ++i) {
                if (rows[(size_t)i].handled) continue;
                dense_row(i);
            }
        };

        // PassComposer executor: the solo/round-robin speculative pass. Tries the fused tree
        // step first; when it emits nothing the chain-draft verify runs as the in-pass fallback
        // (both were the same if-block in the if-chain). Body keeps its original indentation so
        // the diff against the pre-refactor text stays line-for-line reviewable.
        auto run_solo_spec_pass = [&]() -> PassStatus {
            auto& rq = reqs[spec_target >= 0 ? spec_target : sole_slot];
            // 2a. Zero-D2H fused greedy Beam Tree speculative step (when greedy, no penalties, and headroom >= 12)
            if (spec_tree && rq.s.greedy() && !rq.s.penalties() && rq.cur_pos + 12 < eff_max_ctx) {
                int32_t emitted[16]{};
                int drafted = 0;
                std::string serr;
                const int max_emit = rq.max_new - rq.generated;
                const double gov_t0 = now_s();
                int n_emit = 0;
                static const bool copy_prop = [] {
                    const char* e = std::getenv("INK_COPY_PROP");
                    return e && e[0] == '1';
                }();
                if (copy_prop) {
                    // wave38 (oMLX/MTPLX/Splash production evidence): match=5 admits 8-11-token
                    // copies that accept FEWER tokens than the MTP chain they displace. Production
                    // entry threshold is 10-12 with a deeper candidate cap (32) and a verbatim-only
                    // relaxation. Env-tunable for the copy-heavy A/B cell; defaults unchanged.
                    static const int copy_match = [] { const char* e = std::getenv("INK_COPY_MATCH"); return e ? atoi(e) : 5; }();
                    // props buffer is 16 wide; cap above that would overflow the copy_spec_step_greedy
                    // proposal array, so clamp here (deeper caps need the tree-verify width raised first).
                    static const int copy_cap = [] { const char* e = std::getenv("INK_COPY_CAP"); int c = e ? atoi(e) : 8; return c > 16 ? 16 : c; }();
                    int32_t props[16]{};
                    int n_prop = copy_proposals(rq.gen_ids, props, copy_cap, copy_match,
                                                rq.copy_full_accept);
                    if (vsl.active) {
                        // Copied tokens are history ids; a verify argmax can never equal an off-list
                        // token, so the first off-list proposal would be a guaranteed rejection.
                        // Truncate the chain there (and never propose a chain that starts off-list).
                        int keep = 0;
                        while (keep < n_prop && vsl.contains(props[keep])) ++keep;
                        n_prop = keep;
                    }
                    if (n_prop > 0) {
                        n_emit = backend.copy_spec_step_greedy(
                            rq.slot, rq.next_tok, rq.cur_pos,
                            props, n_prop, max_emit, emitted, &drafted, serr);
                        rq.copy_used = true;
                    }
                }
                // ngram-mod (TrevorS port): after the cheap in-generation copy scan and BEFORE
                // the GPU drafter. A hit here skips the entire drafter forward — this is where
                // the reference implementation's edit-workload 47.7->113.3 tok/s comes from.
                // Verify is the same greedy copy_spec step (byte-exact regardless of provenance),
                // so the worst case is a rejected chain == plain behavior.
                if (n_emit == 0 && ng_on) {
                    // combined context: prompt ++ generated. gen_ids already ends with the
                    // pending next_tok (it is pushed at emission time), so it is NOT added
                    // separately — duplicating it would corrupt every n-gram keyed near the tail.
                    static thread_local std::vector<int32_t> ctx;
                    ctx.clear();
                    ctx.insert(ctx.end(), rq.prompt_ids.begin(), rq.prompt_ids.end());
                    ctx.insert(ctx.end(), rq.gen_ids.begin(), rq.gen_ids.end());
                    const int cur_len = (int)ctx.size();
                    // incremental table update in chunks (reference: batches of >=32 new tokens)
                    if (rq.ng_i_last + 32 < cur_len - 1) {
                        for (int i = std::max(0, rq.ng_i_last); i + ngmod.n < cur_len; ++i) ngmod.add(ctx.data() + i);
                        rq.ng_i_last = cur_len - ngmod.n;
                    }
                    int32_t ngprops[16]{};
                    int n_ng = ngram_mod_draft(ngmod, ctx, ngprops, std::min(15, ng_nmax), ng_nmax, ng_nmin);
                    if (vsl.active) {
                        int keep = 0;
                        while (keep < n_ng && vsl.contains(ngprops[keep])) ++keep;
                        n_ng = keep;
                    }
                    if (n_ng > 0) {
                        n_emit = backend.copy_spec_step_greedy(
                            rq.slot, rq.next_tok, rq.cur_pos,
                            ngprops, n_ng, max_emit, emitted, &drafted, serr);
                        if (n_emit > 0) {
                            rq.ng_used = true;
                            rq.ng_draft_last = drafted;
                        }
                    }
                }
                if (n_emit == 0) {
                    rq.copy_used = false;
                    rq.ng_used = false;
                    n_emit = backend.dspark_spec_step_greedy(
                        rq.slot, rq.next_tok, rq.cur_pos, max_emit, emitted, &drafted, serr);
                }
                if (n_emit < 0) {
                    proto("ERR fatal GPU error: %s", serr.c_str());
                    return PassStatus::Fatal;
                }
                if (n_emit > 0) {
                    rq.drafts_offered += drafted;
                    if (rq.ng_used) {
                        rq.drafts_offered_ng += drafted;
                        rq.drafts_accepted_ng += (n_emit > 1 ? n_emit - 1 : 0);
                        ++ng_paths;
                        ng_offered += drafted;
                        ng_accepted += (n_emit > 1 ? n_emit - 1 : 0);
                        // acceptance-streak reset (reference logic): 5 consecutive rounds below
                        // 25% acceptance mean the table is poisoned for this content stream.
                        if (rq.ng_draft_last > 0) {
                            const double f_acc = (double)(n_emit - 1) / (double)rq.ng_draft_last;
                            if (f_acc < 0.25) {
                                if (++rq.ng_n_low >= 5) {
                                    ngmod.reset();
                                    rq.ng_n_low = 0;
                                    rq.ng_i_last = 0;
                                }
                            } else {
                                rq.ng_n_low = 0;
                            }
                        }
                    }
                    if (rq.copy_used) {
                        rq.drafts_offered_copy += drafted;
                        rq.drafts_accepted_copy += (n_emit > 1 ? n_emit - 1 : 0);
                        rq.copy_full_accept = (n_emit > 1 && n_emit - 1 == drafted) ? 1 : 0;
                        ++copy_paths;
                        copy_offered += drafted;
                        copy_accepted += (n_emit > 1 ? n_emit - 1 : 0);
                    }
                    if (spec_adapt) gov_step(rq, n_emit, (now_s() - gov_t0) * 1000.0);
                    int kept = 0;
                    bool done = false;
                    const char* fin = nullptr;
                    for (int i = 0; i < n_emit; ++i) {
                        const int32_t tok = emitted[i];
                        rq.hist.push_back(tok);
                        rq.gen_ids.push_back(tok);
                        rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emitted[i - 1]);
                        ++rq.generated;
                        ++kept;
                        if (i + 1 < n_emit) ++rq.drafts_accepted;
                        if (rq.is_solo) proto("T %d", tok);
                        else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                        else proto("BT %d %d", rq.slot, tok);

                        if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                        if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
                        if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; break; }
                    }
                    if (!done) {
                        rq.next_tok = emitted[n_emit - 1];
                        rq.cur_pos += n_emit;
                    } else {
                        if (kept < n_emit) {
                            backend.rollback_slot(rq.slot, rq.cur_pos + kept);
                        }
                        rq.cur_pos += kept;
                        if (fin) finish_req(rq, fin);
                    }
                    return PassStatus::Consumed;
                }
            }
            int32_t draft_ids[8]{};
            std::string derr;
            static const int spec_nd_cap = [] { const char* e = std::getenv("INK_SPEC_ND"); return e ? atoi(e) : 7; }();
            // EMAK warm slot: the EMA tier replaces INK_SPEC_ND as the depth source (per the wave30
            // port contract, warm depth is budget-capped only); a cold slot keeps the default. The
            // verify-row ceiling (cap - 1 rows minus the anchor) applies to both, so a warm chain
            // can never cost more rows than the shared budget allows.
            int chain_cap = spec_nd_cap;
            const int solo_emak = emak_depth(rq);
            if (solo_emak > 0) chain_cap = solo_emak;
            // cut 3: the solo chain verify costs nd+1 rows of the same hard verify-row
            // budget; clamp the chain so the anchor row always fits within the cap.
            // (default depth 7 -> 8 rows <= default cap 16: non-binding for existing schedules)
            const int spec_nd_rows = verify_row_cap > 0 ? std::min(chain_cap, verify_row_cap - 1) : chain_cap;
            const int max_d = std::min(spec_nd_rows, rq.max_new - rq.generated - 1);
            const double gov_b0 = now_s();
            const double dcut_draft_t0 = now_s();
            backend.dspark_note_plen(rq.slot, rq.prompt_len);
            // INK_SPEC_SAMPLED=1 master switch (nongreedy-spec-decoding-spec.md): tells a
            // sampled-capable backend whether this request's chain should be drawn from q
            // (non-greedy, no penalties) or stay the argmax chain (greedy or penalties).
            // Default OFF: unset env sends no note at all, the backend never samples, and
            // the verify below keeps the legacy one-hot q semantics — bit-identical.
            static const bool spec_sampled = ink_env_on("INK_SPEC_SAMPLED");
            if (spec_sampled)
                backend.dspark_note_sampling(rq.slot, rq.s.greedy(), rq.s.penalties(), rq.s.temperature);
            int nd = backend.dspark_draft(rq.slot, rq.next_tok, rq.cur_pos, max_d, draft_ids, derr);
            // ---- D-cut insertion point (dcut-port-spec.md §3, solo chain only) ----
            // The draft kernel runs a fixed chain regardless (measured draft_ms already sunk),
            // so the v1 semantic is: decide how many of the drafted rows to VERIFY. The
            // emissions are depth-invariant (verify of the trunk rows is an exact greedy
            // argmax); only the acceptance distribution across cycles changes.
            float dcut_confs[8] = {};
            int dcut_nd_drafted = 0;
            double dcut_draft_ms = 0.0;
            int dcut_sel = 0;
            const bool dcut_active = dcut_on && !dcut.disabled;
            // nongreedy-spec-decoding-spec.md §8 guard: a SAMPLED chain carries no argmax
            // margins (the runner zeroes them deliberately), so feeding them through
            // dcut_c_from_margin would silently read every step as low-confidence and
            // crush the depth to 1 — a pseudo-combination that eats the entire sampled
            // speedup while looking "enabled". D-cut therefore stays OFF for sampled
            // chains until the q(d)-confidence calibration lands; greedy/copy chains in
            // the same process are unaffected (their margins are real).
            const bool chain_sampled = spec_sampled && backend.dspark_sampled_row(rq.slot, 0) != nullptr;
            if (dcut_on && chain_sampled) {
                static bool dcut_sampled_warned = false;
                if (!dcut_sampled_warned) {
                    dcut_sampled_warned = true;
                    fprintf(stderr, "[dcut] sampled chain detected — D-cut depth selection disabled "
                                    "for sampled chains (no margins; see nongreedy-spec-decoding-spec.md §8)\n");
                }
            }
            if (dcut_on && nd > 0 && !chain_sampled) {
                const double wall_ms = (now_s() - dcut_draft_t0) * 1000.0;
                InkBackend::DraftFeedback fb;
                backend.dspark_draft_feedback(rq.slot, fb);
                dcut_draft_ms = fb.gpu_ms > 0.0 ? fb.gpu_ms : wall_ms;
                dcut_nd_drafted = nd;
                for (int i = 0; i < nd && i < 8; ++i)
                    dcut_confs[i] = dcut_const ? dcut_const_confs[i] : dcut_c_from_margin(fb.margins[i]);
                if (dcut_active) {
                    const int sel = dcut.select(dcut_confs, nd, nd);
                    if (sel >= 1 && sel < nd) {
                        dcut_sel = sel;
                        nd = sel;
                    }
                }
            }
            if (rowbudget_log && nd > 0) {
                fprintf(stderr, "[rowbudget] pass=solo slot=%d depth=%d rows=%d cap=%d\n",
                        rq.slot, nd, nd + 1, verify_row_cap);
            }
            if (nd > 0) {
                backend.snapshot_slot(rq.slot);
                batch.clear();
                static const bool no_taps = ink_env_on("STRATA_INK_NO_VER_TAPS");
                batch.capture_taps = !no_taps;
                batch.push(rq.slot, rq.cur_pos, rq.next_tok, true);
                for (int i = 0; i < nd; ++i) {
                    batch.push(rq.slot, rq.cur_pos + 1 + i, draft_ids[i], true);
                }
                // Verify on candidate rows when possible (#6779): (nd+1) rows of 800KB full logits
                // become (nd+1) x 1KB - the GPU keeps them, only the 128 best pairs come back.
                // Only a penalty needs the whole row (it rewrites logits anywhere in it).
                // greedy only for now: speculative rejection sampling for temp>0 needs the exact
                // accept/reject marginal over the residual distribution; implement it on the cand row before enabling there.
                // Greedy goes one step further than candidate rows: the fused unembed+argmax never
                // materializes logits at all - one weight pass, 4 bytes back per row.
                static const bool amax_off = ink_env_on("STRATA_INK_NO_AMAX");
                bool use_amax = !amax_off && backend.supports_greedy_argmax() && rq.s.greedy() && !rq.s.penalties();
                bool use_cand = !use_amax && cand_ok && backend.supports_candidates() && rq.s.greedy() && !rq.s.penalties();
                std::string ferr;
                const double dcut_verify_t0 = now_s();
                if (use_amax) {
                    use_amax = backend.forward_batch_argmax(batch, amax_ids, ferr);
                    if (!use_amax && !ferr.empty() && backend.last_failure_is_kv_growth()) {
                        proto("ERR fatal GPU error: %s", ferr.c_str());
                        return PassStatus::Fatal;
                    }
                    if (!use_amax) use_cand = cand_ok && backend.supports_candidates();
                }
                if (!use_amax && use_cand) {
                    use_cand = backend.forward_batch_cand(batch, cand, ferr);
                    if (!use_cand && cand.rows == 0 && !ferr.empty() && backend.last_failure_is_kv_growth()) {
                        proto("ERR fatal GPU error: %s", ferr.c_str());
                        return PassStatus::Fatal;
                    }
                }
                if (!use_amax && !use_cand) {
                    logits_buf.resize(static_cast<size_t>(nd + 1) * V);
                    if (!backend.forward_batch(batch, logits_buf.data(), nullptr, ferr)) {
                        proto("ERR fatal GPU error: %s", ferr.c_str());
                        return PassStatus::Fatal;
                    }
                }
                if (std::getenv("STRATA_INK_VDEBUG")) {
                    static int vdb = 0;
                    if (++vdb % 16 == 1) fprintf(stderr, "[vdebug] nd=%d use_amax=%d use_cand=%d greedy=%d pen=%d cand_ok=%d sup_amax=%d sup_cand=%d\n",
                        nd, (int)use_amax, (int)use_cand, (int)rq.s.greedy(), (int)rq.s.penalties(), (int)cand_ok,
                        (int)backend.supports_greedy_argmax(), (int)backend.supports_candidates());
                }
                int vstep_no = 0;
                if (std::getenv("STRATA_INK_VDEBUG")) {
                    static int vn = 0;
                    vstep_no = ++vn;
                }
                rq.drafts_offered += nd;
                int accepted = 0;
                bool done = false;
                const char* fin = nullptr;
                const int emak_acc0 = rq.drafts_accepted;
                for (int i = 0; i <= nd; ++i) {
                    float* lg = use_cand ? nullptr : logits_buf.data() + static_cast<size_t>(i) * V;
                    if (use_amax ? amax_ids[static_cast<size_t>(i)] < 0
                                 : (use_cand ? cand.finite[static_cast<size_t>(i)] == 0 : !finite_logits(lg, V))) {
                        // Never leave poisoned KV/ShortConv prefix cached across retries (#879)!
                        rq.cached_prefix.clear();
                        rq.prompt_ckpt_prefix.clear();
                        rq.shared_prefix.clear();
                        backend.reset_slot(rq.slot);
                        finish_req(rq, "nonfinite");
                        done = true;
                        break;
                    }
                    bool draft_ok = false;
                    int32_t tok;
                    if (use_amax) {
                        tok = amax_ids[static_cast<size_t>(i)];
                        draft_ok = (i < nd) && (tok == draft_ids[i]);
                    } else if (use_cand) {
                        const float* cv = cand.val.data() + static_cast<size_t>(i) * InkBackend::kInkCandidates;
                        const int32_t* ci = cand.idx.data() + static_cast<size_t>(i) * InkBackend::kInkCandidates;
                        tok = sample_candidates(cv, ci, V, rq.s, rq.rng);
                        draft_ok = (i < nd) && (tok == draft_ids[i]);
                    } else {
                        tok = (i < nd)
                            ? verify_draft_logits(lg, V, rq.s, rq.hist, rq.rng, draft_ids[i], draft_ok, &vsl,
                                                  spec_sampled ? backend.dspark_sampled_row(rq.slot, i) : nullptr)
                            : sample_logits(lg, V, rq.s, rq.hist, rq.rng, nullptr, &vsl);
                    }
                    rq.hist.push_back(tok);
                    rq.gen_ids.push_back(tok);
                    rq.cached_prefix.push_back(i == 0 ? rq.next_tok : draft_ids[i - 1]);
                    ++rq.generated;
                    if (rq.is_solo) proto("T %d", tok);
                    else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                    else proto("BT %d %d", rq.slot, tok);

                    if (is_stop_tok(tok)) { fin = "stop"; done = true; ++accepted; break; }
                    if (rq.generated >= rq.max_new) { fin = "length"; done = true; ++accepted; break; }
                    if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; ++accepted; break; }
                    if (i < nd && draft_ok) {
                        ++accepted;
                        ++rq.drafts_accepted;
                    } else {
                        if (std::getenv("STRATA_INK_VDEBUG")) {
                            static int rej = 0;
                            if (++rej <= 12) fprintf(stderr, "[vdebug REJ] i=%d nd=%d draft=%d verify_tok=%d\n", i, nd, draft_ids[i], tok);
                        }
                        rq.next_tok = tok;
                        ++accepted;
                        break;
                    }
                }
                if (std::getenv("STRATA_INK_VDEBUG") && vstep_no && vstep_no <= 40) {
                    fprintf(stderr, "[vdebug STEP] #%d nd=%d accepted=%d\n", vstep_no, nd, accepted);
                }
                // EMAK: one acceptance observation per solo chain-verify pass (drafts only —
                // the bonus/correction token is trunk output, not a draft decision).
                emak_update(rq, rq.drafts_accepted - emak_acc0, nd);
                // ---- D-cut observation (cost table EMA + gamma calibration) and the
                // shouldDisableD2Gate-pattern auto-fallback: consecutive slow cycles (realized
                // cost/token worse than the counterfactual fixed-depth estimate) disable the
                // adaptive cut and fixed depth resumes. Observation continues either way —
                // the counters belong to the experiment, not the gate.
                if (dcut_on && dcut_nd_drafted > 0) {
                    const double vgpu = backend.last_forward_gpu_ms();
                    const double vwall = (now_s() - dcut_verify_t0) * 1000.0;
                    const double verify_ms_obs = vgpu > 0.0 ? vgpu : vwall;
                    const int accepted_drafts = rq.drafts_accepted - emak_acc0;
                    dcut.observe(dcut_draft_ms, nd, verify_ms_obs,
                                 dcut_confs, dcut_nd_drafted, accepted_drafts, dcut_nd_drafted);
                    ++dcut.cycles;
                    const double realized = (dcut_draft_ms + verify_ms_obs) / (double)std::max(1, accepted);
                    const double cost_full = 1.0 / std::max(1e-9, dcut.fixed_tp(dcut_confs, dcut_nd_drafted, dcut_nd_drafted));
                    if (!dcut.disabled) {
                        if (realized > cost_full) {
                            if (++dcut.slow_streak >= 3) {
                                dcut.disabled = true;
                                fprintf(stderr, "[dcut] auto-disabled after %d consecutive slow cycles (realized %.2f ms/tok vs fixed-est %.2f); fixed depth resumed\n",
                                        dcut.slow_streak, realized, cost_full);
                            }
                        } else {
                            dcut.slow_streak = 0;
                        }
                    }
                    if (dcut.cycles % 64 == 0) {
                        fprintf(stderr, "[dcut] depth=%d gamma=%.2f cost=%.1f\n",
                                nd, dcut.gamma, realized);
                    }
                }
                if (!done) {
                    if (accepted <= nd) {
                        // Rolled back to anchor + accepted tokens
                        backend.rollback_slot(rq.slot, rq.cur_pos + accepted);
                        // dsp_ctx repair (#rejfix): the verify batch captured tap features of the REJECTED
                        // draft token at the position where the correct token now belongs (pos0 + accepted).
                        // Entries before it came from accepted drafts (correct); the position beyond it is
                        // never re-fed (its input is correct-but-not-fed). Drafts reading that poisoned
                        // position degrade every later chain - repair it with one capture-taps step of the
                        // correct token, then roll the trunk state back again. This is the only stale entry:
                        // all later positions of the chain belong to tokens after the rollback point and are
                        // overwritten before use.
                        // INK_SPEC_DEFER_REPAIR=1 experiment (deferred dsp_ctx repair): the repair forward is
                        // the ONLY standalone M=1 weight pass in the spec loop, and it is trunk-redundant.
                        // The next cycle's anchor row (row0) re-feeds the same correction token at the same
                        // position with capture_taps on: same input at the same position is an idempotent
                        // overwrite, so the poisoned dsp_ctx entry is repaired there, and row0's logits yield
                        // the same continuation token the repair's argmax produced. The emission stream is
                        // byte-identical to the baseline - only its distribution across cycles differs (the
                        // repair emission becomes next cycle's row0 emission). Bookkeeping is consistent
                        // because NOTHING was pushed here for the repair: no best emission, no repair_in
                        // cached_prefix entry - row0 of the next cycle pushes the correction input exactly
                        // where the repair would have. rollback_slot above stays unchanged; only the repair
                        // forward is skipped. rq.next_tok already IS the correction token (set at the reject
                        // break), so the deferred branch has no work at all. The measured cost: the next
                        // cycle's chain is drafted BEFORE the tap repair lands, so the drafter reads one
                        // position of poisoned tap state - the A/B question.
                        static const bool defer_repair = ink_env_on("INK_SPEC_DEFER_REPAIR");
                        if (defer_repair && accepted >= 1 && accepted <= nd) {
                            static bool witness_once = false;
                            if (!witness_once) {
                                witness_once = true;
                                fprintf(stderr, "[defer-repair] first deferred partial-accept slot=%d\n", rq.slot);
                            }
                        } else if (accepted >= 1 && accepted <= nd) {
                            // the repair forward IS the bonus token's real feed step: correct token at the
                            // correct position, capture_taps on. its logits row re-predicts the continuation;
                            // greedy argmax of it is the true next token. state after it is the correct
                            // continuation state - NO rollback needed (and none wanted: a ring hit would be wrong).
                            // A solo chain has at most one repair demand per pass, so packing compresses
                            // nothing here; the unified helper keeps the forward flavor consistent
                            // (fused argmax when INK_SPEC_PACK_REPAIR, dense + host argmax otherwise).
                            const int32_t repair_in = rq.next_tok;   // input fed at pos0+accepted (= ver_ids[accepted-1])
                            std::vector<RepairRow> rep(1);
                            rep[0].row = 0;
                            rep[0].slot = rq.slot;
                            rep[0].pos = rq.cur_pos + accepted;
                            rep[0].in_tok = repair_in;
                            rep[0].packable = rq.s.greedy() && !rq.s.penalties();
                            run_repair_rows(rep);
                            if (rep[0].fired) {
                                const int32_t best = rep[0].out_tok;
                                rq.next_tok = best;
                                ++accepted;      // the repair step also feeds the bonus token: position advances past it
                                // cached_prefix holds one entry per trunk-committed input. The emit loop
                                // pushed the kept row inputs only (anchor + drafts up to the rejected row's
                                // predecessor); the repair feed's input is the missing one.
                                rq.cached_prefix.push_back(repair_in);
                                // `best` is the prediction for pos0+accepted+1 - a real output token that
                                // was never emitted (the verify loop only emits ver_ids rows). Emit it now:
                                // same bookkeeping as the emit loop + is the already-fed input token for the
                                // next decode step. Without this the stream loses one token per partial accept
                                // and every following prediction indexes into a one-hole-short history.
                                rq.hist.push_back(best);
                                rq.gen_ids.push_back(best);
                                ++rq.generated;
                                if (rq.is_solo) proto("T %d", best);
                                else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), best);
                                else proto("BT %d %d", rq.slot, best);
                                if (is_stop_tok(best)) { fin = "stop"; done = true; }
                                else if (rq.generated >= rq.max_new) { fin = "length"; done = true; }
                                else if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; }
                            }
                        }
                    }
                    rq.cur_pos += accepted;
                    if (spec_adapt) gov_step(rq, accepted, (now_s() - gov_b0) * 1000.0);
                    if (fin) finish_req(rq, fin);
                } else if (fin) {
                    finish_req(rq, fin);
                }
                return PassStatus::Consumed;
            }
            // Neither the tree step nor the chain draft produced rows this pass: the next
            // pass candidate may run in the same iteration (the old if-chain fall-through).
            return PassStatus::FallThrough;
        };

        // 2c. Multi-stream chain speculation: every decoding slot drafts independently,
        // then ONE merged forward_batch verifies all chains. Trunk weight streaming is
        // shared across slots - the core continuous-batching advantage, now with speculation.
        //
        // PassComposer first increment: the pass bodies are split at their natural
        // composition/execution seam. Composition (drafting IS row creation here — the
        // cut-1 coupling) produces the row set; execution forwards it once and consumes.
        // The cross-lambda row state is per-iteration scratch, re-zeroed at the head of
        // compose_verify_rows (identical to the original per-pass temporaries: exactly
        // one merged-verify composition can run per iteration in both dispatch paths).
        int32_t draft_ids_all[64][8];
        int nd_all[64];
        int n_spec = 0;
        int mv_row_count = 0;
        // INK_SPEC_SAMPLED=1 master switch for the merged-verify path: admits non-greedy
        // penalty-free slots when the backend is sampled-capable (see compose_verify_rows).
        static const bool mv_spec_sampled = ink_env_on("INK_SPEC_SAMPLED");
        int fg_probe_base[64];    // batch row index of this slot's first probe row (-1: none)
        int fg_n_probe_rows = 0;  // total probe rows appended at batch tail this pass
        int mv_n_pf = 0;                       // prefilling slots counted at composition time
        std::vector<int> vmerge_fed;           // prefill rows fed by the vmerge fill
        // hoisted to loop scope: composition reads them for the gate/yield, execution
        // reads them for the alternation credit — same env, read once per process as before.
        static const bool spec_batch_prefill = ink_env_on("INK_SPEC_BATCH_PREFILL");
        // 2026-12-06: default ON after cut3 byte-exactness A/B passed (tools/cb_verifymerge_ab.py,
        // 3/3 slots identical token streams; prefill-bearing slot ~2x step-time improvement,
        // decode-only slots within noise).
        // 2026-12-07: default back OFF (activation-bench RED, cbact_batchprefill.json):
        // under diverse concurrent prefill+verify traffic the merged pass is BOTH
        // non-bit-exact (5/7 requests diverge mid-stream — first_diff@125/318 repeated
        // across rounds, len divergence on essay) AND SLOWER (14.85 vs 10.5 tok/s than
        // the alternation path it replaces). A speculative-serving optimization that is
        // simultaneously incorrect and slower has no production justification; the
        // default-ON rationale (cut3 3/3 slots byte-exact) is now understood to be
        // confounded: cut3's harness runs verify and prefill serially per slot, so the
        // merge path rarely composes at all — the activation bench's parallel-4 mixed
        // traffic is the first test where prefill rows actually ride verify passes.
        // Attribution experiment (86a-bpdiag three-arm) is queued; if a numerically
        // exact composition is found, the default can be re-flipped with a clean A/B.
        // Opt back in explicitly with INK_VERIFY_MERGE_PREFILL=1.
        static const bool verify_merge_prefill = ink_env_on("INK_VERIFY_MERGE_PREFILL");

        // Composited-pass descriptor: what the unified compose step hands to dispatch.
        // Rows themselves already live in the shared `batch` (the pre-existing
        // architecture); the descriptor carries kind/viability plus the compose->execute
        // handoff. SoloSpec is deliberately NOT a kind: the fused tree step is not
        // row-based at all (cut-1 coupling) and stays outside the compositor.
        enum class PassKind { Verify, Coalesced };
        struct PassRows {
            PassKind kind;
            bool viable = false;
            std::vector<int> prefill_fed;      // Coalesced handoff (existing compose->consume channel)
            double t_step0 = 0.0;
        };

        // PassComposer executor: the gate predicate verbatim in inverted early-exit form
        // (spec_batch && use_dspark && n_active > 1); body unchanged from the if-chain original.
        // Compose half: viability gate, drafting, row push, vmerge fill, budget telemetry.
        auto compose_verify_rows = [&]() -> bool {
        if (!(spec_batch && use_dspark && n_active > 1)) return false;
        {
            int n_pf = 0, n_dec = 0;
            for (int s = 0; s < P; ++s) {
                if (!reqs[s].active) continue;
                if (reqs[s].prefill_pos < reqs[s].prompt_len) ++n_pf; else ++n_dec;
            }
            mv_n_pf = n_pf;
            // INK_SPEC_BATCH_PREFILL=1: keep merged verify running while other slots
            // prefill. Verify rides its own forward_batch (prefill rows do NOT join the
            // batch — that is INK_VERIFY_MERGE_PREFILL's contract), so the coalesced pass
            // must still get iterations to feed the prompt rows: the pass yields every
            // other iteration while a prefill is outstanding (sbp_yield_pending, set when
            // a verify pass consumes with prefilling slots present). Without the yield
            // the priority chain starves prefill completely — merged verify consumes
            // every iteration and prefill makes zero progress until ALL decoding slots
            // finish (measured pre-fix on the mock harness: 0 PP advances during a
            // 25-token decode window). Default off: original conservative gate.
            // INK_VERIFY_MERGE_PREFILL=1: prefill rows ride THE SAME forward_batch as the
            // verify rows - one weight streaming covers decode verification AND prompt
            // ingestion. Rows are appended after the verify rows with want_logits=false
            // (never a prompt-final row), so the verify consumption indexing (row_off
            // over the leading logits rows) is untouched. Since cut 3 the fill and its
            // bookkeeping run through the SAME helpers the coalesced pass uses; the
            // coalesced pass re-reads prefill_pos and never re-feeds these rows.
            // Byte-exactness A/B: tools/cb_prefillmerge_ab.py.
            if ((n_pf == 0 || spec_batch_prefill || verify_merge_prefill) && n_dec > 0) {
                // INK_SPEC_BATCH_PREFILL alternation yield: after a consumed verify pass
                // left prefilling slots outstanding, this iteration belongs to the
                // coalesced pass. The credit is consumed only when prefill actually
                // remains AND separate-forward mode is active (vmerge mode feeds the
                // prefill rows inside the verify pass itself, so it never yields).
                if (sbp_yield_pending) {
                    if (!verify_merge_prefill && n_pf > 0) {
                        sbp_yield_pending = false;
                        if (rowbudget_log) fprintf(stderr, "[rowbudget] pass=vmerge yield: prefill rows owed to coalesced pass\n");
                        return false;
                    }
                    sbp_yield_pending = false;
                }
                // draft chains per slot — re-zeroed exactly where the original
                // per-pass temporaries were value-initialized (one composition/iteration).
                std::memset(draft_ids_all, 0, sizeof(draft_ids_all));
                std::memset(nd_all, 0, sizeof(nd_all));
                n_spec = 0;
                // CB-v2 concurrency-tiered chain depth (wave 11 evidence: vLLM Dynamic-SD BS-tiered K,
                // vllm-metal MTP +20% at conc-1 vs +0% at conc-8). Verify rows cost ~15ms marginal
                // on M1 Max — far above GPU-server economics — so the default tiers are aggressive:
                // n_spec 1-2 -> depth 4 (unchanged), 3-4 -> 2, 5+ -> 1. INK_SPEC_NDT=spec,2t,3t,...
                // overrides the table; INK_SPEC_ND forces a flat cap as before.
                static const std::vector<int> spec_nd_tiers = [] {
                    std::vector<int> t{4, 4, 2, 1};   // index: min(n_spec-1, 3) — 1..2 slots, 3, 4, 5+
                    const char* e = std::getenv("INK_SPEC_NDT");
                    if (e) {
                        t.clear();
                        std::string v(e);
                        size_t pos = 0;
                        while (pos < v.size()) {
                            size_t comma = v.find(',', pos);
                            t.push_back(atoi(v.substr(pos, comma == std::string::npos ? comma : comma - pos).c_str()));
                            if (comma == std::string::npos) break;
                            pos = comma + 1;
                        }
                    }
                    return t;
                }();
                static const int spec_nd_flat = [] { const char* e = std::getenv("INK_SPEC_ND"); return e ? atoi(e) : 0; }();
                // cut 3: spec-eligible slots are collected ONCE per pass (the per-slot
                // eligibility inputs — active/prefill_pos/cur_pos/sampling/max_new — do
                // not change during drafting), then the chain depth is allocated as a
                // fair share of the shared verify-row budget before any drafting runs.
                std::vector<int> spec_slots;
                for (int s = 0; s < P; ++s) {
                    auto& rq = reqs[s];
                    if (!rq.active) continue;
                    if (rq.prefill_pos < rq.prompt_len) continue;  // still reading its prompt
                    if (rq.cur_pos + 8 >= eff_max_ctx) continue;
                    // INK_SPEC_SAMPLED=1: non-greedy penalty-free requests join merged verify
                    // when the backend can produce sampled chains + dense q rows (full
                    // Leviathan). Penalties stay excluded in every configuration — the
                    // verify walk is exact for them in principle, but the merged batch
                    // proves rows jointly and penalties break per-row independence only
                    // through the sampling side, which IS handled row-serially; the
                    // exclusion is the conservative production choice (exllamav3 lesson)
                    // and matches the pre-INK_SPEC_SAMPLED gate bit-for-bit when unset.
                    const bool chain_ok = rq.s.greedy() ||
                        (mv_spec_sampled && !rq.s.penalties() && backend.dspark_sampled_capable());
                    if (!chain_ok || rq.s.penalties()) continue;
                    if (rq.max_new - rq.generated - 1 < 1) continue;
                    spec_slots.push_back(s);
                }
                const int n_spec_eligible = static_cast<int>(spec_slots.size());
                const int spec_nd_env = spec_nd_flat > 0 ? spec_nd_flat
                    : spec_nd_tiers[std::min(std::max(n_spec_eligible - 1, 0), (int)spec_nd_tiers.size() - 1)];
                // Verify-row budget sharing: depth = min(tier depth, floor(cap / n) - 1).
                // A chain of depth d costs d+1 rows (anchor + d drafts), so a fair share
                // never exceeds the hard cap. When even depth-1 chains cannot fit every
                // eligible slot, the tail slots skip drafting this pass and the cursor
                // rotates the order so the budget is shared across passes, not just
                // within one. cap=0 disables sharing entirely (the pre-cut-3 behavior:
                // tiers alone, no hard ceiling).
                bool rotated = false;
                int depth_alloc = spec_nd_env;
                if (verify_row_cap > 0 && n_spec_eligible > 0) {
                    depth_alloc = std::min(spec_nd_env, verify_row_cap / n_spec_eligible - 1);
                    if (depth_alloc < 1) {
                        depth_alloc = 1;
                        const int n_fit = std::max(1, verify_row_cap / 2);
                        if (n_fit < n_spec_eligible) {
                            if (vsub_cursor >= n_spec_eligible) vsub_cursor = 0;
                            std::rotate(spec_slots.begin(), spec_slots.begin() + vsub_cursor, spec_slots.end());
                            spec_slots.resize(n_fit);
                            vsub_cursor = (vsub_cursor + n_fit) % n_spec_eligible;
                            rotated = true;
                        }
                    }
                }
                // EMAK warm-slot ceiling: the EMA tier is the depth source and the shared
                // verify-row fair share is the ONLY cap on it (the tier table / INK_SPEC_ND own
                // the cold start, per the wave30 port contract). share_ceiling reconstructs the
                // budget ceiling without the tier clamp: >= 1 when the fair share admits it,
                // exactly 1 in the rotation regime (depth_alloc was forced to 1), so a warm chain
                // never exceeds what the same slot's cold chain could cost. Disabled/cold slots
                // fall through to depth_alloc, which is the pre-EMAK value bitwise.
                const int emak_share_ceiling = [&] {
                    if (!emak_cfg.on || verify_row_cap <= 0 || n_spec_eligible <= 0) return 0;
                    const int share = verify_row_cap / n_spec_eligible - 1;
                    return share < 1 ? 1 : share;
                }();
                for (int s : spec_slots) {
                    auto& rq = reqs[s];
                    int slot_depth = depth_alloc;
                    const int ed = emak_depth(rq);
                    if (ed > 0) slot_depth = (emak_share_ceiling > 0) ? std::min(ed, emak_share_ceiling) : ed;
                    const int max_d = std::min(slot_depth, rq.max_new - rq.generated - 1);
                    if (max_d < 1) continue;
                    std::string derr;
                    backend.dspark_note_plen(rq.slot, rq.prompt_len);
                    if (mv_spec_sampled)
                        backend.dspark_note_sampling(rq.slot, rq.s.greedy(), rq.s.penalties(), rq.s.temperature);
                    int nd = backend.dspark_draft(rq.slot, rq.next_tok, rq.cur_pos, max_d, draft_ids_all[s], derr);
                    if (nd > 0) { nd_all[s] = nd; ++n_spec; backend.snapshot_slot(rq.slot); }
                }
                if (n_spec > 0) {
                    batch.clear();
                    batch.capture_taps = true;
                    mv_row_count = 0;
                    for (int s = 0; s < P; ++s) {
                        if (nd_all[s] <= 0) continue;
                        auto& rq = reqs[s];
                        batch.push(s, rq.cur_pos, rq.next_tok, true);
                        ++mv_row_count;
                        for (int i = 0; i < nd_all[s]; ++i) {
                            batch.push(s, rq.cur_pos + 1 + i, draft_ids_all[s][i], true);
                            ++mv_row_count;
                        }
                    }
                    // CB-v2 cut 3 (INK_VERIFY_MERGE_PREFILL=1): non-final prefill rows ride
                    // the SAME forward_batch as the verify rows - one weight streaming covers
                    // speculation verification AND prompt ingestion. Rows append AFTER the
                    // verify rows with want_logits=false, so verify consumption indexing
                    // (row_off over the leading logits rows) is untouched. Only NON-final
                    // prompt rows merge: the prompt-final row's logits must be sampled by the
                    // coalesced-step machinery, so the last prompt token always goes through
                    // the normal path. Bookkeeping replicates the coalesced-step prefill
                    // update right after the forward pass (vmerge_fed below).
                    // INK_FG_PROBE probe rows: appended after ALL chain rows, before prefill
                    // riders. Positions continue past each slot's chain end (cur_pos+nd+1 ...),
                    // mirroring the Floodgates mask-slot geometry (bidirectional-in-batch attention
                    // over the just-verified deep prefix). Positions beyond the chain end are
                    // discarded by rollback on partial acceptance and overwritten by subsequent
                    // decode on full acceptance — identical in kind to rejected verify rows.
                    fg_n_probe_rows = 0;
                    for (int s = 0; s < P; ++s) fg_probe_base[s] = -1;
                    if (fg_probe_rows > 0) {
                        for (int s = 0; s < P; ++s) {
                            if (nd_all[s] <= 0) continue;
                            auto& rq = reqs[s];
                            const int chain_end = rq.cur_pos + nd_all[s];
                            if (chain_end + fg_probe_rows >= eff_max_ctx) continue;
                            fg_probe_base[s] = batch.n_tokens;
                            for (int k = 1; k <= fg_probe_rows; ++k) {
                                batch.push(s, chain_end + k, fg_probe_tok, true);
                                ++fg_n_probe_rows;
                            }
                        }
                        mv_row_count += fg_n_probe_rows;
                    }

                    vmerge_fed.assign(P, 0);
                    if (verify_merge_prefill && n_pf > 0) {
                        static const int vmerge_cap = [] { const char* e = std::getenv("INK_VMERGE_CAP"); return e ? atoi(e) : 0; }();
                        // cut 3: the prefill budget is computed from the shared row budget
                        // (prefill_base = max(chunk_sz, n_active), clamped by prefill_cap
                        // whenever verify rows ride the same pass) and filled by the same
                        // helper the coalesced pass uses. Numerically parity-preserving:
                        // prefill_base >= chunk_sz always and mock/Metal default
                        // min_slot_chunk/prefill_cap make the extra clamps no-ops.
                        // INK_VMERGE_DEDUCT=1 opts into the design-pseudocode semantics
                        // (verify rows deduct from the budget) — see the cut-3 header.
                        int vmerge_budget = vmerge_cap > 0 ? vmerge_cap : std::max(chunk_sz, n_active);
                        if (prefill_cap > 0) vmerge_budget = std::min(vmerge_budget, prefill_cap);
                        if (vmerge_deduct) vmerge_budget = std::max(0, vmerge_budget - mv_row_count);
                        merged_img_embeds.clear();
                        fill_prefill_rows(vmerge_budget, /*decode_pass=*/false, vmerge_fed);
                        for (int s = 0; s < P; ++s) mv_row_count += vmerge_fed[s];
                        if (!merged_img_embeds.empty()) batch.img_embeds = merged_img_embeds.data();
                    }
                    if (rowbudget_log) {
                        int vr = 0;
                        for (int s = 0; s < P; ++s) if (nd_all[s] > 0) vr += nd_all[s] + 1;
                        int pf_rows = 0;
                        for (int s = 0; s < P; ++s) pf_rows += vmerge_fed[s];
                        fprintf(stderr, "[rowbudget] pass=vmerge eligible=%d depth=%d rows:verify=%d prefill=%d cap=%d rotated=%d\n",
                                n_spec_eligible, depth_alloc, vr, pf_rows, verify_row_cap, rotated ? 1 : 0);
                        // EMAK per-slot depth evidence: nd itself is the drafted depth, so the
                        // allocation is directly observable per slot without changing the line
                        // format consumed by the row-budget tests (this field only exists when on).
                        if (emak_cfg.on) {
                            fprintf(stderr, "[rowbudget] emak depths=");
                            bool first = true;
                            for (int s = 0; s < P; ++s) {
                                if (nd_all[s] <= 0) continue;
                                fprintf(stderr, "%ss%d:%d(ema=%.3g,obs=%d)", first ? "" : ",", s, nd_all[s],
                                        reqs[s].emak_acc, reqs[s].emak_obs);
                                first = false;
                            }
                            fprintf(stderr, "\n");
                        }
                    }
                    // End of merged-verify composition: the rows sit in `batch`, the chain
                    // bookkeeping in the hoisted per-iteration arrays. Composition viability
                    // means "the gate passed" — a pass that drafted nothing (n_spec == 0)
                    // is still viable; its fall-through happens inside execution, exactly
                    // as the if-chain's did.
                }
                return true;
            }
            return false;
        }
        };

        // PassComposer executor: forward the composed rows once, then consume — prefill
        // rows first (shared consume helper), then per-slot chain verification with
        // emissions, repairs and rollback. Body unchanged from the if-chain original.
        auto execute_verify_rows = [&]() -> PassStatus {
        if (n_spec <= 0) return PassStatus::FallThrough;
        {   // the two extra brace levels preserve the original indentation depth of the
        {   // moved body (n_spec/gate blocks now live in composition) — same cut-1 rule.
                    // Verify on fused argmax when every drafted slot is greedy + penalty-free
                    // (same path as single-slot verify): logits never materialize; 4B per row.
                    // Otherwise candidate rows (1KB/row); full logits only as the last fallback.
                    bool all_greedy = true;
                    for (int s = 0; s < P; ++s) {
                        if (nd_all[s] <= 0) continue;
                        if (!reqs[s].s.greedy() || reqs[s].s.penalties()) { all_greedy = false; break; }
                    }
                    static const bool amax_off = ink_env_on("STRATA_INK_NO_AMAX");
                    bool use_amax = !amax_off && all_greedy && backend.supports_greedy_argmax();
                    bool use_cand = !use_amax && cand_ok && all_greedy && backend.supports_candidates();
                    std::string ferr;
                    const double spec_t0 = now_s();
                    if (use_amax) {
                        use_amax = backend.forward_batch_argmax(batch, amax_ids, ferr);
                        if (!use_amax && !ferr.empty() && backend.last_failure_is_kv_growth()) {
                            proto("ERR fatal GPU error: %s", ferr.c_str());
                            return PassStatus::Fatal;
                        }
                        if (!use_amax) use_cand = cand_ok && all_greedy && backend.supports_candidates();
                    }
                    if (!use_amax && use_cand) {
                        use_cand = backend.forward_batch_cand(batch, cand, ferr);
                        if (!use_cand && cand.rows == 0 && !ferr.empty() && backend.last_failure_is_kv_growth()) {
                            proto("ERR fatal GPU error: %s", ferr.c_str());
                            return PassStatus::Fatal;
                        }
                    }
                    if (!use_amax && !use_cand) {
                        logits_buf.resize(static_cast<size_t>(mv_row_count) * V);
                        if (!backend.forward_batch(batch, logits_buf.data(), nullptr, ferr)) {
                            proto("ERR fatal GPU error: %s", ferr.c_str());
                            return PassStatus::Fatal;
                        }
                    }
                    const double spec_ms = (now_s() - spec_t0) * 1000.0;
                    // INK_VERROW_DUMP cost witness: one vf line per merged-verify forward.
                    // The verrow rows themselves carry no timing, and the D-cut
                    // pre-registration gate demands a MEASURED per-depth verify cost
                    // table (canonical-evidence q53) rather than the linear-estimate
                    // placeholder. rows = chain rows only (1 anchor + nd per drafted
                    // slot); prefill riders are reported separately so the calibrator
                    // can choose the cost model (verify-only rows vs forward total).
                    if (verrow_log) {
                        int pf_rows = 0;
                        for (int s = 0; s < P; ++s) pf_rows += vmerge_fed[s];
                        // rows = chain rows only: mv_row_count counts prefill riders too.
                        verrow_log << "{\"vf\":1,\"ms\":" << spec_ms
                                   << ",\"rows\":" << (mv_row_count - pf_rows)
                                   << ",\"pf\":" << pf_rows
                                   << ",\"nspec\":" << n_spec
                                   << ",\"amax\":" << (use_amax ? 1 : 0)
                                   << ",\"cand\":" << (use_cand ? 1 : 0)
                                   << "}\n";
                        verrow_log.flush();
                    }
                    // vmerge bookkeeping: the prefill rows that rode this forward are consumed -
                    // cut 3: the SAME consume_prefill_rows the coalesced pass uses (no more
                    // replicated copy). The coalesced pass then re-reads prefill_pos and
                    // never re-feeds these rows.
                    consume_prefill_rows(vmerge_fed, spec_ms);
                    // INK_FG_PROBE: dump probe-row argmax observations. Probe rows sit at the
                    // batch tail (all chain rows first); extraction mirrors the chain path —
                    // argmax on amax/cand paths is the verified greedy token itself; full-logits
                    // rows are host-argmaxed here for the dump only. Nothing is emitted,
                    // nothing affects acceptance or state.
                    if (verrow_log && fg_n_probe_rows > 0) {
                        int chain_rows = 0;
                        for (int s = 0; s < P; ++s) if (nd_all[s] > 0) chain_rows += nd_all[s] + 1;
                        for (int s = 0; s < P; ++s) {
                            if (fg_probe_base[s] < 0) continue;
                            auto& rq = reqs[s];
                            const int chain_end = rq.cur_pos + nd_all[s];
                            for (int k = 1; k <= fg_probe_rows; ++k) {
                                const int lr = fg_probe_base[s] + (k - 1);
                                int32_t ptok = -1;
                                if (use_amax) {
                                    ptok = amax_ids[static_cast<size_t>(lr)];
                                } else if (use_cand) {
                                    if (cand.finite[static_cast<size_t>(lr)] != 0)
                                        ptok = cand.idx[static_cast<size_t>(lr) * InkBackend::kInkCandidates];
                                } else {
                                    const float* lg = logits_buf.data() + static_cast<size_t>(lr) * V;
                                    if (finite_logits(lg, V)) {
                                        float best = lg[0]; ptok = 0;
                                        for (int vi = 1; vi < V; ++vi) if (lg[vi] > best) { best = lg[vi]; ptok = vi; }
                                    }
                                }
                                verrow_log << "{\"probe\":1,\"slot\":" << s
                                           << ",\"row\":" << lr
                                           << ",\"pos\":" << (chain_end + k)
                                           << ",\"k\":" << k
                                           << ",\"anchor_pos\":" << rq.cur_pos
                                           << ",\"nd\":" << nd_all[s]
                                           << ",\"mask_tok\":" << fg_probe_tok
                                           << ",\"argmax\":" << ptok
                                           << ",\"plen\":" << rq.prompt_len
                                           << ",\"ctxlen\":" << (rq.cur_pos + fg_probe_rows)
                                           << "}\n";
                            }
                        }
                        verrow_log.flush();
                    }
                    // verify per slot
                    int row_off = 0;
                    bool any_emitted = false;
                    // Per-pass consumption outcomes, indexed by slot: the acceptance loop fills them
                    // and the rollback/repair/playback phases below consume them. Scratch per pass —
                    // at most one merged-verify execution runs per iteration in either dispatch path.
                    std::vector<int> mv_accepted((size_t)P, 0);
                    std::vector<uint8_t> mv_done((size_t)P, 0);
                    std::vector<const char*> mv_fin((size_t)P, nullptr);
                    std::vector<int> mv_repair_idx((size_t)P, -1);
                    for (int s = 0; s < P; ++s) {
                        if (nd_all[s] <= 0) continue;
                        auto& rq = reqs[s];
                        const int nd = nd_all[s];
                        rq.drafts_offered += nd;
                        int accepted = 0;
                        bool done = false;
                        const char* fin = nullptr;
                        const int emak_acc0 = rq.drafts_accepted;
                        for (int i = 0; i <= nd; ++i) {
                            const int lr = row_off + i;
                            float* lg = (use_amax || use_cand) ? nullptr
                                        : logits_buf.data() + static_cast<size_t>(lr) * V;
                            if (use_amax ? amax_ids[static_cast<size_t>(lr)] < 0
                                        : (use_cand ? cand.finite[static_cast<size_t>(lr)] == 0
                                                     : !finite_logits(lg, V))) {
                                rq.cached_prefix.clear();
                                rq.prompt_ckpt_prefix.clear();
                                rq.shared_prefix.clear();
                                backend.reset_slot(rq.slot);
                                finish_req(rq, "nonfinite");
                                done = true;
                                break;
                            }
                            bool draft_ok = false;
                            int32_t tok;
                            if (use_amax) {
                                tok = amax_ids[static_cast<size_t>(lr)];
                                draft_ok = (i < nd) && (tok == draft_ids_all[s][i]);
                            } else if (use_cand) {
                                const float* cv = cand.val.data() + static_cast<size_t>(lr) * InkBackend::kInkCandidates;
                                const int32_t* ci = cand.idx.data() + static_cast<size_t>(lr) * InkBackend::kInkCandidates;
                                tok = sample_candidates(cv, ci, V, rq.s, rq.rng);
                                draft_ok = (i < nd) && (tok == draft_ids_all[s][i]);
                            } else {
                                tok = (i < nd)
                                    ? verify_draft_logits(lg, V, rq.s, rq.hist, rq.rng, draft_ids_all[s][i], draft_ok, &vsl,
                                                          mv_spec_sampled ? backend.dspark_sampled_row(rq.slot, i) : nullptr)
                                    : sample_logits(lg, V, rq.s, rq.hist, rq.rng, nullptr, &vsl);
                            }
                            if (verrow_log) {
                                const int32_t dtok = (i < nd) ? draft_ids_all[s][i] : -1;
                                if (use_cand) {
                                    const float* cv = cand.val.data() + static_cast<size_t>(lr) * InkBackend::kInkCandidates;
                                    const int32_t* ci = cand.idx.data() + static_cast<size_t>(lr) * InkBackend::kInkCandidates;
                                    verrow_log << "{\"slot\":" << s << ",\"row\":" << lr
                                               << ",\"pos\":" << (rq.cur_pos + i) << ",\"i\":" << i
                                               << ",\"draft\":" << dtok << ",\"tok\":" << tok
                                               << ",\"ok\":" << (draft_ok ? 1 : 0)
                                               << ",\"top1\":" << ci[0] << ",\"top1v\":" << cv[0]
                                               << ",\"top2\":" << ci[1] << ",\"top2v\":" << cv[1]
                                               << ",\"plen\":" << rq.prompt_len << ",\"ctxlen\":" << (rq.cur_pos + i)
                                               << "}\n";
                                } else {
                                    verrow_log << "{\"slot\":" << s << ",\"row\":" << lr
                                               << ",\"pos\":" << (rq.cur_pos + i) << ",\"i\":" << i
                                               << ",\"draft\":" << dtok << ",\"tok\":" << tok
                                               << ",\"ok\":" << (draft_ok ? 1 : 0)
                                               << ",\"plen\":" << rq.prompt_len << ",\"ctxlen\":" << (rq.cur_pos + i) << "}\n";
                                }
                            }
                            rq.hist.push_back(tok);
                            rq.gen_ids.push_back(tok);
                            rq.cached_prefix.push_back(i == 0 ? rq.next_tok : draft_ids_all[s][i - 1]);
                            ++rq.generated;
                            any_emitted = true;
                            if (rq.is_solo) proto("T %d", tok);
                            else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                            else proto("BT %d %d", rq.slot, tok);
                            if (is_stop_tok(tok)) { fin = "stop"; done = true; ++accepted; break; }
                            if (rq.generated >= rq.max_new) { fin = "length"; done = true; ++accepted; break; }
                            if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; ++accepted; break; }
                            if (i < nd && draft_ok) {
                                ++accepted;
                                ++rq.drafts_accepted;
                            } else {
                                rq.next_tok = tok;
                                ++accepted;
                                break;
                            }
                        }
                        row_off += nd + 1;
                        // EMAK: one acceptance observation per merged-verify pass for this slot.
                        emak_update(rq, rq.drafts_accepted - emak_acc0, nd);
                        mv_accepted[s] = accepted;
                        mv_done[s] = done;
                        mv_fin[s] = fin;
                    }
                    // ---- Phase separation for packed repair (dflash2v2-static-audits.md 1(c)(5)(ii)) ----
                    // The pre-packing loop interleaved rollback+repair per slot: slot s's repair forward
                    // ran before slot s+1's rollback. That order survived only by accident — a capture_taps
                    // forward rewrites dsp_frnn_tmp, and the ring-hit rollback path reads
                    // dsp_frnn_tmp[m_star] for the f_rnn restore, so a repair forward ahead of a LATER
                    // rollback is a correctness hazard whenever m_star lands inside the overwritten rows.
                    // The phases below enforce the safe order in both pack modes:
                    //   1. all rollbacks first (no forward runs between any two rollbacks),
                    //   2. repair demands collected, then ONE round of forwards (packed or serial),
                    //   3. per-slot emission playback and finalization in demand/slot order.
                    // Consumption-phase reads (logits/amax rows) are host-side copies of already-computed
                    // results, so deferring rollback/rollback ordering cannot skew acceptance resolution.
                    std::vector<RepairRow> rep_rows;
                    static const bool defer_repair = ink_env_on("INK_SPEC_DEFER_REPAIR");
                    for (int s = 0; s < P; ++s) {
                        if (nd_all[s] <= 0) continue;
                        auto& rq = reqs[s];
                        const int nd = nd_all[s];
                        const int accepted = mv_accepted[s];
                        if (mv_done[s] || accepted > nd) continue;
                        backend.rollback_slot(rq.slot, rq.cur_pos + accepted);
                        // Same repair contract as the single-slot block path above (#rejfix + #emitfix):
                        // feed the rejected row's correct token (ver_ids[accepted-1], already in
                        // rq.next_tok) with tap capture to repair the poisoned dsp_ctx entry, take
                        // the re-predicted continuation, and EMIT it - it is a real output token the
                        // verify loop does not cover.
                        // INK_SPEC_DEFER_REPAIR=1 (deferred dsp_ctx repair, same design as the
                        // single-slot block): the trunk state the repair forward would write is
                        // idempotently overwritten by next cycle's anchor row - same correction
                        // token, same position, capture_taps on - so the forward is skipped and
                        // the continuation arrives one cycle later as row0's winner. rollback and
                        // cur_pos bookkeeping are unchanged; rq.next_tok already carries the
                        // correction token, nothing else is needed here. The A/B cost under test:
                        // one poisoned-tap read by the pre-repair drafter.
                        // Defer and packing are mutually exclusive, not additive: defer leaves NO
                        // repair forward to pack (the demand collection below is skipped), so when
                        // both envs are set defer wins. Compare packing against the serial repair
                        // baseline, and defer against that same baseline — never against each other.
                        if (defer_repair && accepted >= 1 && accepted <= nd) {
                            static bool witness_once = false;
                            if (!witness_once) {
                                witness_once = true;
                                fprintf(stderr, "[defer-repair] first deferred partial-accept slot=%d\n", rq.slot);
                            }
                        } else if (accepted >= 1 && accepted <= nd) {
                            RepairRow rr;
                            rr.row = s;
                            rr.slot = rq.slot;
                            rr.pos = rq.cur_pos + accepted;
                            rr.in_tok = rq.next_tok;
                            rr.packable = rq.s.greedy() && !rq.s.penalties();
                            rep_rows.push_back(rr);
                            mv_repair_idx[s] = (int)rep_rows.size() - 1;
                        }
                    }
                    run_repair_rows(rep_rows);
                    for (int s = 0; s < P; ++s) {
                        if (nd_all[s] <= 0) continue;
                        auto& rq = reqs[s];
                        int accepted = mv_accepted[s];
                        bool done = mv_done[s];
                        const char* fin = mv_fin[s];
                        if (!done) {
                            if (mv_repair_idx[s] >= 0) {
                                const RepairRow& rr = rep_rows[(size_t)mv_repair_idx[s]];
                                if (rr.fired) {
                                    const int32_t best = rr.out_tok;
                                    const int32_t repair_in = rr.in_tok;
                                    rq.next_tok = best;
                                    ++accepted;
                                    rq.cached_prefix.push_back(repair_in);
                                    rq.hist.push_back(best);
                                    rq.gen_ids.push_back(best);
                                    ++rq.generated;
                                    any_emitted = true;
                                    if (rq.is_solo) proto("T %d", best);
                                    else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), best);
                                    else proto("BT %d %d", rq.slot, best);
                                    if (is_stop_tok(best)) { fin = "stop"; done = true; }
                                    else if (rq.generated >= rq.max_new) { fin = "length"; done = true; }
                                    else if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; }
                                }
                            }
                            rq.cur_pos += accepted;
                            if (spec_adapt) gov_step(rq, accepted, spec_ms);
                            if (fin) finish_req(rq, fin);
                        } else if (fin) {
                            finish_req(rq, fin);
                        }
                    }
                    if (any_emitted) {
                        // INK_SPEC_BATCH_PREFILL alternation: this pass consumed while a
                        // prefill was outstanding in separate-forward mode — the next
                        // iteration is owed to the coalesced pass so prompt rows advance
                        // (otherwise the priority chain starves prefill to zero progress).
                        if (spec_batch_prefill && !verify_merge_prefill && mv_n_pf > 0) sbp_yield_pending = true;
                        return PassStatus::Consumed;
                    }
        }
        }
        // Merged verify was viable by gate but drafted nothing (n_spec == 0) or produced no
        // emissions: the coalesced pass runs in the same iteration, as in the if-chain.
        return PassStatus::FallThrough;
        };

        // PassComposer executor entry: composition decides viability, execution runs it.
        auto run_merged_verify_pass = [&]() -> PassStatus {
            if (!compose_verify_rows()) return PassStatus::FallThrough;
            return execute_verify_rows();
        };

        // 3. Continuous Batched 48-Visit Step across ALL active slots (B = 1..64)!
        // Coalesces chunked-prefill tokens + decode tokens from every active request into ONE StepBatch!
        // PassComposer row composition: decode rows first (zero head-of-line blocking), then
        // prefill chunks filling the token budget round-robin. Text verbatim from the if-chain
        // original; only the ownership boundary is new. prefill_fed is the compose->consume
        // handoff (how many prompt rows each slot fed into this pass).
        auto compose_coalesced_rows = [&](std::vector<int>& prefill_fed) {
        batch.clear();
        batch.capture_taps = use_dspark;
        merged_img_embeds.clear();
        logit_slots.clear();
        int token_budget = std::max(chunk_sz, n_active);

        // First schedule 1 decode token for every decoding slot (zero head-of-line blocking!)
        for (int s = 0; s < P; ++s) {
            auto& rq = reqs[s];
            if (!rq.active || rq.prefill_pos < rq.prompt_len) continue;
            if (rq.cur_pos >= eff_max_ctx) {
                finish_req(rq, "length");
                continue;
            }
            batch.push(s, rq.cur_pos, rq.next_tok, true);
            logit_slots.push_back(s);
            --token_budget;
        }
        // While some slot decodes, a prompt is read at most `prefill_cap` tokens per step: one step then costs the decode tokens plus
        // that chunk, so the decoding slots keep their cadence while a long prompt is read (a 2048-token chunk was ~0.5 s per decode token).
        if (prefill_cap > 0 && !logit_slots.empty()) token_budget = std::min(token_budget, prefill_cap);

        // Then fill remaining budget with chunked-prefill tokens across prefilling slots
        // (round-robin) - cut 3: the shared fill helper; decode_pass=true so the prompt-final
        // row is a logits row for the decode machinery of this pass.
        fill_prefill_rows(token_budget, /*decode_pass=*/true, prefill_fed);
        if (!merged_img_embeds.empty()) batch.img_embeds = merged_img_embeds.data();
        };

        // PassComposer executor: forward the composed rows once, then consume logits per slot.
        // t_step0 is taken at the pass boundary (as in the if-chain original: after the
        // preamble, before row composition) so step_ms/prompt_ms accounting is unchanged in
        // meaning; the few microseconds of lambda construction are not protocol-visible.
        // First increment: execution is its own lambda taking the compose->consume handoff,
        // so the compositor dispatch (INK_PASS_COMPOSER=1) can invoke the identical
        // compose/execute pair through the unified seam. Body unchanged.
        auto execute_coalesced_rows = [&](std::vector<int>& prefill_fed, double t_step0) -> PassStatus {
        const int n_want = batch.count_logits();
        // Candidate rows (the 128 best logits of each wanted row, exact) instead of the full 200058-float rows, when the backend can and
        // no wanted slot needs its whole row (a penalty changes logits anywhere in it).  Many slots: 64 rows are 51 MB per step otherwise.
        bool use_cand = cand_ok && n_want > 0 && backend.supports_candidates();
        for (int wi = 0; use_cand && wi < n_want; ++wi) if (reqs[logit_slots[wi]].s.penalties()) use_cand = false;
        std::string ferr;
        bool fwd_ok = true;
        if (use_cand) {
            fwd_ok = backend.forward_batch_cand(batch, cand, ferr);
            if (!fwd_ok && cand.rows == 0) {   // nothing ran (no room for the candidate scratch): this and every later step takes the full-row path
                cand_ok = false;
                use_cand = false;
                fwd_ok = true;
            }
        }
        if (!use_cand) {
            logits_buf.resize(static_cast<size_t>(std::max(1, n_want)) * V);
            fwd_ok = backend.forward_batch(batch, n_want > 0 ? logits_buf.data() : nullptr, nullptr, ferr);
        }
        if (!fwd_ok) {
            // The global K/V could not grow (no room in the card, none to spill to): the engine is fine. End the requests whose positions
            // reach past what the K/V holds (reason "length": the context this card can serve), keep every other request, and go on (#6905).
            if (backend.last_failure_is_kv_growth()) {
                const int cap = backend.kv_capacity_tokens();
                bool ended = false;
                for (int i = 0; i < batch.n_tokens; ++i) {
                    const int s = batch.slot_ids[i];
                    if (batch.pos[i] >= cap && s >= 0 && s < P && reqs[s].active) {
                        std::fprintf(stderr, "[ink-serve] slot %d ended at %d tokens: %s\n", s, batch.pos[i], ferr.c_str());
                        finish_req(reqs[s], "length");
                        ended = true;
                    }
                }
                if (ended) return PassStatus::Consumed;
            }
            proto("ERR fatal GPU error: %s", ferr.c_str());
            return PassStatus::Fatal;
        }
        const double step_ms = (now_s() - t_step0) * 1000.0;

        // Update prefill progress & emit PP lines (+ save prompt-end checkpoint at prompt_len - 1 for #6627!)
        // cut 3: the shared consume helper - vmerge already ran the same update through it.
        consume_prefill_rows(prefill_fed, step_ms);

        struct SampleProf {
            bool on; double t0, fwd_ms; int rows; const InkBackend* bck;
            ~SampleProf() {
                if (!on || rows == 0) return;
                static double s_fwd = 0, s_smp = 0; static long s_n = 0, s_rows = 0;
                s_fwd += fwd_ms; s_smp += (now_s() - t0) * 1000.0; ++s_n; s_rows += rows;
                if (s_n % 64 == 0) {
                    const BackendStats bst = bck->stats();
                    fprintf(stderr, "[ink_serve PROF] %ld steps, %.1f logit rows avg: forward_batch %.2f ms, sampling+protocol %.2f ms per step",
                            s_n, (double)s_rows / s_n, s_fwd / s_n, s_smp / s_n);
                    if (bst.ee_total > 0)
                        fprintf(stderr, " | early-exit: fired %llu/%llu (%.0f%%), mean passes %.2f/3",
                                (unsigned long long)bst.ee_fired, (unsigned long long)bst.ee_total,
                                100.0 * (double)bst.ee_fired / (double)bst.ee_total,
                                (double)bst.ee_passes_run / (double)bst.ee_total);
                    fprintf(stderr, "\n");
                }
            }
        } smp_prof{ink_env_on("STRATA_INK_PROF"), now_s(), step_ms, n_want, &backend};

        // Sample next token for every slot that produced logits in this batch!
        for (int wi = 0; wi < n_want; ++wi) {
            const int s = logit_slots[wi];
            auto& rq = reqs[s];
            float* lg = use_cand ? nullptr : logits_buf.data() + static_cast<size_t>(wi) * V;
            if (use_cand ? cand.finite[static_cast<size_t>(wi)] == 0 : !finite_logits(lg, V)) {
                // Purge poisoned KV/ShortConv state so subsequent retries start clean (#879)!
                rq.cached_prefix.clear();
                rq.prompt_ckpt_prefix.clear();
                rq.shared_prefix.clear();
                backend.reset_slot(rq.slot);
                finish_req(rq, "nonfinite");
                continue;
            }
            const bool just_finished_prefill = (prefill_fed[s] > 0);
            if (!just_finished_prefill) {
                rq.cached_prefix.push_back(rq.next_tok);
                ++rq.cur_pos;
            }
            if (rq.max_new == 0) {
                finish_req(rq, "length");
                continue;
            }
            double lp = 0.0;
            double* lpp = rq.logprobs ? &lp : nullptr;
            int32_t tok = use_cand
                ? sample_candidates(cand.val.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates,
                                    cand.idx.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates, V, rq.s, rq.rng, lpp)
                : sample_logits(lg, V, rq.s, rq.hist, rq.rng, lpp, &vsl);
            rq.hist.push_back(tok);
            rq.gen_ids.push_back(tok);
            rq.next_tok = tok;
            ++rq.generated;

            const bool stop = is_stop_tok(tok);
            const bool hit_len = (rq.generated >= rq.max_new) || (rq.cur_pos + 1 >= eff_max_ctx);
            const bool hit_hold = (rq.s.hold_budget > 0 && rq.generated >= rq.s.hold_budget && tok != rq.s.hold_token_id);
            const bool hit_loop = cfg.anti_loop && detect_repetition_loop(rq.gen_ids);

            if (rq.is_solo) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                proto("T %d", tok);
                if (stop) finish_req(rq, "stop");
                else if (hit_hold) finish_req(rq, "hold");
                else if (hit_len) finish_req(rq, "length");
                else if (hit_loop) finish_req(rq, "stop");
            } else if (rq.is_ext_gen) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                if (rq.logprobs) proto("T %s %d %.6f", rq.req_id.c_str(), tok, lp);
                else proto("T %s %d", rq.req_id.c_str(), tok);
                if (stop || hit_loop) finish_req(rq, "stop");
                else if (hit_len) finish_req(rq, "length");
            } else {
                // Native Strata BGEN slot protocol: first token goes on control lines (T + DONE + BADM <slot> <cont>),
                // subsequent tokens stream asynchronously on slot lines (BT <slot> <id> ... BDONE <slot> ...)
                if (!rq.admitted) {
                    rq.decode_t0 = now_s();
                    const bool cont = !(stop || hit_len || hit_hold || hit_loop);
                    if (!rq.slot_read) proto("T %d", tok);
                    const char* fin = stop ? "stop" : hit_hold ? "hold" : hit_len ? "length" : hit_loop ? "stop" : "admit";
                    proto("DONE %d %d %.1f 0.0 %s 0 0 %d", rq.slot_read ? 0 : 1, rq.prompt_len, rq.prompt_ms, fin, rq.reused_tokens);
                    proto("BADM %d %d", rq.slot, cont ? 1 : 0);
                    if (rq.slot_read) proto("BT %d %d", rq.slot, tok);
                    rq.admitted = true;
                    if (!cont) {
                        if (rq.slot_read) proto("BDONE %d %d %s 0.0 read=%.1f", rq.slot, rq.generated, fin, rq.prompt_ms);
                        rq.active = false;
                    }
                } else {
                    if (just_finished_prefill) rq.decode_t0 = now_s();
                    proto("BT %d %d", rq.slot, tok);
                    if (stop) finish_req(rq, "stop");
                    else if (hit_hold) finish_req(rq, "hold");
                    else if (hit_len) finish_req(rq, "length");
                    else if (hit_loop) finish_req(rq, "stop");
                }
            }
        }
        if (spec_adapt && use_dspark && n_active == 1 && n_want == 1 && prefill_fed[sole_slot] == 0) {
            // one plain decode step: its whole cost, forward + host sampling + output
            const double ms = (now_s() - t_step0) * 1000.0;
            auto& rg = reqs[sole_slot];
            if (rg.gov_calib_left > 0) {
                --rg.gov_calib_left;
                if (rg.gov_calib_left < 3) gov_t_plain = (gov_t_plain <= 0.0) ? ms : std::min(gov_t_plain, ms);  // the first step may capture the graph
            } else {
                if (rg.gov_plain_left > 0) --rg.gov_plain_left;
                gov_t_plain = (gov_t_plain <= 0.0) ? ms : 0.9 * gov_t_plain + 0.1 * ms;
            }
        }
        return PassStatus::Consumed;
        };

        // PassComposer executor entry: composition then execution through the shared pair —
        // identical call sequence to the pre-split body.
        auto run_coalesced_pass = [&]() -> PassStatus {
            std::vector<int> prefill_fed(P, 0);
            double t_step0 = now_s();
            compose_coalesced_rows(prefill_fed);
            return execute_coalesced_rows(prefill_fed, t_step0);
        };

        // ---- PassComposer compositor seam (INK_PASS_COMPOSER=1, default off) ----
        //
        // The unified compose/execute interface the design doc's row model is built on.
        // This first increment is interface-only: for each kind the seam invokes the SAME
        // composition/execution lambdas the dispatch executors use, in the same order, so
        // the backend call sequence and protocol output are byte-identical by construction
        // (compile-time argument: same functions, same arguments, same decision points).
        //
        // compose_pass_rows(kind) — rows collection phase for one pass kind. Verify rows
        //   are draft-driven (the cut-1 coupling: chain rows do not exist before drafting),
        //   so composition includes the per-slot dspark_draft calls; prefill/decode rows
        //   are pure slot-state reads. The rows themselves live in the shared `batch` —
        //   hoisting them into PassRows is a later increment; the seam fixes OWNERSHIP
        //   first, storage second.
        // execute_pass_rows(rows) — 单次 forward + 分发 phase. Exactly one execute per
        //   viable composition; a non-viable composition is discarded before any row is
        //   composed, so nothing is ever half-executed.
        //
        // Deliberately not composited: SoloSpec (the fused tree step is not row-based),
        // cross-kind row mixing (position-exclusivity — a real merge needs the GPU
        // TPROF evidence the wave-28d amendment demands first), and any behavioral
        // change: the env gate selects a structural variant, never a numeric one.
        auto compose_pass_rows = [&](PassKind kind, PassRows& rows) {
            rows.viable = false;
            switch (kind) {
                case PassKind::Verify:
                    rows.kind = kind;
                    rows.viable = compose_verify_rows();
                    break;
                case PassKind::Coalesced:
                    rows.kind = kind;
                    rows.t_step0 = now_s();
                    rows.prefill_fed.assign(P, 0);
                    compose_coalesced_rows(rows.prefill_fed);
                    rows.viable = true;    // the coalesced pass is the always-available fallback
                    break;
            }
        };
        auto execute_pass_rows = [&](PassRows& rows) -> PassStatus {
            switch (rows.kind) {
                case PassKind::Verify:
                    return execute_verify_rows();
                case PassKind::Coalesced:
                    return execute_coalesced_rows(rows.prefill_fed, rows.t_step0);
            }
            return PassStatus::FallThrough;   // unreachable: PassKind is exhaustive
        };

        // ---- PassComposer dispatch: the unified priority function ----
        // SoloSpec > MergedVerify > Coalesced; the first pass that consumes the iteration wins.
        // A pass returning FallThrough yields to the next candidate within the same iteration
        // (the if-chain's fall-through contract); Fatal is the old `return 1`.
        // Because passes are position-exclusive (a consumed verify advances cur_pos past the
        // chain), a future unified row pass merges rows here, at this single decision point,
        // instead of editing the executors. Cut 3 already centralizes the row BUDGET above
        // the loop (verify_row_cap fair-share allocation + the shared prefill fill/consume);
        // what remains positional is only which pass consumes a token position.
        //
        // INK_PASS_COMPOSER=1 routes the row-based passes through the compositor seam
        // instead of the executor entries. The two dispatch shapes differ only in WHERE
        // compose/execute are invoked: the same viability predicates are evaluated in the
        // same order, and the same compose/execute lambda pairs run with the same
        // per-iteration state — so both paths are behavior-identical, and the default
        // path is the pre-increment text modulo the extraction itself (compile-time
        // equivalence argument in the commit message).
        if (pass_composer) {
            PassStatus st = PassStatus::FallThrough;
            if (solo_spec_gate()) st = run_solo_spec_pass();
            if (st == PassStatus::Fatal) return 1;
            if (st == PassStatus::Consumed) continue;
            PassRows vr{};
            compose_pass_rows(PassKind::Verify, vr);
            if (vr.viable) {
                st = execute_pass_rows(vr);
                if (st == PassStatus::Fatal) return 1;
                if (st == PassStatus::Consumed) continue;
            }
            PassRows cr{};
            compose_pass_rows(PassKind::Coalesced, cr);
            st = execute_pass_rows(cr);
            if (st == PassStatus::Fatal) return 1;
        } else {
            PassStatus st = PassStatus::FallThrough;
            if (solo_spec_gate()) st = run_solo_spec_pass();
            if (st == PassStatus::Fatal) return 1;
            if (st == PassStatus::Consumed) continue;
            st = run_merged_verify_pass();
            if (st == PassStatus::Fatal) return 1;
            if (st == PassStatus::Consumed) continue;
            st = run_coalesced_pass();
            if (st == PassStatus::Fatal) return 1;
        }
    }
    {
        const BackendStats bst = backend.stats();
        if (bst.ee_total > 0)
            fprintf(stderr, "[ink_serve EE] fired %llu/%llu (%.1f%%), mean passes %.3f/%d\n",
                    (unsigned long long)bst.ee_fired, (unsigned long long)bst.ee_total,
                    100.0 * (double)bst.ee_fired / (double)bst.ee_total,
                    (double)bst.ee_passes_run / (double)bst.ee_total,
                    c.num_passes);
    }
    return 0;
}

}  // namespace ink2
