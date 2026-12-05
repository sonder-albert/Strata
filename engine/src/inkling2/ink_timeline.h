// engine/src/inkling2/ink_timeline.h - Env-gated GPU sync-bubble timeline instrumentation.
//
// INK_TIMELINE=<file>: per-forward-cycle JSONL rows + aggregate bubble statistics.
//   Each forward cycle (prefill / decode / spec-verify / draft) is one row with wall,
//   dispatch-list build time (enc), GPU execution time, in-cycle host time and the
//   inter-forward gap on the serve thread. The GPU-vs-host split is what the
//   single-sync / concurrent-encoder port decision needs: sync bubbles are the
//   host segments where the GPU has no committed work.
//
// OFF semantics (default): one process-lifetime static bool read of getenv; the
//   instrumentation sites check it and skip everything else. No locks, no clocks,
//   no allocations on the hot path — bit- and timing-neutral.
//
// ON overhead: two clock reads + one fprintf/fflush per forward cycle (<<1% of a
//   multi-ms GPU step), plus one mutex that is uncontended in practice.
//
// Aggregation: at process exit an {"ev":"summary",...} row is appended to the file
//   and a human-readable table goes to stderr. SIGUSR1 requests a live dump of the
//   same summary on stderr (flag-based; dumped at the next forward boundary).
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink2 {
namespace tl {

inline double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct TlFrame {
    const char* kind = nullptr;  // "fwd" | "draft" | "mock_fwd" | "mock_draft"
    int m = 0;
    int tree = 0;
    double t_open = 0.0;         // host wall at frame entry
    double t_enc_end = 0.0;      // dispatch-list build finished (0 when never marked)
    double exec_wall_ms = 0.0;   // accumulated wall time inside run_graph* calls (encode+commit+wait)
    double gpu_ms = 0.0;         // accumulated GPU execution time (GPUEndTime-GPUStartTime)
    bool active = false;         // frame was opened under an active timeline
    bool closed = false;
};

struct TlAgg {
    long n = 0;
    double wall = 0, enc = 0, exec_wall = 0, gpu = 0, host = 0, gap = 0;
    std::vector<float> walls;    // reservoir for p50/p90 (capped, debug tool)
    std::vector<float> gaps;
};

struct TlState {
    FILE* fp = nullptr;
    std::mutex mu;
    double last_close = 0.0;
    long seq = 0;
    std::unordered_map<std::string, TlAgg> agg;
    bool summary_done = false;

    static double quantile(std::vector<float> v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const double idx = q * (v.size() - 1);
        const size_t lo = (size_t)idx;
        const size_t hi = std::min(lo + 1, v.size() - 1);
        const double f = idx - (double)lo;
        return v[lo] * (1.0 - f) + v[hi] * f;
    }

    void dump(FILE* out) {
        // one line per kind bucket + a TOTAL row
        std::vector<std::pair<std::string, TlAgg*>> rows;
        for (auto& [k, a] : agg) rows.push_back({k, &a});
        std::sort(rows.begin(), rows.end());
        TlAgg tot;
        for (auto& [k, a] : rows) {
            tot.n += a->n; tot.wall += a->wall; tot.enc += a->enc;
            tot.exec_wall += a->exec_wall; tot.gpu += a->gpu;
            tot.host += a->host; tot.gap += a->gap;
        }
        std::fprintf(out, "[ink TIMELINE] sync-bubble summary (ms per forward cycle):\n");
        std::fprintf(out, "  %-14s %7s %8s %8s %8s %8s %8s %8s %8s %8s\n",
                     "kind", "n", "wall", "enc", "execW", "gpu", "host", "gap", "gpu%", "p90wall");
        auto emit = [&](const char* nm, const TlAgg& a, const std::vector<float>& ws) {
            if (!a.n) return;
            const double n = (double)a.n;
            std::fprintf(out, "  %-14s %7ld %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %7.1f%% %8.2f\n",
                         nm, a.n, a.wall / n, a.enc / n, a.exec_wall / n, a.gpu / n,
                         a.host / n, a.gap / n, 100.0 * a.gpu / std::max(1e-9, a.wall + a.gap),
                         quantile(ws, 0.9));
        };
        for (auto& [k, a] : rows) emit(k.c_str(), *a, a->walls);
        std::vector<float> allw;
        for (auto& [k, a] : rows) allw.insert(allw.end(), a->walls.begin(), a->walls.end());
        emit("TOTAL", tot, allw);
        // Bubble decomposition: wall_time = enc + exec_wall + in-forward host + inter-forward gap.
        // exec_wall - gpu = the command-buffer commit+wait sync slack (encode inside run_graph,
        // commit latency, wait tail beyond GPUEnd). host + gap + (exec_wall-gpu) is the
        // single-sync recovery ceiling.
        if (tot.n) {
            const double n = (double)tot.n;
            const double slack = tot.exec_wall - tot.gpu;
            const double denom = tot.wall + tot.gap;
            std::fprintf(out, "  bubble decomposition (mean ms/cycle): enc %.2f + syncslack %.2f + host %.2f + gap %.2f"
                         " | gpu busy %.1f%% of cycle span, recoverable ceiling %.1f%%\n",
                         tot.enc / n, slack / n, tot.host / n, tot.gap / n,
                         100.0 * tot.gpu / std::max(1e-9, denom),
                         100.0 * (tot.enc + slack + tot.host + tot.gap) / std::max(1e-9, denom));
        }
        std::fflush(out);
    }

    void finalize() {
        std::lock_guard<std::mutex> lk(mu);
        if (summary_done || !fp) return;
        summary_done = true;
        TlAgg tot;
        for (auto& [k, a] : agg) {
            tot.n += a.n; tot.wall += a.wall; tot.enc += a.enc;
            tot.exec_wall += a.exec_wall; tot.gpu += a.gpu;
            tot.host += a.host; tot.gap += a.gap;
        }
        std::fprintf(fp, "{\"ev\":\"summary\",\"forwards\":%ld,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,"
                     "\"host_ms\":%.3f,\"gap_ms\":%.3f,\"enc_ms\":%.3f,\"syncslack_ms\":%.3f}\n",
                     tot.n, tot.wall, tot.gpu, tot.host, tot.gap, tot.enc,
                     tot.exec_wall - tot.gpu);
        std::fflush(fp);
        if (tot.n) dump(stderr);
    }
};

inline TlState* state() {
    static TlState st;
    return &st;
}

inline std::atomic<bool>*& sig_flag() {
    static std::atomic<bool>* p = nullptr;
    return p;
}

inline bool on() {
    // Process-lifetime one-time env read; the hot-path cost when OFF is this
    // single predictable branch (same pattern as INK_TPROF/INK_SEGPROF).
    //
    // Value semantics (INK_TIMELINE predates this instrumentation as a
    // presence-gated stderr segment profiler for tree-verify steps):
    //   - unset, empty, or a bare flag value ("1"/"true"/"yes"): legacy stderr
    //     profiler semantics, JSONL off — backward compatible.
    //   - a value that looks like a file path (contains '/' or ends in
    //     .jsonl/.json): JSONL timeline mode. The legacy stderr segment profiler
    //     is suppressed in this mode because it restructures the tree-verify
    //     command buffer into segments, which would perturb exactly the sync
    //     structure this instrumentation exists to measure.
    static const bool enabled = [] {
        const char* e = std::getenv("INK_TIMELINE");
        if (!e || !*e) return false;
        const std::string v = e;
        const bool bare = v == "1" || v == "true" || v == "yes";
        const bool pathy = v.find('/') != std::string::npos ||
            (v.size() >= 6 && v.compare(v.size() - 6, 6, ".jsonl") == 0) ||
            (v.size() >= 5 && v.compare(v.size() - 5, 5, ".json") == 0);
        if (bare || !pathy) return false;
        FILE* f = std::fopen(e, "a");
        if (!f) {
            std::fprintf(stderr, "[ink TIMELINE] cannot open %s, disabled\n", e);
            return false;
        }
        state()->fp = f;
        std::atexit([] { state()->finalize(); });
        // SIGUSR1: set a flag; the next forward boundary dumps the live summary.
        static std::atomic<bool> sigusr1{false};
        std::signal(SIGUSR1, [](int) { sigusr1.store(true, std::memory_order_relaxed); });
        sig_flag() = &sigusr1;
        return true;
    }();
    return enabled;
}

// True when INK_TIMELINE is present but JSONL mode is off: the legacy stderr
// segment profiler keeps its exact pre-instrumentation activation rule.
inline bool legacy_stderr_mode() {
    static const bool v = std::getenv("INK_TIMELINE") != nullptr && !on();
    return v;
}

// The innermost open frame on this thread: run_graph wrappers attribute GPU
// time to it. Debug-tool granularity, single-threaded serve loop in practice.
inline TlFrame*& current() {
    static thread_local TlFrame* cur = nullptr;
    return cur;
}

// Attribute one synchronous GPU submission round trip to the current frame:
// gpu_s is the command buffer's GPUEndTime-GPUStartTime, wall_s the host wall
// the submission call took (encode + commit + wait).
inline void note_gpu(double gpu_s, double wall_s) {
    TlFrame* fr = current();
    if (!fr || !fr->active) return;
    fr->gpu_ms += gpu_s * 1e3;
    fr->exec_wall_ms += wall_s * 1e3;
}

inline void poll_sigusr1() {
    auto* f = sig_flag();
    if (f && f->exchange(false, std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(state()->mu);
        state()->dump(stderr);
    }
}

inline void open(TlFrame& fr, const char* kind, int m, int tree) {
    fr = TlFrame{};
    fr.kind = kind;
    fr.m = m;
    fr.tree = tree;
    fr.active = true;
    fr.t_open = now_s();
    poll_sigusr1();
}

inline void mark_enc_end(TlFrame& fr) {
    if (!fr.active || fr.t_enc_end) return;
    fr.t_enc_end = now_s();
}

inline void close(TlFrame& fr) {
    if (!fr.active || fr.closed) return;
    fr.closed = true;
    const double t_close = now_s();
    const double wall_ms = (t_close - fr.t_open) * 1e3;
    const double enc_ms = fr.t_enc_end ? (fr.t_enc_end - fr.t_open) * 1e3 : 0.0;
    const double host_ms = std::max(0.0, wall_ms - enc_ms - fr.exec_wall_ms);
    auto* st = state();
    std::lock_guard<std::mutex> lk(st->mu);
    const double gap_ms = st->last_close > 0.0 ? std::max(0.0, (fr.t_open - st->last_close) * 1e3) : 0.0;
    st->last_close = t_close;
    if (st->fp) {
        std::fprintf(st->fp,
            "{\"ev\":\"fwd\",\"kind\":\"%s\",\"seq\":%ld,\"m\":%d,\"tree\":%d,"
            "\"t_open\":%.6f,\"wall_ms\":%.3f,\"enc_ms\":%.3f,\"exec_wall_ms\":%.3f,"
            "\"gpu_ms\":%.3f,\"host_ms\":%.3f,\"gap_ms\":%.3f}\n",
            fr.kind, ++st->seq, fr.m, fr.tree, fr.t_open, wall_ms, enc_ms,
            fr.exec_wall_ms, fr.gpu_ms, host_ms, gap_ms);
        std::fflush(st->fp);
    }
    char key[64];
    std::snprintf(key, sizeof key, "%s%sM%d", fr.kind, fr.tree ? "T" : "", std::min(fr.m, 64));
    TlAgg& a = st->agg[key];
    ++a.n;
    a.wall += wall_ms; a.enc += enc_ms; a.exec_wall += fr.exec_wall_ms;
    a.gpu += fr.gpu_ms; a.host += host_ms; a.gap += gap_ms;
    if (a.walls.size() < 4096) {
        a.walls.push_back((float)wall_ms);
        a.gaps.push_back((float)gap_ms);
    }
}

// RAII guard: closes the frame on every exit path, including error returns.
// Also pops the thread-current frame pointer the open() pushed.
struct TlGuard {
    TlFrame& fr;
    TlFrame* prev;
    explicit TlGuard(TlFrame& f) : fr(f), prev(current()) {
        if (fr.active) current() = &fr;
    }
    ~TlGuard() {
        close(fr);
        if (fr.active) current() = prev;
    }
    TlGuard(const TlGuard&) = delete;
    TlGuard& operator=(const TlGuard&) = delete;
};

}  // namespace tl
}  // namespace ink2
