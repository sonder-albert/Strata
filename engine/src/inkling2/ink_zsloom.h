// ink_zsloom.h - loom-zeroshot probe (INK_ZSLOOM): zero-training vertical-information
// injection, shared constants/env parsing for the metal runner and the mock backend.
// Design: docs/inkling-optimization/research/loom-zeroshot-probe-design.md
//
// Design interpretations fixed here (the design text leaves these open):
//   * Entity = the PRE-injection attention output slice out[ll, pass, head] (the raw
//     kernel output including the fused sigmoid(gate_attn) scaling). Injection for layer
//     ll is added on the gate OUTPUT side: attn_out += alpha * T(entity) pre-o_proj.
//     Because both the entity and the current layer's own attention output carry the
//     trained sigmoid-gate damping, the path stays inside the damped regime the design
//     mandates (no bypass arm).
//   * Source layer = the nearest available upstream entity (layer ll-1, same pass) —
//     "最近邻实体" of the ±2 locality radius. Layer ll=0 of each pass has no upstream
//     same-pass entity yet and is injected with nothing. ±2 capacity is reserved via
//     the registry layout but v1 reads nearest-only.
//   * Source head: INK_ZSLOOM_PICK=middle (default, fixed head 12) or uniform
//     (deterministic uniform sample per (pos, layer, pass, query-head); positional index,
//     not RNG state, so the choice is reproducible).
//   * Modes: identity = alpha FORCED to 1.0 (bare-reuse literature control);
//     scalar = alpha * e (hand-scan calibration); rmsnorm = alpha * RMSNorm(e)
//     (direction-normalized, per-head eps=1e-6, fp32).
//   * alpha == 0.0 emits ZERO extra dispatches in the metal runner — bit-identical to
//     baseline construction, not merely mathematically zero (anti-vacuity).
//   * Speculative tree steps: injection is SKIPPED entirely (registry write and inject
//     both off) — per-token registry semantics are undefined across tree branches.
//   * Multi-row same-slot steps (verify/prefill): only the maximum-position row per slot
//     writes the registry (host-computed mask), avoiding intra-dispatch write races.
//     Every row is still injected. Decode M==1 per slot is the reference behavior.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ink2 {
namespace zsl {

inline constexpr int kCoreLen = 12;      // loop-core physical layers per pass
inline constexpr int kPasses = 3;
inline constexpr int kHeads = 24;
inline constexpr int kHeadDim = 128;
inline constexpr int kMidHead = 12;      // fixed middle head (n_head/2)

enum Mode : int { kOff = 0, kIdentity = 1, kScalar = 2, kRmsNorm = 3 };
enum Pick : int { kMiddle = 0, kUniform = 1 };

struct Cfg {
    Mode mode = kOff;
    Pick pick = kMiddle;
    float alpha = 0.0f;
    bool active() const { return mode != kOff; }
    // identity is the bare-reuse control: alpha is forced to 1.0 regardless of the
    // env value (the literature-control arm is a scaling-free copy).
    float eff_alpha() const { return mode == kIdentity ? 1.0f : alpha; }
    // zero-injection short-circuit: scalar/rmsnorm at alpha 0 must emit nothing.
    bool injects() const { return mode == kIdentity || alpha != 0.0f; }
};

// INK_ZSLOOM=<mode>,<alpha>   mode: identity|scalar|rmsnorm   alpha: float
// INK_ZSLOOM_PICK=middle|uniform   (default middle)
// Malformed values are inactive-with-warning (never silently active, never fatal).
inline Cfg parse_env() {
    Cfg c;
    const char* e = std::getenv("INK_ZSLOOM");
    if (!e || !*e) return c;
    std::string s(e);
    const size_t comma = s.find(',');
    const std::string ms = comma == std::string::npos ? s : s.substr(0, comma);
    float alpha = 0.0f;
    bool alpha_ok = false;
    if (comma != std::string::npos) {
        char* end = nullptr;
        alpha = std::strtof(s.c_str() + comma + 1, &end);
        alpha_ok = end != s.c_str() + comma + 1;
    }
    if (ms == "identity") c.mode = kIdentity;
    else if (ms == "scalar") c.mode = kScalar;
    else if (ms == "rmsnorm") c.mode = kRmsNorm;
    if (c.mode == kOff || !alpha_ok) {
        std::fprintf(stderr, "[ink ZSLOOM] INK_ZSLOOM='%s' malformed (want <identity|scalar|rmsnorm>,<alpha>) — probe INACTIVE\n",
                     s.c_str());
        c.mode = kOff;
        return c;
    }
    c.alpha = alpha;
    if (const char* p = std::getenv("INK_ZSLOOM_PICK")) {
        if (!std::strcmp(p, "uniform")) c.pick = kUniform;
        else if (std::strcmp(p, "middle"))
            std::fprintf(stderr, "[ink ZSLOOM] INK_ZSLOOM_PICK='%s' unknown (want middle|uniform) — using middle\n", p);
    }
    return c;
}

// Deterministic source-head pick. uniform mode hashes (pos, pass, layer_local, query_head)
// into 0..23 — positional index only, no RNG state, so GPU kernel, mock backend and the
// python regression mirror all reproduce the exact same choice.
inline uint32_t pick_hash(uint32_t pos, uint32_t pass, uint32_t ll, uint32_t hq) {
    uint32_t x = pos * 2654435761u ^ pass * 40503u ^ ll * 101u ^ hq * 37u;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x % (uint32_t)kHeads;
}

inline int pick_head(Pick pick, int pos, int pass, int ll, int hq) {
    if (pick == kUniform) return (int)pick_hash((uint32_t)pos, (uint32_t)pass, (uint32_t)ll, (uint32_t)hq);
    return kMidHead;
}

// ---- INK_TEST_ZSLOOM deterministic entity constants ----
// The mock backend has no attention math; with INK_TEST_ZSLOOM=1 the registry WRITE path
// stores these constants instead of hash-derived attention analogs, so the registry
// indexing (write layer/pass/head placement + read indexing) remains load-bearing while
// the exact injected values are reproducible in the python mirror bit-for-bit.
// const(pass,ll,h,d) = ((pass*7 + ll*3 + h) % 16 - 8) / 64 + d / 4096, exactly
// representable in fp64 (denominators are powers of two).
inline double test_entity_val(int pass, int ll, int h, int d) {
    const int a = (pass * 7 + ll * 3 + h) % 16 - 8;
    return (double)a / 64.0 + (double)d / 4096.0;
}

// Attention-analog entity content for the non-test mock path: splitmix64 of the recurrent
// state at ingest folded with (pass,ll,h,d), mapped to [-1,1). Deterministic per written
// token, so registry freshness wiring is live (never used for the exact mirror — only for
// determinism / alpha=0 regression).
inline double analog_entity_val(uint64_t r, int pass, int ll, int h, int d) {
    uint64_t x = r + 0x9E3779B97F4A7C15ull + (uint64_t)pass * 0x100000001B3ull
               + (uint64_t)ll * 0xC2B2AE35ull + (uint64_t)h * 0x165667B1ull + (uint64_t)d * 0x27D4EB2Full;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

}  // namespace zsl
}  // namespace ink2
