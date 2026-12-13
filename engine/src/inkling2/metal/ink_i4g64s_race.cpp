// ink_i4g64s_race.cpp - throughput race for I4G64S mv1 kernel variants at production shapes.
// Measures wall time per kernel over many iterations on the biggest trunk projection
// (wq 3072x2304) and the fused-row-mix shape. No .strata weights; synthetic fixed-seed.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mtl_rt.h"

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half = sign | (uint32_t(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) half += 1;
    return (uint16_t)half;
}
float f16_to_f32(uint16_t h) {
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    if (exp == 0) {
        float out = std::ldexp(float(mant) / 1024.0f, -14);
        return (h & 0x8000u) ? -out : out;
    }
    uint32_t x = (uint32_t(h & 0x8000u) << 16) | ((exp - 15 + 127) << 23) | (mant << 13);
    float out; std::memcpy(&out, &x, 4);
    return out;
}

std::vector<uint8_t> pack_i4g64s(int rows, int K, std::mt19937& rng) {
    const int ng = K / 64;
    std::vector<uint8_t> buf((size_t)rows * ng * 4 + (size_t)rows * K / 2);
    uint16_t* scales = (uint16_t*)buf.data();
    uint16_t* znegs = scales + (size_t)rows * ng;
    uint8_t* packed = buf.data() + (size_t)rows * ng * 4;
    std::normal_distribution<float> nd(0.0f, 0.03f);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> wrow((size_t)K);
        for (int c = 0; c < K; ++c) wrow[c] = nd(rng);
        for (int g = 0; g < ng; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (int c = g * 64; c < g * 64 + 64; ++c) { mn = std::min(mn, wrow[c]); mx = std::max(mx, wrow[c]); }
            float sc = std::max((mx - mn) / 15.0f, 1e-12f);
            float sc16 = f16_to_f32(f32_to_f16(sc));
            float mn16 = f16_to_f32(f32_to_f16(mn));
            float zn = -mn16 / sc16;
            scales[(size_t)r * ng + g] = f32_to_f16(sc);
            znegs[(size_t)r * ng + g] = f32_to_f16(zn);
            for (int c = g * 64; c < g * 64 + 64; ++c) {
                int q = std::max(0, std::min(15, (int)std::lround((wrow[c] - mn) / sc)));
                const int bi = (r * K + c) / 2;
                if ((c & 1) == 0) packed[bi] = (packed[bi] & 0xF0) | (uint8_t)q;
                else packed[bi] = (packed[bi] & 0x0F) | (uint8_t)(q << 4);
            }
        }
    }
    return buf;
}

double race(mtl::Context& cx, int lib, const char* kname, bool prequant,
            int rows, int K, int iters, mtl::Buffer& wb, mtl::Buffer& xb,
            mtl::Buffer& xqb, mtl::Buffer& qsb, mtl::Buffer& yb) {
    mtl::Pipeline p = cx.pipeline(lib, kname);
    int N = rows, Kk = K, Mm = 1;
    // warmup + xquant prekernel (excluded from timing — production cost amortizes across 6 projs)
    {
        mtl::Pipeline px = cx.pipeline(lib, "ink_i4_xquant_row");
        mtl::Dispatch dx;
        dx.barrier = true;
        dx.p = &px;
        dx.grid[0] = 1; dx.tg[0] = 256;
        dx.args = {mtl::Arg::B(xb), mtl::Arg::B(xqb), mtl::Arg::B(qsb), mtl::Arg::V(Kk)};
        std::vector<mtl::Dispatch> ds{dx};
        cx.run_graph(ds);
    }
    // steady-state: chain all iterations inside ONE command graph (barrier=false except
    // first), otherwise per-launch overhead (~50-100us) swamps the kernel's true cost at
    // these sizes and the measurement reflects driver overhead, not throughput.
    std::vector<mtl::Dispatch> ds;
    for (int it = 0; it < iters; ++it) {
        mtl::Dispatch d;
        d.barrier = (it == 0);
        d.p = &p;
        d.grid[0] = (uint32_t)((rows + 31) / 32);
        d.tg[0] = 256;
        if (prequant) {
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xqb), mtl::Arg::B(yb),
                      mtl::Arg::V(N), mtl::Arg::V(Kk), mtl::Arg::V(Mm), mtl::Arg::B(qsb)};
        } else {
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb), mtl::Arg::B(yb),
                      mtl::Arg::V(N), mtl::Arg::V(Kk), mtl::Arg::V(Mm)};
        }
        ds.push_back(std::move(d));
    }
    auto t0 = std::chrono::steady_clock::now();
    cx.run_graph(ds);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    fprintf(stderr, "[i4-race] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }

    const int rows = 3072, K = 2304, iters = 60;
    std::mt19937 rng(42);
    std::vector<uint8_t> blob = pack_i4g64s(rows, K, rng);
    std::vector<float> x((size_t)K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);
    // int8 xquant on CPU for the prequant kernel
    float amax = 0; for (float v : x) amax = std::max(amax, std::fabs(v));
    float qs = amax / 127.0f;
    std::vector<int8_t> xq((size_t)K);
    for (int c = 0; c < K; ++c) xq[c] = (int8_t)std::max(-127, std::min(127, (int)std::lround(x[c] / qs)));

    mtl::Buffer wb = cx.alloc((blob.size() + 4095) & ~(size_t)4095);
    std::memcpy(wb.ptr, blob.data(), blob.size());
    mtl::Buffer xb = cx.alloc((size_t)K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer xqb = cx.alloc((size_t)K);
    std::memcpy(xqb.ptr, xq.data(), xq.size());
    mtl::Buffer qsb = cx.alloc(16);
    std::memset(qsb.ptr, 0, 16);
    mtl::Buffer yb = cx.alloc((size_t)rows * 4);

    struct Case { const char* name; const char* kernel; bool prequant; };
    Case cases[] = {
        {"fp32-x   (current)", "ink_linear_i4g64s_mv1", false},
        {"xq8-pergroup", "ink_linear_i4g64s_mv1_xq8", false},
        {"xq8-prequant", "ink_linear_i4g64s_mv1_xq8p", true},
    };
    // q8row baseline for byte-level reference (same tensor row count, 1B/col instead of 0.5625B/col)
    printf("[I4-RACE] shape %dx%d iters=%d (ms per launch)\n", rows, K, iters);
    for (auto& c : cases) {
        double ms = race(cx, lib, c.kernel, c.prequant, rows, K, iters, wb, xb, xqb, qsb, yb);
        // bytes per launch: scales+zneg planes + nibbles
        double mb = (double)((size_t)rows * (K / 64) * 4 + (size_t)rows * K / 2) / 1e6;
        printf("  %-18s %8.3f ms  (%5.1f GB/s payload)\n", c.name, ms, mb / ms);
    }
    cx.free(wb); cx.free(xb); cx.free(xqb); cx.free(qsb); cx.free(yb);
    return 0;
}
