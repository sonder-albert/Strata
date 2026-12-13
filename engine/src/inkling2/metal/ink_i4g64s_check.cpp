// ink_i4g64s_check.cpp - correctness harness for the I4G64S int4-group-64 symmetric-zneg
// GEMV kernels (ink_linear_i4g64s_mv1 / ink_linear_i4g64s_mv).
//
// Unlike the bitwise harnesses for fused-format replications, I4G64S has exactly ONE
// implementation per kernel (the format owner), so the contract here is:
//   |gpu - cpu_ref| <= 1e-4 rel  (fp32 reduction-order differences are expected and fine;
//   intra-pack determinism is what production needs since Q8 vs I4 is a lossy migration
//   governed by the quality gate, not by bit-identity).
// The CPU reference implements the dequant math per design/i4g64a-metal-kernel-spec.md:
//   out[r] = sum_g scale[g] * (sum_c q[c]*x[c] - zneg[g] * sum_c x[c]).
// Synthetic weights follow the converter layout exactly: fp16 scale plane, fp16 zneg
// plane, packed nibbles (lo nibble = even column).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <string>

#include "mtl_rt.h"

namespace {

// fp32 -> fp16 bits (round-to-nearest-even), enough for positive small-range values here.
uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;  // flush subnormals to zero (not hit in practice)
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half = sign | (uint32_t(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) half += 1;  // round to nearest even approximation
    return (uint16_t)half;
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    float out;
    uint32_t x;
    if (exp == 0) {
        out = std::ldexp(float(mant) / 1024.0f, -14);
        return (h & 0x8000u) ? -out : out;
    }
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    std::memcpy(&out, &x, 4);
    return out;
}

// Pack I4G64S exactly like tools/squant/trunk_int4_convert.py: asym-minmax affine in
// symmetric-zneg form. Returns blob and also the fp32 reference weights for verification.
std::vector<uint8_t> pack_i4g64s(int rows, int K, std::mt19937& rng, std::vector<float>& w_ref) {
    const int ng = K / 64;
    std::vector<uint8_t> buf((size_t)rows * ng * 4 + (size_t)rows * K / 2);
    uint16_t* scales = (uint16_t*)buf.data();
    uint16_t* znegs = scales + (size_t)rows * ng;
    uint8_t* packed = buf.data() + (size_t)rows * ng * 4;
    std::normal_distribution<float> nd(0.0f, 0.03f);
    w_ref.assign((size_t)rows * K, 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> wrow((size_t)K);
        for (int c = 0; c < K; ++c) wrow[c] = nd(rng);
        for (int g = 0; g < ng; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (int c = g * 64; c < g * 64 + 64; ++c) {
                mn = std::min(mn, wrow[c]);
                mx = std::max(mx, wrow[c]);
            }
            float sc = std::max((mx - mn) / 15.0f, 1e-12f);
            // fp16 round-trip of scale and min, as in the converter
            float sc16 = f16_to_f32(f32_to_f16(sc));
            float mn16 = f16_to_f32(f32_to_f16(mn));
            float zn = -mn16 / sc16;
            uint16_t zn16 = f32_to_f16(zn);
            scales[(size_t)r * ng + g] = f32_to_f16(sc);
            znegs[(size_t)r * ng + g] = zn16;
            float zn_rt = f16_to_f32(zn16);
            for (int c = g * 64; c < g * 64 + 64; ++c) {
                int q = (int)std::lround((wrow[c] - mn) / sc);
                q = std::max(0, std::min(15, q));
                const int byteidx = (r * K + c) / 2;
                if ((c & 1) == 0) packed[byteidx] = (packed[byteidx] & 0xF0) | (uint8_t)q;
                else packed[byteidx] = (packed[byteidx] & 0x0F) | (uint8_t)(q << 4);
                // reference weight = what the kernel will reconstruct
                wrow[c] = sc16 * ((float)q - zn_rt);
            }
        }
        for (int c = 0; c < K; ++c) w_ref[(size_t)r * K + c] = wrow[c];
    }
    return buf;
}

int run_case(mtl::Context& cx, int lib, int rows, int K, int M) {
    std::mt19937 rng(1237 + rows * 7 + K + M * 131);
    std::vector<float> w_ref;
    std::vector<uint8_t> blob = pack_i4g64s(rows, K, rng, w_ref);
    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);

    // CPU reference: y[m][r] = sum_c w_ref[r,c] * x[m,c]  (plain fp32 accumulation)
    std::vector<float> yref((size_t)M * rows, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += double(w_ref[(size_t)r * K + c]) * double(x[(size_t)m * K + c]);
            yref[(size_t)m * rows + r] = (float)acc;
        }

    mtl::Buffer wb = cx.alloc((blob.size() + 4095) & ~(size_t)4095);
    std::memcpy(wb.ptr, blob.data(), blob.size());
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer yb = cx.alloc((size_t)M * rows * 4);
    std::memset(yb.ptr, 0xCD, (size_t)M * rows * 4);

    const char* kname = (M == 1) ? "ink_linear_i4g64s_mv1" : "ink_linear_i4g64s_mv";
    if (getenv("I4CHECK_XQ8") && M == 1) kname = "ink_linear_i4g64s_mv1_xq8";
    mtl::Pipeline p = cx.pipeline(lib, kname);
    mtl::Dispatch d;
    d.barrier = true;
    d.p = &p;
    if (M == 1) {
        d.grid[0] = (uint32_t)((rows + 31) / 32);
    } else {
        d.grid[0] = (uint32_t)((rows + 15) / 16);
    }
    d.tg[0] = 256;
    int N = rows, Kk = K, Mm = M;
    d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb), mtl::Arg::B(yb),
              mtl::Arg::V(N), mtl::Arg::V(Kk), mtl::Arg::V(Mm)};
    std::vector<mtl::Dispatch> ds{d};
    cx.run_graph(ds);

    const float* got = (const float*)yb.ptr;
    int bad = 0;
    float worst_rel = 0.0f;
    for (size_t e = 0; e < (size_t)M * rows; ++e) {
        const float ref = yref[e];
        const float diff = std::fabs(got[e] - ref);
        const float rel = diff / std::max(std::fabs(ref), 1e-3f);
        worst_rel = std::max(worst_rel, rel);
        const float tol = (getenv("I4CHECK_XQ8") && M == 1) ? 3e-2f : 1e-4f;
        if (rel > tol && diff > tol) {
            if (bad < 5)
                printf("  MISMATCH elem %zu: got %.9g ref %.9g rel %.3g\n", e, got[e], ref, rel);
            ++bad;
        }
    }
    printf("[I4G64S-CHECK] rows=%d K=%d M=%d kernel=%s bad=%d worst_rel=%.3g %s\n",
           rows, K, M, kname, bad, worst_rel, bad ? "FAIL" : "PASS");
    cx.free(wb); cx.free(xb); cx.free(yb);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    fprintf(stderr, "[i4g64s-check] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) {
        fprintf(stderr, "[i4g64s-check] MSL compile failed: %s\n", why.c_str());
        return 2;
    }
    int fails = 0;
    // realistic trunk shapes: K=2304 (ng=36), K=2304 rows around the SWA boundary cases
    fails += run_case(cx, lib, 128, 2304, 1);   // exact TG multiple
    fails += run_case(cx, lib, 133, 2304, 1);   // ragged rows (h1/h2/h3 edges)
    fails += run_case(cx, lib, 3072, 2304, 1);  // wq scale
    fails += run_case(cx, lib, 384, 2304, 1);   // wr scale
    fails += run_case(cx, lib, 128, 2304, 2);
    fails += run_case(cx, lib, 133, 2304, 3);   // ragged rows + odd M
    fails += run_case(cx, lib, 512, 2304, 8);   // verify-window max
    printf("[I4G64S-CHECK] TOTAL %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
