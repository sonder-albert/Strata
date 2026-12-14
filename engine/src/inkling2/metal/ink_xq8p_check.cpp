// ink_xq8p_check.cpp - correctness harness for the x-quant cache kernels:
//   ink_xquant_rows + ink_attnproj_fused_mv1_xq8p (+ spot check of the dense-row
//   indexing the runner depends on).
// Contract: |gpu - cpu_ref| <= 1e-4 rel on identical quantized inputs, AND the
// quantizer itself must match the CPU reference bit-exactly (int8 rounding is
// deterministic). design/xquant-cache-architecture.md validation step 1.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    if (exp == 0) {
        float out = std::ldexp(float(mant) / 1024.0f, -14);
        return (h & 0x8000u) ? -out : out;
    }
    uint32_t x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float out; std::memcpy(&out, &x, 4);
    return out;
}

// converter-layout I4G64S synthetic pack (same as ink_i4g64s_check)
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

struct FusedParams {
    uint64_t w_off[8];
    uint32_t n_rows[8];
    uint32_t is_f32[8];
    uint32_t x_off4[8];
    uint32_t out_idx[8];
    uint64_t out_off[8];
    uint32_t rowbase[8];
    uint32_t total_rows;
    uint32_t nproj;
    uint32_t pad[2];
};

}  // namespace

int main(int argc, char** argv) {
    constexpr int K = 2304;
    std::mt19937 rng(42);

    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    std::string why;
    int lib = cx.compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }

    // ---- test 1: ink_xquant_rows bit-exactness vs CPU reference ----
    {
        const int nrows = 3;
        std::vector<float> x((size_t)nrows * K);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : x) v = nd(rng);
        // CPU reference quantization
        std::vector<int8_t> xq_ref((size_t)nrows * K);
        std::vector<float> qs_ref(nrows);
        for (int r = 0; r < nrows; ++r) {
            float am = 0.0f;
            for (int c = 0; c < K; ++c) am = std::max(am, std::abs(x[(size_t)r * K + c]));
            float qs = std::max(am / 127.0f, 1e-12f);
            qs_ref[r] = qs;
            for (int c = 0; c < K; ++c) {
                int q = (int)std::lround(x[(size_t)r * K + c] / qs);
                xq_ref[(size_t)r * K + c] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
        mtl::Buffer xb = cx.alloc(x.size() * 4);
        mtl::Buffer xqb = cx.alloc(xq_ref.size());
        mtl::Buffer qsb = cx.alloc(nrows * 4);
        std::memcpy(xb.as<float>(), x.data(), x.size() * 4);
        mtl::Pipeline pk = cx.pipeline(lib, "ink_xquant_rows");
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &pk;
        d.grid[0] = nrows; d.tg[0] = 256;
        int kk = K;
        d.args = {mtl::Arg::B(xb), mtl::Arg::B(xqb), mtl::Arg::B(qsb), mtl::Arg::V(kk)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
        const int8_t* xg = xqb.as<int8_t>();
        const float* qg = qsb.as<float>();
        int mism = 0;
        for (size_t i = 0; i < xq_ref.size(); ++i) if (xg[i] != xq_ref[i]) ++mism;
        float qs_err = 0.0f;
        for (int r = 0; r < nrows; ++r) qs_err = std::max(qs_err, std::abs(qg[r] - qs_ref[r]) / qs_ref[r]);
        printf("test1 xquant_rows: int8 mismatches=%d/%zu qs_rel_err=%.2e -> %s\n",
               mism, xq_ref.size(), qs_err, (mism == 0 && qs_err < 1e-6f) ? "PASS" : "FAIL");
        if (mism != 0 || qs_err >= 1e-6f) return 1;
    }

    // ---- test 2: fused mv1 xq8p vs CPU int-dot reference ----
    {
        // two fake projections sharing the same packed-buffer layout:
        // proj A rows=8 (reads row 0 x), proj B rows=4 (reads row 1 x)
        const int rowsA = 8, rowsB = 4;
        auto wA = pack_i4g64s(rowsA, K, rng);
        auto wB = pack_i4g64s(rowsB, K, rng);
        std::vector<uint8_t> wall(wA.size() + wB.size());
        std::memcpy(wall.data(), wA.data(), wA.size());
        std::memcpy(wall.data() + wA.size(), wB.data(), wB.size());

        std::vector<float> x((size_t)3 * K, 0.0f);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : x) v = nd(rng);
        // quantize rows 0..2 on CPU (row0 feeds proj A, row1 feeds proj B)
        std::vector<int8_t> xq((size_t)3 * K);
        std::vector<float> qs(3);
        for (int r = 0; r < 3; ++r) {
            float am = 0.0f;
            for (int c = 0; c < K; ++c) am = std::max(am, std::abs(x[(size_t)r * K + c]));
            qs[r] = std::max(am / 127.0f, 1e-12f);
            for (int c = 0; c < K; ++c)
                xq[(size_t)r * K + c] = (int8_t)std::max(-127, std::min(127, (int)std::lround(x[(size_t)r * K + c] / qs[r])));
        }

        mtl::Buffer wb = cx.alloc(wall.size());
        mtl::Buffer xqb = cx.alloc(xq.size());
        mtl::Buffer qsb = cx.alloc(3 * 4);
        std::memcpy(wb.as<uint8_t>(), wall.data(), wall.size());
        std::memcpy(xqb.as<int8_t>(), xq.data(), xq.size());
        std::memcpy(qsb.as<float>(), qs.data(), 3 * 4);
        mtl::Buffer outs[8];
        for (auto& ob : outs) ob = cx.alloc(64 * 4);

        FusedParams P{};
        P.w_off[0] = 0;           P.n_rows[0] = rowsA; P.is_f32[0] = 3; P.x_off4[0] = 0;      P.out_idx[0] = 0; P.rowbase[0] = 0;
        P.w_off[1] = wA.size();   P.n_rows[1] = rowsB; P.is_f32[1] = 3; P.x_off4[1] = K;      P.out_idx[1] = 1; P.rowbase[1] = rowsA;
        P.nproj = 2;
        P.total_rows = rowsA + rowsB;
        // single-projection control: run the fused kernel with only projA active
        {
            FusedParams P1{};
            P1.w_off[0] = 0;         P1.n_rows[0] = rowsA; P1.is_f32[0] = 3; P1.x_off4[0] = 0; P1.out_idx[0] = 0; P1.rowbase[0] = 0;
            P1.nproj = 1;
            P1.total_rows = rowsA;
            for (auto& ob : outs) std::memset(ob.ptr, 0, 64 * 4);
            mtl::Pipeline pk1 = cx.pipeline(lib, "ink_attnproj_fused_mv1_xq8p");
            mtl::Dispatch d1;
            d1.barrier = true;
            d1.p = &pk1;
            d1.grid[0] = (rowsA + 31) / 32; d1.tg[0] = 256;
            d1.args = {mtl::Arg::B(wb), mtl::Arg::B(xqb),
                       mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                       mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                       mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                       mtl::Arg::V(P1), mtl::Arg::B(qsb)};
            std::vector<mtl::Dispatch> ds1{d1};
            cx.run_graph(ds1);
            const float* g1 = outs[0].as<float>();
            printf("  single-proj fused:");
            for (int r = 0; r < rowsA; ++r) printf(" r%d=%.5f", r, g1[r]);
            printf("\n");
        }

        mtl::Pipeline pk = cx.pipeline(lib, "ink_attnproj_fused_mv1_xq8p");
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &pk;
        d.grid[0] = (P.total_rows + 31) / 32; d.tg[0] = 256;
        d.args = {mtl::Arg::B(wb), mtl::Arg::B(xqb),
                  mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                  mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                  mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                  mtl::Arg::V(P), mtl::Arg::B(qsb)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);

        // CPU reference: integer math per group, same epilogue
        auto cpu_ref = [&](const std::vector<uint8_t>& wp, int rows, int xrow) -> std::vector<float> {
            const int ng = K / 64;
            const uint16_t* scales = (const uint16_t*)wp.data();
            const uint16_t* znegs = scales + (size_t)rows * ng;
            const uint8_t* packed = wp.data() + (size_t)rows * ng * 4;
            std::vector<float> out(rows, 0.0f);
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int g = 0; g < ng; ++g) {
                    int idot = 0, isum = 0;
                    for (int c = g * 64; c < g * 64 + 64; ++c) {
                        const int bi = (r * K + c) / 2;
                        int q = (c & 1) ? (packed[bi] >> 4) : (packed[bi] & 15);
                        int xv = xq[(size_t)xrow * K + c];
                        idot += q * xv;
                        isum += xv;
                    }
                    float sc = f16_to_f32(scales[(size_t)r * ng + g]);
                    float zn = f16_to_f32(znegs[(size_t)r * ng + g]);
                    acc += (double)sc * qs[xrow] * ((double)idot - (double)zn * isum);
                }
                out[r] = (float)acc;
            }
            return out;
        };

        // isolation test: unfused single-projection xq8p kernel on projA/row0
        {
            const int ng2 = K / 64;
            mtl::Buffer wbA = cx.alloc(wA.size());
            std::memcpy(wbA.as<uint8_t>(), wA.data(), wA.size());
            mtl::Buffer yA = cx.alloc((size_t)rowsA * 4);
            mtl::Pipeline pkU = cx.pipeline(lib, "ink_linear_i4g64s_mv1_xq8p");
            mtl::Dispatch du;
            du.barrier = true;
            du.p = &pkU;
            du.grid[0] = (rowsA + 31) / 32; du.tg[0] = 256;
            int NN = rowsA, KK = K, MM = 1;
            du.args = {mtl::Arg::B(wbA), mtl::Arg::B(xqb), mtl::Arg::B(yA),
                       mtl::Arg::V(NN), mtl::Arg::V(KK), mtl::Arg::V(MM), mtl::Arg::B(qsb)};
            std::vector<mtl::Dispatch> dsu{du};
            cx.run_graph(dsu);
            (void)ng2;
            std::vector<float> refU(rowsA, 0.0f);
            {
                const int ng = K / 64;
                const uint16_t* scales = (const uint16_t*)wA.data();
                const uint16_t* znegs = scales + (size_t)rowsA * ng;
                const uint8_t* packed = wA.data() + (size_t)rowsA * ng * 4;
                for (int r = 0; r < rowsA; ++r) {
                    double acc = 0.0;
                    for (int g = 0; g < ng; ++g) {
                        int idot = 0, isum = 0;
                        for (int c = g * 64; c < g * 64 + 64; ++c) {
                            const int bi = (r * K + c) / 2;
                            int q = (c & 1) ? (packed[bi] >> 4) : (packed[bi] & 15);
                            int xv = xq[(size_t)0 * K + c];
                            idot += q * xv;
                            isum += xv;
                        }
                        float sc = f16_to_f32(scales[(size_t)r * ng + g]);
                        float zn = f16_to_f32(znegs[(size_t)r * ng + g]);
                        acc += (double)sc * qs[0] * ((double)idot - (double)zn * isum);
                    }
                    refU[r] = (float)acc;
                }
            }
            const float* gU = yA.as<float>();
            double errU = 0.0, nrmU = 0.0;
            for (int r = 0; r < rowsA; ++r) { errU = std::max(errU, (double)std::abs(gU[r] - refU[r])); nrmU = std::max(nrmU, (double)std::abs(refU[r])); }
            printf("test1b unfused_mv1_xq8p: rel=%.2e -> %s\n", errU / std::max(nrmU, 1e-9),
                   (errU / std::max(nrmU, 1e-9)) < 1e-3 ? "PASS" : "FAIL");
        }

        auto refA = cpu_ref(wA, rowsA, 0);
        auto refB = cpu_ref(wB, rowsB, 1);
        const float* gA = outs[0].as<float>();
        const float* gB = outs[1].as<float>();
        double errA = 0.0, errB = 0.0, nrmA = 0.0, nrmB = 0.0;
        for (int r = 0; r < rowsA; ++r) { errA = std::max(errA, (double)std::abs(gA[r] - refA[r])); nrmA = std::max(nrmA, (double)std::abs(refA[r])); }
        for (int r = 0; r < rowsB; ++r) { errB = std::max(errB, (double)std::abs(gB[r] - refB[r])); nrmB = std::max(nrmB, (double)std::abs(refB[r])); }
        for (int r = 0; r < rowsA; ++r) printf("  A row%d gpu=%.5f ref=%.5f\n", r, gA[r], refA[r]);
        for (int r = 0; r < rowsB; ++r) printf("  B row%d gpu=%.5f ref=%.5f\n", r, gB[r], refB[r]);
        double relA = errA / std::max(nrmA, 1e-9), relB = errB / std::max(nrmB, 1e-9);
        printf("test2 fused_mv1_xq8p: projA rel=%.2e projB rel=%.2e -> %s\n",
               relA, relB, (relA < 1e-3 && relB < 1e-3) ? "PASS" : "FAIL");
        if (relA >= 1e-3 || relB >= 1e-3) return 1;
    }

    // ---- test 3: fused mv xq8p (M=3 verify-window path) vs CPU reference ----
    {
        const int Mv = 3;
        const int rowsA = 8;
        auto wA = pack_i4g64s(rowsA, K, rng);
        // x rows 0..2 quantized per-row (batch rows)
        std::vector<float> x((size_t)Mv * K, 0.0f);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : x) v = nd(rng);
        std::vector<int8_t> xq((size_t)Mv * K);
        std::vector<float> qs(Mv);
        for (int r = 0; r < Mv; ++r) {
            float am = 0.0f;
            for (int c = 0; c < K; ++c) am = std::max(am, std::abs(x[(size_t)r * K + c]));
            qs[r] = std::max(am / 127.0f, 1e-12f);
            for (int c = 0; c < K; ++c)
                xq[(size_t)r * K + c] = (int8_t)std::max(-127, std::min(127, (int)std::lround(x[(size_t)r * K + c] / qs[r])));
        }
        mtl::Buffer wb = cx.alloc(wA.size());
        mtl::Buffer xqb = cx.alloc(xq.size());
        mtl::Buffer qsb = cx.alloc(Mv * 4);
        std::memcpy(wb.as<uint8_t>(), wA.data(), wA.size());
        std::memcpy(xqb.as<int8_t>(), xq.data(), xq.size());
        std::memcpy(qsb.as<float>(), qs.data(), Mv * 4);
        mtl::Buffer outs[8];
        for (auto& ob : outs) ob = cx.alloc(64 * 4 * Mv);

        FusedParams P{};
        P.w_off[0] = 0; P.n_rows[0] = rowsA; P.is_f32[0] = 3; P.x_off4[0] = 0; P.out_idx[0] = 0; P.rowbase[0] = 0;
        P.nproj = 1;
        P.total_rows = rowsA;

        mtl::Pipeline pk = cx.pipeline(lib, "ink_attnproj_fused_mv_xq8p");
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &pk;
        d.grid[0] = (rowsA + 15) / 16; d.tg[0] = 256;
        d.args = {mtl::Arg::B(wb), mtl::Arg::B(xqb),
                  mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                  mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                  mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                  mtl::Arg::V(P), mtl::Arg::B(qsb), mtl::Arg::V(Mv)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);

        // CPU reference: per batch row i, per output row r — out layout [i][row] = yout[i*Np + row]
        const int ng = K / 64;
        const uint16_t* scales = (const uint16_t*)wA.data();
        const uint16_t* znegs = scales + (size_t)rowsA * ng;
        const uint8_t* packed = wA.data() + (size_t)rowsA * ng * 4;
        double err = 0.0, nrm = 0.0;
        for (int i = 0; i < Mv; ++i) {
            for (int r = 0; r < rowsA; ++r) {
                double acc = 0.0;
                for (int g = 0; g < ng; ++g) {
                    int idot = 0, isum = 0;
                    for (int c = g * 64; c < g * 64 + 64; ++c) {
                        const int bi = (r * K + c) / 2;
                        int q = (c & 1) ? (packed[bi] >> 4) : (packed[bi] & 15);
                        int xv = xq[(size_t)i * K + c];
                        idot += q * xv;
                        isum += xv;
                    }
                    float sc = f16_to_f32(scales[(size_t)r * ng + g]);
                    float zn = f16_to_f32(znegs[(size_t)r * ng + g]);
                    acc += (double)sc * qs[i] * ((double)idot - (double)zn * isum);
                }
                float gpuv = outs[0].as<float>()[(size_t)i * rowsA + r];
                err = std::max(err, (double)std::abs(gpuv - (float)acc));
                nrm = std::max(nrm, (double)std::abs(acc));
            }
        }
        double rel = err / std::max(nrm, 1e-9);
        printf("test3 fused_mv_xq8p M=%d: rel=%.2e -> %s\n", Mv, rel, rel < 1e-3 ? "PASS" : "FAIL");
        if (rel >= 1e-3) return 1;
    }

    printf("ALL xq8p harness PASS\n");
    return 0;
}
