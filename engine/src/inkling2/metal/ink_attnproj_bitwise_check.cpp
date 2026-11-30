// ink_attnproj_bitwise_check.cpp - GPU bitwise-equivalence harness for the fused attention
// projection kernels vs the unfused per-projection GEMV sequence.
//
// No .strata weights are loaded: everything here is synthetic fixed-seed data. The
// comparison contract is fused-output == unfused-output at the memcmp level for every
// output element, because both paths must perform the identical fp32 op sequence per row
// (see ink_attnproj_fused_mv in ink_metal_codecs.metal). A real-machine end-to-end
// --spec-check remains the production gate; this harness isolates the kernel-level claim
// while the GPU queue is busy serving.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mtl_rt.h"

namespace {

// Mirror of InkAttnProjFusedParams in ink_metal_codecs.metal / ink_metal_runner.h.
struct InkAttnProjFusedParams {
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

struct Proj {
    std::string name;
    int rows;
    bool is_f32;
    int xin;      // which x input block (0 = q/r/sink/gate shared, 1 = separate k input)
    int outidx;   // fused output buffer index
    size_t w_off; // byte offset inside the packed weight blob
};

// Pack one Q8_ROW tensor: [rows] fp32 scales then rows x K int8 quants.
std::vector<uint8_t> pack_q8(int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> buf((size_t)rows * 4 + (size_t)rows * K);
    float* scales = (float*)buf.data();
    int8_t* q = (int8_t*)(buf.data() + (size_t)rows * 4);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (int r = 0; r < rows; ++r) {
        scales[r] = ud(rng);
        for (int k = 0; k < K; ++k) q[(size_t)r * K + k] = (int8_t)qd(rng);
    }
    return buf;
}

std::vector<uint8_t> pack_f32(int rows, int K, std::mt19937& rng) {
    std::vector<uint8_t> buf((size_t)rows * K * 4);
    float* w = (float*)buf.data();
    std::normal_distribution<float> nd(0.0f, 0.03f);
    for (size_t i = 0; i < (size_t)rows * K; ++i) w[i] = nd(rng);
    return buf;
}

int run_case(mtl::Context& cx, int lib, int M, bool with_kv) {
    constexpr int K = 2304;
    std::mt19937 rng(20261130 + M * 131 + (with_kv ? 7 : 0));

    // SWA-case projections (6) or global-case-with-kv (8, exercising per-projection x offsets).
    std::vector<Proj> projs = {
        {"wq",   3072, false, 0, 0, 0},
        {"wk",   1024, false, 1, 1, 0},
        {"wv",   1024, false, 0, 2, 0},
        {"wr",    384, false, 0, 3, 0},
        {"sink",   24, true,  0, 4, 0},
        {"gate", 3072, false, 0, 5, 0},
    };
    if (with_kv) {
        projs.push_back({"ksc", 32, true, 1, 6, 0});
        projs.push_back({"vsc", 32, true, 0, 7, 0});
    }

    // Pack all weights into ONE buffer (as the sec1 shared buffer in production).
    std::vector<uint8_t> wblob;
    for (auto& pr : projs) {
        while (wblob.size() % 64) wblob.push_back(0);   // keep tensors 64B-aligned
        pr.w_off = wblob.size();
        std::vector<uint8_t> t = pr.is_f32 ? pack_f32(pr.rows, K, rng) : pack_q8(pr.rows, K, rng);
        wblob.insert(wblob.end(), t.begin(), t.end());
    }

    // Two x input blocks, each [M, K] contiguous (mirrors b_in3 slot-0 / slot-1 blocks).
    std::vector<float> x0((size_t)M * K), x1((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x0) v = xd(rng);
    for (auto& v : x1) v = xd(rng);

    mtl::Buffer wb = cx.alloc((wblob.size() + 4095) & ~(size_t)4095);
    std::memcpy(wb.ptr, wblob.data(), wblob.size());
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4 * 2);
    std::memcpy(xb.ptr, x0.data(), x0.size() * 4);
    std::memcpy((char*)xb.ptr + (size_t)M * K * 4, x1.data(), x1.size() * 4);

    const size_t x0_off = 0, x1_off = (size_t)M * K * 4;

    mtl::Buffer outs[8];
    bool outused[8] = {};
    for (size_t i = 0; i < projs.size(); ++i) {
        outs[projs[i].outidx] = cx.alloc((size_t)M * projs[i].rows * 4);
        outused[projs[i].outidx] = true;
    }
    for (int i = 0; i < 8; ++i)
        if (!outs[i].ptr) outs[i] = cx.alloc(4096);

    mtl::Pipeline p_q8mv = cx.pipeline(lib, "ink_linear_q8row_mv");
    mtl::Pipeline p_q8mv1 = cx.pipeline(lib, "ink_linear_q8row_mv1");
    mtl::Pipeline p_f32 = cx.pipeline(lib, "ink_linear_f32");
    mtl::Pipeline p_fuse1 = cx.pipeline(lib, "ink_attnproj_fused_mv1");
    mtl::Pipeline p_fusemv = cx.pipeline(lib, "ink_attnproj_fused_mv");

    // ---- Reference: unfused per-projection dispatches, exactly as push_trunk_linear does. ----
    std::vector<std::vector<float>> ref(projs.size());
    for (size_t i = 0; i < projs.size(); ++i) ref[i].assign((size_t)M * projs[i].rows, -777.0f);
    for (size_t i = 0; i < projs.size(); ++i) {
        const Proj& pr = projs[i];
        mtl::Buffer yb = cx.alloc((size_t)M * pr.rows * 4);
        std::memset(yb.ptr, 0xCD, (size_t)M * pr.rows * 4);
        mtl::Dispatch d;
        d.barrier = true;
        d.grid[1] = 1;
        if (M == 1) {
            if (pr.is_f32) {
                d.p = &p_f32;
                d.grid[0] = (uint32_t)((pr.rows + 3) / 4);
                d.grid[1] = (uint32_t)((M + 3) / 4);
                d.tg[0] = 128;
            } else {
                d.p = &p_q8mv1;
                d.grid[0] = (uint32_t)((pr.rows + 31) / 32);
                d.tg[0] = 256;
            }
        } else {
            if (pr.is_f32) {
                d.p = &p_f32;
                d.grid[0] = (uint32_t)((pr.rows + 3) / 4);
                d.grid[1] = (uint32_t)((M + 3) / 4);
                d.tg[0] = 128;
            } else {
                d.p = &p_q8mv;
                d.grid[0] = (uint32_t)((pr.rows + 15) / 16);
                d.tg[0] = 256;
            }
        }
        int N = pr.rows, Kk = K, Mm = M;
        mtl::Arg xarg = mtl::Arg::B(xb, pr.xin ? x1_off : x0_off);
        d.args = {mtl::Arg::B(wb, pr.w_off), xarg, mtl::Arg::B(yb),
                  mtl::Arg::V(N), mtl::Arg::V(Kk), mtl::Arg::V(Mm)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
        std::memcpy(ref[i].data(), yb.ptr, (size_t)M * pr.rows * 4);
        cx.free(yb);
    }

    // ---- Fused: one dispatch ----
    for (size_t i = 0; i < projs.size(); ++i)
        std::memset(outs[projs[i].outidx].ptr, 0xCD, (size_t)M * projs[i].rows * 4);
    {
        InkAttnProjFusedParams fp{};
        uint32_t rb = 0;
        for (size_t i = 0; i < projs.size(); ++i) {
            fp.w_off[i] = projs[i].w_off;
            fp.n_rows[i] = (uint32_t)projs[i].rows;
            fp.is_f32[i] = projs[i].is_f32 ? 1u : 0u;
            fp.x_off4[i] = (uint32_t)((projs[i].xin ? x1_off : x0_off) / 4);
            fp.out_idx[i] = (uint32_t)projs[i].outidx;
            fp.out_off[i] = 0;
            fp.rowbase[i] = rb;
            rb += (uint32_t)projs[i].rows;
        }
        fp.nproj = (uint32_t)projs.size();
        fp.total_rows = rb;
        mtl::Dispatch d;
        d.barrier = true;
        int xst = K;
        if (M == 1) {
            d.p = &p_fuse1;
            d.grid[0] = (rb + 31) / 32;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb),
                      mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                      mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                      mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                      mtl::Arg::V(fp), mtl::Arg::V(xst)};
        } else {
            d.p = &p_fusemv;
            d.grid[0] = (rb + 15) / 16;
            d.tg[0] = 256;
            int mm = M;
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb),
                      mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                      mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                      mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                      mtl::Arg::V(fp), mtl::Arg::V(xst), mtl::Arg::V(mm)};
        }
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }

    // ---- memcmp per element ----
    int mismatches = 0;
    size_t total_elems = 0;
    for (size_t i = 0; i < projs.size(); ++i) {
        const Proj& pr = projs[i];
        const float* got = (const float*)outs[projs[i].outidx].ptr;
        for (size_t e = 0; e < (size_t)M * projs[i].rows; ++e) {
            ++total_elems;
            uint32_t ga, ra;
            std::memcpy(&ga, &got[e], 4);
            std::memcpy(&ra, &ref[i][e], 4);
            if (ga != ra) {
                if (mismatches < 6)
                    printf("  MISMATCH %s elem %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n",
                           pr.name.c_str(), e, got[e], ga, ref[i][e], ra);
                ++mismatches;
            }
        }
    }
    printf("[%s] M=%d nproj=%zu elems=%zu mismatches=%d %s\n",
           with_kv ? "FUSE-CHECK-8proj" : "FUSE-CHECK-6proj",
           M, projs.size(), total_elems, mismatches, mismatches ? "FAIL" : "BITWISE-EXACT");

    cx.free(wb);
    cx.free(xb);
    for (int i = 0; i < 8; ++i) cx.free(outs[i]);
    return mismatches;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    fprintf(stderr, "[fuse-check] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) {
        fprintf(stderr, "[fuse-check] MSL compile failed: %s\n", why.c_str());
        return 2;
    }
    int bad = 0;
    for (int M : {1, 2, 3, 4, 5, 7, 8}) {
        bad += run_case(cx, lib, M, false);
        bad += run_case(cx, lib, M, true);
    }
    if (bad) {
        fprintf(stderr, "[fuse-check] FAILED: %d mismatched elements\n", bad);
        return 1;
    }
    printf("[fuse-check] PASS: fused output bitwise-identical to unfused GEMV sequence in all cases\n");
    return 0;
}
