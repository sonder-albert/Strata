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

// ---------------- INK_RMSFUSE_ATTN kernel-level check ----------------
// Compares, at the memcmp level:
//   reference: ink_rms_norm per slot + unfused per-projection GEMV reading the normed rows
//   fused:     ink_attnproj_fused_norm_mv1/_mv reading the PRE-norm rows, folding the norm
// The projection outputs AND the mirrored post-norm rows written into XN must both be
// bitwise identical. Mirrors the production has_msgs wiring: 3 x slots [M, 2304]
// contiguous (b_cat), per-projection input slot map {0,1,2,0,0,0,1,2}, norm weights
// distinct per slot for the non-SWA case and shared for the SWA case.

// Pack one SF4 (NVFP4-ish) tensor matching the ink_linear_sf4_mv1 layout:
// [16B hdr: h0,h1][N x K/2 nibbles, element e in byte e/2 low(even)/high(odd)][N x K/16 e4m3].
std::vector<uint8_t> pack_sf4(int rows, int K, std::mt19937& rng) {
    const int Kc = K >> 1, Ks = K >> 4;
    std::vector<uint8_t> buf(16 + (size_t)rows * Kc + (size_t)rows * Ks);
    float* hdr = (float*)buf.data();
    hdr[0] = 1.0f; hdr[1] = 1.0f;  // outer = 1
    uint8_t* codes = buf.data() + 16;
    uint8_t* scales = codes + (size_t)rows * Kc;
    std::uniform_int_distribution<int> cd(0, 15);
    for (size_t i = 0; i < (size_t)rows * Kc; ++i) {
        int lo = cd(rng), hi = cd(rng);
        codes[i] = (uint8_t)(lo | (hi << 4));
    }
    for (size_t i = 0; i < (size_t)rows * Ks; ++i) scales[i] = 0x38;  // e4m3 1.0
    return buf;
}

struct NProj {
    std::string name;
    int rows;
    int fmt;   // 0 = Q8_ROW, 1 = F32, 2 = SF4
    int xslot;
    int outidx;
    size_t w_off;
};

int run_norm_case(mtl::Context& cx, int lib_ops, int lib_codecs, int M, bool swa) {
    constexpr int K = 2304;
    std::mt19937 rng(20261202 + M * 97 + (swa ? 3 : 11));

    std::vector<NProj> projs = {
        {"wq",   3072, 0, 0, 0, 0},
        {"wk",   1024, (M == 1) ? 2 : 0, 1, 1, 0},   // SF4 only at M==1: production disables fusion for SF4 in the batch kernel
        {"wv",   1024, 0, 2, 2, 0},
        {"wr",    384, 1, 0, 3, 0},
        {"sink",   24, 1, 0, 4, 0},
        {"gate", 3072, 0, 0, 5, 0},
        {"ksc",    32, 1, 1, 6, 0},
        {"vsc",    32, 0, 2, 7, 0},
    };
    const int nproj = swa ? 6 : 8;

    std::vector<uint8_t> wblob;
    for (int i = 0; i < nproj; ++i) {
        auto& pr = projs[i];
        while (wblob.size() % 64) wblob.push_back(0);
        pr.w_off = wblob.size();
        std::vector<uint8_t> t = pr.fmt == 1 ? pack_f32(pr.rows, K, rng)
                               : pr.fmt == 2 ? pack_sf4(pr.rows, K, rng)
                                             : pack_q8(pr.rows, K, rng);
        wblob.insert(wblob.end(), t.begin(), t.end());
    }

    // 3 slots of pre-norm rows; SWA: identical content across slots; non-SWA: distinct.
    std::vector<float> xpre((size_t)3 * M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (size_t i = 0; i < (size_t)M * K; ++i) xpre[i] = xd(rng);
    for (int s = 1; s < 3; ++s)
        for (size_t i = 0; i < (size_t)M * K; ++i)
            xpre[(size_t)s * M * K + i] = swa ? xpre[i] : xd(rng);

    // 3 norm weight vectors.
    std::vector<float> nw((size_t)3 * K);
    std::uniform_real_distribution<float> wd(0.5f, 1.5f);
    for (auto& v : nw) v = wd(rng);

    mtl::Buffer wb = cx.alloc((wblob.size() + 4095) & ~(size_t)4095);
    std::memcpy(wb.ptr, wblob.data(), wblob.size());
    mtl::Buffer xb = cx.alloc((size_t)3 * M * K * 4);
    std::memcpy(xb.ptr, xpre.data(), xpre.size() * 4);
    mtl::Buffer nwb = cx.alloc((size_t)3 * K * 4);
    std::memcpy(nwb.ptr, nw.data(), nw.size() * 4);

    // Post-norm buffers: reference (xn_ref) and fused-kernel mirror (xn_fused).
    const size_t xbytes = (size_t)3 * M * K * 4;
    mtl::Buffer xn_ref = cx.alloc(xbytes);
    mtl::Buffer xn_fused = cx.alloc(xbytes);
    std::memset(xn_ref.ptr, 0xCD, xbytes);
    std::memset(xn_fused.ptr, 0xCD, xbytes);

    mtl::Pipeline p_rms = cx.pipeline(lib_ops, "ink_rms_norm");
    mtl::Pipeline p_q8mv = cx.pipeline(lib_codecs, "ink_linear_q8row_mv");
    mtl::Pipeline p_q8mv1 = cx.pipeline(lib_codecs, "ink_linear_q8row_mv1");
    mtl::Pipeline p_sf4mv1 = cx.pipeline(lib_codecs, "ink_linear_sf4_mv1");
    mtl::Pipeline p_f32 = cx.pipeline(lib_codecs, "ink_linear_f32");
    mtl::Pipeline p_fn1 = cx.pipeline(lib_codecs, "ink_attnproj_fused_norm_mv1");
    mtl::Pipeline p_fnmv = cx.pipeline(lib_codecs, "ink_attnproj_fused_norm_mv");

    // ---- Reference step 1: standalone ink_rms_norm per slot, exactly as production. ----
    {
        std::vector<mtl::Dispatch> ds;
        for (int s = 0; s < 3; ++s) {
            mtl::Dispatch d;
            d.barrier = (s == 0);
            d.p = &p_rms;
            d.grid[0] = (uint32_t)M;
            d.tg[0] = 256;
            int D = K;
            d.args = {mtl::Arg::B(xb, (size_t)s * M * K * 4), mtl::Arg::B(nwb, (size_t)s * K * 4),
                      mtl::Arg::B(xn_ref, (size_t)s * M * K * 4), mtl::Arg::V(D)};
            ds.push_back(d);
        }
        cx.run_graph(ds);
    }

    // ---- Reference step 2: unfused per-projection GEMV on the normed rows. ----
    mtl::Buffer outs[8];
    for (int i = 0; i < 8; ++i) outs[i] = cx.alloc((size_t)M * 3072 * 4);
    std::vector<std::vector<float>> ref(nproj);
    for (int i = 0; i < nproj; ++i) ref[i].assign((size_t)M * projs[i].rows, -777.0f);
    for (int i = 0; i < nproj; ++i) {
        const NProj& pr = projs[i];
        mtl::Buffer yb = cx.alloc((size_t)M * pr.rows * 4);
        std::memset(yb.ptr, 0xCD, (size_t)M * pr.rows * 4);
        mtl::Dispatch d;
        d.barrier = true;
        if (M == 1) {
            if (pr.fmt == 1) {
                d.p = &p_f32;
                d.grid[0] = (uint32_t)((pr.rows + 3) / 4);
                d.grid[1] = 1;
                d.tg[0] = 128;
            } else if (pr.fmt == 2) {
                d.p = &p_sf4mv1;
                d.grid[0] = (uint32_t)((pr.rows + 31) / 32);
                d.tg[0] = 256;
            } else {
                d.p = &p_q8mv1;
                d.grid[0] = (uint32_t)((pr.rows + 31) / 32);
                d.tg[0] = 256;
            }
        } else {
            if (pr.fmt == 1) {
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
        d.args = {mtl::Arg::B(wb, pr.w_off),
                  mtl::Arg::B(xn_ref, (size_t)pr.xslot * M * K * 4),
                  mtl::Arg::B(yb), mtl::Arg::V(N), mtl::Arg::V(Kk), mtl::Arg::V(Mm)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
        std::memcpy(ref[i].data(), yb.ptr, (size_t)M * pr.rows * 4);
        cx.free(yb);
    }

    // ---- Fused: single dispatch on the PRE-norm rows. ----
    for (int i = 0; i < 8; ++i) std::memset(outs[i].ptr, 0xCD, (size_t)M * 3072 * 4);
    {
        InkAttnProjFusedParams fp{};
        uint32_t rb = 0;
        for (int i = 0; i < nproj; ++i) {
            fp.w_off[i] = projs[i].w_off;
            fp.n_rows[i] = (uint32_t)projs[i].rows;
            fp.is_f32[i] = (uint32_t)projs[i].fmt;
            fp.x_off4[i] = (uint32_t)((size_t)projs[i].xslot * M * K);
            fp.out_idx[i] = (uint32_t)projs[i].outidx;
            fp.out_off[i] = 0;
            fp.rowbase[i] = rb;
            rb += (uint32_t)projs[i].rows;
        }
        fp.nproj = (uint32_t)nproj;
        fp.total_rows = rb;
        mtl::Dispatch d;
        d.barrier = true;
        int xst = K, mm = M;
        if (M == 1) {
            d.p = &p_fn1;
            d.grid[0] = (rb + 31) / 32;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb),
                      mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                      mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                      mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                      mtl::Arg::V(fp), mtl::Arg::V(xst),
                      mtl::Arg::B(xn_fused),
                      mtl::Arg::B(nwb, 0), mtl::Arg::B(nwb, (size_t)K * 4), mtl::Arg::B(nwb, (size_t)2 * K * 4),
                      mtl::Arg::V(mm)};
        } else {
            d.p = &p_fnmv;
            d.grid[0] = (rb + 15) / 16;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb),
                      mtl::Arg::B(outs[0]), mtl::Arg::B(outs[1]), mtl::Arg::B(outs[2]),
                      mtl::Arg::B(outs[3]), mtl::Arg::B(outs[4]), mtl::Arg::B(outs[5]),
                      mtl::Arg::B(outs[6]), mtl::Arg::B(outs[7]),
                      mtl::Arg::V(fp), mtl::Arg::V(xst), mtl::Arg::V(mm),
                      mtl::Arg::B(xn_fused),
                      mtl::Arg::B(nwb, 0), mtl::Arg::B(nwb, (size_t)K * 4), mtl::Arg::B(nwb, (size_t)2 * K * 4)};
        }
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }

    // ---- Compare projections + mirrored post-norm rows. ----
    int mismatches = 0;
    size_t total_elems = 0;
    auto cmp = [&](const char* what, const float* got, const float* want, size_t n) {
        for (size_t e = 0; e < n; ++e) {
            ++total_elems;
            uint32_t ga, ra;
            std::memcpy(&ga, &got[e], 4);
            std::memcpy(&ra, &want[e], 4);
            if (ga != ra) {
                if (mismatches < 6)
                    printf("  MISMATCH %s elem %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n",
                           what, e, got[e], ga, want[e], ra);
                ++mismatches;
            }
        }
    };
    for (int i = 0; i < nproj; ++i) {
        cmp(projs[i].name.c_str(), (const float*)outs[projs[i].outidx].ptr, ref[i].data(),
            (size_t)M * projs[i].rows);
    }
    cmp("xn_mirror", (const float*)xn_fused.ptr, (const float*)xn_ref.ptr, (size_t)3 * M * K);

    printf("[NORM-FUSE-%s] M=%d nproj=%d elems=%zu mismatches=%d %s\n",
           swa ? "SWA" : "GLOBAL", M, nproj, total_elems, mismatches,
           mismatches ? "FAIL" : "BITWISE-EXACT");

    cx.free(wb); cx.free(xb); cx.free(nwb); cx.free(xn_ref); cx.free(xn_fused);
    for (int i = 0; i < 8; ++i) cx.free(outs[i]);
    return mismatches;
}

// ---------------- INK_SF4_TGLUT kernel-level check ----------------
// Compares ink_linear_sf4_tglut_mv1/_mv against the stock ink_linear_sf4_mv1/_mv
// at the memcmp level. The contract is stronger than numerical equality: the LUT
// entries are exact fp16 encodings of the fp32 kE2M1 values, converted back to
// fp32 before the identical float4/dot/fma sequence, so every output bit must match.
int run_sf4_tglut_case(mtl::Context& cx, int lib_codecs, int N, int K, int M) {
    std::mt19937 rng(20261202 + N * 17 + K * 3 + M * 101);
    std::vector<uint8_t> wt = pack_sf4(N, K, rng);
    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);

    mtl::Buffer wb = cx.alloc((wt.size() + 4095) & ~(size_t)4095);
    std::memcpy(wb.ptr, wt.data(), wt.size());
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer y_ref = cx.alloc((size_t)M * N * 4);
    mtl::Buffer y_lut = cx.alloc((size_t)M * N * 4);
    std::memset(y_ref.ptr, 0xCD, (size_t)M * N * 4);
    std::memset(y_lut.ptr, 0xCD, (size_t)M * N * 4);

    const char* stock_name = (M == 1) ? "ink_linear_sf4_mv1" : "ink_linear_sf4_mv";
    const char* tglut_name = (M == 1) ? "ink_linear_sf4_tglut_mv1" : "ink_linear_sf4_tglut_mv";
    mtl::Pipeline p_stock = cx.pipeline(lib_codecs, stock_name);
    mtl::Pipeline p_tglut = cx.pipeline(lib_codecs, tglut_name);

    for (int pass = 0; pass < 2; ++pass) {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = pass ? &p_tglut : &p_stock;
        d.tg[0] = 256;
        if (M == 1) {
            d.grid[0] = (uint32_t)((N + 31) / 32);
        } else {
            d.grid[0] = (uint32_t)((N + 15) / 16);
        }
        int Nn = N, Kk = K, Mm = M;
        d.args = {mtl::Arg::B(wb), mtl::Arg::B(xb), mtl::Arg::B(pass ? y_lut : y_ref),
                  mtl::Arg::V(Nn), mtl::Arg::V(Kk), mtl::Arg::V(Mm)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }

    int mismatches = 0;
    const float* got = (const float*)y_lut.ptr;
    const float* ref = (const float*)y_ref.ptr;
    for (size_t e = 0; e < (size_t)M * N; ++e) {
        uint32_t ga, ra;
        std::memcpy(&ga, &got[e], 4);
        std::memcpy(&ra, &ref[e], 4);
        if (ga != ra) {
            if (mismatches < 6)
                printf("  MISMATCH sf4_tglut elem %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n",
                       e, got[e], ga, ref[e], ra);
            ++mismatches;
        }
    }
    printf("[SF4-TGLUT] N=%d K=%d M=%d elems=%zu mismatches=%d %s\n",
           N, K, M, (size_t)M * N, mismatches, mismatches ? "FAIL" : "BITWISE-EXACT");

    cx.free(wb); cx.free(xb); cx.free(y_ref); cx.free(y_lut);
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
    std::string why_ops;
    int lib_ops = cx.compile_try({kernel_dir + "/ink_metal_ops.metal"}, "", false, &why_ops);
    if (lib_ops < 0) {
        fprintf(stderr, "[fuse-check] ops MSL compile failed: %s\n", why_ops.c_str());
        return 2;
    }
    int bad = 0;
    for (int M : {1, 2, 3, 4, 5, 7, 8}) {
        bad += run_case(cx, lib, M, false);
        bad += run_case(cx, lib, M, true);
    }
    for (int M : {1, 2, 3, 5, 8}) {
        bad += run_norm_case(cx, lib_ops, lib, M, false);
        bad += run_norm_case(cx, lib_ops, lib, M, true);
    }
    // SF4 threadgroup-LUT parity. Shapes cover the production projection rows and
    // the M=1 / M<=8 / M>8 kernel branches plus non-multiple N tails.
    bad += run_sf4_tglut_case(cx, lib, 3072, 2304, 1);
    bad += run_sf4_tglut_case(cx, lib, 1024, 2304, 2);
    bad += run_sf4_tglut_case(cx, lib, 1024, 2304, 8);
    bad += run_sf4_tglut_case(cx, lib, 3072, 2304, 12);
    bad += run_sf4_tglut_case(cx, lib, 33, 256, 1);
    bad += run_sf4_tglut_case(cx, lib, 17, 512, 9);
    if (bad) {
        fprintf(stderr, "[fuse-check] FAILED: %d mismatched elements\n", bad);
        return 1;
    }
    printf("[fuse-check] PASS: fused output bitwise-identical to unfused GEMV sequence in all cases\n");
    return 0;
}
