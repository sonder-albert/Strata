// ink_bf16w_bitwise_check.cpp - GPU bitwise-equivalence harness for the FMT_BF16X
// exact-order kernels vs their F32 reference kernels (Target B: native-BF16
// controller/router weight reads).
//
// No .strata weights are loaded: everything here is synthetic fixed-seed data.
// Contract: for every output element, bf16w_output == f32_output at the memcmp level,
// because bf16 -> f32 widening is exact and the bf16w kernels replicate the F32
// kernels' lane assignment and reduction order instruction-for-instruction. A single
// mismatch refutes the "bit-identical by construction" claim (e.g. the compiler
// contracted a different FMA sequence in one variant) and must be investigated
// before the repacked weights ship.
//
// Usage: ./ink_bf16w_bitwise_check <dir containing ink_metal_codecs.metal + ink_metal_ops.metal>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mtl_rt.h"

namespace {

// Fill `n` bf16 codes with random values in a controller/router-realistic magnitude
// range (|w| mostly <= 1), then produce both payloads: the packed bf16 codes and the
// exact widened f32 expansion (u32 = u16 << 16).
void make_weight_pair(int n, std::mt19937& rng, std::vector<uint16_t>& bf, std::vector<float>& f32) {
    bf.resize(n);
    f32.resize(n);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (int i = 0; i < n; ++i) {
        // round-to-nearest-even fp32 -> bf16 of a random draw, so the bf16 payload is
        // a realistic quantised weight; the f32 payload is its EXACT widening.
        float x = nd(rng);
        uint32_t xb;
        std::memcpy(&xb, &x, 4);
        uint32_t rne = (xb + 0x7FFFu + ((xb >> 16) & 1u)) >> 16;
        bf[i] = (uint16_t)rne;
        uint32_t wb = (uint32_t)bf[i] << 16;
        std::memcpy(&f32[i], &wb, 4);
    }
}

int compare(const char* tag, const float* got, const float* ref, size_t n) {
    int mismatches = 0;
    for (size_t e = 0; e < n; ++e) {
        uint32_t ga, ra;
        std::memcpy(&ga, &got[e], 4);
        std::memcpy(&ra, &ref[e], 4);
        if (ga != ra) {
            if (mismatches < 6)
                printf("  MISMATCH %s elem %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n",
                       tag, e, got[e], ga, ref[e], ra);
            ++mismatches;
        }
    }
    printf("[%s] elems=%zu mismatches=%d %s\n", tag, n, mismatches,
           mismatches ? "FAIL" : "BITWISE-EXACT");
    return mismatches;
}

// --- ink_linear_bf16w vs ink_linear_f32: shapes of the real workloads ---------------
// (N, K): controller down_weight (64, 4608), gain/forget (2304, 64), router (128, 2304).
int check_linear(mtl::Context& cx, int libc, int M, int N, int K) {
    std::mt19937 rng(20261130 + M * 1009 + N * 31 + K);
    std::vector<uint16_t> wbf;
    std::vector<float> wf32;
    make_weight_pair(N * K, rng, wbf, wf32);
    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);

    mtl::Buffer wbf_b = cx.alloc((wbf.size() * 2 + 63) & ~(size_t)63);
    std::memcpy(wbf_b.ptr, wbf.data(), wbf.size() * 2);
    mtl::Buffer wf32_b = cx.alloc((wf32.size() * 4 + 63) & ~(size_t)63);
    std::memcpy(wf32_b.ptr, wf32.data(), wf32.size() * 4);
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer y_ref = cx.alloc((size_t)M * N * 4);
    mtl::Buffer y_got = cx.alloc((size_t)M * N * 4);
    std::memset(y_ref.ptr, 0xCD, (size_t)M * N * 4);
    std::memset(y_got.ptr, 0xCD, (size_t)M * N * 4);

    mtl::Pipeline p_f32 = cx.pipeline(libc, "ink_linear_f32");
    mtl::Pipeline p_bf16w = cx.pipeline(libc, "ink_linear_bf16w");
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_f32;
        d.grid[0] = (uint32_t)((N + 3) / 4);
        d.grid[1] = (uint32_t)((M + 3) / 4);
        d.tg[0] = 128;
        int n = N, k = K, m = M;
        d.args = {mtl::Arg::B(wf32_b), mtl::Arg::B(xb), mtl::Arg::B(y_ref),
                  mtl::Arg::V(n), mtl::Arg::V(k), mtl::Arg::V(m)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_bf16w;
        d.grid[0] = (uint32_t)((N + 3) / 4);
        d.grid[1] = (uint32_t)((M + 3) / 4);
        d.tg[0] = 128;
        int n = N, k = K, m = M;
        d.args = {mtl::Arg::B(wbf_b), mtl::Arg::B(xb), mtl::Arg::B(y_got),
                  mtl::Arg::V(n), mtl::Arg::V(k), mtl::Arg::V(m)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    char tag[96];
    snprintf(tag, sizeof(tag), "LINEAR M=%d N=%d K=%d", M, N, K);
    int bad = compare(tag, (const float*)y_got.ptr, (const float*)y_ref.ptr, (size_t)M * N);
    cx.free(wbf_b); cx.free(wf32_b); cx.free(xb); cx.free(y_ref); cx.free(y_got);
    return bad;
}

// --- ink_linear_bf16w_mm vs ink_linear_f32_mm (M > 8 fp16-staged tiled path) ----------
int check_linear_mm(mtl::Context& cx, int libc, int M, int N, int K) {
    std::mt19937 rng(31337 + M * 1009 + N);
    std::vector<uint16_t> wbf;
    std::vector<float> wf32;
    make_weight_pair(N * K, rng, wbf, wf32);
    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);

    mtl::Buffer wbf_b = cx.alloc((wbf.size() * 2 + 63) & ~(size_t)63);
    std::memcpy(wbf_b.ptr, wbf.data(), wbf.size() * 2);
    mtl::Buffer wf32_b = cx.alloc((wf32.size() * 4 + 63) & ~(size_t)63);
    std::memcpy(wf32_b.ptr, wf32.data(), wf32.size() * 4);
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer y_ref = cx.alloc((size_t)M * N * 4);
    mtl::Buffer y_got = cx.alloc((size_t)M * N * 4);

    mtl::Pipeline p_f32mm = cx.pipeline(libc, "ink_linear_f32_mm");
    mtl::Pipeline p_bf16wmm = cx.pipeline(libc, "ink_linear_bf16w_mm");
    for (int pass = 0; pass < 2; ++pass) {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = pass ? &p_bf16wmm : &p_f32mm;
        d.grid[0] = (uint32_t)((N + 63) / 64);
        d.grid[1] = (uint32_t)((M + 31) / 32);
        d.tg[0] = 256;
        int n = N, k = K, m = M;
        d.args = {mtl::Arg::B(pass ? wbf_b : wf32_b), mtl::Arg::B(xb),
                  mtl::Arg::B(pass ? y_got : y_ref),
                  mtl::Arg::V(n), mtl::Arg::V(k), mtl::Arg::V(m)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    char tag[96];
    snprintf(tag, sizeof(tag), "LINEAR-MM M=%d N=%d K=%d", M, N, K);
    int bad = compare(tag, (const float*)y_got.ptr, (const float*)y_ref.ptr, (size_t)M * N);
    cx.free(wbf_b); cx.free(wf32_b); cx.free(xb); cx.free(y_ref); cx.free(y_got);
    return bad;
}

// --- ink_linear_bf16w_exact_mm vs ink_linear_f32_exact_mm (router M >= 64) ------------
int check_linear_exact_mm(mtl::Context& cx, int libc, int M, int N, int K) {
    std::mt19937 rng(777 + M);
    std::vector<uint16_t> wbf;
    std::vector<float> wf32;
    make_weight_pair(N * K, rng, wbf, wf32);
    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    for (auto& v : x) v = xd(rng);

    mtl::Buffer wbf_b = cx.alloc((wbf.size() * 2 + 63) & ~(size_t)63);
    std::memcpy(wbf_b.ptr, wbf.data(), wbf.size() * 2);
    mtl::Buffer wf32_b = cx.alloc((wf32.size() * 4 + 63) & ~(size_t)63);
    std::memcpy(wf32_b.ptr, wf32.data(), wf32.size() * 4);
    mtl::Buffer xb = cx.alloc((size_t)M * K * 4);
    std::memcpy(xb.ptr, x.data(), x.size() * 4);
    mtl::Buffer y_ref = cx.alloc((size_t)M * N * 4);
    mtl::Buffer y_got = cx.alloc((size_t)M * N * 4);

    mtl::Pipeline p_f32em = cx.pipeline(libc, "ink_linear_f32_exact_mm");
    mtl::Pipeline p_bf16wem = cx.pipeline(libc, "ink_linear_bf16w_exact_mm");
    for (int pass = 0; pass < 2; ++pass) {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = pass ? &p_bf16wem : &p_f32em;
        d.grid[0] = (uint32_t)((N + 31) / 32);
        d.grid[1] = (uint32_t)((M + 31) / 32);
        d.tg[0] = 128;
        int n = N, k = K, m = M;
        d.args = {mtl::Arg::B(pass ? wbf_b : wf32_b), mtl::Arg::B(xb),
                  mtl::Arg::B(pass ? y_got : y_ref),
                  mtl::Arg::V(n), mtl::Arg::V(k), mtl::Arg::V(m)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    char tag[96];
    snprintf(tag, sizeof(tag), "EXACT-MM M=%d N=%d K=%d", M, N, K);
    int bad = compare(tag, (const float*)y_got.ptr, (const float*)y_ref.ptr, (size_t)M * N);
    cx.free(wbf_b); cx.free(wf32_b); cx.free(xb); cx.free(y_ref); cx.free(y_got);
    return bad;
}

// --- ink_ctrl_gf_64_bf16 vs ink_ctrl_gf_64 (the M<=8 fused gain/forget path) ----------
int check_ctrl_gf(mtl::Context& cx, int libo, int M) {
    constexpr int D = 2304;
    constexpr int RANK = 64;
    std::mt19937 rng(4242 + M);
    std::vector<uint16_t> gbf, fbf;
    std::vector<float> gf32, ff32;
    make_weight_pair(D * RANK, rng, gbf, gf32);
    make_weight_pair(D * RANK, rng, fbf, ff32);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cur((size_t)M * D), msg((size_t)M * D), gate((size_t)M * RANK);
    for (auto& v : cur) v = nd(rng);
    for (auto& v : msg) v = nd(rng);
    for (auto& v : gate) v = nd(rng);

    auto alloc_copy = [&](const void* p, size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 63) & ~(size_t)63);
        std::memcpy(b.ptr, p, bytes);
        return b;
    };
    mtl::Buffer cur_b = alloc_copy(cur.data(), cur.size() * 4);
    mtl::Buffer msg_b = alloc_copy(msg.data(), msg.size() * 4);
    mtl::Buffer gate_b = alloc_copy(gate.data(), gate.size() * 4);
    mtl::Buffer g_bf = alloc_copy(gbf.data(), gbf.size() * 2);
    mtl::Buffer f_bf = alloc_copy(fbf.data(), fbf.size() * 2);
    mtl::Buffer g_f32 = alloc_copy(gf32.data(), gf32.size() * 4);
    mtl::Buffer f_f32 = alloc_copy(ff32.data(), ff32.size() * 4);
    mtl::Buffer y_ref = cx.alloc((size_t)M * D * 4);
    mtl::Buffer y_got = cx.alloc((size_t)M * D * 4);
    // ctrlgate pass-bias args: zero bias + has_bias=0 reproduces the pre-ctrlgate
    // kernels exactly; bf16-vs-f32 parity must be unaffected.
    mtl::Buffer bias_zero = cx.alloc((size_t)2 * D * 4);
    int has_bias0 = 0;

    mtl::Pipeline p_ref = cx.pipeline(libo, "ink_ctrl_gf_64");
    mtl::Pipeline p_bf16 = cx.pipeline(libo, "ink_ctrl_gf_64_bf16");
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_ref;
        d.grid[0] = 144; d.grid[1] = (uint32_t)M;
        d.tg[0] = 256;
        d.args = {mtl::Arg::B(cur_b), mtl::Arg::B(msg_b), mtl::Arg::B(gate_b),
                  mtl::Arg::B(g_f32), mtl::Arg::B(f_f32), mtl::Arg::B(y_ref),
                  mtl::Arg::B(bias_zero), mtl::Arg::V(has_bias0)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_bf16;
        d.grid[0] = 144; d.grid[1] = (uint32_t)M;
        d.tg[0] = 256;
        d.args = {mtl::Arg::B(cur_b), mtl::Arg::B(msg_b), mtl::Arg::B(gate_b),
                  mtl::Arg::B(g_bf), mtl::Arg::B(f_bf), mtl::Arg::B(y_got),
                  mtl::Arg::B(bias_zero), mtl::Arg::V(has_bias0)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }
    char tag[96];
    snprintf(tag, sizeof(tag), "CTRL-GF-64 M=%d", M);
    int bad = compare(tag, (const float*)y_got.ptr, (const float*)y_ref.ptr, (size_t)M * D);
    cx.free(cur_b); cx.free(msg_b); cx.free(gate_b);
    cx.free(g_bf); cx.free(f_bf); cx.free(g_f32); cx.free(f_f32);
    cx.free(y_ref); cx.free(y_got);
    cx.free(bias_zero);
    return bad;
}

// --- ctrlgate pass-bias injection check: nonzero bias, bf16 kernel vs the F32
// kernel, both with has_bias=1. The bf16-vs-f32 weight parity is proven above;
// here the bias add must be the ONLY difference source vs an exact host model:
// we verify bias on/off differ and bf16(bias) == f32(bias) bitwise.
int check_ctrl_gf_bias(mtl::Context& cx, int libo, int M) {
    constexpr int D = 2304;
    constexpr int RANK = 64;
    std::mt19937 rng(9753 + M);
    std::vector<uint16_t> gbf, fbf;
    std::vector<float> gf32, ff32;
    make_weight_pair(D * RANK, rng, gbf, gf32);
    make_weight_pair(D * RANK, rng, fbf, ff32);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cur((size_t)M * D), msg((size_t)M * D), gate((size_t)M * RANK);
    for (auto& v : cur) v = nd(rng);
    for (auto& v : msg) v = nd(rng);
    for (auto& v : gate) v = nd(rng);
    // ctrlgate layout: [forget 2304][message 2304] for one firing
    std::vector<float> bias(2 * D);
    for (auto& v : bias) v = nd(rng) * 0.05f;

    auto alloc_copy = [&](const void* p, size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 63) & ~(size_t)63);
        std::memcpy(b.ptr, p, bytes);
        return b;
    };
    mtl::Buffer cur_b = alloc_copy(cur.data(), cur.size() * 4);
    mtl::Buffer msg_b = alloc_copy(msg.data(), msg.size() * 4);
    mtl::Buffer gate_b = alloc_copy(gate.data(), gate.size() * 4);
    mtl::Buffer g_bf = alloc_copy(gbf.data(), gbf.size() * 2);
    mtl::Buffer f_bf = alloc_copy(fbf.data(), fbf.size() * 2);
    mtl::Buffer g_f32 = alloc_copy(gf32.data(), gf32.size() * 4);
    mtl::Buffer f_f32 = alloc_copy(ff32.data(), ff32.size() * 4);
    mtl::Buffer bias_b = alloc_copy(bias.data(), bias.size() * 4);
    mtl::Buffer y_f32 = cx.alloc((size_t)M * D * 4);
    mtl::Buffer y_bf16 = cx.alloc((size_t)M * D * 4);
    mtl::Buffer y_off = cx.alloc((size_t)M * D * 4);

    mtl::Pipeline p_ref = cx.pipeline(libo, "ink_ctrl_gf_64");
    mtl::Pipeline p_bf16 = cx.pipeline(libo, "ink_ctrl_gf_64_bf16");
    int has_bias1 = 1, has_bias0 = 0;
    auto fire = [&](mtl::Pipeline& p, mtl::Buffer& wg, mtl::Buffer& wf, mtl::Buffer& out, int hb) {
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p;
        d.grid[0] = 144; d.grid[1] = (uint32_t)M;
        d.tg[0] = 256;
        d.args = {mtl::Arg::B(cur_b), mtl::Arg::B(msg_b), mtl::Arg::B(gate_b),
                  mtl::Arg::B(wg), mtl::Arg::B(wf), mtl::Arg::B(out),
                  mtl::Arg::B(bias_b), mtl::Arg::V(hb)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    };
    fire(p_ref, g_f32, f_f32, y_f32, has_bias1);
    fire(p_bf16, g_bf, f_bf, y_bf16, has_bias1);
    fire(p_ref, g_f32, f_f32, y_off, has_bias0);
    char tag[96];
    int bad = 0;
    snprintf(tag, sizeof(tag), "CTRL-GF-64-BIAS bf16==f32 M=%d", M);
    bad += compare(tag, (const float*)y_bf16.ptr, (const float*)y_f32.ptr, (size_t)M * D);
    // bias on/off must actually differ somewhere (witness that the injection fires)
    size_t diff = 0;
    for (size_t i = 0; i < (size_t)M * D; ++i) {
        if (((const float*)y_f32.ptr)[i] != ((const float*)y_off.ptr)[i]) ++diff;
    }
    if (diff == 0) {
        printf("CTRL-GF-64-BIAS M=%d: bias on/off outputs IDENTICAL - injection dead!\n", M);
        ++bad;
    } else {
        printf("CTRL-GF-64-BIAS M=%d: injection live (%zu/%d lanes differ)\n", M, diff, M * D);
    }
    cx.free(cur_b); cx.free(msg_b); cx.free(gate_b);
    cx.free(g_bf); cx.free(f_bf); cx.free(g_f32); cx.free(f_f32); cx.free(bias_b);
    cx.free(y_f32); cx.free(y_bf16); cx.free(y_off);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    fprintf(stderr, "[bf16w-check] device=%s\n", cx.device_name().c_str());
    std::string why;
    int libc = cx.compile_try({kernel_dir + "/ink_metal_codecs.metal"}, "", false, &why);
    if (libc < 0) {
        fprintf(stderr, "[bf16w-check] codecs MSL compile failed: %s\n", why.c_str());
        return 2;
    }
    int libo = cx.compile_try({kernel_dir + "/ink_metal_ops.metal"}, "", false, &why);
    if (libo < 0) {
        fprintf(stderr, "[bf16w-check] ops MSL compile failed: %s\n", why.c_str());
        return 2;
    }
    int bad = 0;
    // GEMV path (M=1 decode, M=2..8 verify): all three real shapes.
    // Extended 2026-12-02 (bf16x-kernel-fix audit): cover EVERY M in the verify window
    // (odd M hits grid-tail rows; beam depths 4..7 were never exercised) plus the
    // K-tail scalar fallback shapes. The 2026-11-30 "harness passed, pack diverged"
    // incident proved the blind spot is real even though that failure turned out to
    // be a repack corruption, not a kernel bug -- these rows close the kernel side
    // of the hole for good.
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8}) {
        bad += check_linear(cx, libc, M, 64, 4608);    // controller down_weight
        bad += check_linear(cx, libc, M, 2304, 64);    // controller gain/forget (gemm-shape, non-fused path)
        bad += check_linear(cx, libc, M, 128, 2304);   // mlp.gate.weight router
    }
    // Odd shapes exercising the scalar tail loops (K % 4 != 0 lanes, N % 4 != 0 rows).
    for (int M : {1, 2, 5, 7}) {
        bad += check_linear(cx, libc, M, 62, 4606);    // non-multiple-of-4 N and K
        bad += check_linear(cx, libc, M, 130, 2302);
    }
    // fp16-staged tiled path (M > 8 prefill/batch).
    for (int M : {9, 16, 17, 32, 33}) {
        bad += check_linear_mm(cx, libc, M, 64, 4608);
        bad += check_linear_mm(cx, libc, M, 128, 2304);
    }
    // exact-f32 router GEMM (M >= 64 batch).
    bad += check_linear_exact_mm(cx, libc, 64, 128, 2304);
    bad += check_linear_exact_mm(cx, libc, 65, 128, 2304);   // grid-tail rows
    // fused gain/forget controller kernel (M <= 8 hot path).
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8})
        bad += check_ctrl_gf(cx, libo, M);
    // ctrlgate pass-bias injection (M <= 8 hot path): bf16==f32 with bias on,
    // and the injection must actually change outputs.
    for (int M : {1, 2, 4, 8})
        bad += check_ctrl_gf_bias(cx, libo, M);
    if (bad) {
        fprintf(stderr, "[bf16w-check] FAILED: %d mismatched elements -- bit-identity REFUTED\n", bad);
        return 1;
    }
    printf("[bf16w-check] PASS: BF16W kernels bitwise-identical to F32 reference in all cases\n");
    return 0;
}
