// ink_qkvr_bitwise_check.cpp - GPU bitwise-equivalence harness for the fused QKVR-prep
// kernel (ink_qkvr_fused, Target A) vs the unfused per-visit chain
// ink_sconv4_multi(K) + ink_sconv4_multi(V) + ink_qr_clip_tau + ink_kv_norm_store_f16.
//
// No .strata weights are loaded: everything here is synthetic fixed-seed data. The
// comparison contract is fused-output == unfused-output at the memcmp level for every
// output element class (q/r in-place, k/v sconv outputs, kv cache bytes, hist write-back,
// ring save), because both paths must perform the identical fp32 op sequence per element
// (see docs/inkling-optimization/qkvr-fusion-design.md). A real-machine end-to-end
// --spec-check remains the production gate; this harness isolates the kernel-level claim
// while the GPU queue is busy serving.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mtl_rt.h"

namespace {

constexpr int NH = 24, NKV = 8, HD = 128, DREL = 16, CKV = 1024;

struct Case {
    const char* name;
    int M;
    int is_swa;
    int has_dyn;
    int kv_fp8;
    int save_ring;
    int pos_base;
    int seed;
};

int cmp_f32(const char* what, const float* a, const float* b, size_t n, int& bad, int maxshow = 4) {
    int mism = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t xa, xb;
        std::memcpy(&xa, &a[i], 4);
        std::memcpy(&xb, &b[i], 4);
        if (xa != xb) {
            if (mism < maxshow)
                printf("  MISMATCH %s elem %zu: fused %.9g (0x%08x) ref %.9g (0x%08x)\n",
                       what, i, a[i], xa, b[i], xb);
            ++mism;
        }
    }
    bad += mism;
    return mism;
}

int cmp_bytes(const char* what, const uint8_t* a, const uint8_t* b, size_t n, int& bad) {
    int mism = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (mism < 4)
                printf("  MISMATCH %s byte %zu: fused 0x%02x ref 0x%02x\n", what, i, a[i], b[i]);
            ++mism;
        }
    }
    bad += mism;
    return mism;
}

int run_case(mtl::Context& cx, int lib, const Case& cs) {
    const int M = cs.M;
    std::mt19937 rng(20261130 + cs.seed * 977);

    const int pos0 = cs.pos_base;
    const int kv_stride = cs.is_swa ? 1024 : 8192;
    const int nslots = 1;
    const int elem_bytes = cs.kv_fp8 ? 1 : 2;
    const size_t cache_bytes = (size_t)nslots * kv_stride * NKV * HD * elem_bytes;

    // ---- synthetic inputs: mixed magnitudes so clip engages on some heads ----
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.7f, 1.3f);
    std::vector<float> q0((size_t)M * NH * HD), r0((size_t)M * NH * DREL);
    std::vector<float> xk0((size_t)M * CKV), xv0((size_t)M * CKV);
    std::vector<float> qscale(NH * HD), rscale(NH * DREL);
    std::vector<float> ksw(CKV * 4), vsw(CKV * 4);
    std::vector<float> kdt((size_t)M * 8 * 4), vdt((size_t)M * 8 * 4);
    std::vector<float> histk0((size_t)nslots * 3 * CKV), histv0((size_t)nslots * 3 * CKV);
    for (auto& x : q0) x = nd(rng) * 2.0f;   // clip threshold ~22.6: hits on some heads
    for (auto& x : r0) x = nd(rng) * 1.5f;   // R clip at 8.0 over 16 dims: often active
    for (auto& x : xk0) x = nd(rng) * 1.5f;
    for (auto& x : xv0) x = nd(rng) * 1.5f;
    for (auto& x : qscale) x = ud(rng);
    for (auto& x : rscale) x = ud(rng);
    for (auto& x : ksw) x = nd(rng) * 0.5f;
    for (auto& x : vsw) x = nd(rng) * 0.5f;
    for (auto& x : kdt) x = nd(rng) * 0.3f;
    for (auto& x : vdt) x = nd(rng) * 0.3f;
    for (auto& x : histk0) x = nd(rng);
    for (auto& x : histv0) x = nd(rng);

    std::vector<int32_t> posv(M), slots(M), act(nslots), soff(nslots), scnt(nslots), sidx(M);
    for (int m = 0; m < M; ++m) {
        posv[m] = pos0 + m;
        slots[m] = 0;
        sidx[m] = m;
    }
    act[0] = 0; soff[0] = 0; scnt[0] = M;

    auto mkbuf = [&](const void* p, size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 4095) & ~(size_t)4095);
        std::memcpy(b.ptr, p, bytes);
        return b;
    };
    auto mkzero = [&](size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 4095) & ~(size_t)4095);
        std::memset(b.ptr, 0xCC, bytes);
        return b;
    };

    // Two full copies of all mutable state: ref chain and fused kernel see identical bits.
    const size_t qbytes = q0.size() * 4, rbytes = r0.size() * 4;
    const size_t kbytes = xk0.size() * 4, hbytes = histk0.size() * 4;
    const size_t ringbytes = (size_t)32 * 3 * CKV * 4;

    mtl::Buffer qb_r = mkbuf(q0.data(), qbytes), qb_f = mkbuf(q0.data(), qbytes);
    mtl::Buffer rb_r = mkbuf(r0.data(), rbytes), rb_f = mkbuf(r0.data(), rbytes);
    mtl::Buffer xkb = mkbuf(xk0.data(), kbytes), xvb = mkbuf(xv0.data(), kbytes);
    mtl::Buffer qsb = mkbuf(qscale.data(), qscale.size() * 4);
    mtl::Buffer rsb = mkbuf(rscale.data(), rscale.size() * 4);
    mtl::Buffer kswb = mkbuf(ksw.data(), ksw.size() * 4);
    mtl::Buffer vswb = mkbuf(vsw.data(), vsw.size() * 4);
    mtl::Buffer kdtb = mkbuf(kdt.data(), kdt.size() * 4);
    mtl::Buffer vdtb = mkbuf(vdt.data(), vdt.size() * 4);
    mtl::Buffer hk_r = mkbuf(histk0.data(), hbytes), hk_f = mkbuf(histk0.data(), hbytes);
    mtl::Buffer hv_r = mkbuf(histv0.data(), hbytes), hv_f = mkbuf(histv0.data(), hbytes);
    mtl::Buffer actb = mkbuf(act.data(), act.size() * 4);
    mtl::Buffer soffb = mkbuf(soff.data(), soff.size() * 4);
    mtl::Buffer scntb = mkbuf(scnt.data(), scnt.size() * 4);
    mtl::Buffer sidxb = mkbuf(sidx.data(), sidx.size() * 4);
    mtl::Buffer posb = mkbuf(posv.data(), posv.size() * 4);
    mtl::Buffer slotb = mkbuf(slots.data(), slots.size() * 4);
    mtl::Buffer rk_r = mkzero(ringbytes), rk_f = mkzero(ringbytes);
    mtl::Buffer rv_r = mkzero(ringbytes), rv_f = mkzero(ringbytes);
    mtl::Buffer kc_r = mkzero(cache_bytes), kc_f = mkzero(cache_bytes);
    mtl::Buffer vc_r = mkzero(cache_bytes), vc_f = mkzero(cache_bytes);
    // dummy buffers for unused fused slots when save_ring == 0 (bound but never written)
    mtl::Buffer kyo_r = mkzero(kbytes), kyo_f = mkzero(kbytes);
    mtl::Buffer vyo_r = mkzero(kbytes), vyo_f = mkzero(kbytes);

    mtl::Pipeline p_sconv = cx.pipeline(lib, "ink_sconv4_multi");
    mtl::Pipeline p_qr = cx.pipeline(lib, "ink_qr_clip_tau");
    mtl::Pipeline p_kv = cx.pipeline(lib, "ink_kv_norm_store_f16");
    mtl::Pipeline p_fused = cx.pipeline(lib, "ink_qkvr_fused");

    // ---- reference chain: verbatim production dispatches ----
    {
        int C = CKV, hd = cs.has_dyn, sr = cs.save_ring, swa = cs.is_swa;
        int kvs = kv_stride, fp8 = cs.kv_fp8;
        mtl::Buffer dummy_ring = cx.alloc(4096);
        std::vector<mtl::Dispatch> ds;
        {
            mtl::Dispatch d;
            d.barrier = true;
            d.p = &p_sconv;
            d.grid[0] = (uint32_t)nslots; d.grid[1] = (uint32_t)((C + 255) / 256); d.tg[0] = 256;
            d.args = {mtl::Arg::B(xkb), mtl::Arg::B(kswb), mtl::Arg::B(kdtb), mtl::Arg::B(hk_r),
                      mtl::Arg::B(actb), mtl::Arg::B(soffb), mtl::Arg::B(scntb), mtl::Arg::B(sidxb),
                      mtl::Arg::B(kyo_r), mtl::Arg::V(C), mtl::Arg::V(hd),
                      mtl::Arg::B(cs.save_ring ? rk_r : dummy_ring), mtl::Arg::V(sr)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.barrier = true;
            d.p = &p_sconv;
            d.grid[0] = (uint32_t)nslots; d.grid[1] = (uint32_t)((C + 255) / 256); d.tg[0] = 256;
            d.args = {mtl::Arg::B(xvb), mtl::Arg::B(vswb), mtl::Arg::B(vdtb), mtl::Arg::B(hv_r),
                      mtl::Arg::B(actb), mtl::Arg::B(soffb), mtl::Arg::B(scntb), mtl::Arg::B(sidxb),
                      mtl::Arg::B(vyo_r), mtl::Arg::V(C), mtl::Arg::V(hd),
                      mtl::Arg::B(cs.save_ring ? rv_r : dummy_ring), mtl::Arg::V(sr)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.barrier = false;
            d.p = &p_qr;
            d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)NH; d.tg[0] = 128;
            d.args = {mtl::Arg::B(qb_r), mtl::Arg::B(qsb), mtl::Arg::B(rb_r), mtl::Arg::B(rsb),
                      mtl::Arg::B(posb), mtl::Arg::V(swa)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.barrier = true;
            d.p = &p_kv;
            d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)NKV; d.tg[0] = 128;
            d.args = {mtl::Arg::B(kyo_r), mtl::Arg::B(vyo_r), mtl::Arg::B(kc_r), mtl::Arg::B(vc_r),
                      mtl::Arg::B(slotb), mtl::Arg::B(posb),
                      mtl::Arg::V(swa), mtl::Arg::V(kvs), mtl::Arg::V(fp8)};
            ds.push_back(std::move(d));
        }
        cx.run_graph(ds);
        cx.free(dummy_ring);
    }

    // ---- fused: one dispatch ----
    {
        int hd = cs.has_dyn, sr = cs.save_ring, swa = cs.is_swa;
        int kvs = kv_stride, fp8 = cs.kv_fp8, ns = nslots;
        mtl::Buffer dummy_ring2 = cx.alloc(4096);
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_fused;
        d.grid[0] = (uint32_t)(nslots * 16 + M * NH);
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(qb_f), mtl::Arg::B(qsb), mtl::Arg::B(rb_f), mtl::Arg::B(rsb),
                  mtl::Arg::B(posb), mtl::Arg::V(swa),
                  mtl::Arg::B(xkb), mtl::Arg::B(xvb), mtl::Arg::B(kswb), mtl::Arg::B(vswb),
                  mtl::Arg::B(kdtb), mtl::Arg::B(vdtb), mtl::Arg::V(hd),
                  mtl::Arg::B(hk_f), mtl::Arg::B(hv_f),
                  mtl::Arg::B(actb), mtl::Arg::B(soffb), mtl::Arg::B(scntb), mtl::Arg::B(sidxb),
                  mtl::Arg::B(kyo_f), mtl::Arg::B(vyo_f),
                  mtl::Arg::B(cs.save_ring ? rk_f : dummy_ring2),
                  mtl::Arg::B(cs.save_ring ? rv_f : dummy_ring2), mtl::Arg::V(sr),
                  mtl::Arg::B(kc_f), mtl::Arg::B(vc_f), mtl::Arg::B(slotb),
                  mtl::Arg::V(kvs), mtl::Arg::V(fp8), mtl::Arg::V(ns)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
        cx.free(dummy_ring2);
    }

    // ---- memcmp every output class ----
    int bad = 0;
    cmp_f32("q_buf", (const float*)qb_f.ptr, (const float*)qb_r.ptr, q0.size(), bad);
    cmp_f32("r_buf", (const float*)rb_f.ptr, (const float*)rb_r.ptr, r0.size(), bad);
    cmp_f32("k_sconv", (const float*)kyo_f.ptr, (const float*)kyo_r.ptr, xk0.size(), bad);
    cmp_f32("v_sconv", (const float*)vyo_f.ptr, (const float*)vyo_r.ptr, xk0.size(), bad);
    cmp_f32("hist_k", (const float*)hk_f.ptr, (const float*)hk_r.ptr, histk0.size(), bad);
    cmp_f32("hist_v", (const float*)hv_f.ptr, (const float*)hv_r.ptr, histv0.size(), bad);
    cmp_bytes("k_cache", (const uint8_t*)kc_f.ptr, (const uint8_t*)kc_r.ptr, cache_bytes, bad);
    cmp_bytes("v_cache", (const uint8_t*)vc_f.ptr, (const uint8_t*)vc_r.ptr, cache_bytes, bad);
    if (cs.save_ring) {
        cmp_f32("ring_k", (const float*)rk_f.ptr, (const float*)rk_r.ptr, ringbytes / 4, bad);
        cmp_f32("ring_v", (const float*)rv_f.ptr, (const float*)rv_r.ptr, ringbytes / 4, bad);
    }

    printf("[QKVR-CHECK] %-34s mismatches=%d %s\n", cs.name, bad, bad ? "FAIL" : "BITWISE-EXACT");

    mtl::Buffer* all[] = {&qb_r, &qb_f, &rb_r, &rb_f, &xkb, &xvb, &qsb, &rsb, &kswb, &vswb,
                          &kdtb, &vdtb, &hk_r, &hk_f, &hv_r, &hv_f, &actb, &soffb, &scntb, &sidxb,
                          &posb, &slotb, &rk_r, &rk_f, &rv_r, &rv_f, &kc_r, &kc_f, &vc_r, &vc_f,
                          &kyo_r, &kyo_f, &vyo_r, &vyo_f};
    for (auto* b : all) cx.free(*b);
    return bad;
}


int run_tree_case(mtl::Context& cx, int lib, const Case& cs) {
    const int M = cs.M;
    std::mt19937 rng(31337000 + cs.seed * 977);

    const int nslots = 1;
    const size_t ringbytes = (size_t)32 * 3 * CKV * 4;
    const size_t treebytes = (size_t)32 * NKV * HD * 2;  // f16 scratch

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.7f, 1.3f);

    std::vector<float> q0((size_t)M * NH * HD), r0((size_t)M * NH * DREL);
    std::vector<float> xk0((size_t)M * CKV), xv0((size_t)M * CKV);
    std::vector<float> qscale(NH * HD), rscale(NH * DREL);
    std::vector<float> ksw(CKV * 4), vsw(CKV * 4);
    std::vector<float> kdt((size_t)M * 8 * 4), vdt((size_t)M * 8 * 4);
    std::vector<float> histk0((size_t)nslots * 3 * CKV), histv0((size_t)nslots * 3 * CKV);
    for (auto& x : q0) x = nd(rng) * 2.0f;
    for (auto& x : r0) x = nd(rng) * 1.5f;
    for (auto& x : xk0) x = nd(rng) * 1.5f;
    for (auto& x : xv0) x = nd(rng) * 1.5f;
    for (auto& x : qscale) x = ud(rng);
    for (auto& x : rscale) x = ud(rng);
    for (auto& x : ksw) x = nd(rng) * 0.5f;
    for (auto& x : vsw) x = nd(rng) * 0.5f;
    for (auto& x : kdt) x = nd(rng) * 0.3f;
    for (auto& x : vdt) x = nd(rng) * 0.3f;
    for (auto& x : histk0) x = nd(rng);
    for (auto& x : histv0) x = nd(rng);

    // random branching parent dag: parent[0] = -1; each node picks an earlier ancestor or -1
    std::vector<int32_t> parent(M), posv(M);
    std::uniform_int_distribution<int> pd(0, 2);
    for (int m = 0; m < M; ++m) {
        parent[m] = (m == 0) ? -1 : (pd(rng) == 0 ? -1 : (int)(rng() % (uint32_t)m));
        posv[m] = cs.pos_base + m;
    }

    auto mkbuf = [&](const void* p, size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 4095) & ~(size_t)4095);
        std::memcpy(b.ptr, p, bytes);
        return b;
    };
    auto mkzero = [&](size_t bytes) {
        mtl::Buffer b = cx.alloc((bytes + 4095) & ~(size_t)4095);
        std::memset(b.ptr, 0xCC, bytes);
        return b;
    };

    const size_t qbytes = q0.size() * 4, rbytes = r0.size() * 4;
    const size_t kbytes = xk0.size() * 4, hbytes = histk0.size() * 4;

    mtl::Buffer qb_r = mkbuf(q0.data(), qbytes), qb_f = mkbuf(q0.data(), qbytes);
    mtl::Buffer rb_r = mkbuf(r0.data(), rbytes), rb_f = mkbuf(r0.data(), rbytes);
    mtl::Buffer xkb = mkbuf(xk0.data(), kbytes), xvb = mkbuf(xv0.data(), kbytes);
    mtl::Buffer qsb = mkbuf(qscale.data(), qscale.size() * 4);
    mtl::Buffer rsb = mkbuf(rscale.data(), rscale.size() * 4);
    mtl::Buffer kswb = mkbuf(ksw.data(), ksw.size() * 4);
    mtl::Buffer vswb = mkbuf(vsw.data(), vsw.size() * 4);
    mtl::Buffer kdtb = mkbuf(kdt.data(), kdt.size() * 4);
    mtl::Buffer vdtb = mkbuf(vdt.data(), vdt.size() * 4);
    mtl::Buffer hkb = mkbuf(histk0.data(), hbytes);   // tree: read-only, one copy suffices
    mtl::Buffer hvb = mkbuf(histv0.data(), hbytes);
    mtl::Buffer parb = mkbuf(parent.data(), parent.size() * 4);
    mtl::Buffer posb = mkbuf(posv.data(), posv.size() * 4);
    mtl::Buffer rsk_r = mkzero(ringbytes), rsk_f = mkzero(ringbytes);
    mtl::Buffer rsv_r = mkzero(ringbytes), rsv_f = mkzero(ringbytes);
    mtl::Buffer tk_r = mkzero(treebytes), tk_f = mkzero(treebytes);
    mtl::Buffer tv_r = mkzero(treebytes), tv_f = mkzero(treebytes);
    mtl::Buffer kyo_r = mkzero(kbytes), kyo_f = mkzero(kbytes);
    mtl::Buffer vyo_r = mkzero(kbytes), vyo_f = mkzero(kbytes);

    mtl::Pipeline p_sconv_t = cx.pipeline(lib, "ink_sconv4_tree");
    mtl::Pipeline p_qr = cx.pipeline(lib, "ink_qr_clip_tau");
    mtl::Pipeline p_kvt = cx.pipeline(lib, "ink_kv_store_tree_f16");
    mtl::Pipeline p_fused_t = cx.pipeline(lib, "ink_qkvr_fused_tree");

    // ---- reference chain: verbatim production tree dispatches ----
    {
        int C = CKV, hd = cs.has_dyn, swa = cs.is_swa, s0 = 0;
        std::vector<mtl::Dispatch> ds;
        for (int pass = 0; pass < 2; ++pass) {
            mtl::Dispatch d;
            d.barrier = true;
            d.p = &p_sconv_t;
            d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)((C + 255) / 256); d.tg[0] = 256;
            if (pass == 0) {
                d.args = {mtl::Arg::B(xkb), mtl::Arg::B(kswb), mtl::Arg::B(kdtb), mtl::Arg::B(hkb),
                          mtl::Arg::B(parb), mtl::Arg::B(rsk_r), mtl::Arg::B(kyo_r),
                          mtl::Arg::V(s0), mtl::Arg::V(C), mtl::Arg::V(hd)};
            } else {
                d.args = {mtl::Arg::B(xvb), mtl::Arg::B(vswb), mtl::Arg::B(vdtb), mtl::Arg::B(hvb),
                          mtl::Arg::B(parb), mtl::Arg::B(rsv_r), mtl::Arg::B(vyo_r),
                          mtl::Arg::V(s0), mtl::Arg::V(C), mtl::Arg::V(hd)};
            }
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.barrier = false;
            d.p = &p_qr;
            d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)NH; d.tg[0] = 128;
            d.args = {mtl::Arg::B(qb_r), mtl::Arg::B(qsb), mtl::Arg::B(rb_r), mtl::Arg::B(rsb),
                      mtl::Arg::B(posb), mtl::Arg::V(swa)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.barrier = true;
            d.p = &p_kvt;
            d.grid[0] = (uint32_t)M; d.grid[1] = (uint32_t)NKV; d.tg[0] = 128;
            d.args = {mtl::Arg::B(kyo_r), mtl::Arg::B(vyo_r), mtl::Arg::B(tk_r), mtl::Arg::B(tv_r)};
            ds.push_back(std::move(d));
        }
        cx.run_graph(ds);
    }

    // ---- fused tree: one dispatch ----
    {
        int hd = cs.has_dyn, swa = cs.is_swa, s0 = 0;
        mtl::Dispatch d;
        d.barrier = true;
        d.p = &p_fused_t;
        d.grid[0] = (uint32_t)(M * 40);
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(qb_f), mtl::Arg::B(qsb), mtl::Arg::B(rb_f), mtl::Arg::B(rsb),
                  mtl::Arg::B(posb), mtl::Arg::V(swa),
                  mtl::Arg::B(xkb), mtl::Arg::B(xvb), mtl::Arg::B(kswb), mtl::Arg::B(vswb),
                  mtl::Arg::B(kdtb), mtl::Arg::B(vdtb), mtl::Arg::V(hd),
                  mtl::Arg::B(hkb), mtl::Arg::B(hvb), mtl::Arg::B(parb),
                  mtl::Arg::B(rsk_f), mtl::Arg::B(rsv_f),
                  mtl::Arg::B(kyo_f), mtl::Arg::B(vyo_f),
                  mtl::Arg::B(tk_f), mtl::Arg::B(tv_f), mtl::Arg::V(s0)};
        std::vector<mtl::Dispatch> ds{d};
        cx.run_graph(ds);
    }

    int bad = 0;
    cmp_f32("q_buf", (const float*)qb_f.ptr, (const float*)qb_r.ptr, q0.size(), bad);
    cmp_f32("r_buf", (const float*)rb_f.ptr, (const float*)rb_r.ptr, r0.size(), bad);
    cmp_f32("k_sconv", (const float*)kyo_f.ptr, (const float*)kyo_r.ptr, xk0.size(), bad);
    cmp_f32("v_sconv", (const float*)vyo_f.ptr, (const float*)vyo_r.ptr, xk0.size(), bad);
    cmp_f32("raw_save_k", (const float*)rsk_f.ptr, (const float*)rsk_r.ptr, ringbytes / 4, bad);
    cmp_f32("raw_save_v", (const float*)rsv_f.ptr, (const float*)rsv_r.ptr, ringbytes / 4, bad);
    cmp_bytes("tree_k", (const uint8_t*)tk_f.ptr, (const uint8_t*)tk_r.ptr, treebytes, bad);
    cmp_bytes("tree_v", (const uint8_t*)tv_f.ptr, (const uint8_t*)tv_r.ptr, treebytes, bad);

    printf("[QKVR-CHECK] %-34s mismatches=%d %s\n", cs.name, bad, bad ? "FAIL" : "BITWISE-EXACT");

    mtl::Buffer* all[] = {&qb_r, &qb_f, &rb_r, &rb_f, &xkb, &xvb, &qsb, &rsb, &kswb, &vswb,
                          &kdtb, &vdtb, &hkb, &hvb, &parb, &posb, &rsk_r, &rsk_f, &rsv_r, &rsv_f,
                          &tk_r, &tk_f, &tv_r, &tv_f, &kyo_r, &kyo_f, &vyo_r, &vyo_f};
    for (auto* b : all) cx.free(*b);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = (argc > 1) ? argv[1] : ".";
    mtl::Context cx;
    fprintf(stderr, "[qkvr-check] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({kernel_dir + "/ink_metal_ops.metal"}, "", false, &why);
    if (lib < 0) {
        fprintf(stderr, "[qkvr-check] MSL compile failed: %s\n", why.c_str());
        return 2;
    }
    const Case cases[] = {
        {"M1-swa-f16-decode",       1, 1, 0, 0, 0, 100, 1},   // decode hot path
        {"M1-swa-f16-ring",         1, 1, 0, 0, 1, 100, 2},   // ring save row ladder
        {"M1-swa-fp8",              1, 1, 0, 1, 0, 100, 3},   // fp8 RNE conversion ladder
        {"M1-global-dyn-tau",       1, 0, 1, 0, 0, 7000, 4},  // has_dyn + log_pos_tau active
        {"M3-swa-f16-inbatch",      3, 1, 0, 0, 0, 100, 5},   // in-batch sequential taps
        {"M3-global-dyn-ring",      3, 0, 1, 0, 1, 7000, 6},  // dyn taps over 3 rows + ring
        {"M8-swa-fp8-ring",         8, 1, 0, 1, 1, 300, 7},   // max linear verify width, fp8
        {"M1-swa-pos1023-ringwrap", 1, 1, 0, 0, 0, 1023, 8},  // kpos % kv_stride boundary
    };
    const Case tree_cases[] = {
        {"T-M5-swa-tree",           5, 1, 0, 0, 0, 100, 20},  // branching dag, SWA taps
        {"T-M5-global-dyn-tree",    5, 0, 1, 0, 0, 7000, 21}, // dyn taps + tau in tree
        {"T-M8-swa-deepchain",      8, 1, 0, 0, 0, 300, 22},  // wider tree batch
    };
    int bad = 0;
    for (const auto& c : cases) bad += run_case(cx, lib, c);
    for (const auto& c : tree_cases) bad += run_tree_case(cx, lib, c);
    if (bad) {
        fprintf(stderr, "[qkvr-check] FAILED: %d mismatched elements\n", bad);
        return 1;
    }
    printf("[qkvr-check] PASS: fused output bitwise-identical to unfused chain in all cases\n");
    return 0;
}
