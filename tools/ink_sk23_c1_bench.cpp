// ink_sk23_c1_bench.cpp - single-variable microbench verdict for sk23 candidate C1:
// register-reduced mm chunking (mm2r/mm1r with shrunk pid/tk/ag/au arrays) vs production
// ink_moe_gu_sk23_mm. Occupancy (maxTT) + ceiling scan in one harness.
//
// Discipline (same as C2):
//  - production shapes: n_uniq in {8,16,24}, rows/expert in {1,2,4}
//  - cold DRAM reads: expert bodies replicated R=24 across ~1.7GB, rotation per measurement
//  - ABCABC interleaving within each rep, median of >=20 reps
//  - sk2 codec only; rows=1 is a same-fast-path sanity cell, rows=2 is the verdict cell
//
// usage: ink_sk23_c1_bench <dir containing ink_sk23_c1.metal>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "mtl_rt.h"

namespace {
constexpr int INTER = 1152, HID = 2304;
constexpr size_t SK2_SB = 70;
constexpr size_t rowb_sk2 = 9ul * SK2_SB;
constexpr size_t body_bytes_sk2 = 4608 + 2304ul * rowb_sk2;

struct InkExpertDevHost {
    uint64_t body_off;
    uint32_t dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;
};
static_assert(sizeof(InkExpertDevHost) == 16, "must match InkExpertDev");

constexpr int E_MAX = 48;
constexpr int R = 24;

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir>\n", argv[0]); return 2; }
    mtl::Context cx;
    printf("[c1bench] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_sk23_c1.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }
    mtl::Pipeline p_base = cx.pipeline(lib, "ink_moe_gu_sk23_mm");
    mtl::Pipeline p_mm2  = cx.pipeline(lib, "ink_moe_gu_sk23_mm2r");
    mtl::Pipeline p_mm1  = cx.pipeline(lib, "ink_moe_gu_sk23_mm1r");
    mtl::Pipeline p_mm2l = cx.pipeline(lib, "ink_moe_gu_sk23_mm2l");
    if (!p_base.handle || !p_mm2.handle || !p_mm1.handle || !p_mm2l.handle) { fprintf(stderr, "missing pipeline\n"); return 2; }
    printf("[c1bench] occupancy maxTT base=%d mm2r=%d mm1r=%d mm2l(ld16reorder)=%d  (1024=device max)\n",
           p_base.max_threads, p_mm2.max_threads, p_mm1.max_threads, p_mm2l.max_threads);

    const size_t bytes = (size_t)R * E_MAX * body_bytes_sk2;
    printf("[c1bench] replicas=%d experts/replica=%d body=%.3fMB total=%.1fMB\n",
           R, E_MAX, body_bytes_sk2/1e6, bytes/1e6);

    mtl::Buffer sec4 = cx.alloc((bytes + 4095) & ~(size_t)4095);
    {
        uint64_t* p = (uint64_t*)sec4.ptr;
        for (size_t i = 0; i < bytes / 8; ++i) p[i] = 0x9E3779B97F4A7C15ull * (i + 1);
    }
    mtl::Buffer exbuf = cx.alloc((size_t)R * E_MAX * 16 + 4096);
    for (int m = 0; m < R; ++m)
        for (int e = 0; e < E_MAX; ++e) {
            InkExpertDevHost ed{(uint64_t)((size_t)m * E_MAX + e) * body_bytes_sk2, 0, 2, 2, 0};
            std::memcpy((char*)exbuf.ptr + ((size_t)m * E_MAX + e) * 16, &ed, 16);
        }

    const int max_rows = E_MAX * 4;
    mtl::Buffer xbuf = cx.alloc((size_t)max_rows * HID * 4 + 4096);
    std::memset(xbuf.ptr, 0x21, (size_t)max_rows * HID * 4);
    mtl::Buffer hact = cx.alloc((size_t)max_rows * 8 * INTER * 4 + 4096);

    const int NREPS = 24;
    printf("\nC1 verdict scan (ABCABC interleaved, median of %d, GB/s counts unique weight bytes; rows4 mm2r/mm1r re-read weights 2x/4x)\n", NREPS);
    printf("%-6s %-6s %-10s %-10s %-10s %-9s %-9s %-9s %-8s %-8s\n",
           "n_uniq", "rows", "ms_base", "ms_mm2r", "ms_mm1r", "GBs_base", "GBs_mm2r", "GBs_mm1r", "lift2%", "lift1%");

    for (int n_uniq : {8, 16, 24}) {
        for (int n_per : {1, 2, 4}) {
            std::vector<int> uexp0, uoff, ucnt, pairs;
            int pid = 0;
            for (int e = 0; e < n_uniq; ++e) {
                uexp0.push_back(e);
                uoff.push_back((int)pairs.size());
                ucnt.push_back(n_per);
                for (int r = 0; r < n_per; ++r) { pairs.push_back(pid * 8); ++pid; }
            }
            int ne = n_uniq;
            mtl::Buffer ub = cx.alloc(4096), ob = cx.alloc(4096), cb = cx.alloc(4096),
                        pb = cx.alloc((pairs.size() * 4 + 4095) & ~(size_t)4095), mb = cx.alloc(4096);
            std::memcpy(ob.ptr, uoff.data(), ne * 4);
            std::memcpy(cb.ptr, ucnt.data(), ne * 4);
            std::memcpy(pb.ptr, pairs.data(), pairs.size() * 4);
            std::memset(mb.ptr, 0, 4096);
            ((uint32_t*)mb.ptr)[0] = (uint32_t)ne;

            auto mk = [&](const mtl::Pipeline* p) {
                mtl::Dispatch d;
                d.p = p;
                d.grid[0] = 144; d.grid[1] = (uint32_t)ne; d.grid[2] = 1;
                d.tg[0] = 256;
                d.args = {mtl::Arg::B(sec4), mtl::Arg::B(exbuf), mtl::Arg::B(xbuf),
                          mtl::Arg::B(ub), mtl::Arg::B(ob), mtl::Arg::B(cb),
                          mtl::Arg::B(pb), mtl::Arg::B(mb), mtl::Arg::B(hact),
                          mtl::Arg::B(sec4), mtl::Arg::B(sec4), mtl::Arg::B(sec4)};
                return d;
            };
            mtl::Dispatch db = mk(&p_base), d2 = mk(&p_mm2), d1 = mk(&p_mm1);
            std::vector<mtl::Dispatch> sb = {db}, s2 = {d2}, s1 = {d1};
            cx.run(sb, 1); cx.run(s2, 1); cx.run(s1, 1);

            std::vector<double> tb, t2, t1;
            int mcounter = 0;
            for (int rep = 0; rep < NREPS; ++rep) {
                for (int v = 0; v < 3; ++v) {
                    int repl = mcounter++ % R;
                    for (int e = 0; e < ne; ++e) ((int*)ub.ptr)[e] = repl * E_MAX + e;
                    double dt = cx.run(v == 0 ? sb : (v == 1 ? s2 : s1), 1);
                    (v == 0 ? tb : (v == 1 ? t2 : t1)).push_back(dt);
                }
            }
            double mb_ = median(tb), m2 = median(t2), m1 = median(t1);
            double traffic = (double)ne * (body_bytes_sk2 - 4608);
            double gb = traffic / mb_ / 1e9, g2 = traffic / m2 / 1e9, g1 = traffic / m1 / 1e9;
            printf("%-6d %-6d %-10.3f %-10.3f %-10.3f %-9.1f %-9.1f %-9.1f %-8.1f %-8.1f\n",
                   ne, n_per, mb_ * 1e3, m2 * 1e3, m1 * 1e3, gb, g2, g1,
                   (g2 / gb - 1.0) * 100.0, (g1 / gb - 1.0) * 100.0);
            cx.free(ub); cx.free(ob); cx.free(cb); cx.free(pb); cx.free(mb);
        }
    }

    printf("\n[c1bench] note: rows=1 shares the n==1 fast path across all variants (sanity cell).\n");
    printf("[c1bench] rows=4 mm2r re-reads weights 2x, mm1r 4x; lift compares time on same unique bytes.\n");
    cx.free(sec4); cx.free(exbuf); cx.free(xbuf); cx.free(hact);
    return 0;
}
