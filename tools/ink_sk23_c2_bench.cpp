// ink_sk23_c2_bench.cpp - single-variable microbench verdict for sk23 candidate C2:
// wide aligned-ushort payload/scale loads vs baseline byte-pair loads in the PRODUCTION
// verify-plane kernel ink_moe_gu_sk23_mm (grid 144 x n_uniq, TG 256).
//
// Discipline:
//  - production shapes: n_uniq in {8,16,24,48}, rows/expert in {1,2,4}
//  - cold DRAM reads: expert bodies replicated R=24 times across a ~1.7GB buffer,
//    every measurement rotates to a fresh replica; ABAB interleaving, median of >=20 reps
//  - both variants read the same bytes from the same buffer layout
//  - side datapoint (not a verdict): mm2-chunking variant (t0 += 2) vs production mm<=4/8 chunking
//
// usage: ink_sk23_c2_bench <dir containing ink_sk23_c2.metal>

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
constexpr size_t rowb_sk2 = 9ul * SK2_SB;                     // 630B per gu row
constexpr size_t body_bytes_sk2 = 4608 + 2304ul * rowb_sk2;   // sq scale header + 2304 rows

struct InkExpertDevHost {
    uint64_t body_off;
    uint32_t dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;
};
static_assert(sizeof(InkExpertDevHost) == 16, "must match InkExpertDev");

constexpr int E_MAX = 48;   // experts per replica
constexpr int R = 24;       // replicas for cold rotation

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir>\n", argv[0]); return 2; }
    mtl::Context cx;
    printf("[c2bench] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_sk23_c2.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }
    mtl::Pipeline p_base = cx.pipeline(lib, "ink_moe_gu_sk23_mm");
    mtl::Pipeline p_c2w  = cx.pipeline(lib, "ink_moe_gu_sk23_mm_c2w");
    mtl::Pipeline p_mm2  = cx.pipeline(lib, "ink_moe_gu_sk23_mm_mm2");
    if (!p_base.handle || !p_c2w.handle || !p_mm2.handle) { fprintf(stderr, "missing pipeline\n"); return 2; }
    printf("[c2bench] maxTT base=%d c2w=%d mm2=%d\n", p_base.max_threads, p_c2w.max_threads, p_mm2.max_threads);

    const size_t bytes = (size_t)R * E_MAX * body_bytes_sk2;
    printf("[c2bench] replicas=%d experts/replica=%d body=%.3fMB total=%.1fMB\n",
           R, E_MAX, body_bytes_sk2/1e6, bytes/1e6);

    mtl::Buffer sec4 = cx.alloc((bytes + 4095) & ~(size_t)4095);
    {
        uint64_t* p = (uint64_t*)sec4.ptr;
        for (size_t i = 0; i < bytes / 8; ++i) p[i] = 0x9E3779B97F4A7C15ull * (i + 1);
    }
    // expert table: replica m, expert e -> id m*E_MAX+e, body at replica-major offset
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
    printf("\nverdict scan (production kernel ink_moe_gu_sk23_mm, sk2 codec, median of %d, GB/s counts unique weight bytes)\n", NREPS);
    printf("%-6s %-6s %-12s %-12s %-10s %-10s %-8s\n", "n_uniq", "rows", "ms_base", "ms_c2w", "GBs_base", "GBs_c2w", "lift%");

    for (int n_uniq : {8, 16, 24, 48}) {
        for (int n_per : {1, 2, 4}) {
            std::vector<int> uexp0, uoff, ucnt, pairs;
            int pid = 0;
            for (int e = 0; e < n_uniq; ++e) {
                uexp0.push_back(e);  // replica-relative; rewritten per measurement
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
            mtl::Dispatch db = mk(&p_base), dw = mk(&p_c2w);
            std::vector<mtl::Dispatch> sb = {db}, sw = {dw};
            cx.run(sb, 1); cx.run(sw, 1);  // warm pipelines

            std::vector<double> tb, tw;
            int mcounter = 0;
            for (int rep = 0; rep < NREPS; ++rep) {
                for (int v = 0; v < 2; ++v) {
                    int repl = mcounter++ % R;
                    // rewrite uexp to this replica's expert ids
                    for (int e = 0; e < ne; ++e) ((int*)ub.ptr)[e] = repl * E_MAX + e;
                    double dt = cx.run(v == 0 ? sb : sw, 1);
                    (v == 0 ? tb : tw).push_back(dt);
                }
            }
            double mb_ = median(tb), mw = median(tw);
            double traffic = (double)ne * (body_bytes_sk2 - 4608);
            double gb = traffic / mb_ / 1e9, gw = traffic / mw / 1e9;
            printf("%-6d %-6d %-12.3f %-12.3f %-10.1f %-10.1f %-8.1f\n",
                   ne, n_per, mb_ * 1e3, mw * 1e3, gb, gw, (gw / gb - 1.0) * 100.0);
            cx.free(ub); cx.free(ob); cx.free(cb); cx.free(pb); cx.free(mb);
        }
    }

    // ---- side datapoint: mm chunking (baseline loads in both) ----
    printf("\nside datapoint: production mm chunking vs forced mm2 (baseline byte loads in both, same shapes)\n");
    printf("%-6s %-6s %-12s %-12s %-10s\n", "n_uniq", "rows", "ms_mmprod", "ms_mm2", "ratio");
    for (int n_uniq : {8, 24, 48}) {
        for (int n_per : {2, 4}) {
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
            mtl::Dispatch d4 = mk(&p_base), d2 = mk(&p_mm2);
            std::vector<mtl::Dispatch> s4 = {d4}, s2 = {d2};
            cx.run(s4, 1); cx.run(s2, 1);
            std::vector<double> t4, t2;
            int mcounter = 0;
            for (int rep = 0; rep < NREPS; ++rep) {
                for (int v = 0; v < 2; ++v) {
                    int repl = mcounter++ % R;
                    for (int e = 0; e < ne; ++e) ((int*)ub.ptr)[e] = repl * E_MAX + e;
                    double dt = cx.run(v == 0 ? s4 : s2, 1);
                    (v == 0 ? t4 : t2).push_back(dt);
                }
            }
            double m4 = median(t4), m2 = median(t2);
            printf("%-6d %-6d %-12.3f %-12.3f %-10.2f\n", ne, n_per, m4 * 1e3, m2 * 1e3, m2 / m4);
            cx.free(ub); cx.free(ob); cx.free(cb); cx.free(pb); cx.free(mb);
        }
    }

    printf("\n[c2bench] note: mm2 at rows=4 re-reads weight bytes twice (t0 chunks), time comparison only.\n");
    cx.free(sec4); cx.free(exbuf); cx.free(xbuf); cx.free(hact);
    return 0;
}
