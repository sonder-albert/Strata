// ink_sf4gemv_bench.cpp - achieved-bandwidth probe for the decode-trunk dominant
// kernel family: ink_linear_sf4_mv1 (M=1 GEMV, SF4 (nvfp4) trunk weights).
// Traffic model says loop trunk streams ~1365MB/token through Q8 GEMVs;
// roofline is ~300GB/s, so this kernel alone decides whether decode can hit 7ms/token.
//
// Shape: production-representative N=2304..9216 output rows, K=2304 input dim,
// matrix sizes 5-20MB per dispatch; repeated over many distinct matrices so the
// working set >> cache (cold DRAM streaming like production decode).
//
// usage: ink_sf4gemv_bench <dir with ink_metal_codecs.metal>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "mtl_rt.h"

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir>\n", argv[0]); return 2; }
    mtl::Context cx;
    printf("[sf4bench] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_metal_codecs.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }
    mtl::Pipeline p = cx.pipeline(lib, "ink_linear_sf4_mv1");
    mtl::Pipeline pw = cx.pipeline(lib, "ink_linear_sf4_tglut_mv1");
    if (!p.handle) { fprintf(stderr, "no pipeline\n"); return 2; }

    // production shapes: (N, K) pairs approximating wq/wo 2304x2304, wk/wv 2304x768-ish, unembed-ish
    struct Shape { int N, K; };
    for (Shape sh : {Shape{2304, 2304}, Shape{9216, 2304}, Shape{2304, 768}}) {
        // replicate R distinct matrices so total working set ~1GB (cold)
        const int R = std::max<int>(1, (int)(900ul*1024*1024 / ((size_t)sh.N * sh.K + (size_t)sh.N * 4)));
        const size_t matbytes = 16 + (size_t)sh.N * sh.K / 2 + (size_t)sh.N * sh.K / 16;  // hdr+codes+scales SF4
        mtl::Buffer W = cx.alloc((matbytes * R + 4095) & ~(size_t)4095);
        {
            uint64_t* q = (uint64_t*)W.ptr;
            for (size_t i = 0; i < matbytes * R / 8; ++i) q[i] = 0x9E3779B97F4A7C15ull * (i + 1);
            // SF4: header outer=1.0 denom=1.0 so arithmetic stays finite (timing unaffected)
            for (int r = 0; r < R; ++r) {
                float* hdr = (float*)((char*)W.ptr + (size_t)r * matbytes);
                hdr[0]=1.0f; hdr[1]=1.0f; hdr[2]=0.0f; hdr[3]=0.0f;
            }
        }
        mtl::Buffer X = cx.alloc((size_t)sh.K * 4 + 4096);
        mtl::Buffer Y = cx.alloc((size_t)sh.N * 4 + 4096);
        std::memset(X.ptr, 0x31, (size_t)sh.K * 4);

        for (int use_wide = 0; use_wide <= (pw.handle ? 1 : 0); ++use_wide) {
            mtl::Pipeline& pp = use_wide ? pw : p;
            // chain R dispatches over distinct matrices = one "token-like" sweep
            std::vector<mtl::Dispatch> ds;
            for (int r = 0; r < R; ++r) {
                mtl::Dispatch d;
                d.p = &pp;
                d.grid[0] = (uint32_t)((sh.N + 31) / 32);
                d.tg[0] = 256;
                d.args = {mtl::Arg::B(W, (size_t)r * matbytes), mtl::Arg::B(X), mtl::Arg::B(Y),
                          mtl::Arg::V(sh.N), mtl::Arg::V(sh.K), mtl::Arg::V(1)};
                ds.push_back(std::move(d));
            }
            cx.run(ds, 1);  // warm pipelines
            double best = 1e9;
            for (int t = 0; t < 3; ++t) best = std::min(best, cx.run(ds, 3));
            double per_sweep = best / 3;
            double bytes = (double)matbytes * R;
            printf("[sf4bench] N=%d K=%d %s: %d mats %.0fMB in %.1fms -> %.1f GB/s (%.0f%% of 300 roofline)\n",
                   sh.N, sh.K, use_wide ? "tglut" : "mv1  ", R, bytes/1e6, per_sweep*1e3,
                   bytes/per_sweep/1e9, bytes/per_sweep/1e9/300*100);
        }
        cx.free(W); cx.free(X); cx.free(Y);
    }
    return 0;
}
