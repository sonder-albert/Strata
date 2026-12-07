// ink_verify_kernel_bench.cpp - bandwidth utilization probe for the production
// grouped-expert verify kernels (ink_mpp_moe_gu_dir / ink_mpp_moe_dn_dir, SF4 codec).
//
// No .strata weights: expert bodies are random bytes (values irrelevant; we time,
// we do not validate numerics). Layout matches the SF4 production contract:
//   gu: body+16 -> packed [2304 rows x 1152B] ; scales at body+16+2654208 [2304 x 144B]
//   dn: body+dn_off -> packed [2304 rows? x 576B] ; scales at +1327104 [x 72B]
//
// Question (wave91): per-row marginal verify cost is 12.84ms / ~48MB traffic.
// Distinct-expert traffic per row is unavoidable; the question is what fraction of
// DRAM peak the kernel achieves while streaming it. If achieved GB/s is low,
// kernel re-organization (tile shape / occupancy / pipelining) is the win, not dedup.
//
// Cells: rows-per-expert R in {1,2,4,8,16,32} x tile variants {16,32,64,128},
// fixed distinct experts E=32 (per "layer-pass"), gu+dn chains timed separately.
//
// usage: ink_verify_kernel_bench <dir with ink_metal_mpp.metal> [--quick]

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

#include "mtl_rt.h"

namespace {

constexpr int HID = 2304, INTER = 1152;
// SF4 byte sizes (from the kernel source constants)
constexpr size_t GU_PACKED = 2654208, GU_SCALES = (size_t)2304 * 144;
constexpr size_t DN_PACKED = 1327104, DN_SCALES = (size_t)2304 * 72;
constexpr size_t GU_BYTES = 16 + GU_PACKED + GU_SCALES;
constexpr size_t DN_BYTES = DN_PACKED + DN_SCALES;
constexpr size_t EXPERT_BYTES = GU_BYTES + DN_BYTES;

struct InkExpertDevMppHost {
    uint64_t body_off;
    uint32_t dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;
};
static_assert(sizeof(InkExpertDevMppHost) == 16, "must match InkExpertDevMpp");

struct Cell {
    int R;          // rows per expert
    int tm;         // tile variant: 16/32/64/128 rows per tile
    double gu_ms;
    double dn_ms;
    double gu_gbs;  // achieved GB/s (expert bytes streamed / time)
    double dn_gbs;
    int tiles;
};

double bench_kernel(mtl::Context& cx, mtl::Pipeline& pipe,
                    mtl::Buffer& sec4, mtl::Buffer& exbuf,
                    mtl::Buffer& xs, mtl::Buffer& out,
                    mtl::Buffer& tilesbuf, int n_tiles, int reps) {
    mtl::Dispatch d;
    d.p = &pipe;
    d.grid[0] = (uint32_t)n_tiles;
    d.grid[1] = 36;  // 2304 / 64 column tiles for gu; dn: 2304 output? kernel uses tg.y*TN over output dim
    d.grid[2] = 1;
    d.tg[0] = 128;
    d.args = {mtl::Arg::B(sec4), mtl::Arg::B(exbuf), mtl::Arg::B(xs), mtl::Arg::B(out),
              mtl::Arg::B(tilesbuf), mtl::Arg::B(sec4), mtl::Arg::B(sec4), mtl::Arg::B(sec4)};
    std::vector<mtl::Dispatch> ds = {d};
    // warmup
    cx.run(ds, 2);
    double best = 1e9;
    for (int t = 0; t < 5; ++t) {
        double s = cx.run(ds, reps);
        best = std::min(best, s);
    }
    return best / reps;  // seconds per single dispatch
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir> [--quick]\n", argv[0]); return 2; }
    bool quick = argc > 2 && std::string(argv[2]) == "--quick";
    mtl::Context cx;
    printf("[vkbench] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_metal_mpp.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "[vkbench] MSL compile failed:\n%s\n", why.c_str()); return 2; }

    const char* variants[4] = {"16", "32", "64", "128"};
    mtl::Pipeline gu[4], dn[4];
    for (int i = 0; i < 4; ++i) {
        gu[i] = cx.pipeline(lib, std::string("ink_mpp_moe_gu_sf4_") + variants[i]);
        dn[i] = cx.pipeline(lib, std::string("ink_mpp_moe_dn_sf4_") + variants[i]);
        if (!gu[i].handle || !dn[i].handle) {
            fprintf(stderr, "[vkbench] missing pipeline for variant %s\n", variants[i]);
            return 2;
        }
    }

    // E distinct experts, random bytes
    const int E = quick ? 8 : 32;
    const size_t total = (size_t)E * EXPERT_BYTES;
    printf("[vkbench] experts=%d expert_bytes=%.2fMB total=%.1fMB\n",
           E, EXPERT_BYTES / 1e6, total / 1e6);
    mtl::Buffer sec4 = cx.alloc((total + 4095) & ~(size_t)4095);
    {
        // fill random-ish (xor pattern is fine, values irrelevant)
        uint64_t* p = (uint64_t*)sec4.ptr;
        size_t n = total / 8;
        for (size_t i = 0; i < n; ++i) p[i] = 0x9E3779B97F4A7C15ull * (i + 1);
        // scale floats must be finite positive for SF4 outer ratio; set first 4 floats of gu header
        for (int e = 0; e < E; ++e) {
            float* hdr = (float*)((char*)sec4.ptr + (size_t)e * EXPERT_BYTES);
            hdr[0] = 1.0f; hdr[1] = 1.0f; hdr[2] = 1.0f; hdr[3] = 1.0f;
        }
    }

    mtl::Buffer exbuf = cx.alloc((size_t)E * 16 + 4096);
    for (int e = 0; e < E; ++e) {
        InkExpertDevMppHost ed{(uint64_t)e * EXPERT_BYTES, (uint32_t)GU_BYTES, 15, 15, 0};
        std::memcpy((char*)exbuf.ptr + e * 16, &ed, 16);
    }

    const int MAXROWS = 32 * 8;  // rows capacity per bench pass
    mtl::Buffer xs = cx.alloc((size_t)MAXROWS * HID * 2 + 4096);
    mtl::Buffer out = cx.alloc((size_t)MAXROWS * HID * 4 + 4096);  // YE float or HS half - oversize fine
    std::memset(xs.ptr, 0x11, (size_t)MAXROWS * HID * 2);

    // rows per tile for each variant
    const int rows_per_tile[4] = {16, 32, 64, 128};
    int reps = quick ? 3 : 10;

    printf("\n%-6s %-6s %-8s %-8s %-9s %-9s %-6s\n", "R", "tm", "gu_ms", "dn_ms", "gu_GB/s", "dn_GB/s", "tiles");
    std::vector<Cell> cells;
    for (int R : {1, 2, 4, 8, 16, 32}) {
        // pick the smallest tile variant that fits R (production dispatch picks by row count similarly)
        int vi = 0;
        while (vi < 3 && rows_per_tile[vi] < R) ++vi;
        // rows_per_tile must be >= R for single tile per expert; if R > capacity use multiple tiles
        for (int vv = 0; vv < 4; ++vv) {
            if (rows_per_tile[vv] < R && vv != 3) continue;  // only variants that fit or the largest
            if (quick && vv != vi) continue;  // quick: only best-fit variant
            int rpt = rows_per_tile[vv];
            int tiles_per_expert = (R + rpt - 1) / rpt;
            int n_tiles = E * tiles_per_expert;
            if ((size_t)n_tiles * rpt > (size_t)MAXROWS * 64) continue;
            std::vector<int32_t> tiles(n_tiles * 4);
            int ti = 0;
            for (int e = 0; e < E; ++e) {
                for (int t = 0; t < tiles_per_expert; ++t) {
                    tiles[ti * 4 + 0] = e;
                    tiles[ti * 4 + 1] = 0;  // row0 — single XS block shared; rows beyond R are garbage but compute is same cost
                    tiles[ti * 4 + 2] = 0;
                    tiles[ti * 4 + 3] = 0;
                    ++ti;
                }
            }
            mtl::Buffer tilesbuf = cx.alloc((n_tiles * 16 + 4095) & ~(size_t)4095);
            std::memcpy(tilesbuf.ptr, tiles.data(), n_tiles * 16);

            double gu_s = bench_kernel(cx, gu[vv], sec4, exbuf, xs, out, tilesbuf, n_tiles, reps);
            double dn_s = bench_kernel(cx, dn[vv], sec4, exbuf, xs, out, tilesbuf, n_tiles, reps);
            // traffic: each tile streams the full expert gu or dn region (weight reuse across rows within tile,
            // but column tiles split the weight — total per expert is GU/DN bytes regardless of tiles_per_expert)
            double gu_bytes = (double)E * GU_BYTES * tiles_per_expert / tiles_per_expert * tiles_per_expert;
            // careful: each tile reads the FULL expert weight (all 36 column tiles cover it); tiles split by column,
            // so per-expert-per-rowblock traffic = full expert bytes. With multiple rowblock tiles, weight re-read per tile.
            gu_bytes = (double)E * tiles_per_expert * (GU_PACKED + GU_SCALES);
            double dn_bytes = (double)E * tiles_per_expert * (DN_PACKED + DN_SCALES);
            double gu_ms = gu_s * 1e3, dn_ms = dn_s * 1e3;
            printf("%-6d %-6d %-8.3f %-8.3f %-9.1f %-9.1f %-6d\n", R, rows_per_tile[vv],
                   gu_ms, dn_ms, gu_bytes / gu_s / 1e9, dn_bytes / dn_s / 1e9, n_tiles);
            cells.push_back({R, rows_per_tile[vv], gu_ms, dn_ms,
                             gu_bytes / gu_s / 1e9, dn_bytes / dn_s / 1e9, n_tiles});
            cx.free(tilesbuf);
        }
    }

    printf("\n[vkbench] note: traffic = full expert weight bytes per tile (36 column tiles reconstruct one pass).\n");
    printf("[vkbench] M1 Max DRAM peak ~400GB/s; utilization = achieved/peak.\n");

    cx.free(sec4); cx.free(exbuf); cx.free(xs); cx.free(out);
    return 0;
}
