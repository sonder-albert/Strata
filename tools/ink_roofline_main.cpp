#include <cstdio>
#include <cstring>
#include <string>
#include "mtl_rt.h"
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <dir>\n", argv[0]); return 2; }
    mtl::Context cx;
    printf("[roofline] device=%s\n", cx.device_name().c_str());
    std::string why;
    int lib = cx.compile_try({std::string(argv[1]) + "/ink_roofline.metal"}, "", false, &why);
    if (lib < 0) { fprintf(stderr, "compile fail: %s\n", why.c_str()); return 2; }
    mtl::Pipeline p = cx.pipeline(lib, "ink_roofline_read");
    if (!p.handle) { fprintf(stderr, "no pipeline\n"); return 2; }
    for (size_t mb : {64, 256, 1024}) {
        size_t bytes = mb * 1024 * 1024;
        mtl::Buffer src = cx.alloc((bytes + 4095) & ~(size_t)4095);
        mtl::Buffer sink = cx.alloc(8192);
        mtl::Buffer cnt = cx.alloc(4096);
        std::memset(src.ptr, 0x5A, bytes);
        uint32_t nvec4 = bytes / 16;
        std::memcpy(cnt.ptr, &nvec4, 4);
        // warm the pages
        cx.run({{&p, {mtl::Arg::B(src), mtl::Arg::B(sink), mtl::Arg::B(cnt)}, {256, 1, 1}, {256, 1, 1}}}, 2);
        double best = 1e9;
        for (int t = 0; t < 5; ++t) {
            mtl::Dispatch d;
            d.p = &p;
            d.grid[0] = 256; d.grid[1] = 1; d.grid[2] = 1;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(src), mtl::Arg::B(sink), mtl::Arg::B(cnt)};
            double s = cx.run({d}, 5);
            best = std::min(best, s);
        }
        double per = best / 5;
        printf("[roofline] %zu MB stream read: %.3f ms -> %.1f GB/s\n", mb, per * 1e3, bytes / per / 1e9);
        cx.free(src); cx.free(sink); cx.free(cnt);
    }
    return 0;
}
