// pure streaming-read roofline probe: each thread reads consecutive uint4s and
// accumulates one lane so nothing is optimized away. Measures achievable DRAM
// read bandwidth for large sequential reads on this device.
#include <metal_stdlib>
using namespace metal;

kernel void ink_roofline_read(device const uint4* src [[buffer(0)]],
                              device float* sink [[buffer(1)]],
                              constant uint& n_vec4 [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    // strided grid-wide sweep: thread i reads elements i, i+G, i+2G ... coalesced
    uint total = n_vec4;
    uint gsz = 65536;  // grid size in threads (matches dispatch)
    uint acc = 0;
    for (uint i = gid; i < total; i += gsz) {
        uint4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 0xFFFFFFFFu) sink[gid & 1023] = float(acc);  // never true, defeats DCE
}
